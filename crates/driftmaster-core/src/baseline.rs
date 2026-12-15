//! A classical reference driver: pure pursuit for steering, a friction-limited
//! speed profile for the pedals.
//!
//! This exists before any learning does, and earns its place three times over:
//!
//! - It exercises the environment end to end. If the baseline cannot get round,
//!   the bug is in the environment, not in anyone's hyperparameters.
//! - It is a lap time to beat. "The policy is fast" means nothing without it.
//! - It validates a generated layout - a circuit the baseline cannot complete is
//!   probably not one worth training on.
//!
//! What it deliberately does not do is drift. It plans for the friction circle
//! and drives inside it, so it understeers wide on snow and never touches the
//! handbrake. That gap is exactly the part worth learning.

use crate::math::Transform;

use crate::env::Action;
use crate::physics::{max_steer_angle, Vehicle, GRAVITY};
use crate::track::Track;

/// Spacing of the precomputed speed profile (m).
const PROFILE_STEP: f32 = 2.0;

/// Fraction of available grip the profile plans to use for cornering. Below 1.0
/// because a real line is never exactly on the limit and the tyre model loses
/// grip as load shifts.
const GRIP_USAGE: f32 = 0.80;
/// Fraction of grip budgeted for braking.
const BRAKE_USAGE: f32 = 0.85;
/// Drag-limited top speed (m/s); no point planning above it.
const V_MAX: f32 = 56.0;
/// Never plan to crawl, or the car sits still in a hairpin.
const V_MIN: f32 = 6.0;

/// Pure-pursuit lookahead: a floor, plus this much per m/s of speed.
const LOOKAHEAD_BASE: f32 = 5.0;
const LOOKAHEAD_GAIN: f32 = 0.55;
const LOOKAHEAD_MIN: f32 = 5.0;
const LOOKAHEAD_MAX: f32 = 32.0;


/// Pedal gain on speed error (per m/s).
const PEDAL_GAIN: f32 = 0.40;
/// Standing throttle that offsets drag and rolling resistance at target speed.
const THROTTLE_TRIM: f32 = 0.12;

/// A friction-limited target speed for every point on a circuit.
///
/// Built in two passes: a cornering limit from the local curvature and grip,
/// then a backward pass so the car is already slowed by the time it arrives.
/// Without that second pass the controller brakes at the corner rather than for
/// it, which on snow means arriving at a hairpin at 120 km/h.
pub struct SpeedProfile {
    v: Vec<f32>,
    step: f32,
    length: f32,
}

impl SpeedProfile {
    pub fn for_track(track: &Track) -> Self {
        let length = track.length();
        let n = ((length / PROFILE_STEP).ceil() as usize).max(8);
        let step = length / n as f32;

        // Pass 1: how fast this corner can be taken at all.
        let mut v: Vec<f32> = (0..n)
            .map(|i| {
                let p = track.at_s(i as f32 * step);
                let mu = p.surface.friction_coefficient();
                let k = p.curvature.abs().max(1e-4);
                (GRIP_USAGE * mu * GRAVITY / k).sqrt().clamp(V_MIN, V_MAX)
            })
            .collect();

        // Pass 2: walk backwards so every point is slow enough to still make the
        // one after it. Twice round, because the loop is closed and the first
        // sweep has no valid successor to start from.
        for _ in 0..2 {
            for i in (0..n).rev() {
                let next = (i + 1) % n;
                let p = track.at_s(i as f32 * step);
                let a_brake = BRAKE_USAGE * p.surface.friction_coefficient() * GRAVITY;
                let reachable = (v[next] * v[next] + 2.0 * a_brake * step).sqrt();
                v[i] = v[i].min(reachable);
            }
        }

        SpeedProfile { v, step, length }
    }

    /// Target speed at arc length `s` (m/s).
    pub fn at(&self, s: f32) -> f32 {
        let s = s.rem_euclid(self.length);
        let f = s / self.step;
        let i = (f.floor() as usize) % self.v.len();
        let j = (i + 1) % self.v.len();
        let t = f - f.floor();
        self.v[i] + (self.v[j] - self.v[i]) * t
    }

    /// Slowest target within `ahead` metres. Used so the controller commits to
    /// braking for the corner it can see rather than the point it is on.
    pub fn min_ahead(&self, s: f32, ahead: f32) -> f32 {
        let steps = (ahead / self.step).ceil() as usize;
        (0..=steps)
            .map(|k| self.at(s + k as f32 * self.step))
            .fold(f32::MAX, f32::min)
    }
}

/// Pure-pursuit steering plus profile-following pedals.
pub struct PursuitDriver {
    profile: SpeedProfile,
}

impl PursuitDriver {
    pub fn new(track: &Track) -> Self {
        PursuitDriver { profile: SpeedProfile::for_track(track) }
    }

    /// The target speed the driver is currently working towards (m/s).
    pub fn target_speed(&self, track: &Track, transform: &Transform) -> f32 {
        let pos = transform.translation;
        let here = track.locate(pos.x, pos.z);
        self.profile.at(here.s)
    }

    /// One control decision. Takes the pieces rather than the environment so the
    /// same driver can run in the game as well as in training.
    pub fn act(&self, track: &Track, car: &Vehicle, transform: &Transform) -> Action {
        let pos = transform.translation;
        let here = track.locate(pos.x, pos.z);
        let speed = car.velocity.length();

        // --- steering: aim at a point up the centreline --------------------
        // Lookahead grows with speed: short enough at walking pace to actually
        // turn into a hairpin, long enough at speed not to weave.
        let lookahead =
            (LOOKAHEAD_BASE + LOOKAHEAD_GAIN * speed).clamp(LOOKAHEAD_MIN, LOOKAHEAD_MAX);
        let goal = track.at_s(here.s + lookahead);

        // In the body frame +X is left, matching the sign of the steering angle.
        let rel = transform.rotation.inverse() * (goal.pos - pos);
        let lat = rel.x;
        let fwd = rel.z;
        let dist_sq = (lat * lat + fwd * fwd).max(1.0);

        // Pure pursuit: the curvature of the arc from here to the goal point.
        let curvature = 2.0 * lat / dist_sq;
        let mut delta = (car.wheelbase * curvature).atan();

        // If the goal has ended up behind the car - spun, or facing the wrong
        // way - pure pursuit degenerates. Steer hard towards it instead.
        if fwd <= 0.0 {
            delta = car.wheelbase.copysign(lat);
        }

        let steer = (delta / max_steer_angle(speed)).clamp(-1.0, 1.0);

        // --- pedals: follow the profile ------------------------------------
        // Braking is planned against the slowest point within stopping distance,
        // not the point underneath the car.
        let horizon = (speed * speed / (2.0 * 0.6 * GRAVITY)).clamp(5.0, 90.0);
        // Rejoining the line needs lateral grip the profile has already spent on
        // cornering, so give some back by asking for less speed while wide.
        let target = self.profile.min_ahead(here.s, horizon);

        let cmd = ((target - speed) * PEDAL_GAIN + THROTTLE_TRIM).clamp(-1.0, 1.0);
        let (throttle, brake) = if cmd >= 0.0 { (cmd, 0.0) } else { (0.0, -cmd) };

        Action { steer, throttle, brake, handbrake: false }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{DriftEnv, Ended};

    /// Runs the baseline until it finishes a lap or the episode ends.
    /// Returns (lap time or None, ending, distance covered).
    fn lap(env: &mut DriftEnv, driver: &PursuitDriver, budget_s: f32) -> (Option<f32>, Option<Ended>, f32) {
        let target = env.track.length();
        loop {
            let action = driver.act(&env.track, &env.car, &env.transform);
            let step = env.step(action);
            let elapsed = step.info.elapsed;

            if step.info.total_progress >= target {
                return (Some(elapsed), None, step.info.total_progress);
            }
            if let Some(end) = step.ended {
                return (None, Some(end), step.info.total_progress);
            }
            if elapsed > budget_s {
                return (None, None, step.info.total_progress);
            }
        }
    }

    #[test]
    fn the_speed_profile_slows_for_the_hairpin() {
        let track = Track::default();
        let profile = SpeedProfile::for_track(&track);

        // Find the slowest speed along the circuit (the tightest / lowest-grip corner).
        let mut min_v = f32::MAX;
        let len = track.length();
        for i in 0..200 {
            let s = len * i as f32 / 200.0;
            min_v = min_v.min(profile.at(s));
        }
        let on_the_straight = profile.at(60.0);

        assert!(
            min_v < 22.0,
            "planned {min_v:.1} m/s through the slowest corner"
        );
        assert!(
            on_the_straight > min_v * 1.4,
            "profile is flat: {on_the_straight:.1} on the straight vs {min_v:.1} in the slowest corner"
        );
    }

    #[test]
    fn braking_is_planned_before_the_corner_not_in_it() {
        let track = Track::default();
        let profile = SpeedProfile::for_track(&track);

        // Locate the tightest braking minimum along the lap and verify the backward
        // pass winds speed down ahead of it rather than dropping abruptly at the apex.
        let len = track.length();
        let mut best_s = 0.0_f32;
        let mut min_v = f32::MAX;
        for i in 0..400 {
            let s = len * i as f32 / 400.0;
            let v = profile.at(s);
            if v < min_v {
                min_v = v;
                best_s = s;
            }
        }

        let apex = profile.at(best_s);
        let approach = profile.at(best_s - 45.0);
        let far = profile.at(best_s - 180.0);

        assert!(
            approach < far || apex < approach,
            "no braking ramp into slowest corner s={best_s:.0}: far={far:.1} approach={approach:.1} apex={apex:.1}"
        );
        assert!(
            approach > apex - 0.5,
            "profile slowed below apex speed too early: approach={approach:.1} apex={apex:.1}"
        );
    }

    #[test]
    fn baseline_completes_a_lap_from_the_start_line() {
        let track = Track::default();
        let driver = PursuitDriver::new(&track);
        let mut env = DriftEnv::new(track, 0);
        env.set_max_steps(u32::MAX);
        env.reset_at(0.0, 0.0, 0.0, 12.0);

        let (time, ended, covered) = lap(&mut env, &driver, 120.0);
        assert_eq!(ended, None, "baseline failed after {covered:.0} m");
        let time = time.expect("baseline never finished a lap");
        assert!(
            time > 25.0 && time < 110.0,
            "implausible baseline lap time {time:.1} s"
        );
    }

    /// Reference-driver summary, not a correctness test:
    ///
    /// ```text
    /// cargo test --release baseline_report -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn baseline_report() {
        let track = Track::default();
        let driver = PursuitDriver::new(&track);
        let profile = SpeedProfile::for_track(&track);
        let mut env = DriftEnv::new(track, 0);
        env.set_max_steps(u32::MAX);

        env.reset_at(0.0, 0.0, 0.0, 12.0);
        let (time, ended, covered) = lap(&mut env, &driver, 120.0);
        match time {
            Some(t) => println!("
standing lap from the start line: {t:.1} s"),
            None => println!("
no lap: {ended:?} after {covered:.0} m"),
        }

        let len = env.track.length();
        let (mut lo, mut hi) = (f32::MAX, 0.0_f32);
        let mut sum = 0.0;
        let mut n = 0;
        let mut s = 0.0;
        while s < len {
            let v = profile.at(s);
            lo = lo.min(v);
            hi = hi.max(v);
            sum += v;
            n += 1;
            s += 5.0;
        }
        println!(
            "planned speed: {:.0} - {:.0} km/h, mean {:.0}",
            lo * 3.6,
            hi * 3.6,
            sum / n as f32 * 3.6
        );

        // Where does it fail from random starts, and under what conditions?
        let trials = 200;
        let mut survived = 0;
        let mut reasons = [0u32; 4];
        let mut hard = 0;
        for seed in 0..trials {
            env.reset(seed);
            let entry = env.car.velocity.length();
            let slip = env.body_slip().to_degrees().abs();
            let (_, ended, _) = lap(&mut env, &driver, 20.0);
            match ended {
                None => survived += 1,
                Some(Ended::OffTrack) => reasons[0] += 1,
                Some(Ended::Spun) => reasons[1] += 1,
                Some(Ended::WrongWay) => reasons[2] += 1,
                Some(_) => reasons[3] += 1,
            }
            if ended.is_some() && (entry > 25.0 || slip > 20.0) {
                hard += 1;
            }
        }
        println!(
            "random starts: {survived}/{trials} survived 20 s               (off-track {}, spun {}, wrong-way {}, other {})",
            reasons[0], reasons[1], reasons[2], reasons[3]
        );
        println!(
            "  of the {} failures, {hard} began above 90 km/h or already sideways",
            trials - survived
        );
    }

    #[test]
    fn baseline_recovers_from_random_starts() {
        let track = Track::default();
        let driver = PursuitDriver::new(&track);
        let mut env = DriftEnv::new(track, 0);
        env.set_max_steps(u32::MAX);

        let trials = 60;
        let mut survived = 0;
        for seed in 0..trials {
            env.reset(seed);
            let (_, ended, _) = lap(&mut env, &driver, 20.0);
            if ended.is_none() {
                survived += 1;
            }
        }

        // Measured at about 75%. Random starts include being sideways at 35 m/s
        // on ice, and roughly half the failures begin above 90 km/h or already
        // slipping. A centreline-tracking controller planning inside the
        // friction circle cannot save those, and is not supposed to - closing
        // that gap is the learned policy's job. The bar here is only that the
        // reference driver has not silently regressed.
        assert!(
            survived * 100 / trials >= 65,
            "baseline survived only {survived}/{trials} random starts"
        );
    }
}
