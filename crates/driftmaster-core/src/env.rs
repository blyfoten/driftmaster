//! Headless training environment.
//!
//! Wraps the solver in the loop an RL algorithm expects - `reset` to a
//! randomised initial condition, `step` an action, get an observation and a
//! reward - with no Bevy app, no window and no wall clock. The whole thing is
//! deterministic given a seed, so an episode that produces something odd can be
//! replayed exactly.
//!
//! Three decisions here are load-bearing:
//!
//! - **Control runs at 50 Hz over 6 solver sub-steps.** The solver needs 300 Hz
//!   for the tyre/wheel-spin loop, but a policy acting that fast would be six
//!   times the samples for no extra information and would make credit
//!   assignment much harder.
//! - **Steering goes through `apply_steer_input`.** The agent moves the same
//!   rate-limited rack a human moves, rather than writing the road-wheel angle
//!   directly, so what it learns transfers to the actual game.
//! - **Reward is centreline progress, not drift angle.** Rewarding slip
//!   directly produces slow showboating. Drifting emerges here wherever
//!   drifting is the fast way round.

use glam::{Quat, Vec2, Vec3};

use crate::math::Transform;

use crate::physics::{self, apply_steer_input, SurfaceType, Vehicle, GRAVITY, PHYSICS_DT};
use crate::track::{Track, TrackPoint};

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/// Solver sub-steps per control tick (300 Hz physics, 50 Hz control).
pub const SUBSTEPS: u32 = 6;
/// Seconds per control tick.
pub const CONTROL_DT: f32 = PHYSICS_DT * SUBSTEPS as f32;

/// Distances ahead of the car (m) at which the centreline is sampled. Spacing
/// widens with distance: the near field decides what to do now, the far field
/// only has to say what is coming.
pub const LOOKAHEAD: [f32; 12] = [
    5.0, 10.0, 15.0, 21.0, 28.0, 36.0, 46.0, 58.0, 72.0, 88.0, 105.0, 125.0,
];
/// Values emitted per lookahead sample.
const PER_LOOKAHEAD: usize = 6;
/// Scalars emitted before the lookahead block.
const SCALARS: usize = 39;
/// Length of an observation vector.
pub const OBS_LEN: usize = SCALARS + LOOKAHEAD.len() * PER_LOOKAHEAD;

/// Reward per metre of centreline progress. The workhorse term.
const W_PROGRESS: f32 = 1.0;
/// Penalty per metre-squared past the road edge, so running a wheel wide is
/// cheap and leaving the circuit is not.
const W_OFF_TRACK: f32 = 0.5;
/// Penalty on control movement per tick, which is what stops the policy
/// chattering the controls at 50 Hz.
const W_JERK: f32 = 0.02;
/// One-off penalty for ending an episode in failure.
const CRASH_PENALTY: f32 = 20.0;

/// Metres past the road edge before the episode is over.
const OFF_TRACK_LIMIT: f32 = 8.0;
/// Body slip magnitude (deg) counted as spun rather than drifting.
const SPIN_LIMIT_DEG: f32 = 110.0;
/// Consecutive ticks travelling backwards before terminating (0.6 s).
const WRONG_WAY_TICKS: u32 = 30;
/// Consecutive ticks below `STALL_SPEED` before terminating (3 s).
const STALL_TICKS: u32 = 150;
const STALL_SPEED: f32 = 1.0;

// ---------------------------------------------------------------------------
// Deterministic RNG
// ---------------------------------------------------------------------------

/// SplitMix64. Reproducibility across platforms and toolchains matters more
/// here than statistical perfection, and it avoids a dependency.
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

// ---------------------------------------------------------------------------
// Action / result
// ---------------------------------------------------------------------------

/// What the driver asks for on one control tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Action {
    /// Steering input in `[-1, 1]`, positive left.
    pub steer: f32,
    /// Throttle in `[0, 1]`.
    pub throttle: f32,
    /// Brake in `[0, 1]`.
    pub brake: f32,
    /// Handbrake, which locks the rear axle.
    pub handbrake: bool,
}

/// Why an episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    /// Left the road envelope.
    OffTrack,
    /// Spun: pointing far away from where it is actually going.
    Spun,
    /// Travelling backwards round the lap.
    WrongWay,
    /// Sat still long enough to count as beached.
    Stalled,
    /// Hit the step budget. Not a failure - bootstrap the value function here.
    TimeLimit,
}

impl Ended {
    /// Whether the ending is the agent's fault. A time limit is not.
    pub fn is_failure(&self) -> bool {
        !matches!(self, Ended::TimeLimit)
    }
}

/// Diagnostics for one tick. None of this belongs in the observation - it is
/// for logging, and for working out why a policy behaves the way it does.
#[derive(Clone, Copy, Debug, Default)]
pub struct Info {
    /// Centreline progress this tick (m); negative when going backwards.
    pub progress: f32,
    /// Total centreline progress this episode (m).
    pub total_progress: f32,
    pub speed: f32,
    /// Signed offset from the centreline (m), positive left.
    pub lateral: f32,
    /// Metres past the road edge; zero while on the road.
    pub off_track: f32,
    pub body_slip_deg: f32,
    pub surface: SurfaceType,
    pub elapsed: f32,
}

/// The outcome of one control tick.
#[derive(Clone, Debug)]
pub struct Step {
    pub obs: [f32; OBS_LEN],
    pub reward: f32,
    /// Set when the episode is over; `Ended::is_failure` separates a crash from
    /// simply running out of budget.
    pub ended: Option<Ended>,
    pub info: Info,
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// One independent driving environment: a circuit, a car, and the episode
/// bookkeeping around them.
pub struct DriftEnv {
    pub track: Track,
    pub car: Vehicle,
    pub transform: Transform,

    rng: Rng,
    prev_action: Action,
    prev_s: f32,
    total_progress: f32,
    elapsed: f32,
    steps: u32,
    max_steps: u32,
    wrong_way: u32,
    stalled: u32,
}

impl Default for DriftEnv {
    fn default() -> Self {
        Self::new(Track::default(), 0)
    }
}

impl DriftEnv {
    /// Builds an environment on `track`, seeded and already reset.
    pub fn new(track: Track, seed: u64) -> Self {
        let mut env = DriftEnv {
            track,
            car: Vehicle::rally_default(),
            transform: Transform::IDENTITY,
            rng: Rng::new(seed),
            prev_action: Action::default(),
            prev_s: 0.0,
            total_progress: 0.0,
            elapsed: 0.0,
            steps: 0,
            max_steps: (60.0 / CONTROL_DT) as u32,
            wrong_way: 0,
            stalled: 0,
        };
        env.reset(seed);
        env
    }

    /// Control ticks allowed before the episode is truncated.
    pub fn set_max_steps(&mut self, steps: u32) {
        self.max_steps = steps;
    }

    /// Drops the car somewhere random on the lap and returns the first
    /// observation.
    ///
    /// Randomising the start is what stops a policy memorising one racing line
    /// from one grid slot: it has to be able to recover from anywhere on the
    /// road, pointed any plausible way, at any speed.
    pub fn reset(&mut self, seed: u64) -> [f32; OBS_LEN] {
        self.rng = Rng::new(seed);
        let s = self.rng.range(0.0, self.track.length());
        let lateral_frac = self.rng.range(-0.4, 0.4);
        let heading_err = self.rng.range(-0.44, 0.44);
        let speed = self.rng.range(0.0, 35.0);
        self.reset_at(s, lateral_frac, heading_err, speed)
    }

    /// Reset to an exact initial condition rather than a random one.
    ///
    /// `lateral_frac` is a fraction of the road width (0 is the centreline,
    /// +/-0.5 the edges, positive left), `heading_err` is radians off the road
    /// direction (positive pointing left) and `speed` is m/s. Evaluation runs
    /// want this so that lap times are comparable between policies.
    pub fn reset_at(
        &mut self,
        s: f32,
        lateral_frac: f32,
        heading_err: f32,
        speed: f32,
    ) -> [f32; OBS_LEN] {
        let p = self.track.at_s(s);

        let lateral = lateral_frac * p.width;
        let left = Vec2::new(p.tangent.y, -p.tangent.x);
        let x = p.pos.x + left.x * lateral;
        let z = p.pos.z + left.y * lateral;
        let yaw = p.tangent.x.atan2(p.tangent.y) + heading_err;

        self.car = Vehicle::rally_default();
        self.car.powertrain.gear =
            (1 + (speed / 11.0) as i32).min(self.car.powertrain.top_gear());

        self.transform = Transform::from_xyz(x, self.track.height(x, z) + 0.55, z)
            .with_rotation(Quat::from_rotation_y(yaw));

        // Spin the wheels up to match, or the first tick is one huge slip
        // transient that has nothing to do with the policy.
        self.car.velocity = (self.transform.rotation * Vec3::Z) * speed;
        for w in self.car.wheels.iter_mut() {
            w.spin = speed / w.radius;
        }

        // Let the suspension settle, so the first observation is the car rather
        // than a spawn transient.
        for _ in 0..(0.15 / PHYSICS_DT) as u32 {
            physics::step(&mut self.car, &mut self.transform, &self.track, PHYSICS_DT);
        }

        self.prev_action = Action::default();
        self.prev_s = self
            .track
            .locate(self.transform.translation.x, self.transform.translation.z)
            .s;
        self.total_progress = 0.0;
        self.elapsed = 0.0;
        self.steps = 0;
        self.wrong_way = 0;
        self.stalled = 0;

        self.observe()
    }

    /// Applies one action and advances the solver by one control tick.
    pub fn step(&mut self, action: Action) -> Step {
        self.car.throttle = action.throttle.clamp(0.0, 1.0);
        self.car.brake = action.brake.clamp(0.0, 1.0);
        self.car.handbrake = action.handbrake;

        for _ in 0..SUBSTEPS {
            apply_steer_input(&mut self.car, action.steer, PHYSICS_DT);
            physics::step(&mut self.car, &mut self.transform, &self.track, PHYSICS_DT);
        }

        self.steps += 1;
        self.elapsed += CONTROL_DT;

        let pos = self.transform.translation;
        let p = self.track.locate(pos.x, pos.z);
        let progress = self.track.delta_s(self.prev_s, p.s);
        self.prev_s = p.s;
        self.total_progress += progress;

        let speed = self.car.velocity.length();
        let off_track = (p.lateral.abs() - p.width * 0.5).max(0.0);
        let body_slip_deg = self.body_slip().to_degrees();

        // --- termination --------------------------------------------------
        self.wrong_way = if progress < -0.02 && speed > 4.0 {
            self.wrong_way + 1
        } else {
            0
        };
        self.stalled = if speed < STALL_SPEED { self.stalled + 1 } else { 0 };

        let ended = if off_track > OFF_TRACK_LIMIT {
            Some(Ended::OffTrack)
        } else if body_slip_deg.abs() > SPIN_LIMIT_DEG
            && speed > 3.0
            && self.car.powertrain.gear >= 0
        {
            // Reversing is ~180 deg of body slip too, so without the gear guard
            // a car in reverse reads as spun and WrongWay never fires. A spin is
            // travelling backwards while still in a forward gear.
            Some(Ended::Spun)
        } else if self.wrong_way >= WRONG_WAY_TICKS {
            Some(Ended::WrongWay)
        } else if self.stalled >= STALL_TICKS {
            Some(Ended::Stalled)
        } else if self.steps >= self.max_steps {
            Some(Ended::TimeLimit)
        } else {
            None
        };

        // --- reward -------------------------------------------------------
        let jerk = (action.steer - self.prev_action.steer).abs()
            + (action.throttle - self.prev_action.throttle).abs()
            + (action.brake - self.prev_action.brake).abs();

        let mut reward =
            W_PROGRESS * progress - W_OFF_TRACK * off_track * off_track - W_JERK * jerk;
        if ended.is_some_and(|e| e.is_failure()) {
            reward -= CRASH_PENALTY;
        }

        self.prev_action = action;

        Step {
            obs: self.observe_from(&p),
            reward,
            ended,
            info: Info {
                progress,
                total_progress: self.total_progress,
                speed,
                lateral: p.lateral,
                off_track,
                body_slip_deg,
                surface: p.surface,
                elapsed: self.elapsed,
            },
        }
    }

    /// Chassis side-slip: the angle between where the car points and where it
    /// is actually going. Positive is sliding to the left.
    pub fn body_slip(&self) -> f32 {
        let v = self.transform.rotation.inverse() * self.car.velocity;
        if v.length() > 0.5 {
            (-v.x).atan2(v.z)
        } else {
            0.0
        }
    }
}

impl DriftEnv {
    /// Builds the observation vector.
    ///
    /// Everything is expressed in the car's own frame and roughly unit-scaled.
    /// The body frame is what makes the policy invariant to where on the map it
    /// happens to be, which is the whole point of training on random starts and
    /// random layouts.
    pub fn observe(&self) -> [f32; OBS_LEN] {
        let pos = self.transform.translation;
        self.observe_from(&self.track.locate(pos.x, pos.z))
    }

    /// As [`DriftEnv::observe`], but reusing a localisation the caller already
    /// has. `locate` is one of the more expensive things in the step loop, so
    /// `step` computes it once and shares it rather than paying twice.
    fn observe_from(&self, here: &TrackPoint) -> [f32; OBS_LEN] {
        let mut buf = [0.0_f32; OBS_LEN];
        let mut n = 0usize;

        // Non-finite values would poison a network silently; clamp them here
        // where it is cheap to notice rather than three layers deep.
        fn put(buf: &mut [f32; OBS_LEN], n: &mut usize, v: f32) {
            buf[*n] = if v.is_finite() { v } else { 0.0 };
            *n += 1;
        }

        let inv_rot = self.transform.rotation.inverse();
        let pos = self.transform.translation;

        // --- proprioception (34) ------------------------------------------
        let v_body = inv_rot * self.car.velocity / 40.0;
        put(&mut buf, &mut n, v_body.x);
        put(&mut buf, &mut n, v_body.y);
        put(&mut buf, &mut n, v_body.z);

        let w_body = inv_rot * self.car.angular_velocity / 3.0;
        put(&mut buf, &mut n, w_body.x);
        put(&mut buf, &mut n, w_body.y);
        put(&mut buf, &mut n, w_body.z);

        // Specific force, the same quantity the IMU reports.
        let a_body = inv_rot * (self.car.linear_accel + Vec3::Y * GRAVITY) / GRAVITY;
        put(&mut buf, &mut n, a_body.x);
        put(&mut buf, &mut n, a_body.y);
        put(&mut buf, &mut n, a_body.z);

        put(&mut buf, &mut n, self.car.steering_angle / physics::MAX_STEER_LOCK);

        // sin/cos rather than the raw angle, so the wrap at +/-pi is not a cliff.
        let slip = self.body_slip();
        put(&mut buf, &mut n, slip.sin());
        put(&mut buf, &mut n, slip.cos());

        put(
            &mut buf,
            &mut n,
            self.car.powertrain.rpm / self.car.powertrain.redline_rpm,
        );
        put(
            &mut buf,
            &mut n,
            self.car.powertrain.gear as f32 / self.car.powertrain.top_gear() as f32,
        );

        // Per-corner tyre state. Slip ratio and slip angle against the measured
        // acceleration are what let a recurrent policy infer the grip it cannot
        // see - this block is the friction estimator's raw material.
        let fz_ref = self.car.static_corner_load();
        for w in &self.car.wheels {
            put(&mut buf, &mut n, w.slip_ratio);
        }
        for w in &self.car.wheels {
            put(&mut buf, &mut n, w.slip_angle);
        }
        for w in &self.car.wheels {
            put(&mut buf, &mut n, w.load / fz_ref);
        }
        for w in &self.car.wheels {
            put(&mut buf, &mut n, w.compression / w.travel);
        }

        put(&mut buf, &mut n, self.prev_action.steer);
        put(&mut buf, &mut n, self.prev_action.throttle);
        put(&mut buf, &mut n, self.prev_action.brake);
        put(
            &mut buf,
            &mut n,
            if self.prev_action.handbrake { 1.0 } else { 0.0 },
        );

        // --- where we are on the road (5) ---------------------------------
        put(&mut buf, &mut n, here.lateral / (here.width * 0.5));

        let fwd = self.transform.rotation * Vec3::Z;
        let f2 = Vec2::new(fwd.x, fwd.z).normalize_or_zero();
        let left_t = Vec2::new(here.tangent.y, -here.tangent.x);
        let heading_err = f2.dot(left_t).atan2(f2.dot(here.tangent));
        put(&mut buf, &mut n, heading_err.sin());
        put(&mut buf, &mut n, heading_err.cos());

        put(&mut buf, &mut n, here.curvature * 20.0);
        put(&mut buf, &mut n, here.surface.friction_coefficient());

        // --- the road ahead (12 x 6) --------------------------------------
        // Body-frame offsets, so "the road bends left in 30 m" looks the same
        // wherever on the circuit it happens.
        for d in LOOKAHEAD {
            let a: TrackPoint = self.track.at_s(here.s + d);
            let rel = inv_rot * (a.pos - pos);
            put(&mut buf, &mut n, rel.x / 100.0);
            put(&mut buf, &mut n, rel.z / 100.0);
            put(&mut buf, &mut n, rel.y / 10.0);
            put(&mut buf, &mut n, a.curvature * 20.0);
            put(&mut buf, &mut n, a.width / 20.0);
            put(&mut buf, &mut n, a.surface.friction_coefficient());
        }

        debug_assert_eq!(n, OBS_LEN, "observation writer filled {n} of {OBS_LEN}");
        buf
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> DriftEnv {
        DriftEnv::new(Track::default(), 1)
    }

    /// Straight and flat out, from the centreline pointing down the road.
    fn drive(env: &mut DriftEnv, ticks: u32, action: Action) -> Step {
        let mut last = env.step(action);
        for _ in 1..ticks {
            last = env.step(action);
        }
        last
    }

    #[test]
    fn observation_is_complete_and_finite() {
        let mut e = env();
        for seed in 0..24 {
            let obs = e.reset(seed);
            assert_eq!(obs.len(), OBS_LEN);
            for (i, v) in obs.iter().enumerate() {
                assert!(v.is_finite(), "obs[{i}] = {v} on seed {seed}");
                assert!(v.abs() < 50.0, "obs[{i}] = {v} is wildly out of scale");
            }
        }
    }

    #[test]
    fn a_seed_reproduces_its_episode_exactly() {
        let mut a = env();
        let mut b = env();
        let first = a.reset(7);
        assert_eq!(first, b.reset(7), "reset diverged for the same seed");

        let action = Action { steer: 0.3, throttle: 0.8, brake: 0.0, handbrake: false };
        for tick in 0..120 {
            let sa = a.step(action);
            let sb = b.step(action);
            assert_eq!(sa.obs, sb.obs, "observations diverged at tick {tick}");
            assert_eq!(sa.reward, sb.reward, "reward diverged at tick {tick}");
        }
    }

    #[test]
    fn different_seeds_start_somewhere_else() {
        let mut e = env();
        let a = e.reset(1);
        let b = e.reset(2);
        assert_ne!(a, b, "two seeds produced identical starts");
    }

    #[test]
    fn random_spawns_land_on_the_road_facing_roughly_forwards() {
        let mut e = env();
        for seed in 0..200 {
            e.reset(seed);
            let pos = e.transform.translation;
            let p = e.track.locate(pos.x, pos.z);

            assert!(
                p.lateral.abs() <= p.width * 0.5,
                "seed {seed} spawned {:.1} m off centre on a {:.1} m road",
                p.lateral,
                p.width
            );

            // Settling must not have dropped the car through the surface.
            let ground = e.track.height(pos.x, pos.z);
            assert!(
                pos.y > ground - 0.1 && pos.y < ground + 2.0,
                "seed {seed} settled at y={:.2} over ground {ground:.2}",
                pos.y
            );
        }
    }

    #[test]
    fn driving_forward_earns_reward_and_going_nowhere_does_not() {
        let mut e = env();

        // From the centreline, pointing down the road, at a speed the car can
        // hold: two seconds of throttle should make real progress.
        e.reset_at(120.0, 0.0, 0.0, 18.0);
        let moving = drive(&mut e, 100, Action { throttle: 0.7, ..Action::default() });
        assert!(
            moving.info.total_progress > 20.0,
            "only made {:.1} m in 2 s",
            moving.info.total_progress
        );

        // Sitting still with no input earns essentially nothing.
        e.reset_at(120.0, 0.0, 0.0, 0.0);
        let parked = drive(&mut e, 100, Action::default());
        assert!(
            parked.info.total_progress.abs() < 2.0,
            "a parked car moved {:.1} m",
            parked.info.total_progress
        );
    }

    #[test]
    fn holding_the_brake_at_a_standstill_engages_reverse() {
        // The brake axis is not a pure brake: held at rest past REVERSE_DWELL it
        // becomes reverse throttle, which is the game's control scheme. Pinned
        // here because it makes the action space mode-switching, and a policy
        // that stalls on the brakes will start travelling backwards.
        let mut e = env();
        e.reset_at(120.0, 0.0, 0.0, 0.0);
        let s = drive(&mut e, 100, Action { brake: 1.0, ..Action::default() });

        assert!(
            s.info.total_progress < -3.0,
            "expected to reverse, moved {:.1} m",
            s.info.total_progress
        );
        assert!(e.car.powertrain.gear < 0, "gearbox did not select reverse");
    }

    #[test]
    fn sustained_reverse_trips_the_wrong_way_guard() {
        let mut e = env();
        e.reset_at(120.0, 0.0, 0.0, 0.0);

        let mut ended = None;
        for _ in 0..400 {
            let s = e.step(Action { brake: 1.0, ..Action::default() });
            if let Some(reason) = s.ended {
                ended = Some(reason);
                break;
            }
        }
        assert_eq!(
            ended,
            Some(Ended::WrongWay),
            "driving backwards should end the episode"
        );
    }

    #[test]
    fn reward_tracks_progress_rather_than_slip() {
        // Two seconds of full throttle and lock on snow spins the car up into a
        // big slip angle while going nowhere. That must not out-earn a clean
        // run, or the policy learns to do donuts.
        let mut e = env();

        e.reset_at(120.0, 0.0, 0.0, 18.0);
        let clean: f32 = (0..100)
            .map(|_| e.step(Action { throttle: 0.7, ..Action::default() }).reward)
            .sum();

        e.reset_at(120.0, 0.0, 0.0, 18.0);
        let showboat: f32 = (0..100)
            .map(|_| {
                e.step(Action {
                    steer: 1.0,
                    throttle: 1.0,
                    handbrake: true,
                    ..Action::default()
                })
                .reward
            })
            .sum();

        assert!(
            clean > showboat,
            "sliding scored {showboat:.1} against {clean:.1} for driving"
        );
    }

    #[test]
    fn leaving_the_circuit_ends_the_episode() {
        let mut e = env();
        e.reset_at(120.0, 0.0, 0.0, 5.0);

        // Put the car well outside the road envelope and step once.
        e.transform.translation.x += 400.0;
        let s = e.step(Action::default());
        assert_eq!(s.ended, Some(Ended::OffTrack));
        assert!(s.ended.unwrap().is_failure());
        assert!(s.reward < -CRASH_PENALTY * 0.5, "no crash penalty: {}", s.reward);
    }

    #[test]
    fn the_step_budget_truncates_without_a_crash_penalty() {
        let mut e = env();
        e.set_max_steps(30);
        e.reset_at(120.0, 0.0, 0.0, 15.0);

        let mut ended = None;
        for _ in 0..40 {
            let s = e.step(Action { throttle: 0.4, ..Action::default() });
            if let Some(reason) = s.ended {
                // A time limit is not the agent's fault, so no penalty.
                if reason == Ended::TimeLimit {
                    assert!(s.reward > -1.0, "time limit was penalised: {}", s.reward);
                }
                ended = Some(reason);
                break;
            }
        }
        assert_eq!(ended, Some(Ended::TimeLimit));
    }

    #[test]
    fn steering_respects_the_shared_rate_limiter() {
        // One control tick of full lock must not exceed what the rack can slew,
        // or the agent is driving a car no human could.
        let mut e = env();
        e.reset_at(120.0, 0.0, 0.0, 20.0);
        assert_eq!(e.car.steering_angle, 0.0);

        e.step(Action { steer: 1.0, ..Action::default() });
        let reached = e.car.steering_angle.abs();
        let ceiling = physics::STEER_RATE * CONTROL_DT * 1.05;
        assert!(
            reached <= ceiling,
            "steer jumped to {reached:.4} rad in one tick (rack allows {ceiling:.4})"
        );
        assert!(reached > 0.0, "steering did not move at all");
    }

    /// Environment throughput, not a correctness test:
    ///
    /// ```text
    /// cargo test --release env_throughput_probe -- --ignored --nocapture
    /// ```
    ///
    /// This is the number that sizes a training run - it includes building the
    /// observation, which the raw solver probe in `physics` does not, and
    /// observation building is not free (one `locate` plus a centreline sample
    /// per lookahead point, every tick).
    #[test]
    #[ignore]
    fn env_throughput_probe() {
        use std::time::Instant;

        fn run(threads: usize, ticks: u32) -> f64 {
            let t0 = Instant::now();
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    std::thread::spawn(move || {
                        let mut e = DriftEnv::new(Track::default(), t as u64);
                        e.set_max_steps(u32::MAX);
                        let mut rng = Rng::new(t as u64);
                        let mut seed = 0u64;
                        for i in 0..ticks {
                            if i % 1500 == 0 {
                                seed += 1;
                                e.reset(seed);
                            }
                            let a = Action {
                                steer: rng.range(-0.6, 0.6),
                                throttle: rng.range(0.0, 1.0),
                                brake: 0.0,
                                handbrake: false,
                            };
                            if e.step(a).ended.is_some() {
                                seed += 1;
                                e.reset(seed);
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            (ticks as usize * threads) as f64 / t0.elapsed().as_secs_f64()
        }

        run(1, 20_000); // warm

        let ticks = 120_000;
        let single = run(1, ticks);
        println!("
1 thread : {single:>10.0} env steps/s  ({:.0}x realtime)", single * CONTROL_DT as f64);
        for threads in [2usize, 4, 8] {
            let total = run(threads, ticks);
            println!(
                "{threads} threads: {total:>10.0} env steps/s  ({:.2}x scaling, {:.0}x realtime)",
                total / single,
                total * CONTROL_DT as f64
            );
        }
        println!(
            "
100M env steps at the 8-thread rate: {:.1} min of pure simulation",
            100e6 / run(8, ticks) / 60.0
        );
    }

    #[test]
    fn survives_abusive_input_from_every_kind_of_start() {
        let mut e = env();
        for seed in 0..40 {
            e.reset(seed);
            let mut rng = Rng::new(seed ^ 0xABCD);
            for _ in 0..300 {
                let action = Action {
                    steer: rng.range(-1.5, 1.5),
                    throttle: rng.range(-0.5, 1.5),
                    brake: rng.range(-0.5, 1.5),
                    handbrake: rng.unit() > 0.8,
                };
                let s = e.step(action);
                assert!(s.reward.is_finite(), "non-finite reward on seed {seed}");
                assert!(
                    s.obs.iter().all(|v| v.is_finite()),
                    "non-finite observation on seed {seed}"
                );
                if s.ended.is_some() {
                    break;
                }
            }
        }
    }
}
