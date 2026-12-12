//! Autonomous Rallycross Drift Pilot powered by an RL-trained Neural Policy
//! operating strictly on onboard sensors:
//! - Forward hood camera pixels ([`CameraFrame`])
//! - 6-DOF CG IMU ([`ImuSample`])
//! - Onboard CAN-bus / ECU sensors ([`VehicleSensors`]: 4 wheel speeds, rack steer
//!   angle, engine RPM, engine torque, gear, pedals)
//!
//! **Zero ESP, zero hardcoded ice torque capping, zero stability-control hacks,
//! and zero map/GPS access.** All steering, throttle modulation on ice, braking,
//! drifting, and countersteering emerge directly from the RL-trained neural
//! network weights ([`NeuralPolicy`]).

use crate::camera::{CameraFrame, ImuSample, VehicleSensors};
use crate::env::Action;
use crate::physics::SurfaceType;
use crate::policy::{build_sensor_obs, NeuralPolicy};
use crate::vision::{perceive_road, RoadPerception, TemporalRoadTracker, VisualInertialEstimator};
use crate::vision_net::RoadVisionNet;

/// Live diagnostic state exposed by [`DriftPilot`] for the HUD & Tesla FSD
/// visualization. Everything here is derived purely from onboard sensors.
#[derive(Clone, Debug, Default)]
pub struct PilotTelemetry {
    pub est_speed_kmh: f32,
    pub est_slip_deg: f32,
    pub est_mu: f32,
    pub flow_confidence: f32,
    pub vision_valid: bool,
    pub vision_visibility: f32,
    pub road_offset_m: f32,
    pub peak_curvature: f32,
    pub target_speed_kmh: f32,
    pub desired_slip_deg: f32,
    pub near_surface: SurfaceType,
    pub ahead_surface: SurfaceType,
    pub drifting: bool,
    pub handbrake_pulse: bool,
    pub neural_active: bool,
    pub last_action: Action,
}

/// Autonomous Camera + 6-DOF IMU + CAN-bus Neural Drift Pilot.
pub struct DriftPilot {
    policy: NeuralPolicy,
    vision_net: Option<RoadVisionNet>,
    vio: VisualInertialEstimator,
    temporal_road: TemporalRoadTracker,
    last_road: RoadPerception,
    prev_center_px: Option<f32>,
    lost_vision_s: f32,
    /// Latest sensor-only telemetry snapshot.
    pub telemetry: PilotTelemetry,
}

impl Default for DriftPilot {
    fn default() -> Self {
        Self::new()
    }
}

impl DriftPilot {
    pub fn new() -> Self {
        Self::with_policy(NeuralPolicy::trained())
    }

    pub fn with_policy(policy: NeuralPolicy) -> Self {
        Self {
            policy,
            vision_net: RoadVisionNet::try_load_trained(),
            vio: VisualInertialEstimator::new(),
            temporal_road: TemporalRoadTracker::new(),
            last_road: RoadPerception::default(),
            prev_center_px: None,
            lost_vision_s: 0.0,
            telemetry: PilotTelemetry {
                neural_active: true,
                ..PilotTelemetry::default()
            },
        }
    }

    pub fn reset(&mut self) {
        self.vio.reset();
        self.temporal_road.reset();
        self.last_road = RoadPerception::default();
        self.prev_center_px = None;
        self.lost_vision_s = 0.0;
        self.telemetry = PilotTelemetry {
            neural_active: true,
            ..PilotTelemetry::default()
        };
    }

    /// Read-only access to the camera model's latest estimated track corridor
    /// (used by the Tesla FSD 3D AR & BEV on-screen visualization).
    #[inline]
    pub fn last_road(&self) -> &RoadPerception {
        &self.last_road
    }

    /// Read-only access to the onboard Visual-Inertial Odometry state.
    #[inline]
    pub fn vio(&self) -> &VisualInertialEstimator {
        &self.vio
    }

    /// Computes one raw control action using **ONLY** the hood camera RGB frame,
    /// 6-DOF CG IMU reading, and onboard CAN-bus vehicle sensors.
    ///
    /// No ESP, no hardcoded torque caps, no post-hoc countersteer override:
    /// the trained neural policy maps the 40 sensor features straight to
    /// `[steer, throttle, brake, handbrake]`.
    pub fn step(
        &mut self,
        frame: &CameraFrame,
        imu: &ImuSample,
        veh: &VehicleSensors,
        dt: f32,
    ) -> Action {
        let dt = dt.clamp(1e-4, 0.1);

        // 1. Visual road corridor, 3D elevation y(z), curvature & surface perception
        //    from windshield camera pixels using RoadVisionNet v2 (CoordConv + ResNet),
        //    then fused temporally via odometry-warped BEV history (strictly sensor-only!).
        let raw_road = if let Some(ref vnet) = self.vision_net {
            vnet.predict(frame, self.vio.g_up_body)
        } else {
            perceive_road(frame, self.vio.g_up_body, self.prev_center_px)
        };
        if raw_road.valid {
            self.lost_vision_s = 0.0;
            let fused = self
                .temporal_road
                .fuse(&raw_road, self.vio.vel_body, imu.gyro_body, dt);
            if let Some(first) = fused.samples.first() {
                let f = frame.config.focal_px();
                let u_est = 0.5 * frame.config.width as f32 - f * (first.x / first.z.max(2.0));
                self.prev_center_px = Some(u_est.clamp(12.0, (frame.config.width - 12) as f32));
            }
            self.last_road = fused;
        } else {
            self.lost_vision_s += dt;
            self.prev_center_px = None;
        }

        // 2. Visual-Inertial + CAN-bus Wheel-Encoder Odometry Fusion
        self.vio.update(frame, imu, &self.last_road, dt);
        self.vio.fuse_wheel_odometry(veh, dt);

        // 3. Neural Policy Forward Pass (40 onboard sensor features -> raw Action)
        let obs = build_sensor_obs(&self.last_road, imu, veh, &self.vio);
        let action = self.policy.act(&obs);

        let speed = self.vio.speed();
        let beta = self.vio.body_slip_rad();
        let drifting = beta.abs() > 7.5_f32.to_radians() && speed > 6.5;

        self.telemetry = PilotTelemetry {
            est_speed_kmh: speed * 3.6,
            est_slip_deg: beta.to_degrees(),
            est_mu: self.vio.est_mu,
            flow_confidence: self.vio.flow_confidence,
            vision_valid: self.last_road.valid && self.lost_vision_s < 0.25,
            vision_visibility: self.last_road.visibility,
            road_offset_m: -self.last_road.road_center_x,
            peak_curvature: self.last_road.peak_curvature,
            target_speed_kmh: speed * 3.6,
            desired_slip_deg: 0.0,
            near_surface: self.last_road.near_surface,
            ahead_surface: self.last_road.ahead_surface,
            drifting,
            handbrake_pulse: action.handbrake,
            neural_active: true,
            last_action: action,
        };

        action
    }
}

// ---------------------------------------------------------------------------
// Tests — Strictly Sensor-Only Verification (Default + Unseen Procedural Tracks)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{
        render_hood_camera, sample_imu, sample_vehicle_sensors, CameraConfig,
    };
    use crate::env::{Action, DriftEnv, Ended, CONTROL_DT};
    use crate::track::Track;

    struct LapResult {
        completed_lap: bool,
        ended: Option<Ended>,
        lap_time_s: f32,
        distance_m: f32,
        max_slip_deg: f32,
        drift_ticks: u32,
        mean_speed_err_mps: f32,
    }

    fn run_sensor_only_lap(track: Track, budget_s: f32) -> LapResult {
        let lap_len = track.length();
        let mut env = DriftEnv::new(track, 0);
        env.set_max_steps(u32::MAX);
        env.reset_at(0.0, 0.0, 0.0, 6.0);

        let cfg = CameraConfig::default();
        let mut pilot = DriftPilot::new();

        let mut max_slip_deg = 0.0_f32;
        let mut drift_ticks = 0u32;
        let mut total_ticks = 0u32;
        let mut speed_err_sum = 0.0_f32;

        loop {
            // ONLY camera pixels + 6-DOF IMU + CAN-bus vehicle sensors cross the boundary!
            let frame = render_hood_camera(&env.track, &env.transform, &cfg);
            let imu = sample_imu(&env.car, &env.transform);
            let veh = sample_vehicle_sensors(&env.car);

            let action = pilot.step(&frame, &imu, &veh, CONTROL_DT);
            let step = env.step(action);

            total_ticks += 1;
            let true_speed = step.info.speed;
            let est_speed = pilot.telemetry.est_speed_kmh / 3.6;
            speed_err_sum += (true_speed - est_speed).abs();

            let abs_slip = step.info.body_slip_deg.abs();
            if abs_slip > max_slip_deg {
                max_slip_deg = abs_slip;
            }
            if abs_slip > 8.0 && true_speed > 7.0 {
                drift_ticks += 1;
            }

            if step.info.total_progress >= lap_len {
                return LapResult {
                    completed_lap: true,
                    ended: None,
                    lap_time_s: step.info.elapsed,
                    distance_m: step.info.total_progress,
                    max_slip_deg,
                    drift_ticks,
                    mean_speed_err_mps: speed_err_sum / total_ticks as f32,
                };
            }
            if let Some(end) = step.ended {
                return LapResult {
                    completed_lap: false,
                    ended: Some(end),
                    lap_time_s: step.info.elapsed,
                    distance_m: step.info.total_progress,
                    max_slip_deg,
                    drift_ticks,
                    mean_speed_err_mps: speed_err_sum / total_ticks.max(1) as f32,
                };
            }
            if step.info.elapsed >= budget_s {
                return LapResult {
                    completed_lap: false,
                    ended: None,
                    lap_time_s: step.info.elapsed,
                    distance_m: step.info.total_progress,
                    max_slip_deg,
                    drift_ticks,
                    mean_speed_err_mps: speed_err_sum / total_ticks.max(1) as f32,
                };
            }
        }
    }

    #[test]
    fn vio_recovers_known_forward_speed_from_camera_and_imu() {
        let mut env = DriftEnv::new(Track::default(), 0);
        env.reset_at(20.0, 0.0, 0.0, 20.0);
        let cfg = CameraConfig::default();
        let mut vio = VisualInertialEstimator::new();

        for _ in 0..30 {
            let frame = render_hood_camera(&env.track, &env.transform, &cfg);
            let imu = sample_imu(&env.car, &env.transform);
            let road = perceive_road(&frame, vio.g_up_body, None);
            vio.update(&frame, &imu, &road, CONTROL_DT);
            env.step(Action {
                throttle: 0.3,
                ..Action::default()
            });
        }
        let true_v = env.car.velocity.length();
        assert!(
            (vio.speed() - true_v).abs() < 3.0,
            "VIO failed to converge on rolling 20 m/s start: est={:.2} vs true={:.2}",
            vio.speed(),
            true_v
        );
    }

    #[test]
    fn vision_detects_all_three_surfaces_from_camera_pixels() {
        let track = Track::default();
        let cfg = CameraConfig::default();

        for expected in [SurfaceType::Asphalt, SurfaceType::Gravel, SurfaceType::SnowIce] {
            let mut found_s = None;
            let n = 180;
            for i in 0..n {
                let s = track.length() * i as f32 / n as f32;
                let a = track.at_s(s);
                let b = track.at_s(s + 12.0);
                if a.surface == expected && b.surface == expected {
                    found_s = Some(s);
                    break;
                }
            }
            let s = found_s.expect("surface not present on default track");
            let mut env = DriftEnv::new(Track::default(), 0);
            env.reset_at(s, 0.0, 0.0, 10.0);

            let frame = render_hood_camera(&env.track, &env.transform, &cfg);
            let imu = sample_imu(&env.car, &env.transform);
            let road = perceive_road(&frame, imu.accel_body.normalize(), None);
            assert!(road.valid, "vision failed to find road on {expected:?} at s={s:.0}");
            assert_eq!(
                road.near_surface, expected,
                "expected {expected:?} at s={s:.0}, vision saw {:?}",
                road.near_surface
            );
        }
    }

    #[test]
    fn sensor_only_pilot_completes_and_drifts_the_default_circuit() {
        let res = run_sensor_only_lap(Track::default(), 110.0);
        assert!(
            res.completed_lap,
            "neural camera+IMU+CAN pilot failed on default track: ended={:?} after {:.1} m in {:.1} s (max slip {:.1} deg, mean speed err {:.2} m/s)",
            res.ended, res.distance_m, res.lap_time_s, res.max_slip_deg, res.mean_speed_err_mps
        );
        assert!(
            res.max_slip_deg > 10.0,
            "pilot completed lap in {:.1} s but did not drift (max slip only {:.1} deg)",
            res.lap_time_s,
            res.max_slip_deg
        );
        assert!(
            res.mean_speed_err_mps < 4.5,
            "VIO speed estimation error too high: {:.2} m/s",
            res.mean_speed_err_mps
        );
    }

    #[test]
    fn sensor_only_pilot_drifts_unseen_procedural_tracks() {
        // Held-out unseen procedural mixed-surface circuits (NEVER seen in training!)
        let seeds = [1u64, 2, 3, 5, 7];
        let mut completed = 0usize;
        let mut summary = String::new();

        for &seed in &seeds {
            let track = Track::generate(seed);
            let len = track.length();
            let res = run_sensor_only_lap(track, 130.0);
            summary.push_str(&format!(
                "\n  seed {seed} ({len:.0}m): done={} t={:.1}s dist={:.0}m max_slip={:.1}deg drift_ticks={} vio_err={:.2}m/s end={:?}",
                res.completed_lap, res.lap_time_s, res.distance_m, res.max_slip_deg, res.drift_ticks, res.mean_speed_err_mps, res.ended
            ));
            if res.completed_lap {
                completed += 1;
            }
        }

        assert!(
            completed >= 4,
            "neural camera+IMU+CAN pilot completed only {completed}/{} unseen procedural tracks:{summary}",
            seeds.len()
        );
    }
}
