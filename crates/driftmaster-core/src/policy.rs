//! Pure-Rust Neural Network Policy for Sensor-Only Rallycross Drifting.
//!
//! Architecture: `48 -> 96 (tanh) -> 64 (tanh) -> 3` (`[steer, pedal, handbrake]`).
//!
//! All 48 input features come strictly from onboard vehicle sensors:
//! - Forward windshield camera pixels ([`RoadPerception`] from [`crate::vision_net::RoadVisionNet`] v2)
//! - 6-DOF CG IMU ([`ImuSample`])
//! - Onboard CAN-bus / ECU sensors ([`VehicleSensors`]: 4 wheel speeds, rack steer
//!   angle, engine RPM, engine torque, gear, current pedals)
//! - Onboard Visual-Inertial Odometry ([`VisualInertialEstimator`])
//!
//! Zero ESP, zero hardcoded ice torque caps, zero map/GPS access: the neural
//! weights themselves learn apex-cutting racing lines, high-speed tarmac pace,
//! early braking into Snow/Ice & downhill corners, active 4WD drifting, and
//! countersteering purely through RL training.

use crate::camera::{CameraConfig, ImuSample, VehicleSensors};
use crate::env::{Action, Rng};
use crate::math::Transform;
use crate::physics::{SurfaceType, GRAVITY};
use crate::track::Track;
use crate::vision::{RoadPerception, VisualInertialEstimator};
use crate::vision_net::{decode_road_prediction, ground_truth_road_target};

pub const OBS_DIM: usize = 48;
pub const H1_DIM: usize = 96;
pub const H2_DIM: usize = 64;
pub const ACT_DIM: usize = 3;

/// Fixed lookahead distances (m) sampled from RoadVisionNet v2's 90 m road corridor.
pub const CAM_LOOKAHEAD_Z: [f32; 8] = [6.0, 12.0, 19.0, 28.0, 39.0, 52.0, 66.0, 82.0];

/// Builds the 48-dimensional strictly onboard sensor observation vector.
pub fn build_sensor_obs(
    road: &RoadPerception,
    imu: &ImuSample,
    veh: &VehicleSensors,
    vio: &VisualInertialEstimator,
) -> [f32; OBS_DIM] {
    let mut o = [0.0_f32; OBS_DIM];
    let mut k = 0;

    // 1. 6-DOF CG IMU (6): [0..6]
    o[k] = (imu.accel_body.x / GRAVITY).clamp(-3.0, 3.0);
    o[k + 1] = ((imu.accel_body.y - GRAVITY) / GRAVITY).clamp(-3.0, 3.0);
    o[k + 2] = (imu.accel_body.z / GRAVITY).clamp(-3.0, 3.0);
    o[k + 3] = imu.gyro_body.x.clamp(-4.0, 4.0);
    o[k + 4] = imu.gyro_body.y.clamp(-4.0, 4.0);
    o[k + 5] = imu.gyro_body.z.clamp(-4.0, 4.0);
    k += 6;

    // 2. Onboard CAN-bus / ECU sensors: 4 wheel speeds + per-wheel slip vs VIO (8): [6..14]
    let ws = veh.wheel_speeds_mps();
    let v_est_z = vio.vel_body.z;
    for i in 0..4 {
        o[k + i] = (ws[i] / 35.0).clamp(-1.0, 2.0);
    }
    k += 4;
    for i in 0..4 {
        o[k + i] = ((ws[i] - v_est_z) / 10.0).clamp(-2.0, 2.0);
    }
    k += 4;

    // 3. Steering rack, powertrain & pedals (6): [14..20]
    o[k] = (veh.steering_angle / 0.52).clamp(-1.5, 1.5);
    o[k + 1] = (veh.engine_rpm / 7200.0).clamp(0.0, 1.3);
    o[k + 2] = (veh.engine_torque_nm / 340.0).clamp(-0.5, 1.2);
    o[k + 3] = (veh.gear as f32 / 6.0).clamp(-0.5, 1.2);
    o[k + 4] = veh.throttle.clamp(0.0, 1.0);
    o[k + 5] = veh.brake.clamp(0.0, 1.0);
    k += 6;

    // 4. Visual-Inertial Odometry fused chassis state (4): [20..24]
    o[k] = (vio.vel_body.z / 35.0).clamp(-1.0, 2.0);
    o[k + 1] = (vio.vel_body.x / 15.0).clamp(-2.0, 2.0);
    o[k + 2] = vio.body_slip_rad().clamp(-1.5, 1.5);
    o[k + 3] = (vio.est_mu / 1.3).clamp(0.1, 1.3);
    k += 4;

    // 5. Camera-perceived 3D road geometry, hill slope & 3-zone surfaces (24): [24..48]
    o[k] = if road.valid { road.visibility.clamp(0.05, 1.0) } else { 0.0 };
    o[k + 1] = (road.road_center_x / 10.0).clamp(-2.0, 2.0);
    o[k + 2] = road.road_heading.clamp(-1.5, 1.5);
    k += 3;

    // 8 lateral lookahead points out to 82 m [27..35]
    for (i, &z) in CAM_LOOKAHEAD_Z.iter().enumerate() {
        let x = road.target_x_at(z).unwrap_or(road.road_center_x);
        o[k + i] = (x / 20.0).clamp(-2.5, 2.5);
    }
    k += 8;

    // 3D hill elevation ahead from RoadVisionNet v2 [35..38]
    o[k] = (road.target_y_at(16.0) / 8.0).clamp(-2.0, 2.0);
    o[k + 1] = (road.target_y_at(40.0) / 12.0).clamp(-2.0, 2.0);
    o[k + 2] = (road.target_y_at(72.0) / 16.0).clamp(-2.0, 2.0);
    k += 3;

    // Road half-width & normalized curb-edge position (enables confident apex cutting!) [38..40]
    let half_w = (road.road_width * 0.5).clamp(6.0, 12.0);
    o[k] = (half_w / 10.0).clamp(0.5, 1.3);
    o[k + 1] = (road.road_center_x / half_w).clamp(-1.8, 1.8);
    k += 2;

    // Curvature & 3-zone surface grip ahead (10 m / 32 m / 60 m) + horizon [40..48]
    let far_z = road.samples.last().map_or(0.0, |s| s.z);
    let mu_near = road.near_surface.friction_coefficient();
    let mu_mid = road.surface_at(32.0).friction_coefficient();
    let mu_far = road.surface_at(60.0).friction_coefficient();
    o[k] = (road.near_curvature * 25.0).clamp(-3.0, 3.0);
    o[k + 1] = (road.peak_curvature * 25.0).clamp(-3.0, 3.0);
    o[k + 2] = (road.peak_curvature_dist / 80.0).clamp(0.0, 1.5);
    o[k + 3] = (mu_near / 1.3).clamp(0.1, 1.3);
    o[k + 4] = (mu_mid / 1.3).clamp(0.1, 1.3);
    o[k + 5] = (mu_far / 1.3).clamp(0.1, 1.3);
    o[k + 6] = road
        .transition_dist
        .map_or(0.0, |d| (1.0 - d / 80.0).clamp(0.0, 1.0));
    o[k + 7] = (far_z / 90.0).clamp(0.0, 1.2);
    k += 8;

    debug_assert_eq!(k, OBS_DIM);
    o
}

/// Exact left <-> right physical mirror of a 48-dim sensor observation vector.
pub fn mirror_sensor_obs(obs: &[f32; OBS_DIM]) -> [f32; OBS_DIM] {
    let mut o = *obs;
    // IMU: negate Ax (0), Gy (4), Gz (5)
    o[0] = -o[0];
    o[4] = -o[4];
    o[5] = -o[5];
    // Wheel speeds [6..10] and wheel slips [10..14]: swap FL<->FR, RL<->RR
    o.swap(6, 7);
    o.swap(8, 9);
    o.swap(10, 11);
    o.swap(12, 13);
    // Steering angle (14)
    o[14] = -o[14];
    // VIO: vel_x (21), body_slip (22)
    o[21] = -o[21];
    o[22] = -o[22];
    // Camera lateral geometry: road_center_x (25), road_heading (26), 8 lookahead x (27..35),
    // normalized curb-edge margin (39), near_k (40), peak_k (41).
    // (3D hill y(z) in 35..38 stays unchanged!)
    o[25] = -o[25];
    o[26] = -o[26];
    for idx in 27..35 {
        o[idx] = -o[idx];
    }
    o[39] = -o[39];
    o[40] = -o[40];
    o[41] = -o[41];
    o
}

/// Maps raw continuous neural network outputs `[a0, a1, a2]` directly to raw
/// driver controls — ZERO ESP, ZERO ice throttle caps, ZERO stability overrides.
#[inline]
pub fn raw_to_action(raw: [f32; ACT_DIM]) -> Action {
    let steer = raw[0].tanh().clamp(-1.0, 1.0);
    let pedal = raw[1].tanh();
    let throttle = pedal.max(0.0);
    let brake = (-pedal).max(0.0);
    let handbrake = raw[2] > 0.65;
    Action {
        steer,
        throttle,
        brake,
        handbrake,
    }
}

/// Compact 2-hidden-layer MLP actor (`40 -> 48 -> 32 -> 3`).
#[derive(Clone, Debug)]
pub struct NeuralPolicy {
    pub w1: [[f32; OBS_DIM]; H1_DIM],
    pub b1: [f32; H1_DIM],
    pub w2: [[f32; H1_DIM]; H2_DIM],
    pub b2: [f32; H2_DIM],
    pub w3: [[f32; H2_DIM]; ACT_DIM],
    pub b3: [f32; ACT_DIM],
}

impl NeuralPolicy {
    /// Loads the embedded RL-trained weights compiled into the crate.
    pub fn trained() -> Self {
        crate::trained_weights::load_trained_policy()
    }

    /// Initializes weights with deterministic Xavier/Glorot uniform scaling for RL training.
    pub fn random_init(rng: &mut Rng) -> Self {
        let mut p = Self {
            w1: [[0.0; OBS_DIM]; H1_DIM],
            b1: [0.0; H1_DIM],
            w2: [[0.0; H1_DIM]; H2_DIM],
            b2: [0.0; H2_DIM],
            w3: [[0.0; H2_DIM]; ACT_DIM],
            b3: [0.0; ACT_DIM],
        };
        let s1 = (6.0 / (OBS_DIM + H1_DIM) as f32).sqrt();
        for row in &mut p.w1 {
            for w in row.iter_mut() {
                *w = rng.range(-s1, s1);
            }
        }
        let s2 = (6.0 / (H1_DIM + H2_DIM) as f32).sqrt();
        for row in &mut p.w2 {
            for w in row.iter_mut() {
                *w = rng.range(-s2, s2);
            }
        }
        // Small output init so initial exploration starts near neutral steering & mild forward throttle
        let s3 = 0.08;
        for row in &mut p.w3 {
            for w in row.iter_mut() {
                *w = rng.range(-s3, s3);
            }
        }
        p.b3 = [0.0, 0.35, -1.2];
        p
    }

    /// Forward pass returning `(h1, h2, raw_out)`.
    #[inline]
    pub fn forward_full(&self, obs: &[f32; OBS_DIM]) -> ([f32; H1_DIM], [f32; H2_DIM], [f32; ACT_DIM]) {
        let mut h1 = [0.0_f32; H1_DIM];
        for i in 0..H1_DIM {
            let mut sum = self.b1[i];
            let row = &self.w1[i];
            for j in 0..OBS_DIM {
                sum += row[j] * obs[j];
            }
            h1[i] = sum.tanh();
        }

        let mut h2 = [0.0_f32; H2_DIM];
        for i in 0..H2_DIM {
            let mut sum = self.b2[i];
            let row = &self.w2[i];
            for j in 0..H1_DIM {
                sum += row[j] * h1[j];
            }
            h2[i] = sum.tanh();
        }

        let mut out = [0.0_f32; ACT_DIM];
        for i in 0..ACT_DIM {
            let mut sum = self.b3[i];
            let row = &self.w3[i];
            for j in 0..H2_DIM {
                sum += row[j] * h2[j];
            }
            out[i] = sum;
        }
        (h1, h2, out)
    }

    /// Deterministic inference returning raw action mean `[steer, pedal, handbrake_logit]`.
    #[inline]
    pub fn forward(&self, obs: &[f32; OBS_DIM]) -> [f32; ACT_DIM] {
        self.forward_full(obs).2
    }

    /// Deterministic inference returning the raw [`Action`] for the vehicle.
    #[inline]
    pub fn act(&self, obs: &[f32; OBS_DIM]) -> Action {
        raw_to_action(self.forward(obs))
    }

    /// Flattens all weights into a contiguous vector (for serialization or ES/PPO).
    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(Self::num_params());
        for row in &self.w1 {
            v.extend_from_slice(row);
        }
        v.extend_from_slice(&self.b1);
        for row in &self.w2 {
            v.extend_from_slice(row);
        }
        v.extend_from_slice(&self.b2);
        for row in &self.w3 {
            v.extend_from_slice(row);
        }
        v.extend_from_slice(&self.b3);
        v
    }

    /// Reconstructs a [`NeuralPolicy`] from a flat slice of length [`Self::num_params()`].
    pub fn from_slice(v: &[f32]) -> Self {
        assert_eq!(v.len(), Self::num_params());
        let mut p = Self {
            w1: [[0.0; OBS_DIM]; H1_DIM],
            b1: [0.0; H1_DIM],
            w2: [[0.0; H1_DIM]; H2_DIM],
            b2: [0.0; H2_DIM],
            w3: [[0.0; H2_DIM]; ACT_DIM],
            b3: [0.0; ACT_DIM],
        };
        let mut idx = 0;
        for row in &mut p.w1 {
            row.copy_from_slice(&v[idx..idx + OBS_DIM]);
            idx += OBS_DIM;
        }
        p.b1.copy_from_slice(&v[idx..idx + H1_DIM]);
        idx += H1_DIM;
        for row in &mut p.w2 {
            row.copy_from_slice(&v[idx..idx + H1_DIM]);
            idx += H1_DIM;
        }
        p.b2.copy_from_slice(&v[idx..idx + H2_DIM]);
        idx += H2_DIM;
        for row in &mut p.w3 {
            row.copy_from_slice(&v[idx..idx + H2_DIM]);
            idx += H2_DIM;
        }
        p.b3.copy_from_slice(&v[idx..idx + ACT_DIM]);
        p
    }

    pub const fn num_params() -> usize {
        H1_DIM * OBS_DIM + H1_DIM + H2_DIM * H1_DIM + H2_DIM + ACT_DIM * H2_DIM + ACT_DIM
    }
}

/// Fast synthetic camera-horizon [`RoadPerception`] used ONLY during Stage 1
/// high-throughput RL pre-training (20,000+ steps/s across 4 cores) before
/// Stage 2 fine-tunes directly on real rendered `CameraFrame` pixels +
/// [`crate::vision_net::RoadVisionNet`]!
///
/// Mirrors [`crate::vision_net::RoadVisionNet`]'s exact 90 m windshield-top
/// output contract (`ground_truth_road_target` + realistic CNN prediction noise
/// decoded via `decode_road_prediction`) so Stage 1 skills & critic transfer
/// immediately to the live 3-layer vision CNN.
pub fn simulate_camera_perception(
    track: &Track,
    transform: &Transform,
    rng: &mut Rng,
) -> RoadPerception {
    let cfg = CameraConfig::default();
    let (mut tgt, _) = ground_truth_road_target(track, transform, &cfg);

    // Smooth correlated curve perturbation matching RoadVisionNet v2's unseen RMSE
    // (avoiding high-frequency white noise that blows up 2nd-derivative curvature!)
    let bias_m = rng.range(-0.50, 0.50);
    let slope_err = rng.range(-0.020, 0.020);
    let curv_err = rng.range(-0.0022, 0.0022);
    let y_bias_m = rng.range(-0.35, 0.35);
    let y_slope_err = rng.range(-0.012, 0.012);
    for (i, &z) in crate::vision_net::VISION_Z.iter().enumerate() {
        let local_m = rng.range(-0.05, 0.05);
        let dx = bias_m + slope_err * z + 0.5 * curv_err * z * z + local_m;
        let dy = y_bias_m + y_slope_err * z + rng.range(-0.04, 0.04);
        tgt[i] = (tgt[i] + dx / 25.0).clamp(-2.0, 2.0);
        tgt[10 + i] = (tgt[10 + i] + dy / 10.0).clamp(-2.2, 2.2);
    }
    tgt[20] = (tgt[20] + rng.range(-0.04, 0.04)).clamp(0.4, 1.2);
    tgt[21] = (tgt[21] + rng.range(-0.05, 0.05)).clamp(-1.4, 1.4);
    tgt[22] = (tgt[22] + rng.range(-0.10, 0.10)).clamp(-3.2, 3.2);
    tgt[23] = (tgt[23] + rng.range(-0.16, 0.16)).clamp(-3.2, 3.2);
    tgt[24] = (tgt[24] + rng.range(-0.05, 0.05)).clamp(0.0, 1.2);
    tgt[34] = (tgt[34] + rng.range(-0.05, 0.05)).clamp(0.12, 1.05);

    decode_road_prediction(&tgt)
}

/// Checks if a surface is low-grip Snow/Ice (helper for training curriculum weighting).
#[inline]
pub fn is_snow(s: SurfaceType) -> bool {
    matches!(s, SurfaceType::SnowIce)
}
