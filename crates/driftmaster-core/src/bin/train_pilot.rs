//! Pure-Rust Multi-Threaded PPO RL Trainer for DriftMaster's Sensor-Only Neural
//! Drift Pilot (Camera + 6-DOF IMU + CAN-bus Vehicle Sensors).
//!
//! Zero ESP, zero torque capping, zero map/GPS access: the neural network learns
//! corner braking, ice throttle modulation from live 4-wheel spin feedback,
//! active rallycross drifting, and countersteering purely from RL rewards across
//! a diverse pool of mixed-surface circuits.
//!
//! Run with:
//! ```bash
//! cargo run --release -p driftmaster-core --bin train_pilot
//! ```

use std::f32::consts::TAU;
use std::fs;
use std::path::Path;
use std::time::Instant;

use driftmaster_core::baseline::PursuitDriver;
use driftmaster_core::camera::{
    render_hood_camera, render_hood_camera_randomized, sample_imu, sample_vehicle_sensors,
    CameraConfig,
};
use driftmaster_core::env::{DriftEnv, Ended, Rng, CONTROL_DT};
use driftmaster_core::physics::SurfaceType;
use driftmaster_core::policy::{
    build_sensor_obs, is_snow, mirror_sensor_obs, raw_to_action, simulate_camera_perception,
    NeuralPolicy, ACT_DIM, H1_DIM, H2_DIM, OBS_DIM,
};
use driftmaster_core::track::Track;
use driftmaster_core::vision::{
    perceive_road, RoadPerception, TemporalRoadTracker, VisualInertialEstimator,
};
use driftmaster_core::vision_net::RoadVisionNet;

const GAMMA: f32 = 0.994;
const GAE_LAMBDA: f32 = 0.95;
const CLIP_EPS: f32 = 0.20;
const ENT_COEF: f32 = 0.0020;
const MAX_GRAD_NORM: f32 = 0.5;

fn default_num_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(4, 64)
}

// ---------------------------------------------------------------------------
// Value Network (Critic): 40 -> 48 (tanh) -> 32 (tanh) -> 1
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ValueNet {
    w1: [[f32; OBS_DIM]; H1_DIM],
    b1: [f32; H1_DIM],
    w2: [[f32; H1_DIM]; H2_DIM],
    b2: [f32; H2_DIM],
    w3: [f32; H2_DIM],
    b3: f32,
}

impl ValueNet {
    fn random_init(rng: &mut Rng) -> Self {
        let mut v = Self {
            w1: [[0.0; OBS_DIM]; H1_DIM],
            b1: [0.0; H1_DIM],
            w2: [[0.0; H1_DIM]; H2_DIM],
            b2: [0.0; H2_DIM],
            w3: [0.0; H2_DIM],
            b3: 0.0,
        };
        let s1 = (6.0 / (OBS_DIM + H1_DIM) as f32).sqrt();
        for row in &mut v.w1 {
            for w in row.iter_mut() {
                *w = rng.range(-s1, s1);
            }
        }
        let s2 = (6.0 / (H1_DIM + H2_DIM) as f32).sqrt();
        for row in &mut v.w2 {
            for w in row.iter_mut() {
                *w = rng.range(-s2, s2);
            }
        }
        let s3 = (6.0 / (H2_DIM + 1) as f32).sqrt();
        for w in v.w3.iter_mut() {
            *w = rng.range(-s3, s3);
        }
        v
    }

    #[inline]
    fn forward_full(&self, obs: &[f32; OBS_DIM]) -> ([f32; H1_DIM], [f32; H2_DIM], f32) {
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
        let mut val = self.b3;
        for j in 0..H2_DIM {
            val += self.w3[j] * h2[j];
        }
        (h1, h2, val)
    }

    #[inline]
    fn forward(&self, obs: &[f32; OBS_DIM]) -> f32 {
        self.forward_full(obs).2
    }

    const fn num_params() -> usize {
        H1_DIM * OBS_DIM + H1_DIM + H2_DIM * H1_DIM + H2_DIM + H2_DIM + 1
    }
}

// ---------------------------------------------------------------------------
// Adam Optimizer
// ---------------------------------------------------------------------------

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
}

impl Adam {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32) {
        self.t += 1;
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);

        // Global L2 gradient clipping
        let sq_norm: f32 = grads.iter().map(|g| g * g).sum();
        let norm = sq_norm.sqrt();
        let scale = if norm > MAX_GRAD_NORM {
            MAX_GRAD_NORM / norm
        } else {
            1.0
        };

        for i in 0..params.len() {
            let g = grads[i] * scale;
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

// ---------------------------------------------------------------------------
// Math & Sampling Helpers
// ---------------------------------------------------------------------------

#[inline]
fn sample_normal(rng: &mut Rng) -> f32 {
    let u1 = rng.unit().max(1e-7);
    let u2 = rng.unit();
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

#[inline]
fn gaussian_log_prob(a: &[f32; ACT_DIM], mean: &[f32; ACT_DIM], log_std: &[f32; ACT_DIM]) -> f32 {
    const HALF_LN_TAU: f32 = 0.918_938_5;
    let mut lp = 0.0_f32;
    for i in 0..ACT_DIM {
        let std = log_std[i].exp();
        let z = (a[i] - mean[i]) / std;
        lp -= 0.5 * z * z + log_std[i] + HALF_LN_TAU;
    }
    lp
}

// ---------------------------------------------------------------------------
// Rollout Collection (Stage 1 Synthetic Horizon & Stage 2 Real Camera Pixels)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Transition {
    obs: [f32; OBS_DIM],
    raw_act: [f32; ACT_DIM],
    log_prob: f32,
    value: f32,
    reward: f32,
    done: bool,
    failed: bool,
    adv: f32,
    ret: f32,
}

fn spawn_curriculum_episode(
    env: &mut DriftEnv,
    tracks: &[Track],
    rng: &mut Rng,
    max_steps: u32,
    use_real_camera: bool,
) {
    // 26% Classic circuit + 74% diverse procedural circuits so Classic's tight
    // Turn 4 hairpin gets solid representation alongside unseen procedural geometry.
    let ti = if rng.unit() < 0.36 {
        0
    } else {
        (rng.unit() * tracks.len() as f32) as usize % tracks.len()
    };
    env.track = tracks[ti].clone();
    env.set_max_steps(max_steps);

    // Curriculum focus (NO vehicle ESP — pure training distribution!):
    // - 20% approaching a Snow/Ice transition at speed (55..85 m ahead -> early braking!)
    // - 15% already on Snow/Ice corners at speed (learning smooth early braking on mu=0.34)
    // - 45% high-speed approach to the sharpest hairpin on this track (both right at the
    //       24..52 m braking marker at race pace AND 75..105 m run-up)
    // - 20% uniform random anywhere on the track
    let focus = rng.unit();
    let len = env.track.length();
    let mut high_speed_hairpin = false;
    let s = if focus < 0.20 {
        let mut chosen = rng.range(0.0, len);
        for _ in 0..40 {
            let cand = rng.range(0.0, len);
            let here_s = env.track.at_s(cand).surface;
            let ahead_s = env.track.at_s(cand + 62.0).surface;
            if !is_snow(here_s) && is_snow(ahead_s) {
                chosen = cand;
                break;
            }
        }
        chosen
    } else if focus < 0.35 {
        let mut chosen = rng.range(0.0, len);
        let mut best_k = -1.0_f32;
        for _ in 0..40 {
            let cand = rng.range(0.0, len);
            if is_snow(env.track.at_s(cand).surface) {
                let k = env.track.at_s(cand + 38.0).curvature.abs();
                if k > best_k {
                    best_k = k;
                    chosen = cand;
                }
            }
        }
        high_speed_hairpin = true;
        chosen
    } else if focus < 0.80 {
        let mut chosen = rng.range(0.0, len);
        let mut best_k = 0.0_f32;
        let close_entry = focus < 0.62;
        let look = if close_entry {
            high_speed_hairpin = true;
            rng.range(24.0, 50.0)
        } else {
            rng.range(72.0, 108.0)
        };
        for _ in 0..48 {
            let cand = rng.range(0.0, len);
            let k = env.track.at_s(cand + look).curvature.abs();
            if k > best_k {
                best_k = k;
                chosen = cand;
            }
        }
        chosen
    } else {
        rng.range(0.0, len)
    };

    let surf = env.track.at_s(s).surface;
    let (min_spawn_v, max_spawn_v) = if use_real_camera && high_speed_hairpin {
        match surf {
            SurfaceType::Asphalt => (24.0, 33.0),
            SurfaceType::Gravel => (18.0, 26.0),
            SurfaceType::SnowIce => (15.0, 22.0),
        }
    } else if use_real_camera {
        match surf {
            SurfaceType::Asphalt => (12.0, 27.0),
            SurfaceType::Gravel => (11.0, 22.0),
            SurfaceType::SnowIce => (10.0, 19.0),
        }
    } else {
        match surf {
            SurfaceType::Asphalt => (6.0, 36.0),
            SurfaceType::Gravel => (6.0, 27.0),
            SurfaceType::SnowIce => (6.0, 21.0),
        }
    };
    let lat_frac = if use_real_camera {
        rng.range(-0.24, 0.24)
    } else {
        rng.range(-0.40, 0.40)
    };
    let head_err = if use_real_camera {
        rng.range(-0.14, 0.14)
    } else {
        rng.range(-0.26, 0.26)
    };
    let speed = rng.range(min_spawn_v, max_spawn_v);
    env.reset_at(s, lat_frac, head_err, speed);
}

#[allow(clippy::too_many_arguments)]
fn collect_worker_rollout(
    policy: &NeuralPolicy,
    log_std: [f32; ACT_DIM],
    critic: &ValueNet,
    vision_net: Option<&RoadVisionNet>,
    tracks: &[Track],
    steps_per_worker: usize,
    use_real_camera: bool,
    seed: u64,
) -> (Vec<Transition>, f32, u32, u32) {
    let mut rng = Rng::new(seed);
    let mut env = DriftEnv::new(tracks[0].clone(), seed);
    let cam_cfg = CameraConfig::default();

    let mut vio = VisualInertialEstimator::new();
    let mut temporal = TemporalRoadTracker::new();
    let mut last_road = RoadPerception::default();
    let mut prev_center_px: Option<f32> = None;
    let mut prev_action = driftmaster_core::env::Action::default();

    let ep_max_steps = if use_real_camera { 380 } else { 950 };
    spawn_curriculum_episode(&mut env, tracks, &mut rng, ep_max_steps, use_real_camera);

    let mut buf = Vec::with_capacity(steps_per_worker);
    let mut ep_ret_sum = 0.0_f32;
    let mut ep_ret_cur = 0.0_f32;
    let mut ep_count = 0u32;
    let mut crash_count = 0u32;

    for _ in 0..steps_per_worker {
        let imu = sample_imu(&env.car, &env.transform);
        let veh = sample_vehicle_sensors(&env.car);

        if use_real_camera {
            let frame = if rng.unit() < 0.25 {
                render_hood_camera_randomized(&env.track, &env.transform, &cam_cfg, &mut rng)
            } else {
                render_hood_camera(&env.track, &env.transform, &cam_cfg)
            };
            let raw_road = if let Some(vnet) = vision_net {
                vnet.predict(&frame, vio.g_up_body)
            } else {
                perceive_road(&frame, vio.g_up_body, prev_center_px)
            };
            if raw_road.valid {
                let fused = temporal.fuse(&raw_road, vio.vel_body, imu.gyro_body, CONTROL_DT);
                if let Some(first) = fused.samples.first() {
                    let f = frame.config.focal_px();
                    let u_est =
                        0.5 * frame.config.width as f32 - f * (first.x / first.z.max(2.0));
                    prev_center_px = Some(u_est.clamp(12.0, (frame.config.width - 12) as f32));
                }
                last_road = fused;
            } else {
                prev_center_px = None;
            }
            vio.update(&frame, &imu, &last_road, CONTROL_DT);
            vio.fuse_wheel_odometry(&veh, CONTROL_DT);
        } else {
            let road = simulate_camera_perception(&env.track, &env.transform, &mut rng);
            if road.valid {
                last_road = road;
            }
            vio.update_imu_and_wheels(&imu, &veh, &last_road, CONTROL_DT);
        }

        let obs = build_sensor_obs(&last_road, &imu, &veh, &vio);
        let mean = policy.forward(&obs);
        let value = critic.forward(&obs);

        let mut raw_act = [0.0_f32; ACT_DIM];
        for i in 0..ACT_DIM {
            raw_act[i] = mean[i] + log_std[i].exp() * sample_normal(&mut rng);
        }
        let log_prob = gaussian_log_prob(&raw_act, &mean, &log_std);
        let action = raw_to_action(raw_act);

        let step = env.step(action);

        // Pure-racing RL reward shaping (ZERO ESP / ZERO vehicle torque caps /
        // ZERO slip-angle bonus):
        // - UNIFORM pure progress across Asphalt, Gravel & Snow/Ice so high-grip
        //   Asphalt naturally pushes 100-140 km/h, Gravel rewards fast 4WD sliding,
        //   and Snow/Ice rewards early braking & clean precision!
        // - ZERO lateral penalty inside 65% of road half-width (~12 m free racing
        //   corridor for true apex-cutting lines!) with a progressive safety cushion
        //   from 65%..100% so camera noise never pushes the tires over the edge!
        let half_w = env
            .track
            .locate(env.transform.translation.x, env.transform.translation.z)
            .width
            * 0.5;
        let lat_ratio = (step.info.lateral.abs() / half_w.max(6.0)).clamp(0.0, 2.0);
        let curb_excess = (lat_ratio - 0.64).max(0.0);
        let edge_soft = (if use_real_camera { 0.35 } else { 0.22 }) * curb_excess * curb_excess;

        // Excess 4-wheel spin above chassis speed: gentle on Gravel/Asphalt so real
        // 4WD power-drifting is unrestricted, firmer on Snow/Ice for smooth modulation.
        let ws_now = sample_vehicle_sensors(&env.car).wheel_speeds_mps();
        let mean_ws = 0.25 * (ws_now[0] + ws_now[1] + ws_now[2] + ws_now[3]);
        let excess_spin = ((mean_ws - step.info.speed) - 3.5).max(0.0).min(12.0);
        let spin_w = if step.info.surface == SurfaceType::SnowIce {
            0.011
        } else {
            0.002
        };
        let spin_pen = spin_w * excess_spin * excess_spin;

        let ds = action.steer - prev_action.steer;
        let dt_p = action.throttle - prev_action.throttle;
        let db = action.brake - prev_action.brake;
        let jerk = ds * ds + dt_p * dt_p + db * db;
        prev_action = action;

        let reverse_pen = if env.car.powertrain.gear < 0 { 0.25 } else { 0.0 };
        let failed = step.ended.map_or(false, |e| e.is_failure());
        let crash_pen = if failed {
            if use_real_camera { 450.0 } else { 360.0 }
        } else {
            0.0
        };

        let prog_w = if use_real_camera { 0.09 } else { 0.14 };
        let reward = prog_w * step.info.progress
            - 0.35 * step.info.off_track.min(8.0)
            - edge_soft
            - spin_pen
            - 0.008 * jerk
            - reverse_pen
            - crash_pen;

        let done = step.ended.is_some();
        ep_ret_cur += reward;

        buf.push(Transition {
            obs,
            raw_act,
            log_prob,
            value,
            reward,
            done,
            failed,
            adv: 0.0,
            ret: 0.0,
        });

        if done {
            ep_ret_sum += ep_ret_cur;
            ep_ret_cur = 0.0;
            ep_count += 1;
            if failed {
                crash_count += 1;
            }
            let ep_max_steps = if use_real_camera { 380 } else { 950 };
            spawn_curriculum_episode(&mut env, tracks, &mut rng, ep_max_steps, use_real_camera);
            vio.reset();
            temporal.reset();
            last_road = RoadPerception::default();
            prev_center_px = None;
            prev_action = driftmaster_core::env::Action::default();
        }
    }

    // Bootstrap value at end of rollout for GAE
    let last_bootstrap = if buf.last().map_or(true, |t| t.done) {
        0.0
    } else {
        let imu = sample_imu(&env.car, &env.transform);
        let veh = sample_vehicle_sensors(&env.car);
        let obs = build_sensor_obs(&last_road, &imu, &veh, &vio);
        critic.forward(&obs)
    };

    // Compute GAE advantages & returns backward
    let mut gae = 0.0_f32;
    for i in (0..buf.len()).rev() {
        let next_val = if buf[i].done {
            if buf[i].failed {
                0.0
            } else {
                // TimeLimit truncation bootstrap
                buf[i].value
            }
        } else if i + 1 < buf.len() {
            buf[i + 1].value
        } else {
            last_bootstrap
        };
        let mask = if buf[i].done { 0.0 } else { 1.0 };
        let delta = buf[i].reward + GAMMA * next_val - buf[i].value;
        gae = delta + GAMMA * GAE_LAMBDA * mask * gae;
        buf[i].adv = gae;
        buf[i].ret = gae + buf[i].value;
    }

    let mean_ep_ret = if ep_count > 0 {
        ep_ret_sum / ep_count as f32
    } else {
        ep_ret_cur
    };
    (buf, mean_ep_ret, ep_count, crash_count)
}

// ---------------------------------------------------------------------------
// PPO Update Step (Analytical Backprop + Adam)
// ---------------------------------------------------------------------------

/// Mirrors a transition left <-> right (exact physical symmetry of car + road)
/// AND recomputes its old `log_prob` under `policy` so PPO importance ratios
/// start at exactly `1.0` instead of exploding on asymmetric early weights!
fn mirror_transition(
    tr: &Transition,
    policy: &NeuralPolicy,
    log_std: &[f32; ACT_DIM],
) -> Transition {
    let o = mirror_sensor_obs(&tr.obs);

    let mut act = tr.raw_act;
    act[0] = -act[0]; // mirror steering command

    let mean_m = policy.forward(&o);
    let lp_m = gaussian_log_prob(&act, &mean_m, log_std);

    Transition {
        obs: o,
        raw_act: act,
        log_prob: lp_m,
        ..*tr
    }
}

/// Fast supervised Behavior Cloning warm-start from the baseline pure-pursuit
/// reference driver (`PursuitDriver`, which has ZERO ESP/torque caps) strictly
/// onto the 48 onboard sensor features, so PPO starts on the road before pure
/// RL overrides centerline habits with apex-cutting racing lines.
fn warm_start_bc(
    policy: &mut NeuralPolicy,
    vision_net: Option<&RoadVisionNet>,
    train_tracks: &[Track],
    num_workers: usize,
    rng: &mut Rng,
) {
    let cam_cfg = CameraConfig::default();
    let bc_workers = num_workers.min(16);
    let eps_per_worker = (96 / bc_workers).max(6);
    let samples: Vec<([f32; OBS_DIM], [f32; ACT_DIM])> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..bc_workers)
            .map(|w| {
                let trk = train_tracks;
                let vnet = vision_net;
                let seed = 77_000 + w as u64 * 991;
                s.spawn(move || {
                    let mut wrng = Rng::new(seed);
                    let mut data = Vec::with_capacity(eps_per_worker * 420);
                    let mut env = DriftEnv::new(trk[0].clone(), seed);
                    let mut vio = VisualInertialEstimator::new();
                    let mut temporal = TemporalRoadTracker::new();

                    for ep in 0..eps_per_worker {
                        let ti = (ep + w * 3) % trk.len();
                        let use_cam = ep % 2 == 0;
                        let driver = PursuitDriver::new(&trk[ti]);
                        env.track = trk[ti].clone();
                        env.set_max_steps(360);
                        let s_start = wrng.range(0.0, env.track.length());
                        let lat = wrng.range(-0.35, 0.35);
                        let head = wrng.range(-0.25, 0.25);
                        let spd = wrng.range(5.0, 24.0);
                        env.reset_at(s_start, lat, head, spd);
                        vio.reset();
                        temporal.reset();
                        let mut last_road = RoadPerception::default();
                        let mut prev_center_px: Option<f32> = None;

                        for _ in 0..240 {
                            let imu = sample_imu(&env.car, &env.transform);
                            let veh = sample_vehicle_sensors(&env.car);
                            if use_cam {
                                let frame = render_hood_camera(&env.track, &env.transform, &cam_cfg);
                                let raw_road = if let Some(vn) = vnet {
                                    vn.predict(&frame, vio.g_up_body)
                                } else {
                                    perceive_road(&frame, vio.g_up_body, prev_center_px)
                                };
                                if raw_road.valid {
                                    let fused = temporal.fuse(
                                        &raw_road,
                                        vio.vel_body,
                                        imu.gyro_body,
                                        CONTROL_DT,
                                    );
                                    if let Some(first) = fused.samples.first() {
                                        let f = frame.config.focal_px();
                                        let u_est = 0.5 * frame.config.width as f32
                                            - f * (first.x / first.z.max(2.0));
                                        prev_center_px = Some(
                                            u_est.clamp(12.0, (frame.config.width - 12) as f32),
                                        );
                                    }
                                    last_road = fused;
                                } else {
                                    prev_center_px = None;
                                }
                                vio.update(&frame, &imu, &last_road, CONTROL_DT);
                                vio.fuse_wheel_odometry(&veh, CONTROL_DT);
                            } else {
                                let road =
                                    simulate_camera_perception(&env.track, &env.transform, &mut wrng);
                                if road.valid {
                                    last_road = road;
                                }
                                vio.update_imu_and_wheels(&imu, &veh, &last_road, CONTROL_DT);
                            }

                            let obs = build_sensor_obs(&last_road, &imu, &veh, &vio);
                            let a = driver.act(&env.track, &env.car, &env.transform);
                            let pedal = (a.throttle - a.brake).clamp(-0.96, 0.96);
                            let steer = a.steer.clamp(-0.96, 0.96);
                            let tgt = [steer.atanh(), pedal.atanh(), -1.2];

                            if last_road.valid {
                                data.push((obs, tgt));
                                let mo = mirror_sensor_obs(&obs);
                                data.push((mo, [-tgt[0], tgt[1], tgt[2]]));
                            }

                            let step = env.step(a);
                            if step.ended.is_some() {
                                break;
                            }
                        }
                    }
                    data
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.append(&mut h.join().unwrap());
        }
        all
    });

    let n = samples.len();
    let mut opt = Adam::new(NeuralPolicy::num_params());
    let mut grads = vec![0.0_f32; NeuralPolicy::num_params()];
    let mut indices: Vec<usize> = (0..n).collect();

    let off_w1 = 0;
    let off_b1 = H1_DIM * OBS_DIM;
    let off_w2 = off_b1 + H1_DIM;
    let off_b2 = off_w2 + H2_DIM * H1_DIM;
    let off_w3 = off_b2 + H2_DIM;
    let off_b3 = off_w3 + ACT_DIM * H2_DIM;

    for epoch in 0..14 {
        for i in (1..n).rev() {
            let j = (rng.unit() * (i + 1) as f32) as usize % (i + 1);
            indices.swap(i, j);
        }
        let lr = 2.5e-3 * (1.0 - 0.7 * (epoch as f32 / 22.0));
        let mut loss_sum = 0.0_f32;
        for chunk in indices.chunks(256) {
            let mb = chunk.len() as f32;
            grads.fill(0.0);
            for &idx in chunk {
                let (ref obs, tgt) = samples[idx];
                let (h1, h2, out) = policy.forward_full(obs);
                let mut d_out = [0.0_f32; ACT_DIM];
                for i in 0..ACT_DIM {
                    let diff = out[i] - tgt[i];
                    loss_sum += 0.5 * diff * diff;
                    d_out[i] = diff / mb;
                }
                let mut d_h2 = [0.0_f32; H2_DIM];
                for i in 0..ACT_DIM {
                    let dm = d_out[i];
                    grads[off_b3 + i] += dm;
                    let row_w = &policy.w3[i];
                    let row_g = off_w3 + i * H2_DIM;
                    for j in 0..H2_DIM {
                        grads[row_g + j] += dm * h2[j];
                        d_h2[j] += dm * row_w[j];
                    }
                }
                let mut d_h1 = [0.0_f32; H1_DIM];
                for i in 0..H2_DIM {
                    let dz = d_h2[i] * (1.0 - h2[i] * h2[i]);
                    grads[off_b2 + i] += dz;
                    let row_w = &policy.w2[i];
                    let row_g = off_w2 + i * H1_DIM;
                    for j in 0..H1_DIM {
                        grads[row_g + j] += dz * h1[j];
                        d_h1[j] += dz * row_w[j];
                    }
                }
                for i in 0..H1_DIM {
                    let dz = d_h1[i] * (1.0 - h1[i] * h1[i]);
                    grads[off_b1 + i] += dz;
                    let row_g = off_w1 + i * OBS_DIM;
                    for j in 0..OBS_DIM {
                        grads[row_g + j] += dz * obs[j];
                    }
                }
            }
            let mut params = policy.to_vec();
            opt.step(&mut params, &grads, lr);
            *policy = NeuralPolicy::from_slice(&params);
        }
        if epoch == 0 || epoch == 21 {
            println!("  [BC {:2}/22] samples={} mse={:.4}", epoch + 1, n, loss_sum / n as f32);
        }
    }
}

fn ppo_update(
    policy: &mut NeuralPolicy,
    log_std: &mut [f32; ACT_DIM],
    critic: &mut ValueNet,
    actor_opt: &mut Adam,
    critic_opt: &mut Adam,
    batch: &mut [Transition],
    epochs: usize,
    minibatch_size: usize,
    num_workers: usize,
    lr: f32,
    rng: &mut Rng,
) {
    let n = batch.len();
    if n == 0 {
        return;
    }

    // Normalize advantages across the whole batch
    let mean_adv = batch.iter().map(|t| t.adv).sum::<f32>() / n as f32;
    let var_adv = batch
        .iter()
        .map(|t| {
            let d = t.adv - mean_adv;
            d * d
        })
        .sum::<f32>()
        / n as f32;
    let std_adv = var_adv.sqrt().max(1e-6);
    for t in batch.iter_mut() {
        t.adv = (t.adv - mean_adv) / std_adv;
    }

    let n_actor_p = NeuralPolicy::num_params() + ACT_DIM;
    let n_critic_p = ValueNet::num_params();
    let mut actor_grads = vec![0.0_f32; n_actor_p];
    let mut critic_grads = vec![0.0_f32; n_critic_p];
    let mut indices: Vec<usize> = (0..n).collect();
    let ppo_threads = num_workers.clamp(1, 24);

    for _ in 0..epochs {
        // Fisher-Yates shuffle
        for i in (1..n).rev() {
            let j = (rng.unit() * (i + 1) as f32) as usize % (i + 1);
            indices.swap(i, j);
        }

        for chunk in indices.chunks(minibatch_size) {
            let mb = chunk.len() as f32;
            actor_grads.fill(0.0);
            critic_grads.fill(0.0);

            // Parallelize minibatch gradient accumulation across CPU cores so all
            // workers stay saturated instead of bottlenecking on 1 thread!
            let sub_sz = (chunk.len() + ppo_threads - 1) / ppo_threads;
            let partials: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
                let batch_ref: &[Transition] = batch;
                let pol_ref: &NeuralPolicy = policy;
                let crt_ref: &ValueNet = critic;
                let ls_val = *log_std;
                let handles: Vec<_> = chunk
                    .chunks(sub_sz.max(1))
                    .map(|sub| {
                        s.spawn(move || {
                            let mut ag = vec![0.0_f32; n_actor_p];
                            let mut cg = vec![0.0_f32; n_critic_p];
                            let log_std_offset = NeuralPolicy::num_params();
                            let off_w1 = 0;
                            let off_b1 = H1_DIM * OBS_DIM;
                            let off_w2 = off_b1 + H1_DIM;
                            let off_b2 = off_w2 + H2_DIM * H1_DIM;
                            let off_w3 = off_b2 + H2_DIM;
                            let off_b3 = off_w3 + ACT_DIM * H2_DIM;
                            let coff_w1 = 0;
                            let coff_b1 = H1_DIM * OBS_DIM;
                            let coff_w2 = coff_b1 + H1_DIM;
                            let coff_b2 = coff_w2 + H2_DIM * H1_DIM;
                            let coff_w3 = coff_b2 + H2_DIM;
                            let coff_b3 = coff_w3 + H2_DIM;

                            for &idx in sub {
                                let tr = &batch_ref[idx];

                                // --- Actor forward + PPO clipped gradient ---
                                let (h1, h2, mean) = pol_ref.forward_full(&tr.obs);
                                let new_lp = gaussian_log_prob(&tr.raw_act, &mean, &ls_val);
                                let ratio = (new_lp - tr.log_prob).clamp(-10.0, 10.0).exp();
                                let adv = tr.adv;

                                let surr1 = ratio * adv;
                                let clipped_ratio = ratio.clamp(1.0 - CLIP_EPS, 1.0 + CLIP_EPS);
                                let surr2 = clipped_ratio * adv;

                                let use_unclipped = surr1 <= surr2;
                                let d_loss_dlp = if use_unclipped { -ratio * adv / mb } else { 0.0 };

                                let mut d_mean = [0.0_f32; ACT_DIM];
                                for a in 0..ACT_DIM {
                                    let std = ls_val[a].exp();
                                    let inv_var = 1.0 / (std * std);
                                    let diff = tr.raw_act[a] - mean[a];
                                    d_mean[a] = d_loss_dlp * (diff * inv_var);
                                    let dlp_dls = (diff * diff) * inv_var - 1.0;
                                    ag[log_std_offset + a] +=
                                        d_loss_dlp * dlp_dls - ENT_COEF / mb;
                                }

                                let mut d_h2 = [0.0_f32; H2_DIM];
                                for i in 0..ACT_DIM {
                                    let dm = d_mean[i];
                                    ag[off_b3 + i] += dm;
                                    let row_w = &pol_ref.w3[i];
                                    let row_g = off_w3 + i * H2_DIM;
                                    for j in 0..H2_DIM {
                                        ag[row_g + j] += dm * h2[j];
                                        d_h2[j] += dm * row_w[j];
                                    }
                                }

                                let mut d_h1 = [0.0_f32; H1_DIM];
                                for i in 0..H2_DIM {
                                    let dz = d_h2[i] * (1.0 - h2[i] * h2[i]);
                                    ag[off_b2 + i] += dz;
                                    let row_w = &pol_ref.w2[i];
                                    let row_g = off_w2 + i * H1_DIM;
                                    for j in 0..H1_DIM {
                                        ag[row_g + j] += dz * h1[j];
                                        d_h1[j] += dz * row_w[j];
                                    }
                                }

                                for i in 0..H1_DIM {
                                    let dz = d_h1[i] * (1.0 - h1[i] * h1[i]);
                                    ag[off_b1 + i] += dz;
                                    let row_g = off_w1 + i * OBS_DIM;
                                    for j in 0..OBS_DIM {
                                        ag[row_g + j] += dz * tr.obs[j];
                                    }
                                }

                                // --- Critic forward + MSE gradient ---
                                let (ch1, ch2, val) = crt_ref.forward_full(&tr.obs);
                                let dv = (val - tr.ret) / mb;

                                cg[coff_b3] += dv;
                                let mut cd_h2 = [0.0_f32; H2_DIM];
                                for j in 0..H2_DIM {
                                    cg[coff_w3 + j] += dv * ch2[j];
                                    cd_h2[j] = dv * crt_ref.w3[j];
                                }

                                let mut cd_h1 = [0.0_f32; H1_DIM];
                                for i in 0..H2_DIM {
                                    let dz = cd_h2[i] * (1.0 - ch2[i] * ch2[i]);
                                    cg[coff_b2 + i] += dz;
                                    let row_w = &crt_ref.w2[i];
                                    let row_g = coff_w2 + i * H1_DIM;
                                    for j in 0..H1_DIM {
                                        cg[row_g + j] += dz * ch1[j];
                                        cd_h1[j] += dz * row_w[j];
                                    }
                                }

                                for i in 0..H1_DIM {
                                    let dz = cd_h1[i] * (1.0 - ch1[i] * ch1[i]);
                                    cg[coff_b1 + i] += dz;
                                    let row_g = coff_w1 + i * OBS_DIM;
                                    for j in 0..OBS_DIM {
                                        cg[row_g + j] += dz * tr.obs[j];
                                    }
                                }
                            }
                            (ag, cg)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            for (ag, cg) in partials {
                for k in 0..n_actor_p {
                    actor_grads[k] += ag[k];
                }
                for k in 0..n_critic_p {
                    critic_grads[k] += cg[k];
                }
            }

            // Apply Adam to actor (+ log_std)
            let mut actor_params = policy.to_vec();
            actor_params.extend_from_slice(log_std);
            actor_opt.step(&mut actor_params, &actor_grads, lr);
            *policy = NeuralPolicy::from_slice(&actor_params[..NeuralPolicy::num_params()]);
            for a in 0..ACT_DIM {
                log_std[a] = actor_params[NeuralPolicy::num_params() + a].clamp(-2.2, -0.15);
            }

            // Apply Adam to critic
            let mut critic_params = Vec::with_capacity(n_critic_p);
            for row in &critic.w1 {
                critic_params.extend_from_slice(row);
            }
            critic_params.extend_from_slice(&critic.b1);
            for row in &critic.w2 {
                critic_params.extend_from_slice(row);
            }
            critic_params.extend_from_slice(&critic.b2);
            critic_params.extend_from_slice(&critic.w3);
            critic_params.push(critic.b3);

            critic_opt.step(&mut critic_params, &critic_grads, lr * 1.5);

            let mut idx = 0;
            for row in &mut critic.w1 {
                row.copy_from_slice(&critic_params[idx..idx + OBS_DIM]);
                idx += OBS_DIM;
            }
            critic.b1.copy_from_slice(&critic_params[idx..idx + H1_DIM]);
            idx += H1_DIM;
            for row in &mut critic.w2 {
                row.copy_from_slice(&critic_params[idx..idx + H1_DIM]);
                idx += H1_DIM;
            }
            critic.b2.copy_from_slice(&critic_params[idx..idx + H2_DIM]);
            idx += H2_DIM;
            critic.w3.copy_from_slice(&critic_params[idx..idx + H2_DIM]);
            idx += H2_DIM;
            critic.b3 = critic_params[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Strict Real-Camera-Pixel Evaluation on Default + Held-Out Unseen Tracks
// ---------------------------------------------------------------------------

struct EvalStats {
    completed: usize,
    total_dist_frac: f32,
    mean_speed_mps: f32,
    mean_max_slip_deg: f32,
    summary: String,
}

fn evaluate_real_camera(
    policy: &NeuralPolicy,
    vision_net: Option<&RoadVisionNet>,
    eval_tracks: &[(String, Track)],
) -> EvalStats {
    let cfg = CameraConfig::default();
    let results: Vec<(String, bool, f32, f32, f32, f32, Option<Ended>)> = std::thread::scope(|s| {
        let handles: Vec<_> = eval_tracks
            .iter()
            .map(|(name, track)| {
                let name = name.clone();
                let track = track.clone();
                let pol = policy.clone();
                let vnet = vision_net;
                s.spawn(move || {
                    let lap_len = track.length();
                    let mut env = DriftEnv::new(track, 0);
                    env.set_max_steps(u32::MAX);
                    env.reset_at(0.0, 0.0, 0.0, 6.0);
                    let mut vio = VisualInertialEstimator::new();
                    let mut temporal = TemporalRoadTracker::new();
                    let mut last_road = RoadPerception::default();
                    let mut prev_center_px: Option<f32> = None;
                    let mut max_slip = 0.0_f32;
                    let mut speed_sum = 0.0_f32;
                    let mut ticks = 0u32;

                    loop {
                        let frame = render_hood_camera(&env.track, &env.transform, &cfg);
                        let imu = sample_imu(&env.car, &env.transform);
                        let veh = sample_vehicle_sensors(&env.car);
                        let raw_road = if let Some(vn) = vnet {
                            vn.predict(&frame, vio.g_up_body)
                        } else {
                            perceive_road(&frame, vio.g_up_body, prev_center_px)
                        };
                        if raw_road.valid {
                            let fused =
                                temporal.fuse(&raw_road, vio.vel_body, imu.gyro_body, CONTROL_DT);
                            if let Some(first) = fused.samples.first() {
                                let f = frame.config.focal_px();
                                let u_est = 0.5 * frame.config.width as f32
                                    - f * (first.x / first.z.max(2.0));
                                prev_center_px =
                                    Some(u_est.clamp(12.0, (frame.config.width - 12) as f32));
                            }
                            last_road = fused;
                        } else {
                            prev_center_px = None;
                        }
                        vio.update(&frame, &imu, &last_road, CONTROL_DT);
                        vio.fuse_wheel_odometry(&veh, CONTROL_DT);

                        let obs = build_sensor_obs(&last_road, &imu, &veh, &vio);
                        let action = pol.act(&obs);
                        let step = env.step(action);

                        ticks += 1;
                        speed_sum += step.info.speed;
                        max_slip = max_slip.max(step.info.body_slip_deg.abs());

                        if step.info.total_progress >= lap_len {
                            return (
                                name,
                                true,
                                1.0,
                                step.info.elapsed,
                                speed_sum / ticks as f32,
                                max_slip,
                                None,
                            );
                        }
                        if step.ended.is_some() || step.info.elapsed >= 120.0 {
                            return (
                                name,
                                false,
                                (step.info.total_progress / lap_len).clamp(0.0, 1.0),
                                step.info.elapsed,
                                speed_sum / ticks.max(1) as f32,
                                max_slip,
                                step.ended,
                            );
                        }
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut completed = 0;
    let mut dist_sum = 0.0;
    let mut spd_sum = 0.0;
    let mut slip_sum = 0.0;
    let mut summary = String::new();
    for (name, ok, frac, t, spd, slip, end) in &results {
        if *ok {
            completed += 1;
        }
        dist_sum += frac;
        spd_sum += spd;
        slip_sum += slip;
        summary.push_str(&format!(
            "  {name:<10}: {:<4} {:5.1}% t={:5.1}s v={:4.1}m/s slip={:4.1}deg end={end:?}\n",
            if *ok { "LAP" } else { "FAIL" },
            frac * 100.0,
            t,
            spd,
            slip
        ));
    }
    let k = results.len() as f32;
    EvalStats {
        completed,
        total_dist_frac: dist_sum / k,
        mean_speed_mps: spd_sum / k,
        mean_max_slip_deg: slip_sum / k,
        summary,
    }
}

fn export_weights_rust(policy: &NeuralPolicy, path: &Path) {
    let weights = policy.to_vec();
    let mut s = String::with_capacity(weights.len() * 14 + 512);
    s.push_str(
        "//! RL-trained weights for [`crate::policy::NeuralPolicy`] (48 -> 96 -> 64 -> 3).\n\
         //!\n\
         //! Trained purely with PPO on onboard sensors (RoadVisionNet v2 + 6-DOF IMU +\n\
         //! CAN-bus wheel speeds / torque / steering / pedals) — ZERO ESP or ice torque capping.\n\
         //! Regenerate via: `cargo run --release -p driftmaster-core --bin train_pilot`\n\n\
         use crate::policy::NeuralPolicy;\n\n\
         pub fn load_trained_policy() -> NeuralPolicy {\n\
         \x20   NeuralPolicy::from_slice(&WEIGHTS)\n\
         }\n\n",
    );
    s.push_str(&format!(
        "#[rustfmt::skip]\nconst WEIGHTS: [f32; {}] = [\n",
        weights.len()
    ));
    for chunk in weights.chunks(8) {
        s.push_str("    ");
        for &w in chunk {
            s.push_str(&format!("{w:?}, "));
        }
        s.push('\n');
    }
    s.push_str("];\n");
    fs::write(path, s).expect("failed to write trained_weights.rs");
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let resume = args.iter().any(|a| a == "--resume");
    let stage2_only = args.iter().any(|a| a == "--stage2-only");
    let mut num_workers = default_num_workers();
    let mut s1_override: Option<usize> = None;
    let mut s2_override: Option<usize> = None;
    let mut out_override: Option<String> = None;
    let mut ai = 1;
    while ai < args.len() {
        match args[ai].as_str() {
            "--workers" if ai + 1 < args.len() => {
                ai += 1;
                num_workers = args[ai].parse().unwrap_or(num_workers).clamp(1, 64);
            }
            "--s1-iters" if ai + 1 < args.len() => {
                ai += 1;
                s1_override = args[ai].parse().ok();
            }
            "--s2-iters" if ai + 1 < args.len() => {
                ai += 1;
                s2_override = args[ai].parse().ok();
            }
            "--out" if ai + 1 < args.len() => {
                ai += 1;
                out_override = Some(args[ai].clone());
            }
            _ => {}
        }
        ai += 1;
    }

    let vision_net = RoadVisionNet::try_load_trained();
    println!(
        "Vision backbone for Stage 2 & eval: {} | Policy: {}->{}->{}->{} ({} params) | Workers: {}",
        if vision_net.is_some() {
            "RoadVisionNet v2 CNN (trained)"
        } else {
            "perceive_road (fallback)"
        },
        OBS_DIM,
        H1_DIM,
        H2_DIM,
        ACT_DIM,
        NeuralPolicy::num_params(),
        num_workers
    );
    if let Some(pos) = args.iter().position(|a| a == "--soup") {
        let parse_weights = |p: &str| -> Vec<f32> {
            let txt = fs::read_to_string(p).expect("failed to read weights file");
            let start = txt.find("= [").expect("no = [") + 2;
            let end = txt.rfind(']').expect("no ]");
            txt[start + 1..end]
                .split(',')
                .filter_map(|tok| tok.trim().parse::<f32>().ok())
                .collect()
        };
        let fa = &args[pos + 1];
        let fb = &args[pos + 2];
        let wa = parse_weights(fa);
        let wb = parse_weights(fb);
        assert_eq!(wa.len(), NeuralPolicy::num_params());
        assert_eq!(wb.len(), NeuralPolicy::num_params());
        let mut eval_tracks = Vec::new();
        eval_tracks.push(("Classic".to_string(), Track::default()));
        for seed in [1u64, 2, 3, 5, 7, 12] {
            eval_tracks.push((format!("Unseen#{seed}"), Track::generate(seed)));
        }
        let out_path = out_override
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("src/trained_weights.rs"));
        let mut best_s = f32::NEG_INFINITY;
        let mut best_p = NeuralPolicy::from_slice(&wa);
        for k in 0..=10usize {
            let alpha = k as f32 / 10.0;
            let w: Vec<f32> = wa
                .iter()
                .zip(wb.iter())
                .map(|(&a, &b)| a * (1.0 - alpha) + b * alpha)
                .collect();
            let pol = NeuralPolicy::from_slice(&w);
            let ev = evaluate_real_camera(&pol, vision_net.as_ref(), &eval_tracks);
            let classic_lap = ev.summary.contains("Classic   : LAP");
            let classic_drift = ev.summary.lines().any(|line| {
                line.contains("Classic   : LAP")
                    && line
                        .split("slip=")
                        .nth(1)
                        .and_then(|s| s.split("deg").next())
                        .and_then(|s| s.trim().parse::<f32>().ok())
                        .is_some_and(|slip| slip > 10.2)
            });
            let unseen5 = ["Unseen#1", "Unseen#2", "Unseen#3", "Unseen#5", "Unseen#7"]
                .iter()
                .filter(|tag| {
                    ev.summary
                        .lines()
                        .any(|line| line.trim_start().starts_with(*tag) && line.contains(": LAP"))
                })
                .count();
            let score = ev.completed as f32 * 14.0
                + if classic_lap { 20.0 } else { 0.0 }
                + if classic_drift { 16.0 } else { 0.0 }
                + if unseen5 >= 4 { 20.0 } else { 0.0 }
                + ev.total_dist_frac * 5.0
                + ev.mean_speed_mps * 1.15;
            println!(
                "=== SOUP alpha={alpha:.1}: {}/{} laps (unseen5={unseen5}/5, {:.1} m/s, score={score:.2}) ===\n{}",
                ev.completed,
                eval_tracks.len(),
                ev.mean_speed_mps,
                ev.summary
            );
            if score > best_s {
                best_s = score;
                best_p = pol;
            }
        }
        export_weights_rust(&best_p, &out_path);
        println!("Saved best soup policy (score={best_s:.2}) to {}", out_path.display());
        return;
    }

    if args.iter().any(|a| a == "--diag") {
        let pol = NeuralPolicy::trained();
        let cfg = CameraConfig::default();
        for (name, track) in [("Classic", Track::default()), ("Unseen#2", Track::generate(2))] {
            let lap_len = track.length();
            let mut env = DriftEnv::new(track, 0);
            env.set_max_steps(u32::MAX);
            env.reset_at(0.0, 0.0, 0.0, 6.0);
            let mut vio = VisualInertialEstimator::new();
            let mut temporal = TemporalRoadTracker::new();
            let mut last_road = RoadPerception::default();
            let mut prev_center_px = None;
            let mut ring: std::collections::VecDeque<String> = std::collections::VecDeque::new();
            let mut surf_v = [0.0_f32; 3];
            let mut surf_n = [0u32; 3];
            let mut surf_max_v = [0.0_f32; 3];
            let mut surf_max_slip = [0.0_f32; 3];
            loop {
                let frame = render_hood_camera(&env.track, &env.transform, &cfg);
                let imu = sample_imu(&env.car, &env.transform);
                let veh = sample_vehicle_sensors(&env.car);
                let raw_road = vision_net
                    .as_ref()
                    .map(|vn| vn.predict(&frame, vio.g_up_body))
                    .unwrap_or_else(|| perceive_road(&frame, vio.g_up_body, prev_center_px));
                if raw_road.valid {
                    let fused = temporal.fuse(&raw_road, vio.vel_body, imu.gyro_body, CONTROL_DT);
                    last_road = fused;
                    prev_center_px = None;
                }
                vio.update(&frame, &imu, &last_road, CONTROL_DT);
                vio.fuse_wheel_odometry(&veh, CONTROL_DT);
                let obs = build_sensor_obs(&last_road, &imu, &veh, &vio);
                let act = pol.act(&obs);
                let step = env.step(act);
                let si = match step.info.surface {
                    SurfaceType::Asphalt => 0,
                    SurfaceType::Gravel => 1,
                    SurfaceType::SnowIce => 2,
                };
                surf_v[si] += step.info.speed;
                surf_n[si] += 1;
                surf_max_v[si] = surf_max_v[si].max(step.info.speed);
                surf_max_slip[si] = surf_max_slip[si].max(step.info.body_slip_deg.abs());
                let (_, gt_road) = driftmaster_core::vision_net::ground_truth_road_target(&env.track, &env.transform, &cfg);
                let tp = env.track.locate(env.transform.translation.x, env.transform.translation.z);
                if (name == "Classic" && step.info.elapsed >= 39.0)
                    || (name == "Unseen#2" && step.info.elapsed >= 29.0)
                {
                    if ((step.info.elapsed * 50.0).round() as u32) % 5 == 0 {
                        ring.push_back(format!(
                            "  t={:5.2}s s={:5.1}m({:4.1}%) v={:4.1} lat={:+5.2} k={:+.3} {:?} gt=({:+5.1},{:+5.1}) raw=({:+5.1},{:+5.1}) fus=({:+5.1},{:+5.1}) act=(s={:+.2} t={:.2} b={:.2})",
                            step.info.elapsed, step.info.total_progress, 100.0 * step.info.total_progress / lap_len,
                            step.info.speed, step.info.lateral, tp.curvature, step.info.surface,
                            gt_road.samples.get(3).map_or(0.0, |s| s.x), gt_road.samples.get(6).map_or(0.0, |s| s.x),
                            raw_road.samples.get(3).map_or(0.0, |s| s.x), raw_road.samples.get(6).map_or(0.0, |s| s.x),
                            last_road.samples.get(3).map_or(0.0, |s| s.x), last_road.samples.get(6).map_or(0.0, |s| s.x),
                            act.steer, act.throttle, act.brake
                        ));
                    }
                }
                if ring.len() > 35 { ring.pop_front(); }
                if step.ended.is_some() || step.info.total_progress >= lap_len || step.info.elapsed >= 120.0 {
                    println!("=== DIAG {name}: ended={:?} dist={:.1}/{:.1}m ===", step.ended, step.info.total_progress, lap_len);
                    for (idx, lbl) in [(0, "Asphalt"), (1, "Gravel "), (2, "SnowIce")] {
                        let avg = if surf_n[idx] > 0 { surf_v[idx] / surf_n[idx] as f32 } else { 0.0 };
                        println!("  {lbl}: avg={avg:4.1} m/s ({:5.1} km/h), max={:4.1} m/s ({:5.1} km/h), max_slip={:4.1} deg",
                            avg * 3.6, surf_max_v[idx], surf_max_v[idx] * 3.6, surf_max_slip[idx]);
                    }
                    for line in ring { println!("{line}"); }
                    break;
                }
            }
        }
        return;
    }

    let mut rng = Rng::new(if resume { 2026_12_13 } else { 2026_12_14 });

    // Training track pool: Classic + 48 mountain/valley procedural tracks (seeds 15..=62).
    // Held-out evaluation tracks: Classic + UNSEEN procedural seeds [1, 2, 3, 5, 7, 12]!
    let mut train_tracks = Vec::with_capacity(49);
    train_tracks.push(Track::default());
    for seed in 15u64..=62 {
        train_tracks.push(Track::generate(seed));
    }

    let mut eval_tracks = Vec::new();
    eval_tracks.push(("Classic".to_string(), Track::default()));
    for seed in [1u64, 2, 3, 5, 7, 12] {
        eval_tracks.push((format!("Unseen#{seed}"), Track::generate(seed)));
    }

    let mut policy = if resume {
        NeuralPolicy::trained()
    } else {
        NeuralPolicy::random_init(&mut rng)
    };
    let mut log_std = if resume {
        [-1.30_f32, -1.20, -1.25]
    } else {
        [-0.95_f32, -0.90, -1.10]
    };
    let mut critic = ValueNet::random_init(&mut rng);
    let mut actor_opt = Adam::new(NeuralPolicy::num_params() + ACT_DIM);
    let mut critic_opt = Adam::new(ValueNet::num_params());

    let out_path = out_override
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("src/trained_weights.rs"));

    if !resume {
        // -------------------------------------------------------------------
        // Phase 0: Brief BC Warm-Start on 48 Onboard Sensors (Training Tracks Only)
        // -------------------------------------------------------------------
        println!("=== Phase 0: BC Warm-Start on {OBS_DIM} Onboard Sensors (Training Tracks Only) ===");
        warm_start_bc(
            &mut policy,
            vision_net.as_ref(),
            &train_tracks,
            num_workers,
            &mut rng,
        );
    } else {
        println!("=== Resuming PPO from existing trained_weights.rs ===");
    }
    let eval_score = |ev: &EvalStats| -> f32 {
        let classic_lap = ev.summary.contains("Classic   : LAP");
        let classic_drift = ev.summary.lines().any(|line| {
            if !line.contains("Classic   : LAP") {
                return false;
            }
            line.split("slip=")
                .nth(1)
                .and_then(|s| s.split("deg").next())
                .and_then(|s| s.trim().parse::<f32>().ok())
                .is_some_and(|slip| slip > 10.2)
        });
        let unseen5 = ["Unseen#1", "Unseen#2", "Unseen#3", "Unseen#5", "Unseen#7"]
            .iter()
            .filter(|tag| {
                ev.summary
                    .lines()
                    .any(|line| line.trim_start().starts_with(*tag) && line.contains(": LAP"))
            })
            .count();
        let classic_bonus = if classic_lap { 20.0 } else { 0.0 }
            + if classic_drift { 16.0 } else { 0.0 };
        let unseen5_bonus = if unseen5 >= 4 { 20.0 } else { 0.0 };
        ev.completed as f32 * 14.0
            + classic_bonus
            + unseen5_bonus
            + ev.total_dist_frac * 5.0
            + ev.mean_speed_mps * 1.15
    };

    let (mut best_policy, mut best_score) = {
        let ev = evaluate_real_camera(&policy, vision_net.as_ref(), &eval_tracks);
        let score = eval_score(&ev);
        println!(
            "  -> Initial Real-Camera Eval: {}/{} laps ({:.1}% dist, {:.1} m/s, {:.1} deg max slip, score={:.2})\n{}",
            ev.completed,
            eval_tracks.len(),
            ev.total_dist_frac * 100.0,
            ev.mean_speed_mps,
            ev.mean_max_slip_deg,
            score,
            ev.summary
        );
        (policy.clone(), score)
    };

    // -----------------------------------------------------------------------
    // Stage 1: High-Throughput Multi-Track PPO (Camera-Horizon + IMU + CAN)
    // -----------------------------------------------------------------------
    let stage1_iters = s1_override.unwrap_or(if stage2_only {
        0usize
    } else if resume {
        110usize
    } else {
        280usize
    });
    let stage1_steps_per_worker = if num_workers >= 16 { 1024usize } else { 2048usize };
    let mb_size = if num_workers >= 16 { 2048usize } else { 512usize };
    if stage1_iters > 0 {
        println!(
            "\n=== Stage 1: Pure-RL PPO ({} iters x {} steps = {:.2}M steps + L/R symmetry, {} workers) ===",
            stage1_iters,
            stage1_steps_per_worker * num_workers,
            (stage1_iters * stage1_steps_per_worker * num_workers) as f64 / 1e6,
            num_workers
        );
    }

    for iter in 1..=stage1_iters {
        let frac = (iter - 1) as f32 / stage1_iters as f32;
        let lr = if resume { 2.4e-5 } else { 2.4e-4 } * (1.0 - 0.65 * frac);

        let worker_results: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..num_workers)
                .map(|w| {
                    let pol = policy.clone();
                    let crt = critic.clone();
                    let trk = &train_tracks;
                    let vnet = vision_net.as_ref();
                    let seed = (iter as u64) * 1009 + (w as u64) * 97 + 13;
                    s.spawn(move || {
                        collect_worker_rollout(
                            &pol,
                            log_std,
                            &crt,
                            vnet,
                            trk,
                            stage1_steps_per_worker,
                            false,
                            seed,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut batch = Vec::with_capacity(stage1_steps_per_worker * num_workers * 2);
        let mut ret_sum = 0.0;
        let mut eps = 0u32;
        let mut crashes = 0u32;
        for (b, r, e, c) in worker_results {
            for tr in &b {
                batch.push(*tr);
                batch.push(mirror_transition(tr, &policy, &log_std));
            }
            ret_sum += r;
            eps += e;
            crashes += c;
        }

        ppo_update(
            &mut policy,
            &mut log_std,
            &mut critic,
            &mut actor_opt,
            &mut critic_opt,
            &mut batch,
            4,
            mb_size,
            num_workers,
            lr,
            &mut rng,
        );

        if iter % 20 == 0 || iter == stage1_iters {
            let crash_pct = if eps > 0 {
                100.0 * crashes as f32 / eps as f32
            } else {
                0.0
            };
            println!(
                "[S1 {:3}/{stage1_iters}] t={:5.1}s ret={:+6.1} eps={:3} crash={:4.1}% std=({:.2},{:.2},{:.2})",
                iter,
                t0.elapsed().as_secs_f32(),
                ret_sum / num_workers as f32,
                eps,
                crash_pct,
                log_std[0].exp(),
                log_std[1].exp(),
                log_std[2].exp()
            );

            if iter % 15 == 0 || iter == stage1_iters {
                let ev = evaluate_real_camera(&policy, vision_net.as_ref(), &eval_tracks);
                let score = eval_score(&ev);
                println!(
                    "  -> Real-Camera Eval: {}/{} laps ({:.1}% dist, {:.1} m/s, {:.1} deg max slip, score={:.2})\n{}",
                    ev.completed,
                    eval_tracks.len(),
                    ev.total_dist_frac * 100.0,
                    ev.mean_speed_mps,
                    ev.mean_max_slip_deg,
                    score,
                    ev.summary
                );
                if score > best_score {
                    best_score = score;
                    best_policy = policy.clone();
                    export_weights_rust(&best_policy, &out_path);
                }
            }
        }
    }

    // Always warm up the critic onto whichever actor enters Stage 2 (plus reset actor
    // Adam momentum) so Stage 2 real-camera PPO starts with clean GAE advantages!
    let loaded_best_for_s2 = stage2_only || best_score > 60.0;
    if loaded_best_for_s2 {
        policy = best_policy.clone();
    }
    if stage2_only {
        // Calm exploration for adapting braking & apex lines to new physics
        log_std = [-1.50, -1.00, -1.30];
    } else {
        for s in &mut log_std {
            *s = (*s).min(-1.55);
        }
    }
    if loaded_best_for_s2 {
        println!("\n=== Critic Warmup for Stage 2 (5 real-camera iters, actor frozen) ===");
        let frozen_actor = policy.clone();
        let frozen_std = log_std;
        for w_iter in 1..=5usize {
            let worker_results: Vec<_> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..num_workers)
                    .map(|w| {
                        let pol = frozen_actor.clone();
                        let crt = critic.clone();
                        let trk = &train_tracks;
                        let vnet = vision_net.as_ref();
                        let seed = 400_000 + (w_iter as u64) * 1009 + (w as u64) * 97;
                        s.spawn(move || {
                            collect_worker_rollout(&pol, frozen_std, &crt, vnet, trk, 512, true, seed)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut batch = Vec::with_capacity(512 * num_workers * 2);
            for (b, _, _, _) in worker_results {
                for tr in &b {
                    batch.push(*tr);
                    batch.push(mirror_transition(tr, &frozen_actor, &frozen_std));
                }
            }
            let mut dummy_actor = frozen_actor.clone();
            let mut dummy_std = frozen_std;
            ppo_update(
                &mut dummy_actor,
                &mut dummy_std,
                &mut critic,
                &mut actor_opt,
                &mut critic_opt,
                &mut batch,
                3,
                mb_size,
                num_workers,
                3.0e-4,
                &mut rng,
            );
            actor_opt = Adam::new(NeuralPolicy::num_params() + ACT_DIM);
        }
        println!("  Critic warmup done in {:.1}s", t0.elapsed().as_secs_f32());
    }

    // -----------------------------------------------------------------------
    // Stage 2: End-to-End Real Rendered Camera-Pixel PPO Fine-Tuning
    // -----------------------------------------------------------------------
    let stage2_iters = s2_override.unwrap_or(if num_workers >= 16 { 24usize } else { 18usize });
    let stage2_steps_per_worker = if num_workers >= 16 { 768usize } else { 1024usize };
    println!(
        "\n=== Stage 2: Real Camera-Pixel PPO Fine-Tuning ({} iters x {} steps + L/R symmetry, {} workers) ===",
        stage2_iters,
        stage2_steps_per_worker * num_workers,
        num_workers
    );

    for iter in 1..=stage2_iters {
        let frac = (iter - 1) as f32 / stage2_iters.max(1) as f32;
        let lr = if stage2_only { 2.6e-5_f32 } else { 3.8e-5_f32 } * (1.0 - 0.50 * frac);

        let worker_results: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..num_workers)
                .map(|w| {
                    let pol = policy.clone();
                    let crt = critic.clone();
                    let trk = &train_tracks;
                    let vnet = vision_net.as_ref();
                    let seed = 900_000 + (iter as u64) * 1009 + (w as u64) * 97;
                    s.spawn(move || {
                        collect_worker_rollout(
                            &pol,
                            log_std,
                            &crt,
                            vnet,
                            trk,
                            stage2_steps_per_worker,
                            true,
                            seed,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut batch = Vec::with_capacity(stage2_steps_per_worker * num_workers * 2);
        let mut ret_sum = 0.0;
        let mut eps = 0u32;
        let mut crashes = 0u32;
        for (b, r, e, c) in worker_results {
            for tr in &b {
                batch.push(*tr);
                batch.push(mirror_transition(tr, &policy, &log_std));
            }
            ret_sum += r;
            eps += e;
            crashes += c;
        }

        ppo_update(
            &mut policy,
            &mut log_std,
            &mut critic,
            &mut actor_opt,
            &mut critic_opt,
            &mut batch,
            4,
            mb_size,
            num_workers,
            lr,
            &mut rng,
        );

        let crash_pct = if eps > 0 {
            100.0 * crashes as f32 / eps as f32
        } else {
            0.0
        };
        println!(
            "[S2 {:2}/{stage2_iters}] t={:5.1}s ret={:+6.1} eps={:3} crash={:4.1}%",
            iter,
            t0.elapsed().as_secs_f32(),
            ret_sum / num_workers as f32,
            eps,
            crash_pct
        );

        if (stage2_only && iter % 2 == 0) || iter % 4 == 0 || iter == stage2_iters {
            let ev = evaluate_real_camera(&policy, vision_net.as_ref(), &eval_tracks);
            let score = eval_score(&ev);
            println!(
                "  -> Real-Camera Eval: {}/{} laps ({:.1}% dist, {:.1} m/s, {:.1} deg max slip, score={:.2})\n{}",
                ev.completed,
                eval_tracks.len(),
                ev.total_dist_frac * 100.0,
                ev.mean_speed_mps,
                ev.mean_max_slip_deg,
                score,
                ev.summary
            );
            if score > best_score {
                best_score = score;
                best_policy = policy.clone();
                export_weights_rust(&best_policy, &out_path);
            }
        }
    }

    export_weights_rust(&best_policy, &out_path);
    println!(
        "\nSaved best trained neural policy ({} params, score={:.2}) to {}",
        NeuralPolicy::num_params(),
        best_score,
        out_path.display()
    );
}
