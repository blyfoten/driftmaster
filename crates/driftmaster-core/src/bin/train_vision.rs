//! Separate Vision Road-Prediction Trainer (`RoadVisionNet`).
//!
//! Drives a smooth, zero-slip **sine-wave calibration car** around the centerline
//! of 33 diverse mixed-surface tracks (Classic + 32 procedural circuits),
//! rendering the windshield-top camera paired with exact ground-truth road
//! geometry out to 90 m, and trains a compact pure-Rust 2D CNN with photometric
//! domain randomization + L/R mirror symmetry.
//!
//! Run with:
//! ```bash
//! cargo run --release -p driftmaster-core --bin train_vision
//! ```

use std::fs;
use std::path::Path;
use std::time::Instant;

use glam::{Quat, Vec2, Vec3};

use driftmaster_core::camera::{render_hood_camera, render_hood_camera_randomized, CameraConfig};
use driftmaster_core::env::Rng;
use driftmaster_core::math::Transform;
use driftmaster_core::track::Track;
use driftmaster_core::vision_net::{
    augment_photometric, extract_cnn_input, ground_truth_road_target, mirror_cnn_input,
    mirror_target, RoadVisionNet, IMG_LEN, OUT_DIM,
};

const NUM_WORKERS: usize = 4;

#[derive(Clone)]
struct VisionSample {
    img: [f32; IMG_LEN],
    tilt: [f32; 2],
    tgt: [f32; OUT_DIM],
}

/// Generates smooth sine-wave centerline sweep samples along `track` (slow
/// calibration driving without sliding/drifting, plus natural cornering/roll
/// attitudes so the CNN generalizes cleanly to both calibration and racing).
fn collect_sine_wave_track(
    track: &Track,
    cfg: &CameraConfig,
    num_frames: usize,
    seed: u64,
    include_mirror: bool,
    domain_rand_prob: f32,
) -> Vec<VisionSample> {
    let mut rng = Rng::new(seed);
    let len = track.length();
    let mut out = Vec::with_capacity(if include_mirror {
        num_frames * 2
    } else {
        num_frames
    });

    // Multiple smooth sine-wave passes at varying wavelengths & amplitudes + drift yaw pass
    let passes = 5usize;
    let per_pass = (num_frames / passes).max(1);

    for pass in 0..passes {
        let phase = rng.range(0.0, std::f32::consts::TAU);
        let freq = rng.range(0.035, 0.085); // rad/m -> 75..180 m wavelength
        let amp_frac = match pass {
            0 => 0.25, // near centerline
            1 => 0.48, // medium sine wave
            2 => 0.68, // wide sine wave near curbs
            3 => 0.58, // sine wave + cornering yaw offsets
            _ => 0.78, // wide recovery / high-slip rally drift angles
        };

        for i in 0..per_pass {
            let s = ((i as f32 + rng.range(0.0, 0.85)) / per_pass as f32) * len;
            let pt = track.at_s(s);
            let half_w = pt.width * 0.5;

            let wave = (freq * s + phase).sin();
            let d_wave_ds = freq * (freq * s + phase).cos();
            let lat = wave * amp_frac * half_w;
            let sine_yaw = (d_wave_ds * amp_frac * half_w).atan();
            let extra_yaw = match pass {
                3 => rng.range(-0.36, 0.36), // +-20 deg cornering
                4 => rng.range(-0.62, 0.62), // +-35 deg full rally drift
                _ => rng.range(-0.14, 0.14),
            };

            let left = Vec2::new(pt.tangent.y, -pt.tangent.x);
            let wx = pt.pos.x + left.x * lat;
            let wz = pt.pos.z + left.y * lat;
            let ground = track.sample_ground(wx, wz);
            let wy = ground.height + 0.50 + rng.range(-0.05, 0.05);

            // Align car chassis to actual road slope + realistic suspension pitch/roll
            let yaw = pt.tangent.x.atan2(pt.tangent.y) + sine_yaw + extra_yaw;
            let fwd_flat = Vec3::new(yaw.sin(), 0.0, yaw.cos());
            let slope_pitch = -(ground.slope.x * fwd_flat.x + ground.slope.y * fwd_flat.z).atan();
            let left_flat = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
            let slope_roll = (ground.slope.x * left_flat.x + ground.slope.y * left_flat.z).atan();

            let pitch = slope_pitch + rng.range(-0.05, 0.05);
            let roll = slope_roll + rng.range(-0.06, 0.06);
            let rot = Quat::from_rotation_y(yaw)
                * Quat::from_rotation_x(pitch)
                * Quat::from_rotation_z(roll);

            let tf = Transform::from_xyz(wx, wy, wz).with_rotation(rot);
            let frame = if rng.unit() < domain_rand_prob {
                render_hood_camera_randomized(track, &tf, cfg, &mut rng)
            } else {
                render_hood_camera(track, &tf, cfg)
            };
            let img = extract_cnn_input(&frame);
            let g_up = rot.inverse() * Vec3::Y;
            let tilt = [g_up.x, g_up.z];
            let (tgt, _) = ground_truth_road_target(track, &tf, cfg);

            out.push(VisionSample { img, tilt, tgt });
            if include_mirror {
                out.push(VisionSample {
                    img: mirror_cnn_input(&img),
                    tilt: [-tilt[0], tilt[1]],
                    tgt: mirror_target(&tgt),
                });
            }
        }
    }

    out
}

/// Computes per-sample loss & output gradient `dL/d(out)`:
/// - Distance-weighted MSE on `x(z)` at 10 forward distances (`5..90 m`)
/// - MSE on `half_w`, `heading`, `near_k`, `peak_k`, `peak_dist`, `far_z`
/// - Softmax Cross-Entropy on `near`, `mid`, and `far` surface logits
fn loss_and_grad(out: &[f32; OUT_DIM], tgt: &[f32; OUT_DIM]) -> (f32, [f32; OUT_DIM]) {
    let mut loss = 0.0_f32;
    let mut grad = [0.0_f32; OUT_DIM];

    // Weight near/mid road centerline points strongly while keeping far 62..90m accurate
    let x_weights: [f32; 10] = [2.6, 2.4, 2.2, 2.0, 1.8, 1.6, 1.4, 1.1, 0.9, 0.75];
    for i in 0..10 {
        let diff = out[i] - tgt[i];
        let w = x_weights[i];
        loss += 0.5 * w * diff * diff;
        grad[i] = w * diff;
    }

    // half_w, heading, near_k, peak_k, peak_dist
    let scalar_w = [(10usize, 1.0_f32), (11, 2.0), (12, 1.0), (13, 1.0), (14, 0.8), (24, 1.2)];
    for (idx, w) in scalar_w {
        let diff = out[idx] - tgt[idx];
        loss += 0.5 * w * diff * diff;
        grad[idx] = w * diff;
    }

    // Softmax Cross-Entropy for near (15..18), mid (18..21), far (21..24) surfaces
    let ce_w = 0.35_f32;
    for base in [15usize, 18, 21] {
        let m = out[base].max(out[base + 1]).max(out[base + 2]);
        let e0 = (out[base] - m).exp();
        let e1 = (out[base + 1] - m).exp();
        let e2 = (out[base + 2] - m).exp();
        let sum = e0 + e1 + e2;
        let probs = [e0 / sum, e1 / sum, e2 / sum];
        for c in 0..3 {
            let y = tgt[base + c];
            if y > 0.5 {
                loss -= ce_w * probs[c].max(1e-7).ln();
            }
            grad[base + c] = ce_w * (probs[c] - y);
        }
    }

    (loss, grad)
}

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
        let wd = 1e-4_f32;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);

        let sq_norm: f32 = grads.iter().map(|g| g * g).sum();
        let norm = sq_norm.sqrt();
        let scale = if norm > 5.0 { 5.0 / norm } else { 1.0 };

        for i in 0..params.len() {
            let g = grads[i] * scale + wd * params[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

struct ValMetrics {
    rmse_m: [f32; 10],
    near_surf_acc: f32,
    mid_surf_acc: f32,
    far_surf_acc: f32,
    mean_rmse_50m: f32,
}

fn evaluate(net: &RoadVisionNet, val: &[VisionSample]) -> ValMetrics {
    let mut sq_err = [0.0_f64; 10];
    let mut near_ok = 0usize;
    let mut mid_ok = 0usize;
    let mut far_ok = 0usize;

    let argmax3 = |s: &[f32]| -> usize {
        if s[2] >= s[1] && s[2] >= s[0] {
            2
        } else if s[1] >= s[0] {
            1
        } else {
            0
        }
    };

    for sample in val {
        let out = net.forward_cache(&sample.img, sample.tilt).out;
        for i in 0..10 {
            let err_m = (out[i] - sample.tgt[i]) as f64 * 25.0;
            sq_err[i] += err_m * err_m;
        }
        if argmax3(&out[15..18]) == argmax3(&sample.tgt[15..18]) {
            near_ok += 1;
        }
        if argmax3(&out[18..21]) == argmax3(&sample.tgt[18..21]) {
            mid_ok += 1;
        }
        if argmax3(&out[21..24]) == argmax3(&sample.tgt[21..24]) {
            far_ok += 1;
        }
    }

    let n = val.len().max(1) as f64;
    let mut rmse_m = [0.0_f32; 10];
    for i in 0..10 {
        rmse_m[i] = (sq_err[i] / n).sqrt() as f32;
    }
    let mean_rmse_50m = (rmse_m[0] + rmse_m[1] + rmse_m[2] + rmse_m[3] + rmse_m[4] + rmse_m[5] + rmse_m[6]) / 7.0;
    ValMetrics {
        rmse_m,
        near_surf_acc: 100.0 * near_ok as f32 / n as f32,
        mid_surf_acc: 100.0 * mid_ok as f32 / n as f32,
        far_surf_acc: 100.0 * far_ok as f32 / n as f32,
        mean_rmse_50m,
    }
}

fn main() {
    let t0 = Instant::now();
    let cfg = CameraConfig::default();

    // Training tracks: Classic + 32 procedural tracks (seeds 10..=41).
    // Validation tracks: 5 held-out UNSEEN procedural circuits (seeds 1, 2, 3, 5, 7)!
    let mut train_tracks = Vec::with_capacity(33);
    train_tracks.push(Track::default());
    for seed in 10u64..=41 {
        train_tracks.push(Track::generate(seed));
    }
    let val_tracks: Vec<Track> = [1u64, 2, 3, 5, 7]
        .iter()
        .map(|&s| Track::generate(s))
        .collect();

    println!(
        "=== Collecting Sine-Wave Windshield-Camera Dataset ({} train tracks, {} held-out unseen val tracks) ===",
        train_tracks.len(),
        val_tracks.len()
    );

    // Parallel sine-wave dataset generation
    let train_data: Vec<VisionSample> = std::thread::scope(|s| {
        let chunks: Vec<&[Track]> = train_tracks
            .chunks((train_tracks.len() + NUM_WORKERS - 1) / NUM_WORKERS)
            .collect();
        let handles: Vec<_> = chunks
            .into_iter()
            .enumerate()
            .map(|(wi, chunk)| {
                s.spawn(move || {
                    let mut local = Vec::new();
                    for (ti, trk) in chunk.iter().enumerate() {
                        let mut part = collect_sine_wave_track(
                            trk,
                            &cfg,
                            500,
                            50_000 + (wi as u64) * 1009 + (ti as u64) * 37,
                            true,
                            0.85,
                        );
                        local.append(&mut part);
                    }
                    local
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.append(&mut h.join().unwrap());
        }
        all
    });

    let val_clean: Vec<VisionSample> = std::thread::scope(|s| {
        let handles: Vec<_> = val_tracks
            .iter()
            .enumerate()
            .map(|(i, trk)| {
                s.spawn(move || {
                    collect_sine_wave_track(trk, &cfg, 250, 999_000 + i as u64 * 53, false, 0.0)
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.append(&mut h.join().unwrap());
        }
        all
    });

    let val_pbr: Vec<VisionSample> = std::thread::scope(|s| {
        let handles: Vec<_> = val_tracks
            .iter()
            .enumerate()
            .map(|(i, trk)| {
                s.spawn(move || {
                    collect_sine_wave_track(trk, &cfg, 250, 777_000 + i as u64 * 59, false, 1.0)
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.append(&mut h.join().unwrap());
        }
        all
    });

    println!(
        "Collected {} train samples (85% Bevy-PBR domain-rand + L/R mirror) + {} clean & {} PBR unseen val samples in {:.1}s",
        train_data.len(),
        val_clean.len(),
        val_pbr.len(),
        t0.elapsed().as_secs_f32()
    );

    let mut rng = Rng::new(2026_12_11);
    let mut net = RoadVisionNet::random_init(&mut rng);
    let n_params = RoadVisionNet::num_params();
    let mut opt = Adam::new(n_params);

    let epochs = 34usize;
    let batch_size = 64usize;
    let n = train_data.len();
    let mut indices: Vec<usize> = (0..n).collect();
    let mut best_net = net.clone();
    let mut best_rmse = f32::MAX;

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/vision_net.bin");

    println!(
        "=== Training RoadVisionNet 3-Layer CNN ({} params, 48x18 crop, {} epochs) ===",
        n_params, epochs
    );

    for epoch in 1..=epochs {
        for i in (1..n).rev() {
            let j = (rng.unit() * (i + 1) as f32) as usize % (i + 1);
            indices.swap(i, j);
        }

        // Cosine learning rate decay 2.0e-3 -> 8.0e-5
        let cos_t = 0.5 * (1.0 + (std::f32::consts::PI * (epoch - 1) as f32 / epochs as f32).cos());
        let lr = 8.0e-5 + (2.0e-3 - 8.0e-5) * cos_t;

        let mut epoch_loss = 0.0_f64;
        let mut step_idx = 0u64;

        for chunk in indices.chunks(batch_size) {
            step_idx += 1;
            let mb = chunk.len() as f32;

            // Parallel gradient accumulation across NUM_WORKERS inside each minibatch
            let (mb_loss, total_grads) = std::thread::scope(|s| {
                let sub_len = (chunk.len() + NUM_WORKERS - 1) / NUM_WORKERS;
                let handles: Vec<_> = chunk
                    .chunks(sub_len)
                    .enumerate()
                    .map(|(wi, sub)| {
                        let net_ref = &net;
                        let td = &train_data;
                        let aug_seed =
                            (epoch as u64) * 1_000_003 + step_idx * 97 + (wi as u64) * 17;
                        s.spawn(move || {
                            let mut wrng = Rng::new(aug_seed);
                            let mut g = vec![0.0_f32; n_params];
                            let mut l_sum = 0.0_f64;
                            for &idx in sub {
                                let smp = &td[idx];
                                let mut img = smp.img;
                                if wrng.unit() < 0.80 {
                                    augment_photometric(&mut img, &mut wrng);
                                }
                                // Robust against live VIO g_up_body transient drift
                                let tilt = [
                                    smp.tilt[0] + wrng.range(-0.08, 0.08),
                                    smp.tilt[1] + wrng.range(-0.10, 0.10),
                                ];
                                let cache = net_ref.forward_cache(&img, tilt);
                                let (l, mut d_out) = loss_and_grad(&cache.out, &smp.tgt);
                                for d in &mut d_out {
                                    *d /= mb;
                                }
                                net_ref.backward_accumulate(&img, &cache, &d_out, &mut g);
                                l_sum += l as f64;
                            }
                            (l_sum, g)
                        })
                    })
                    .collect();

                let mut acc_loss = 0.0_f64;
                let mut acc_grads = vec![0.0_f32; n_params];
                for h in handles {
                    let (l, g) = h.join().unwrap();
                    acc_loss += l;
                    for i in 0..n_params {
                        acc_grads[i] += g[i];
                    }
                }
                (acc_loss, acc_grads)
            });

            epoch_loss += mb_loss;
            let mut params = net.to_vec();
            opt.step(&mut params, &total_grads, lr);
            net = RoadVisionNet::from_slice(&params);
        }

        if epoch == 1 || epoch % 5 == 0 || epoch == epochs {
            let vc = evaluate(&net, &val_clean);
            let vp = evaluate(&net, &val_pbr);
            let combined_rmse = 0.4 * vc.mean_rmse_50m + 0.6 * vp.mean_rmse_50m;
            println!(
                "[Ep {:2}/{epochs}] t={:5.1}s loss={:.4}\n  Clean Unseen RMSE: @10={:.2}m @23={:.2}m @40={:.2}m @62={:.2}m @90={:.2}m | Surf: {:.1}%/{:.1}%/{:.1}%\n  PBR   Unseen RMSE: @10={:.2}m @23={:.2}m @40={:.2}m @62={:.2}m @90={:.2}m | Surf: {:.1}%/{:.1}%/{:.1}%",
                epoch,
                t0.elapsed().as_secs_f32(),
                epoch_loss / n as f64,
                vc.rmse_m[1], vc.rmse_m[3], vc.rmse_m[5], vc.rmse_m[7], vc.rmse_m[9],
                vc.near_surf_acc, vc.mid_surf_acc, vc.far_surf_acc,
                vp.rmse_m[1], vp.rmse_m[3], vp.rmse_m[5], vp.rmse_m[7], vp.rmse_m[9],
                vp.near_surf_acc, vp.mid_surf_acc, vp.far_surf_acc,
            );
            if combined_rmse < best_rmse {
                best_rmse = combined_rmse;
                best_net = net.clone();
                fs::write(&out_path, best_net.to_bytes()).expect("write vision_net.bin");
            }
        }
    }

    fs::write(&out_path, best_net.to_bytes()).expect("write final vision_net.bin");
    println!(
        "\nSaved best RoadVisionNet ({} params, {:.1} KB, mean <=50m RMSE={:.2}m) to {}",
        n_params,
        best_net.to_bytes().len() as f32 / 1024.0,
        best_rmse,
        out_path.display()
    );
}
