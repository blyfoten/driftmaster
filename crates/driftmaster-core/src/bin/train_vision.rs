//! RoadVisionNet v2 Trainer (Real Bevy GPU Dataset + Software Domain Parity).
//!
//! Trains our Tesla/Comma-inspired `RoadVisionNet` v2 (`80x24x5` IMU-leveled
//! CoordConv + 4-layer Residual ConvNet + 1x1 Proj + 2-layer MLP, ~138.5k params)
//! using:
//! - Real Bevy GPU frames captured via `driftmaster --record-vision <dataset.bin>`
//!   (zero sim-to-real domain gap across 3D curbs, shadows, trees, mountain backdrops,
//!   PBR lighting, and 42 m elevation hills!)
//! - Mixed with randomized software-camera frames so headless `driftmaster-core`
//!   simulations stay equally sharp.
//! - Exact L/R mirror symmetry, RGB-only photometric augmentation (never corrupting
//!   geometric CoordConv channels), Smooth-L1 (Huber) loss + curve-slope consistency
//!   loss + Cross-Entropy surface classification + AdamW + Cosine LR decay across
//!   8 CPU threads!
//!
//! Run with:
//! ```bash
//! cargo run --release -p driftmaster-core --bin train_vision -- --bevy-dataset /path/to/dataset.bin
//! ```

use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use glam::{Quat, Vec2, Vec3};

use driftmaster_core::camera::{render_hood_camera, render_hood_camera_randomized, CameraConfig};
use driftmaster_core::env::Rng;
use driftmaster_core::math::Transform;
use driftmaster_core::track::Track;
use driftmaster_core::vision_net::{
    augment_photometric, build_cnn_input, extract_cnn_input, ground_truth_road_target,
    load_vision_dataset, mirror_cnn_input, mirror_target, RoadVisionNet, IMG_LEN, OUT_DIM,
};

const NUM_WORKERS: usize = 8;

#[derive(Clone)]
struct VisionSample {
    img: [f32; IMG_LEN],
    tilt: [f32; 2],
    tgt: [f32; OUT_DIM],
}

fn collect_software_track(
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

    let passes = 5usize;
    let per_pass = (num_frames / passes).max(1);

    for pass in 0..passes {
        let phase = rng.range(0.0, std::f32::consts::TAU);
        let freq = rng.range(0.032, 0.088);
        let amp_frac = match pass {
            0 => 0.24,
            1 => 0.48,
            2 => 0.70,
            3 => 0.60,
            _ => 0.80,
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
                3 => rng.range(-0.36, 0.36),
                4 => rng.range(-0.64, 0.64),
                _ => rng.range(-0.14, 0.14),
            };

            let left = Vec2::new(pt.tangent.y, -pt.tangent.x);
            let wx = pt.pos.x + left.x * lat;
            let wz = pt.pos.z + left.y * lat;
            let ground = track.sample_ground(wx, wz);
            let wy = ground.height + 0.50 + rng.range(-0.05, 0.05);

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
            let g_up = rot.inverse() * Vec3::Y;
            let img = extract_cnn_input(&frame, g_up);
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

/// Smooth-L1 (Huber) loss and derivative wrt `diff = pred - target`.
#[inline]
fn huber(diff: f32, delta: f32) -> (f32, f32) {
    let ad = diff.abs();
    if ad <= delta {
        (0.5 * diff * diff, diff)
    } else {
        (delta * (ad - 0.5 * delta), delta * diff.signum())
    }
}

/// Multi-task loss & gradient `dL/d(out)`:
/// - Distance-weighted Smooth-L1 on 10 lateral `x(z)` points (`5..90 m`)
/// - Curve-slope consistency loss on consecutive `x[i+1] - x[i]` pairs (keeps road smooth!)
/// - Distance-weighted Smooth-L1 on 10 vertical hill elevation `y(z)` points (`5..90 m`)
/// - Smooth-L1 on `half_w`, `heading`, `near_k`, `peak_k`, `peak_dist`, `far_z`
/// - Cross-Entropy on `near`, `mid`, `far` surface logits
fn loss_and_grad(out: &[f32; OUT_DIM], tgt: &[f32; OUT_DIM]) -> (f32, [f32; OUT_DIM]) {
    let mut loss = 0.0_f32;
    let mut grad = [0.0_f32; OUT_DIM];

    // 1. Lateral x(z) with strong near/mid focus and Huber robustness on extreme hairpins
    let x_weights: [f32; 10] = [3.2, 3.0, 2.7, 2.4, 2.1, 1.8, 1.5, 1.25, 1.05, 0.85];
    for i in 0..10 {
        let (l, g) = huber(out[i] - tgt[i], 0.32); // 0.32 * 25m = 8.0m transition
        let w = x_weights[i];
        loss += w * l;
        grad[i] += w * g;
    }

    // 2. First-difference slope consistency loss: enforces smooth derivative dx/dz!
    let slope_w = 0.85_f32;
    for i in 0..9 {
        let pred_d = out[i + 1] - out[i];
        let tgt_d = tgt[i + 1] - tgt[i];
        let (l, g) = huber(pred_d - tgt_d, 0.25);
        loss += slope_w * l;
        grad[i + 1] += slope_w * g;
        grad[i] -= slope_w * g;
    }

    // 3. Vertical 3D hill elevation y(z) (scaled by 10m)
    let y_weights: [f32; 10] = [0.9, 1.0, 1.1, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
    for i in 0..10 {
        let (l, g) = huber(out[10 + i] - tgt[10 + i], 0.35);
        let w = y_weights[i];
        loss += w * l;
        grad[10 + i] += w * g;
    }

    // 4. Scalar geometry heads: half_w, heading, near_k, peak_k, peak_dist, far_z
    let scalar_w = [
        (20usize, 1.0_f32),
        (21, 2.2),
        (22, 1.2),
        (23, 1.2),
        (24, 0.8),
        (34, 1.1),
    ];
    for (idx, w) in scalar_w {
        let (l, g) = huber(out[idx] - tgt[idx], 0.40);
        loss += w * l;
        grad[idx] += w * g;
    }

    // 5. Softmax Cross-Entropy for near (25..28), mid (28..31), far (31..34) surfaces
    let ce_w = 0.30_f32;
    for base in [25usize, 28, 31] {
        let m = out[base].max(out[base + 1]).max(out[base + 2]);
        let e0 = (out[base] - m).exp();
        let e1 = (out[base + 1] - m).exp();
        let e2 = (out[base + 2] - m).exp();
        let inv_s = 1.0 / (e0 + e1 + e2);
        let probs = [e0 * inv_s, e1 * inv_s, e2 * inv_s];
        for k in 0..3 {
            let p = probs[k].clamp(1e-6, 1.0);
            if tgt[base + k] > 0.5 {
                loss -= ce_w * p.ln();
            }
            grad[base + k] += ce_w * (p - tgt[base + k]);
        }
    }

    (loss, grad)
}

#[derive(Default)]
struct EvalMetrics {
    loss: f32,
    rmse_x_near_m: f32, // 5..16 m
    rmse_x_mid_m: f32,  // 23..40 m
    rmse_x_far_m: f32,  // 50..90 m
    rmse_y_all_m: f32,  // 3D hill elevation RMSE across 5..90 m
    surf_near_acc: f32,
    surf_mid_acc: f32,
    surf_far_acc: f32,
}

fn evaluate(net: &RoadVisionNet, samples: &[VisionSample]) -> EvalMetrics {
    if samples.is_empty() {
        return EvalMetrics::default();
    }
    let chunk = (samples.len() + NUM_WORKERS - 1) / NUM_WORKERS;
    let partials: Vec<(f64, f64, f64, f64, f64, usize, usize, usize)> = std::thread::scope(|s| {
        let handles: Vec<_> = samples
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut loss_sum = 0.0_f64;
                    let mut se_near = 0.0_f64;
                    let mut se_mid = 0.0_f64;
                    let mut se_far = 0.0_f64;
                    let mut se_y = 0.0_f64;
                    let mut ok_near = 0usize;
                    let mut ok_mid = 0usize;
                    let mut ok_far = 0usize;

                    for samp in part {
                        let out = net.forward(&samp.img, samp.tilt);
                        let (l, _) = loss_and_grad(&out, &samp.tgt);
                        loss_sum += l as f64;
                        for i in 0..3 {
                            let dx = (out[i] - samp.tgt[i]) as f64 * 25.0;
                            se_near += dx * dx;
                        }
                        for i in 3..6 {
                            let dx = (out[i] - samp.tgt[i]) as f64 * 25.0;
                            se_mid += dx * dx;
                        }
                        for i in 6..10 {
                            let dx = (out[i] - samp.tgt[i]) as f64 * 25.0;
                            se_far += dx * dx;
                        }
                        for i in 0..10 {
                            let dy = (out[10 + i] - samp.tgt[10 + i]) as f64 * 10.0;
                            se_y += dy * dy;
                        }
                        let argmax3 = |a: &[f32]| -> usize {
                            if a[2] >= a[1] && a[2] >= a[0] {
                                2
                            } else if a[1] >= a[0] {
                                1
                            } else {
                                0
                            }
                        };
                        if argmax3(&out[25..28]) == argmax3(&samp.tgt[25..28]) {
                            ok_near += 1;
                        }
                        if argmax3(&out[28..31]) == argmax3(&samp.tgt[28..31]) {
                            ok_mid += 1;
                        }
                        if argmax3(&out[31..34]) == argmax3(&samp.tgt[31..34]) {
                            ok_far += 1;
                        }
                    }
                    (
                        loss_sum, se_near, se_mid, se_far, se_y, ok_near, ok_mid, ok_far,
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let n = samples.len() as f64;
    let mut loss_sum = 0.0;
    let mut se_near = 0.0;
    let mut se_mid = 0.0;
    let mut se_far = 0.0;
    let mut se_y = 0.0;
    let mut ok_near = 0usize;
    let mut ok_mid = 0usize;
    let mut ok_far = 0usize;
    for p in partials {
        loss_sum += p.0;
        se_near += p.1;
        se_mid += p.2;
        se_far += p.3;
        se_y += p.4;
        ok_near += p.5;
        ok_mid += p.6;
        ok_far += p.7;
    }

    EvalMetrics {
        loss: (loss_sum / n) as f32,
        rmse_x_near_m: (se_near / (3.0 * n)).sqrt() as f32,
        rmse_x_mid_m: (se_mid / (3.0 * n)).sqrt() as f32,
        rmse_x_far_m: (se_far / (4.0 * n)).sqrt() as f32,
        rmse_y_all_m: (se_y / (10.0 * n)).sqrt() as f32,
        surf_near_acc: (ok_near as f64 / n * 100.0) as f32,
        surf_mid_acc: (ok_mid as f64 / n * 100.0) as f32,
        surf_far_acc: (ok_far as f64 / n * 100.0) as f32,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut bevy_dataset_path: Option<String> = None;
    let mut epochs = 42usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bevy-dataset" if i + 1 < args.len() => {
                i += 1;
                bevy_dataset_path = Some(args[i].clone());
            }
            "--epochs" if i + 1 < args.len() => {
                i += 1;
                epochs = args[i].parse().unwrap_or(42);
            }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let cfg = CameraConfig::default();
    let n_params = RoadVisionNet::num_params();

    println!("==========================================================================");
    println!("  DriftMaster RoadVisionNet v2 Trainer (CoordConv + ResBlock + 3D y(z))");
    println!(
        "  Input: 80x24x5 (RGB + IMU rx/ry) | Params: {n_params} ({:.1} KB) | Workers: {NUM_WORKERS}",
        (n_params * 4) as f32 / 1024.0
    );
    println!("==========================================================================");

    let mut train_samples: Vec<VisionSample> = Vec::new();
    let mut val_bevy_samples: Vec<VisionSample> = Vec::new();

    // 1. Load real Bevy GPU dataset if provided (primary training & real-GPU validation!)
    if let Some(ref path) = bevy_dataset_path {
        let mut reader = BufReader::new(File::open(path).expect("failed to open bevy dataset"));
        let recorded = load_vision_dataset(&mut reader).expect("failed to parse bevy dataset");
        let mut bevy_train_raw = 0usize;
        let mut bevy_val_raw = 0usize;
        for rec in recorded {
            let g_up = Vec3::from_array(rec.g_up);
            let img = build_cnn_input(&rec.rgb_u8, &cfg, g_up);
            let tilt = [g_up.x, g_up.z];
            let sample = VisionSample {
                img,
                tilt,
                tgt: rec.tgt,
            };
            if rec.track_seed >= 200 {
                val_bevy_samples.push(sample);
                bevy_val_raw += 1;
            } else {
                let mirrored = VisionSample {
                    img: mirror_cnn_input(&sample.img),
                    tilt: [-tilt[0], tilt[1]],
                    tgt: mirror_target(&sample.tgt),
                };
                train_samples.push(sample);
                train_samples.push(mirrored);
                bevy_train_raw += 1;
            }
        }
        println!(
            "Loaded real Bevy GPU dataset '{path}': {bevy_train_raw} train (-> {} w/ mirror) + {bevy_val_raw} unseen Bevy val frames in {:.1}s",
            bevy_train_raw * 2,
            t0.elapsed().as_secs_f32()
        );
    }

    // 2. Also mix in software-camera samples so headless tests stay razor-sharp!
    let t_sw = Instant::now();
    let sw_train_seeds: Vec<(u64, usize)> = {
        let mut v = vec![(0u64, 300usize)];
        for s in 15..=32u64 {
            v.push((s, 200usize));
        }
        v
    };
    let sw_val_seeds: Vec<u64> = vec![201, 202, 203, 204];

    let sw_train_parts: Vec<Vec<VisionSample>> = std::thread::scope(|s| {
        let chunk = (sw_train_seeds.len() + NUM_WORKERS - 1) / NUM_WORKERS;
        let handles: Vec<_> = sw_train_seeds
            .chunks(chunk)
            .map(|batch| {
                s.spawn(move || {
                    let mut local = Vec::new();
                    for &(seed, count) in batch {
                        let trk = if seed == 0 {
                            Track::default()
                        } else {
                            Track::generate(seed)
                        };
                        local.extend(collect_software_track(
                            &trk,
                            &cfg,
                            count,
                            seed ^ 0xBEEF_1234,
                            true,
                            0.55,
                        ));
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut sw_train_count = 0usize;
    for part in sw_train_parts {
        sw_train_count += part.len();
        train_samples.extend(part);
    }

    let mut val_sw_samples: Vec<VisionSample> = Vec::new();
    for &seed in &sw_val_seeds {
        let trk = Track::generate(seed);
        val_sw_samples.extend(collect_software_track(
            &trk,
            &cfg,
            180,
            seed ^ 0xCAFE_9999,
            false,
            0.0,
        ));
    }

    println!(
        "Generated {sw_train_count} software train + {} software val frames in {:.1}s | TOTAL train = {}",
        val_sw_samples.len(),
        t_sw.elapsed().as_secs_f32(),
        train_samples.len(),
    );

    let mut rng = Rng::new(0x7E51_A002_2026_0001);
    let mut net = RoadVisionNet::random_init(&mut rng);
    let mut weights = net.to_vec();
    let mut m = vec![0.0_f32; n_params];
    let mut v = vec![0.0_f32; n_params];
    let mut best_weights = weights.clone();
    let mut best_val_score = f32::MAX;

    let batch_size = 96usize;
    let base_lr = 1.6e-3_f32;
    let min_lr = 1.2e-4_f32;
    let weight_decay = 1.5e-4_f32;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;
    let mut adam_step = 0u32;

    let mut order: Vec<usize> = (0..train_samples.len()).collect();

    for epoch in 1..=epochs {
        let ep_t0 = Instant::now();
        // Fisher-Yates shuffle
        for idx in (1..order.len()).rev() {
            let j = (rng.unit() * (idx + 1) as f32) as usize % (idx + 1);
            order.swap(idx, j);
        }

        // Cosine learning rate decay with 2-epoch linear warmup
        let progress = (epoch - 1) as f32 / (epochs - 1).max(1) as f32;
        let lr = if epoch <= 2 {
            base_lr * (epoch as f32 / 2.0)
        } else {
            min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
        };

        let mut ep_loss_sum = 0.0_f64;
        let mut ep_cnt = 0usize;

        for batch_idx in order.chunks(batch_size) {
            let b_len = batch_idx.len();
            let worker_chunk = (b_len + NUM_WORKERS - 1) / NUM_WORKERS;
            let base_seed = (epoch as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(adam_step as u64 * 97);

            let (batch_loss, grads) = std::thread::scope(|s| {
                let net_ref = &net;
                let train_ref = &train_samples;
                let handles: Vec<_> = batch_idx
                    .chunks(worker_chunk)
                    .enumerate()
                    .map(|(wid, sub)| {
                        s.spawn(move || {
                            let mut wrng = Rng::new(base_seed ^ ((wid as u64 + 1) * 0x9E37_79B9));
                            let mut local_g = vec![0.0_f32; n_params];
                            let mut local_l = 0.0_f64;
                            for &si in sub {
                                let samp = &train_ref[si];
                                let mut aug_img = samp.img;
                                if wrng.unit() < 0.72 {
                                    augment_photometric(&mut aug_img, &mut wrng);
                                }
                                let cache = net_ref.forward_cache(&aug_img, samp.tilt);
                                let (l, d_out) = loss_and_grad(&cache.out, &samp.tgt);
                                local_l += l as f64;
                                net_ref.backward_accumulate(&aug_img, &cache, &d_out, &mut local_g);
                            }
                            (local_l, local_g)
                        })
                    })
                    .collect();

                let mut total_l = 0.0_f64;
                let mut total_g = vec![0.0_f32; n_params];
                for h in handles {
                    let (ll, lg) = h.join().unwrap();
                    total_l += ll;
                    for k in 0..n_params {
                        total_g[k] += lg[k];
                    }
                }
                (total_l, total_g)
            });

            ep_loss_sum += batch_loss;
            ep_cnt += b_len;

            // Global gradient norm clipping + AdamW update
            let inv_b = 1.0 / b_len as f32;
            let mut g_norm_sq = 0.0_f32;
            for &g in &grads {
                let gs = g * inv_b;
                g_norm_sq += gs * gs;
            }
            let g_clip = if g_norm_sq > 25.0 {
                5.0 / g_norm_sq.sqrt()
            } else {
                1.0
            };

            adam_step += 1;
            let b1_corr = 1.0 - beta1.powi(adam_step as i32);
            let b2_corr = 1.0 - beta2.powi(adam_step as i32);

            for k in 0..n_params {
                let g = grads[k] * inv_b * g_clip;
                m[k] = beta1 * m[k] + (1.0 - beta1) * g;
                v[k] = beta2 * v[k] + (1.0 - beta2) * g * g;
                let mh = m[k] / b1_corr;
                let vh = v[k] / b2_corr;
                weights[k] *= 1.0 - lr * weight_decay;
                weights[k] -= lr * mh / (vh.sqrt() + eps);
            }
            net = RoadVisionNet::from_slice(&weights);
        }

        let train_loss = (ep_loss_sum / ep_cnt as f64) as f32;
        if epoch == 1 || epoch % 3 == 0 || epoch == epochs {
            let m_sw = evaluate(&net, &val_sw_samples);
            let (score, bevy_str) = if !val_bevy_samples.is_empty() {
                let m_bv = evaluate(&net, &val_bevy_samples);
                let s = 0.75 * m_bv.loss + 0.25 * m_sw.loss;
                let desc = format!(
                    "BEVY-VAL x[near={:.2}m mid={:.2}m far={:.2}m] y={:.2}m surf={:.1}/{:.1}/{:.1}%",
                    m_bv.rmse_x_near_m,
                    m_bv.rmse_x_mid_m,
                    m_bv.rmse_x_far_m,
                    m_bv.rmse_y_all_m,
                    m_bv.surf_near_acc,
                    m_bv.surf_mid_acc,
                    m_bv.surf_far_acc
                );
                (s, desc)
            } else {
                (m_sw.loss, String::new())
            };

            let star = if score < best_val_score {
                best_val_score = score;
                best_weights = weights.clone();
                " *BEST*"
            } else {
                ""
            };
            println!(
                "ep {:2}/{epochs} ({:4.1}s lr={:.4}) train={:.3} | {bevy_str} | SW-VAL x_near={:.2}m mid={:.2}m y={:.2}m{star}",
                epoch,
                ep_t0.elapsed().as_secs_f32(),
                lr,
                train_loss,
                m_sw.rmse_x_near_m,
                m_sw.rmse_x_mid_m,
                m_sw.rmse_y_all_m,
            );
        } else {
            println!(
                "ep {:2}/{epochs} ({:4.1}s lr={:.4}) train={:.3}",
                epoch,
                ep_t0.elapsed().as_secs_f32(),
                lr,
                train_loss
            );
        }
    }

    let best_net = RoadVisionNet::from_slice(&best_weights);
    let out_path = Path::new("crates/driftmaster-core/assets/vision_net.bin");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create assets dir");
    }
    let bytes = best_net.to_bytes();
    fs::write(out_path, &bytes).expect("write vision_net.bin");

    println!("\n==========================================================================");
    println!(
        "Saved best RoadVisionNet v2 -> {} ({:.1} KB) in {:.1}s total!",
        out_path.display(),
        bytes.len() as f32 / 1024.0,
        t0.elapsed().as_secs_f32()
    );
    if !val_bevy_samples.is_empty() {
        let bv = evaluate(&best_net, &val_bevy_samples);
        println!(
            "FINAL UNSEEN BEVY GPU VAL: near(5..16m)={:.2}m | mid(23..40m)={:.2}m | far(50..90m)={:.2}m | 3D hill y={:.2}m | surf={:.1}%/{:.1}%/{:.1}%",
            bv.rmse_x_near_m,
            bv.rmse_x_mid_m,
            bv.rmse_x_far_m,
            bv.rmse_y_all_m,
            bv.surf_near_acc,
            bv.surf_mid_acc,
            bv.surf_far_acc
        );
    }
    let sw = evaluate(&best_net, &val_sw_samples);
    println!(
        "FINAL UNSEEN SOFTWARE VAL: near(5..16m)={:.2}m | mid(23..40m)={:.2}m | far(50..90m)={:.2}m | 3D hill y={:.2}m | surf={:.1}%/{:.1}%/{:.1}%",
        sw.rmse_x_near_m,
        sw.rmse_x_mid_m,
        sw.rmse_x_far_m,
        sw.rmse_y_all_m,
        sw.surf_near_acc,
        sw.surf_mid_acc,
        sw.surf_far_acc
    );
    println!("==========================================================================");
}
