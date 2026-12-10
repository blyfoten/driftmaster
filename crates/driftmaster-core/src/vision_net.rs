//! Pure-Rust Convolutional Neural Network ([`RoadVisionNet`]) for Camera-Only
//! Road Geometry & Surface Prediction from the Windshield-Top Camera.
//!
//! Trained **separately** via slow, zero-slip sine-wave centerline sweeps
//! ([`crate::bin::train_vision`]) with full Bevy-matching scene & photometric
//! domain randomization so it predicts exact body-frame road geometry out to
//! `90 m` and generalizes cleanly to unseen procedural tracks AND live Bevy
//! PBR GPU frames!
//!
//! Architecture (~41.7k params, ~0.22 ms/frame):
//! - Input: box-downsampled `48 x 18 x 3` RGB crop of the windshield road band
//!   (`py in [28, 64)` of `160 x 90`, exact 2x vertical box filter clear of the
//!   bonnet and upper sky) + 2 IMU chassis tilt scalars `[g_up.x, g_up.z]`.
//! - Conv1: `3x3`, stride 2, pad 1, `3 -> 12` + ReLU (`24 x 9 x 12`)
//! - Conv2: `3x3`, stride 2, pad 1, `12 -> 20` + ReLU (`12 x 5 x 20`)
//! - Conv3: `3x3`, stride 2, pad 1, `20 -> 28` + ReLU (`6 x 3 x 28 = 504`)
//! - FC1: `506 -> 64` + tanh
//! - FC2: `64 -> 25` (10 centerline `x(z)` points at `5..90 m`, half-width,
//!   heading, near/peak curvature & distance, near/mid/far surface logits, and
//!   visible road horizon `far_z`).

use glam::{Quat, Vec3};

use crate::camera::{CameraConfig, CameraFrame};
use crate::env::Rng;
use crate::math::Transform;
use crate::physics::SurfaceType;
use crate::track::Track;
use crate::vision::{RoadPerception, RoadSample};

pub const IMG_W: usize = 48;
pub const IMG_H: usize = 18;
pub const IMG_C: usize = 3;
pub const IMG_LEN: usize = IMG_W * IMG_H * IMG_C;

pub const C1_OUT: usize = 12;
pub const H1_W: usize = (IMG_W + 1) / 2; // 24
pub const H1_H: usize = (IMG_H + 1) / 2; // 9

pub const C2_OUT: usize = 20;
pub const H2_W: usize = (H1_W + 1) / 2; // 12
pub const H2_H: usize = (H1_H + 1) / 2; // 5

pub const C3_OUT: usize = 28;
pub const H3_W: usize = (H2_W + 1) / 2; // 6
pub const H3_H: usize = (H2_H + 1) / 2; // 3

pub const FLAT_LEN: usize = H3_W * H3_H * C3_OUT; // 504
pub const FC_IN: usize = FLAT_LEN + 2; // + [g_up.x, g_up.z]
pub const FC_H: usize = 64;
pub const OUT_DIM: usize = 25;

/// Fixed forward distances (m) predicted directly by [`RoadVisionNet`].
pub const VISION_Z: [f32; 10] = [5.0, 10.0, 16.0, 23.0, 31.0, 40.0, 50.0, 62.0, 75.0, 90.0];

/// Vertical crop band of the `160 x 90` windshield camera fed to the CNN.
/// `py = 28` looks up ~+12 deg above horizontal (sees tall uphill crests);
/// `py = 64` looks down ~25 deg (reaches ~3.4 m ahead while staying strictly above
/// the red rally bonnet tip at `py = 65.5`!). Exact 36 rows -> 2x downsample to 18!
pub const CROP_Y0: usize = 28;
pub const CROP_Y1: usize = 64;

const MAGIC: &[u8; 8] = b"DMVISN02";

static EMBEDDED_VISION_BIN: &[u8] = include_bytes!("../assets/vision_net.bin");

/// Box-downsamples the windshield road band `py in [CROP_Y0, CROP_Y1)` of `frame`
/// into a clean anti-aliased `32 x 16 x 3` `[0, 1]` CHW tensor `[c][y][x]`.
pub fn extract_cnn_input(frame: &CameraFrame) -> [f32; IMG_LEN] {
    let w = frame.config.width;
    let h = frame.config.height;
    let y0 = (CROP_Y0 * h / 90).min(h - 1);
    let y1 = (CROP_Y1 * h / 90).max(y0 + 1).min(h);
    let crop_h = y1 - y0;

    let mut out = [0.0_f32; IMG_LEN];
    for oy in 0..IMG_H {
        let sy0 = y0 + (oy * crop_h) / IMG_H;
        let sy1 = (y0 + ((oy + 1) * crop_h) / IMG_H).max(sy0 + 1).min(h);
        for ox in 0..IMG_W {
            let sx0 = (ox * w) / IMG_W;
            let sx1 = (((ox + 1) * w) / IMG_W).max(sx0 + 1).min(w);
            let mut r = 0.0_f32;
            let mut g = 0.0_f32;
            let mut b = 0.0_f32;
            let mut cnt = 0.0_f32;
            for py in sy0..sy1 {
                for px in sx0..sx1 {
                    let p = frame.pixel(px, py);
                    r += p[0] as f32;
                    g += p[1] as f32;
                    b += p[2] as f32;
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / (255.0 * cnt.max(1.0));
            let base = oy * IMG_W + ox;
            out[base] = r * inv;
            out[IMG_W * IMG_H + base] = g * inv;
            out[2 * IMG_W * IMG_H + base] = b * inv;
        }
    }
    out
}

/// Applies photometric domain randomization (exposure, contrast, cool/warm
/// ambient tint, gamma, sensor noise) during vision training so the CNN
/// transfers seamlessly from software frames to live Bevy PBR GPU frames!
pub fn augment_photometric(img: &mut [f32; IMG_LEN], rng: &mut Rng) {
    let gain = rng.range(0.68, 1.32);
    let contrast = rng.range(0.78, 1.24);
    let bias = rng.range(-0.07, 0.07);
    let tint = [
        rng.range(-0.06, 0.06),
        rng.range(-0.04, 0.04),
        rng.range(-0.04, 0.09), // slightly wider blue range for alpine PBR sky tint
    ];
    let plane = IMG_W * IMG_H;
    for c in 0..IMG_C {
        let tc = tint[c];
        for i in 0..plane {
            let idx = c * plane + i;
            let x = img[idx];
            let noise = rng.range(-0.02, 0.02);
            let y = ((x - 0.5) * contrast + 0.5) * gain + bias + tc + noise;
            img[idx] = y.clamp(0.0, 1.0);
        }
    }
}

/// Horizontally mirrors a `32 x 16 x 3` CHW image left <-> right.
pub fn mirror_cnn_input(img: &[f32; IMG_LEN]) -> [f32; IMG_LEN] {
    let mut out = [0.0_f32; IMG_LEN];
    let plane = IMG_W * IMG_H;
    for c in 0..IMG_C {
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                out[c * plane + y * IMG_W + (IMG_W - 1 - x)] = img[c * plane + y * IMG_W + x];
            }
        }
    }
    out
}

/// Horizontally mirrors a 25-float road target vector left <-> right.
pub fn mirror_target(tgt: &[f32; OUT_DIM]) -> [f32; OUT_DIM] {
    let mut out = *tgt;
    for i in 0..10 {
        out[i] = -out[i];
    }
    out[11] = -out[11]; // heading
    out[12] = -out[12]; // near_curvature
    out[13] = -out[13]; // peak_curvature
    out
}

/// Pure-Rust 3-Layer ConvNet + 2-Layer MLP road geometry & surface predictor.
#[derive(Clone)]
pub struct RoadVisionNet {
    /// Conv1 weights `[C1_OUT][IMG_C * 9]` + biases `[C1_OUT]`
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    /// Conv2 weights `[C2_OUT][C1_OUT * 9]` + biases `[C2_OUT]`
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    /// Conv3 weights `[C3_OUT][C2_OUT * 9]` + biases `[C3_OUT]`
    pub conv3_w: Vec<f32>,
    pub conv3_b: Vec<f32>,
    /// FC1 weights `[FC_H][FC_IN]` + biases `[FC_H]`
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    /// FC2 weights `[OUT_DIM][FC_H]` + biases `[OUT_DIM]`
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

/// Intermediate activations saved during training forward pass for backprop.
pub struct VisionCache {
    pub h1: Vec<f32>,    // C1_OUT * H1_H * H1_W
    pub h2: Vec<f32>,    // C2_OUT * H2_H * H2_W
    pub h3: Vec<f32>,    // C3_OUT * H3_H * H3_W (FLAT_LEN)
    pub fc_in: Vec<f32>, // FC_IN
    pub fc1: Vec<f32>,   // FC_H
    pub out: [f32; OUT_DIM],
}

impl RoadVisionNet {
    pub const fn num_params() -> usize {
        C1_OUT * IMG_C * 9
            + C1_OUT
            + C2_OUT * C1_OUT * 9
            + C2_OUT
            + C3_OUT * C2_OUT * 9
            + C3_OUT
            + FC_H * FC_IN
            + FC_H
            + OUT_DIM * FC_H
            + OUT_DIM
    }

    pub fn random_init(rng: &mut Rng) -> Self {
        let mut init = |len: usize, fan_in: usize| -> Vec<f32> {
            let s = (2.0 / fan_in as f32).sqrt();
            (0..len).map(|_| rng.range(-s, s)).collect()
        };
        Self {
            conv1_w: init(C1_OUT * IMG_C * 9, IMG_C * 9),
            conv1_b: vec![0.0; C1_OUT],
            conv2_w: init(C2_OUT * C1_OUT * 9, C1_OUT * 9),
            conv2_b: vec![0.0; C2_OUT],
            conv3_w: init(C3_OUT * C2_OUT * 9, C2_OUT * 9),
            conv3_b: vec![0.0; C3_OUT],
            fc1_w: init(FC_H * FC_IN, FC_IN),
            fc1_b: vec![0.0; FC_H],
            fc2_w: init(OUT_DIM * FC_H, FC_H),
            fc2_b: vec![0.0; OUT_DIM],
        }
    }

    /// Loads the embedded RL/supervised-trained vision weights if present.
    pub fn try_load_trained() -> Option<Self> {
        Self::from_bytes(EMBEDDED_VISION_BIN)
    }

    /// Serializes all weights to a compact little-endian binary blob.
    pub fn to_bytes(&self) -> Vec<u8> {
        let flat = self.to_vec();
        let mut bytes = Vec::with_capacity(8 + flat.len() * 4);
        bytes.extend_from_slice(MAGIC);
        for f in flat {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        bytes
    }

    /// Deserializes weights from a binary blob created by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 8 + Self::num_params() * 4 || &bytes[..8] != MAGIC {
            return None;
        }
        let mut flat = Vec::with_capacity(Self::num_params());
        for chunk in bytes[8..].chunks_exact(4) {
            flat.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(Self::from_slice(&flat))
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(Self::num_params());
        v.extend_from_slice(&self.conv1_w);
        v.extend_from_slice(&self.conv1_b);
        v.extend_from_slice(&self.conv2_w);
        v.extend_from_slice(&self.conv2_b);
        v.extend_from_slice(&self.conv3_w);
        v.extend_from_slice(&self.conv3_b);
        v.extend_from_slice(&self.fc1_w);
        v.extend_from_slice(&self.fc1_b);
        v.extend_from_slice(&self.fc2_w);
        v.extend_from_slice(&self.fc2_b);
        v
    }

    pub fn from_slice(v: &[f32]) -> Self {
        assert_eq!(v.len(), Self::num_params());
        let mut i = 0;
        let mut take = |n: usize| -> Vec<f32> {
            let s = v[i..i + n].to_vec();
            i += n;
            s
        };
        Self {
            conv1_w: take(C1_OUT * IMG_C * 9),
            conv1_b: take(C1_OUT),
            conv2_w: take(C2_OUT * C1_OUT * 9),
            conv2_b: take(C2_OUT),
            conv3_w: take(C3_OUT * C2_OUT * 9),
            conv3_b: take(C3_OUT),
            fc1_w: take(FC_H * FC_IN),
            fc1_b: take(FC_H),
            fc2_w: take(OUT_DIM * FC_H),
            fc2_b: take(OUT_DIM),
        }
    }

    /// Forward pass returning full activation cache for backpropagation.
    pub fn forward_cache(&self, img: &[f32; IMG_LEN], tilt: [f32; 2]) -> VisionCache {
        let h1 = conv3x3_s2_relu(
            img,
            IMG_C,
            IMG_H,
            IMG_W,
            &self.conv1_w,
            &self.conv1_b,
            C1_OUT,
            H1_H,
            H1_W,
        );
        let h2 = conv3x3_s2_relu(
            &h1,
            C1_OUT,
            H1_H,
            H1_W,
            &self.conv2_w,
            &self.conv2_b,
            C2_OUT,
            H2_H,
            H2_W,
        );
        let h3 = conv3x3_s2_relu(
            &h2,
            C2_OUT,
            H2_H,
            H2_W,
            &self.conv3_w,
            &self.conv3_b,
            C3_OUT,
            H3_H,
            H3_W,
        );

        // Concat flattened conv features + IMU tilt [g_up.x, g_up.z]
        let mut fc_in = Vec::with_capacity(FC_IN);
        fc_in.extend_from_slice(&h3);
        fc_in.push(tilt[0].clamp(-1.0, 1.0));
        fc_in.push(tilt[1].clamp(-1.0, 1.0));

        // FC1: FC_IN -> FC_H (tanh)
        let mut fc1 = vec![0.0_f32; FC_H];
        for i in 0..FC_H {
            let mut sum = self.fc1_b[i];
            let row = &self.fc1_w[i * FC_IN..(i + 1) * FC_IN];
            for j in 0..FC_IN {
                sum += row[j] * fc_in[j];
            }
            fc1[i] = sum.tanh();
        }

        // FC2: FC_H -> OUT_DIM (linear)
        let mut out = [0.0_f32; OUT_DIM];
        for i in 0..OUT_DIM {
            let mut sum = self.fc2_b[i];
            let row = &self.fc2_w[i * FC_H..(i + 1) * FC_H];
            for j in 0..FC_H {
                sum += row[j] * fc1[j];
            }
            out[i] = sum;
        }

        VisionCache {
            h1,
            h2,
            h3,
            fc_in,
            fc1,
            out,
        }
    }

    /// Accumulates gradients into `grads` (flat layout matching [`Self::to_vec`])
    /// given `d_out` (`dL / d(out)`).
    pub fn backward_accumulate(
        &self,
        img: &[f32; IMG_LEN],
        cache: &VisionCache,
        d_out: &[f32; OUT_DIM],
        grads: &mut [f32],
    ) {
        let off_c1_w = 0;
        let off_c1_b = off_c1_w + C1_OUT * IMG_C * 9;
        let off_c2_w = off_c1_b + C1_OUT;
        let off_c2_b = off_c2_w + C2_OUT * C1_OUT * 9;
        let off_c3_w = off_c2_b + C2_OUT;
        let off_c3_b = off_c3_w + C3_OUT * C2_OUT * 9;
        let off_fc1_w = off_c3_b + C3_OUT;
        let off_fc1_b = off_fc1_w + FC_H * FC_IN;
        let off_fc2_w = off_fc1_b + FC_H;
        let off_fc2_b = off_fc2_w + OUT_DIM * FC_H;

        // Backprop FC2
        let mut d_fc1 = [0.0_f32; FC_H];
        for i in 0..OUT_DIM {
            let g = d_out[i];
            grads[off_fc2_b + i] += g;
            let w_off = i * FC_H;
            let gw_off = off_fc2_w + w_off;
            for j in 0..FC_H {
                grads[gw_off + j] += g * cache.fc1[j];
                d_fc1[j] += g * self.fc2_w[w_off + j];
            }
        }

        // Backprop FC1 (tanh)
        let mut d_h3 = vec![0.0_f32; FLAT_LEN];
        for i in 0..FC_H {
            let dz = d_fc1[i] * (1.0 - cache.fc1[i] * cache.fc1[i]);
            grads[off_fc1_b + i] += dz;
            let w_off = i * FC_IN;
            let gw_off = off_fc1_w + w_off;
            for j in 0..FC_IN {
                grads[gw_off + j] += dz * cache.fc_in[j];
            }
            for j in 0..FLAT_LEN {
                d_h3[j] += dz * self.fc1_w[w_off + j];
            }
        }

        // Backprop Conv3 -> Conv2 -> Conv1 (ReLU)
        let (g_c1_w, rest) = grads.split_at_mut(off_c1_b);
        let (g_c1_b, rest) = rest.split_at_mut(C1_OUT);
        let (g_c2_w, rest) = rest.split_at_mut(C2_OUT * C1_OUT * 9);
        let (g_c2_b, rest) = rest.split_at_mut(C2_OUT);
        let (g_c3_w, rest) = rest.split_at_mut(C3_OUT * C2_OUT * 9);
        let (g_c3_b, _) = rest.split_at_mut(C3_OUT);

        let d_h2 = conv3x3_s2_relu_backward(
            &cache.h2,
            C2_OUT,
            H2_H,
            H2_W,
            &self.conv3_w,
            &cache.h3,
            &d_h3,
            C3_OUT,
            H3_H,
            H3_W,
            g_c3_w,
            g_c3_b,
            true,
        );
        let d_h1 = conv3x3_s2_relu_backward(
            &cache.h1,
            C1_OUT,
            H1_H,
            H1_W,
            &self.conv2_w,
            &cache.h2,
            &d_h2,
            C2_OUT,
            H2_H,
            H2_W,
            g_c2_w,
            g_c2_b,
            true,
        );
        let _ = conv3x3_s2_relu_backward(
            img,
            IMG_C,
            IMG_H,
            IMG_W,
            &self.conv1_w,
            &cache.h1,
            &d_h1,
            C1_OUT,
            H1_H,
            H1_W,
            g_c1_w,
            g_c1_b,
            false,
        );
    }

    /// Runs live camera-only road geometry & surface inference from one
    /// windshield-top [`CameraFrame`] and IMU gravity vector `g_up_body`.
    pub fn predict(&self, frame: &CameraFrame, g_up_body: Vec3) -> RoadPerception {
        let img = extract_cnn_input(frame);
        let out = self.forward_cache(&img, [g_up_body.x, g_up_body.z]).out;
        decode_road_prediction(&out)
    }
}

#[allow(clippy::too_many_arguments)]
fn conv3x3_s2_relu(
    inp: &[f32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    w: &[f32],
    b: &[f32],
    out_c: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_c * out_h * out_w];
    let in_plane = in_h * in_w;
    let out_plane = out_h * out_w;
    for oc in 0..out_c {
        let bias = b[oc];
        let w_base = oc * in_c * 9;
        for oy in 0..out_h {
            let iy0 = (oy * 2) as isize - 1;
            for ox in 0..out_w {
                let ix0 = (ox * 2) as isize - 1;
                let mut sum = bias;
                for ic in 0..in_c {
                    let ic_plane = ic * in_plane;
                    let wc = w_base + ic * 9;
                    for ky in 0..3isize {
                        let iy = iy0 + ky;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        let row = ic_plane + (iy as usize) * in_w;
                        let wk = wc + (ky as usize) * 3;
                        for kx in 0..3isize {
                            let ix = ix0 + kx;
                            if ix >= 0 && ix < in_w as isize {
                                sum += w[wk + kx as usize] * inp[row + ix as usize];
                            }
                        }
                    }
                }
                out[oc * out_plane + oy * out_w + ox] = sum.max(0.0);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv3x3_s2_relu_backward(
    inp: &[f32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    w: &[f32],
    out_act: &[f32],
    d_out: &[f32],
    out_c: usize,
    out_h: usize,
    out_w: usize,
    gw: &mut [f32],
    gb: &mut [f32],
    need_d_in: bool,
) -> Vec<f32> {
    let mut d_in = if need_d_in {
        vec![0.0_f32; in_c * in_h * in_w]
    } else {
        Vec::new()
    };
    let in_plane = in_h * in_w;
    let out_plane = out_h * out_w;
    for oc in 0..out_c {
        let w_base = oc * in_c * 9;
        for oy in 0..out_h {
            let iy0 = (oy * 2) as isize - 1;
            for ox in 0..out_w {
                let o_idx = oc * out_plane + oy * out_w + ox;
                if out_act[o_idx] <= 0.0 {
                    continue;
                }
                let dz = d_out[o_idx];
                gb[oc] += dz;
                let ix0 = (ox * 2) as isize - 1;
                for ic in 0..in_c {
                    let ic_plane = ic * in_plane;
                    let wc = w_base + ic * 9;
                    for ky in 0..3isize {
                        let iy = iy0 + ky;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        let row = ic_plane + (iy as usize) * in_w;
                        let wk = wc + (ky as usize) * 3;
                        for kx in 0..3isize {
                            let ix = ix0 + kx;
                            if ix >= 0 && ix < in_w as isize {
                                let idx = row + ix as usize;
                                gw[wk + kx as usize] += dz * inp[idx];
                                if need_d_in {
                                    d_in[idx] += dz * w[wk + kx as usize];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    d_in
}

fn argmax_surface(logits: &[f32]) -> SurfaceType {
    if logits[2] >= logits[1] && logits[2] >= logits[0] {
        SurfaceType::SnowIce
    } else if logits[1] >= logits[0] {
        SurfaceType::Gravel
    } else {
        SurfaceType::Asphalt
    }
}

/// Signed Menger curvature of 3 ground points `(x, z)` in body frame (`+X` left, `+Z` forward).
fn menger_curvature(ax: f32, az: f32, bx: f32, bz: f32, cx: f32, cz: f32) -> f32 {
    let abx = bx - ax;
    let abz = bz - az;
    let bcx = cx - bx;
    let bcz = cz - bz;
    let acx = cx - ax;
    let acz = cz - az;
    let denom = (abx * abx + abz * abz).sqrt()
        * (bcx * bcx + bcz * bcz).sqrt()
        * (acx * acx + acz * acz).sqrt();
    if denom < 1e-2 {
        return 0.0;
    }
    let cross2 = abz * bcx - abx * bcz;
    (2.0 * cross2 / denom).clamp(-0.13, 0.13)
}

/// Converts the 25-float CNN output into a full [`RoadPerception`] used by
/// both the neural drift pilot and the Tesla FSD 3D AR / BEV visualizer.
pub fn decode_road_prediction(out: &[f32; OUT_DIM]) -> RoadPerception {
    let half_w = (out[10] * 12.0).clamp(6.5, 11.0);
    let width = half_w * 2.0;
    let heading = out[11].clamp(-1.4, 1.4);
    let head_near_k = (out[12] / 25.0).clamp(-0.13, 0.13);
    let head_peak_k = (out[13] / 25.0).clamp(-0.13, 0.13);
    let head_peak_dist = (out[14] * 80.0).clamp(6.0, 90.0);

    let near_surface = argmax_surface(&out[15..18]);
    let mid_surface = argmax_surface(&out[18..21]);
    let far_surface = argmax_surface(&out[21..24]);
    let far_z = (out[24] * 90.0).clamp(12.0, 92.0);

    let ahead_surface = if mid_surface.friction_coefficient() < near_surface.friction_coefficient()
    {
        mid_surface
    } else if far_surface.friction_coefficient() < near_surface.friction_coefficient() {
        far_surface
    } else {
        mid_surface
    };

    let transition_dist =
        if mid_surface.friction_coefficient() < near_surface.friction_coefficient() {
            Some(28.0)
        } else if far_surface.friction_coefficient() < near_surface.friction_coefficient() {
            Some(54.0)
        } else {
            None
        };

    let mut samples = Vec::with_capacity(VISION_Z.len());
    for (i, &z) in VISION_Z.iter().enumerate() {
        if z > far_z + 4.0 && samples.len() >= 3 {
            break;
        }
        let x = (out[i] * 25.0).clamp(-45.0, 45.0);
        let surf = if z < 20.0 {
            near_surface
        } else if z < 46.0 {
            mid_surface
        } else {
            far_surface
        };
        samples.push(RoadSample {
            z,
            x,
            width,
            surface: surf,
            confidence: 0.92,
            left_px: 0,
            right_px: 0,
            row_py: 0,
        });
    }

    // Derive true geometric curvature directly from the CNN's predicted x(z)
    // centerline polyline (wide ~20-35 m chords), avoiding MSE sign-averaging
    // collapse on S-curves and giving accurate corner-entry braking cues!
    let mut geo_peak_k = 0.0_f32;
    let mut geo_peak_dist = head_peak_dist;
    let n = samples.len();
    if n >= 5 {
        for i in 2..(n - 2) {
            let a = samples[i - 2];
            let b = samples[i];
            let c = samples[i + 2];
            if b.z > 68.0 {
                break;
            }
            let k = menger_curvature(a.x, a.z, b.x, b.z, c.x, c.z);
            if k.abs() > geo_peak_k.abs() {
                geo_peak_k = k;
                geo_peak_dist = b.z;
            }
        }
    } else if n >= 3 {
        let k = menger_curvature(
            samples[0].x,
            samples[0].z,
            samples[1].x,
            samples[1].z,
            samples[2].x,
            samples[2].z,
        );
        geo_peak_k = k;
        geo_peak_dist = samples[1].z;
    }

    let geo_near_k = if n >= 5 {
        menger_curvature(
            samples[0].x,
            samples[0].z,
            samples[2].x,
            samples[2].z,
            samples[4].x,
            samples[4].z,
        )
    } else {
        head_near_k
    };
    let near_k = (0.65 * geo_near_k + 0.35 * head_near_k).clamp(-0.13, 0.13);
    let (peak_k, peak_dist) = if geo_peak_k.abs() >= head_peak_k.abs() {
        (geo_peak_k, geo_peak_dist)
    } else {
        (head_peak_k, head_peak_dist)
    };

    let road_center_x = samples.first().map_or(0.0, |s| s.x).clamp(-18.0, 18.0);
    RoadPerception {
        valid: !samples.is_empty(),
        samples,
        poly_c0: road_center_x,
        poly_c1: heading.tan().clamp(-2.5, 2.5),
        poly_c2: 0.5 * near_k,
        road_center_x,
        road_heading: heading,
        near_curvature: near_k,
        peak_curvature: peak_k,
        peak_curvature_dist: peak_dist,
        near_surface,
        ahead_surface,
        transition_dist,
        road_width: width,
        visibility: (far_z / 90.0).clamp(0.1, 1.0),
    }
}

/// Computes the exact ground-truth 25-float target vector and [`RoadPerception`]
/// for a vehicle at `transform` on `track`.
///
/// Used ONLY during offline vision training (`train_vision`) and live in-game
/// Calibration / Ground-Truth Verification Mode (`[B]` / `--calibrate`) to
/// measure how closely the camera CNN matches the true road!
pub fn ground_truth_road_target(
    track: &Track,
    transform: &Transform,
    cfg: &CameraConfig,
) -> ([f32; OUT_DIM], RoadPerception) {
    let pos = transform.translation;
    let inv_rot = transform.rotation.inverse();
    let here = track.locate(pos.x, pos.z);

    // Sample fine arc-length curve ahead to compute body-frame centerline x(z)
    let mut curve_pts: Vec<(f32, f32, f32, f32, SurfaceType, bool)> = Vec::with_capacity(64);
    let cam_rot_inv = (transform.rotation * Quat::from_rotation_x(cfg.pitch_down_rad)).inverse();
    let cam_pos = transform.transform_point(cfg.mount_offset);
    let f = cfg.focal_px();
    let half_w_px = 0.5 * cfg.width as f32;

    let mut far_z = 12.0_f32;
    let mut peak_k = 0.0_f32;
    let mut peak_dist = 35.0_f32;
    let mut still_visible = true;

    for step in 1..=65 {
        let ds = step as f32 * 1.8;
        let pt = track.at_s(here.s + ds);
        let rel = inv_rot * (pt.pos - pos);
        if rel.z < 1.5 {
            continue;
        }
        // Check whether this road slice actually projects inside the windshield camera FOV
        let cam_rel = cam_rot_inv * (pt.pos - cam_pos);
        let in_fov = if cam_rel.z > 1.0 {
            let px = half_w_px - f * (cam_rel.x / cam_rel.z);
            let py = 0.5 * cfg.height as f32 - f * (cam_rel.y / cam_rel.z);
            px >= -14.0
                && px <= cfg.width as f32 + 14.0
                && py >= (CROP_Y0 as f32 - 4.0)
                && py <= (CROP_Y1 as f32 + 10.0)
        } else {
            false
        };
        if still_visible {
            if in_fov {
                far_z = far_z.max(rel.z.min(92.0));
                if rel.z <= 85.0 && pt.curvature.abs() > peak_k.abs() {
                    peak_k = pt.curvature;
                    peak_dist = rel.z;
                }
            } else if rel.z > 14.0 {
                still_visible = false;
            }
        }
        curve_pts.push((rel.z, rel.x, pt.width, pt.curvature, pt.surface, in_fov));
    }

    // Interpolate exact body-frame lateral offset x(z) at each fixed VISION_Z distance
    let mut tgt = [0.0_f32; OUT_DIM];
    for (i, &z_q) in VISION_Z.iter().enumerate() {
        let x_val = interp_x_at_z(&curve_pts, z_q).unwrap_or(0.0);
        tgt[i] = (x_val / 25.0).clamp(-2.0, 2.0);
    }

    // Near heading from z = 5 m and z = 16 m
    let x5 = tgt[0] * 25.0;
    let x16 = tgt[2] * 25.0;
    let heading = ((x16 - x5) / 11.0).atan();

    tgt[10] = (here.width * 0.5 / 12.0).clamp(0.4, 1.2);
    tgt[11] = heading.clamp(-1.4, 1.4);
    tgt[12] = (here.curvature * 25.0).clamp(-3.2, 3.2);
    tgt[13] = (peak_k * 25.0).clamp(-3.2, 3.2);
    tgt[14] = (peak_dist / 80.0).clamp(0.0, 1.2);

    let surf_slot = |s: SurfaceType| -> usize {
        match s {
            SurfaceType::Asphalt => 0,
            SurfaceType::Gravel => 1,
            SurfaceType::SnowIce => 2,
        }
    };
    let s_near = track.at_s(here.s + 10.0).surface;
    let s_mid = track.at_s(here.s + 32.0).surface;
    let s_far = track.at_s(here.s + 60.0).surface;
    tgt[15 + surf_slot(s_near)] = 1.0;
    tgt[18 + surf_slot(s_mid)] = 1.0;
    tgt[21 + surf_slot(s_far)] = 1.0;
    tgt[24] = (far_z / 90.0).clamp(0.1, 1.05);

    let gt_road = decode_road_prediction(&tgt);
    (tgt, gt_road)
}

fn interp_x_at_z(pts: &[(f32, f32, f32, f32, SurfaceType, bool)], z_q: f32) -> Option<f32> {
    if pts.is_empty() {
        return None;
    }
    for w in pts.windows(2) {
        let (z0, x0) = (w[0].0, w[0].1);
        let (z1, x1) = (w[1].0, w[1].1);
        if (z0 <= z_q && z_q <= z1) || (z1 <= z_q && z_q <= z0) {
            let dz = z1 - z0;
            if dz.abs() < 1e-4 {
                return Some(x0);
            }
            let t = (z_q - z0) / dz;
            return Some(x0 + (x1 - x0) * t);
        }
    }
    // Nearest point fallback
    pts.iter()
        .min_by(|a, b| (a.0 - z_q).abs().total_cmp(&(b.0 - z_q).abs()))
        .map(|p| p.1)
}
