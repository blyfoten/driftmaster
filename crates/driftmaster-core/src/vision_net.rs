//! Pure-Rust Convolutional Neural Network ([`RoadVisionNet`] v2) for Camera-Only
//! 3D Road Geometry `(x(z), y(z))` & Surface Prediction from the Windshield-Top Camera.
//!
//! Incorporates the key architectural ideas used by Tesla FSD & Comma.ai `openpilot`:
//! - **Per-Pixel IMU-Leveled 3D Ray CoordConv** (`[R, G, B, rx_level, ry_level]`):
//!   every pixel carries its exact gravity-aligned horizontal bearing & pitch angle
//!   derived from camera intrinsics + 6-DOF IMU `g_up`, eliminating chassis dive/squat/
//!   roll distortion directly inside the convolutional layers!
//! - **Higher-Resolution Road Band** (`80 x 24` exact 2x2 anti-aliased downsample of
//!   `py in [18, 66)` from `160 x 90`, seeing +22 deg uphill while staying clear of the
//!   bonnet).
//! - **4-Layer Residual ConvNet + 1x1 Projection + 2-Layer MLP** (~138.5k params,
//!   ~0.45 ms/frame in release).
//! - **Full 3D Road Geometry**: predicts BOTH lateral centerline `x(z)` AND vertical
//!   hill elevation `y(z)` at 10 forward distances (`5..90 m`), road half-width,
//!   heading, near/peak curvature, surface class (`near/mid/far`), and horizon `far_z`.
//! - **Real Bevy GPU Dataset Support**: compact binary sample recorder/loader so
//!   `train_vision` trains directly on real Bevy PBR GPU frames (zero domain gap)
//!   mixed with randomized software frames for headless testing parity.

use std::io::{Read, Write};

use glam::{Quat, Vec3};

use crate::camera::{CameraConfig, CameraFrame};
use crate::env::Rng;
use crate::math::Transform;
use crate::physics::SurfaceType;
use crate::track::Track;
use crate::vision::{RoadPerception, RoadSample};

pub const IMG_W: usize = 80;
pub const IMG_H: usize = 24;
pub const RGB_C: usize = 3;
pub const IMG_C: usize = 5; // [R, G, B, rx_level, ry_level]
pub const PLANE_LEN: usize = IMG_W * IMG_H; // 1920
pub const RGB_LEN: usize = PLANE_LEN * RGB_C; // 5760
pub const IMG_LEN: usize = PLANE_LEN * IMG_C; // 9600

pub const C1_OUT: usize = 16;
pub const H1_W: usize = (IMG_W + 1) / 2; // 40
pub const H1_H: usize = (IMG_H + 1) / 2; // 12

pub const C2_OUT: usize = 32;
pub const H2_W: usize = (H1_W + 1) / 2; // 20
pub const H2_H: usize = (H1_H + 1) / 2; // 6

pub const C3_OUT: usize = 48;
pub const H3_W: usize = (H2_W + 1) / 2; // 10
pub const H3_H: usize = (H2_H + 1) / 2; // 3

// Conv4: 3x3 stride 1 residual block (48 -> 48, 10 x 3)
pub const C4_OUT: usize = 48;
// Proj: 1x1 channel reduction (48 -> 24, 10 x 3 -> 720)
pub const P_OUT: usize = 24;

pub const FLAT_LEN: usize = H3_W * H3_H * P_OUT; // 720
pub const FC_IN: usize = FLAT_LEN + 2; // + [g_up.x, g_up.z]
pub const FC_H: usize = 128;

/// Output layout (35 floats):
/// - `0..10`:  lateral centerline `x(z) / 25.0` at `VISION_Z`
/// - `10..20`: vertical hill elevation `y(z) / 10.0` at `VISION_Z` (relative to car ground)
/// - `20`:     `half_w / 12.0`
/// - `21`:     `heading` (rad)
/// - `22`:     `near_curvature * 25.0`
/// - `23`:     `peak_curvature * 25.0`
/// - `24`:     `peak_dist / 80.0`
/// - `25..28`: near surface logits `[Asphalt, Gravel, SnowIce]`
/// - `28..31`: mid surface logits
/// - `31..34`: far surface logits
/// - `34`:     visible horizon `far_z / 90.0`
pub const OUT_DIM: usize = 35;

/// Fixed forward distances (m) predicted directly by [`RoadVisionNet`].
pub const VISION_Z: [f32; 10] = [5.0, 10.0, 16.0, 23.0, 31.0, 40.0, 50.0, 62.0, 75.0, 90.0];

/// Vertical crop band of the `160 x 90` windshield camera fed to the CNN.
/// `py = 18` looks ~+22 deg above horizontal (sees steep 15% uphill climbs & passes);
/// `py = 66` looks ~-26 deg down (reaches ~3.3 m ahead while staying strictly above
/// the red rally bonnet tip at `py = 65.5`!). Exact 48 rows -> 2x2 box filter to 24!
pub const CROP_Y0: usize = 18;
pub const CROP_Y1: usize = 66;

const MAGIC: &[u8; 8] = b"DMVISN03";
const DATASET_MAGIC: &[u8; 8] = b"DMDATA01";

static EMBEDDED_VISION_BIN: &[u8] = include_bytes!("../assets/vision_net.bin");

// ---------------------------------------------------------------------------
// Input Preprocessing: Anti-Aliased Crop + IMU-Leveled 3D Ray CoordConv
// ---------------------------------------------------------------------------

/// Box-downsamples the windshield road band `py in [CROP_Y0, CROP_Y1)` of `frame`
/// into an anti-aliased `80 x 24 x 3` packed `u8` RGB buffer (row-major HWC).
pub fn extract_rgb_crop_u8(frame: &CameraFrame) -> [u8; RGB_LEN] {
    let w = frame.config.width;
    let h = frame.config.height;
    let y0 = (CROP_Y0 * h / 90).min(h - 1);
    let y1 = (CROP_Y1 * h / 90).max(y0 + 1).min(h);
    let crop_h = y1 - y0;

    let mut out = [0u8; RGB_LEN];
    for oy in 0..IMG_H {
        let sy0 = y0 + (oy * crop_h) / IMG_H;
        let sy1 = (y0 + ((oy + 1) * crop_h) / IMG_H).max(sy0 + 1).min(h);
        for ox in 0..IMG_W {
            let sx0 = (ox * w) / IMG_W;
            let sx1 = (((ox + 1) * w) / IMG_W).max(sx0 + 1).min(w);
            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            let mut cnt = 0u32;
            for py in sy0..sy1 {
                for px in sx0..sx1 {
                    let p = frame.pixel(px, py);
                    r += p[0] as u32;
                    g += p[1] as u32;
                    b += p[2] as u32;
                    cnt += 1;
                }
            }
            let c = cnt.max(1);
            let idx = (oy * IMG_W + ox) * 3;
            out[idx] = (r / c) as u8;
            out[idx + 1] = (g / c) as u8;
            out[idx + 2] = (b / c) as u8;
        }
    }
    out
}

/// Builds the full 5-channel `[R, G, B, rx_level, ry_level]` CHW CNN input tensor
/// from a cropped `80 x 24 x 3` `u8` RGB image, camera intrinsics, and live 6-DOF
/// IMU gravity direction `g_up_body` (`+Y` world expressed in body frame).
pub fn build_cnn_input(
    rgb_u8: &[u8; RGB_LEN],
    cfg: &CameraConfig,
    g_up_body: Vec3,
) -> [f32; IMG_LEN] {
    let mut out = [0.0_f32; IMG_LEN];

    // 1. Copy RGB into planes 0, 1, 2 in [0, 1]
    const INV_255: f32 = 1.0 / 255.0;
    for i in 0..PLANE_LEN {
        let p = i * 3;
        out[i] = rgb_u8[p] as f32 * INV_255;
        out[PLANE_LEN + i] = rgb_u8[p + 1] as f32 * INV_255;
        out[2 * PLANE_LEN + i] = rgb_u8[p + 2] as f32 * INV_255;
    }

    // 2. Construct exact gravity-leveled body basis from IMU g_up (body +X left, +Y up, +Z fwd)
    let up_l = if g_up_body.length_squared() > 0.25 {
        g_up_body.normalize()
    } else {
        Vec3::Y
    };
    let left_l = up_l.cross(Vec3::Z).normalize_or_zero();
    let left_l = if left_l.length_squared() > 0.25 {
        left_l
    } else {
        Vec3::X
    };
    let fwd_l = left_l.cross(up_l).normalize();

    let f = cfg.focal_px();
    let cx = 0.5 * cfg.width as f32;
    let cy = 0.5 * cfg.height as f32;
    let y0 = (CROP_Y0 * cfg.height / 90) as f32;
    let crop_h = ((CROP_Y1 - CROP_Y0) * cfg.height / 90).max(1) as f32;
    let w_f = cfg.width as f32;
    let cam_to_body = Quat::from_rotation_x(cfg.pitch_down_rad);

    // 3. Populate per-pixel leveled camera ray coordinates [rx_level, ry_level]
    for oy in 0..IMG_H {
        let sy = y0 + ((oy as f32 + 0.5) / IMG_H as f32) * crop_h;
        let ry_cam = (cy - sy) / f;
        for ox in 0..IMG_W {
            let sx = ((ox as f32 + 0.5) / IMG_W as f32) * w_f;
            let rx_cam = (cx - sx) / f;
            let ray_body = cam_to_body * Vec3::new(rx_cam, ry_cam, 1.0);
            let x_l = ray_body.dot(left_l);
            let y_l = ray_body.dot(up_l);
            let z_l = ray_body.dot(fwd_l).max(0.15);

            let idx = oy * IMG_W + ox;
            out[3 * PLANE_LEN + idx] = ((x_l / z_l) * 0.65).clamp(-1.5, 1.5);
            out[4 * PLANE_LEN + idx] = ((y_l / z_l) * 3.0).clamp(-1.5, 1.5);
        }
    }

    out
}

/// Convenience wrapper extracting both RGB crop and IMU-leveled CoordConv channels
/// directly from a live [`CameraFrame`].
pub fn extract_cnn_input(frame: &CameraFrame, g_up_body: Vec3) -> [f32; IMG_LEN] {
    let rgb = extract_rgb_crop_u8(frame);
    build_cnn_input(&rgb, &frame.config, g_up_body)
}

/// Applies photometric domain randomization (exposure, contrast, cool/warm tint,
/// gamma-like shift, sensor noise) ONLY to the RGB channels `0..3`, leaving the
/// exact geometric CoordConv channels `3..5` completely untouched!
pub fn augment_photometric(img: &mut [f32; IMG_LEN], rng: &mut Rng) {
    let gain = rng.range(0.76, 1.24);
    let contrast = rng.range(0.84, 1.18);
    let bias = rng.range(-0.05, 0.05);
    let tint = [
        rng.range(-0.045, 0.045),
        rng.range(-0.035, 0.035),
        rng.range(-0.035, 0.065),
    ];
    for c in 0..RGB_C {
        let tc = tint[c];
        for i in 0..PLANE_LEN {
            let idx = c * PLANE_LEN + i;
            let x = img[idx];
            let noise = rng.range(-0.015, 0.015);
            let y = ((x - 0.5) * contrast + 0.5) * gain + bias + tc + noise;
            img[idx] = y.clamp(0.0, 1.0);
        }
    }
}

/// Horizontally mirrors a `80 x 24 x 5` CHW input tensor left <-> right,
/// flipping the sign of `rx_level` (channel 3) while preserving `ry_level` (channel 4).
pub fn mirror_cnn_input(img: &[f32; IMG_LEN]) -> [f32; IMG_LEN] {
    let mut out = [0.0_f32; IMG_LEN];
    for c in 0..IMG_C {
        let sign = if c == 3 { -1.0_f32 } else { 1.0_f32 };
        let base = c * PLANE_LEN;
        for y in 0..IMG_H {
            let row = base + y * IMG_W;
            for x in 0..IMG_W {
                out[row + (IMG_W - 1 - x)] = sign * img[row + x];
            }
        }
    }
    out
}

/// Horizontally mirrors a 35-float road target vector left <-> right.
pub fn mirror_target(tgt: &[f32; OUT_DIM]) -> [f32; OUT_DIM] {
    let mut out = *tgt;
    for i in 0..10 {
        out[i] = -out[i]; // lateral x(z) flips sign
        // vertical y(z) in 10..20 stays unchanged!
    }
    out[21] = -out[21]; // heading
    out[22] = -out[22]; // near_curvature
    out[23] = -out[23]; // peak_curvature
    out
}

// ---------------------------------------------------------------------------
// Compact Binary Dataset Format (for Real Bevy GPU Frame Recording & Training)
// ---------------------------------------------------------------------------

/// One recorded real Bevy GPU camera frame paired with its exact IMU gravity
/// vector and ground-truth 3D road target.
#[derive(Clone)]
pub struct RecordedVisionSample {
    pub track_seed: u32,
    pub g_up: [f32; 3],
    pub tgt: [f32; OUT_DIM],
    pub rgb_u8: [u8; RGB_LEN],
}

/// Writes the 8-byte dataset header to `w`.
pub fn write_dataset_header<W: Write>(w: &mut W) -> std::io::Result<()> {
    w.write_all(DATASET_MAGIC)
}

/// Appends one compact [`RecordedVisionSample`] (~5.9 KB) to `w`.
pub fn write_dataset_sample<W: Write>(
    w: &mut W,
    sample: &RecordedVisionSample,
) -> std::io::Result<()> {
    w.write_all(&sample.track_seed.to_le_bytes())?;
    for v in sample.g_up {
        w.write_all(&v.to_le_bytes())?;
    }
    for v in sample.tgt {
        w.write_all(&v.to_le_bytes())?;
    }
    w.write_all(&sample.rgb_u8)?;
    Ok(())
}

/// Loads all [`RecordedVisionSample`]s from a binary file created by `--record-vision`.
pub fn load_vision_dataset<R: Read>(r: &mut R) -> std::io::Result<Vec<RecordedVisionSample>> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != DATASET_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid vision dataset header",
        ));
    }
    const REC_BYTES: usize = 4 + 3 * 4 + OUT_DIM * 4 + RGB_LEN;
    let mut raw = Vec::new();
    r.read_to_end(&mut raw)?;
    let n = raw.len() / REC_BYTES;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let rec = &raw[i * REC_BYTES..(i + 1) * REC_BYTES];
        let mut off = 0usize;
        let track_seed = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        off += 4;
        let mut g_up = [0.0_f32; 3];
        for v in &mut g_up {
            *v = f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]]);
            off += 4;
        }
        let mut tgt = [0.0_f32; OUT_DIM];
        for v in &mut tgt {
            *v = f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]]);
            off += 4;
        }
        let mut rgb_u8 = [0u8; RGB_LEN];
        rgb_u8.copy_from_slice(&rec[off..off + RGB_LEN]);
        out.push(RecordedVisionSample {
            track_seed,
            g_up,
            tgt,
            rgb_u8,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// RoadVisionNet v2 Architecture (~138.5k params, ~0.45 ms/frame in release)
// ---------------------------------------------------------------------------

/// Pure-Rust 4-Layer Residual ConvNet + 1x1 Projection + 2-Layer MLP road predictor.
#[derive(Clone)]
pub struct RoadVisionNet {
    /// Conv1: 3x3 s2 p1, `IMG_C(5) -> C1_OUT(16)`
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    /// Conv2: 3x3 s2 p1, `C1_OUT(16) -> C2_OUT(32)`
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    /// Conv3: 3x3 s2 p1, `C2_OUT(32) -> C3_OUT(48)`
    pub conv3_w: Vec<f32>,
    pub conv3_b: Vec<f32>,
    /// Conv4: 3x3 s1 p1 residual block, `C3_OUT(48) -> C4_OUT(48)` (+ skip h3)
    pub conv4_w: Vec<f32>,
    pub conv4_b: Vec<f32>,
    /// Proj: 1x1 conv, `C4_OUT(48) -> P_OUT(24)`
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    /// FC1: `FC_IN(722) -> FC_H(128)` (tanh)
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    /// FC2: `FC_H(128) -> OUT_DIM(35)` (linear)
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

/// Intermediate activations saved during training forward pass for backpropagation.
pub struct VisionCache {
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub h3: Vec<f32>,
    pub h4: Vec<f32>,
    pub hp: Vec<f32>,
    pub fc_in: Vec<f32>,
    pub fc1: Vec<f32>,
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
            + C4_OUT * C3_OUT * 9
            + C4_OUT
            + P_OUT * C4_OUT
            + P_OUT
            + FC_H * FC_IN
            + FC_H
            + OUT_DIM * FC_H
            + OUT_DIM
    }

    pub fn random_init(rng: &mut Rng) -> Self {
        let mut init = |len: usize, fan_in: usize, scale_mul: f32| -> Vec<f32> {
            let s = (2.0 / fan_in as f32).sqrt() * scale_mul;
            (0..len).map(|_| rng.range(-s, s)).collect()
        };
        Self {
            conv1_w: init(C1_OUT * IMG_C * 9, IMG_C * 9, 1.0),
            conv1_b: vec![0.0; C1_OUT],
            conv2_w: init(C2_OUT * C1_OUT * 9, C1_OUT * 9, 1.0),
            conv2_b: vec![0.0; C2_OUT],
            conv3_w: init(C3_OUT * C2_OUT * 9, C2_OUT * 9, 1.0),
            conv3_b: vec![0.0; C3_OUT],
            // Smaller init on residual branch so training starts near identity
            conv4_w: init(C4_OUT * C3_OUT * 9, C3_OUT * 9, 0.5),
            conv4_b: vec![0.0; C4_OUT],
            proj_w: init(P_OUT * C4_OUT, C4_OUT, 1.0),
            proj_b: vec![0.0; P_OUT],
            fc1_w: init(FC_H * FC_IN, FC_IN, 0.8),
            fc1_b: vec![0.0; FC_H],
            fc2_w: init(OUT_DIM * FC_H, FC_H, 0.5),
            fc2_b: vec![0.0; OUT_DIM],
        }
    }

    /// Loads the embedded trained vision weights if they match the current v2 format.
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
        v.extend_from_slice(&self.conv4_w);
        v.extend_from_slice(&self.conv4_b);
        v.extend_from_slice(&self.proj_w);
        v.extend_from_slice(&self.proj_b);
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
            conv4_w: take(C4_OUT * C3_OUT * 9),
            conv4_b: take(C4_OUT),
            proj_w: take(P_OUT * C4_OUT),
            proj_b: take(P_OUT),
            fc1_w: take(FC_H * FC_IN),
            fc1_b: take(FC_H),
            fc2_w: take(OUT_DIM * FC_H),
            fc2_b: take(OUT_DIM),
        }
    }

    /// Forward pass returning full activation cache for backpropagation.
    pub fn forward_cache(&self, img: &[f32; IMG_LEN], tilt: [f32; 2]) -> VisionCache {
        let h1 = conv3x3_relu(
            img,
            IMG_C,
            IMG_H,
            IMG_W,
            &self.conv1_w,
            &self.conv1_b,
            C1_OUT,
            H1_H,
            H1_W,
            2,
            None,
        );
        let h2 = conv3x3_relu(
            &h1,
            C1_OUT,
            H1_H,
            H1_W,
            &self.conv2_w,
            &self.conv2_b,
            C2_OUT,
            H2_H,
            H2_W,
            2,
            None,
        );
        let h3 = conv3x3_relu(
            &h2,
            C2_OUT,
            H2_H,
            H2_W,
            &self.conv3_w,
            &self.conv3_b,
            C3_OUT,
            H3_H,
            H3_W,
            2,
            None,
        );
        // Residual conv4: ReLU(conv3x3_s1(h3) + h3)
        let h4 = conv3x3_relu(
            &h3,
            C3_OUT,
            H3_H,
            H3_W,
            &self.conv4_w,
            &self.conv4_b,
            C4_OUT,
            H3_H,
            H3_W,
            1,
            Some(&h3),
        );
        // 1x1 projection: 48 -> 24
        let hp = conv1x1_relu(
            &h4,
            C4_OUT,
            H3_H,
            H3_W,
            &self.proj_w,
            &self.proj_b,
            P_OUT,
        );

        let mut fc_in = Vec::with_capacity(FC_IN);
        fc_in.extend_from_slice(&hp);
        fc_in.push(tilt[0].clamp(-1.0, 1.0));
        fc_in.push(tilt[1].clamp(-1.0, 1.0));

        let mut fc1 = vec![0.0_f32; FC_H];
        for i in 0..FC_H {
            let mut sum = self.fc1_b[i];
            let row = &self.fc1_w[i * FC_IN..(i + 1) * FC_IN];
            for j in 0..FC_IN {
                sum += row[j] * fc_in[j];
            }
            fc1[i] = sum.tanh();
        }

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
            h4,
            hp,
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
        let off_c4_w = off_c3_b + C3_OUT;
        let off_c4_b = off_c4_w + C4_OUT * C3_OUT * 9;
        let off_p_w = off_c4_b + C4_OUT;
        let off_p_b = off_p_w + P_OUT * C4_OUT;
        let off_fc1_w = off_p_b + P_OUT;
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
        let mut d_hp = vec![0.0_f32; FLAT_LEN];
        for i in 0..FC_H {
            let dz = d_fc1[i] * (1.0 - cache.fc1[i] * cache.fc1[i]);
            grads[off_fc1_b + i] += dz;
            let w_off = i * FC_IN;
            let gw_off = off_fc1_w + w_off;
            for j in 0..FC_IN {
                grads[gw_off + j] += dz * cache.fc_in[j];
            }
            for j in 0..FLAT_LEN {
                d_hp[j] += dz * self.fc1_w[w_off + j];
            }
        }

        // Split gradient buffer cleanly for conv layers
        let (g_c1_w, rest) = grads.split_at_mut(off_c1_b);
        let (g_c1_b, rest) = rest.split_at_mut(C1_OUT);
        let (g_c2_w, rest) = rest.split_at_mut(C2_OUT * C1_OUT * 9);
        let (g_c2_b, rest) = rest.split_at_mut(C2_OUT);
        let (g_c3_w, rest) = rest.split_at_mut(C3_OUT * C2_OUT * 9);
        let (g_c3_b, rest) = rest.split_at_mut(C3_OUT);
        let (g_c4_w, rest) = rest.split_at_mut(C4_OUT * C3_OUT * 9);
        let (g_c4_b, rest) = rest.split_at_mut(C4_OUT);
        let (g_p_w, rest) = rest.split_at_mut(P_OUT * C4_OUT);
        let (g_p_b, _) = rest.split_at_mut(P_OUT);

        // Backprop Proj 1x1
        let d_h4 = conv1x1_relu_backward(
            &cache.h4,
            C4_OUT,
            H3_H,
            H3_W,
            &self.proj_w,
            P_OUT,
            &cache.hp,
            &d_hp,
            g_p_w,
            g_p_b,
        );

        // Backprop Residual Conv4: y = ReLU(conv4(h3) + h3)
        // Both conv4 input AND skip connection receive post-ReLU gradient `dz_4`!
        let mut d_h3 = conv3x3_relu_backward(
            &cache.h3,
            C3_OUT,
            H3_H,
            H3_W,
            &self.conv4_w,
            C4_OUT,
            H3_H,
            H3_W,
            1,
            &cache.h4,
            &d_h4,
            g_c4_w,
            g_c4_b,
            true,
        );
        for i in 0..d_h3.len() {
            if cache.h4[i] > 0.0 {
                d_h3[i] += d_h4[i];
            }
        }

        let d_h2 = conv3x3_relu_backward(
            &cache.h2,
            C2_OUT,
            H2_H,
            H2_W,
            &self.conv3_w,
            C3_OUT,
            H3_H,
            H3_W,
            2,
            &cache.h3,
            &d_h3,
            g_c3_w,
            g_c3_b,
            true,
        );
        let d_h1 = conv3x3_relu_backward(
            &cache.h1,
            C1_OUT,
            H1_H,
            H1_W,
            &self.conv2_w,
            C2_OUT,
            H2_H,
            H2_W,
            2,
            &cache.h2,
            &d_h2,
            g_c2_w,
            g_c2_b,
            true,
        );
        let _ = conv3x3_relu_backward(
            img,
            IMG_C,
            IMG_H,
            IMG_W,
            &self.conv1_w,
            C1_OUT,
            H1_H,
            H1_W,
            2,
            &cache.h1,
            &d_h1,
            g_c1_w,
            g_c1_b,
            false,
        );
    }

    /// Fast inference-only forward pass (~0.45 ms on one CPU core in release).
    pub fn forward(&self, img: &[f32; IMG_LEN], tilt: [f32; 2]) -> [f32; OUT_DIM] {
        self.forward_cache(img, tilt).out
    }

    /// Predicts full 3D road geometry `(x(z), y(z))`, curvature, and surface
    /// perception strictly from windshield-top camera pixels + 6-DOF IMU tilt.
    pub fn predict(&self, frame: &CameraFrame, g_up_body: Vec3) -> RoadPerception {
        let img = extract_cnn_input(frame, g_up_body);
        let out = self.forward(&img, [g_up_body.x, g_up_body.z]);
        decode_road_prediction(&out)
    }
}

// ---------------------------------------------------------------------------
// Conv Primitives (3x3 stride 1/2 with optional residual skip, and 1x1 proj)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn conv3x3_relu(
    inp: &[f32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    w: &[f32],
    b: &[f32],
    out_c: usize,
    out_h: usize,
    out_w: usize,
    stride: usize,
    skip: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_c * out_h * out_w];
    let in_plane = in_h * in_w;
    let out_plane = out_h * out_w;
    let oc_stride = in_c * 9;

    for oc in 0..out_c {
        let bias = b[oc];
        let w_oc = oc * oc_stride;
        let out_oc = oc * out_plane;
        for oy in 0..out_h {
            let iy0 = (oy * stride) as isize - 1;
            let out_row = out_oc + oy * out_w;
            for ox in 0..out_w {
                let ix0 = (ox * stride) as isize - 1;
                let mut sum = bias;
                for ic in 0..in_c {
                    let ic_plane = ic * in_plane;
                    let wc = w_oc + ic * 9;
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
                                sum += inp[row + ix as usize] * w[wk + kx as usize];
                            }
                        }
                    }
                }
                let idx = out_row + ox;
                if let Some(sk) = skip {
                    sum += sk[idx];
                }
                out[idx] = if sum > 0.0 { sum } else { 0.0 };
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv3x3_relu_backward(
    inp: &[f32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    w: &[f32],
    out_c: usize,
    out_h: usize,
    out_w: usize,
    stride: usize,
    out: &[f32],
    d_out: &[f32],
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
    let oc_stride = in_c * 9;

    for oc in 0..out_c {
        let w_oc = oc * oc_stride;
        let out_oc = oc * out_plane;
        for oy in 0..out_h {
            let iy0 = (oy * stride) as isize - 1;
            let out_row = out_oc + oy * out_w;
            for ox in 0..out_w {
                let oidx = out_row + ox;
                if out[oidx] <= 0.0 {
                    continue;
                }
                let dz = d_out[oidx];
                if dz == 0.0 {
                    continue;
                }
                gb[oc] += dz;
                let ix0 = (ox * stride) as isize - 1;
                for ic in 0..in_c {
                    let ic_plane = ic * in_plane;
                    let wc = w_oc + ic * 9;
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

fn conv1x1_relu(
    inp: &[f32],
    in_c: usize,
    h: usize,
    w_dim: usize,
    w: &[f32],
    b: &[f32],
    out_c: usize,
) -> Vec<f32> {
    let plane = h * w_dim;
    let mut out = vec![0.0_f32; out_c * plane];
    for oc in 0..out_c {
        let bias = b[oc];
        let w_row = &w[oc * in_c..(oc + 1) * in_c];
        let out_oc = oc * plane;
        for p in 0..plane {
            let mut sum = bias;
            for ic in 0..in_c {
                sum += inp[ic * plane + p] * w_row[ic];
            }
            out[out_oc + p] = if sum > 0.0 { sum } else { 0.0 };
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv1x1_relu_backward(
    inp: &[f32],
    in_c: usize,
    h: usize,
    w_dim: usize,
    w: &[f32],
    out_c: usize,
    out: &[f32],
    d_out: &[f32],
    gw: &mut [f32],
    gb: &mut [f32],
) -> Vec<f32> {
    let plane = h * w_dim;
    let mut d_in = vec![0.0_f32; in_c * plane];
    for oc in 0..out_c {
        let w_off = oc * in_c;
        let out_oc = oc * plane;
        for p in 0..plane {
            let oidx = out_oc + p;
            if out[oidx] <= 0.0 {
                continue;
            }
            let dz = d_out[oidx];
            if dz == 0.0 {
                continue;
            }
            gb[oc] += dz;
            for ic in 0..in_c {
                let idx = ic * plane + p;
                gw[w_off + ic] += dz * inp[idx];
                d_in[idx] += dz * w[w_off + ic];
            }
        }
    }
    d_in
}

// ---------------------------------------------------------------------------
// Target Encoding & Decoding (3D x(z), y(z), Curvature, Surfaces)
// ---------------------------------------------------------------------------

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

/// Converts the 35-float CNN output into a full 3D [`RoadPerception`] used by
/// both the neural drift pilot and the Tesla FSD 3D AR / BEV visualizer.
pub fn decode_road_prediction(out: &[f32; OUT_DIM]) -> RoadPerception {
    let half_w = (out[20] * 12.0).clamp(6.5, 11.0);
    let width = half_w * 2.0;
    let heading = out[21].clamp(-1.4, 1.4);
    let head_near_k = (out[22] / 25.0).clamp(-0.13, 0.13);
    let head_peak_k = (out[23] / 25.0).clamp(-0.13, 0.13);
    let head_peak_dist = (out[24] * 80.0).clamp(6.0, 90.0);

    let near_surface = argmax_surface(&out[25..28]);
    let mid_surface = argmax_surface(&out[28..31]);
    let far_surface = argmax_surface(&out[31..34]);
    let far_z = (out[34] * 90.0).clamp(12.0, 92.0);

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
        let y = (out[10 + i] * 10.0).clamp(-22.0, 22.0);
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
            y,
            width,
            surface: surf,
            confidence: 0.94,
            left_px: 0,
            right_px: 0,
            row_py: 0,
        });
    }

    // Derive true geometric curvature directly from the CNN's predicted x(z) polyline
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

/// Computes the exact ground-truth 35-float target vector and [`RoadPerception`]
/// for a vehicle at `transform` on `track`.
///
/// Used ONLY during offline vision training (`train_vision`), dataset recording
/// (`--record-vision`), and live Calibration / Ground-Truth Verification Mode (`[B]`).
pub fn ground_truth_road_target(
    track: &Track,
    transform: &Transform,
    cfg: &CameraConfig,
) -> ([f32; OUT_DIM], RoadPerception) {
    let pos = transform.translation;
    let inv_rot = transform.rotation.inverse();
    let here = track.locate(pos.x, pos.z);
    let ground_under_car = Vec3::new(pos.x, track.height(pos.x, pos.z), pos.z);
    let ground_y0_body = (inv_rot * (ground_under_car - pos)).y;

    let mut curve_pts: Vec<(f32, f32, f32)> = Vec::with_capacity(65);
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
        curve_pts.push((rel.z, rel.x, rel.y - ground_y0_body));
    }

    let mut tgt = [0.0_f32; OUT_DIM];
    for (i, &z_q) in VISION_Z.iter().enumerate() {
        let (x_val, y_val) = interp_xy_at_z(&curve_pts, z_q).unwrap_or((0.0, 0.0));
        tgt[i] = (x_val / 25.0).clamp(-2.0, 2.0);
        tgt[10 + i] = (y_val / 10.0).clamp(-2.2, 2.2);
    }

    let x5 = tgt[0] * 25.0;
    let x16 = tgt[2] * 25.0;
    let heading = ((x16 - x5) / 11.0).atan();

    tgt[20] = (here.width * 0.5 / 12.0).clamp(0.4, 1.2);
    tgt[21] = heading.clamp(-1.4, 1.4);
    tgt[22] = (here.curvature * 25.0).clamp(-3.2, 3.2);
    tgt[23] = (peak_k * 25.0).clamp(-3.2, 3.2);
    tgt[24] = (peak_dist / 80.0).clamp(0.0, 1.2);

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
    tgt[25 + surf_slot(s_near)] = 1.0;
    tgt[28 + surf_slot(s_mid)] = 1.0;
    tgt[31 + surf_slot(s_far)] = 1.0;
    tgt[34] = (far_z / 90.0).clamp(0.1, 1.05);

    let gt_road = decode_road_prediction(&tgt);
    (tgt, gt_road)
}

fn interp_xy_at_z(pts: &[(f32, f32, f32)], z_q: f32) -> Option<(f32, f32)> {
    if pts.is_empty() {
        return None;
    }
    for w in pts.windows(2) {
        let (z0, x0, y0) = w[0];
        let (z1, x1, y1) = w[1];
        if (z0 <= z_q && z_q <= z1) || (z1 <= z_q && z_q <= z0) {
            let dz = z1 - z0;
            if dz.abs() < 1e-4 {
                return Some((x0, y0));
            }
            let t = (z_q - z0) / dz;
            return Some((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t));
        }
    }
    pts.iter()
        .min_by(|a, b| (a.0 - z_q).abs().total_cmp(&(b.0 - z_q).abs()))
        .map(|p| (p.1, p.2))
}
