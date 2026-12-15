//! Vision perception & Visual-Inertial Odometry (VIO) operating strictly on
//! raw [`CameraFrame`] pixels and 6-DOF [`ImuSample`] measurements.
//!
//! Zero privileged access to `Track`, `Vehicle`, or world `Transform`.

use std::collections::VecDeque;

use glam::{Quat, Vec2, Vec3};

use crate::camera::{CameraConfig, CameraFrame, ImuSample, VehicleSensors};
use crate::physics::{SurfaceType, GRAVITY};

/// Pixel-level semantic class inferred purely from RGB appearance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixelClass {
    Asphalt,
    Gravel,
    /// Bright cool/neutral white: either Snow/Ice road interior (wide band) or
    /// painted white edge-line / white curb boundary on Asphalt/Gravel.
    Bright,
    CenterMark,
    CurbRed,
    OffRoad,
}

/// One detected road centerline slice projected onto the 3D road surface in body
/// coordinates (`+X` left, `+Y` up relative to car ground plane, `+Z` forward, metres).
#[derive(Clone, Copy, Debug)]
pub struct RoadSample {
    /// Forward distance ahead of the car CG (m).
    pub z: f32,
    /// Signed lateral position of the road centreline in body frame (m, positive left).
    pub x: f32,
    /// Vertical elevation of the road centreline relative to the ground under the car (m).
    pub y: f32,
    /// Estimated road width at this row (m).
    pub width: f32,
    /// Dominant surface classified on this slice.
    pub surface: SurfaceType,
    /// Confidence in `[0, 1]` based on curb/edge strength and width plausibility.
    pub confidence: f32,
    /// Pixel column span `[left_px, right_px]` of the detected road corridor on this row.
    pub left_px: usize,
    pub right_px: usize,
    pub row_py: usize,
}

/// Complete road geometry & surface perception extracted from one camera frame.
#[derive(Clone, Debug)]
pub struct RoadPerception {
    /// Whether a usable road corridor was detected in the frame.
    pub valid: bool,
    /// Projected centerline slices sorted from near to far.
    pub samples: Vec<RoadSample>,
    /// Fitted polynomial `x(z) = c0 + c1*z + c2*z^2` (body frame metres).
    pub poly_c0: f32,
    pub poly_c1: f32,
    pub poly_c2: f32,
    /// Road lateral offset near the car (`+` = road centre is left of car, m).
    pub road_center_x: f32,
    /// Estimated road heading error relative to car nose (rad, `+` = road points left).
    pub road_heading: f32,
    /// Estimated near curvature (1/m, `+` = left turn).
    pub near_curvature: f32,
    /// Peak signed curvature visible ahead (1/m, `+` = left turn).
    pub peak_curvature: f32,
    /// Distance (m) to the sharpest visible bend ahead.
    pub peak_curvature_dist: f32,
    /// Classified surface under / immediately ahead of the car (5..18 m).
    pub near_surface: SurfaceType,
    /// Classified surface in the mid/far lookahead (18..65 m) — lowest-grip surface seen ahead.
    pub ahead_surface: SurfaceType,
    /// Distance (m) to a lower-grip surface transition if detected ahead.
    pub transition_dist: Option<f32>,
    /// Mean road width perceived (m).
    pub road_width: f32,
    /// Fraction of road rows successfully tracked `[0, 1]`.
    pub visibility: f32,
}

impl Default for RoadPerception {
    fn default() -> Self {
        Self {
            valid: false,
            samples: Vec::new(),
            poly_c0: 0.0,
            poly_c1: 0.0,
            poly_c2: 0.0,
            road_center_x: 0.0,
            road_heading: 0.0,
            near_curvature: 0.0,
            peak_curvature: 0.0,
            peak_curvature_dist: 30.0,
            near_surface: SurfaceType::Asphalt,
            ahead_surface: SurfaceType::Asphalt,
            transition_dist: None,
            road_width: 18.0,
            visibility: 0.0,
        }
    }
}

impl RoadPerception {
    /// Evaluates the visually-perceived road centreline lateral coordinate `x`
    /// (body frame, positive left) at forward distance `z` (m).
    pub fn target_x_at(&self, z: f32) -> Option<f32> {
        if self.samples.is_empty() {
            return None;
        }
        if z <= self.samples[0].z {
            return Some(self.samples[0].x);
        }
        for w in self.samples.windows(2) {
            if z >= w[0].z && z <= w[1].z {
                let dz = (w[1].z - w[0].z).max(1e-3);
                let t = (z - w[0].z) / dz;
                return Some(w[0].x + (w[1].x - w[0].x) * t);
            }
        }
        let n = self.samples.len();
        if n >= 2 {
            let a = self.samples[n - 2];
            let b = self.samples[n - 1];
            let dz = (b.z - a.z).max(1.0);
            let slope = ((b.x - a.x) / dz).clamp(-2.0, 2.0);
            let extra = (z - b.z).min(18.0);
            Some(b.x + slope * extra)
        } else {
            Some(self.samples[0].x)
        }
    }

    /// Evaluates the visually-perceived road centreline vertical elevation `y`
    /// (body frame metres relative to car ground plane) at forward distance `z`.
    pub fn target_y_at(&self, z: f32) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        if z <= self.samples[0].z {
            return self.samples[0].y * (z / self.samples[0].z.max(1.0)).clamp(0.0, 1.0);
        }
        for w in self.samples.windows(2) {
            if z >= w[0].z && z <= w[1].z {
                let dz = (w[1].z - w[0].z).max(1e-3);
                let t = (z - w[0].z) / dz;
                return w[0].y + (w[1].y - w[0].y) * t;
            }
        }
        let n = self.samples.len();
        if n >= 2 {
            let a = self.samples[n - 2];
            let b = self.samples[n - 1];
            let dz = (b.z - a.z).max(1.0);
            let slope = ((b.y - a.y) / dz).clamp(-0.35, 0.35);
            b.y + slope * (z - b.z).min(18.0)
        } else {
            self.samples[0].y
        }
    }

    /// Returns the perceived surface closest to forward distance `z` (m).
    pub fn surface_at(&self, z: f32) -> SurfaceType {
        if self.samples.is_empty() {
            return if z < 20.0 {
                self.near_surface
            } else {
                self.ahead_surface
            };
        }
        self.samples
            .iter()
            .min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs()))
            .map_or(self.near_surface, |s| s.surface)
    }

    /// Estimated road curvature (1/m, positive left) at forward distance `z`.
    pub fn curvature_at(&self, z: f32) -> f32 {
        let dx = self.poly_c1 + 2.0 * self.poly_c2 * z;
        let ddx = 2.0 * self.poly_c2;
        ddx / (1.0 + dx * dx).powf(1.5)
    }
}

// ---------------------------------------------------------------------------
// Pixel Classification & Road Corridor Extraction
// ---------------------------------------------------------------------------

#[inline]
fn classify_pixel(rgb: [u8; 3]) -> PixelClass {
    let r = rgb[0] as f32 / 255.0;
    let g = rgb[1] as f32 / 255.0;
    let b = rgb[2] as f32 / 255.0;

    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let chroma = max_c - min_c;
    let lum = 0.299 * r + 0.587 * g + 0.114 * b;

    // 1. High-contrast red rumble curbs & corner chevrons (crimson: huge r-g & r-b gap;
    //    must stay well above ochre/brown gravel which has r-g ~= 0.15!)
    if r > 0.48 && (r - g) > 0.28 && (r - b) > 0.28 {
        return PixelClass::CurbRed;
    }

    // 2. Clearly green grass / pine foliage -> Off-road
    if g > r + 0.025 && g > b + 0.028 {
        return PixelClass::OffRoad;
    }
    if lum < 0.055 && g >= r {
        return PixelClass::OffRoad;
    }

    // 3. Bright white/cool-white (Snow/Ice road interior including packed wheel
    //    ruts down to lum ~0.62, OR painted white edge-line/curb; strictly above
    //    plowed snowbank shoulders at lum ~0.50..0.58).
    if lum > 0.61 && chroma < 0.20 && b >= r - 0.04 {
        return PixelClass::Bright;
    }

    // 4. Painted dashed yellow/cream centerline on the road (both bright sunlit
    //    and PBR vertex-tinted tarmac markings, without colliding with ochre gravel)
    if lum > 0.14 && r > b + 0.04 && g > b + 0.035 && (r - g).abs() < 0.045 {
        return PixelClass::CenterMark;
    }

    // 5. Warm earthy gravel road (warm ochre/tan with clear red > green > blue)
    if r > b + 0.075 && r > g + 0.032 && g > b + 0.015 && lum > 0.16 && lum < 0.78 {
        return PixelClass::Gravel;
    }

    // 6. Neutral tarmac asphalt (dark-to-medium grey, low chroma, tolerating
    //    cool sky-lit PBR reflection while rejecting sky blue & snowbanks)
    if chroma < 0.14 && lum >= 0.05 && lum <= 0.56 && (b - r) < 0.12 {
        return PixelClass::Asphalt;
    }

    PixelClass::OffRoad
}

/// Whether `c` belongs to the interior of a road whose surface is `surf`.
/// Crucially, on Asphalt and Gravel, `Bright` (white edge line / white curb) is
/// a HARD BOUNDARY, whereas on Snow/Ice `Bright` IS the road interior!
#[inline]
fn matches_surface(c: PixelClass, surf: SurfaceType) -> bool {
    match surf {
        SurfaceType::Asphalt => matches!(c, PixelClass::Asphalt | PixelClass::CenterMark),
        SurfaceType::Gravel => matches!(c, PixelClass::Gravel | PixelClass::CenterMark),
        SurfaceType::SnowIce => matches!(c, PixelClass::Bright | PixelClass::CenterMark),
    }
}

#[inline]
fn seed_surface(c: PixelClass) -> Option<SurfaceType> {
    match c {
        PixelClass::Asphalt => Some(SurfaceType::Asphalt),
        PixelClass::Gravel => Some(SurfaceType::Gravel),
        PixelClass::Bright => Some(SurfaceType::SnowIce),
        _ => None,
    }
}

#[inline]
fn is_boundary_for(c: PixelClass, surf: SurfaceType) -> bool {
    match surf {
        SurfaceType::Asphalt | SurfaceType::Gravel => {
            matches!(c, PixelClass::CurbRed | PixelClass::Bright)
        }
        SurfaceType::SnowIce => matches!(c, PixelClass::CurbRed),
    }
}

/// Projects a camera pixel `(px, py)` onto the level ground plane `y = 0` in
/// vehicle body coordinates (`+X` left, `+Z` forward), compensating for
/// camera mount tilt and IMU-estimated chassis pitch & roll.
#[inline]
fn pixel_to_ground(
    px: f32,
    py: f32,
    cfg: &CameraConfig,
    cam_to_level: Quat,
    cam_height: f32,
) -> Option<Vec2> {
    let f = cfg.focal_px();
    let rx = (0.5 * cfg.width as f32 - px) / f;
    let ry = (0.5 * cfg.height as f32 - py) / f;
    let dir = cam_to_level * Vec3::new(rx, ry, 1.0);
    if dir.y >= -0.015 {
        return None;
    }
    let t = -cam_height / dir.y;
    if !(0.7..=110.0).contains(&t) {
        return None;
    }
    let z = cfg.mount_offset.z + dir.z * t;
    let x = cfg.mount_offset.x + dir.x * t;
    if z < 2.0 || z > 100.0 || x.abs() > 85.0 {
        return None;
    }
    Some(Vec2::new(x, z))
}

/// Extracts road corridor geometry, curvature profile, and surface types purely
/// from `frame` and the IMU-estimated gravity vector `g_up_body`.
pub fn perceive_road(
    frame: &CameraFrame,
    g_up_body: Vec3,
    prev_center_px: Option<f32>,
) -> RoadPerception {
    let cfg = &frame.config;
    let w = cfg.width;
    let h = cfg.height;
    let mut out = RoadPerception::default();
    if w < 16 || h < 16 || frame.rgb.len() < w * h * 3 {
        return out;
    }

    // Project onto the car's road-aligned body plane (`y_body = 0`), NOT the
    // world-horizontal plane — on uphill crests and downhill hollows the chassis
    // pitches with the road, so body-plane IPM tracks hills and jumps cleanly!
    let _ = g_up_body;
    let cam_to_level = Quat::from_rotation_x(cfg.pitch_down_rad);
    let cam_height = cfg.nominal_ground_height();

    // Classify every pixel once
    let mut classes = vec![PixelClass::OffRoad; w * h];
    let mut lum_buf = vec![0.0_f32; w * h];
    for py in 0..h {
        for px in 0..w {
            let rgb = frame.pixel(px, py);
            let idx = py * w + px;
            classes[idx] = classify_pixel(rgb);
            lum_buf[idx] =
                (0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32) / 255.0;
        }
    }

    let mut tracked_cx = prev_center_px
        .unwrap_or(w as f32 * 0.5)
        .clamp(10.0, (w - 10) as f32);
    let mut tracked_surf: Option<SurfaceType> = None;
    let mut consecutive_misses = 0u32;
    let mut rows_attempted = 0u32;
    let mut samples = Vec::with_capacity(h / 2);

    // Bottom-up corridor tracking from near hood up toward horizon
    for py in (10..(h - 2)).rev() {
        let Some(probe) =
            pixel_to_ground(tracked_cx, py as f32 + 0.5, cfg, cam_to_level, cam_height)
        else {
            continue;
        };
        if probe.y > 76.0 {
            continue;
        }
        rows_attempted += 1;

        let row_off = py * w;
        let search_rad = if samples.is_empty() { w / 2 } else { (w / 4).max(18) };
        let c_int = tracked_cx.round() as isize;
        let lo = (c_int - search_rad as isize).max(1) as usize;
        let hi = (c_int + search_rad as isize).min((w - 2) as isize) as usize;

        // Scan candidate contiguous single-surface road interior runs bounded by
        // white edge lines, red curbs, or off-road terrain.
        let mut best_run: Option<(usize, usize, f32, SurfaceType, f32)> = None;
        let mut x = lo;
        while x <= hi {
            let Some(surf) = seed_surface(classes[row_off + x]) else {
                x += 1;
                continue;
            };

            // Expand left if our run started at `lo`
            let mut left_edge = x;
            if left_edge == lo {
                let mut lx = left_edge;
                let mut gap = 0u32;
                while lx > 0 {
                    lx -= 1;
                    let c = classes[row_off + lx];
                    if matches_surface(c, surf) {
                        gap = 0;
                        left_edge = lx;
                    } else if is_boundary_for(c, surf) {
                        break;
                    } else {
                        gap += 1;
                        if gap > 1 {
                            break;
                        }
                    }
                }
            }

            // Expand right from `x`
            let mut run_end = x;
            let mut gap = 0u32;
            while x < w - 1 {
                let c = classes[row_off + x];
                if matches_surface(c, surf) {
                    gap = 0;
                    run_end = x;
                } else if is_boundary_for(c, surf) {
                    break;
                } else {
                    gap += 1;
                    if gap > 1 {
                        break;
                    }
                }
                x += 1;
            }

            let px_width = (run_end + 1).saturating_sub(left_edge);
            if px_width >= 4 {
                let lg = pixel_to_ground(left_edge as f32, py as f32 + 0.5, cfg, cam_to_level, cam_height);
                let rg = pixel_to_ground(
                    (run_end + 1) as f32,
                    py as f32 + 0.5,
                    cfg,
                    cam_to_level,
                    cam_height,
                );
                if let (Some(lg), Some(rg)) = (lg, rg) {
                    let est_w = (lg.x - rg.x).abs();
                    let clipped_l = left_edge <= 1;
                    let clipped_r = run_end >= w - 2;
                    let plausible = if clipped_l && clipped_r {
                        est_w >= 4.0 && est_w <= 26.0
                    } else if clipped_l || clipped_r {
                        est_w >= 4.0 && est_w <= 28.0
                    } else {
                        est_w >= 8.0 && est_w <= 26.0
                    };
                    if plausible {
                        let mid_px = 0.5 * (left_edge as f32 + run_end as f32);
                        let dist_pen = (mid_px - tracked_cx).abs() / (w as f32);

                        let edge_l = left_edge >= 2
                            && (is_boundary_for(classes[row_off + left_edge - 1], surf)
                                || is_boundary_for(classes[row_off + left_edge - 2], surf));
                        let edge_r = run_end + 2 < w
                            && (is_boundary_for(classes[row_off + run_end + 1], surf)
                                || is_boundary_for(classes[row_off + run_end + 2], surf));
                        let edge_bonus =
                            if edge_l { 0.45 } else { 0.0 } + if edge_r { 0.45 } else { 0.0 };
                        let surf_bonus = if tracked_surf == Some(surf) { 0.15 } else { 0.0 };
                        let width_err = ((est_w - 17.0).abs() / 10.0).min(1.0);
                        let score = 1.0 + edge_bonus + surf_bonus - dist_pen * 1.6 - width_err * 0.5;

                        if best_run.map_or(true, |b| score > b.2) {
                            best_run = Some((left_edge, run_end, score, surf, est_w));
                        }
                    }
                }
            }
            x += 1;
        }

        if let Some((le, re, score, surf, est_w)) = best_run {
            consecutive_misses = 0;
            let clipped_l = le <= 1;
            let clipped_r = re >= w - 2;

            // A row where BOTH edges are outside the camera FOV carries zero
            // lateral position information — skip it so it cannot bias center_x to 0!
            if clipped_l && clipped_r {
                tracked_surf = Some(surf);
                continue;
            }

            let lg =
                pixel_to_ground(le as f32, py as f32 + 0.5, cfg, cam_to_level, cam_height).unwrap();
            let rg = pixel_to_ground(
                (re + 1) as f32,
                py as f32 + 0.5,
                cfg,
                cam_to_level,
                cam_height,
            )
            .unwrap();

            // When one road edge is clipped off-screen (common right in front of the
            // hood or during a big drift), reconstruct centerline from the visible edge!
            let nominal_half_w = 8.4_f32;
            let (center_x, width_m) = match (clipped_l, clipped_r) {
                (false, false) => (0.5 * (lg.x + rg.x), est_w),
                (true, false) => (rg.x + nominal_half_w, 18.0),
                (false, true) => (lg.x - nominal_half_w, 18.0),
                (true, true) => unreachable!(),
            };
            let z = 0.5 * (lg.y + rg.y);

            let mid_px = 0.5 * (le as f32 + re as f32);
            tracked_cx = tracked_cx * 0.30 + mid_px * 0.70;
            tracked_surf = Some(surf);

            let conf = score.clamp(0.15, 1.0);
            samples.push(RoadSample {
                z,
                x: center_x,
                y: 0.0,
                width: width_m,
                surface: surf,
                confidence: conf,
                left_px: le,
                right_px: re,
                row_py: py,
            });
        } else {
            consecutive_misses += 1;
            if !samples.is_empty() && consecutive_misses >= 5 {
                break;
            }
        }
    }

    let _ = lum_buf;
    if samples.len() < 3 {
        return out;
    }

    samples.sort_by(|a, b| a.z.total_cmp(&b.z));

    // Median-filter single-row lateral spikes
    let mut filtered: Vec<RoadSample> = Vec::with_capacity(samples.len());
    for i in 0..samples.len() {
        let s = samples[i];
        if i > 0 && i + 1 < samples.len() {
            let avg_x = 0.5 * (samples[i - 1].x + samples[i + 1].x);
            if (s.x - avg_x).abs() > 3.5 {
                continue;
            }
        }
        filtered.push(s);
    }
    if filtered.len() < 3 {
        return out;
    }

    let (c0, c1, c2) = fit_quadratic(&filtered);

    // Near road lateral offset directly from nearest valid slices (immune to far-curve extrapolation!)
    let mut near_x_sum = 0.0_f32;
    let mut near_w_sum = 0.0_f32;
    for s in filtered.iter().take(6) {
        let w_s = s.confidence / (1.0 + 0.15 * s.z);
        near_x_sum += s.x * w_s;
        near_w_sum += w_s;
    }
    let direct_near_x = if near_w_sum > 1e-4 {
        (near_x_sum / near_w_sum).clamp(-18.0, 18.0)
    } else {
        c0.clamp(-18.0, 18.0)
    };

    // Smooth lateral positions with a 5-point moving average before curvature
    // estimation so single-pixel row quantization never creates phantom bends.
    let smooth_x: Vec<f32> = (0..filtered.len())
        .map(|i| {
            let lo = i.saturating_sub(2);
            let hi = (i + 2).min(filtered.len() - 1);
            let sum: f32 = (lo..=hi).map(|j| filtered[j].x).sum();
            sum / (hi - lo + 1) as f32
        })
        .collect();

    // Peak curvature measured along well-spaced smoothed triplets (min half-chord 8 m)
    let mut peak_k = 0.0_f32;
    let mut peak_dist = 28.0_f32;
    for i in 0..filtered.len() {
        let bz = filtered[i].z;
        let bx = smooth_x[i];
        let Some(ai) = (0..i).rev().find(|&j| bz - filtered[j].z >= 7.5) else {
            continue;
        };
        let Some(ci) = ((i + 1)..filtered.len()).find(|&j| filtered[j].z - bz >= 7.5) else {
            continue;
        };
        let k = three_point_curvature(
            Vec2::new(smooth_x[ai], filtered[ai].z),
            Vec2::new(bx, bz),
            Vec2::new(smooth_x[ci], filtered[ci].z),
        );
        if k.abs() > peak_k.abs() {
            peak_k = k;
            peak_dist = bz;
        }
    }

    let poly_k_near = (2.0 * c2 / (1.0 + c1 * c1).powf(1.5)).clamp(-0.12, 0.12);
    if peak_k.abs() < 1e-4 {
        peak_k = poly_k_near;
        peak_dist = filtered[filtered.len() / 2].z;
    }

    // Surface classification: near (z < 18 m) vs ahead (z >= 18 m)
    let mut near_counts = [0u32; 3];
    let mut far_counts = [0u32; 3];
    let mut snow_dist: Option<f32> = None;
    let mut gravel_dist: Option<f32> = None;
    let mut w_sum = 0.0_f32;
    let mut w_cnt = 0.0_f32;

    for s in &filtered {
        let slot = match s.surface {
            SurfaceType::Asphalt => 0,
            SurfaceType::Gravel => 1,
            SurfaceType::SnowIce => 2,
        };
        if s.z < 18.0 {
            near_counts[slot] += 1;
        } else {
            far_counts[slot] += 1;
            if s.surface == SurfaceType::SnowIce && snow_dist.is_none() {
                snow_dist = Some(s.z);
            }
            if s.surface == SurfaceType::Gravel && gravel_dist.is_none() {
                gravel_dist = Some(s.z);
            }
        }
        w_sum += s.width;
        w_cnt += 1.0;
    }

    let pick = |counts: [u32; 3], fallback: SurfaceType| -> SurfaceType {
        let total = counts[0] + counts[1] + counts[2];
        if total == 0 {
            return fallback;
        }
        if counts[2] >= counts[1] && counts[2] >= counts[0] {
            SurfaceType::SnowIce
        } else if counts[1] >= counts[0] {
            SurfaceType::Gravel
        } else {
            SurfaceType::Asphalt
        }
    };

    let near_surface = pick(near_counts, pick(far_counts, SurfaceType::Asphalt));
    let ahead_surface = if far_counts[2] >= 3 {
        SurfaceType::SnowIce
    } else if far_counts[1] >= 3 && near_surface == SurfaceType::Asphalt {
        SurfaceType::Gravel
    } else {
        pick(far_counts, near_surface)
    };

    let transition_dist =
        if ahead_surface.friction_coefficient() < near_surface.friction_coefficient() {
            match ahead_surface {
                SurfaceType::SnowIce => snow_dist,
                SurfaceType::Gravel => gravel_dist,
                SurfaceType::Asphalt => None,
            }
        } else {
            None
        };

    out.valid = true;
    out.poly_c0 = c0;
    out.poly_c1 = c1;
    out.poly_c2 = c2;
    out.road_center_x = direct_near_x;
    out.road_heading = c1.atan();
    out.near_curvature = poly_k_near;
    out.peak_curvature = peak_k.clamp(-0.12, 0.12);
    out.peak_curvature_dist = peak_dist;
    out.near_surface = near_surface;
    out.ahead_surface = ahead_surface;
    out.transition_dist = transition_dist;
    out.road_width = if w_cnt > 0.0 {
        (w_sum / w_cnt).clamp(14.0, 22.0)
    } else {
        18.0
    };
    out.visibility = (filtered.len() as f32 / rows_attempted.max(1) as f32).clamp(0.0, 1.0);
    out.samples = filtered;
    out
}

/// Signed Menger curvature of 3 ground points `(x, z)` in body frame (`+X` left, `+Z` forward).
/// Positive curvature means the path curves to the LEFT (`+X`).
fn three_point_curvature(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    let ab = b - a;
    let bc = c - b;
    let ac = c - a;
    let denom = ab.length() * bc.length() * ac.length();
    if denom < 1e-2 {
        return 0.0;
    }
    let cross2 = ab.y * bc.x - ab.x * bc.y;
    (2.0 * cross2 / denom).clamp(-0.13, 0.13)
}

/// Weighted least-squares fit of `x(z) = c0 + c1*z + c2*z^2`.
fn fit_quadratic(samples: &[RoadSample]) -> (f32, f32, f32) {
    let mut m = [[0.0_f64; 3]; 3];
    let mut b = [0.0_f64; 3];

    for s in samples {
        let w = (s.confidence as f64) / (1.0 + 0.03 * s.z as f64);
        let z = s.z as f64;
        let z2 = z * z;
        let phi = [1.0, z, z2];
        for r in 0..3 {
            b[r] += w * phi[r] * s.x as f64;
            for c in 0..3 {
                m[r][c] += w * phi[r] * phi[c];
            }
        }
    }
    m[0][0] += 1e-2;
    m[1][1] += 5e-2;
    m[2][2] += 2e-1;

    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    if det.abs() < 1e-9 {
        let mean_x = samples.iter().map(|s| s.x).sum::<f32>() / samples.len() as f32;
        return (mean_x, 0.0, 0.0);
    }

    let det0 = b[0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (b[1] * m[2][2] - m[1][2] * b[2])
        + m[0][2] * (b[1] * m[2][1] - m[1][1] * b[2]);
    let det1 = m[0][0] * (b[1] * m[2][2] - m[1][2] * b[2])
        - b[0] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * b[2] - b[1] * m[2][0]);
    let det2 = m[0][0] * (m[1][1] * b[2] - b[1] * m[2][1])
        - m[0][1] * (m[1][0] * b[2] - b[1] * m[2][0])
        + b[0] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    ((det0 / det) as f32, (det1 / det) as f32, (det2 / det) as f32)
}

// ---------------------------------------------------------------------------
// Visual-Inertial Odometry (6-DOF IMU + Multi-Frame Ground-Plane Homography)
// ---------------------------------------------------------------------------

/// One sub-pixel-accurate curb red<->white transition edge detected in the
/// camera image, projected to continuous ground distance `z` (m).
#[derive(Clone, Copy, Debug)]
struct CurbEdge {
    z: f32,
    /// `true` = red is nearer than white (rising redness with py), `false` = white nearer than red.
    rising: bool,
    /// `true` = left curb, `false` = right curb.
    is_left: bool,
}

#[derive(Clone)]
struct FrameHistory {
    edges: Vec<CurbEdge>,
    luma_sample: [f32; 64],
    dt: f32,
    pitch_rate: f32,
    yaw_rate: f32,
}

/// Sensor-only vehicle state estimator fusing 6-DOF IMU kinematics with
/// multi-frame ground-plane homography optical flow from hood-camera frames.
#[derive(Clone, Debug)]
pub struct VisualInertialEstimator {
    /// Estimated world-up unit vector in body frame (`(0, 1, 0)` on level ground).
    pub g_up_body: Vec3,
    /// Estimated body-frame velocity `[vx, vy, vz]` (m/s), `+X` left, `+Z` forward.
    pub vel_body: Vec3,
    /// Estimated body-frame linear acceleration with gravity removed (m/s^2).
    pub linear_accel_body: Vec3,
    /// Estimated effective surface friction coefficient (fused vision prior + IMU).
    pub est_mu: f32,
    /// Confidence `[0, 1]` of the latest optical-flow velocity measurement.
    pub flow_confidence: f32,
    /// Latest detected curb transition edges `(z_m, is_left)` for FSD overlay visualization.
    pub latest_curb_edges: Vec<(f32, bool)>,
    history: VecDeque<FrameHistory>,
    /// Ring buffer of recent curb-odometry speed readings for median-of-3 rejection
    /// of single-frame outliers.
    recent_speed_meas: VecDeque<f32>,
    prev_w: usize,
    prev_h: usize,
    flow_locks: u32,
    ticks_since_lock: u32,
    initialized: bool,
}

impl std::fmt::Debug for FrameHistory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameHistory")
            .field("dt", &self.dt)
            .finish()
    }
}

impl Default for VisualInertialEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl VisualInertialEstimator {
    pub fn new() -> Self {
        Self {
            g_up_body: Vec3::Y,
            vel_body: Vec3::ZERO,
            linear_accel_body: Vec3::ZERO,
            est_mu: SurfaceType::Asphalt.friction_coefficient(),
            flow_confidence: 0.0,
            latest_curb_edges: Vec::new(),
            history: VecDeque::with_capacity(8),
            recent_speed_meas: VecDeque::with_capacity(4),
            prev_w: 0,
            prev_h: 0,
            flow_locks: 0,
            ticks_since_lock: 0,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.g_up_body = Vec3::Y;
        self.vel_body = Vec3::ZERO;
        self.linear_accel_body = Vec3::ZERO;
        self.est_mu = SurfaceType::Asphalt.friction_coefficient();
        self.flow_confidence = 0.0;
        self.latest_curb_edges.clear();
        self.history.clear();
        self.recent_speed_meas.clear();
        self.flow_locks = 0;
        self.ticks_since_lock = 0;
        self.initialized = false;
    }

    /// Estimated ground speed (m/s).
    #[inline]
    pub fn speed(&self) -> f32 {
        Vec2::new(self.vel_body.x, self.vel_body.z).length()
    }

    /// Estimated chassis side-slip angle (rad, positive sliding to the left —
    /// matches `DriftEnv::body_slip()`).
    #[inline]
    pub fn body_slip_rad(&self) -> f32 {
        let horiz = Vec2::new(self.vel_body.x, self.vel_body.z).length();
        if horiz > 1.5 {
            (-self.vel_body.x).atan2(self.vel_body.z)
        } else {
            0.0
        }
    }

    /// Updates attitude, velocity, slip angle, and surface grip purely from the
    /// 6-DOF IMU and current camera frame.
    pub fn update(
        &mut self,
        frame: &CameraFrame,
        imu: &ImuSample,
        road: &RoadPerception,
        dt: f32,
    ) {
        let dt = dt.clamp(1e-4, 0.1);
        let cfg = &frame.config;
        let w = cfg.width;
        let h = cfg.height;

        if self.prev_w != w || self.prev_h != h {
            self.history.clear();
            self.prev_w = w;
            self.prev_h = h;
        }

        // --- 1. 6-DOF IMU Complementary Attitude Filter ---------------------
        // Propagate body-frame world-up vector with gyro; only pull gently toward
        // accel_body when total specific force is tightly within 1G (otherwise
        // hard acceleration/braking/cornering tilts g_up_body and eats true a_lin!).
        let g_gyro = (self.g_up_body - imu.gyro_body.cross(self.g_up_body) * dt).normalize_or_zero();
        let a_mag = imu.accel_body.length();
        let dyn_g = (a_mag - GRAVITY).abs();
        let gyro_mag = imu.gyro_body.length();
        let acc_weight = if dyn_g < 0.75 && gyro_mag < 0.20 {
            let quiet = (1.0 - dyn_g / 0.75).clamp(0.0, 1.0);
            if !self.initialized {
                0.5 * quiet
            } else {
                quiet * (0.45 * dt).min(0.08)
            }
        } else {
            0.0
        };
        if acc_weight > 0.0 && a_mag > 2.0 {
            self.g_up_body = g_gyro
                .lerp(imu.accel_body / a_mag, acc_weight)
                .normalize_or_zero();
        } else {
            self.g_up_body = g_gyro;
        }
        if self.g_up_body.length_squared() < 0.5 || self.g_up_body.y < 0.4 {
            self.g_up_body = Vec3::Y;
        }

        // Remove gravity to recover body-frame linear acceleration
        self.linear_accel_body = imu.accel_body - self.g_up_body * GRAVITY;

        // --- 2. IMU Rotating-Frame Velocity Kinematics Prediction -----------
        // dv_body/dt = a_lin - omega x v_body
        let coriolis = imu.gyro_body.cross(self.vel_body);
        self.vel_body += (self.linear_accel_body - coriolis) * dt;
        self.vel_body.y *= (-dt * 10.0).exp();
        // Gentle lateral-velocity leak prevents pure-IMU lateral bias from
        // growing unboundedly when driving straight; scale the quiet gate by
        // est_mu so steady-state low-g drifts on Snow/Ice are NOT leaked away!
        let quiet_ax = (0.14 * self.est_mu * GRAVITY).clamp(0.35, 1.4);
        let lat_leak = if imu.gyro_body.y.abs() < 0.08 && self.linear_accel_body.x.abs() < quiet_ax {
            0.90
        } else {
            0.16
        };
        self.vel_body.x *= (-dt * lat_leak).exp();
        self.vel_body.x = self.vel_body.x.clamp(-30.0, 30.0);
        self.vel_body.z = self.vel_body.z.clamp(-15.0, 62.0);

        // --- 3. Adaptive-Baseline Multi-Row Curb-Edge Visual Odometry -------
        let edges = extract_curb_edges(frame, road);
        self.latest_curb_edges.clear();
        for e in &edges {
            self.latest_curb_edges.push((e.z, e.is_left));
        }
        let luma_sample = sample_zupt_grid(frame);

        self.ticks_since_lock = self.ticks_since_lock.saturating_add(1);
        if !self.history.is_empty() {
            // Fixed 0.14 s baseline spans 0.4..7.0 m across 3..50 m/s — always
            // strictly below the 12 m same-polarity curb period so edge matching
            // is globally unambiguous and can never alias to half speed.
            const TARGET_DT: f32 = 0.14;

            let mut accum_dt = dt;
            let mut pitch_sum = imu.gyro_body.x * dt;
            let mut yaw_sum = imu.gyro_body.y * dt;
            let mut ref_idx = self.history.len() - 1;
            for idx in (0..self.history.len()).rev() {
                ref_idx = idx;
                if accum_dt >= TARGET_DT {
                    break;
                }
                if idx > 0 {
                    let he = &self.history[idx];
                    accum_dt += he.dt;
                    pitch_sum += he.pitch_rate * he.dt;
                    yaw_sum += he.yaw_rate * he.dt;
                }
            }

            if accum_dt >= 0.075
                && imu.gyro_body.y.abs() < 0.42
                && imu.gyro_body.x.abs() < 0.25
                && imu.gyro_body.z.abs() < 0.30
            {
                let prev_edges = &self.history[ref_idx].edges;
                let mean_yaw = yaw_sum / accum_dt;
                let require_two = self.flow_locks == 0;

                if let Some((speed_meas, conf)) = match_curb_edges(
                    prev_edges,
                    &edges,
                    accum_dt,
                    pitch_sum,
                    cfg.nominal_ground_height(),
                    mean_yaw,
                    road.road_width * 0.5,
                    require_two,
                ) {
                    self.recent_speed_meas.push_back(speed_meas);
                    while self.recent_speed_meas.len() > 3 {
                        self.recent_speed_meas.pop_front();
                    }

                    // Require median-of-3 with tight agreement (< 3.5 m/s spread)
                    // so a single-frame occlusion or far-row jump can NEVER corrupt est_v!
                    let fused_meas = if self.recent_speed_meas.len() == 3 {
                        let mut s = [
                            self.recent_speed_meas[0],
                            self.recent_speed_meas[1],
                            self.recent_speed_meas[2],
                        ];
                        s.sort_by(|a, b| a.total_cmp(b));
                        if (s[2] - s[0]) < 3.5 { Some(s[1]) } else { None }
                    } else {
                        None
                    };

                    if let Some(med) = fused_meas {
                        self.flow_confidence = conf;
                        let cos_b = self.body_slip_rad().cos().max(0.65);
                        let vz_meas = med * cos_b;
                        let vz_err = vz_meas - self.vel_body.z;
                        if self.flow_locks == 0 {
                            self.vel_body.z = vz_meas;
                            self.flow_locks = 1;
                            self.ticks_since_lock = 0;
                        } else if vz_err.abs() < 8.5 || self.ticks_since_lock > 25 {
                            let gain_z = (0.38 * conf).clamp(0.14, 0.50);
                            self.vel_body.z += vz_err.clamp(-12.0, 12.0) * gain_z;
                            self.flow_locks = self.flow_locks.saturating_add(1);
                            self.ticks_since_lock = 0;
                        }
                    }
                } else {
                    self.flow_confidence *= 0.85;
                }
            }

            // Zero-velocity update (ZUPT) against immediate previous frame
            let prev_zupt = &self.history.back().unwrap().luma_sample;
            let img_diff: f32 = prev_zupt
                .iter()
                .zip(luma_sample.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / prev_zupt.len() as f32;
            let imu_quiet = self.linear_accel_body.length() < 0.40 && imu.gyro_body.length() < 0.04;
            if img_diff < 0.004 && imu_quiet {
                self.vel_body *= (-dt * 14.0).exp();
            }
        }

        // --- 4. Online Grip Estimation (Vision Prior + IMU Specific Force) --
        let vis_mu = road.near_surface.friction_coefficient();
        let horiz_g =
            Vec2::new(self.linear_accel_body.x, self.linear_accel_body.z).length() / GRAVITY;
        let mu_rate = (3.0 * dt).min(0.45);
        self.est_mu += (vis_mu - self.est_mu) * mu_rate;
        if horiz_g > self.est_mu {
            self.est_mu += (horiz_g.clamp(0.28, 1.45) - self.est_mu) * 0.30;
        }
        self.est_mu = self.est_mu.clamp(0.28, 1.40);

        self.history.push_back(FrameHistory {
            edges,
            luma_sample,
            dt,
            pitch_rate: imu.gyro_body.x,
            yaw_rate: imu.gyro_body.y,
        });
        while self.history.len() > 20 {
            self.history.pop_front();
        }
        self.initialized = true;
    }

    /// Fuses legitimate onboard CAN-bus wheel-speed encoders (`VehicleSensors`)
    /// with the 6-DOF IMU + Visual Odometry velocity estimate.
    ///
    /// Automatically de-weights wheel encoders during wheelspin (excessive spread
    /// under throttle) or lockup (under braking/handbrake), letting the 6-DOF IMU
    /// and visual odometry carry ground speed cleanly across ice & gravel slides.
    pub fn fuse_wheel_odometry(&mut self, veh: &VehicleSensors, dt: f32) {
        let mut ws = veh.wheel_speeds_mps();
        ws.sort_by(|a, b| a.total_cmp(b));
        let w_min = ws[0];
        let w_med = 0.5 * (ws[1] + ws[2]);
        let w_max = ws[3];
        let spread = w_max - w_min;

        // First-tick clean initialization when wheels are rolling uniformly
        if self.flow_locks == 0 && spread < 2.0 && w_med.abs() > 0.2 {
            self.vel_body.z = w_med;
            self.flow_locks = 1;
            return;
        }

        // Choose the least slip-biased wheel speed estimate for the current pedal state
        let (v_wheel, max_spread, base_gain) = if veh.handbrake {
            // Rear axle locked -> use slower of the two front wheels (still rolling)
            let front_min = veh.wheel_speeds_mps()[0].min(veh.wheel_speeds_mps()[1]);
            (front_min, 12.0, 0.25)
        } else if veh.brake > 0.10 {
            // Under braking, wheels slip slower than chassis -> fastest wheel is closest to truth
            (w_max, 3.0, 0.22)
        } else if veh.throttle > 0.15 {
            // Under throttle, wheels spin faster than chassis -> slowest wheel is closest to truth
            (w_min, 2.2, 0.20)
        } else {
            // Coasting: free-rolling tyres track longitudinal speed very tightly
            (w_med, 2.0, 0.50)
        };

        if spread < max_spread {
            // If all 4 wheels spin together on glare ice under heavy throttle,
            // v_wheel jumps well above IMU-predicted speed -> reject upward wheelspin spikes!
            let err = v_wheel - self.vel_body.z;
            let likely_4wd_wheelspin = veh.throttle > 0.35 && err > 2.2;
            let likely_4wd_lockup = veh.brake > 0.35 && err < -2.2;
            if !likely_4wd_wheelspin && !likely_4wd_lockup {
                let quality = (1.0 - spread / max_spread).clamp(0.15, 1.0);
                let gain = (base_gain * quality * (dt / 0.02).clamp(0.2, 2.0)).clamp(0.02, 0.55);
                self.vel_body.z += err.clamp(-6.0, 6.0) * gain;
                self.flow_confidence = self.flow_confidence.max(0.55 * quality);
            }
        }
    }

    /// Fast 6-DOF IMU + CAN-bus wheel-encoder update (skipping curb-edge pixel
    /// extraction) used during Stage 1 high-throughput RL pre-training so the
    /// policy still receives realistic onboard VIO state rather than oracle velocity.
    pub fn update_imu_and_wheels(
        &mut self,
        imu: &ImuSample,
        veh: &VehicleSensors,
        road: &RoadPerception,
        dt: f32,
    ) {
        let dt = dt.clamp(1e-4, 0.1);
        let g_gyro = (self.g_up_body - imu.gyro_body.cross(self.g_up_body) * dt).normalize_or_zero();
        let a_mag = imu.accel_body.length();
        let dyn_g = (a_mag - GRAVITY).abs();
        let gyro_mag = imu.gyro_body.length();
        let acc_weight = if dyn_g < 0.75 && gyro_mag < 0.20 {
            let quiet = (1.0 - dyn_g / 0.75).clamp(0.0, 1.0);
            if !self.initialized {
                0.5 * quiet
            } else {
                quiet * (0.45 * dt).min(0.08)
            }
        } else {
            0.0
        };
        if acc_weight > 0.0 && a_mag > 2.0 {
            self.g_up_body = g_gyro
                .lerp(imu.accel_body / a_mag, acc_weight)
                .normalize_or_zero();
        } else {
            self.g_up_body = g_gyro;
        }
        if self.g_up_body.length_squared() < 0.5 || self.g_up_body.y < 0.4 {
            self.g_up_body = Vec3::Y;
        }

        self.linear_accel_body = imu.accel_body - self.g_up_body * GRAVITY;
        let coriolis = imu.gyro_body.cross(self.vel_body);
        self.vel_body += (self.linear_accel_body - coriolis) * dt;
        self.vel_body.y *= (-dt * 10.0).exp();

        let quiet_ax = (0.14 * self.est_mu * GRAVITY).clamp(0.35, 1.4);
        let lat_leak = if imu.gyro_body.y.abs() < 0.08 && self.linear_accel_body.x.abs() < quiet_ax {
            0.90
        } else {
            0.16
        };
        self.vel_body.x *= (-dt * lat_leak).exp();
        self.vel_body.x = self.vel_body.x.clamp(-30.0, 30.0);
        self.vel_body.z = self.vel_body.z.clamp(-15.0, 62.0);

        self.fuse_wheel_odometry(veh, dt);

        let vis_mu = road.near_surface.friction_coefficient();
        let horiz_g =
            Vec2::new(self.linear_accel_body.x, self.linear_accel_body.z).length() / GRAVITY;
        let mu_rate = (3.0 * dt).min(0.45);
        self.est_mu += (vis_mu - self.est_mu) * mu_rate;
        if horiz_g > self.est_mu {
            self.est_mu += (horiz_g.clamp(0.28, 1.45) - self.est_mu) * 0.30;
        }
        self.est_mu = self.est_mu.clamp(0.28, 1.40);
        self.initialized = true;
    }
}

/// Detects sub-pixel red<->white curb transition edges along BOTH sides of the
/// visually-tracked road corridor and projects them to continuous ground
/// distance `z` (m) via exact pinhole IPM.
fn extract_curb_edges(frame: &CameraFrame, road: &RoadPerception) -> Vec<CurbEdge> {
    let mut out = Vec::with_capacity(12);
    if !road.valid || road.samples.len() < 3 {
        return out;
    }

    let cfg = &frame.config;
    let w = cfg.width;
    let f = cfg.focal_px();
    let cam_to_level = Quat::from_rotation_x(cfg.pitch_down_rad);
    let cam_h = cfg.nominal_ground_height();

    // Build per-row redness arrays sorted by increasing pixel row `py` (far -> near)
    let mut rows: Vec<(usize, f32, f32, Option<f32>, Option<f32>)> =
        Vec::with_capacity(road.samples.len());
    for s in &road.samples {
        if s.z < 2.5 || s.z > 24.0 {
            continue;
        }
        let py = s.row_py;
        let off_lo = ((f * 0.80) / s.z.max(2.5)).floor().clamp(1.0, 14.0) as usize;
        let off_hi = ((f * 2.50) / s.z.max(2.5)).ceil().clamp(2.0, 24.0) as usize;

        // Require the ENTIRE curb search band [off_lo..off_hi] to lie strictly
        // inside the image frame so screen-border clipping never creates a fake
        // static edge at dz = 0!
        let red_l = if s.left_px > off_hi + 1 {
            let x_lo = s.left_px - off_hi;
            let x_hi = s.left_px - off_lo;
            let mut m = 0.0_f32;
            for px in x_lo..=x_hi {
                let p = frame.pixel(px, py);
                let red = (p[0] as f32 - 0.5 * (p[1] as f32 + p[2] as f32)) / 255.0;
                if red > m { m = red; }
            }
            Some(m)
        } else {
            None
        };

        let red_r = if s.right_px + off_hi + 1 < w {
            let x_lo = s.right_px + off_lo;
            let x_hi = s.right_px + off_hi;
            let mut m = 0.0_f32;
            for px in x_lo..=x_hi {
                let p = frame.pixel(px, py);
                let red = (p[0] as f32 - 0.5 * (p[1] as f32 + p[2] as f32)) / 255.0;
                if red > m { m = red; }
            }
            Some(m)
        } else {
            None
        };

        rows.push((py, s.left_px as f32, s.right_px as f32, red_l, red_r));
    }

    rows.sort_by_key(|r| r.0);
    // Warm ochre gravel stays below redness ~0.27, while crimson red curbs sit at
    // ~0.40..0.72 (even under PBR shadows/ACES) and white curbs at ~0.00.
    const THRESH: f32 = 0.35;

    for pair in rows.windows(2) {
        let (py0, lx0, rx0, rl0, rr0) = pair[0];
        let (py1, lx1, rx1, rl1, rr1) = pair[1];
        if py1 - py0 > 2 {
            continue;
        }

        // Left curb zero-crossing of (redness - THRESH)
        if let (Some(a), Some(b)) = (rl0, rl1) {
            if (a < THRESH && b >= THRESH) || (a >= THRESH && b < THRESH) {
                let frac = ((THRESH - a) / (b - a)).clamp(0.0, 1.0);
                let py_ex = py0 as f32 + 0.5 + frac * (py1 - py0) as f32;
                let px_ex = lx0 + frac * (lx1 - lx0);
                if let Some(g) = pixel_to_ground(px_ex, py_ex, cfg, cam_to_level, cam_h) {
                    if g.y >= 3.0 && g.y <= 15.0 {
                        out.push(CurbEdge {
                            z: g.y,
                            rising: b >= THRESH,
                            is_left: true,
                        });
                    }
                }
            }
        }

        // Right curb zero-crossing of (redness - THRESH)
        if let (Some(a), Some(b)) = (rr0, rr1) {
            if (a < THRESH && b >= THRESH) || (a >= THRESH && b < THRESH) {
                let frac = ((THRESH - a) / (b - a)).clamp(0.0, 1.0);
                let py_ex = py0 as f32 + 0.5 + frac * (py1 - py0) as f32;
                let px_ex = rx0 + frac * (rx1 - rx0);
                if let Some(g) = pixel_to_ground(px_ex, py_ex, cfg, cam_to_level, cam_h) {
                    if g.y >= 3.0 && g.y <= 15.0 {
                        out.push(CurbEdge {
                            z: g.y,
                            rising: b >= THRESH,
                            is_left: false,
                        });
                    }
                }
            }
        }
    }

    out
}

/// Matches sub-pixel curb transition edges between `prev` and `curr` to measure
/// exact forward ground speed `v = dz / window_dt`, compensating for both
/// chassis pitch change (`d_pitch` from `gyro_body.x`) and yaw-rate lever arm
/// (`w_y` from `gyro_body.y`).
#[allow(clippy::too_many_arguments)]
fn match_curb_edges(
    prev: &[CurbEdge],
    curr: &[CurbEdge],
    window_dt: f32,
    d_pitch: f32,
    cam_h: f32,
    yaw_rate: f32,
    half_w: f32,
    require_two: bool,
) -> Option<(f32, f32)> {
    if prev.is_empty() || curr.is_empty() {
        return None;
    }

    let curb_lever = (half_w + 0.6).clamp(7.0, 11.0);
    let mut estimates: Vec<(f32, f32)> = Vec::with_capacity(8); // (v_est, weight)

    for c in curr {
        let mut best: Option<(f32, f32)> = None; // (v_est, dz)
        for p in prev {
            if p.is_left != c.is_left || p.rising != c.rising {
                continue;
            }
            let z_mid = 0.5 * (p.z + c.z);
            // Compensate apparent ground-projection shift from pitch squat/dive
            let dz = (p.z - c.z) + (z_mid * z_mid / cam_h) * d_pitch;
            // Same-polarity curb edges repeat every 12 m, so 0.35..8.5 m is
            // globally unambiguous across 2.5..60 m/s!
            if !(0.35..=8.5).contains(&dz) {
                continue;
            }
            let raw_v = dz / window_dt;
            let v_center = if c.is_left {
                raw_v + curb_lever * yaw_rate
            } else {
                raw_v - curb_lever * yaw_rate
            };
            if !(1.5..=52.0).contains(&v_center) {
                continue;
            }
            if best.map_or(true, |b| dz < b.1) {
                best = Some((v_center, dz));
            }
        }
        if let Some((v_est, _)) = best {
            // Nearer curb edges have much finer sub-pixel distance accuracy!
            let w = 1.0 / (c.z * c.z);
            estimates.push((v_est, w));
        }
    }

    if estimates.is_empty() || (require_two && estimates.len() < 2) {
        return None;
    }

    // Take weighted median across all matched curb edges
    estimates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f32 = estimates.iter().map(|e| e.1).sum();
    let mut acc = 0.0_f32;
    let mut v_med = estimates[estimates.len() / 2].0;
    for &(v, w) in &estimates {
        acc += w;
        if acc >= 0.5 * total_w {
            v_med = v;
            break;
        }
    }

    // Check agreement across multiple edges when available
    let conf = if estimates.len() >= 2 {
        let max_dev = estimates
            .iter()
            .map(|e| (e.0 - v_med).abs())
            .fold(0.0_f32, f32::max);
        let agree = (1.0 - max_dev / 6.0).clamp(0.15, 1.0);
        (0.45 + 0.55 * agree).min(1.0)
    } else {
        0.50
    };

    Some((v_med.clamp(0.0, 52.0), conf))
}

fn sample_zupt_grid(frame: &CameraFrame) -> [f32; 64] {
    let w = frame.config.width;
    let h = frame.config.height;
    let mut out = [0.0_f32; 64];
    let mut k = 0usize;
    for ry in 0..8 {
        let py = (h / 2) + (ry * (h / 2)) / 8;
        for rx in 0..8 {
            let px = (rx * w) / 8 + w / 16;
            let p = frame.pixel(px.min(w - 1), py.min(h - 1));
            out[k] = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0;
            k += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tesla-Style Odometry-Warped Temporal BEV Road Tracker (Strictly Sensor-Only)
// ---------------------------------------------------------------------------

/// Fuses consecutive single-frame CNN road predictions over time by warping the
/// previous 3D road centerline `(x, y, z)` into the new body frame using ONLY
/// onboard 6-DOF IMU gyro rates + VIO/wheel velocity.
///
/// Just like Tesla FSD's ego-motion-warped Spatial RNN / BEV memory, this cuts
/// frame-to-frame jitter dramatically at 30–90 m and carries road geometry
/// smoothly across blind alpine crests and transient shadows without any map access.
#[derive(Clone, Debug, Default)]
pub struct TemporalRoadTracker {
    /// Previously fused 3D road points `(x, y, z)` in body frame.
    prev_pts: Vec<Vec3>,
    prev_width: f32,
    initialized: bool,
}

impl TemporalRoadTracker {
    pub fn new() -> Self {
        Self {
            prev_pts: Vec::new(),
            prev_width: 18.0,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.prev_pts.clear();
        self.prev_width = 18.0;
        self.initialized = false;
    }

    /// Warps the previous road curve forward by `(v_body, gyro_body, dt)` and
    /// fuses it with the fresh CNN measurement `meas`.
    pub fn fuse(
        &mut self,
        meas: &RoadPerception,
        v_body: Vec3,
        gyro_body: Vec3,
        dt: f32,
    ) -> RoadPerception {
        if !meas.valid || meas.samples.len() < 2 {
            return meas.clone();
        }
        if !self.initialized || self.prev_pts.len() < 2 || dt <= 0.0 || dt > 0.25 {
            self.prev_pts = meas
                .samples
                .iter()
                .map(|s| Vec3::new(s.x, s.y, s.z))
                .collect();
            self.prev_width = meas.road_width;
            self.initialized = true;
            return meas.clone();
        }

        // Exact 3D SE(3) ego-motion warp of previous road polyline into current body frame
        let disp = v_body * dt;
        let dq_inv = Quat::from_scaled_axis(gyro_body * dt).inverse();
        let mut warped: Vec<Vec3> = Vec::with_capacity(self.prev_pts.len());
        for &p in &self.prev_pts {
            let pw = dq_inv * (p - disp);
            if pw.z > 0.5 && pw.is_finite() {
                warped.push(pw);
            }
        }
        warped.sort_by(|a, b| a.z.total_cmp(&b.z));

        if warped.len() < 2 {
            self.prev_pts = meas
                .samples
                .iter()
                .map(|s| Vec3::new(s.x, s.y, s.z))
                .collect();
            self.prev_width = meas.road_width;
            return meas.clone();
        }

        let mut out = meas.clone();
        let fused_w = (self.prev_width * 0.72 + meas.road_width * 0.28).clamp(13.0, 22.0);
        self.prev_width = fused_w;
        out.road_width = fused_w;

        // Distance-dependent Kalman-like gain: snappy near the car (5..16 m),
        // silky smooth at 30..90 m, with innovation gating so sudden track resets
        // or rapid re-locks snap cleanly instead of lagging.
        for s in out.samples.iter_mut() {
            s.width = fused_w;
            if let Some((pred_x, pred_y)) = interp_warped_xy(&warped, s.z) {
                let dx = (s.x - pred_x).abs();
                let dy = (s.y - pred_y).abs();
                let base_alpha: f32 = if s.z <= 12.0 {
                    0.60
                } else if s.z <= 32.0 {
                    0.46
                } else if s.z <= 55.0 {
                    0.34
                } else {
                    0.26
                };
                // Scale alpha gently with dt so behavior is consistent at 30..120 Hz
                let dt_scale = (dt / 0.02).clamp(0.45, 1.8);
                let mut alpha = (1.0 - (1.0 - base_alpha).powf(dt_scale)).clamp(0.18, 0.82);
                let gate = 3.2 + 0.09 * s.z;
                if dx > gate || dy > 3.5 {
                    // Large real innovation (e.g. track switch or sudden drift flick) -> trust new frame
                    alpha = alpha.max(0.84);
                }
                s.x = pred_x + alpha * (s.x - pred_x);
                s.y = pred_y + alpha * (s.y - pred_y);
            }
        }

        // Recompute consistent road offset, heading, and geometric curvature from fused polyline
        if let Some(first) = out.samples.first() {
            out.road_center_x = first.x.clamp(-18.0, 18.0);
            out.poly_c0 = out.road_center_x;
        }
        if out.samples.len() >= 3 {
            let a = out.samples[0];
            let b = out.samples[2];
            let dz = (b.z - a.z).max(1.0);
            let h = ((b.x - a.x) / dz).atan().clamp(-1.4, 1.4);
            out.road_heading = 0.55 * h + 0.45 * meas.road_heading;
            out.poly_c1 = out.road_heading.tan().clamp(-2.5, 2.5);
        }
        let n = out.samples.len();
        if n >= 5 {
            let near_k = menger_k_2d(out.samples[0], out.samples[2], out.samples[4]);
            out.near_curvature = (0.65 * near_k + 0.35 * meas.near_curvature).clamp(-0.13, 0.13);
            out.poly_c2 = 0.5 * out.near_curvature;

            let mut peak_k = 0.0_f32;
            let mut peak_d = out.peak_curvature_dist;
            for i in 2..(n - 2) {
                if out.samples[i].z > 68.0 {
                    break;
                }
                let k = menger_k_2d(out.samples[i - 2], out.samples[i], out.samples[i + 2]);
                if k.abs() > peak_k.abs() {
                    peak_k = k;
                    peak_d = out.samples[i].z;
                }
            }
            if peak_k.abs() >= meas.peak_curvature.abs() * 0.7 {
                out.peak_curvature = 0.65 * peak_k + 0.35 * meas.peak_curvature;
                out.peak_curvature_dist = peak_d;
            }
        }

        self.prev_pts = out
            .samples
            .iter()
            .map(|s| Vec3::new(s.x, s.y, s.z))
            .collect();
        out
    }
}

fn interp_warped_xy(pts: &[Vec3], z_q: f32) -> Option<(f32, f32)> {
    if pts.len() < 2 {
        return None;
    }
    if z_q < pts[0].z - 3.0 || z_q > pts[pts.len() - 1].z + 3.0 {
        return None;
    }
    if z_q <= pts[0].z {
        return Some((pts[0].x, pts[0].y));
    }
    for w in pts.windows(2) {
        if z_q >= w[0].z && z_q <= w[1].z {
            let dz = (w[1].z - w[0].z).max(1e-3);
            let t = (z_q - w[0].z) / dz;
            return Some((w[0].x + (w[1].x - w[0].x) * t, w[0].y + (w[1].y - w[0].y) * t));
        }
    }
    let last = pts[pts.len() - 1];
    Some((last.x, last.y))
}

#[inline]
fn menger_k_2d(a: RoadSample, b: RoadSample, c: RoadSample) -> f32 {
    let abx = b.x - a.x;
    let abz = b.z - a.z;
    let bcx = c.x - b.x;
    let bcz = c.z - b.z;
    let acx = c.x - a.x;
    let acz = c.z - a.z;
    let denom = (abx * abx + abz * abz).sqrt()
        * (bcx * bcx + bcz * bcz).sqrt()
        * (acx * acx + acz * acz).sqrt();
    if denom < 1e-2 {
        return 0.0;
    }
    let cross2 = abz * bcx - abx * bcz;
    (2.0 * cross2 / denom).clamp(-0.13, 0.13)
}
