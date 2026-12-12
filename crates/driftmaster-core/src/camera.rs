//! Sensor primitives for the vision + 6-DOF IMU autonomous drift pilot.
//!
//! Nothing in the autonomous controller ever touches [`Track`], [`Vehicle`], or
//! world [`Transform`]. It receives only:
//! - [`CameraFrame`]: RGB pixels from the forward-facing 105 deg hood camera.
//! - [`ImuSample`]: 3-axis specific force + 3-axis angular rate at the CG.
//!
//! This module also includes a fast, engine-free software pinhole renderer
//! ([`render_hood_camera`]) so the full vision + IMU drift pilot can be
//! exercised and benchmarked headlessly across dozens of procedural circuits
//! without opening a window, while the Bevy game feeds real live GPU-rendered
//! pixels from the 3D scene into the exact same [`CameraFrame`] struct.

use glam::{Quat, Vec3};

use crate::env::Rng;
use crate::math::Transform;
use crate::physics::{SurfaceType, Vehicle, GRAVITY};
use crate::track::Track;

/// Fixed physical calibration of the forward-facing hood camera on the chassis.
#[derive(Clone, Copy, Debug)]
pub struct CameraConfig {
    pub width: usize,
    pub height: usize,
    /// Vertical field of view (radians). Matches Bevy's 105 deg hood camera.
    pub fov_y_rad: f32,
    /// Camera mount offset in vehicle body coordinates (`+X` left, `+Y` up, `+Z` forward).
    pub mount_offset: Vec3,
    /// Downward pitch tilt of the optical axis (radians, positive = tilted down toward road).
    pub pitch_down_rad: f32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        // Windshield-top / roof-header self-driving camera mount:
        // mounted at (0.0, 1.06, 0.52) above CG (~1.56 m above road when settled),
        // 82 deg vertical FOV (~113 deg horizontal FOV at 16:9), tilted down 6 deg
        // so the road horizon sits cleanly above center and sees 80-100+ m ahead!
        Self {
            width: 160,
            height: 90,
            fov_y_rad: 82.0_f32.to_radians(),
            mount_offset: Vec3::new(0.0, 1.06, 0.52),
            pitch_down_rad: 6.0_f32.to_radians(),
        }
    }
}

impl CameraConfig {
    /// Focal length in pixels (square pixels).
    #[inline]
    pub fn focal_px(&self) -> f32 {
        0.5 * self.height as f32 / (0.5 * self.fov_y_rad).tan()
    }

    /// Nominal height of the camera lens above the road plane at static ride height (m).
    #[inline]
    pub fn nominal_ground_height(&self) -> f32 {
        // Settled chassis CG is ~0.50 m above road; windshield-top mount adds mount_offset.y (1.06 m).
        0.50 + self.mount_offset.y
    }
}

/// One RGB image frame captured by the vehicle's forward-facing hood camera.
#[derive(Clone, Debug)]
pub struct CameraFrame {
    pub config: CameraConfig,
    /// Row-major RGB8 pixels (`width * height * 3`), top-to-bottom, left-to-right.
    pub rgb: Vec<u8>,
}

impl CameraFrame {
    pub fn new(config: CameraConfig, rgb: Vec<u8>) -> Self {
        debug_assert_eq!(rgb.len(), config.width * config.height * 3);
        Self { config, rgb }
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.config.width + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }
}

/// Raw 6-DOF strapdown IMU reading at the vehicle Center of Gravity (CG).
#[derive(Clone, Copy, Debug, Default)]
pub struct ImuSample {
    /// Specific force in body frame `[Ax, Ay, Az]` (m/s^2), where `+X` is left,
    /// `+Y` is up (reads `+9.81` at rest on level ground), and `+Z` is forward.
    pub accel_body: Vec3,
    /// Angular velocity in body frame `[Gx, Gy, Gz]` (rad/s):
    /// `Gx` pitch rate, `Gy` yaw rate (positive turning left), `Gz` roll rate.
    pub gyro_body: Vec3,
}

/// Samples the vehicle's 6-DOF IMU directly from the physics solver state.
pub fn sample_imu(car: &Vehicle, transform: &Transform) -> ImuSample {
    let inv_rot = transform.rotation.inverse();
    let specific_force_world = car.linear_accel - Vec3::new(0.0, -GRAVITY, 0.0);
    ImuSample {
        accel_body: inv_rot * specific_force_world,
        gyro_body: inv_rot * car.angular_velocity,
    }
}

/// Onboard vehicle CAN-bus / ECU sensor readings available to a real rally
/// driver or autonomous controller (strictly internal vehicle measurements —
/// zero map, GPS, world pose, or track oracle data).
#[derive(Clone, Copy, Debug, Default)]
pub struct VehicleSensors {
    /// Individual wheel angular velocities `[FL, FR, RL, RR]` (rad/s).
    pub wheel_spin: [f32; 4],
    /// Nominal unloaded tyre radius (m) for wheel linear speed conversion.
    pub wheel_radius: f32,
    /// Current steering rack road-wheel angle (rad, positive left).
    pub steering_angle: f32,
    /// Current engine speed (rpm).
    pub engine_rpm: f32,
    /// Current net engine torque output (N·m) estimated from throttle & torque curve.
    pub engine_torque_nm: f32,
    /// Current selected gear (`-1` = R, `0` = N, `1..=6` = forward).
    pub gear: i32,
    /// Current throttle pedal position `[0, 1]`.
    pub throttle: f32,
    /// Current brake pedal position `[0, 1]`.
    pub brake: f32,
    /// Current handbrake lever state.
    pub handbrake: bool,
}

impl VehicleSensors {
    /// Wheel rim linear speeds `[FL, FR, RL, RR]` in m/s.
    #[inline]
    pub fn wheel_speeds_mps(&self) -> [f32; 4] {
        let r = if self.wheel_radius > 0.05 {
            self.wheel_radius
        } else {
            0.33
        };
        [
            self.wheel_spin[0] * r,
            self.wheel_spin[1] * r,
            self.wheel_spin[2] * r,
            self.wheel_spin[3] * r,
        ]
    }
}

/// Samples strictly onboard vehicle CAN-bus / ECU sensors from [`Vehicle`].
pub fn sample_vehicle_sensors(car: &Vehicle) -> VehicleSensors {
    let torque = car.powertrain.engine_torque(car.powertrain.rpm) * car.throttle;
    VehicleSensors {
        wheel_spin: [
            car.wheels[0].spin,
            car.wheels[1].spin,
            car.wheels[2].spin,
            car.wheels[3].spin,
        ],
        wheel_radius: car.wheels[0].radius,
        steering_angle: car.steering_angle,
        engine_rpm: car.powertrain.rpm,
        engine_torque_nm: torque,
        gear: car.powertrain.gear,
        throttle: car.throttle,
        brake: car.brake,
        handbrake: car.handbrake,
    }
}

/// Intersects a 3D camera ray with the actual 3D track + mountain terrain
/// heightfield, handling downward rays, steep uphill climbs (up to ~18% grade),
/// crests, and surrounding mountain ridges. Returns `Some(t)` on hit or `None`
/// for open sky.
#[inline]
fn raycast_terrain(
    track: &Track,
    origin: Vec3,
    dir: Vec3,
    ground_under_cam: f32,
) -> Option<f32> {
    if dir.y >= 0.18 {
        return None;
    }

    if dir.y <= -0.03 {
        // Fast analytical initial guess + 2 heightfield refinements for downward rays.
        let mut t = ((ground_under_cam - origin.y) / dir.y).clamp(0.5, 220.0);
        for _ in 0..2 {
            let hit = origin + dir * t;
            let gy = track.fast_road_or_valley_height(hit.x, hit.z);
            let err = hit.y - gy;
            t = (t - err / dir.y).clamp(0.5, 240.0);
        }
        return Some(t);
    }

    // Near-horizon & uphill rays: march outward through geometric distances so
    // steep uphill roads (up to 15% grade) ahead of the car are hit accurately
    // instead of being clipped as sky!
    const STEPS: [f32; 5] = [8.0, 18.0, 34.0, 60.0, 100.0];
    let mut prev_t = 1.0_f32;
    for &t in &STEPS {
        let p = origin + dir * t;
        let gy = track.fast_road_or_valley_height(p.x, p.z);
        if p.y <= gy {
            let mut lo = prev_t;
            let mut hi = t;
            for _ in 0..2 {
                let mid = 0.5 * (lo + hi);
                let mp = origin + dir * mid;
                if mp.y <= track.fast_road_or_valley_height(mp.x, mp.z) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return Some(0.5 * (lo + hi));
        }
        prev_t = t;
    }
    None
}

/// Fast, engine-free software pinhole renderer for headless testing & evaluation.
///
/// Renders the road ribbon, white roadside edge lines, dashed centreline,
/// alternating red/white curbs, biome terrain, and sky gradient matching
/// `src/render.rs`, so the same [`DriftPilot`] can be tested headlessly across
/// arbitrary tracks and run identically on live Bevy GPU frames.
pub fn render_hood_camera(
    track: &Track,
    transform: &Transform,
    config: &CameraConfig,
) -> CameraFrame {
    let w = config.width;
    let h = config.height;
    let mut rgb = vec![0u8; w * h * 3];

    let f = config.focal_px();
    let cx = 0.5 * w as f32;
    let cy = 0.5 * h as f32;

    let cam_world_pos = transform.transform_point(config.mount_offset);
    // In body frame: +X left, +Y up, +Z forward. Pitching nose-down rotates +Z toward -Y,
    // which is a positive rotation around +X (right-hand rule: +Y -> +Z is -X, +Z -> -Y is +X).
    let cam_world_rot = transform.rotation * Quat::from_rotation_x(config.pitch_down_rad);

    // Precompute local road elevation reference under camera to speed up ray-ground solve
    let ground_under_cam = track.height(cam_world_pos.x, cam_world_pos.z);

    for py in 0..h {
        // Ray Y in camera frame: top of image (py = 0) is +Y, bottom (py = h-1) is -Y
        let ry_cam = (cy - (py as f32 + 0.5)) / f;
        for px in 0..w {
            // Left of image (px = 0) is +X (car left), right (px = w-1) is -X (car right)
            let rx_cam = (cx - (px as f32 + 0.5)) / f;
            let dir = (cam_world_rot * Vec3::new(rx_cam, ry_cam, 1.0)).normalize();

            let color = if let Some(t) = raycast_terrain(track, cam_world_pos, dir, ground_under_cam)
            {
                let hit = cam_world_pos + dir * t;
                let fog = ((t - 120.0) / 360.0).clamp(0.0, 0.85);
                let mut col = shade_world_point(track, hit.x, hit.z, t);

                // Subtle distance haze matching Bevy's alpine fog
                col[0] = col[0] * (1.0 - fog) + 0.66 * fog;
                col[1] = col[1] * (1.0 - fog) + 0.79 * fog;
                col[2] = col[2] * (1.0 - fog) + 0.92 * fog;
                col
            } else {
                // Sky gradient (horizon mist -> alpine blue zenith)
                let elev = (dir.y.max(0.0) * 2.4).clamp(0.0, 1.0);
                let r = 0.76 * (1.0 - elev) + 0.24 * elev;
                let g = 0.86 * (1.0 - elev) + 0.50 * elev;
                let b = 0.96 * (1.0 - elev) + 0.84 * elev;
                [r, g, b]
            };

            let i = (py * w + px) * 3;
            rgb[i] = (color[0].clamp(0.0, 1.0) * 255.0) as u8;
            rgb[i + 1] = (color[1].clamp(0.0, 1.0) * 255.0) as u8;
            rgb[i + 2] = (color[2].clamp(0.0, 1.0) * 255.0) as u8;
        }
    }

    CameraFrame {
        config: *config,
        rgb,
    }
}

#[inline]
fn fast_grain(x: f32, z: f32) -> f32 {
    let xi = (x * 2.5).floor() as i32;
    let zi = (z * 2.5).floor() as i32;
    let mut h = (xi.wrapping_mul(374_761_393) ^ zi.wrapping_mul(668_265_263)) as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let n = ((h ^ (h >> 16)) & 0xFF) as f32 / 255.0;
    // Second larger-scale wave so optical flow has rich multi-scale texture
    let macro_n = ((x * 0.45).sin() * (z * 0.45).cos()) * 0.08;
    0.88 + 0.22 * n + macro_n
}

fn shade_world_point(track: &Track, x: f32, z: f32, dist_cam: f32) -> [f32; 3] {
    let p = track.locate(x, z);
    let half_w = p.width * 0.5;
    let abs_lat = p.lateral.abs();
    let grain = if dist_cam < 85.0 { fast_grain(x, z) } else { 1.0 };

    if abs_lat <= half_w {
        // On road surface
        let u = (p.lateral / p.width) + 0.5; // 0..1 across width
        let base = match p.surface {
            SurfaceType::Asphalt => [0.22, 0.23, 0.25],
            SurfaceType::Gravel => [0.58, 0.43, 0.27],
            SurfaceType::SnowIce => [0.88, 0.94, 0.99],
        };

        // Crisp white edge lines & dashed yellow/white centerline matching src/render.rs
        let is_edge_line = (u > 0.025 && u < 0.060) || (u > 0.940 && u < 0.975);
        let is_center_dash = (u - 0.5).abs() < 0.012 && (p.s % 10.0) < 4.5;

        if is_edge_line {
            [0.94, 0.95, 0.94]
        } else if is_center_dash {
            [0.86, 0.82, 0.68]
        } else {
            // Subtle wheel-track ruts
            let rut = (-((u - 0.32) / 0.08).powi(2)).exp() + (-((u - 0.68) / 0.08).powi(2)).exp();
            let s = grain * (1.0 - 0.12 * rut);
            [base[0] * s, base[1] * s, base[2] * s]
        }
    } else if abs_lat <= half_w + 1.25 {
        // Alternating red / white rumble curbs (every ~6m along arc length)
        let stripe = ((p.s / 6.0).floor() as i32).rem_euclid(2) == 0;
        if stripe {
            [0.88, 0.14, 0.12]
        } else {
            [0.94, 0.95, 0.95]
        }
    } else if abs_lat <= half_w + 5.4 {
        // Outer grassy-earth verge / plowed dark slush-and-timber snowbank shoulder
        let sh = match p.surface {
            SurfaceType::Asphalt => [0.24, 0.33, 0.18],
            SurfaceType::Gravel => [0.28, 0.31, 0.18],
            SurfaceType::SnowIce => [0.40, 0.47, 0.54],
        };
        [sh[0] * grain, sh[1] * grain, sh[2] * grain]
    } else {
        // Biome terrain outside track
        let terr = match p.surface {
            SurfaceType::Asphalt => [0.20, 0.38, 0.16],
            SurfaceType::Gravel => [0.26, 0.34, 0.18],
            SurfaceType::SnowIce => [0.46, 0.53, 0.60],
        };
        [terr[0] * grain, terr[1] * grain, terr[2] * grain]
    }
}

/// Domain-randomized software pinhole renderer for `RoadVisionNet` training.
///
/// Covers the full visual span between the canonical software renderer and
/// Bevy's live PBR scene: alpine daylight haze, rolling snow-capped horizon
/// mountain ridges, dark roadside pine silhouettes, muted-to-vibrant curbs,
/// faint-to-crisp lane markings, directional sun gradients, and realistic PBR
/// tonal variations across Asphalt, Gravel, and Snow/Ice.
pub fn render_hood_camera_randomized(
    track: &Track,
    transform: &Transform,
    config: &CameraConfig,
    rng: &mut Rng,
) -> CameraFrame {
    let w = config.width;
    let h = config.height;
    let mut rgb = vec![0u8; w * h * 3];

    let f = config.focal_px();
    let cx = 0.5 * w as f32;
    let cy = 0.5 * h as f32;

    let cam_world_pos = transform.transform_point(config.mount_offset);
    let cam_world_rot = transform.rotation * Quat::from_rotation_x(config.pitch_down_rad);
    let ground_under_cam = track.height(cam_world_pos.x, cam_world_pos.z);

    // Sample per-frame Bevy-matching visual domain parameters
    let hazy = rng.range(0.0, 1.0); // 0 = crisp blue sky, 1 = Bevy pale alpine haze
    let fog_start = rng.range(75.0, 175.0);
    let fog_span = rng.range(240.0, 460.0);
    let fog_col = [
        rng.range(0.58, 0.74),
        rng.range(0.66, 0.80),
        rng.range(0.74, 0.90),
    ];

    // Horizon alpine mountain ridge profile (wave harmonics in world azimuth)
    let has_hills = rng.unit() < 0.85;
    let hill_amp1 = if has_hills { rng.range(0.03, 0.11) } else { 0.0 };
    let hill_amp2 = if has_hills { rng.range(0.015, 0.06) } else { 0.0 };
    let hill_ph1 = rng.range(0.0, std::f32::consts::TAU);
    let hill_ph2 = rng.range(0.0, std::f32::consts::TAU);
    let hill_snow_line = rng.range(0.045, 0.11);

    // Road & marking appearance randomization (covers faint Bevy lines -> crisp painted lines)
    let edge_line_alpha = rng.range(0.08, 0.98);
    let center_dash_alpha = rng.range(0.06, 0.92);
    let curb_sat = rng.range(0.45, 1.0);
    let curb_bright = rng.range(0.55, 1.02);

    // Surface albedo jitter covering both PBR sunlit/overcast and canonical software colors
    let asphalt_v = rng.range(0.16, 0.30);
    let asphalt_col = [asphalt_v * 0.95, asphalt_v, asphalt_v * 1.08];
    let gravel_s = rng.range(0.68, 1.12);
    let gravel_col = [
        (0.54 * gravel_s).clamp(0.28, 0.68),
        (0.41 * gravel_s).clamp(0.24, 0.52),
        (0.27 * gravel_s).clamp(0.16, 0.36),
    ];
    let snow_s = rng.range(0.62, 1.04);
    let snow_col = [
        (0.84 * snow_s).clamp(0.46, 0.94),
        (0.90 * snow_s).clamp(0.50, 0.98),
        (0.96 * snow_s).clamp(0.54, 1.00),
    ];

    let grass_s = rng.range(0.65, 1.15);
    let grass_desat = rng.range(0.0, 0.45);
    let grass_base = [
        (0.20 * grass_s * (1.0 - grass_desat) + 0.25 * grass_desat).clamp(0.10, 0.38),
        (0.37 * grass_s * (1.0 - grass_desat) + 0.28 * grass_desat).clamp(0.15, 0.48),
        (0.16 * grass_s * (1.0 - grass_desat) + 0.22 * grass_desat).clamp(0.10, 0.32),
    ];

    // Directional sun shading gradient across horizontal image
    let sun_grad = rng.range(-0.10, 0.10);

    // Roadside pine-tree silhouette blobs along the horizon
    let n_trees = if rng.unit() < 0.80 {
        (rng.unit() * 14.0) as usize
    } else {
        0
    };
    let mut trees = [(0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32); 14];
    for t in trees.iter_mut().take(n_trees) {
        let tx = rng.range(0.0, w as f32);
        let tw = rng.range(2.0, 7.5);
        let th = rng.range(0.025, 0.11); // angular height above horizon
        let dark = rng.range(0.08, 0.19);
        *t = (tx, tw, th, dark);
    }

    for py in 0..h {
        let ry_cam = (cy - (py as f32 + 0.5)) / f;
        for px in 0..w {
            let rx_cam = (cx - (px as f32 + 0.5)) / f;
            let dir = (cam_world_rot * Vec3::new(rx_cam, ry_cam, 1.0)).normalize();
            let sun_mul = 1.0 + sun_grad * ((px as f32 / w as f32) - 0.5) * 2.0;

            let mut color =
                if let Some(t) = raycast_terrain(track, cam_world_pos, dir, ground_under_cam) {
                    let hit = cam_world_pos + dir * t;
                    let p = track.locate(hit.x, hit.z);
                    let half_w = p.width * 0.5;
                    let abs_lat = p.lateral.abs();
                    let grain = if t < 85.0 { fast_grain(hit.x, hit.z) } else { 1.0 };

                    let mut col = if abs_lat <= half_w {
                        let u = (p.lateral / p.width) + 0.5;
                        let base = match p.surface {
                            SurfaceType::Asphalt => asphalt_col,
                            SurfaceType::Gravel => gravel_col,
                            SurfaceType::SnowIce => snow_col,
                        };
                        let rut = (-((u - 0.32) / 0.08).powi(2)).exp()
                            + (-((u - 0.68) / 0.08).powi(2)).exp();
                        let s = grain * (1.0 - 0.11 * rut);
                        let mut c = [base[0] * s, base[1] * s, base[2] * s];

                        let is_edge_line = (u > 0.025 && u < 0.058) || (u > 0.942 && u < 0.975);
                        let is_center_dash = (u - 0.5).abs() < 0.011 && (p.s % 10.0) < 4.5;
                        if is_edge_line {
                            let line_col = [0.92, 0.93, 0.92];
                            c[0] = c[0] * (1.0 - edge_line_alpha) + line_col[0] * edge_line_alpha;
                            c[1] = c[1] * (1.0 - edge_line_alpha) + line_col[1] * edge_line_alpha;
                            c[2] = c[2] * (1.0 - edge_line_alpha) + line_col[2] * edge_line_alpha;
                        } else if is_center_dash {
                            let dash_col = [0.86, 0.80, 0.62];
                            c[0] =
                                c[0] * (1.0 - center_dash_alpha) + dash_col[0] * center_dash_alpha;
                            c[1] =
                                c[1] * (1.0 - center_dash_alpha) + dash_col[1] * center_dash_alpha;
                            c[2] =
                                c[2] * (1.0 - center_dash_alpha) + dash_col[2] * center_dash_alpha;
                        }
                        c
                    } else if abs_lat <= half_w + 1.25 {
                        let stripe = ((p.s / 6.0).floor() as i32).rem_euclid(2) == 0;
                        if stripe {
                            let r = (0.88 * curb_sat + 0.50 * (1.0 - curb_sat)) * curb_bright;
                            let g = (0.14 * curb_sat + 0.36 * (1.0 - curb_sat)) * curb_bright;
                            let b = (0.12 * curb_sat + 0.35 * (1.0 - curb_sat)) * curb_bright;
                            [r, g, b]
                        } else {
                            [0.92 * curb_bright, 0.93 * curb_bright, 0.94 * curb_bright]
                        }
                    } else if abs_lat <= half_w + 5.4 {
                        let sh = match p.surface {
                            SurfaceType::Asphalt => [
                                grass_base[0] * 1.1,
                                grass_base[1] * 0.92,
                                grass_base[2] * 1.05,
                            ],
                            SurfaceType::Gravel => [
                                grass_base[0] * 1.28,
                                grass_base[1] * 0.88,
                                grass_base[2] * 1.05,
                            ],
                            SurfaceType::SnowIce => [
                                0.40 * snow_s + 0.08,
                                0.47 * snow_s + 0.08,
                                0.54 * snow_s + 0.08,
                            ],
                        };
                        [sh[0] * grain, sh[1] * grain, sh[2] * grain]
                    } else {
                        let terr = match p.surface {
                            SurfaceType::Asphalt => grass_base,
                            SurfaceType::Gravel => [
                                grass_base[0] * 1.25,
                                grass_base[1] * 0.95,
                                grass_base[2] * 1.08,
                            ],
                            SurfaceType::SnowIce => [
                                0.46 * snow_s + 0.08,
                                0.53 * snow_s + 0.08,
                                0.60 * snow_s + 0.08,
                            ],
                        };
                        [terr[0] * grain, terr[1] * grain, terr[2] * grain]
                    };

                    let fog = ((t - fog_start) / fog_span).clamp(0.0, 0.85);
                    col[0] = col[0] * (1.0 - fog) + fog_col[0] * fog;
                    col[1] = col[1] * (1.0 - fog) + fog_col[1] * fog;
                    col[2] = col[2] * (1.0 - fog) + fog_col[2] * fog;
                    col
                } else {
                    // Sky + distant alpine mountain ridge + horizon pine silhouettes
                    let az = dir.x.atan2(dir.z);
                    let ridge_y = hill_amp1 * (az * 2.3 + hill_ph1).sin().max(0.0)
                        + hill_amp2 * (az * 5.7 + hill_ph2).cos().abs();

                    let mut col = if dir.y < ridge_y {
                        // Distant alpine hill / snow-capped ridge
                        let frac = (dir.y.max(0.0) / ridge_y.max(0.01)).clamp(0.0, 1.0);
                        let snow_cap = ((dir.y - hill_snow_line) / 0.03).clamp(0.0, 1.0);
                        let base_hill = [
                            0.26 * (1.0 - frac) + 0.42 * frac,
                            0.34 * (1.0 - frac) + 0.46 * frac,
                            0.32 * (1.0 - frac) + 0.50 * frac,
                        ];
                        let hill = [
                            base_hill[0] * (1.0 - snow_cap) + 0.80 * snow_cap,
                            base_hill[1] * (1.0 - snow_cap) + 0.84 * snow_cap,
                            base_hill[2] * (1.0 - snow_cap) + 0.88 * snow_cap,
                        ];
                        let hf = 0.45 + 0.25 * hazy;
                        [
                            hill[0] * (1.0 - hf) + fog_col[0] * hf,
                            hill[1] * (1.0 - hf) + fog_col[1] * hf,
                            hill[2] * (1.0 - hf) + fog_col[2] * hf,
                        ]
                    } else {
                        let elev = (dir.y.max(0.0) * 2.4).clamp(0.0, 1.0);
                        let blue_sky = [
                            0.76 * (1.0 - elev) + 0.24 * elev,
                            0.86 * (1.0 - elev) + 0.50 * elev,
                            0.96 * (1.0 - elev) + 0.84 * elev,
                        ];
                        let pale_sky = [
                            0.72 * (1.0 - elev) + 0.56 * elev,
                            0.77 * (1.0 - elev) + 0.64 * elev,
                            0.82 * (1.0 - elev) + 0.74 * elev,
                        ];
                        [
                            blue_sky[0] * (1.0 - hazy) + pale_sky[0] * hazy,
                            blue_sky[1] * (1.0 - hazy) + pale_sky[1] * hazy,
                            blue_sky[2] * (1.0 - hazy) + pale_sky[2] * hazy,
                        ]
                    };

                    // Overlay distant dark pine tree silhouettes near the horizon
                    for &(tx, tw, th, dark) in trees.iter().take(n_trees) {
                        if dir.y < th {
                            let cone_w = tw * (1.0 - (dir.y.max(0.0) / th).clamp(0.0, 1.0) * 0.85);
                            if (px as f32 - tx).abs() <= cone_w {
                                col = [dark * 0.75, dark * 1.15, dark * 0.72];
                                break;
                            }
                        }
                    }
                    col
                };

            color[0] *= sun_mul;
            color[1] *= sun_mul;
            color[2] *= sun_mul;

            let i = (py * w + px) * 3;
            rgb[i] = (color[0].clamp(0.0, 1.0) * 255.0) as u8;
            rgb[i + 1] = (color[1].clamp(0.0, 1.0) * 255.0) as u8;
            rgb[i + 2] = (color[2].clamp(0.0, 1.0) * 255.0) as u8;
        }
    }

    CameraFrame {
        config: *config,
        rgb,
    }
}
