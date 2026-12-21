//! WebAssembly bridge for DriftMaster.
//!
//! Compiles the exact same `driftmaster-core` 300 Hz physics solver, 1:8 Traxxas
//! Summit & 1:1 WRC Rallycross presets, live `VehicleSetup` editor, and scaled
//! procedural alpine circuits to `wasm32-unknown-unknown` with a zero-copy flat
//! typed-array ABI (no external `wasm-bindgen` CLI required).

use std::sync::{Mutex, OnceLock};

use driftmaster_core::camera::{
    render_hood_camera, sample_imu, sample_vehicle_sensors, CameraConfig,
};
use driftmaster_core::drift_pilot::DriftPilot;
use driftmaster_core::env::CONTROL_DT;
use driftmaster_core::physics::{
    self, apply_steer_input, ImuSensorData, SurfaceType, Vehicle, VehiclePreset, VehicleSetup,
    GRAVITY, MAX_SUBSTEPS, PHYSICS_DT,
};
use driftmaster_core::track::{TerrainArchetype, Track};
use driftmaster_core::Transform;
use glam::Vec3;

pub const STATE_LEN: usize = 148;
pub const SETUP_LEN: usize = 10;

struct MeshBuffers {
    pos: Vec<f32>,
    norm: Vec<f32>,
    col: Vec<f32>,
    uv: Vec<f32>,
    idx: Vec<u32>,
}

impl MeshBuffers {
    fn new() -> Self {
        Self {
            pos: Vec::new(),
            norm: Vec::new(),
            col: Vec::new(),
            uv: Vec::new(),
            idx: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.pos.clear();
        self.norm.clear();
        self.col.clear();
        self.uv.clear();
        self.idx.clear();
    }
}

struct WasmSim {
    preset: VehiclePreset,
    track_seed: u64,
    track: Track,
    car: Vehicle,
    setup: VehicleSetup,
    transform: Transform,
    imu: ImuSensorData,

    throttle_target: f32,
    brake_target: f32,
    steer_input: f32,
    handbrake: bool,

    // Autonomous Camera + 6-DOF IMU + CAN Neural Drift Pilot (`[P]`)
    pilot: DriftPilot,
    autopilot_enabled: bool,
    pilot_accum: f32,
    pilot_frames: u32,
    cam_cfg: CameraConfig,
    cam_rgb: Vec<u8>,
    fsd_road_buf: Vec<f32>,

    state_buf: [f32; STATE_LEN],
    setup_buf: [f32; SETUP_LEN],

    road: MeshBuffers,
    curb: MeshBuffers,
    terrain: MeshBuffers,
}

impl WasmSim {
    fn new(preset: VehiclePreset, track_seed: u64) -> Self {
        let track = build_track(track_seed, preset.track_scale());
        let car = Vehicle::for_preset(preset);
        let setup = VehicleSetup::default_for(preset);
        let transform = spawn_transform(&track, &car);
        let cam_cfg = CameraConfig::default();
        let cam_rgb = vec![0u8; cam_cfg.width * cam_cfg.height * 3];
        let mut sim = Self {
            preset,
            track_seed,
            track,
            car,
            setup,
            transform,
            imu: ImuSensorData::default(),
            throttle_target: 0.0,
            brake_target: 0.0,
            steer_input: 0.0,
            handbrake: false,
            pilot: DriftPilot::new(),
            autopilot_enabled: false,
            pilot_accum: 0.0,
            pilot_frames: 0,
            cam_cfg,
            cam_rgb,
            fsd_road_buf: Vec::with_capacity(64 * 5),
            state_buf: [0.0; STATE_LEN],
            setup_buf: [0.0; SETUP_LEN],
            road: MeshBuffers::new(),
            curb: MeshBuffers::new(),
            terrain: MeshBuffers::new(),
        };
        sim.rebuild_track_meshes();
        sim.sync_setup_buf();
        sim.sync_state_buf();
        sim
    }

    fn set_vehicle(&mut self, preset: VehiclePreset) {
        self.preset = preset;
        if preset != VehiclePreset::RallycrossFullScale {
            self.autopilot_enabled = false;
        }
        self.car = Vehicle::for_preset(preset);
        self.setup = VehicleSetup::default_for(preset);
        self.track = build_track(self.track_seed, preset.track_scale());
        self.transform = spawn_transform(&self.track, &self.car);
        self.pilot.reset();
        self.pilot_accum = 0.0;
        self.pilot_frames = 0;
        self.fsd_road_buf.clear();
        self.rebuild_track_meshes();
        self.sync_setup_buf();
        self.sync_state_buf();
    }

    fn set_track(&mut self, seed: u64) {
        self.track_seed = seed;
        self.track = build_track(seed, self.preset.track_scale());
        self.transform = spawn_transform(&self.track, &self.car);
        self.car.reset();
        self.pilot.reset();
        self.pilot_accum = 0.0;
        self.pilot_frames = 0;
        self.fsd_road_buf.clear();
        self.rebuild_track_meshes();
        self.sync_state_buf();
    }

    fn reset(&mut self) {
        self.transform = spawn_transform(&self.track, &self.car);
        self.car.reset();
        self.pilot.reset();
        self.pilot_accum = 0.0;
        self.pilot_frames = 0;
        self.fsd_road_buf.clear();
        self.sync_state_buf();
    }

    /// Toggles the sensor-only Neural Drift Pilot. Returns `true` if the simulator
    /// auto-switched from 1:8 Traxxas Summit to 1:1 WRC Rallycross (matching the
    /// trained neural network weights) so JS knows to rebuild the track & vehicle meshes.
    fn set_autopilot(&mut self, enabled: bool) -> bool {
        let mut rebuilt = false;
        if enabled && self.preset != VehiclePreset::RallycrossFullScale {
            self.set_vehicle(VehiclePreset::RallycrossFullScale);
            rebuilt = true;
        }
        self.autopilot_enabled = enabled;
        self.pilot.reset();
        self.pilot_accum = CONTROL_DT; // run inference immediately on the next step
        self.pilot_frames = 0;
        if !enabled {
            self.fsd_road_buf.clear();
        }
        self.sync_state_buf();
        rebuilt
    }

    fn apply_setup(&mut self, setup: VehicleSetup) {
        self.setup = setup;
        self.car.apply_setup(&setup);
        self.sync_setup_buf();
        self.sync_state_buf();
    }

    fn step_frame(&mut self, raw_dt: f32) {
        let dt = raw_dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        if self.autopilot_enabled {
            // Run the exact sensor-only RoadVisionNet + VIO + NeuralPolicy at 50 Hz
            // (capped to 1 inference tick per rendered frame so 60 FPS stays silky smooth).
            self.pilot_accum += dt;
            if self.pilot_accum >= CONTROL_DT {
                let tick_dt = self.pilot_accum.min(0.05);
                self.pilot_accum = (self.pilot_accum - CONTROL_DT).min(CONTROL_DT);

                let frame = render_hood_camera(&self.track, &self.transform, &self.cam_cfg);
                if self.cam_rgb.len() == frame.rgb.len() {
                    self.cam_rgb.copy_from_slice(&frame.rgb);
                }
                let imu_sample = sample_imu(&self.car, &self.transform);
                let veh_sensors = sample_vehicle_sensors(&self.car);
                let action = self.pilot.step(&frame, &imu_sample, &veh_sensors, tick_dt);
                self.pilot_frames = self.pilot_frames.wrapping_add(1);

                // Sync predicted 3D road corridor samples `[z, x, y, width, surface_id]`
                self.fsd_road_buf.clear();
                let road = self.pilot.last_road();
                if road.valid {
                    for s in &road.samples {
                        self.fsd_road_buf.extend_from_slice(&[
                            s.z,
                            s.x,
                            s.y,
                            s.width,
                            surface_to_id(s.surface) as f32,
                        ]);
                    }
                }

                // Feed raw neural network output straight into the shared steering rack & pedals
                self.steer_input = action.steer;
                self.car.throttle = action.throttle.clamp(0.0, 1.0);
                self.car.brake = action.brake.clamp(0.0, 1.0);
                self.car.handbrake = action.handbrake;
            }
            apply_steer_input(&mut self.car, self.steer_input, dt);
        } else {
            // Same smooth pedal & rate-limited steering rack as native `src/main.rs`
            apply_steer_input(&mut self.car, self.steer_input, dt);

            let thr_rate = if self.throttle_target > self.car.throttle {
                9.0
            } else {
                14.0
            };
            self.car.throttle +=
                (self.throttle_target - self.car.throttle).clamp(-thr_rate * dt, thr_rate * dt);

            let brk_rate = if self.brake_target > self.car.brake {
                8.5
            } else {
                15.0
            };
            self.car.brake +=
                (self.brake_target - self.car.brake).clamp(-brk_rate * dt, brk_rate * dt);
            self.car.handbrake = self.handbrake;
        }

        self.car.accumulator =
            (self.car.accumulator + dt).min(PHYSICS_DT * MAX_SUBSTEPS as f32);
        while self.car.accumulator >= PHYSICS_DT {
            self.car.accumulator -= PHYSICS_DT;
            physics::step(&mut self.car, &mut self.transform, &self.track, PHYSICS_DT);
        }

        // Update 6-DOF IMU telemetry (mirrors `src/sim.rs::imu_sensor_system`)
        let rot = self.transform.rotation;
        let inv_rot = rot.inverse();
        let specific_world = self.car.linear_accel - Vec3::new(0.0, -GRAVITY, 0.0);
        let accel_body = inv_rot * specific_world;
        let gyro_body = inv_rot * self.car.angular_velocity;
        let v_body = inv_rot * self.car.velocity;
        let speed = self.car.velocity.length();
        let body_slip_deg = if speed > 0.8 {
            (-v_body.x).atan2(v_body.z).to_degrees()
        } else {
            0.0
        };

        self.imu.accel_body = accel_body;
        self.imu.gyro_body = gyro_body;
        self.imu.lateral_g = accel_body.x / GRAVITY;
        self.imu.longitudinal_g = accel_body.z / GRAVITY;
        self.imu.speed_kmh = speed * 3.6;
        self.imu.gear = self.car.powertrain.gear_label();
        self.imu.engine_rpm = self.car.powertrain.rpm;
        self.imu.boost_bar = self.car.powertrain.boost_bar;
        self.imu.preset = self.car.preset;
        self.imu.t_lock = self.car.powertrain.t_lock;
        self.imu.steering_deg = self.car.steering_angle.to_degrees();
        self.imu.body_slip_deg = body_slip_deg;
        self.imu.throttle = self.car.throttle;
        self.imu.brake = self.car.brake;
        self.imu.current_surface = self
            .track
            .surface(self.transform.translation.x, self.transform.translation.z);

        self.sync_state_buf();
    }

    fn sync_setup_buf(&mut self) {
        let s = &self.setup;
        self.setup_buf = [
            s.cg_height_offset_m,
            s.weight_front_pct,
            s.roll_center_pct,
            s.ride_height_offset_m,
            s.spring_scale,
            s.arb_scale,
            s.front_power_pct,
            s.power_scale,
            s.tire_grip_mul,
            s.brake_bias_pct,
        ];
    }

    fn sync_state_buf(&mut self) {
        let b = &mut self.state_buf;
        let p = self.transform.translation;
        let q = self.transform.rotation;
        b[0] = p.x;
        b[1] = p.y;
        b[2] = p.z;
        b[3] = q.x;
        b[4] = q.y;
        b[5] = q.z;
        b[6] = q.w;

        b[7] = self.imu.speed_kmh;
        b[8] = self.car.powertrain.gear as f32;
        b[9] = self.car.powertrain.rpm;
        b[10] = self.car.powertrain.boost_bar;
        b[11] = self.imu.body_slip_deg;
        b[12] = surface_to_id(self.imu.current_surface) as f32;
        b[13] = self.imu.lateral_g;
        b[14] = self.imu.longitudinal_g;
        b[15] = self.imu.accel_body.x;
        b[16] = self.imu.accel_body.y;
        b[17] = self.imu.accel_body.z;
        b[18] = self.imu.gyro_body.x;
        b[19] = self.imu.gyro_body.y;
        b[20] = self.imu.gyro_body.z;
        b[21] = self.car.steering_angle.to_degrees();
        b[22] = self.car.throttle;
        b[23] = self.car.brake;
        b[24] = if self.car.powertrain.is_electric { 1.0 } else { 0.0 };
        b[25] = if self.car.powertrain.t_lock { 1.0 } else { 0.0 };
        b[26] = if self.car.powertrain.lock_low_gear { 1.0 } else { 0.0 };
        b[27] = self.car.static_cg_height_m();
        b[28] = self.car.static_ground_clearance_m();
        b[29] = self.track.scale();
        b[30] = self.track.length();
        let (lo_y, hi_y) = self.track.elevation_span();
        b[31] = hi_y - lo_y;

        let (cb, cu, cl) = self.car.chase_camera_offsets();
        b[32] = cb;
        b[33] = cu;
        b[34] = cl;
        let (hm, hp) = self.car.camera_mount();
        b[35] = hm.x;
        b[36] = hm.y;
        b[37] = hm.z;
        b[38] = hp;

        let ext = self.car.chassis_half_extents;
        b[39] = ext.x;
        b[40] = ext.y;
        b[41] = ext.z;
        b[42] = self.car.wheelbase;
        b[43] = self.car.track_width;

        let start_pt = self.track.at_s(0.0);
        let start_yaw = start_pt.tangent.x.atan2(start_pt.tangent.y);
        b[44] = start_pt.pos.x;
        b[45] = self.track.height(start_pt.pos.x, start_pt.pos.z);
        b[46] = start_pt.pos.z;
        b[47] = start_yaw;
        b[48] = start_pt.width;
        b[49] = archetype_to_id(self.track.topology().archetype) as f32;

        for wi in 0..4usize {
            let w = &self.car.wheels[wi];
            let base = 50 + wi * 19;
            b[base] = w.local_mount.x;
            b[base + 1] = w.local_mount.y;
            b[base + 2] = w.local_mount.z;
            b[base + 3] = w.rest_length;
            b[base + 4] = w.compression;
            b[base + 5] = w.radius;
            b[base + 6] = w.steer;
            b[base + 7] = w.angular_rotation;
            b[base + 8] = w.camber;
            b[base + 9] = w.load;
            b[base + 10] = if w.grounded { 1.0 } else { 0.0 };
            b[base + 11] = w.slip_ratio;
            b[base + 12] = w.slip_angle;

            let contact_local = Vec3::new(
                w.local_mount.x,
                w.local_mount.y - (w.rest_length - w.compression) - w.radius,
                w.local_mount.z,
            );
            let wc = self.transform.transform_point(contact_local);
            let g = self.track.sample_ground(wc.x, wc.z);
            b[base + 13] = wc.x;
            b[base + 14] = g.height;
            b[base + 15] = wc.z;
            b[base + 16] = g.normal.x;
            b[base + 17] = g.normal.y;
            b[base + 18] = g.normal.z;
            b[126 + wi] = surface_to_id(g.surface) as f32;
        }

        b[130] = self.car.static_axle_corner_load(true);
        b[131] = self.car.static_axle_corner_load(false);

        // Neural Drift Pilot diagnostics (`[132..146]`)
        let pt = &self.pilot.telemetry;
        b[132] = if self.autopilot_enabled { 1.0 } else { 0.0 };
        b[133] = if pt.vision_valid { 1.0 } else { 0.0 };
        b[134] = pt.vision_visibility;
        b[135] = pt.est_speed_kmh;
        b[136] = pt.est_slip_deg;
        b[137] = pt.target_speed_kmh;
        b[138] = pt.road_offset_m;
        b[139] = pt.peak_curvature;
        b[140] = surface_to_id(pt.near_surface) as f32;
        b[141] = surface_to_id(pt.ahead_surface) as f32;
        b[142] = if pt.drifting { 1.0 } else { 0.0 };
        b[143] = if pt.handbrake_pulse { 1.0 } else { 0.0 };
        b[144] = self.pilot_frames as f32;
        b[145] = match self.preset {
            VehiclePreset::TraxxasSummit => 1.0,
            VehiclePreset::RallycrossFullScale => 0.0,
        };
    }

    /// Generates continuous closed-loop road ribbon, beveled red/white curbs, and
    /// biome-colored alpine mountain terrain directly from `self.track`.
    fn rebuild_track_meshes(&mut self) {
        self.road.clear();
        self.curb.clear();
        self.terrain.clear();

        let ts = self.track.scale();
        let nodes = self.track.nodes();
        let total = nodes.len();

        let mut left_verts = Vec::with_capacity(total);
        let mut right_verts = Vec::with_capacity(total);
        let mut left_dirs = Vec::with_capacity(total);
        let mut right_dirs = Vec::with_capacity(total);
        let mut road_normals = Vec::with_capacity(total);
        let mut cum_dist = Vec::with_capacity(total);
        let mut acc_dist = 0.0_f32;

        for i in 0..total {
            let curr = &nodes[i];
            let next = &nodes[(i + 1) % total];
            let prev = &nodes[(i + total - 1) % total];
            let fwd3 = (next.pos - prev.pos).normalize_or_zero();
            let fwd_xz = Vec3::new(fwd3.x, 0.0, fwd3.z).normalize_or_zero();
            let side_a = Vec3::Y.cross(fwd_xz).normalize_or_zero();
            let side_b = -side_a;
            let n = fwd3.cross(side_a).normalize_or_zero();
            let n = if n.y < 0.0 { -n } else { n };
            let half_w = curr.width * 0.5;
            left_verts.push(curr.pos + side_b * half_w);
            right_verts.push(curr.pos + side_a * half_w);
            left_dirs.push(side_b);
            right_dirs.push(side_a);
            road_normals.push(n);
            cum_dist.push(acc_dist);
            acc_dist += (next.pos - curr.pos).length();
        }

        // 1. Road ribbon
        for i in 0..=total {
            let idx = i % total;
            for v in [left_verts[idx], right_verts[idx]] {
                self.road.pos.extend_from_slice(&[v.x, v.y, v.z]);
                self.road.norm.extend_from_slice(&[
                    road_normals[idx].x,
                    road_normals[idx].y,
                    road_normals[idx].z,
                ]);
                let c = match nodes[idx].surface {
                    SurfaceType::Asphalt => [0.16, 0.17, 0.19],
                    SurfaceType::Gravel => [0.58, 0.37, 0.20],
                    SurfaceType::SnowIce => [0.88, 0.94, 0.99],
                };
                self.road.col.extend_from_slice(&c);
            }
            let v_coord = if i == total { acc_dist } else { cum_dist[i] } * (0.14 / ts);
            self.road.uv.extend_from_slice(&[0.0, v_coord, 1.0, v_coord]);
            if i < total {
                let c0 = (i * 2) as u32;
                let n0 = ((i + 1) * 2) as u32;
                self.road
                    .idx
                    .extend_from_slice(&[c0, n0, c0 + 1, c0 + 1, n0, n0 + 1]);
            }
        }

        // 2. Beveled red/white rumble curbs on both sides
        let curb_w = 1.25 * ts;
        let curb_h = 0.14 * ts;
        let bevel = 0.22 * ts;
        for side in 0..2usize {
            let base_vert_offset = (self.curb.pos.len() / 3) as u32;
            for i in 0..total {
                let base_v = if side == 0 {
                    left_verts[i]
                } else {
                    right_verts[i]
                };
                let out_dir = if side == 0 {
                    left_dirs[i]
                } else {
                    right_dirs[i]
                };
                let n_up = road_normals[i];
                let is_red = (i / 3) % 2 == 0;
                let col = if is_red {
                    [0.88, 0.14, 0.11]
                } else {
                    [0.95, 0.95, 0.94]
                };
                let p0 = base_v - out_dir * (0.04 * ts);
                let p1 = base_v + out_dir * bevel + n_up * curb_h;
                let p2 = base_v + out_dir * (curb_w - bevel) + n_up * curb_h;
                let p3 = base_v + out_dir * curb_w - n_up * (0.04 * ts);
                let n_in = (n_up - out_dir * 0.45).normalize();
                let n_out = (n_up + out_dir * 0.55).normalize();
                let (pts, norms) = if side == 0 {
                    ([p3, p2, p1, p0], [n_out, n_up, n_up, n_in])
                } else {
                    ([p0, p1, p2, p3], [n_in, n_up, n_up, n_out])
                };
                for k in 0..4 {
                    self.curb.pos.extend_from_slice(&pts[k].to_array());
                    self.curb.norm.extend_from_slice(&norms[k].to_array());
                    self.curb.col.extend_from_slice(&col);
                }
                let curr_b = base_vert_offset + (i * 4) as u32;
                let next_b = base_vert_offset + (((i + 1) % total) * 4) as u32;
                for k in 0..3u32 {
                    let i0 = curr_b + k;
                    let i1 = curr_b + k + 1;
                    let i2 = next_b + k;
                    let i3 = next_b + k + 1;
                    self.curb.idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                }
            }
        }

        // 3. Biome-blended alpine mountain terrain matching physics 100% identically
        let (min_x, max_x, min_z, max_z) = self.track.bounds();
        let cx = 0.5 * (min_x + max_x);
        let cz = 0.5 * (min_z + max_z);
        let span = (max_x - min_x).max(max_z - min_z) + 780.0 * ts;
        let res = 128usize;
        let step = span / res as f32;
        let half_span = span * 0.5;
        let grid_n = res + 1;
        let topo = self.track.topology();

        let mut heights = vec![0.0_f32; grid_n * grid_n];
        let mut nearest_surf = vec![SurfaceType::Asphalt; grid_n * grid_n];
        let mut nearest_dist = vec![f32::MAX; grid_n * grid_n];

        for r in 0..=res {
            for c in 0..=res {
                let x = cx - half_span + c as f32 * step;
                let z = cz - half_span + r as f32 * step;
                let (y, d, surf) = self.track.render_terrain_sample(x, z);
                let idx = r * grid_n + c;
                heights[idx] = y;
                nearest_surf[idx] = surf;
                nearest_dist[idx] = d;
            }
        }

        for r in 0..=res {
            for c in 0..=res {
                let idx = r * grid_n + c;
                let x = cx - half_span + c as f32 * step;
                let z = cz - half_span + r as f32 * step;
                let y = heights[idx];

                let c_l = c.saturating_sub(1);
                let c_r = (c + 1).min(res);
                let r_d = r.saturating_sub(1);
                let r_u = (r + 1).min(res);
                let dhdx = (heights[r * grid_n + c_r] - heights[r * grid_n + c_l])
                    / ((c_r - c_l).max(1) as f32 * step);
                let dhdz = (heights[r_u * grid_n + c] - heights[r_d * grid_n + c])
                    / ((r_u - r_d).max(1) as f32 * step);
                let n = Vec3::new(-dhdx, 1.0, -dhdz).normalize();

                let sx_w = x / ts;
                let sz_w = z / ts;
                let noise = ((sx_w * 0.045).sin() * (sz_w * 0.045).cos()) * 0.04;
                let valley_grass = match topo.archetype {
                    TerrainArchetype::GlacierBasin => Vec3::new(0.20, 0.30, 0.22),
                    TerrainArchetype::HighlandRidge => Vec3::new(0.24, 0.34, 0.17),
                    TerrainArchetype::MountainCanyon => Vec3::new(0.30, 0.33, 0.19),
                    TerrainArchetype::AlpinePass | TerrainArchetype::RollingValley => {
                        Vec3::new(0.20, 0.37, 0.16)
                    }
                };
                let mut col = match nearest_surf[idx] {
                    SurfaceType::Asphalt => valley_grass,
                    SurfaceType::Gravel => Vec3::new(0.36, 0.33, 0.21),
                    SurfaceType::SnowIce => {
                        let snow_f = (1.0
                            - (nearest_dist[idx] - 25.0 * ts).max(0.0) / (140.0 * ts))
                        .clamp(0.35, 1.0);
                        valley_grass.lerp(Vec3::new(0.66, 0.74, 0.83), snow_f)
                    }
                };

                let steep = (1.0 - n.y).clamp(0.0, 1.0);
                let rock_col = Vec3::new(0.42, 0.43, 0.46);
                let rock_f = ((steep - 0.055) * 4.5).clamp(0.0, 0.90);
                col = col.lerp(rock_col, rock_f);

                let alt_snow = ((y - topo.snow_line_y) / (26.0 * ts)).clamp(0.0, 0.92);
                let snow_hold = (1.0 - ((steep - 0.22) * 3.2).clamp(0.0, 0.85)).clamp(0.15, 1.0);
                col = col.lerp(Vec3::new(0.76, 0.82, 0.90), (alt_snow * snow_hold).clamp(0.0, 0.90));
                col = (col + Vec3::splat(noise)).clamp(Vec3::splat(0.05), Vec3::splat(0.98));

                self.terrain.pos.extend_from_slice(&[x, y, z]);
                self.terrain.norm.extend_from_slice(&n.to_array());
                self.terrain.col.extend_from_slice(&col.to_array());
            }
        }

        for r in 0..res {
            for c in 0..res {
                let row1 = r * grid_n;
                let row2 = (r + 1) * grid_n;
                let i0 = (row1 + c) as u32;
                let i1 = (row1 + c + 1) as u32;
                let i2 = (row2 + c) as u32;
                let i3 = (row2 + c + 1) as u32;
                self.terrain
                    .idx
                    .extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
    }
}

fn build_track(seed: u64, scale: f32) -> Track {
    let base = if seed == 0 {
        Track::default()
    } else {
        Track::generate(seed)
    };
    base.scaled(scale)
}

fn spawn_transform(track: &Track, car: &Vehicle) -> Transform {
    let (mut pos, rot) = track.start_pose();
    pos.y = track.height(pos.x, pos.z) + car.spawn_height();
    Transform {
        translation: pos,
        rotation: rot,
    }
}

fn preset_from_id(id: u32) -> VehiclePreset {
    match id {
        1 => VehiclePreset::TraxxasSummit,
        _ => VehiclePreset::RallycrossFullScale,
    }
}

fn surface_to_id(s: SurfaceType) -> u32 {
    match s {
        SurfaceType::Asphalt => 0,
        SurfaceType::Gravel => 1,
        SurfaceType::SnowIce => 2,
    }
}

fn archetype_to_id(a: TerrainArchetype) -> u32 {
    match a {
        TerrainArchetype::AlpinePass => 0,
        TerrainArchetype::GlacierBasin => 1,
        TerrainArchetype::HighlandRidge => 2,
        TerrainArchetype::MountainCanyon => 3,
        TerrainArchetype::RollingValley => 4,
    }
}

fn sim_cell() -> &'static Mutex<Option<WasmSim>> {
    static CELL: OnceLock<Mutex<Option<WasmSim>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(None))
}

fn with_sim<R>(f: impl FnOnce(&mut WasmSim) -> R) -> R {
    let mut guard = sim_cell().lock().unwrap();
    if guard.is_none() {
        *guard = Some(WasmSim::new(VehiclePreset::TraxxasSummit, 0));
    }
    f(guard.as_mut().unwrap())
}

// ---------------------------------------------------------------------------
// Exported C/WASM ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn sim_init(preset_id: u32, track_seed: u32) {
    let mut guard = sim_cell().lock().unwrap();
    *guard = Some(WasmSim::new(preset_from_id(preset_id), track_seed as u64));
}

#[no_mangle]
pub extern "C" fn sim_set_vehicle(preset_id: u32) {
    with_sim(|s| s.set_vehicle(preset_from_id(preset_id)));
}

#[no_mangle]
pub extern "C" fn sim_set_track(track_seed: u32) {
    with_sim(|s| s.set_track(track_seed as u64));
}

#[no_mangle]
pub extern "C" fn sim_reset() {
    with_sim(|s| s.reset());
}

#[no_mangle]
pub extern "C" fn sim_set_controls(throttle: f32, brake: f32, steer: f32, handbrake: u32) {
    with_sim(|s| {
        s.throttle_target = throttle.clamp(0.0, 1.0);
        s.brake_target = brake.clamp(0.0, 1.0);
        s.steer_input = steer.clamp(-1.0, 1.0);
        s.handbrake = handbrake != 0;
    });
}

#[no_mangle]
pub extern "C" fn sim_set_summit_flags(low_gear: u32, t_lock: u32) {
    with_sim(|s| {
        if s.car.powertrain.is_electric {
            s.car.powertrain.lock_low_gear = low_gear != 0;
            s.car.powertrain.t_lock = t_lock != 0;
            s.sync_state_buf();
        }
    });
}

#[no_mangle]
pub extern "C" fn sim_apply_setup(
    cg_height_offset_m: f32,
    weight_front_pct: f32,
    roll_center_pct: f32,
    ride_height_offset_m: f32,
    spring_scale: f32,
    arb_scale: f32,
    front_power_pct: f32,
    power_scale: f32,
    tire_grip_mul: f32,
    brake_bias_pct: f32,
) {
    with_sim(|s| {
        s.apply_setup(VehicleSetup {
            cg_height_offset_m,
            weight_front_pct,
            roll_center_pct,
            ride_height_offset_m,
            spring_scale,
            arb_scale,
            front_power_pct,
            power_scale,
            tire_grip_mul,
            brake_bias_pct,
        });
    });
}

#[no_mangle]
pub extern "C" fn sim_reset_setup() {
    with_sim(|s| {
        let def = VehicleSetup::default_for(s.preset);
        s.apply_setup(def);
    });
}

#[no_mangle]
pub extern "C" fn sim_set_autopilot(enabled: u32) -> u32 {
    with_sim(|s| if s.set_autopilot(enabled != 0) { 1 } else { 0 })
}

#[no_mangle]
pub extern "C" fn sim_get_autopilot() -> u32 {
    with_sim(|s| if s.autopilot_enabled { 1 } else { 0 })
}

#[no_mangle]
pub extern "C" fn fsd_road_ptr() -> *const f32 {
    with_sim(|s| s.fsd_road_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn fsd_road_len() -> usize {
    with_sim(|s| s.fsd_road_buf.len())
}

#[no_mangle]
pub extern "C" fn cam_rgb_ptr() -> *const u8 {
    with_sim(|s| s.cam_rgb.as_ptr())
}

#[no_mangle]
pub extern "C" fn cam_rgb_len() -> usize {
    with_sim(|s| s.cam_rgb.len())
}

#[no_mangle]
pub extern "C" fn sim_step(dt: f32) {
    with_sim(|s| s.step_frame(dt));
}

#[no_mangle]
pub extern "C" fn sim_state_ptr() -> *const f32 {
    with_sim(|s| s.state_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn sim_state_len() -> usize {
    STATE_LEN
}

#[no_mangle]
pub extern "C" fn sim_setup_ptr() -> *const f32 {
    with_sim(|s| s.setup_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn sim_setup_len() -> usize {
    SETUP_LEN
}

// --- Zero-copy Mesh Buffer Getters (kind: 0=road, 1=curb, 2=terrain) ---

fn select_mesh(sim: &WasmSim, kind: u32) -> &MeshBuffers {
    match kind {
        0 => &sim.road,
        1 => &sim.curb,
        _ => &sim.terrain,
    }
}

#[no_mangle]
pub extern "C" fn mesh_pos_ptr(kind: u32) -> *const f32 {
    with_sim(|s| select_mesh(s, kind).pos.as_ptr())
}

#[no_mangle]
pub extern "C" fn mesh_pos_len(kind: u32) -> usize {
    with_sim(|s| select_mesh(s, kind).pos.len())
}

#[no_mangle]
pub extern "C" fn mesh_norm_ptr(kind: u32) -> *const f32 {
    with_sim(|s| select_mesh(s, kind).norm.as_ptr())
}

#[no_mangle]
pub extern "C" fn mesh_col_ptr(kind: u32) -> *const f32 {
    with_sim(|s| select_mesh(s, kind).col.as_ptr())
}

#[no_mangle]
pub extern "C" fn mesh_uv_ptr(kind: u32) -> *const f32 {
    with_sim(|s| select_mesh(s, kind).uv.as_ptr())
}

#[no_mangle]
pub extern "C" fn mesh_uv_len(kind: u32) -> usize {
    with_sim(|s| select_mesh(s, kind).uv.len())
}

#[no_mangle]
pub extern "C" fn mesh_idx_ptr(kind: u32) -> *const u32 {
    with_sim(|s| select_mesh(s, kind).idx.as_ptr())
}

#[no_mangle]
pub extern "C" fn mesh_idx_len(kind: u32) -> usize {
    with_sim(|s| select_mesh(s, kind).idx.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_sim_steps_both_presets_and_builds_meshes() {
        sim_init(1, 0); // 1:8 Traxxas Summit on scaled Classic circuit
        assert!(mesh_pos_len(0) > 100);
        assert!(mesh_idx_len(0) > 100);
        assert!(mesh_pos_len(1) > 100);
        assert!(mesh_pos_len(2) > 1000);
        sim_set_controls(1.0, 0.0, 0.0, 0);
        for _ in 0..60 {
            sim_step(1.0 / 60.0);
        }
        let speed_kmh = unsafe { *sim_state_ptr().add(7) };
        assert!(speed_kmh > 15.0, "Summit didn't accelerate: {speed_kmh:.1} km/h");

        sim_set_vehicle(0); // 1:1 WRC Rallycross
        let track_scale = unsafe { *sim_state_ptr().add(29) };
        assert!((track_scale - 1.0).abs() < 1e-5);
    }

    #[test]
    fn wasm_neural_autopilot_drives_and_predicts_road() {
        sim_init(1, 0); // Start on Summit -> enabling autopilot auto-switches to 1:1 WRC
        let rebuilt = sim_set_autopilot(1);
        assert_eq!(rebuilt, 1);
        for _ in 0..90 {
            sim_step(1.0 / 60.0);
        }
        let speed_kmh = unsafe { *sim_state_ptr().add(7) };
        let vision_valid = unsafe { *sim_state_ptr().add(133) };
        let frames = unsafe { *sim_state_ptr().add(144) };
        assert!(speed_kmh > 30.0, "AI pilot didn't accelerate: {speed_kmh:.1} km/h");
        assert!(vision_valid > 0.5, "RoadVisionNet didn't lock onto the road");
        assert!(frames >= 30.0, "expected >=30 AI frames, got {frames}");
        assert!(fsd_road_len() >= 15, "expected FSD predicted road corridor samples");
    }

    #[test]
    #[ignore]
    fn ai_inference_fps_bench() {
        use std::time::Instant;
        use driftmaster_core::vision_net::RoadVisionNet;

        let track = Track::default();
        let mut car = Vehicle::rally_default();
        let mut tr = spawn_transform(&track, &car);
        let cfg = CameraConfig::default();
        let mut pilot = DriftPilot::new();
        let net = RoadVisionNet::try_load_trained().expect("embedded RoadVisionNet");

        // Warm up at speed on the circuit
        car.throttle = 1.0;
        for _ in 0..300 {
            physics::step(&mut car, &mut tr, &track, PHYSICS_DT);
        }
        let frame = render_hood_camera(&track, &tr, &cfg);
        let imu = sample_imu(&car, &tr);
        let veh = sample_vehicle_sensors(&car);

        // 1. Software camera raymarch (160x90)
        const N_CAM: usize = 200;
        let t0 = Instant::now();
        let mut checksum = 0u64;
        for _ in 0..N_CAM {
            let f = render_hood_camera(&track, &tr, &cfg);
            checksum += f.rgb[0] as u64;
        }
        let cam_ms = t0.elapsed().as_secs_f64() * 1000.0 / N_CAM as f64;

        // 2. RoadVisionNet CNN only (80x24, 138.5k params)
        const N_CNN: usize = 400;
        let t0 = Instant::now();
        let g_up = imu.accel_body.normalize_or(Vec3::Y);
        for _ in 0..N_CNN {
            let r = net.predict(&frame, g_up);
            checksum += r.samples.len() as u64;
        }
        let cnn_ms = t0.elapsed().as_secs_f64() * 1000.0 / N_CNN as f64;

        // 3. Full DriftPilot::step (RoadVisionNet + VIO + NeuralPolicy)
        const N_PILOT: usize = 400;
        let t0 = Instant::now();
        for _ in 0..N_PILOT {
            let a = pilot.step(&frame, &imu, &veh, CONTROL_DT);
            checksum += (a.throttle * 100.0) as u64;
        }
        let pilot_ms = t0.elapsed().as_secs_f64() * 1000.0 / N_PILOT as f64;

        // 4. Full End-to-End 50 Hz step (6x 300 Hz physics + 160x90 cam + CNN + VIO + PPO)
        const N_E2E: usize = 200;
        let t0 = Instant::now();
        for _ in 0..N_E2E {
            for _ in 0..6 {
                physics::step(&mut car, &mut tr, &track, PHYSICS_DT);
            }
            let f = render_hood_camera(&track, &tr, &cfg);
            let i = sample_imu(&car, &tr);
            let v = sample_vehicle_sensors(&car);
            let a = pilot.step(&f, &i, &v, CONTROL_DT);
            apply_steer_input(&mut car, a.steer, CONTROL_DT);
            car.throttle = a.throttle;
            car.brake = a.brake;
            car.handbrake = a.handbrake;
            checksum += f.rgb[0] as u64;
        }
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / N_E2E as f64;

        println!("=== Native Release Single-Thread AI Benchmark (checksum={checksum}) ===");
        println!("  160x90 Software Camera : {:6.2} ms  ({:6.1} FPS)", cam_ms, 1000.0 / cam_ms);
        println!("  RoadVisionNet (80x24)  : {:6.2} ms  ({:6.1} FPS)", cnn_ms, 1000.0 / cnn_ms);
        println!("  Full DriftPilot::step  : {:6.2} ms  ({:6.1} FPS)", pilot_ms, 1000.0 / pilot_ms);
        println!("  End-to-End (Phys+Cam+AI): {:5.2} ms  ({:6.1} FPS)", e2e_ms, 1000.0 / e2e_ms);
    }
}
