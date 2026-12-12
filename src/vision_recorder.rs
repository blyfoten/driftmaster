//! Real Bevy GPU Vision Dataset Recorder (`--record-vision <path>`).
//!
//! Sweeps Classic + diverse procedural mountain/valley circuits inside the real
//! Bevy Vulkan PBR renderer, reading back exact `160x90` `SensorHoodCamera` GPU
//! frames synchronized to each pose's ground-truth 3D road geometry `(x(z), y(z))`
//! and 6-DOF IMU gravity vector `g_up`.
//!
//! Eliminates the CPU-to-Bevy sim-to-real domain gap completely (real 3D curbs,
//! shadows, Sculta pines, boulders, chevrons, mountain silhouettes, PBR lighting,
//! and 42 m elevation hills).

use std::fs::File;
use std::io::BufWriter;
use std::time::Instant;

use bevy::app::AppExit;
use bevy::prelude::*;

use driftmaster_core::env::Rng;
use driftmaster_core::track::Track;
use driftmaster_core::vision_net::{
    extract_rgb_crop_u8, ground_truth_road_target, write_dataset_header, write_dataset_sample,
    RecordedVisionSample, OUT_DIM,
};

use crate::render::{spawn_track_world, TrackEntity, WorldAssets};
use crate::sim::{Car, Circuit, SurfacePlume};
use crate::vision_bridge::Autopilot;

#[derive(Clone, Copy)]
struct PlannedPose {
    pos: Vec3,
    rot: Quat,
    g_up: [f32; 3],
    tgt: [f32; OUT_DIM],
}

#[derive(Resource)]
pub struct VisionRecorder {
    writer: BufWriter<File>,
    seeds: Vec<(u64, usize)>, // (seed, num_poses)
    track_idx: usize,
    poses: Vec<PlannedPose>,
    pose_idx: usize,
    settle_frames: u32,
    last_frame_id: u64,
    total_written: usize,
    total_planned: usize,
    started_at: Instant,
    need_load_track: bool,
}

impl VisionRecorder {
    pub fn create(path: &str, seeds: Vec<(u64, usize)>) -> Self {
        let file = File::create(path).expect("failed to create vision dataset file");
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        write_dataset_header(&mut writer).expect("failed to write dataset header");
        let total_planned: usize = seeds.iter().map(|s| s.1).sum();
        Self {
            writer,
            seeds,
            track_idx: 0,
            poses: Vec::new(),
            pose_idx: 0,
            settle_frames: 6,
            last_frame_id: 0,
            total_written: 0,
            total_planned,
            started_at: Instant::now(),
            need_load_track: true,
        }
    }
}

fn plan_poses_for_track(
    track: &Track,
    cfg: &driftmaster_core::camera::CameraConfig,
    num_poses: usize,
    seed: u64,
) -> Vec<PlannedPose> {
    let mut rng = Rng::new(seed ^ 0xD1B5_4A32_D192_ED03);
    let len = track.length();
    let passes = 5usize;
    let per_pass = (num_poses / passes).max(1);
    let mut out = Vec::with_capacity(per_pass * passes);

    for pass in 0..passes {
        let phase = rng.range(0.0, std::f32::consts::TAU);
        let freq = rng.range(0.032, 0.088);
        let amp_frac = match pass {
            0 => 0.24, // smooth centerline calibration
            1 => 0.48, // medium sine wave
            2 => 0.70, // wide apex / curb lines
            3 => 0.60, // cornering + yaw
            _ => 0.80, // wide rally drift / recovery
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
            let pos = Vec3::new(wx, wy, wz);

            let core_tf = driftmaster_core::Transform {
                translation: pos,
                rotation: rot,
            };
            let g_up_v = rot.inverse() * Vec3::Y;
            let (tgt, _) = ground_truth_road_target(track, &core_tf, cfg);

            out.push(PlannedPose {
                pos,
                rot,
                g_up: [g_up_v.x, g_up_v.y, g_up_v.z],
                tgt,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn vision_record_system(
    mut commands: Commands,
    mut rec: ResMut<VisionRecorder>,
    mut circuit: ResMut<Circuit>,
    autopilot: Res<Autopilot>,
    assets: Res<WorldAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    track_entities: Query<Entity, With<TrackEntity>>,
    plumes: Query<Entity, With<SurfacePlume>>,
    mut car_query: Query<(&mut Transform, &mut Car)>,
    mut exit: EventWriter<AppExit>,
) {
    // 1. Load the next track if needed
    if rec.need_load_track {
        if rec.track_idx >= rec.seeds.len() {
            let _ = std::io::Write::flush(&mut rec.writer);
            let elapsed = rec.started_at.elapsed().as_secs_f32();
            println!(
                "[record-vision] DONE! Saved {} real Bevy GPU frames across {} tracks in {:.1}s ({:.1} fps)",
                rec.total_written,
                rec.seeds.len(),
                elapsed,
                rec.total_written as f32 / elapsed.max(0.1),
            );
            exit.send(AppExit::Success);
            return;
        }

        let (seed, num_poses) = rec.seeds[rec.track_idx];
        for e in track_entities.iter() {
            commands.entity(e).despawn_recursive();
        }
        for e in plumes.iter() {
            commands.entity(e).despawn();
        }

        let new_track = if seed == 0 {
            Track::default()
        } else {
            Track::generate(seed)
        };
        spawn_track_world(
            &mut commands,
            &mut meshes,
            &mut materials,
            &new_track,
            &assets,
            seed.wrapping_add(42),
        );

        let poses = plan_poses_for_track(&new_track, &autopilot.config, num_poses, seed);
        if let Some(first) = poses.first() {
            for (mut tf, mut car) in car_query.iter_mut() {
                tf.translation = first.pos;
                tf.rotation = first.rot;
                car.reset();
            }
        }
        circuit.0 = new_track;
        rec.poses = poses;
        rec.pose_idx = 0;
        rec.settle_frames = 5;
        rec.last_frame_id = autopilot.frames_received;
        rec.need_load_track = false;
        return;
    }

    // 2. Wait for Bevy's PipelinedRenderingPlugin (2-frame GPU render + readback
    //    latency) so `autopilot.latest_frame` strictly reflects the teleported pose!
    if autopilot.frames_received <= rec.last_frame_id {
        return;
    }
    rec.last_frame_id = autopilot.frames_received;
    if rec.settle_frames > 0 {
        rec.settle_frames -= 1;
        return;
    }
    let Some(frame) = autopilot.latest_frame.as_ref() else {
        return;
    };

    // 3. Record exact synchronized (GPU RGB crop, IMU g_up, GT 3D road target)
    let pose = rec.poses[rec.pose_idx];
    let (seed, _) = rec.seeds[rec.track_idx];
    let rgb_u8 = extract_rgb_crop_u8(frame);
    let sample = RecordedVisionSample {
        track_seed: seed as u32,
        g_up: pose.g_up,
        tgt: pose.tgt,
        rgb_u8,
    };
    write_dataset_sample(&mut rec.writer, &sample).expect("failed writing vision sample");
    rec.total_written += 1;
    rec.pose_idx += 1;

    if rec.pose_idx >= rec.poses.len() {
        let elapsed = rec.started_at.elapsed().as_secs_f32();
        let (lo_y, hi_y) = circuit.elevation_span();
        println!(
            "[record-vision] track {:2}/{:2} (seed {:3} {:15} dAlt {:2.0}m) -> {:5}/{:5} frames ({:.1} samples/s)",
            rec.track_idx + 1,
            rec.seeds.len(),
            seed,
            circuit.topology().archetype.label(),
            hi_y - lo_y,
            rec.total_written,
            rec.total_planned,
            rec.total_written as f32 / elapsed.max(0.1),
        );
        rec.track_idx += 1;
        rec.need_load_track = true;
        return;
    }

    // 4. Teleport cleanly to next pose and wait 2 frames so GlobalTransform + GPU readback match 100%
    let next = rec.poses[rec.pose_idx];
    for (mut tf, mut car) in car_query.iter_mut() {
        tf.translation = next.pos;
        tf.rotation = next.rot;
        car.velocity = Vec3::ZERO;
        car.angular_velocity = Vec3::ZERO;
    }
    rec.last_frame_id = autopilot.frames_received;
    rec.settle_frames = 2;
}
