mod audio;
mod editor;
mod fsd_viz;
mod render;
mod sim;
mod skidmarks;
mod ui;
mod vision_bridge;
mod vision_recorder;

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::camera::{PerspectiveProjection, RenderTarget};
use bevy::render::view::screenshot::ScreenshotManager;
use bevy::render::view::RenderLayers;
use bevy::window::{PresentMode, PrimaryWindow};

use driftmaster_core::physics::{apply_steer_input, Vehicle, VehiclePreset};
use driftmaster_core::track::Track;

use editor::{VehicleEditorPlugin, VehicleEditorState};
use render::{setup_track, setup_world_assets_and_sky, spawn_track_world, TrackEntity, WorldAssets};
use sim::{
    imu_sensor_system, surface_plume_system, vehicle_physics_system, wheel_visual_system,
    ActiveVehiclePreset, Car, CameraMode, Circuit, PlumeSpawner, SurfacePlume, Telemetry,
    TrackState, VisualChassis, VisualWheel,
};
use skidmarks::{setup_tire_marks, tire_marks_system, TireMarks};
use ui::{setup_ui, update_ui_system};
use vision_bridge::{
    autopilot_drive_system, Autopilot, SensorCameraTarget, SensorHoodCamera, VisionAutopilotPlugin,
    SENSOR_H, SENSOR_W,
};

#[derive(Component)]
pub struct FollowCamera;

#[derive(Component)]
pub struct HoodCamera;

/// Optional CLI capture config for automated screenshot inspection:
/// `driftmaster --screenshot out.png --frames 180 --autopilot --cam chase --track 0`
#[derive(Resource, Default)]
struct CaptureConfig {
    screenshot_path: Option<String>,
    capture_frame: u32,
    frame_count: u32,
    captured: bool,
    start_s: Option<f32>,
    record_vision_path: Option<String>,
}

fn parse_cli() -> (bool, bool, CameraMode, u64, VehiclePreset, CaptureConfig) {
    let args: Vec<String> = std::env::args().collect();
    let mut autopilot = false;
    let mut calibrate = false;
    let mut cam = CameraMode::HoodWideAngle;
    let mut track_seed = 0u64;
    let mut preset = VehiclePreset::RallycrossFullScale;
    let mut capture = CaptureConfig {
        screenshot_path: None,
        capture_frame: 90,
        frame_count: 0,
        captured: false,
        start_s: None,
        record_vision_path: None,
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--autopilot" | "-a" => autopilot = true,
            "--calibrate" | "-b" => calibrate = true,
            "--vehicle" | "-v" if i + 1 < args.len() => {
                i += 1;
                if args[i].eq_ignore_ascii_case("summit") || args[i].eq_ignore_ascii_case("rc") {
                    preset = VehiclePreset::TraxxasSummit;
                } else {
                    preset = VehiclePreset::RallycrossFullScale;
                }
            }
            "--cam" if i + 1 < args.len() => {
                i += 1;
                if args[i].eq_ignore_ascii_case("chase") {
                    cam = CameraMode::ChaseOrbit;
                } else {
                    cam = CameraMode::HoodWideAngle;
                }
            }
            "--track" if i + 1 < args.len() => {
                i += 1;
                track_seed = args[i].parse().unwrap_or(0);
            }
            "--start-s" if i + 1 < args.len() => {
                i += 1;
                capture.start_s = args[i].parse().ok();
            }
            "--screenshot" if i + 1 < args.len() => {
                i += 1;
                capture.screenshot_path = Some(args[i].clone());
            }
            "--record-vision" if i + 1 < args.len() => {
                i += 1;
                capture.record_vision_path = Some(args[i].clone());
            }
            "--frames" if i + 1 < args.len() => {
                i += 1;
                capture.capture_frame = args[i].parse().unwrap_or(90);
            }
            _ => {}
        }
        i += 1;
    }

    (autopilot, calibrate, cam, track_seed, preset, capture)
}

fn build_track_for_preset(seed: u64, preset: VehiclePreset) -> (Track, TrackState) {
    let scale = preset.track_scale();
    let is_rc = scale < 0.5;
    if seed == 0 {
        let trk = Track::default().scaled(scale);
        let label = if is_rc {
            format!("Classic Rallycross [1:8 RC {:.0}m]", trk.length())
        } else {
            "Classic Mixed-Surface Rallycross".into()
        };
        (trk, TrackState { seed: 0, label })
    } else {
        let trk = Track::generate(seed).scaled(scale);
        let (lo_y, hi_y) = trk.elevation_span();
        let label = if is_rc {
            format!(
                "#{seed} {} [1:8 RC {:.0}m, dAlt {:.1}m]",
                trk.topology().archetype.label(),
                trk.length(),
                hi_y - lo_y
            )
        } else {
            format!(
                "#{seed} {} (dAlt {:.0}m)",
                trk.topology().archetype.label(),
                hi_y - lo_y
            )
        };
        (trk, TrackState { seed, label })
    }
}

fn main() {
    let (start_autopilot, start_calibrate, start_cam, start_seed, start_preset, capture) =
        parse_cli();
    let record_vision_path = capture.record_vision_path.clone();

    let (initial_track, initial_state) = build_track_for_preset(start_seed, start_preset);

    let asset_path = std::fs::canonicalize("assets")
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| format!("{}/assets", env!("CARGO_MANIFEST_DIR")));

    let is_recording = record_vision_path.is_some();
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: if is_recording {
                        "DriftMaster - Recording Real Bevy GPU Vision Dataset".into()
                    } else {
                        "DriftMaster: 4WD Rallycross - Camera + 6-DOF IMU Drift Pilot (Bevy)"
                            .into()
                    },
                    resolution: if is_recording {
                        (320.0_f32, 180.0_f32).into()
                    } else {
                        (1280.0_f32, 720.0_f32).into()
                    },
                    present_mode: if is_recording {
                        PresentMode::AutoNoVsync
                    } else {
                        PresentMode::AutoVsync
                    },
                    ..default()
                }),
                ..default()
            })
            .set(AssetPlugin {
                file_path: asset_path,
                ..default()
            }),
    )
    .add_plugins(VisionAutopilotPlugin {
        start_enabled: start_autopilot && !is_recording,
        start_calibration: start_calibrate && !is_recording,
    })
    .insert_resource(Circuit(initial_track))
    .insert_resource(initial_state)
    .insert_resource(start_cam)
    .insert_resource(ActiveVehiclePreset(start_preset))
    .insert_resource(capture)
    .init_resource::<Telemetry>()
    .init_resource::<PlumeSpawner>();

    if let Some(rec_path) = record_vision_path {
        // Record Classic + 28 diverse mountain/valley procedural train tracks (seeds 15..=42)
        // + 4 completely unseen held-out Bevy GPU validation tracks (seeds 201..=204).
        // Leaves seeds 1..=14 (including #1, #2, #3, #5, #7, #12) 100% unseen!
        let mut seeds: Vec<(u64, usize)> = Vec::new();
        seeds.push((0, 450));
        for s in 15..=42u64 {
            seeds.push((s, 360));
        }
        for s in 201..=204u64 {
            seeds.push((s, 240));
        }
        app.insert_resource(vision_recorder::VisionRecorder::create(&rec_path, seeds))
            .add_systems(
                Startup,
                (setup_world_assets_and_sky, setup_track, setup_vehicle).chain(),
            )
            .add_systems(
                Update,
                (autopilot_drive_system, vision_recorder::vision_record_system).chain(),
            );
    } else {
        app.add_plugins(fsd_viz::FsdVisualizationPlugin)
            .add_plugins(audio::EngineAudioPlugin)
            .add_plugins(VehicleEditorPlugin)
            .add_systems(
                Startup,
                (
                    setup_world_assets_and_sky,
                    setup_track,
                    setup_tire_marks,
                    setup_vehicle,
                    setup_ui,
                )
                    .chain(),
            )
            .add_systems(
                Update,
                (
                    vehicle_input_system,
                    track_switch_system,
                    autopilot_drive_system,
                    vehicle_physics_system,
                    wheel_visual_system,
                    surface_plume_system,
                    tire_marks_system,
                    imu_sensor_system,
                    camera_switch_and_follow_system,
                    update_ui_system,
                    screenshot_capture_system,
                )
                    .chain(),
            );
    }

    app.run();
}

// ---------------------------------------------------------------------------
// Vehicle Assembly (Sculta .glb Rally Car + Wheels) & Multi-Camera Setup
// ---------------------------------------------------------------------------

fn alpine_fog() -> FogSettings {
    FogSettings {
        color: Color::srgba(0.68, 0.80, 0.93, 1.0),
        falloff: FogFalloff::Linear {
            start: 185.0,
            end: 1180.0,
        },
        ..default()
    }
}

fn onboard_camera_transform(vehicle: &Vehicle) -> Transform {
    let (mount, pitch_deg) = vehicle.camera_mount();
    let pitch_drop = 14.0 * pitch_deg.to_radians().tan();
    Transform::from_translation(mount)
        .looking_at(Vec3::new(mount.x, mount.y - pitch_drop, mount.z + 14.0), Vec3::Y)
}

fn setup_vehicle(
    mut commands: Commands,
    track: Res<Circuit>,
    assets: Res<WorldAssets>,
    sensor_target: Res<SensorCameraTarget>,
    preset: Res<ActiveVehiclePreset>,
    capture: Res<CaptureConfig>,
) {
    let vehicle = Vehicle::for_preset(preset.0);
    let chassis_scale = vehicle.chassis_visual_scale();
    let wheel_scale = vehicle.wheel_visual_scale();
    let windshield_transform = onboard_camera_transform(&vehicle);
    let (chase_back, chase_up, chase_look_up) = vehicle.chase_camera_offsets();
    let spawn_h = vehicle.spawn_height();
    let wheel_mounts: [Vec3; 4] = [
        vehicle.wheels[0].local_mount,
        vehicle.wheels[1].local_mount,
        vehicle.wheels[2].local_mount,
        vehicle.wheels[3].local_mount,
    ];

    let (mut start_pos, start_rot) = if let Some(s) = capture.start_s {
        let pt = track.at_s(s);
        let y = track.height(pt.pos.x, pt.pos.z) + spawn_h;
        let yaw = pt.tangent.x.atan2(pt.tangent.y);
        (Vec3::new(pt.pos.x, y, pt.pos.z), Quat::from_rotation_y(yaw))
    } else {
        track.start_pose()
    };
    start_pos.y = track.height(start_pos.x, start_pos.z) + spawn_h;

    commands
        .spawn((
            SpatialBundle {
                transform: Transform::from_translation(start_pos).with_rotation(start_rot),
                ..default()
            },
            Car(vehicle),
        ))
        .with_children(|parent| {
            // Sculta-authored WRC 4WD Rally Car / scaled 1:8 Traxxas Summit Chassis
            parent.spawn((
                SceneBundle {
                    scene: assets.rally_car_scene.clone(),
                    transform: Transform::from_scale(chassis_scale),
                    ..default()
                },
                VisualChassis,
            ));

            // 4 Sculta-authored Wheels (rescaled for 7.1" Canyon AT tires in Summit mode)
            for (i, &mount) in wheel_mounts.iter().enumerate() {
                parent.spawn((
                    SceneBundle {
                        scene: assets.rally_wheel_scene.clone(),
                        transform: Transform::from_translation(mount).with_scale(wheel_scale),
                        ..default()
                    },
                    VisualWheel { wheel_index: i },
                ));
            }

            // Wide-Angle Windshield-Top / Jetson TX2 CSI Camera for the player viewport
            parent.spawn((
                Camera3dBundle {
                    projection: Projection::Perspective(PerspectiveProjection {
                        fov: 82.0_f32.to_radians(),
                        aspect_ratio: 16.0 / 9.0,
                        near: 0.04,
                        far: 2400.0,
                    }),
                    transform: windshield_transform,
                    camera: Camera {
                        is_active: true,
                        order: 0,
                        ..default()
                    },
                    ..default()
                },
                alpine_fog(),
                RenderLayers::from_layers(&[0, 1]),
                HoodCamera,
            ));

            // Dedicated Offscreen Windshield-Top / TX2 Camera (160x90, 82 deg FOV) feeding
            // the Vision CNN + 6-DOF IMU Drift Pilot live every frame, even in Chase Cam!
            // Strictly RenderLayer 0 so FSD AR overlays on layer 1 NEVER enter raw pixels.
            parent.spawn((
                Camera3dBundle {
                    projection: Projection::Perspective(PerspectiveProjection {
                        fov: 82.0_f32.to_radians(),
                        aspect_ratio: SENSOR_W as f32 / SENSOR_H as f32,
                        near: 0.04,
                        far: 900.0,
                    }),
                    transform: windshield_transform,
                    camera: Camera {
                        is_active: true,
                        order: -1,
                        target: RenderTarget::Image(sensor_target.0.clone()),
                        ..default()
                    },
                    ..default()
                },
                alpine_fog(),
                RenderLayers::layer(0),
                SensorHoodCamera,
            ));
        });

    // Orbit / Chase Camera
    let back = -(start_rot * Vec3::Z);
    commands.spawn((
        Camera3dBundle {
            projection: Projection::Perspective(PerspectiveProjection {
                fov: 68.0_f32.to_radians(),
                aspect_ratio: 16.0 / 9.0,
                near: 0.05,
                far: 2400.0,
            }),
            transform: Transform::from_translation(
                start_pos + back * chase_back + Vec3::new(0.0, chase_up, 0.0),
            )
            .looking_at(start_pos + Vec3::new(0.0, chase_look_up, 0.0), Vec3::Y),
            camera: Camera {
                is_active: false,
                order: 0,
                ..default()
            },
            ..default()
        },
        alpine_fog(),
        RenderLayers::from_layers(&[0, 1]),
        FollowCamera,
    ));
}

// ---------------------------------------------------------------------------
// Dynamic Track Switching (Classic / Procedural Circuits)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn track_switch_system(
    mut commands: Commands,
    keyboard: Res<ButtonInput<KeyCode>>,
    active_preset: Res<ActiveVehiclePreset>,
    mut circuit: ResMut<Circuit>,
    mut track_state: ResMut<TrackState>,
    mut autopilot: ResMut<Autopilot>,
    mut tire_marks: Option<ResMut<TireMarks>>,
    assets: Res<WorldAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    track_entities: Query<Entity, With<TrackEntity>>,
    plumes: Query<Entity, With<SurfacePlume>>,
    mut car_query: Query<(&mut Transform, &mut Car)>,
) {
    let scale_changed = (circuit.scale() - active_preset.0.track_scale()).abs() > 1e-4;
    let next_seed = if keyboard.just_pressed(KeyCode::KeyN) {
        Some(track_state.seed.wrapping_add(1).max(1))
    } else if keyboard.just_pressed(KeyCode::KeyM) {
        Some(0)
    } else if scale_changed {
        Some(track_state.seed)
    } else {
        None
    };

    let Some(seed) = next_seed else {
        return;
    };

    for e in track_entities.iter() {
        commands.entity(e).despawn_recursive();
    }
    for e in plumes.iter() {
        commands.entity(e).despawn();
    }
    if let Some(ref mut marks) = tire_marks {
        marks.clear(&mut meshes);
    }

    let (new_track, new_state) = build_track_for_preset(seed, active_preset.0);
    *track_state = new_state;

    spawn_track_world(
        &mut commands,
        &mut meshes,
        &mut materials,
        &new_track,
        &assets,
        seed.wrapping_add(42),
    );

    let (start_pos, start_rot) = new_track.start_pose();
    for (mut tf, mut car) in car_query.iter_mut() {
        let mut p = start_pos;
        p.y = new_track.height(p.x, p.z) + car.spawn_height();
        tf.translation = p;
        tf.rotation = start_rot;
        car.reset();
    }
    autopilot.reset();

    circuit.0 = new_track;
}

// ---------------------------------------------------------------------------
// User Input System
// ---------------------------------------------------------------------------

/// Analog driver input merged from every connected gamepad (Xbox layout):
/// left stick X steers, RT is throttle, LT is brake, A is the handbrake.
/// The triggers arrive as button axes in 0..=1, so partial throttle works.
#[derive(Default)]
struct PadInput {
    steer: f32,
    throttle: f32,
    brake: f32,
    handbrake: bool,
    camera: bool,
    reset: bool,
}

const STICK_DEADZONE: f32 = 0.08;
const TRIGGER_DEADZONE: f32 = 0.03;

fn read_gamepads(
    gamepads: &Gamepads,
    buttons: &ButtonInput<GamepadButton>,
    button_axes: &Axis<GamepadButton>,
    axes: &Axis<GamepadAxis>,
) -> PadInput {
    let rescale = |v: f32, dz: f32| {
        if v.abs() <= dz {
            0.0
        } else {
            (v.signum() * (v.abs() - dz) / (1.0 - dz)).clamp(-1.0, 1.0)
        }
    };
    let mut pad = PadInput::default();
    for gamepad in gamepads.iter() {
        let btn = |t| GamepadButton::new(gamepad, t);
        let trig = |t| rescale(button_axes.get(btn(t)).unwrap_or(0.0), TRIGGER_DEADZONE).max(0.0);
        let stick_x = axes
            .get(GamepadAxis::new(gamepad, GamepadAxisType::LeftStickX))
            .unwrap_or(0.0);
        // Stick right is +X, but positive steer is LEFT (see AGENTS.md section 3).
        let steer = -rescale(stick_x, STICK_DEADZONE);
        if steer.abs() > pad.steer.abs() {
            pad.steer = steer;
        }
        pad.throttle = pad.throttle.max(trig(GamepadButtonType::RightTrigger2));
        pad.brake = pad.brake.max(trig(GamepadButtonType::LeftTrigger2));
        pad.handbrake |= buttons.pressed(btn(GamepadButtonType::South))
            || buttons.pressed(btn(GamepadButtonType::RightTrigger));
        pad.camera |= buttons.just_pressed(btn(GamepadButtonType::North));
        pad.reset |= buttons.just_pressed(btn(GamepadButtonType::Select));
    }
    pad
}

#[allow(clippy::too_many_arguments)]
fn vehicle_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    gamepads: Res<Gamepads>,
    pad_buttons: Res<ButtonInput<GamepadButton>>,
    pad_button_axes: Res<Axis<GamepadButton>>,
    pad_axes: Res<Axis<GamepadAxis>>,
    mut query: Query<(&mut Transform, &mut Car)>,
    mut onboard_cams: Query<
        &mut Transform,
        (Or<(With<HoodCamera>, With<SensorHoodCamera>)>, Without<Car>),
    >,
    mut cam_mode: ResMut<CameraMode>,
    mut active_preset: ResMut<ActiveVehiclePreset>,
    mut autopilot: ResMut<Autopilot>,
    mut tire_marks: Option<ResMut<TireMarks>>,
    editor: Option<Res<VehicleEditorState>>,
    track: Res<Circuit>,
    time: Res<Time>,
) {
    let dt = time.delta_seconds();
    let pad = read_gamepads(&gamepads, &pad_buttons, &pad_button_axes, &pad_axes);

    // Camera Mode Toggle
    if keyboard.just_pressed(KeyCode::KeyC) || pad.camera {
        *cam_mode = match *cam_mode {
            CameraMode::HoodWideAngle => CameraMode::ChaseOrbit,
            CameraMode::ChaseOrbit => CameraMode::HoodWideAngle,
        };
    }

    // Autopilot (Neural Camera + 6-DOF IMU + CAN Drift Pilot) Toggle
    if keyboard.just_pressed(KeyCode::KeyP) {
        autopilot.enabled = !autopilot.enabled;
        if autopilot.enabled {
            autopilot.calibration_sine_wave = false;
        }
        autopilot.reset();
    }

    // Sine-Wave Vision Calibration & Ground-Truth Comparison Mode Toggle
    if keyboard.just_pressed(KeyCode::KeyB) {
        autopilot.calibration_sine_wave = !autopilot.calibration_sine_wave;
        if autopilot.calibration_sine_wave {
            autopilot.enabled = false;
        }
        autopilot.reset();
    }

    for (mut transform, mut car) in query.iter_mut() {
        // [T] Live toggle between 1:1 WRC Rallycross and 1:8 Traxxas Summit (Jetson TX2)
        if keyboard.just_pressed(KeyCode::KeyT) {
            let next_preset = active_preset.0.toggle();
            active_preset.0 = next_preset;
            car.0 = Vehicle::for_preset(next_preset);
            let h = track.height(transform.translation.x, transform.translation.z);
            transform.translation.y = h + car.spawn_height();
            let yaw = transform.rotation.to_euler(EulerRot::YXZ).0;
            transform.rotation = Quat::from_rotation_y(yaw);
            let cam_tf = onboard_camera_transform(&car.0);
            for mut ctf in onboard_cams.iter_mut() {
                *ctf = cam_tf;
            }
            autopilot.reset();
            continue;
        }

        // Traxxas Summit live 2-speed LO/HI shift [G] & T-Lock differential lockers [L]
        if car.powertrain.is_electric {
            if keyboard.just_pressed(KeyCode::KeyG) {
                car.powertrain.lock_low_gear = !car.powertrain.lock_low_gear;
            }
            if keyboard.just_pressed(KeyCode::KeyL) {
                car.powertrain.t_lock = !car.powertrain.t_lock;
            }
        }

        // Reset Car onto start line of whichever track is active (keep existing skid marks!)
        if keyboard.just_pressed(KeyCode::KeyR) || pad.reset {
            let (mut start_pos, start_rot) = track.start_pose();
            start_pos.y = track.height(start_pos.x, start_pos.z) + car.spawn_height();
            transform.translation = start_pos;
            transform.rotation = start_rot;
            car.reset();
            autopilot.reset();
            if let Some(ref mut marks) = tire_marks {
                marks.break_ribbons();
            }
            continue;
        }

        // Slow zero-slip sine-wave calibration sweep around centerline so the user
        // can visually compare the camera CNN's estimated track vs actual ground truth!
        if autopilot.calibration_sine_wave {
            let pos = transform.translation;
            let ts = track.scale();
            let here = track.locate(pos.x, pos.z);
            let look_s = here.s + 11.0 * ts;
            let goal_pt = track.at_s(look_s);
            let target_lat = ((0.055 / ts) * look_s).sin() * (goal_pt.width * 0.25);
            let left = Vec2::new(goal_pt.tangent.y, -goal_pt.tangent.x);
            let aim_world = Vec3::new(
                goal_pt.pos.x + left.x * target_lat,
                goal_pt.pos.y,
                goal_pt.pos.z + left.y * target_lat,
            );
            let rel = transform.rotation.inverse() * (aim_world - pos);
            let dist_sq = (rel.x * rel.x + rel.z * rel.z).max(4.0);
            let k = 2.0 * rel.x / dist_sq;
            let delta = (car.wheelbase * k).atan();
            let speed = car.velocity.length();
            let max_lock = driftmaster_core::physics::max_steer_angle(speed).max(0.15);
            let steer = (delta / max_lock).clamp(-1.0, 1.0);
            apply_steer_input(&mut car, steer, dt);

            // Gentle ~9.0 m/s (32 km/h) steady cruise — zero drifting, zero wheelspin
            let target_v = 9.0_f32;
            let err_v = target_v - speed;
            car.throttle = (0.14 + err_v * 0.14).clamp(0.0, 0.40);
            car.brake = (-err_v * 0.20).clamp(0.0, 0.50);
            car.handbrake = false;
            continue;
        }

        if autopilot.enabled {
            continue;
        }

        let allow_arrows = !editor.as_deref().is_some_and(|e| e.open);
        let mut input = 0.0_f32;
        if keyboard.pressed(KeyCode::KeyA)
            || (allow_arrows && keyboard.pressed(KeyCode::ArrowLeft))
        {
            input += 1.0;
        }
        if keyboard.pressed(KeyCode::KeyD)
            || (allow_arrows && keyboard.pressed(KeyCode::ArrowRight))
        {
            input -= 1.0;
        }
        // Keyboard and pad are both live; whichever asks for more wins. The
        // pad still goes through the same rate-limited rack as the keys.
        if pad.steer.abs() > input.abs() {
            input = pad.steer;
        }
        apply_steer_input(&mut car, input, dt);

        // Smooth analog-like pedal ramp so keyboard driving has progressive
        // throttle/brake modulation instead of brutal 0->100% instant lockups.
        // The pad triggers are already analog, so they pass straight through:
        // whichever of the ramped key and the trigger asks for more wins.
        let thr_target = if keyboard.pressed(KeyCode::KeyW)
            || (allow_arrows && keyboard.pressed(KeyCode::ArrowUp))
        {
            1.0_f32
        } else {
            0.0_f32
        };
        let thr_rate = if thr_target > car.throttle { 9.0 } else { 14.0 };
        car.throttle += (thr_target - car.throttle).clamp(-thr_rate * dt, thr_rate * dt);
        car.throttle = car.throttle.max(pad.throttle);

        let brk_target = if keyboard.pressed(KeyCode::KeyS)
            || (allow_arrows && keyboard.pressed(KeyCode::ArrowDown))
        {
            1.0_f32
        } else {
            0.0_f32
        };
        let brk_rate = if brk_target > car.brake { 8.5 } else { 15.0 };
        car.brake += (brk_target - car.brake).clamp(-brk_rate * dt, brk_rate * dt);
        car.brake = car.brake.max(pad.brake);
        car.handbrake = keyboard.pressed(KeyCode::Space) || pad.handbrake;
    }
}

// ---------------------------------------------------------------------------
// Camera Follow and Switch System
// ---------------------------------------------------------------------------

fn camera_switch_and_follow_system(
    mut commands: Commands,
    cam_mode: Res<CameraMode>,
    time: Res<Time>,
    car_query: Query<(&Transform, &Car), (Without<FollowCamera>, Without<HoodCamera>)>,
    mut hood_cam_query: Query<(Entity, &mut Camera), (With<HoodCamera>, Without<FollowCamera>)>,
    mut follow_cam_query: Query<
        (Entity, &mut Camera, &mut Transform),
        (With<FollowCamera>, Without<HoodCamera>),
    >,
) {
    let is_hood = *cam_mode == CameraMode::HoodWideAngle;

    for (entity, mut cam) in hood_cam_query.iter_mut() {
        cam.is_active = is_hood;
        if is_hood {
            commands.entity(entity).insert(IsDefaultUiCamera);
        } else {
            commands.entity(entity).remove::<IsDefaultUiCamera>();
        }
    }

    for (entity, mut cam, mut cam_trans) in follow_cam_query.iter_mut() {
        cam.is_active = !is_hood;
        if !is_hood {
            commands.entity(entity).insert(IsDefaultUiCamera);
            if let Ok((car_trans, car)) = car_query.get_single() {
                let (back_d, height, look_up) = car.chase_camera_offsets();
                let car_pos = car_trans.translation;
                let car_back = -(car_trans.rotation * Vec3::Z);
                let target_pos = car_pos + car_back * back_d + Vec3::new(0.0, height, 0.0);

                let dt = time.delta_seconds();
                cam_trans.translation = cam_trans.translation.lerp(target_pos, (8.0 * dt).min(1.0));
                cam_trans.look_at(car_pos + Vec3::new(0.0, look_up, 0.0), Vec3::Y);
            }
        } else {
            commands.entity(entity).remove::<IsDefaultUiCamera>();
        }
    }
}

fn screenshot_capture_system(
    mut cfg: ResMut<CaptureConfig>,
    main_window: Query<Entity, With<PrimaryWindow>>,
    mut screenshot_manager: ResMut<ScreenshotManager>,
    mut exit: EventWriter<AppExit>,
) {
    let Some(path) = cfg.screenshot_path.clone() else {
        return;
    };
    cfg.frame_count += 1;
    if !cfg.captured && cfg.frame_count >= cfg.capture_frame {
        if let Ok(win) = main_window.get_single() {
            let _ = screenshot_manager.save_screenshot_to_disk(win, path);
            cfg.captured = true;
        }
    } else if cfg.captured && cfg.frame_count >= cfg.capture_frame + 12 {
        exit.send(AppExit::Success);
    }
}
