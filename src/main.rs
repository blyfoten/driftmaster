mod physics;
mod track;
mod ui;

use bevy::prelude::*;
use bevy::render::camera::PerspectiveProjection;
use physics::*;
use track::{setup_track, Track};
use ui::{setup_ui, update_ui_system};

#[derive(Component)]
pub struct FollowCamera;

#[derive(Component)]
pub struct HoodCamera;

/// Maximum road-wheel steer angle at parking speed (~34 deg).
const MAX_STEER_LOCK: f32 = 0.60;
/// Steering rack speed, rad/s of road-wheel angle.
const STEER_RATE: f32 = 2.6;
const STEER_RETURN_RATE: f32 = 4.5;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "DriftMaster: 4WD Rallycross - 6-DOF IMU Telemetry (Bevy)".into(),
                resolution: (1280.0_f32, 720.0_f32).into(),
                ..default()
            }),
            ..default()
        }))
        // The circuit is a plain resource, built before any system runs. Swapping
        // in a generated layout is now a one-line change here.
        .insert_resource(Track::default())
        .init_resource::<ImuSensorData>()
        .init_resource::<CameraMode>()
        .add_systems(Startup, (setup_track, setup_vehicle, setup_ui))
        .add_systems(
            Update,
            (
                vehicle_input_system,
                vehicle_physics_system,
                wheel_visual_system,
                imu_sensor_system,
                camera_switch_and_follow_system,
                update_ui_system,
            )
                .chain(),
        )
        .run();
}

// ---------------------------------------------------------------------------
// Vehicle Assembly & Multi-Camera Setup
// ---------------------------------------------------------------------------

fn setup_vehicle(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    track: Res<Track>,
) {
    // Rally Chassis (Body)
    let chassis_mesh = meshes.add(Cuboid::new(1.9, 0.55, 4.2));
    let chassis_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.88, 0.12, 0.15), // Rally Red
        metallic: 0.6,
        perceptual_roughness: 0.25,
        ..default()
    });

    // Cabin / Windshield
    let cabin_mesh = meshes.add(Cuboid::new(1.5, 0.5, 2.0));
    let cabin_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 0.12, 0.18),
        metallic: 0.8,
        perceptual_roughness: 0.15,
        ..default()
    });

    // Wheel geometry and material
    let vehicle = Vehicle::rally_default();
    let wheel_radius = vehicle.wheels[0].radius;
    let wheel_mesh = meshes.add(Cylinder::new(wheel_radius, 0.28));
    let wheel_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.12, 0.12, 0.12),
        perceptual_roughness: 0.9,
        ..default()
    });

    let wheel_mounts: [Vec3; 4] = [
        vehicle.wheels[0].local_mount,
        vehicle.wheels[1].local_mount,
        vehicle.wheels[2].local_mount,
        vehicle.wheels[3].local_mount,
    ];

    // Spawn Vehicle Root on Start Grid, just clear of the settled ride height
    let start_pos = Vec3::new(0.0, track.height(0.0, -90.0) + 0.55, -90.0);

    commands
        .spawn((
            PbrBundle {
                mesh: chassis_mesh,
                material: chassis_mat,
                transform: Transform::from_translation(start_pos),
                ..default()
            },
            vehicle,
        ))
        .with_children(|parent| {
            // Cabin
            parent.spawn(PbrBundle {
                mesh: cabin_mesh,
                material: cabin_mat,
                transform: Transform::from_xyz(0.0, 0.45, -0.2),
                ..default()
            });

            // 4 Visible Wheels (oriented with axle along X axis)
            let base_orient = Quat::from_rotation_z(1.5707963_f32);
            for (i, &mount) in wheel_mounts.iter().enumerate() {
                parent.spawn((
                    PbrBundle {
                        mesh: wheel_mesh.clone(),
                        material: wheel_mat.clone(),
                        transform: Transform::from_translation(mount).with_rotation(base_orient),
                        ..default()
                    },
                    VisualWheel { wheel_index: i },
                ));
            }

            // Wide-Angle Hood Camera (105° FOV)
            parent.spawn((
                Camera3dBundle {
                    projection: Projection::Perspective(PerspectiveProjection {
                        fov: 105.0_f32.to_radians(), // 105 degree wide action field of view
                        aspect_ratio: 16.0 / 9.0,
                        near: 0.05,
                        far: 1200.0,
                    }),
                    transform: Transform::from_xyz(0.0, 0.48, 1.5)
                        .looking_at(Vec3::new(0.0, 0.38, 12.0), Vec3::Y),
                    camera: Camera {
                        is_active: true,
                        order: 0,
                        ..default()
                    },
                    ..default()
                },
                HoodCamera,
            ));
        });

    // Orbit / Chase Camera
    commands.spawn((
        Camera3dBundle {
            projection: Projection::Perspective(PerspectiveProjection {
                fov: 70.0_f32.to_radians(),
                aspect_ratio: 16.0 / 9.0,
                near: 0.1,
                far: 1500.0,
            }),
            transform: Transform::from_xyz(0.0, 3.5, -102.0)
                .looking_at(start_pos + Vec3::new(0.0, 1.0, 0.0), Vec3::Y),
            camera: Camera {
                is_active: false,
                order: 1,
                ..default()
            },
            ..default()
        },
        FollowCamera,
    ));
}

// ---------------------------------------------------------------------------
// User Input System
// ---------------------------------------------------------------------------

fn vehicle_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut query: Query<(&mut Transform, &mut Vehicle)>,
    mut cam_mode: ResMut<CameraMode>,
    track: Res<Track>,
    time: Res<Time>,
) {
    let dt = time.delta_seconds();

    // Camera Mode Toggle
    if keyboard.just_pressed(KeyCode::KeyC) {
        *cam_mode = match *cam_mode {
            CameraMode::HoodWideAngle => CameraMode::ChaseOrbit,
            CameraMode::ChaseOrbit => CameraMode::HoodWideAngle,
        };
    }

    for (mut transform, mut car) in query.iter_mut() {
        // Reset Car
        if keyboard.just_pressed(KeyCode::KeyR) {
            transform.translation =
                Vec3::new(0.0, track.height(0.0, -90.0) + 0.55, -90.0);
            transform.rotation = Quat::IDENTITY;
            car.reset();
            continue;
        }

        // Speed-sensitive steering lock: full lock while manoeuvring, wound back
        // to a realistic road-wheel angle as speed builds.
        let speed_mps = car.velocity.length();
        let max_steer = MAX_STEER_LOCK / (1.0 + (speed_mps / 26.0).powf(1.5));

        let mut input = 0.0_f32;
        if keyboard.pressed(KeyCode::KeyA) || keyboard.pressed(KeyCode::ArrowLeft) {
            input += 1.0;
        }
        if keyboard.pressed(KeyCode::KeyD) || keyboard.pressed(KeyCode::ArrowRight) {
            input -= 1.0;
        }

        // Rate-limited steering, with a faster return to centre than turn-in -
        // that asymmetry is what makes catching a slide feel natural on a keyboard.
        let target = input * max_steer;
        let returning = target.abs() < car.steering_angle.abs()
            || target * car.steering_angle < 0.0;
        let rate = if returning { STEER_RETURN_RATE } else { STEER_RATE };
        let delta = (target - car.steering_angle).clamp(-rate * dt, rate * dt);
        car.steering_angle = (car.steering_angle + delta).clamp(-max_steer, max_steer);

        // Throttle & Brake
        car.throttle = if keyboard.pressed(KeyCode::KeyW) || keyboard.pressed(KeyCode::ArrowUp) {
            1.0
        } else {
            0.0
        };
        car.brake = if keyboard.pressed(KeyCode::KeyS) || keyboard.pressed(KeyCode::ArrowDown) {
            1.0
        } else {
            0.0
        };
        car.handbrake = keyboard.pressed(KeyCode::Space);
    }
}

// ---------------------------------------------------------------------------
// Camera Follow and Switch System
// ---------------------------------------------------------------------------

fn camera_switch_and_follow_system(
    cam_mode: Res<CameraMode>,
    time: Res<Time>,
    car_query: Query<&Transform, (With<Vehicle>, Without<FollowCamera>, Without<HoodCamera>)>,
    mut hood_cam_query: Query<&mut Camera, (With<HoodCamera>, Without<FollowCamera>)>,
    mut follow_cam_query: Query<(&mut Camera, &mut Transform), (With<FollowCamera>, Without<HoodCamera>)>,
) {
    let is_hood = *cam_mode == CameraMode::HoodWideAngle;

    for mut cam in hood_cam_query.iter_mut() {
        cam.is_active = is_hood;
    }

    for (mut cam, mut cam_trans) in follow_cam_query.iter_mut() {
        cam.is_active = !is_hood;

        if !is_hood {
            if let Ok(car_trans) = car_query.get_single() {
                let car_pos = car_trans.translation;
                let car_back = -(car_trans.rotation * Vec3::Z);
                let target_pos = car_pos + car_back * 7.5 + Vec3::new(0.0, 2.8, 0.0);

                let dt = time.delta_seconds();
                cam_trans.translation = cam_trans.translation.lerp(target_pos, (8.0 * dt).min(1.0));
                cam_trans.look_at(car_pos + Vec3::new(0.0, 0.8, 0.0), Vec3::Y);
            }
        }
    }
}
