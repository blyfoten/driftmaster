mod physics;
mod track;
mod ui;

use bevy::prelude::*;
use bevy::render::camera::PerspectiveProjection;
use physics::*;
use track::setup_track;
use ui::{setup_ui, update_ui_system};

#[derive(Component)]
pub struct FollowCamera;

#[derive(Component)]
pub struct HoodCamera;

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
        .init_resource::<ImuSensorData>()
        .init_resource::<CameraMode>()
        .add_systems(Startup, (setup_track, setup_vehicle, setup_ui))
        .add_systems(
            Update,
            (
                vehicle_input_system,
                vehicle_physics_system,
                imu_sensor_system,
                camera_switch_and_follow_system,
                update_ui_system,
            ),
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
    let wheel_mesh = meshes.add(Cylinder::new(0.35, 0.28));
    let wheel_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.12, 0.12, 0.12),
        perceptual_roughness: 0.9,
        ..default()
    });

    // 4WD critically damped rally suspension configuration
    let rest_len = 0.62;
    let stiffness = 24_000.0;
    let damping = 4_500.0;
    let radius = 0.35;

    let wheel_configs = [
        // 0: Front-Left
        (Vec3::new(-1.02, 0.0, 1.35), true),
        // 1: Front-Right
        (Vec3::new(1.02, 0.0, 1.35), true),
        // 2: Rear-Left
        (Vec3::new(-1.02, 0.0, -1.35), false),
        // 3: Rear-Right
        (Vec3::new(1.02, 0.0, -1.35), false),
    ];

    let wheels = [
        Wheel { local_mount: wheel_configs[0].0, rest_length: rest_len, spring_stiffness: stiffness, damping, radius, is_front: wheel_configs[0].1, compression: 0.0, angular_rotation: 0.0 },
        Wheel { local_mount: wheel_configs[1].0, rest_length: rest_len, spring_stiffness: stiffness, damping, radius, is_front: wheel_configs[1].1, compression: 0.0, angular_rotation: 0.0 },
        Wheel { local_mount: wheel_configs[2].0, rest_length: rest_len, spring_stiffness: stiffness, damping, radius, is_front: wheel_configs[2].1, compression: 0.0, angular_rotation: 0.0 },
        Wheel { local_mount: wheel_configs[3].0, rest_length: rest_len, spring_stiffness: stiffness, damping, radius, is_front: wheel_configs[3].1, compression: 0.0, angular_rotation: 0.0 },
    ];

    // Spawn Vehicle Root on Start Grid
    let start_pos = Vec3::new(0.0, 0.65, -90.0);

    commands
        .spawn((
            PbrBundle {
                mesh: chassis_mesh,
                material: chassis_mat,
                transform: Transform::from_translation(start_pos),
                ..default()
            },
            Vehicle {
                mass: 1250.0,
                velocity: Vec3::ZERO,
                prev_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                steering_angle: 0.0,
                throttle: 0.0,
                brake: 0.0,
                handbrake: false,
                wheels,
                drive_torque: 8500.0, // Balanced, controllable rally power
                brake_torque: 14000.0,
            },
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
            for (i, &(mount, _)) in wheel_configs.iter().enumerate() {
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
            transform.translation = Vec3::new(0.0, 0.65, -90.0);
            transform.rotation = Quat::IDENTITY;
            car.velocity = Vec3::ZERO;
            car.prev_velocity = Vec3::ZERO;
            car.angular_velocity = Vec3::ZERO;
            car.steering_angle = 0.0;
            car.throttle = 0.0;
            car.brake = 0.0;
            car.handbrake = false;
            continue;
        }

        // Speed-sensitive steering: agile at low speeds, stable at high speeds
        let speed_mps = car.velocity.length();
        let speed_factor = (1.0 - (speed_mps / 50.0)).clamp(0.42, 1.0);
        let max_steer = 0.52 * speed_factor; // ~30 deg at low speed, ~13 deg at 100+ km/h

        let mut target_steer = 0.0;
        if keyboard.pressed(KeyCode::KeyA) || keyboard.pressed(KeyCode::ArrowLeft) {
            target_steer += max_steer;
        }
        if keyboard.pressed(KeyCode::KeyD) || keyboard.pressed(KeyCode::ArrowRight) {
            target_steer -= max_steer;
        }
        car.steering_angle += (target_steer - car.steering_angle) * (14.0 * dt).min(1.0);

        // Throttle & Brake
        let mut target_throttle = 0.0;
        let mut target_brake = 0.0;
        if keyboard.pressed(KeyCode::KeyW) || keyboard.pressed(KeyCode::ArrowUp) {
            target_throttle = 1.0;
        }
        if keyboard.pressed(KeyCode::KeyS) || keyboard.pressed(KeyCode::ArrowDown) {
            target_brake = 1.0;
        }
        car.throttle = target_throttle;
        car.brake = target_brake;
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
