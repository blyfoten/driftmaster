//! The bridge between the engine-free core and Bevy's ECS.
//!
//! `driftmaster_core` knows nothing about components, resources or a render
//! world, so the wrapping happens here: newtypes to attach the ECS traits the
//! orphan rule stops us implementing on foreign types, and the systems that
//! drive the solver from frame time.

use bevy::prelude::*;

use driftmaster_core::physics::{
    self, ImuSensorData, SurfaceType, Vehicle, VehiclePreset, GRAVITY, MAX_SUBSTEPS, PHYSICS_DT,
};
use driftmaster_core::track::Track;

use crate::render::WorldAssets;

/// The car, as an entity component.
#[derive(Component, Deref, DerefMut)]
pub struct Car(pub Vehicle);

/// The circuit, as a resource.
#[derive(Resource, Deref)]
pub struct Circuit(pub Track);

/// Latest telemetry frame, as a resource.
#[derive(Resource, Deref, DerefMut, Default)]
pub struct Telemetry(pub ImuSensorData);

/// Which wheel a visual mesh belongs to.
#[derive(Component)]
pub struct VisualWheel {
    pub wheel_index: usize,
}

/// Marker on the visual chassis scene child so it rescales cleanly when switching
/// between 1:1 WRC Rallycross and 1:8 Traxxas Summit presets.
#[derive(Component)]
pub struct VisualChassis;

/// Currently selected vehicle preset (also configurable via `--vehicle summit` or `[T]`).
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ActiveVehiclePreset(pub VehiclePreset);

/// Marks a stretch of road with the surface it represents.
#[derive(Component, Debug, Clone)]
#[allow(dead_code)]
pub struct TrackSegment {
    pub surface: SurfaceType,
    pub min_z: f32,
    pub max_z: f32,
}

/// Active camera mode (wide-angle hood/bumper vs chase).
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
    #[default]
    HoodWideAngle,
    ChaseOrbit,
}

/// Identifies the currently loaded circuit (0 = default hand-authored circuit,
/// 1+ = procedurally generated seed).
#[derive(Resource, Debug, Clone)]
pub struct TrackState {
    pub seed: u64,
    pub label: String,
}

impl Default for TrackState {
    fn default() -> Self {
        Self {
            seed: 0,
            label: "Classic Mixed-Surface Rallycross".into(),
        }
    }
}

/// Dynamic surface plume particle (gravel dust, snow spray, or drift tyre smoke).
#[derive(Component)]
pub struct SurfacePlume {
    pub velocity: Vec3,
    pub age: f32,
    pub lifetime: f32,
    pub start_scale: f32,
    pub end_scale: f32,
}

/// Throttle timer for spawning wheel plumes at a steady cadence.
#[derive(Resource, Default)]
pub struct PlumeSpawner {
    pub timer: f32,
    pub seq: u32,
}

/// Runs the fixed-step solver from frame time.
///
/// Bevy's `Transform` carries a scale the solver has no use for, so the rigid
/// part is copied into the core's own transform for the sub-step loop and
/// written back once at the end - two copies per frame, not per sub-step.
pub fn vehicle_physics_system(
    time: Res<Time>,
    circuit: Res<Circuit>,
    mut car_query: Query<(&mut Transform, &mut Car)>,
) {
    let frame_dt = time.delta_seconds();
    if frame_dt <= 0.0 {
        return;
    }

    for (mut transform, mut car) in car_query.iter_mut() {
        let mut body = driftmaster_core::Transform {
            translation: transform.translation,
            rotation: transform.rotation,
        };

        car.accumulator = (car.accumulator + frame_dt).min(PHYSICS_DT * MAX_SUBSTEPS as f32);
        while car.accumulator >= PHYSICS_DT {
            car.accumulator -= PHYSICS_DT;
            physics::step(&mut car, &mut body, &circuit, PHYSICS_DT);
        }

        transform.translation = body.translation;
        transform.rotation = body.rotation;
    }
}

/// Drives the visual wheel meshes from the solver state.
///
/// The Sculta `rally_wheel.glb` asset is authored with its axle along +X, so
/// steering is a Y rotation and wheel spin is a direct X rotation.
pub fn wheel_visual_system(
    car_query: Query<&Car>,
    mut wheel_query: Query<(&VisualWheel, &mut Transform), (Without<Car>, Without<VisualChassis>)>,
    mut chassis_query: Query<&mut Transform, (With<VisualChassis>, Without<Car>, Without<VisualWheel>)>,
) {
    let Ok(car) = car_query.get_single() else {
        return;
    };

    let wheel_scale = car.wheel_visual_scale();
    for (vis_wheel, mut w_transform) in wheel_query.iter_mut() {
        let wheel = &car.wheels[vis_wheel.wheel_index];
        w_transform.translation = Vec3::new(
            wheel.local_mount.x,
            wheel.local_mount.y - (wheel.rest_length - wheel.compression),
            wheel.local_mount.z,
        );
        let camber_z = if wheel.is_left { -wheel.camber } else { wheel.camber };
        w_transform.rotation = Quat::from_rotation_y(wheel.steer)
            * Quat::from_rotation_z(camber_z)
            * Quat::from_rotation_x(wheel.angular_rotation);
        w_transform.scale = wheel_scale;
    }

    let chassis_scale = car.chassis_visual_scale();
    for mut ch_tf in chassis_query.iter_mut() {
        ch_tf.scale = chassis_scale;
    }
}

/// Spawns and animates gravel dust, snow spray, and asphalt drift smoke behind
/// slipping rear tyres.
pub fn surface_plume_system(
    mut commands: Commands,
    time: Res<Time>,
    circuit: Res<Circuit>,
    assets: Res<WorldAssets>,
    mut spawner: ResMut<PlumeSpawner>,
    car_query: Query<(&Transform, &Car)>,
    mut plumes: Query<(Entity, &mut Transform, &mut SurfacePlume), Without<Car>>,
) {
    let dt = time.delta_seconds();
    if dt <= 0.0 {
        return;
    }

    // Advance & despawn existing plumes
    for (entity, mut tf, mut p) in plumes.iter_mut() {
        p.age += dt;
        if p.age >= p.lifetime {
            commands.entity(entity).despawn();
            continue;
        }
        tf.translation += p.velocity * dt;
        p.velocity *= (-dt * 2.2).exp();
        p.velocity.y += 0.8 * dt;
        let t = p.age / p.lifetime;
        let s = p.start_scale + (p.end_scale - p.start_scale) * t;
        tf.scale = Vec3::splat(s);
    }

    // Emit new plumes from rear wheels (indices 2 & 3) when sliding or moving on loose surfaces
    spawner.timer += dt;
    if spawner.timer < 0.045 {
        return;
    }
    spawner.timer = 0.0;

    let Ok((car_tf, car)) = car_query.get_single() else {
        return;
    };
    let is_rc = car.preset == VehiclePreset::TraxxasSummit;
    let plume_scale = if is_rc { 0.28 } else { 1.0 };
    let speed = car.velocity.length();
    if speed < (if is_rc { 1.4 } else { 3.5 }) {
        return;
    }

    for wi in 0..4usize {
        let w = &car.wheels[wi];
        if !w.grounded {
            continue;
        }
        let contact_local = Vec3::new(
            w.local_mount.x,
            w.local_mount.y - (w.rest_length - w.compression) - w.radius * 0.72,
            w.local_mount.z - 0.18 * plume_scale,
        );
        let world_pos = car_tf.transform_point(contact_local);
        let surf = circuit.surface(world_pos.x, world_pos.z);

        let slip_intensity = w.slip_angle.abs() * 2.2 + w.slip_ratio.abs() * 1.6;
        let is_rear = !w.is_front;
        let emit = match surf {
            SurfaceType::Asphalt => {
                slip_intensity > (if is_rear { 0.42 } else { 0.58 }) || (is_rear && car.handbrake)
            }
            SurfaceType::Gravel => {
                (is_rear && speed > (if is_rc { 2.5 } else { 7.0 }))
                    || slip_intensity > (if is_rear { 0.24 } else { 0.34 })
            }
            SurfaceType::SnowIce => {
                (is_rear && speed > (if is_rc { 2.2 } else { 6.5 }))
                    || slip_intensity > (if is_rear { 0.20 } else { 0.30 })
            }
        };
        if !emit {
            continue;
        }

        spawner.seq = spawner.seq.wrapping_add(1);
        let jitter_x =
            (((spawner.seq.wrapping_mul(2654435761) >> 24) as f32 / 255.0 - 0.5) * 0.35)
                * plume_scale;
        let jitter_z =
            (((spawner.seq.wrapping_mul(1597334677) >> 24) as f32 / 255.0 - 0.5) * 0.35)
                * plume_scale;

        let mat = match surf {
            SurfaceType::Asphalt => assets.smoke_mat.clone(),
            SurfaceType::Gravel => assets.dust_mat.clone(),
            SurfaceType::SnowIce => assets.snow_mat.clone(),
        };

        let back = -(car_tf.rotation * Vec3::Z);
        let vel = car.velocity * 0.18
            + back * (2.2 * plume_scale)
            + Vec3::new(
                jitter_x,
                (1.35 + slip_intensity.min(1.5)) * plume_scale,
                jitter_z,
            );
        let start_s = (0.45 + slip_intensity.min(1.2) * 0.25).clamp(0.45, 0.95) * plume_scale;

        commands.spawn((
            PbrBundle {
                mesh: assets.smoke_mesh.clone(),
                material: mat,
                transform: Transform::from_translation(world_pos).with_scale(Vec3::splat(start_s)),
                ..default()
            },
            SurfacePlume {
                velocity: vel,
                age: 0.0,
                lifetime: match surf {
                    SurfaceType::Asphalt => 0.55,
                    SurfaceType::Gravel => 0.95,
                    SurfaceType::SnowIce => 0.75,
                },
                start_scale: start_s,
                end_scale: start_s * 3.4,
            },
        ));
    }
}

/// Samples the 6-DOF IMU at the centre of gravity.
pub fn imu_sensor_system(
    car_query: Query<(&Transform, &Car)>,
    circuit: Res<Circuit>,
    mut telemetry: ResMut<Telemetry>,
) {
    for (transform, car) in car_query.iter() {
        let inv_rot = transform.rotation.inverse();

        // Specific force = a - g, taken straight from the solver's force sum so
        // the trace is clean instead of being differentiated from velocity.
        let specific_force_world = car.linear_accel - Vec3::new(0.0, -GRAVITY, 0.0);

        telemetry.accel_body = inv_rot * specific_force_world;
        telemetry.gyro_body = inv_rot * car.angular_velocity;
        telemetry.speed_kmh = car.velocity.length() * 3.6;
        telemetry.lateral_g = telemetry.accel_body.x / GRAVITY;
        telemetry.longitudinal_g = telemetry.accel_body.z / GRAVITY;

        telemetry.current_surface =
            circuit.surface(transform.translation.x, transform.translation.z);

        for i in 0..4 {
            telemetry.suspension_compression[i] = car.wheels[i].compression;
            telemetry.wheel_load[i] = car.wheels[i].load;
            telemetry.slip_angle_deg[i] = car.wheels[i].slip_angle.to_degrees();
            telemetry.slip_ratio[i] = car.wheels[i].slip_ratio;
        }

        let body_vel = inv_rot * car.velocity;
        telemetry.body_slip_deg = if body_vel.length() > 0.5 {
            (-body_vel.x).atan2(body_vel.z).to_degrees()
        } else {
            0.0
        };

        telemetry.engine_rpm = car.powertrain.rpm;
        telemetry.gear = car.powertrain.gear_label();
        telemetry.throttle = car.throttle;
        telemetry.brake = car.brake;
        telemetry.handbrake = car.handbrake;
        telemetry.steering_deg = car.steering_angle.to_degrees();
        telemetry.boost_bar = car.powertrain.boost_bar;
        telemetry.preset = car.preset;
        telemetry.t_lock = car.powertrain.t_lock;
    }
}
