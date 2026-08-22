//! The bridge between the engine-free core and Bevy's ECS.
//!
//! `driftmaster_core` knows nothing about components, resources or a render
//! world, so the wrapping happens here: newtypes to attach the ECS traits the
//! orphan rule stops us implementing on foreign types, and the systems that
//! drive the solver from frame time.

use bevy::prelude::*;
use std::f32::consts::PI;

use driftmaster_core::physics::{
    self, ImuSensorData, SurfaceType, Vehicle, GRAVITY, MAX_SUBSTEPS, PHYSICS_DT,
};
use driftmaster_core::track::Track;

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
pub fn wheel_visual_system(
    car_query: Query<&Car>,
    mut wheel_query: Query<(&VisualWheel, &mut Transform), Without<Car>>,
) {
    let Ok(car) = car_query.get_single() else {
        return;
    };

    // Cylinder base axis is Y; rotate 90 deg about Z so the axle lies along X.
    let base_orient = Quat::from_rotation_z(PI * 0.5);
    for (vis_wheel, mut w_transform) in wheel_query.iter_mut() {
        let wheel = &car.wheels[vis_wheel.wheel_index];
        w_transform.translation = Vec3::new(
            wheel.local_mount.x,
            wheel.local_mount.y - (wheel.rest_length - wheel.compression),
            wheel.local_mount.z,
        );
        w_transform.rotation = Quat::from_rotation_y(wheel.steer)
            * Quat::from_rotation_x(wheel.angular_rotation)
            * base_orient;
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
    }
}
