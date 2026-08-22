use bevy::prelude::*;

/// Road surface types with specific friction coefficients and base colors.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum SurfaceType {
    #[default]
    Asphalt,
    Gravel,
    SnowIce,
}

impl SurfaceType {
    /// Peak friction coefficient (mu) for tire-surface interaction.
    pub fn friction_coefficient(&self) -> f32 {
        match self {
            SurfaceType::Asphalt => 1.05,
            SurfaceType::Gravel => 0.60,
            SurfaceType::SnowIce => 0.18,
        }
    }

    /// Primary visual color for rendering the road segment.
    #[allow(dead_code)]
    pub fn color(&self) -> Color {
        match self {
            SurfaceType::Asphalt => Color::srgb(0.16, 0.16, 0.18),
            SurfaceType::Gravel => Color::srgb(0.50, 0.38, 0.24),
            SurfaceType::SnowIce => Color::srgb(0.85, 0.92, 0.98),
        }
    }

    /// Descriptive surface label.
    pub fn label(&self) -> &'static str {
        match self {
            SurfaceType::Asphalt => "Asphalt (Dry Tarmac)",
            SurfaceType::Gravel => "Gravel (Loose Dirt)",
            SurfaceType::SnowIce => "Snow / Ice (Low Grip)",
        }
    }
}

/// Identifies a track segment for spatial queries and friction calculation.
#[derive(Component, Debug, Clone)]
#[allow(dead_code)]
pub struct TrackSegment {
    pub surface: SurfaceType,
    pub min_z: f32,
    pub max_z: f32,
}

/// Individual wheel state and suspension parameters.
#[derive(Debug, Clone)]
pub struct Wheel {
    pub local_mount: Vec3,
    pub rest_length: f32,
    pub spring_stiffness: f32,
    pub damping: f32,
    pub radius: f32,
    pub is_front: bool,
    pub compression: f32,
    pub angular_rotation: f32,
}

/// Main vehicle physics state (4WD with raycast suspension).
#[derive(Component, Debug)]
pub struct Vehicle {
    pub mass: f32,
    pub velocity: Vec3,
    pub prev_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub steering_angle: f32,
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,
    pub wheels: [Wheel; 4],
    pub drive_torque: f32,
    pub brake_torque: f32,
}

/// 6-DOF Virtual IMU sensor mounted at the vehicle's Center of Gravity (CG).
#[derive(Resource, Debug, Default)]
pub struct ImuSensorData {
    /// Specific force vector in body frame (m/s^2): Ax (Lateral), Ay (Vertical), Az (Longitudinal)
    pub accel_body: Vec3,
    /// Angular velocity rates in body frame (rad/s): Gx (Pitch rate), Gy (Yaw rate), Gz (Roll rate)
    pub gyro_body: Vec3,
    /// Vehicle forward speed in km/h
    pub speed_kmh: f32,
    /// Lateral acceleration in Gs
    pub lateral_g: f32,
    /// Longitudinal acceleration in Gs
    pub longitudinal_g: f32,
    /// Current surface under vehicle
    pub current_surface: SurfaceType,
    /// Individual suspension compressions [FL, FR, RL, RR]
    pub suspension_compression: [f32; 4],
}

/// Active camera mode (Wide-angle hood/bumper vs Chase camera).
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
    #[default]
    HoodWideAngle,
    ChaseOrbit,
}

#[derive(Component)]
pub struct VisualWheel {
    pub wheel_index: usize,
}

// ---------------------------------------------------------------------------
// Vehicle Physics System
// ---------------------------------------------------------------------------

pub fn vehicle_physics_system(
    time: Res<Time>,
    mut car_query: Query<(&mut Transform, &mut Vehicle)>,
    mut wheel_query: Query<(&VisualWheel, &mut Transform), Without<Vehicle>>,
) {
    let dt = time.delta_seconds();
    if dt <= 0.0 || dt > 0.1 {
        return;
    }

    let gravity = Vec3::new(0.0, -9.81, 0.0);

    for (mut transform, mut car) in car_query.iter_mut() {
        car.prev_velocity = car.velocity;

        // Query active surface friction at vehicle position
        let current_surface = crate::track::get_surface_at(transform.translation.x, transform.translation.z);
        let current_mu = current_surface.friction_coefficient();

        let car_steer = car.steering_angle;
        let car_handbrake = car.handbrake;
        let car_throttle = car.throttle;
        let car_brake = car.brake;

        // 4WD torque distribution: 45% Front, 55% Rear (Stable, controllable rally AWD)
        let total_drive = car_throttle * car.drive_torque;
        let brake_per_wheel = (car_brake * car.brake_torque) / 4.0;

        // Sub-stepping for rock-solid numerical stability and zero suspension jitter
        let substeps = 4;
        let dt_sub = dt / substeps as f32;

        for _sub in 0..substeps {
            let rotation = transform.rotation;
            let forward = rotation * Vec3::Z;
            let right = rotation * Vec3::X;
            let up = rotation * Vec3::Y;

            let mut total_force = car.mass * gravity;
            let mut total_torque = Vec3::ZERO;

            let car_pos = transform.translation;
            let car_vel = car.velocity;
            let car_ang_vel = car.angular_velocity;

            // 1. Suspension Compression Pass
            for i in 0..4 {
                let mount_world = transform.transform_point(car.wheels[i].local_mount);
                let ground_y = crate::track::get_track_height(mount_world.x, mount_world.z);
                let hit_distance = mount_world.y - car.wheels[i].radius - ground_y;
                let max_travel = car.wheels[i].rest_length;

                car.wheels[i].compression = if hit_distance < max_travel {
                    (max_travel - hit_distance).clamp(0.0, max_travel)
                } else {
                    0.0
                };
            }

            // Anti-Roll Bars (ARB) stabilize chassis roll in sharp corners
            let front_arb = (car.wheels[0].compression - car.wheels[1].compression) * 6000.0;
            let rear_arb = (car.wheels[2].compression - car.wheels[3].compression) * 5000.0;

            // 2. Wheel Forces & Traction Pass
            for i in 0..4 {
                let wheel = &mut car.wheels[i];
                let mount_world = transform.transform_point(wheel.local_mount);
                let wheel_velocity = car_vel + car_ang_vel.cross(mount_world - car_pos);

                if wheel.compression > 0.0 {
                    let susp_vel = wheel_velocity.dot(up);
                    let mut normal_force_mag = (wheel.compression * wheel.spring_stiffness - susp_vel * wheel.damping).max(0.0);

                    // Apply Anti-Roll Bar load transfer
                    if i == 0 { normal_force_mag = (normal_force_mag + front_arb).max(0.0); }
                    if i == 1 { normal_force_mag = (normal_force_mag - front_arb).max(0.0); }
                    if i == 2 { normal_force_mag = (normal_force_mag + rear_arb).max(0.0); }
                    if i == 3 { normal_force_mag = (normal_force_mag - rear_arb).max(0.0); }

                    let normal_force = up * normal_force_mag;

                    // Wheel steering orientation
                    let wheel_rot = if wheel.is_front {
                        Quat::from_axis_angle(up, car_steer)
                    } else {
                        Quat::IDENTITY
                    };
                    let wheel_forward = wheel_rot * forward;
                    let wheel_right = wheel_rot * right;

                    // Slip velocities along wheel coordinate axes
                    let slip_lon = wheel_velocity.dot(wheel_forward);
                    let slip_lat = wheel_velocity.dot(wheel_right);

                    // Update wheel spin visual
                    wheel.angular_rotation += (slip_lon / wheel.radius) * dt_sub;

                    // Peak friction budget (F_max = mu * F_N)
                    let max_traction = current_mu * normal_force_mag;

                    // Drive force based on front/rear torque bias (45% front, 55% rear)
                    let wheel_drive = if wheel.is_front {
                        total_drive * 0.45 * 0.5
                    } else {
                        total_drive * 0.55 * 0.5
                    };

                    // Longitudinal Force (Drive / Brake / Rolling resistance)
                    let mut f_lon = wheel_drive - brake_per_wheel * slip_lon.signum();
                    if car_handbrake && !wheel.is_front {
                        // Rear handbrake lockup
                        f_lon = -slip_lon.signum() * max_traction * 0.90;
                    } else if car_throttle == 0.0 && car_brake == 0.0 {
                        f_lon -= slip_lon * 25.0; // Gentle roll drag
                    }
                    f_lon = f_lon.clamp(-max_traction * 0.95, max_traction * 0.95);

                    // Dynamic Friction Circle: Available lateral traction is Pythagorean remainder
                    // When throttle is lifted, f_lon drops to 0, immediately surging available steering grip to 100%!
                    let avail_lat_traction = (max_traction * max_traction - f_lon * f_lon).max(0.0).sqrt();

                    // Responsive Cornering Stiffness with smooth saturation
                    let slip_angle = (-slip_lat).atan2(slip_lon.abs() + 0.4);
                    let cornering_sat = (slip_angle * 12.0).tanh();
                    let mut f_lat = avail_lat_traction * cornering_sat;

                    // Handbrake releases rear lateral grip for intentional drift initiation
                    if car_handbrake && !wheel.is_front {
                        f_lat *= 0.28;
                    }

                    // Vector friction circle safety clamping
                    let tire_force_mag = (f_lon * f_lon + f_lat * f_lat).sqrt();
                    if tire_force_mag > max_traction && tire_force_mag > 1e-4 {
                        let scale = max_traction / tire_force_mag;
                        f_lon *= scale;
                        f_lat *= scale;
                    }

                    let total_wheel_force = normal_force + (wheel_forward * f_lon) + (wheel_right * f_lat);

                    total_force += total_wheel_force;
                    total_torque += (mount_world - car_pos).cross(total_wheel_force);
                }
            }

            // Linear Motion Integration
            let linear_accel = total_force / car.mass;
            car.velocity += linear_accel * dt_sub;
            transform.translation += car.velocity * dt_sub;

            // Angular Motion Integration (Inertia Box Tensor with balanced rally stability)
            let w = 1.9; // width
            let h = 0.7; // height
            let l = 4.2; // length
            let inertia = Vec3::new(
                (car.mass / 12.0) * (h * h + l * l),
                (car.mass / 12.0) * (w * w + l * l) * 0.85, // Stable yaw inertia
                (car.mass / 12.0) * (w * w + h * h),
            );
            let angular_accel = total_torque / inertia;
            car.angular_velocity += angular_accel * dt_sub;
            car.angular_velocity *= (0.970_f32).powf(dt_sub * 60.0); // Natural stabilization damping

            let rot_delta = Quat::from_scaled_axis(car.angular_velocity * dt_sub);
            transform.rotation = (rot_delta * transform.rotation).normalize();

            // Smooth terrain safety buffer
            let ground_elevation = crate::track::get_track_height(transform.translation.x, transform.translation.z);
            if transform.translation.y < ground_elevation + 0.15 {
                transform.translation.y = ground_elevation + 0.15;
                car.velocity.y = car.velocity.y.max(0.0);
            }
        }
    }

    // Update child visual wheels positions & rotations
    for (vis_wheel, mut w_transform) in wheel_query.iter_mut() {
        for (_, car) in car_query.iter() {
            let wheel = &car.wheels[vis_wheel.wheel_index];
            // Compression translates wheel up/down from mount; axle center sits at -(rest_length - compression)
            let current_y = wheel.local_mount.y - (wheel.rest_length - wheel.compression);
            w_transform.translation = Vec3::new(wheel.local_mount.x, current_y, wheel.local_mount.z);

            // Steering and spin rotation
            // Cylinder base axis is Y; rotate 90 deg around Z so cylinder axle is along X
            let base_orient = Quat::from_rotation_z(1.5707963_f32);
            let steer_rot = if wheel.is_front {
                Quat::from_rotation_y(car.steering_angle)
            } else {
                Quat::IDENTITY
            };
            let spin_rot = Quat::from_rotation_x(wheel.angular_rotation);
            w_transform.rotation = steer_rot * spin_rot * base_orient;
        }
    }
}

// ---------------------------------------------------------------------------
// 6-DOF IMU Sensor System (Center of Gravity Body Frame)
// ---------------------------------------------------------------------------

pub fn imu_sensor_system(
    time: Res<Time>,
    car_query: Query<(&Transform, &Vehicle)>,
    mut sensor_data: ResMut<ImuSensorData>,
) {
    let dt = time.delta_seconds();
    if dt <= 0.0 {
        return;
    }

    for (transform, car) in car_query.iter() {
        let rotation = transform.rotation;
        let inv_rot = rotation.inverse();

        // Specific Force = a_linear - g_world (Standard strapdown accelerometer reading)
        let linear_accel_world = (car.velocity - car.prev_velocity) / dt;
        let gravity_world = Vec3::new(0.0, -9.81, 0.0);
        let specific_force_world = linear_accel_world - gravity_world;

        // Transform into local CG body frame: X = Right, Y = Up, Z = Forward
        sensor_data.accel_body = inv_rot * specific_force_world;
        sensor_data.gyro_body = inv_rot * car.angular_velocity;
        sensor_data.speed_kmh = car.velocity.length() * 3.6;
        sensor_data.lateral_g = sensor_data.accel_body.x / 9.81;
        sensor_data.longitudinal_g = sensor_data.accel_body.z / 9.81;

        // Track surface lookup
        sensor_data.current_surface = crate::track::get_surface_at(transform.translation.x, transform.translation.z);

        for i in 0..4 {
            sensor_data.suspension_compression[i] = car.wheels[i].compression;
        }
    }
}
