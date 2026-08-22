use bevy::prelude::*;
use crate::physics::{CameraMode, ImuSensorData};

#[derive(Component)]
pub struct TelemetryText;

#[derive(Component)]
pub struct ControlsHelpText;

pub fn setup_ui(mut commands: Commands) {
    // Cyber Telemetry HUD Box (Top-Left)
    commands.spawn((
        TextBundle::from_section(
            "Initializing 6-DOF IMU Telemetry...",
            TextStyle {
                font_size: 14.0,
                color: Color::srgb(0.0, 1.0, 0.45),
                ..default()
            },
        ).with_style(Style {
            position_type: PositionType::Absolute,
            top: Val::Px(16.0),
            left: Val::Px(16.0),
            padding: UiRect::all(Val::Px(12.0)),
            ..default()
        }),
        TelemetryText,
    ));

    // Controls Legend (Bottom-Left)
    commands.spawn((
        TextBundle::from_section(
            "[W / UP] Throttle  [S / DOWN] Brake/Rev  [A/D / LEFT/RIGHT] Steer\n[SPACE] Handbrake  [C] Toggle Camera (105 deg Hood / Chase)  [R] Reset Car",
            TextStyle {
                font_size: 13.0,
                color: Color::srgb(0.8, 0.85, 0.95),
                ..default()
            },
        ).with_style(Style {
            position_type: PositionType::Absolute,
            bottom: Val::Px(16.0),
            left: Val::Px(16.0),
            padding: UiRect::all(Val::Px(8.0)),
            ..default()
        }),
        ControlsHelpText,
    ));
}

pub fn update_ui_system(
    imu: Res<ImuSensorData>,
    cam_mode: Res<CameraMode>,
    mut query: Query<&mut Text, With<TelemetryText>>,
) {
    for mut text in query.iter_mut() {
        let mu = imu.current_surface.friction_coefficient();
        let cam_str = match *cam_mode {
            CameraMode::HoodWideAngle => "105 deg Hood Action Cam",
            CameraMode::ChaseOrbit => "Chase / Orbit Cam",
        };

        text.sections[0].value = format!(
            "+--------------------------------------------------------+\n\
             |       6-DOF IMU TELEMETRY (CENTER OF GRAVITY)          |\n\
             +--------------------------------------------------------+\n\
             | Specific Force Body Frame:                             |\n\
             |   Ax (Lateral)      : {:+6.2} m/s^2 ({:+4.2} G)          |\n\
             |   Ay (Vertical)     : {:+6.2} m/s^2                      |\n\
             |   Az (Longitudinal) : {:+6.2} m/s^2 ({:+4.2} G)          |\n\
             | Body Angular Rates (Gyro):                             |\n\
             |   Gx (Pitch Rate)   : {:+6.2} rad/s                     |\n\
             |   Gy (Yaw Rate)     : {:+6.2} rad/s                     |\n\
             |   Gz (Roll Rate)    : {:+6.2} rad/s                     |\n\
             +--------------------------------------------------------+\n\
             | POWERTRAIN:                                            |\n\
             |   Speed             : {:5.1} km/h                       |\n\
             |   Gear / Engine     : {:>2}   {:5.0} rpm                  |\n\
             |   Throttle / Brake  : {:3.0}% / {:3.0}%  {}\n\
             |   Steering          : {:+5.1} deg                        |\n\
             +--------------------------------------------------------+\n\
             | CHASSIS & TYRES:                                       |\n\
             |   Active Surface    : {:<22}             |\n\
             |   Surface Grip (mu) : {:.2}                               |\n\
             |   Body Slip Angle   : {:+5.1} deg                        |\n\
             |   Susp. Compression : FL:{:.2} FR:{:.2} RL:{:.2} RR:{:.2}|\n\
             |   Tyre Load (N)     : {:5.0} {:5.0} {:5.0} {:5.0}         |\n\
             |   Slip Angle (deg)  : {:+5.1} {:+5.1} {:+5.1} {:+5.1}     |\n\
             |   Slip Ratio        : {:+5.2} {:+5.2} {:+5.2} {:+5.2}     |\n\
             |   Camera Mode       : {:<22}             |\n\
             +--------------------------------------------------------+",
            imu.accel_body.x,
            imu.lateral_g,
            imu.accel_body.y,
            imu.accel_body.z,
            imu.longitudinal_g,
            imu.gyro_body.x,
            imu.gyro_body.y,
            imu.gyro_body.z,
            imu.speed_kmh,
            imu.gear,
            imu.engine_rpm,
            imu.throttle * 100.0,
            imu.brake * 100.0,
            if imu.handbrake { "[HANDBRAKE]" } else { "" },
            imu.steering_deg,
            imu.current_surface.label(),
            mu,
            imu.body_slip_deg,
            imu.suspension_compression[0],
            imu.suspension_compression[1],
            imu.suspension_compression[2],
            imu.suspension_compression[3],
            imu.wheel_load[0],
            imu.wheel_load[1],
            imu.wheel_load[2],
            imu.wheel_load[3],
            imu.slip_angle_deg[0],
            imu.slip_angle_deg[1],
            imu.slip_angle_deg[2],
            imu.slip_angle_deg[3],
            imu.slip_ratio[0],
            imu.slip_ratio[1],
            imu.slip_ratio[2],
            imu.slip_ratio[3],
            cam_str,
        );
    }
}
