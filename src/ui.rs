use bevy::prelude::*;
use driftmaster_core::physics::VehiclePreset;

use crate::audio::EngineAudioState;
use crate::sim::{CameraMode, Telemetry, TrackState};
use crate::vision_bridge::Autopilot;

#[derive(Component)]
pub struct TelemetryText;

#[derive(Component)]
pub struct ControlsHelpText;

pub fn setup_ui(mut commands: Commands) {
    // Semi-transparent dark backing panel behind the telemetry HUD for high
    // contrast over bright alpine sky and snowy sectors.
    commands
        .spawn(NodeBundle {
            style: Style {
                position_type: PositionType::Absolute,
                top: Val::Px(14.0),
                left: Val::Px(14.0),
                padding: UiRect::all(Val::Px(10.0)),
                ..default()
            },
            background_color: BackgroundColor(Color::srgba(0.03, 0.06, 0.10, 0.72)),
            ..default()
        })
        .with_children(|parent| {
            parent.spawn((
                TextBundle::from_section(
                    "Initializing 6-DOF IMU & Vision Telemetry...",
                    TextStyle {
                        font_size: 13.0,
                        color: Color::srgb(0.15, 0.98, 0.52),
                        ..default()
                    },
                ),
                TelemetryText,
            ));
        });

    // Controls Legend (Bottom-Left) with readable dark backing
    commands
        .spawn(NodeBundle {
            style: Style {
                position_type: PositionType::Absolute,
                bottom: Val::Px(14.0),
                left: Val::Px(14.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                ..default()
            },
            background_color: BackgroundColor(Color::srgba(0.03, 0.06, 0.10, 0.72)),
            ..default()
        })
        .with_children(|parent| {
            parent.spawn((
                TextBundle::from_section(
                    "[W/S] Throttle/Brake  [A/D] Steer  [SPACE] Handbrake  [R] Reset\n\
                     [TAB] Vehicle Setup Editor (CG, Roll Center, Clearance, Power F/R)\n\
                     [T] Switch Vehicle (WRC 1:1 / Traxxas Summit 1:8)  [G] Summit LO/HI  [L] T-Lock Diffs\n\
                     [P] Neural Pilot  [B] Vision Calib  [V] FSD Overlay  [C] Cam  [E] Sound  [U] Mute  [N/M] Track\n\
                     Pad: [LS] Steer  [RT/LT] Throttle/Brake  [A/RB] Handbrake  [Y] Cam  [View] Reset",
                    TextStyle {
                        font_size: 13.0,
                        color: Color::srgb(0.88, 0.92, 0.98),
                        ..default()
                    },
                ),
                ControlsHelpText,
            ));
        });
}

pub fn update_ui_system(
    imu: Res<Telemetry>,
    cam_mode: Res<CameraMode>,
    track_state: Res<TrackState>,
    autopilot: Res<Autopilot>,
    audio: Option<Res<EngineAudioState>>,
    mut query: Query<&mut Text, With<TelemetryText>>,
) {
    let mu = imu.current_surface.friction_coefficient();
    let cam_str = match *cam_mode {
        CameraMode::HoodWideAngle => "Windshield-Top FSD Cam",
        CameraMode::ChaseOrbit => "Chase / Orbit Cam",
    };
    let engine_str = match audio.as_deref() {
        Some(a) if a.is_muted() => format!("{} [MUTED]", a.preset_label()),
        Some(a) => a.preset_label().to_string(),
        None => "Off".to_string(),
    };
    let pilot_mode = if autopilot.calibration_sine_wave {
        "SINE-WAVE VISION CALIBRATION (CAM vs GT)"
    } else if autopilot.enabled {
        "NEURAL PPO PILOT (CAM + IMU + CAN, NO ESP)"
    } else {
        "MANUAL DRIVER  (press [P] AI / [B] Calib)"
    };
    let pt = &autopilot.pilot.telemetry;
    let drift_badge = if pt.handbrake_pulse {
        "[HB-DRIFT]"
    } else if pt.drifting {
        "[DRIFTING]"
    } else {
        ""
    };

    let drivetrain_badge = match imu.preset {
        VehiclePreset::RallycrossFullScale => {
            format!("Turbo Boost: {:4.2} bar", imu.boost_bar)
        }
        VehiclePreset::TraxxasSummit => format!(
            "VESC BL | T-Lock: {}",
            if imu.t_lock { "LOCKED" } else { "OPEN" }
        ),
    };

    for mut text in query.iter_mut() {
        text.sections[0].value = format!(
            "+--------------------------------------------------------+\n\
             |   DRIFTMASTER  |  {:<36} |\n\
             |   CAR : {:<46} |\n\
             |   MODE: {:<46} |\n\
             +--------------------------------------------------------+\n\
             | 6-DOF IMU (CENTER OF GRAVITY):                         |\n\
             |   Accel  Ax:{:+5.2}  Ay:{:+5.2}  Az:{:+5.2} m/s^2         |\n\
             |   G-Load Lat:{:+4.2}G  Lon:{:+4.2}G                     |\n\
             |   Gyro   Gx:{:+5.2}  Gy:{:+5.2}  Gz:{:+5.2} rad/s         |\n\
             +--------------------------------------------------------+\n\
             | VEHICLE & POWERTRAIN:                                  |\n\
             |   Speed / Gear   : {:5.1} km/h   Gear {:>2} ({:5.0} rpm)  |\n\
             |   Drivetrain     : {:<35} |\n\
             |   Pedals / Steer : T:{:3.0}% B:{:3.0}%  Steer:{:+5.1} deg |\n\
             |   Surface / Slip : {:<19}  Slip:{:+5.1} deg|\n\
             |   Grip (mu) / Cam: {:.2}  |  {:<25} |\n\
             |   Engine Audio   : {:<35} |\n\
             +--------------------------------------------------------+\n\
             | VISION + IMU PILOT PERCEPTION (ZERO MAP ACCESS):       |\n\
             |   Vision Lock    : {:<5} (vis {:3.0}%, cam frames: {:>4}) |\n\
             |   VIO Est Speed  : {:5.1} km/h (tgt {:5.1}) flow:{:.2}  |\n\
             |   VIO Est Slip   : {:+5.1} deg (des {:+5.1}) {:<10} |\n\
             |   Road Offset / K: {:+5.2} m   peak K:{:+.4} /m        |\n\
             |   Perceived Surf : {:<11} -> ahead: {:<11}      |\n\
             +--------------------------------------------------------+",
            track_state.label,
            imu.preset.label(),
            pilot_mode,
            imu.accel_body.x,
            imu.accel_body.y,
            imu.accel_body.z,
            imu.lateral_g,
            imu.longitudinal_g,
            imu.gyro_body.x,
            imu.gyro_body.y,
            imu.gyro_body.z,
            imu.speed_kmh,
            imu.gear,
            imu.engine_rpm,
            drivetrain_badge,
            imu.throttle * 100.0,
            imu.brake * 100.0,
            imu.steering_deg,
            imu.current_surface.label(),
            imu.body_slip_deg,
            mu,
            cam_str,
            engine_str,
            if pt.vision_valid { "LOCK" } else { "LOST" },
            pt.vision_visibility * 100.0,
            autopilot.frames_received,
            pt.est_speed_kmh,
            pt.target_speed_kmh,
            pt.flow_confidence,
            pt.est_slip_deg,
            pt.desired_slip_deg,
            drift_badge,
            pt.road_offset_m,
            pt.peak_curvature,
            format!("{:?}", pt.near_surface),
            format!("{:?}", pt.ahead_surface),
        );
    }
}
