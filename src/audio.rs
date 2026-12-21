//! Live procedural engine sound for DriftMaster, powered by [`engine_sound`].
//!
//! Streams zero-allocation, lock-free waveguide exhaust + combustion + turbo +
//! gear-whine synthesis directly through Bevy 0.14's `bevy_audio` (`rodio`).
//! Driven purely by the vehicle's live powertrain telemetry (`rpm`, `throttle`,
//! `brake`, `gear`, `speed`, and wheel slip).
//!
//! Controls:
//! - `[E]`: Cycle engine presets (Boxer-4 Turbo WRC, Group B I5 Turbo, I4 2.0T, Flat-6, V8, V10, Rotary)
//! - `[U]`: Mute / unmute engine audio

use std::sync::{Arc, Mutex};

use bevy::audio::{AddAudioSource, Decodable, PlaybackSettings};
use bevy::prelude::*;
use driftmaster_core::physics::Vehicle;
use engine_sound::realtime::{self, SynthController, SynthRenderer};
use engine_sound::rodio_source::EngineSource;
use engine_sound::{
    GearboxKind, Inputs, SoundConfig, Telemetry as EngineTelemetry, TelemetryConfig,
    TelemetryDrive, VehicleProfile,
};

use crate::sim::{CameraMode, Car};

const SAMPLE_RATE: f64 = 48_000.0;
const DEFAULT_VOLUME: f64 = 0.78;

/// Curated rally & motorsport engine presets cycleable live with `[E]`.
const PRESETS: &[(&str, bool, &str)] = &[
    ("boxer4", true, "Boxer-4 Turbo (WRC)"),
    ("i5", true, "Inline-5 Turbo (Group B)"),
    ("i4", true, "Inline-4 2.0T (RX)"),
    ("flat6", false, "Flat-6 NA"),
    ("v8cross", false, "V8 Cross-Plane"),
    ("v10", false, "V10 NA"),
    ("rotary2", true, "Twin-Rotor Turbo"),
];

/// Bevy `Decodable` asset wrapping a single-use [`SynthRenderer`] stream.
#[derive(Asset, TypePath)]
struct EngineAudioAsset(Arc<Mutex<Option<SynthRenderer>>>);

impl Decodable for EngineAudioAsset {
    type DecoderItem = f32;
    type Decoder = EngineSource;

    fn decoder(&self) -> Self::Decoder {
        let ren = self
            .0
            .lock()
            .expect("engine audio lock poisoned")
            .take()
            .expect("EngineAudioAsset played more than once");
        EngineSource::new(ren)
    }
}

/// Game-thread handle driving the procedural engine synthesizer.
#[derive(Resource)]
pub struct EngineAudioState {
    ctl: Mutex<SynthController>,
    drive: TelemetryDrive,
    preset_idx: usize,
    muted: bool,
    last_cam_hood: bool,
}

impl EngineAudioState {
    pub fn preset_label(&self) -> &'static str {
        PRESETS[self.preset_idx].2
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }
}

fn build_sound_config(preset_idx: usize, veh_phys: &Vehicle, is_hood: bool) -> SoundConfig {
    let (id, turbo, _) = PRESETS[preset_idx];
    let pt = &veh_phys.powertrain;
    let mut sound = SoundConfig::builtin(id)
        .unwrap_or_else(|| SoundConfig::builtin("i4").unwrap())
        .with_turbo(turbo);
    // Match DriftMaster's exact engine RPM & torque scale
    sound.engine.idle_rpm = pt.idle_rpm as f64;
    sound.engine.redline_rpm = pt.redline_rpm as f64;
    sound.engine.peak_torque = pt.peak_torque as f64;
    sound.engine.peak_torque_rpm = pt.peak_torque_rpm as f64;
    sound.volume = DEFAULT_VOLUME;
    // Cabin/intake-forward in windshield cam, full booming tailpipe behind car in chase cam
    sound.position = if is_hood { 0.42 } else { 0.0 };
    sound
}

fn build_vehicle_profile(veh_phys: &Vehicle) -> VehicleProfile {
    let pt = &veh_phys.powertrain;
    let mut v = VehicleProfile::builtin("hatch").unwrap();
    v.final_drive = pt.final_drive as f64;
    v.gear_ratios = pt.gear_ratios[1..].iter().map(|&r| r as f64).collect();
    v.wheel_radius = veh_phys.wheels[0].radius as f64;
    v
}

fn build_telemetry_config(veh_phys: &Vehicle, sound: &SoundConfig) -> TelemetryConfig {
    let pt = &veh_phys.powertrain;
    TelemetryConfig {
        idle_rpm: pt.idle_rpm as f64,
        redline_rpm: pt.redline_rpm as f64,
        gear_ratios: pt.gear_ratios[1..].iter().map(|&r| r as f64).collect(),
        reverse_ratio: pt.gear_ratios[0] as f64,
        final_drive: pt.final_drive as f64,
        wheel_radius: veh_phys.wheels[0].radius as f64,
        gearbox: GearboxKind::Dct,
        shift_time_ms: 160.0,
        turbo: sound.turbo().cloned(),
        seed: 0xD21F_7001,
    }
}

pub struct EngineAudioPlugin;

impl Plugin for EngineAudioPlugin {
    fn build(&self, app: &mut App) {
        app.add_audio_source::<EngineAudioAsset>()
            .add_systems(Startup, setup_engine_audio)
            .add_systems(Update, update_engine_audio_system);
    }
}

fn setup_engine_audio(
    mut commands: Commands,
    mut assets: ResMut<Assets<EngineAudioAsset>>,
    cam_mode: Res<CameraMode>,
) {
    let default_car = Vehicle::rally_default();
    let is_hood = *cam_mode == CameraMode::HoodWideAngle;
    let preset_idx = 0usize;

    let sound = build_sound_config(preset_idx, &default_car, is_hood);
    let veh_prof = build_vehicle_profile(&default_car);
    let tcfg = build_telemetry_config(&default_car, &sound);
    let drive = TelemetryDrive::new(tcfg);

    let (ctl, ren) = realtime::channel(SAMPLE_RATE, sound, veh_prof);

    let handle = assets.add(EngineAudioAsset(Arc::new(Mutex::new(Some(ren)))));
    commands.spawn(AudioSourceBundle {
        source: handle,
        settings: PlaybackSettings::ONCE,
    });

    commands.insert_resource(EngineAudioState {
        ctl: Mutex::new(ctl),
        drive,
        preset_idx,
        muted: false,
        last_cam_hood: is_hood,
    });
}

fn update_engine_audio_system(
    time: Res<Time>,
    keyboard: Res<ButtonInput<KeyCode>>,
    cam_mode: Res<CameraMode>,
    car_query: Query<&Car>,
    mut audio: ResMut<EngineAudioState>,
) {
    let Ok(car) = car_query.get_single() else {
        return;
    };

    let is_hood = *cam_mode == CameraMode::HoodWideAngle;

    // [U] Mute / unmute engine audio
    if keyboard.just_pressed(KeyCode::KeyU) {
        audio.muted = !audio.muted;
        let vol = if audio.muted { 0.0 } else { DEFAULT_VOLUME };
        if let Ok(mut ctl) = audio.ctl.lock() {
            ctl.set_volume(vol);
        }
    }

    // [E] Cycle engine presets live (40 ms lock-free crossfade!)
    let mut preset_changed = false;
    if keyboard.just_pressed(KeyCode::KeyE) {
        audio.preset_idx = (audio.preset_idx + 1) % PRESETS.len();
        preset_changed = true;
    }

    if preset_changed || is_hood != audio.last_cam_hood {
        audio.last_cam_hood = is_hood;
        let mut sound = build_sound_config(audio.preset_idx, car, is_hood);
        if audio.muted {
            sound.volume = 0.0;
        }
        if preset_changed {
            audio.drive.set_turbo(sound.turbo().cloned());
        }
        if let Ok(mut ctl) = audio.ctl.lock() {
            ctl.set_sound(sound);
        }
    }

    let dt = (time.delta_seconds() as f64).clamp(1e-4, 0.1);
    let speed = car.velocity.length() as f64;
    let avg_wheel_slip = car
        .wheels
        .iter()
        .map(|w| w.slip_ratio.abs() as f64)
        .sum::<f64>()
        * 0.25;

    let (synth_rpm, synth_gear, synth_limiter) = if car.powertrain.is_electric {
        // Map 0..28,000 electric motor RPM cleanly into the synth's 950..7,200 rpm
        // turbine/whine sweep without hitting ICE rev-limiter cuts.
        let frac = (car.powertrain.rpm / car.powertrain.redline_rpm.max(1.0)).clamp(0.0, 1.0);
        (950.0 + frac as f64 * 6000.0, car.powertrain.gear.clamp(-1, 2), false)
    } else {
        (
            car.powertrain.rpm as f64,
            car.powertrain.gear,
            car.powertrain.rpm >= car.powertrain.redline_rpm - 60.0,
        )
    };

    let params = *audio.drive.step(&EngineTelemetry {
        dt,
        rpm: synth_rpm,
        throttle: car.throttle as f64,
        brake: car.brake as f64,
        gear: synth_gear,
        speed,
        clutch: None,
        limiter: Some(synth_limiter),
        wheel_slip: Some(avg_wheel_slip),
    });

    let inputs = Inputs {
        distance: if car.powertrain.is_electric {
            0.45
        } else if is_hood {
            0.04
        } else {
            0.16
        },
        aggression: if car.powertrain.is_electric { 0.35 } else { 0.72 },
        ..Inputs::default()
    };

    if let Ok(mut ctl) = audio.ctl.lock() {
        ctl.frame(&params, &inputs);
        ctl.poll();
    }
}
