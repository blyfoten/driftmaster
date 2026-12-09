//! `EngineSim`: the whole thing on one thread — our drivetrain driving our
//! synth. Good for offline rendering, tests, tools, and hosts that pull audio
//! from the same thread that steps the game. For a game with a separate audio
//! callback, see [`crate::realtime`].

use crate::gearbox::gear_vehicle;
use crate::layers::Pop;
use crate::params::Params;
use crate::physics::{Drivetrain, DrivetrainOptions, DrivetrainState};
use crate::profiles::VehicleProfile;
use crate::synth::{EngineSynth, Inputs, SoundConfig};

pub struct EngineSim {
    pub physics: Drivetrain,
    pub synth: EngineSynth,
    pub inputs: Inputs,
    sound: SoundConfig,
    vehicle: VehicleProfile,
    stock_gearing: bool,
    pending: f64,
    frame_dt: f64,
    sr: f64,
}

impl EngineSim {
    /// `sound` = engine + how it is heard; `vehicle` = the car it sits in.
    /// Gear ratios are redesigned for the engine unless `stock_gearing`.
    pub fn new(sample_rate: f64, sound: SoundConfig, vehicle: VehicleProfile, stock_gearing: bool) -> Self {
        let mut sound = sound;
        sound.sanitise();
        let geared = if stock_gearing { vehicle.clone() } else { gear_vehicle(&sound.engine, &vehicle) };
        let physics = Drivetrain::new(
            sound.engine.clone(),
            sound.turbo().cloned(),
            geared.clone(),
            DrivetrainOptions::default(),
        );
        let synth = EngineSynth::new(sample_rate, &sound, &geared);
        EngineSim {
            physics,
            synth,
            inputs: Inputs::default(),
            sound,
            vehicle,
            stock_gearing,
            pending: 0.0,
            frame_dt: 1.0 / 120.0,
            sr: sample_rate,
        }
    }

    /// Convenience: built-in engine and vehicle ids.
    pub fn builtin(sample_rate: f64, engine: &str, vehicle: &str, turbo: bool) -> Option<Self> {
        let sound = SoundConfig::builtin(engine)?.with_turbo(turbo);
        let v = VehicleProfile::builtin(vehicle)?;
        Some(Self::new(sample_rate, sound, v, false))
    }

    pub fn set_throttle(&mut self, v: f64) {
        self.physics.set_throttle(v);
    }
    pub fn set_brake(&mut self, v: f64) {
        self.physics.set_brake(v);
    }
    pub fn shift_up(&mut self) -> bool {
        self.physics.shift_up()
    }
    pub fn shift_down(&mut self) -> bool {
        self.physics.shift_down()
    }
    pub fn set_gear(&mut self, g: i32) -> bool {
        self.physics.set_gear(g)
    }
    pub fn set_auto_shift(&mut self, on: bool) {
        self.physics.set_auto_shift(on)
    }
    pub fn state(&self) -> DrivetrainState {
        self.physics.state()
    }
    pub fn params(&self) -> &Params {
        self.synth.last_params()
    }
    pub fn sound(&self) -> &SoundConfig {
        &self.sound
    }

    /// Physics frame length used while rendering (default 1/120 s).
    pub fn set_frame_rate(&mut self, hz: f64) {
        self.frame_dt = 1.0 / hz.clamp(20.0, 2000.0);
    }

    /// Step physics by `dt` and hand the frame to the synth.
    pub fn update(&mut self, dt: f64) {
        let p = *self.physics.step(dt);
        self.synth.update(&p, &self.inputs);
    }

    /// Render interleaved audio, stepping the physics at the frame rate as it goes.
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let ch = channels.max(1);
        let frames = out.len() / ch;
        let mut done = 0;
        while done < frames {
            if self.pending <= 0.0 {
                self.update(self.frame_dt);
                self.pending += self.frame_dt * self.sr;
            }
            let n = (self.pending.ceil() as usize).clamp(1, frames - done);
            self.synth.render(&mut out[done * ch..(done + n) * ch], ch);
            self.pending -= n as f64;
            done += n;
        }
    }

    /// Replace the sound (mix/tone/fx apply live; a different engine or turbo rebuilds the synth).
    pub fn set_sound(&mut self, mut sound: SoundConfig) {
        sound.sanitise();
        if sound.engine != self.sound.engine || sound.turbo != self.sound.turbo {
            let geared = if self.stock_gearing { self.vehicle.clone() } else { gear_vehicle(&sound.engine, &self.vehicle) };
            if sound.engine != self.sound.engine {
                self.physics.set_engine(sound.engine.clone(), sound.turbo().cloned());
                self.physics.set_vehicle(geared.clone());
            } else {
                self.physics.set_turbo(sound.turbo().cloned());
            }
            self.synth = EngineSynth::new(self.sr, &sound, &geared);
        } else {
            self.synth.apply_settings(&sound);
        }
        self.sound = sound;
    }

    pub fn take_pops(&mut self, out: &mut Vec<Pop>) {
        self.synth.take_pops(out);
    }
}
