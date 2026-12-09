//! `EngineSynth`: every voice, the mix busses and the output chain, driven by a
//! [`Params`] block per frame. Port of the audio half of `engine-sim.js`.
//!
//! Real-time safe: construction allocates (and does the slow derivations —
//! pulse calibration, muffler decorrelation), `update` and `render` never do.
//! Build it on a non-audio thread and move it across.

use crate::character::{CharacterModulator, ExhaustNoise, SubLayer};
use crate::combustion::{crank_ripple, Combustion, CombustionControl, CombustionSpec, MAX_OUTPUTS};
use crate::dsp::dynamics::Compressor;
use crate::dsp::reverb::Reverb;
use crate::dsp::{Biquad, Smooth, BLOCK};
use crate::exhaust::{ExhaustSystem, IntakeResonator};
use crate::fx::{safety_clip, CabinFilter, Dynamics, Eq, Space, Stereoizer, ToneStage};
use crate::layers::{Pop, TransientBank, TransmissionLayer, TurboLayer};
use crate::params::Params;
use crate::profiles::{EngineProfile, TurboConfig, VehicleProfile};
use crate::util::clamp;

/// Bus levels.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct Mix {
    pub exhaust: f64,
    pub intake: f64,
    pub transmission: f64,
    pub turbo: f64,
    pub transients: f64,
    pub sub: f64,
}

impl Default for Mix {
    fn default() -> Self {
        Mix { exhaust: 1.0, intake: 0.75, transmission: 0.45, turbo: 0.40, transients: 0.42, sub: 0.25 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Tone {
    /// 0..2: low shelf + body bump.
    pub rumble: f64,
    /// 0..2: how much top is left in.
    pub brightness: f64,
    /// 0..2: bass enhancer.
    pub punch: f64,
}

impl Default for Tone {
    fn default() -> Self {
        Tone { rumble: 1.0, brightness: 1.0, punch: 1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct Fx {
    pub reverb_mix: f64,
    pub reverb_size: f64,
    pub reverb_damping: f64,
    pub width: f64,
    /// How much of the pop/bang bank is sent through the exhaust pipes.
    pub pop_depth: f64,
    pub dynamics: f64,
}

impl Default for Fx {
    fn default() -> Self {
        Fx { reverb_mix: 0.14, reverb_size: 0.32, reverb_damping: 4200.0, width: 0.35, pop_depth: 1.05, dynamics: 1.0 }
    }
}

/// A complete sound: the engine and everything about how it is heard.
/// Serialises to the same JSON shape as the original's presets.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct SoundConfig {
    pub id: String,
    pub label: String,
    pub engine: EngineProfile,
    pub turbo: TurboConfig,
    pub mix: Mix,
    pub tone: Tone,
    pub eq: [f64; 5],
    pub fx: Fx,
    /// 0 = exterior, 1 = in the cabin.
    pub position: f64,
    pub volume: f64,
}

impl Default for SoundConfig {
    fn default() -> Self {
        SoundConfig::builtin("v8cross").unwrap()
    }
}

impl SoundConfig {
    pub fn builtin(engine_id: &str) -> Option<SoundConfig> {
        let engine = EngineProfile::builtin(engine_id)?;
        Some(SoundConfig {
            id: engine_id.to_string(),
            label: engine.label.clone(),
            engine,
            turbo: TurboConfig::default(),
            mix: Mix::default(),
            tone: Tone::default(),
            eq: [0.0; 5],
            fx: Fx::default(),
            position: 0.0,
            volume: 0.7,
        })
    }

    pub fn with_turbo(mut self, on: bool) -> Self {
        self.turbo.enabled = if on { 1.0 } else { 0.0 };
        self
    }

    pub fn turbo(&self) -> Option<&TurboConfig> {
        if self.turbo.is_enabled() {
            Some(&self.turbo)
        } else {
            None
        }
    }

    pub fn sanitise(&mut self) {
        self.engine.sanitise();
        self.volume = clamp(self.volume, 0.0, 1.0);
        self.position = clamp(self.position, 0.0, 1.0);
    }

    #[cfg(feature = "serde")]
    pub fn from_json(s: &str) -> Result<SoundConfig, serde_json::Error> {
        let mut c: SoundConfig = serde_json::from_str(s)?;
        c.sanitise();
        Ok(c)
    }

    #[cfg(feature = "serde")]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

/// Live performance inputs, all 0..1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct Inputs {
    /// Working against something (a climb, a trailer): more load at the same throttle.
    pub strain: f64,
    /// Active exhaust valve open.
    pub aggression: f64,
    /// Engine health: cycle variation and misfires.
    pub roughness: f64,
    /// Listener distance.
    pub distance: f64,
    /// Open road → tunnel.
    pub environment: f64,
}

pub struct EngineSynth {
    sr: f64,
    engine: EngineProfile,
    clock: u64,
    running_frames: u64,
    // voices
    combustion: Combustion,
    n_banks: usize,
    exhaust: ExhaustSystem,
    intake: IntakeResonator,
    transmission: TransmissionLayer,
    turbo: Option<TurboLayer>,
    transients: TransientBank,
    exhaust_noise: ExhaustNoise,
    sub: SubLayer,
    character: CharacterModulator,
    // exhaust shaping
    trem_base: Smooth,
    turbine: Biquad,
    turbine_db: Smooth,
    intake_trim: Smooth,
    pop_send: Smooth,
    // busses
    bus: [Smooth; 6],
    // output chain
    tone: ToneStage,
    cabin: CabinFilter,
    air: Biquad,
    air_f: Smooth,
    dist_gain: Smooth,
    eq: Eq,
    space: Space,
    reverb: Reverb,
    stereo: Stereoizer,
    dynamics: Dynamics,
    limiter: Compressor,
    master: Smooth,
    volume: f64,
    fade_in: u64,
    fade_len: u64,
    // per-frame state
    bark: f64,
    prev_load: f64,
    blk: usize,
    last: Params,
    config: SoundConfig,
}

const MIX_BUS: f64 = 0.95;

impl EngineSynth {
    /// `vehicle` supplies gear teeth and final drive for the gear whine.
    pub fn new(sample_rate: f64, config: &SoundConfig, vehicle: &VehicleProfile) -> Self {
        let sr = sample_rate;
        let mut cfg = config.clone();
        cfg.sanitise();
        let e = &cfg.engine;
        let spec = CombustionSpec::new(e);
        let n_banks = spec.outputs - 1;
        debug_assert!(spec.outputs <= MAX_OUTPUTS);
        let turbo = cfg.turbo().map(|t| TurboLayer::new(sr, e, t));
        let m = cfg.mix;
        let mut s = EngineSynth {
            sr,
            engine: e.clone(),
            clock: 0,
            running_frames: 0,
            combustion: Combustion::new(spec, sr),
            n_banks,
            exhaust: ExhaustSystem::new(sr, e),
            intake: IntakeResonator::new(sr, e),
            transmission: TransmissionLayer::new(sr, e, vehicle),
            turbo,
            transients: TransientBank::new(sr, e),
            exhaust_noise: ExhaustNoise::new(sr, e),
            sub: SubLayer::new(sr, e),
            character: CharacterModulator::new(sr),
            trem_base: Smooth::audio(1.0, 0.08, sr),
            turbine: Biquad::highshelf(sr, 700.0, 0.0),
            turbine_db: Smooth::ctl(0.0, 0.12, sr),
            intake_trim: Smooth::audio(1.0, 0.12, sr),
            pop_send: Smooth::audio(cfg.fx.pop_depth, 0.03, sr),
            bus: [m.exhaust, m.intake, m.transmission, m.turbo, m.transients, m.sub].map(|v| Smooth::audio(v, 0.03, sr)),
            tone: ToneStage::new(sr),
            cabin: CabinFilter::new(sr),
            air: Biquad::lowpass(sr, 18000f64.min(0.49 * sr), 0.5),
            air_f: Smooth::ctl(18000.0, 0.08, sr),
            dist_gain: Smooth::audio(1.0, 0.08, sr),
            eq: Eq::new(sr),
            space: Space::new(sr),
            reverb: Reverb::new(sr, cfg.fx.reverb_size, cfg.fx.reverb_mix),
            stereo: Stereoizer::new(sr, cfg.fx.width),
            dynamics: Dynamics::new(sr, cfg.fx.dynamics),
            limiter: Compressor::new(sr, -1.5, 20.0, 4.0, 0.004, 0.16),
            master: Smooth::audio(0.0, 0.05, sr),
            volume: cfg.volume,
            fade_in: 0,
            fade_len: (0.3 * sr) as u64,
            bark: 0.0,
            prev_load: 0.0,
            blk: 0,
            last: Params::default(),
            config: cfg.clone(),
        };
        s.apply_settings(&cfg);
        s
    }

    /// Everything that can change without rebuilding: mix, tone, EQ, FX,
    /// position, volume. (Engine or turbo changes need a new `EngineSynth`.)
    pub fn apply_settings(&mut self, c: &SoundConfig) {
        let m = c.mix;
        for (b, v) in self.bus.iter_mut().zip([m.exhaust, m.intake, m.transmission, m.turbo, m.transients, m.sub]) {
            b.set(clamp(v, 0.0, 2.0));
        }
        self.tone.set_rumble(clamp(c.tone.rumble, 0.0, 2.0));
        self.tone.set_brightness(clamp(c.tone.brightness, 0.0, 2.0));
        self.tone.bass.set_amount(0.15 * clamp(c.tone.punch, 0.0, 2.0));
        self.eq.set_gains(&c.eq);
        if (c.fx.reverb_size - self.reverb.size()).abs() > 1e-6 {
            self.reverb.set_size(c.fx.reverb_size);
        }
        self.reverb.set_mix(c.fx.reverb_mix);
        self.reverb.set_damping(c.fx.reverb_damping);
        self.stereo.set_width(c.fx.width);
        self.pop_send.set(clamp(c.fx.pop_depth, 0.0, 2.0));
        self.dynamics.set_amount(c.fx.dynamics);
        self.cabin.set_position(c.position);
        self.set_volume(c.volume);
        let keep_engine = self.config.engine.clone();
        let keep_turbo = self.config.turbo.clone();
        self.config = c.clone();
        self.config.engine = keep_engine;
        self.config.turbo = keep_turbo;
    }

    pub fn config(&self) -> &SoundConfig {
        &self.config
    }

    pub fn sample_rate(&self) -> f64 {
        self.sr
    }

    pub fn set_volume(&mut self, v: f64) {
        self.volume = clamp(v, 0.0, 1.0);
    }

    /// 0 = exterior, 1 = interior.
    pub fn set_position(&mut self, x: f64) {
        self.cabin.set_position(x);
        self.config.position = clamp(x, 0.0, 1.0);
    }

    /// Current turbo shaft speed as the sound hears it (0..1), if fitted.
    pub fn turbo_spool(&self) -> Option<f64> {
        self.turbo.as_ref().map(|t| t.spool)
    }

    /// Multiband gain reduction, dB per band (low, mid, high).
    pub fn reduction(&self) -> [f64; 3] {
        self.dynamics.reduction()
    }

    /// Combustion reports (exhaust pops) scheduled since the last call.
    pub fn take_pops(&mut self, out: &mut Vec<Pop>) {
        self.transients.take_pops(out);
    }

    /// Take over from `prev` without a start ramp, on the same clock (used when
    /// a rebuilt synth is cross-faded in).
    pub fn continue_from(&mut self, prev: &EngineSynth) {
        self.clock = prev.clock;
        self.fade_in = self.fade_len;
        self.master.jump(self.volume);
        let p = prev.last;
        self.update(&p, &Inputs::default());
    }

    /// Seconds of audio rendered so far.
    pub fn time(&self) -> f64 {
        self.clock as f64 / self.sr
    }

    /// Apply one frame of physics/telemetry. Call at the game's frame rate,
    /// before rendering that frame's audio.
    pub fn update(&mut self, raw: &Params, inputs: &Inputs) {
        let immediate = self.running_frames == 0;
        self.running_frames += 1;
        let mut p = *raw;
        // live inputs
        let strain = clamp(inputs.strain, 0.0, 1.0);
        let valve = clamp(inputs.aggression, 0.0, 1.0);
        let rough = clamp(inputs.roughness, 0.0, 1.0);
        p.strain = strain;
        p.valve = valve;
        p.rough = rough;
        if strain > 0.0 && !(p.overrun > 0.5) {
            p.load = clamp(p.load + (1.0 - p.load) * 0.55 * strain * p.throttle.max(0.25), 0.0, 1.0);
        }
        self.trem_base.set(1.0 + 0.4 * valve);
        let d = clamp(inputs.distance, 0.0, 1.0);
        self.air_f.set(18000.0 * 0.09f64.powf(d));
        self.dist_gain.set(1.0 / (1.0 + 2.6 * d));
        let env = clamp(inputs.environment, 0.0, 1.0);
        self.space.set_environment(env);
        self.reverb.set_extra(0.35 * d + 0.32 * env);

        // combustion drive
        if p.dt > 0.0 {
            let rise = (p.load - self.prev_load) / p.dt;
            self.bark = (self.bark * (-p.dt / 0.16).exp()).max(clamp(rise / 10.0, 0.0, 1.0));
        }
        self.prev_load = p.load;
        let x = clamp(p.load + 0.3 * self.bark, 0.0, 1.0);
        let ampl = (1.0 + 0.35 * self.bark)
            * (0.32 + 0.68 * x.powf(0.7))
            * (0.45 + 0.55 * clamp(p.rpm_norm, 0.0, 1.0))
            * (1.0 - 0.45 * clamp(p.overrun, 0.0, 1.0))
            * self.engine.voice;
        self.combustion.control(
            &CombustionControl {
                f0: clamp(p.f0, 0.02, 4000.0),
                load: x,
                amp: ampl,
                rough,
                ripple: crank_ripple(&self.engine, p.rpm, x),
                low: 1.0 - clamp(p.rpm_norm, 0.0, 1.0),
            },
            immediate,
        );

        let now = self.clock;
        if let Some(t) = &mut self.turbo {
            t.update(&p, now);
        }
        let turb = self.turbo.as_ref().map(|t| 0.55 + 0.45 * clamp(t.spool, 0.0, 1.0)).unwrap_or(0.0);
        self.turbine_db.set(-7.0 * turb);
        self.intake_trim.set(1.0 - 0.4 * turb);

        self.exhaust.update(&p);
        self.intake.update(&p);
        self.transmission.update(&p);
        self.transients.update(&p, now);
        self.exhaust_noise.update(&p);
        self.sub.update(&p);
        self.character.update(&p);
        self.last = p;
    }

    pub fn last_params(&self) -> &Params {
        &self.last
    }

    #[inline]
    fn block(&mut self) {
        crate::fx::block_all(&mut self.tone, &mut self.cabin, &mut self.eq);
        self.turbine.set_gain(self.turbine_db.tick());
        self.air.set_freq(clamp(self.air_f.tick(), 10.0, 0.49 * self.sr));
        self.blk = BLOCK;
    }

    /// One stereo sample.
    #[inline]
    pub fn next_frame(&mut self) -> (f64, f64) {
        if self.blk == 0 {
            self.block();
        }
        self.blk -= 1;
        let t = self.clock;
        self.clock += 1;

        let mut comb = [0.0; MAX_OUTPUTS];
        self.combustion.process(&mut comb);
        let (mech, pops) = self.transients.process(t);
        let (turbo_out, surge_send) = match &mut self.turbo {
            Some(tl) => {
                let o = tl.process(t);
                (o.out, o.surge_send)
            }
            None => (0.0, 0.0),
        };
        let shared = self.pop_send.tick() * pops + self.exhaust_noise.process() + surge_send;
        let mut bank_in = [0.0; MAX_OUTPUTS];
        for i in 0..self.n_banks {
            bank_in[i] = comb[i] + shared;
        }
        let ex = self.exhaust.process(&bank_in[..self.n_banks]);
        let ex = self.turbine.process(ex * (self.trem_base.tick() + self.character.process()));
        let intake = self.intake.process(comb[self.n_banks]) * self.intake_trim.tick();

        let b = &mut self.bus;
        let mix = ex * b[0].tick()
            + intake * b[1].tick()
            + self.transmission.process() * b[2].tick()
            + turbo_out * b[3].tick()
            + (mech + 0.75 * pops) * b[4].tick()
            + self.sub.process() * b[5].tick();

        let y = self.tone.process(mix * MIX_BUS);
        let y = self.cabin.process(y);
        let y = self.air.process(y) * self.dist_gain.tick();
        let y = self.eq.process(y);
        let y = self.space.process(y);
        let y = self.reverb.process(y);
        let (l, r) = self.stereo.process(y);
        let (l, r) = self.dynamics.process(l, r);
        let g = self.limiter.process(l.abs().max(r.abs()));
        // Master: the 0.3 s start ramp, then smoothed volume.
        self.master.set(self.volume);
        let mut m = self.master.tick();
        if self.fade_in < self.fade_len {
            m *= self.fade_in as f64 / self.fade_len as f64;
            self.fade_in += 1;
        }
        (safety_clip(l * g * m), safety_clip(r * g * m))
    }

    /// Render interleaved frames into `out` (`channels` = 1 or 2; more
    /// channels get L/R in the first two and silence after).
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let ch = channels.max(1);
        for frame in out.chunks_mut(ch) {
            let (l, r) = self.next_frame();
            match ch {
                1 => frame[0] = (0.5 * (l + r)) as f32,
                _ => {
                    frame[0] = l as f32;
                    frame[1] = r as f32;
                    for s in frame.iter_mut().skip(2) {
                        *s = 0.0;
                    }
                }
            }
        }
    }

    /// Render separate left/right buffers.
    pub fn render_planar(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (a, b) = self.next_frame();
            *l = a as f32;
            *r = b as f32;
        }
    }
}
