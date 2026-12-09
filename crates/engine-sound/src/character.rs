//! The layers that stop it sounding like a synthesiser. Port of `character.js`.

use crate::dsp::{sin_cycles, Biquad, Brown, Phasor, SawOsc, Smooth, White, BLOCK};
use crate::params::Params;
use crate::profiles::EngineProfile;
use crate::util::clamp;

const TC: f64 = 0.02;

/// Broadband gas-flow noise, chopped at the bank pulse rate. Feeds the banks.
pub struct ExhaustNoise {
    sr: f64,
    pulse_order: f64,
    gain: f64,
    noise: White,
    hp: Biquad,
    peak: Biquad,
    body: Biquad,
    saw: SawOsc,
    level: Smooth,
    depth: Smooth,
    fire: Smooth,
    hp_f: Smooth,
    peak_f: Smooth,
    body_f: Smooth,
    blk: usize,
}

impl ExhaustNoise {
    pub fn new(sr: f64, p: &EngineProfile) -> Self {
        ExhaustNoise {
            sr,
            pulse_order: (p.cylinders as f64 / 2.0 / p.banks.len().max(1) as f64).max(0.5),
            gain: 1.0,
            noise: White::new(0x6c8e_9cf5),
            hp: Biquad::highpass(sr, 55.0, 1.0),
            peak: Biquad::peaking(sr, 140.0, 1.4, 7.0),
            body: Biquad::lowpass(sr, 900.0, 0.9),
            saw: SawOsc::default(),
            level: Smooth::audio(0.0, TC, sr),
            depth: Smooth::audio(0.0, TC, sr),
            fire: Smooth::audio(40.0, TC, sr),
            hp_f: Smooth::ctl(55.0, TC, sr),
            peak_f: Smooth::ctl(140.0, TC, sr),
            body_f: Smooth::ctl(900.0, TC, sr),
            blk: 0,
        }
    }

    pub fn update(&mut self, p: &Params) {
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let load = clamp(p.load, 0.0, 1.0);
        let overrun = clamp(p.overrun, 0.0, 1.0);
        let f0 = clamp(p.f0, 0.05, 4000.0);
        let fire = clamp(f0 * self.pulse_order * 2.0, 10.0, 6000.0);
        let flow = 0.30 + 0.70 * load;
        let lvl = self.gain * 0.28 * flow * (0.25 + 0.75 * rn) * (1.0 + 0.35 * overrun);
        self.level.set(lvl);
        self.fire.set(fire);
        self.depth.set((lvl * 0.85).min(lvl * (1.1 - 0.7 * rn)));
        self.peak_f.set(clamp(fire, 30.0, 2000.0));
        self.body_f.set(clamp(450.0 + 2600.0 * load + 1800.0 * rn, 120.0, 9000.0));
        self.hp_f.set(clamp(40.0 + 30.0 * rn, 20.0, 400.0));
    }

    #[inline]
    pub fn process(&mut self) -> f64 {
        if self.blk == 0 {
            self.hp.set_freq(self.hp_f.tick());
            self.peak.set_freq(self.peak_f.tick());
            self.body.set_freq(self.body_f.tick());
            self.blk = BLOCK;
        }
        self.blk -= 1;
        let s = self.body.process(self.peak.process(self.hp.process(self.noise.next())));
        let g = self.level.tick() + self.depth.tick() * self.saw.next(self.fire.tick(), self.sr);
        s * g
    }
}

/// A low sine at an octave-shifted firing order, gently saturated: the weight
/// a small speaker loses first.
pub struct SubLayer {
    sr: f64,
    order: f64,
    ph: Phasor,
    freq: Smooth,
    tone: Biquad,
    tone_f: Smooth,
    level: Smooth,
    gain: f64,
    blk: usize,
}

impl SubLayer {
    pub fn new(sr: f64, p: &EngineProfile) -> Self {
        let mut order = (p.cylinders as f64 / 4.0).max(0.5);
        let f_mid = ((p.idle_rpm + p.redline_rpm) / 2.0) / 120.0;
        while order * f_mid < 38.0 && order < 8.0 {
            order *= 2.0;
        }
        while order * f_mid > 85.0 && order > 0.5 {
            order /= 2.0;
        }
        SubLayer {
            sr,
            order,
            ph: Phasor::default(),
            freq: Smooth::audio(40.0, TC, sr),
            tone: Biquad::lowpass(sr, 220.0, 0.7),
            tone_f: Smooth::ctl(220.0, TC, sr),
            level: Smooth::audio(0.0, TC, sr),
            gain: 1.0,
            blk: 0,
        }
    }

    pub fn update(&mut self, p: &Params) {
        let f0 = clamp(p.f0, 0.05, 4000.0);
        let load = clamp(p.load, 0.0, 1.0);
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let overrun = clamp(p.overrun, 0.0, 1.0);
        self.freq.set(clamp(f0 * self.order, 12.0, 400.0));
        self.level.set(0.34 * (0.18 + 0.82 * load.powf(0.75)) * (1.0 - 0.45 * rn) * (1.0 - 0.6 * overrun));
        self.tone_f.set(clamp(150.0 + 260.0 * load, 80.0, 800.0));
    }

    #[inline]
    pub fn process(&mut self) -> f64 {
        if self.blk == 0 {
            self.tone.set_freq(self.tone_f.tick());
            self.blk = BLOCK;
        }
        self.blk -= 1;
        let x = sin_cycles(self.ph.step(self.freq.tick() / self.sr));
        let c = (1.8 * x).tanh() * 0.92 + 0.08 * (2.6 * x * x * x.signum()).tanh();
        self.tone.process(c) * self.level.tick() * self.gain
    }
}

/// Slow, irregular level wander on the exhaust (three incommensurate LFOs and
/// low-passed brown noise). With the event source only its tremolo is used.
pub struct CharacterModulator {
    sr: f64,
    lfo: [Phasor; 3],
    brown: Brown,
    rough_lp: Biquad,
    rough_f: Smooth,
    trem: Smooth,
    depth_gain: f64,
    blk: usize,
}

const LFO_HZ: [f64; 3] = [0.237, 1.703, 5.317];

impl CharacterModulator {
    pub fn new(sr: f64) -> Self {
        CharacterModulator {
            sr,
            lfo: [Phasor::default(); 3],
            brown: Brown::new(0x3c6e_f372),
            rough_lp: Biquad::lowpass(sr, 22.0, 1.0),
            rough_f: Smooth::ctl(22.0, 0.1, sr),
            trem: Smooth::audio(0.0, 0.08, sr),
            depth_gain: 0.10,
            blk: 0,
        }
    }

    pub fn update(&mut self, p: &Params) {
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let load = clamp(p.load, 0.0, 1.0);
        let lumpy = (1.0 - rn) * (1.0 - 0.55 * load);
        let r = clamp(p.rough, 0.0, 1.0);
        self.trem.set(0.2 * self.depth_gain * (0.2 + 0.8 * lumpy) * (1.0 + 1.5 * r));
        self.rough_f.set(clamp(8.0 + 40.0 * rn, 4.0, 200.0));
    }

    /// Tremolo offset to add to the exhaust gain this sample.
    #[inline]
    pub fn process(&mut self) -> f64 {
        if self.blk == 0 {
            self.rough_lp.set_freq(self.rough_f.tick());
            self.blk = BLOCK;
        }
        self.blk -= 1;
        let mut bus = 0.0;
        for (ph, hz) in self.lfo.iter_mut().zip(LFO_HZ) {
            bus += sin_cycles(ph.step(hz / self.sr)) / 3.0;
        }
        bus += 0.9 * self.rough_lp.process(self.brown.next());
        bus * self.trem.tick()
    }
}
