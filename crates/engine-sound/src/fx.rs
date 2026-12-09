//! Output stage: tone, cabin, EQ, space, widener, multiband dynamics, limiter,
//! safety clipper. Port of `fx.js`, the CabinFilter from `resonators.js`, and
//! the master chain built in `engine-sim.js`.

use crate::dsp::dynamics::Compressor;
use crate::dsp::{Biquad, DelayLine, FilterKind, Lr4, Smooth, BLOCK, BUTTERWORTH_Q_DB};
use crate::util::{clamp, db_to_gain};

// ---------------------------------------------------------------------------

pub const EQ_BANDS: [(f64, FilterKind, f64, &str); 5] = [
    (60.0, FilterKind::Lowshelf, 1.0, "sub"),
    (200.0, FilterKind::Peaking, 0.9, "body"),
    (800.0, FilterKind::Peaking, 1.0, "honk"),
    (2500.0, FilterKind::Peaking, 0.9, "rasp"),
    (8000.0, FilterKind::Highshelf, 1.0, "air"),
];

pub struct Eq {
    bands: [Biquad; 5],
    gains: [Smooth; 5],
    flat: bool,
}

impl Eq {
    pub fn new(sr: f64) -> Self {
        Eq {
            bands: EQ_BANDS.map(|(f, k, q, _)| Biquad::new(k, sr, f, q, 0.0)),
            gains: [Smooth::ctl(0.0, 0.03, sr); 5],
            flat: true,
        }
    }
    pub fn set_gains(&mut self, g: &[f64; 5]) {
        for (s, &v) in self.gains.iter_mut().zip(g) {
            s.set(clamp(v, -18.0, 18.0));
        }
    }
    pub fn gains(&self) -> [f64; 5] {
        [0, 1, 2, 3, 4].map(|i| self.gains[i].target)
    }
    #[inline]
    pub fn block(&mut self) {
        self.flat = true;
        for (b, s) in self.bands.iter_mut().zip(self.gains.iter_mut()) {
            let g = s.tick();
            b.set_gain(g);
            if g.abs() > 1e-4 || s.target.abs() > 1e-4 {
                self.flat = false;
            }
        }
    }
    #[inline(always)]
    pub fn process(&mut self, mut x: f64) -> f64 {
        if self.flat {
            return x;
        }
        for b in &mut self.bands {
            x = b.process(x);
        }
        x
    }
}

// ---------------------------------------------------------------------------

/// Interior/exterior perspective: cabin boom, panel drumming, glass/seal
/// low-pass, loss of air.
pub struct CabinFilter {
    ext_lp: f64,
    int_lp: f64,
    boom: Biquad,
    panel: Biquad,
    lp: Biquad,
    shelf: Biquad,
    x: Smooth,
    trim: Smooth,
    bypass: bool,
}

impl CabinFilter {
    pub fn new(sr: f64) -> Self {
        let f_max = (0.49 * sr).min(20000.0);
        let ext_lp = 17000f64.min(f_max);
        CabinFilter {
            ext_lp,
            int_lp: 1050.0,
            boom: Biquad::peaking(sr, 62.0, 3.2, 0.0),
            panel: Biquad::peaking(sr, 155.0, 2.4, 0.0),
            lp: Biquad::lowpass(sr, ext_lp, 0.6),
            shelf: Biquad::highshelf(sr, 3200.0, 0.0),
            x: Smooth::ctl(0.0, 0.05, sr),
            trim: Smooth::audio(1.0, 0.05, sr),
            bypass: false,
        }
    }
    pub fn set_position(&mut self, x: f64) {
        let x = clamp(x, 0.0, 1.0);
        self.x.set(x);
        self.trim.set(clamp(db_to_gain(-4.5 * x), 0.05, 1.0));
    }
    pub fn position(&self) -> f64 {
        self.x.target
    }
    #[inline]
    pub fn block(&mut self) {
        let x = self.x.tick();
        self.boom.set_gain(6.5 * x);
        self.panel.set_gain(3.5 * x);
        self.lp.set_freq(self.ext_lp * (self.int_lp / self.ext_lp).powf(x));
        self.shelf.set_gain(-11.0 * x);
        self.bypass = false;
    }
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let _ = self.bypass;
        let y = self.shelf.process(self.lp.process(self.panel.process(self.boom.process(x))));
        y * self.trim.tick()
    }
}

// ---------------------------------------------------------------------------

/// Sub-harmonic weight: band below 140 Hz, saturated for harmonics a small
/// speaker can reproduce, band-limited back to 90-420 Hz.
pub struct BassEnhancer {
    lp: Lr4,
    hp: Biquad,
    lp3: Biquad,
    amount: Smooth,
}

impl BassEnhancer {
    pub fn new(sr: f64) -> Self {
        BassEnhancer {
            lp: Lr4::lowpass(sr, 140.0),
            hp: Biquad::highpass(sr, 90.0, 0.7),
            lp3: Biquad::lowpass(sr, 420.0, 0.6),
            amount: Smooth::audio(0.15, 0.05, sr),
        }
    }
    pub fn set_amount(&mut self, v: f64) {
        self.amount.set(clamp(v, 0.0, 2.0));
    }
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let u = clamp(self.lp.process(x) * 2.2, -4.0, 4.0);
        let t = u.tanh();
        // Low band only, well under Nyquist: no anti-aliasing needed.
        let y = t + 0.45 * t * t;
        self.lp3.process(self.hp.process(y)) * self.amount.tick()
    }
}

// ---------------------------------------------------------------------------

/// Enclosure: two short, damped feedback delays (tunnel / walls flutter).
pub struct Space {
    loops: [(DelayLine, usize, Biquad, Biquad, Smooth, Smooth); 2],
    env: f64,
    active: bool,
}

impl Space {
    pub fn new(sr: f64) -> Self {
        let mk = |t: f64, lpf: f64| {
            (
                DelayLine::new((0.2 * sr) as usize),
                (t * sr).round() as usize,
                Biquad::lowpass(sr, lpf, 0.5),
                Biquad::highpass(sr, 70.0, 0.5),
                Smooth::audio(0.0, 0.08, sr),
                Smooth::audio(0.0, 0.08, sr),
            )
        };
        Space { loops: [mk(0.037, 2600.0), mk(0.061, 1900.0)], env: -1.0, active: false }
    }
    pub fn set_environment(&mut self, e: f64) {
        let e = clamp(e, 0.0, 1.0);
        if (e - self.env).abs() < 1e-3 {
            return;
        }
        self.env = e;
        for (i, l) in self.loops.iter_mut().enumerate() {
            l.4.set(0.52 * e);
            l.5.set(if i == 1 { 0.30 } else { 0.38 } * e);
        }
        if e > 0.0 {
            self.active = true;
        }
    }
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        if !self.active {
            return x;
        }
        let mut y = x;
        let mut alive = false;
        for l in &mut self.loops {
            let fb = l.4.tick();
            let wet = l.5.tick();
            let h = l.3.process(l.2.process(l.0.read_int(l.1)));
            l.0.write(x + fb * h);
            y += wet * h;
            alive |= wet > 1e-6 || l.5.target > 0.0 || h.abs() > 1e-9;
        }
        self.active = alive;
        y
    }
}

// ---------------------------------------------------------------------------

/// Mono → stereo: delayed, darkened copy added to L and subtracted from R.
pub struct Stereoizer {
    sr: f64,
    delay: DelayLine,
    d: Smooth,
    tilt: Biquad,
    g: Smooth,
    width: f64,
}

impl Stereoizer {
    pub fn new(sr: f64, width: f64) -> Self {
        let mut s = Stereoizer {
            sr,
            delay: DelayLine::new((0.08 * sr) as usize),
            d: Smooth::audio(0.016 * sr, 0.05, sr),
            tilt: Biquad::highshelf(sr, 1800.0, -3.0),
            g: Smooth::audio(0.0, 0.03, sr),
            width: 0.0,
        };
        s.set_width(width);
        s.d.jump(s.d.target);
        s.g.jump(s.g.target);
        s
    }
    pub fn set_width(&mut self, w: f64) -> f64 {
        self.width = clamp(w, 0.0, 1.0);
        self.g.set(self.width * 0.85);
        self.d.set((0.008 + 0.018 * self.width) * self.sr);
        self.width
    }
    pub fn width(&self) -> f64 {
        self.width
    }
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> (f64, f64) {
        let s = self.tilt.process(self.delay.read(self.d.tick())) * self.g.tick();
        self.delay.write(x);
        (x + s, x - s)
    }
}

// ---------------------------------------------------------------------------

struct Band {
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    knee: f64,
    makeup: f64,
}

const DYN_BANDS: [Band; 3] = [
    Band { threshold: -16.0, ratio: 2.6, attack: 0.018, release: 0.26, knee: 10.0, makeup: 1.10 },
    Band { threshold: -18.0, ratio: 2.0, attack: 0.022, release: 0.20, knee: 14.0, makeup: 2.12 },
    Band { threshold: -24.0, ratio: 3.0, attack: 0.003, release: 0.12, knee: 8.0, makeup: 0.90 },
];

/// Three-band compressor on LR4 crossovers at 220 Hz and 2 kHz, stereo-linked.
pub struct Dynamics {
    // per channel: low LP x2, mid HP x2 + LP x2, high HP x2
    filt: [[Lr4; 4]; 2],
    comp: [Compressor; 3],
    makeup: [Smooth; 3],
    amount: f64,
}

impl Dynamics {
    pub fn new(sr: f64, amount: f64) -> Self {
        let ch = || [Lr4::lowpass(sr, 220.0), Lr4::highpass(sr, 220.0), Lr4::lowpass(sr, 2000.0), Lr4::highpass(sr, 2000.0)];
        let mut d = Dynamics {
            filt: [ch(), ch()],
            comp: [0, 1, 2].map(|i| {
                let b = &DYN_BANDS[i];
                Compressor::new(sr, b.threshold, b.ratio, b.knee, b.attack, b.release)
            }),
            makeup: [Smooth::audio(1.0, 0.05, sr); 3],
            amount: 1.0,
        };
        d.set_amount(amount);
        for m in &mut d.makeup {
            m.jump(m.target);
        }
        d
    }
    pub fn set_amount(&mut self, a: f64) -> f64 {
        self.amount = clamp(a, 0.0, 1.0);
        for i in 0..3 {
            let b = &DYN_BANDS[i];
            self.comp[i].threshold = clamp(b.threshold * self.amount, -100.0, 0.0);
            self.makeup[i].set(1.0 + (b.makeup - 1.0) * self.amount);
        }
        self.amount
    }
    pub fn amount(&self) -> f64 {
        self.amount
    }
    /// Gain reduction per band, dB.
    pub fn reduction(&self) -> [f64; 3] {
        [self.comp[0].reduction(), self.comp[1].reduction(), self.comp[2].reduction()]
    }
    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        let mut bands = [[0.0; 3]; 2];
        for (c, x) in [l, r].into_iter().enumerate() {
            let f = &mut self.filt[c];
            let low = f[0].process(x);
            let m1 = f[1].process(x);
            let mid = f[2].process(m1);
            let high = f[3].process(x);
            bands[c] = [low, mid, high];
        }
        let (mut ol, mut or) = (0.0, 0.0);
        for i in 0..3 {
            let peak = bands[0][i].abs().max(bands[1][i].abs());
            let g = self.comp[i].process(peak) * self.makeup[i].tick();
            ol += bands[0][i] * g;
            or += bands[1][i] * g;
        }
        (ol, or)
    }
}

// ---------------------------------------------------------------------------

/// Final transparent safety: linear to 0.6, soft to a 0.99 ceiling.
#[inline(always)]
pub fn safety_clip(x: f64) -> f64 {
    const LIN: f64 = 0.6;
    const ROOM: f64 = 0.99 - LIN;
    let x = clamp(x, -4.0, 4.0);
    let a = x.abs();
    if a <= LIN {
        x
    } else {
        (LIN + ROOM * ((a - LIN) / ROOM).tanh()).copysign(x)
    }
}

// ---------------------------------------------------------------------------

/// Tone stage after the mix bus: infrasonic LR4 HP, bass enhancer, rumble
/// shelf, body bump, presence dip, air cut.
pub struct ToneStage {
    infra: [Biquad; 2],
    pub bass: BassEnhancer,
    rumble: Biquad,
    body: Biquad,
    presence: Biquad,
    air_cut: Biquad,
    rumble_db: Smooth,
    body_db: Smooth,
    air_db: Smooth,
}

impl ToneStage {
    pub fn new(sr: f64) -> Self {
        ToneStage {
            infra: [Biquad::highpass(sr, 36.0, BUTTERWORTH_Q_DB), Biquad::highpass(sr, 36.0, BUTTERWORTH_Q_DB)],
            bass: BassEnhancer::new(sr),
            rumble: Biquad::lowshelf(sr, 145.0, 2.0),
            body: Biquad::peaking(sr, 78.0, 1.0, 1.5),
            presence: Biquad::peaking(sr, 3000.0, 0.85, -1.5),
            air_cut: Biquad::highshelf(sr, 2900.0, -2.0),
            rumble_db: Smooth::ctl(2.0, 0.05, sr),
            body_db: Smooth::ctl(1.5, 0.05, sr),
            air_db: Smooth::ctl(-2.0, 0.05, sr),
        }
    }
    pub fn set_rumble(&mut self, r: f64) {
        self.rumble_db.set(2.0 * r);
        self.body_db.set(1.5 * r);
    }
    pub fn set_brightness(&mut self, b: f64) {
        self.air_db.set(-2.0 * (2.0 - b));
    }
    #[inline]
    pub fn block(&mut self) {
        self.rumble.set_gain(self.rumble_db.tick());
        self.body.set_gain(self.body_db.tick());
        self.air_cut.set_gain(self.air_db.tick());
    }
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let h0 = self.infra[0].process(x);
        let h = self.infra[1].process(h0);
        let y = h + self.bass.process(h);
        self.air_cut.process(self.presence.process(self.body.process(self.rumble.process(y))))
    }
}

/// Every master-chain node that needs per-block coefficient updates.
pub(crate) fn block_all(t: &mut ToneStage, c: &mut CabinFilter, e: &mut Eq) {
    t.block();
    c.block();
    e.block();
}

pub(crate) const _B: usize = BLOCK;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressor_curve_web_audio_shape() {
        let c = Compressor::new(48000.0, -20.0, 4.0, 0.0, 0.003, 0.25);
        assert_eq!(c.curve_db(-30.0), 0.0);
        assert!((c.curve_db(-10.0) - (-7.5)).abs() < 1e-9);
    }

    #[test]
    fn safety_is_transparent_below_06() {
        assert_eq!(safety_clip(0.5), 0.5);
        assert!(safety_clip(3.0) < 0.99);
        assert!(safety_clip(-3.0) > -0.99);
    }
}
