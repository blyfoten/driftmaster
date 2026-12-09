//! DSP building blocks. Everything here is allocation-free once constructed.

pub mod biquad;
pub mod dynamics;
pub mod reverb;

pub use biquad::{Biquad, FilterKind, Lr4, BUTTERWORTH_Q_DB};

use crate::util::{clamp, Rng};
use std::sync::OnceLock;

/// Samples per control block. Filter coefficients and slow parameters update
/// once per block (0.67 ms at 48 kHz); gains glide per sample.
pub const BLOCK: usize = 32;

// ---------------------------------------------------------------------------
// Parameter smoothing — the equivalent of `setTargetAtTime`.
// ---------------------------------------------------------------------------

/// One-pole glide toward a target, with a fixed time constant.
#[derive(Clone, Copy, Debug)]
pub struct Smooth {
    pub value: f64,
    pub target: f64,
    k: f64,
}

impl Smooth {
    /// `tc` seconds, ticked `rate` times per second.
    pub fn new(v: f64, tc: f64, rate: f64) -> Self {
        Smooth { value: v, target: v, k: coef(tc, rate) }
    }
    /// Per-sample smoother.
    pub fn audio(v: f64, tc: f64, sr: f64) -> Self {
        Self::new(v, tc, sr)
    }
    /// Per-block smoother.
    pub fn ctl(v: f64, tc: f64, sr: f64) -> Self {
        Self::new(v, tc, sr / BLOCK as f64)
    }
    #[inline(always)]
    pub fn set(&mut self, t: f64) {
        if t.is_finite() {
            self.target = t;
        }
    }
    #[inline(always)]
    pub fn tick(&mut self) -> f64 {
        self.value += (self.target - self.value) * self.k;
        self.value
    }
    #[inline]
    pub fn jump(&mut self, t: f64) {
        if t.is_finite() {
            self.value = t;
            self.target = t;
        }
    }
    #[inline]
    pub fn settled(&self) -> bool {
        (self.target - self.value).abs() <= 1e-9 * (1.0 + self.target.abs())
    }
}

#[inline]
pub fn coef(tc: f64, rate: f64) -> f64 {
    let tc = if tc > 0.0 { tc } else { 0.02 };
    1.0 - (-1.0 / (tc * rate)).exp()
}

// ---------------------------------------------------------------------------
// Delay line
// ---------------------------------------------------------------------------

/// Power-of-two ring buffer with linearly interpolated fractional reads
/// (the same interpolation a Web Audio `DelayNode` uses).
#[derive(Clone, Debug)]
pub struct DelayLine {
    buf: Vec<f64>,
    mask: usize,
    w: usize,
}

impl DelayLine {
    pub fn new(max_samples: usize) -> Self {
        let n = (max_samples + 4).next_power_of_two();
        DelayLine { buf: vec![0.0; n], mask: n - 1, w: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len() - 2
    }

    /// Value written `d` samples before the sample about to be written.
    /// Call before `write` for the same tick; `d >= 1`.
    #[inline(always)]
    pub fn read(&self, d: f64) -> f64 {
        let d = clamp(d, 1.0, self.capacity() as f64);
        let i = d as usize;
        let frac = d - i as f64;
        let a = self.buf[(self.w.wrapping_sub(i)) & self.mask];
        let b = self.buf[(self.w.wrapping_sub(i + 1)) & self.mask];
        a + (b - a) * frac
    }

    #[inline(always)]
    pub fn read_int(&self, d: usize) -> f64 {
        self.buf[(self.w.wrapping_sub(d)) & self.mask]
    }

    #[inline(always)]
    pub fn write(&mut self, x: f64) {
        self.buf[self.w] = x;
        self.w = (self.w + 1) & self.mask;
    }

    pub fn clear(&mut self) {
        self.buf.iter_mut().for_each(|x| *x = 0.0);
    }
}

// ---------------------------------------------------------------------------
// Oscillators
// ---------------------------------------------------------------------------

const SINE_N: usize = 4096;

fn sine_table() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    T.get_or_init(|| {
        (0..=SINE_N)
            .map(|i| (2.0 * std::f64::consts::PI * i as f64 / SINE_N as f64).sin())
            .collect()
    })
}

/// Table sine of a phase in cycles (any real number).
#[inline(always)]
pub fn sin_cycles(phase: f64) -> f64 {
    let t = sine_table();
    let p = phase - phase.floor();
    let x = p * SINE_N as f64;
    let i = x as usize;
    let f = x - i as f64;
    let a = t[i];
    a + (t[i + 1] - a) * f
}

/// Phase accumulator in cycles.
#[derive(Clone, Copy, Debug, Default)]
pub struct Phasor {
    pub phase: f64,
}

impl Phasor {
    pub fn new(phase: f64) -> Self {
        Phasor { phase }
    }
    /// Advance by `inc` cycles and wrap. Returns the phase BEFORE advancing.
    #[inline(always)]
    pub fn step(&mut self, inc: f64) -> f64 {
        let p = self.phase;
        let mut n = p + inc;
        if n >= 1.0 || n < 0.0 {
            n -= n.floor();
        }
        self.phase = n;
        p
    }
}

/// Sine oscillator: `freq` Hz, optional detune in cents applied by the caller.
#[derive(Clone, Copy, Debug, Default)]
pub struct SineOsc {
    ph: Phasor,
}

impl SineOsc {
    #[inline(always)]
    pub fn next(&mut self, freq: f64, sr: f64) -> f64 {
        sin_cycles(self.ph.step(freq / sr))
    }
}

/// Band-limited (PolyBLEP) rising sawtooth in [-1, 1], starting at 0 like Web
/// Audio's sawtooth.
#[derive(Clone, Copy, Debug)]
pub struct SawOsc {
    ph: Phasor,
}

impl Default for SawOsc {
    fn default() -> Self {
        SawOsc { ph: Phasor::new(0.5) }
    }
}

impl SawOsc {
    #[inline(always)]
    pub fn next(&mut self, freq: f64, sr: f64) -> f64 {
        let dt = clamp(freq / sr, 0.0, 0.5);
        let t = self.ph.step(dt);
        let mut v = 2.0 * t - 1.0;
        if dt > 0.0 {
            // PolyBLEP around the reset at t = 0/1.
            if t < dt {
                let x = t / dt;
                v -= x + x - x * x - 1.0;
            } else if t > 1.0 - dt {
                let x = (t - 1.0) / dt;
                v -= x * x + x + x + 1.0;
            }
        }
        v
    }

    /// Naive ramp (for envelopes driven through a curve, where a band-limit
    /// ripple would only fold into clicks).
    #[inline(always)]
    pub fn next_ramp(&mut self, freq: f64, sr: f64) -> f64 {
        2.0 * self.ph.step(freq / sr) - 1.0
    }
}

/// Single-cycle wavetable oscillator (linear interpolation).
#[derive(Clone, Debug)]
pub struct WaveOsc {
    table: &'static [f64],
    ph: Phasor,
}

impl WaveOsc {
    pub fn new(table: &'static [f64]) -> Self {
        WaveOsc { table, ph: Phasor::default() }
    }
    #[inline(always)]
    pub fn next(&mut self, freq: f64, sr: f64) -> f64 {
        let n = self.table.len() - 1;
        let p = self.ph.step(freq / sr) * n as f64;
        let i = p as usize;
        let f = p - i as f64;
        let a = self.table[i];
        a + (self.table[i + 1] - a) * f
    }
}

/// cents → frequency ratio.
#[inline(always)]
pub fn cents(c: f64) -> f64 {
    (c * (std::f64::consts::LN_2 / 1200.0)).exp()
}

// ---------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------

/// White noise in [-1, 1).
#[derive(Clone, Debug)]
pub struct White {
    rng: Rng,
}

impl White {
    pub fn new(seed: u32) -> Self {
        White { rng: Rng::new(seed) }
    }
    #[inline(always)]
    pub fn next(&mut self) -> f64 {
        self.rng.bipolar()
    }
}

/// Paul Kellett's economical pink filter (the shared 'pink' noise of the JS).
#[derive(Clone, Debug)]
pub struct Pink {
    w: White,
    b: [f64; 7],
}

impl Pink {
    pub fn new(seed: u32) -> Self {
        Pink { w: White::new(seed), b: [0.0; 7] }
    }
    #[inline(always)]
    pub fn next(&mut self) -> f64 {
        let w = self.w.next();
        let b = &mut self.b;
        b[0] = 0.99886 * b[0] + w * 0.0555179;
        b[1] = 0.99332 * b[1] + w * 0.0750759;
        b[2] = 0.96900 * b[2] + w * 0.1538520;
        b[3] = 0.86650 * b[3] + w * 0.3104856;
        b[4] = 0.55000 * b[4] + w * 0.5329522;
        b[5] = -0.7616 * b[5] - w * 0.0168980;
        let out = (b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362) * 0.11;
        b[6] = w * 0.115926;
        out
    }
}

/// The intake's two-pole "pinkish" turbulence noise.
#[derive(Clone, Debug)]
pub struct Pinkish {
    w: White,
    b0: f64,
    b1: f64,
}

impl Pinkish {
    pub fn new(seed: u32) -> Self {
        Pinkish { w: White::new(seed), b0: 0.0, b1: 0.0 }
    }
    #[inline(always)]
    pub fn next(&mut self) -> f64 {
        let w = self.w.next();
        self.b0 = 0.997 * self.b0 + w * 0.0555179;
        self.b1 = 0.985 * self.b1 + w * 0.3104856;
        clamp((self.b0 + self.b1 + w * 0.1848) * 0.32, -1.0, 1.0)
    }
}

/// Leaky-integrated (brown) noise.
#[derive(Clone, Debug)]
pub struct Brown {
    w: White,
    last: f64,
}

impl Brown {
    pub fn new(seed: u32) -> Self {
        Brown { w: White::new(seed), last: 0.0 }
    }
    #[inline(always)]
    pub fn next(&mut self) -> f64 {
        self.last = (self.last + 0.02 * self.w.next()) / 1.02;
        self.last * 3.5
    }
}

// ---------------------------------------------------------------------------
// Waveshapers with first-order antiderivative anti-aliasing (ADAA).
//
// The original oversampled its WaveShaperNodes 2-4x. ADAA gets comparable
// alias suppression for a memoryless curve at 1x, which is most of the CPU.
// ---------------------------------------------------------------------------

/// ln(cosh(u)), stable for any u.
#[inline(always)]
pub fn ln_cosh(u: f64) -> f64 {
    let a = u.abs();
    a + (-2.0 * a).exp().ln_1p() - std::f64::consts::LN_2
}

/// A memoryless curve with its antiderivative.
pub trait Curve {
    fn f(&self, x: f64) -> f64;
    fn big_f(&self, x: f64) -> f64;
}

#[derive(Clone, Debug, Default)]
pub struct Adaa {
    x1: f64,
    f1: f64,
}

impl Adaa {
    #[inline(always)]
    pub fn process<C: Curve>(&mut self, c: &C, x: f64) -> f64 {
        let fx = c.big_f(x);
        let d = x - self.x1;
        let y = if d.abs() > 1e-7 {
            (fx - self.f1) / d
        } else {
            c.f(0.5 * (x + self.x1))
        };
        self.x1 = x;
        self.f1 = fx;
        y
    }
}

/// Asymmetric soft clip: `c·tanh(x/c)` with a different ceiling per half.
#[derive(Clone, Copy, Debug)]
pub struct AsymTanh {
    pub cp: f64,
    pub cn: f64,
}

impl Curve for AsymTanh {
    #[inline(always)]
    fn f(&self, x: f64) -> f64 {
        let c = if x >= 0.0 { self.cp } else { self.cn };
        c * (x / c).tanh()
    }
    #[inline(always)]
    fn big_f(&self, x: f64) -> f64 {
        let c = if x >= 0.0 { self.cp } else { self.cn };
        c * c * ln_cosh(x / c)
    }
}

/// `tanh(k·x)/tanh(k)` on [-1, 1] with a different k per half, flat outside
/// (a WaveShaper clamps its input to the curve's ends).
#[derive(Clone, Copy, Debug)]
pub struct ClampedTanh {
    kp: f64,
    kn: f64,
    np: f64,
    nn: f64,
}

impl ClampedTanh {
    pub fn new(kp: f64, kn: f64) -> Self {
        ClampedTanh { kp, kn, np: kp.tanh(), nn: kn.tanh() }
    }
    #[inline(always)]
    fn inner_f(&self, x: f64) -> f64 {
        if x >= 0.0 {
            (self.kp * x).tanh() / self.np
        } else {
            (self.kn * x).tanh() / self.nn
        }
    }
    #[inline(always)]
    fn inner_big(&self, x: f64) -> f64 {
        if x >= 0.0 {
            ln_cosh(self.kp * x) / (self.kp * self.np)
        } else {
            ln_cosh(self.kn * x) / (self.kn * self.nn)
        }
    }
}

impl Curve for ClampedTanh {
    #[inline(always)]
    fn f(&self, x: f64) -> f64 {
        self.inner_f(clamp(x, -1.0, 1.0))
    }
    #[inline(always)]
    fn big_f(&self, x: f64) -> f64 {
        if x > 1.0 {
            self.inner_big(1.0) + (x - 1.0)
        } else if x < -1.0 {
            self.inner_big(-1.0) - (x + 1.0)
        } else {
            self.inner_big(x)
        }
    }
}

// ---------------------------------------------------------------------------
// Scheduled automation — the `setValueAtTime` / ramp family, sample-accurate.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seg {
    /// Jump to the value at the point's time.
    Set,
    /// Linear ramp from the previous point.
    Linear,
    /// Exponential ramp from the previous point (both values > 0).
    Exp,
}

/// Up to 6 breakpoints, times in absolute samples.
#[derive(Clone, Debug)]
pub struct Automation {
    pts: [(u64, f64, Seg); 6],
    n: usize,
    i: usize,
    pub value: f64,
    from_t: u64,
    from_v: f64,
}

impl Automation {
    pub fn new(v: f64) -> Self {
        Automation { pts: [(0, 0.0, Seg::Set); 6], n: 0, i: 0, value: v, from_t: 0, from_v: v }
    }

    /// Replace the schedule. Before the first point the current value holds.
    pub fn schedule(&mut self, now: u64, pts: &[(u64, f64, Seg)]) {
        let n = pts.len().min(6);
        self.pts[..n].copy_from_slice(&pts[..n]);
        self.n = n;
        self.i = 0;
        self.from_t = now;
        self.from_v = self.value;
    }

    #[inline]
    pub fn active(&self) -> bool {
        self.i < self.n
    }

    /// Value at sample `t` (call with monotonically increasing t).
    #[inline(always)]
    pub fn tick(&mut self, t: u64) -> f64 {
        while self.i < self.n {
            let (pt, pv, kind) = self.pts[self.i];
            if t >= pt {
                self.value = pv;
                self.from_t = pt;
                self.from_v = pv;
                self.i += 1;
                continue;
            }
            match kind {
                Seg::Set => {}
                Seg::Linear => {
                    let u = (t - self.from_t) as f64 / (pt - self.from_t).max(1) as f64;
                    self.value = self.from_v + (pv - self.from_v) * u;
                }
                Seg::Exp => {
                    let u = (t - self.from_t) as f64 / (pt - self.from_t).max(1) as f64;
                    let a = self.from_v.max(1e-9);
                    self.value = a * (pv.max(1e-9) / a).powf(u);
                }
            }
            break;
        }
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_reads_exact_integer() {
        let mut d = DelayLine::new(64);
        for i in 0..20 {
            d.write(i as f64);
        }
        // last written = 19 (1 sample ago)
        assert_eq!(d.read(1.0), 19.0);
        assert_eq!(d.read(5.0), 15.0);
        assert!((d.read(5.5) - 14.5).abs() < 1e-12);
    }

    #[test]
    fn adaa_matches_curve_on_slow_signal() {
        let c = AsymTanh { cp: 1.05, cn: 1.36 };
        let mut a = Adaa::default();
        let mut maxerr: f64 = 0.0;
        for n in 1..2000 {
            let x = 3.0 * (n as f64 * 0.001).sin();
            let y = a.process(&c, x);
            // ADAA is a half-sample delay; compare with the midpoint.
            let xm = 3.0 * ((n as f64 - 0.5) * 0.001).sin();
            maxerr = maxerr.max((y - c.f(xm)).abs());
        }
        assert!(maxerr < 1e-3, "{maxerr}");
    }

    #[test]
    fn rng_matches_js_sequence() {
        // seeded(1) in the JS original (checked with node): 270369, 67601921, 1815334946
        let mut r = Rng::new(1);
        assert_eq!(r.next_u32(), 270369);
        assert_eq!(r.next_u32(), 67601921);
        assert_eq!(r.next_u32(), 1815334946);
    }

    #[test]
    fn automation_linear_then_exp() {
        let mut a = Automation::new(0.0);
        a.schedule(0, &[(10, 0.0004, Seg::Set), (20, 1.0, Seg::Linear), (30, 0.0004, Seg::Exp), (31, 0.0, Seg::Set)]);
        assert_eq!(a.tick(5), 0.0);
        assert!((a.tick(15) - 0.5).abs() < 1e-3);
        assert!((a.tick(20) - 1.0).abs() < 1e-12);
        let v = a.tick(25);
        assert!(v > 0.01 && v < 0.03);
        assert_eq!(a.tick(40), 0.0);
    }
}
