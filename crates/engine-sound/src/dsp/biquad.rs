//! Biquad filter with the Web Audio API's exact coefficient formulas.
//!
//! The original was tuned against `BiquadFilterNode`, so this reproduces its
//! conventions rather than the textbook ones — most importantly that **Q is in
//! decibels for `Lowpass` and `Highpass`** and linear for everything else.
//! Butterworth is therefore `Q = -3.0103`, not 0.7071. Shelves use the spec's
//! fixed slope S = 1, and the bandpass has a constant 0 dB peak.

use crate::util::{clamp, db_to_gain};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterKind {
    Lowpass,
    Highpass,
    Bandpass,
    Lowshelf,
    Highshelf,
    Peaking,
}

/// Web Audio's Butterworth Q for lowpass/highpass (dB convention).
pub const BUTTERWORTH_Q_DB: f64 = -3.0103;

#[derive(Clone, Debug)]
pub struct Biquad {
    kind: FilterKind,
    sr: f64,
    freq: f64,
    q: f64,
    gain_db: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    pub fn new(kind: FilterKind, sr: f64, freq: f64, q: f64, gain_db: f64) -> Self {
        let mut b = Biquad {
            kind,
            sr,
            freq: f64::NAN,
            q,
            gain_db,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        b.set(freq, q, gain_db);
        b
    }

    pub fn lowpass(sr: f64, f: f64, q_db: f64) -> Self {
        Self::new(FilterKind::Lowpass, sr, f, q_db, 0.0)
    }
    pub fn highpass(sr: f64, f: f64, q_db: f64) -> Self {
        Self::new(FilterKind::Highpass, sr, f, q_db, 0.0)
    }
    pub fn bandpass(sr: f64, f: f64, q: f64) -> Self {
        Self::new(FilterKind::Bandpass, sr, f, q, 0.0)
    }
    pub fn peaking(sr: f64, f: f64, q: f64, gain_db: f64) -> Self {
        Self::new(FilterKind::Peaking, sr, f, q, gain_db)
    }
    pub fn lowshelf(sr: f64, f: f64, gain_db: f64) -> Self {
        Self::new(FilterKind::Lowshelf, sr, f, 1.0, gain_db)
    }
    pub fn highshelf(sr: f64, f: f64, gain_db: f64) -> Self {
        Self::new(FilterKind::Highshelf, sr, f, 1.0, gain_db)
    }

    #[inline]
    pub fn freq(&self) -> f64 {
        self.freq
    }

    /// Recompute only if something actually moved (coefficients cost a sin/cos).
    #[inline]
    pub fn set(&mut self, freq: f64, q: f64, gain_db: f64) {
        if freq == self.freq && q == self.q && gain_db == self.gain_db {
            return;
        }
        self.freq = freq;
        self.q = q;
        self.gain_db = gain_db;
        self.compute();
    }

    #[inline]
    pub fn set_freq(&mut self, freq: f64) {
        let (q, g) = (self.q, self.gain_db);
        self.set(freq, q, g);
    }

    #[inline]
    pub fn set_freq_q(&mut self, freq: f64, q: f64) {
        let g = self.gain_db;
        self.set(freq, q, g);
    }

    #[inline]
    pub fn set_gain(&mut self, gain_db: f64) {
        let (f, q) = (self.freq, self.q);
        self.set(f, q, gain_db);
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn compute(&mut self) {
        let nyq = self.sr * 0.5;
        let f = clamp(self.freq, 1.0, nyq * 0.999);
        let w0 = 2.0 * PI * f / self.sr;
        let (sw, cw) = w0.sin_cos();
        let a = 10f64.powf(self.gain_db / 40.0);
        let (b0, b1, b2, a0, a1, a2);
        match self.kind {
            FilterKind::Lowpass => {
                let alpha = sw / (2.0 * db_to_gain(self.q));
                b0 = (1.0 - cw) * 0.5;
                b1 = 1.0 - cw;
                b2 = b0;
                a0 = 1.0 + alpha;
                a1 = -2.0 * cw;
                a2 = 1.0 - alpha;
            }
            FilterKind::Highpass => {
                let alpha = sw / (2.0 * db_to_gain(self.q));
                b0 = (1.0 + cw) * 0.5;
                b1 = -(1.0 + cw);
                b2 = b0;
                a0 = 1.0 + alpha;
                a1 = -2.0 * cw;
                a2 = 1.0 - alpha;
            }
            FilterKind::Bandpass => {
                let alpha = sw / (2.0 * self.q.max(1e-4));
                b0 = alpha;
                b1 = 0.0;
                b2 = -alpha;
                a0 = 1.0 + alpha;
                a1 = -2.0 * cw;
                a2 = 1.0 - alpha;
            }
            FilterKind::Peaking => {
                let alpha = sw / (2.0 * self.q.max(1e-4));
                b0 = 1.0 + alpha * a;
                b1 = -2.0 * cw;
                b2 = 1.0 - alpha * a;
                a0 = 1.0 + alpha / a;
                a1 = -2.0 * cw;
                a2 = 1.0 - alpha / a;
            }
            FilterKind::Lowshelf => {
                let alpha = sw * 0.5 * std::f64::consts::SQRT_2;
                let k = 2.0 * alpha * a.sqrt();
                b0 = a * ((a + 1.0) - (a - 1.0) * cw + k);
                b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw);
                b2 = a * ((a + 1.0) - (a - 1.0) * cw - k);
                a0 = (a + 1.0) + (a - 1.0) * cw + k;
                a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw);
                a2 = (a + 1.0) + (a - 1.0) * cw - k;
            }
            FilterKind::Highshelf => {
                let alpha = sw * 0.5 * std::f64::consts::SQRT_2;
                let k = 2.0 * alpha * a.sqrt();
                b0 = a * ((a + 1.0) + (a - 1.0) * cw + k);
                b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw);
                b2 = a * ((a + 1.0) + (a - 1.0) * cw - k);
                a0 = (a + 1.0) - (a - 1.0) * cw + k;
                a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw);
                a2 = (a + 1.0) - (a - 1.0) * cw - k;
            }
        }
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    /// Transposed direct form II.
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Phase response at `f`, radians.
    pub fn phase_at(&self, f: f64) -> f64 {
        let t = 2.0 * PI * f / self.sr;
        let (s1, c1) = t.sin_cos();
        let (s2, c2) = (2.0 * t).sin_cos();
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        let ph = ni.atan2(nr) - di.atan2(dr);
        if ph.is_finite() {
            ph
        } else {
            0.0
        }
    }

    /// Magnitude response at `f`.
    pub fn magnitude_at(&self, f: f64) -> f64 {
        let t = 2.0 * PI * f / self.sr;
        let (s1, c1) = t.sin_cos();
        let (s2, c2) = (2.0 * t).sin_cos();
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        ((nr * nr + ni * ni) / (dr * dr + di * di).max(1e-300)).sqrt()
    }
}

/// Two cascaded Butterworth sections: a Linkwitz-Riley 4th-order edge.
#[derive(Clone, Debug)]
pub struct Lr4 {
    a: Biquad,
    b: Biquad,
}

impl Lr4 {
    pub fn lowpass(sr: f64, f: f64) -> Self {
        Lr4 {
            a: Biquad::lowpass(sr, f, BUTTERWORTH_Q_DB),
            b: Biquad::lowpass(sr, f, BUTTERWORTH_Q_DB),
        }
    }
    pub fn highpass(sr: f64, f: f64) -> Self {
        Lr4 {
            a: Biquad::highpass(sr, f, BUTTERWORTH_Q_DB),
            b: Biquad::highpass(sr, f, BUTTERWORTH_Q_DB),
        }
    }
    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        self.b.process(self.a.process(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_lowpass_is_minus_3db_at_cutoff() {
        let b = Biquad::lowpass(48000.0, 1000.0, BUTTERWORTH_Q_DB);
        let m = 20.0 * b.magnitude_at(1000.0).log10();
        assert!((m + 3.01).abs() < 0.05, "{m}");
    }

    #[test]
    fn lr4_bands_sum_flat() {
        let sr = 48000.0;
        for &f in &[100.0, 240.0, 1000.0, 5000.0] {
            let mut lo = Lr4::lowpass(sr, 240.0);
            let mut hi = Lr4::highpass(sr, 240.0);
            // Measure by running a sine.
            let mut acc = 0.0;
            let mut acc_in = 0.0;
            for n in 0..48000 {
                let x = (2.0 * PI * f * n as f64 / sr).sin();
                let y = lo.process(x) + hi.process(x);
                if n > 24000 {
                    acc += y * y;
                    acc_in += x * x;
                }
            }
            let db = 10.0 * (acc / acc_in).log10();
            assert!(db.abs() < 0.3, "f={f} db={db}");
        }
    }

    #[test]
    fn peaking_gain_at_centre() {
        let b = Biquad::peaking(48000.0, 500.0, 1.0, 6.0);
        let m = 20.0 * b.magnitude_at(500.0).log10();
        assert!((m - 6.0).abs() < 0.05);
    }
}
