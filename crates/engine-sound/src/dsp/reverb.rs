//! Room reverb.
//!
//! The original convolved with a procedurally generated impulse response: a
//! uniform-noise tail under a `(1 - t)^decay` envelope (0.15-2.2 s) plus seven
//! early-reflection taps, normalised by the ConvolverNode's power rule. A
//! direct convolution of a 0.8 s IR is ~40 k multiply-adds per sample, so this
//! replaces it with an 8-line feedback delay network whose decay matches the
//! IR envelope's -60 dB time, and whose level matches the convolver's
//! normalisation (`0.00125893 · (44100/sr) · √len` RMS gain on white noise).
//! The early reflections are kept as a tapped delay line.
//!
//! The rest of the graph is mono, and the stereo widener after it downmixed the
//! convolver's two channels anyway, so this is mono in / mono out.

use super::{Biquad, DelayLine, Smooth};
use crate::util::{clamp, Rng};

const LINES: usize = 8;
const LINE_MS: [f64; LINES] = [31.7, 37.3, 41.9, 47.1, 53.7, 59.3, 64.9, 71.3];
const IN_SIGN: [f64; LINES] = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0];
const OUT_SIGN: [f64; LINES] = [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0];
const ER_TAPS: usize = 7;

pub struct Reverb {
    sr: f64,
    hp: Biquad,
    damp: Biquad,
    lines: Vec<DelayLine>,
    len: [usize; LINES],
    g: [f64; LINES],
    er: DelayLine,
    er_pos: [usize; ER_TAPS],
    er_amp: [f64; ER_TAPS],
    er_gain: f64,
    tail_gain: f64,
    /// Energy of the FDN's impulse response per second of RT60, unscaled.
    ref_energy_per_s: f64,
    dry: Smooth,
    wet: Smooth,
    size: f64,
    mix: f64,
    extra: f64,
    damping: f64,
    flip: f64,
}

impl Reverb {
    pub fn new(sr: f64, size: f64, mix: f64) -> Self {
        let mut rng = Rng::new(0x7a3c_91e5);
        let len = LINE_MS.map(|ms| (ms * 0.001 * sr).round() as usize);
        let lines = len.iter().map(|&l| DelayLine::new(l + 2)).collect();
        let mut er_pos = [0usize; ER_TAPS];
        let mut er_amp = [0.0; ER_TAPS];
        for k in 0..ER_TAPS {
            er_pos[k] = ((0.004 + 0.055 * rng.next_f64()) * sr).floor().max(1.0) as usize;
            er_amp[k] = rng.bipolar() * 0.55 * (1.0 - k as f64 / ER_TAPS as f64);
        }
        let mut r = Reverb {
            sr,
            hp: Biquad::highpass(sr, 110.0, 1.0),
            damp: Biquad::lowpass(sr, 4200.0, 0.7),
            lines,
            len,
            g: [0.0; LINES],
            er: DelayLine::new((0.064 * sr) as usize),
            er_pos,
            er_amp,
            er_gain: 0.0,
            tail_gain: 0.0,
            ref_energy_per_s: 1.0,
            dry: Smooth::audio(1.0, 0.03, sr),
            wet: Smooth::audio(0.0, 0.03, sr),
            size: 0.35,
            mix: 0.16,
            extra: 0.0,
            damping: 4200.0,
            flip: 1e-18,
        };
        r.ref_energy_per_s = r.measure_energy(1.0);
        r.set_size(size);
        r.set_mix(mix);
        r.dry.jump(r.dry.target);
        r.wet.jump(r.wet.target);
        r
    }

    fn loop_gains(&self, rt60: f64) -> [f64; LINES] {
        let mut g = [0.0; LINES];
        for i in 0..LINES {
            g[i] = 10f64.powf(-3.0 * self.len[i] as f64 / (rt60.max(0.05) * self.sr));
        }
        g
    }

    /// Impulse-response energy of the raw network for a given RT60, divided by RT60.
    fn measure_energy(&mut self, rt60: f64) -> f64 {
        let g = self.loop_gains(rt60);
        let mut lines: Vec<DelayLine> = self.len.iter().map(|&l| DelayLine::new(l + 2)).collect();
        let n = (rt60 * 1.6 * self.sr) as usize;
        let mut e = 0.0;
        for t in 0..n {
            let x = if t == 0 { 1.0 } else { 0.0 };
            let (y, v) = fdn_tick(&mut lines, &self.len, &g, x);
            let _ = v;
            e += y * y;
        }
        e / rt60
    }

    /// `size` 0..1 → an IR of 0.15-2.2 s. Cheap here (no IR to rebuild).
    pub fn set_size(&mut self, size: f64) -> f64 {
        let size = clamp(size, 0.05, 1.0);
        self.size = size;
        let seconds = 0.15 + 2.05 * size;
        let decay = 2.6 + 3.4 * (1.0 - size);
        // -60 dB point of the (1 - t/L)^decay envelope.
        let rt60 = seconds * (1.0 - 10f64.powf(-3.0 / decay));
        self.g = self.loop_gains(rt60);
        // Target: the convolver's normalised white-noise gain, halved in power by
        // the stereo-to-mono downmix the original's widener applied.
        let len = (seconds * self.sr).floor().max(64.0);
        let target_var = (0.001_258_93 * (44_100.0 / self.sr)).powi(2) * len * 0.5;
        // Energy split between tail and taps, as in the IR.
        let e_tail = len / 3.0 / (2.0 * decay + 1.0);
        let e_er: f64 = self.er_amp.iter().map(|a| a * a).sum();
        let s2 = target_var / (e_tail + e_er);
        let tail_energy = s2 * e_tail;
        self.tail_gain = (tail_energy / (self.ref_energy_per_s * rt60)).sqrt();
        self.er_gain = s2.sqrt();
        size
    }

    pub fn set_mix(&mut self, m: f64) -> f64 {
        self.mix = clamp(m, 0.0, 1.0);
        self.write_mix();
        self.mix
    }

    /// Extra wetness from the live inputs (distance, environment).
    pub fn set_extra(&mut self, e: f64) {
        let e = clamp(e, 0.0, 1.0);
        if (e - self.extra).abs() < 1e-3 {
            return;
        }
        self.extra = e;
        self.write_mix();
    }

    fn write_mix(&mut self) {
        let m = clamp(self.mix + self.extra * (1.0 - self.mix), 0.0, 1.0);
        let h = std::f64::consts::FRAC_PI_2;
        self.dry.set((m * h).cos());
        self.wet.set((m * h).sin() * 1.4);
    }

    pub fn set_damping(&mut self, hz: f64) {
        self.damping = clamp(hz, 400.0, 18000.0);
        self.damp.set_freq(self.damping);
    }

    pub fn size(&self) -> f64 {
        self.size
    }
    pub fn mix(&self) -> f64 {
        self.mix
    }
    pub fn damping(&self) -> f64 {
        self.damping
    }

    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let dry = self.dry.tick();
        let wet = self.wet.tick();
        let h = self.hp.process(x);
        let mut er = 0.0;
        for k in 0..ER_TAPS {
            er += self.er_amp[k] * self.er.read_int(self.er_pos[k]);
        }
        self.er.write(h);
        // Anti-denormal: a tiny alternating offset keeps the loop out of subnormals.
        self.flip = -self.flip;
        let (tail, _) = fdn_tick(&mut self.lines, &self.len, &self.g, h + self.flip);
        let w = self.damp.process(er * self.er_gain + tail * self.tail_gain);
        dry * x + wet * w
    }
}

/// One FDN step. Returns (output, unused).
#[inline(always)]
fn fdn_tick(lines: &mut [DelayLine], len: &[usize; LINES], g: &[f64; LINES], x: f64) -> (f64, f64) {
    let mut v = [0.0; LINES];
    let mut y = 0.0;
    for i in 0..LINES {
        let o = lines[i].read_int(len[i]);
        y += OUT_SIGN[i] * o;
        v[i] = o * g[i];
    }
    // Fast Walsh-Hadamard, normalised: energy preserving.
    let mut h = 1;
    while h < LINES {
        let mut i = 0;
        while i < LINES {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let norm = 1.0 / (LINES as f64).sqrt();
    for i in 0..LINES {
        lines[i].write(v[i] * norm + IN_SIGN[i] * x * norm);
    }
    (y * norm, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wet_level_matches_convolver_normalisation() {
        let sr = 48000.0;
        for &size in &[0.1, 0.32, 0.8] {
            let mut r = Reverb::new(sr, size, 1.0);
            // Bypass the HP/damp shaping effect on the measurement by using
            // band-limited-ish noise: measure the RMS ratio over a long run.
            let mut w = crate::dsp::White::new(9);
            let (mut ein, mut eout) = (0.0, 0.0);
            for n in 0..(sr as usize * 4) {
                let x = w.next();
                let y = r.process(x);
                if n > sr as usize * 2 {
                    ein += x * x;
                    eout += y * y;
                }
            }
            let ratio = (eout / ein).sqrt();
            let seconds = 0.15 + 2.05 * size;
            let expect = 0.001_258_93 * (44_100.0 / sr) * (seconds * sr).sqrt() * 0.5f64.sqrt() * 1.4;
            // HP at 110 Hz and LP at 4.2 kHz remove part of white noise's
            // power (~45 %), so accept a generous window.
            let db = 20.0 * (ratio / expect).log10();
            assert!(db > -6.0 && db < 1.5, "size {size}: {db} dB");
        }
    }
}
