//! The acoustic path from the exhaust port to the tailpipe, and the intake.
//! Port of `resonators.js`.
//!
//! Differences from the Web Audio original, all deliberate:
//! * Every pipe is a true sample-accurate delay loop. Web Audio cannot put a
//!   delay shorter than one 128-sample render quantum inside a feedback cycle,
//!   so short pipes there fell back to a bank of band-passes.
//! * The loop delay is re-tuned against the ACTUAL in-loop filter's phase at
//!   every update (the original tuned it once, then wrote `nominal/scale`).
//! * The shock nonlinearity uses first-order ADAA instead of 4x oversampling.

use crate::dsp::{Adaa, AsymTanh, Biquad, DelayLine, Pinkish, Smooth, BLOCK};
use crate::params::Params;
use crate::profiles::{pipe_delay, pipe_frequency, EngineProfile};
use crate::util::clamp;

const MAX_FEEDBACK: f64 = 0.92;
const TC: f64 = 0.02;
const TC_DELAY: f64 = 0.09;
const LOOP_Q_DB: f64 = 0.5;

#[inline]
fn heat_scale(span: f64, load: f64, rpm_norm: f64) -> f64 {
    let heat = clamp(0.6 * load + 0.4 * rpm_norm, 0.0, 1.0);
    1.0 + span * (heat - 0.35)
}

// ---------------------------------------------------------------------------
// Waveguide: a quarter-wave pipe as a delay loop with negative feedback.
// ---------------------------------------------------------------------------

pub struct Waveguide {
    sr: f64,
    pub frequency: f64,
    pub nominal_delay: f64,
    reflection: f64,
    lp_base: f64,
    thermal_span: f64,
    f_max: f64,
    delay: DelayLine,
    max_d: f64,
    lp: Biquad,
    d: Smooth,
    lp_f: Smooth,
    fb: Smooth,
    dry: f64,
    wet: f64,
}

impl Waveguide {
    pub fn new(sr: f64, length: f64, gas: f64, reflection: f64, damping: f64) -> Self {
        let length = clamp(length, 0.05, 12.0);
        let gas = clamp(gas, 0.5, 2.5);
        let reflection = clamp(reflection, 0.0, MAX_FEEDBACK);
        let damping = clamp(damping, 0.05, 2.0);
        let thermal_span = 0.05;
        let nominal_delay = pipe_delay(length, gas);
        let frequency = pipe_frequency(length, gas);
        let lp_base = clamp(frequency * (1.8 / damping), 150.0, 12000.0);
        let f_max = (0.49 * sr).min(20000.0);
        let max_t = (nominal_delay / (1.0 - thermal_span) * 1.25).max(0.01);
        let max_d = max_t * sr;
        let mut w = Waveguide {
            sr,
            frequency,
            nominal_delay,
            reflection,
            lp_base,
            thermal_span,
            f_max,
            delay: DelayLine::new(max_d as usize + 4),
            max_d,
            lp: Biquad::lowpass(sr, lp_base, LOOP_Q_DB),
            d: Smooth::audio(0.0, TC_DELAY, sr),
            lp_f: Smooth::ctl(lp_base, TC, sr),
            fb: Smooth::audio(0.0, TC, sr),
            dry: 0.30,
            wet: 0.90,
        };
        let d0 = w.tuned_delay(frequency, lp_base);
        w.d.jump(d0);
        w.fb.jump(-w.fb_mag(0.0));
        w
    }

    fn fb_mag(&self, load: f64) -> f64 {
        clamp(self.reflection * (0.92 + 0.08 * clamp(load, 0.0, 1.0)), 0.0, MAX_FEEDBACK)
    }

    /// Delay (samples) that puts the loop's resonance exactly at `f`, given the
    /// phase lag of the in-loop low-pass at cutoff `fc`.
    fn tuned_delay(&self, f: f64, fc: f64) -> f64 {
        let f = clamp(f, 10.0, self.f_max);
        let probe = Biquad::lowpass(self.sr, clamp(fc, 20.0, 0.49 * self.sr), LOOP_Q_DB);
        let phi = probe.phase_at(f);
        let w = 2.0 * std::f64::consts::PI * f;
        let d = (std::f64::consts::PI + phi) / w;
        let d = if d > 0.0 && d.is_finite() { d } else { 1.0 / (2.0 * f) };
        clamp(d * self.sr, 1.0, self.max_d)
    }

    pub fn update(&mut self, load: f64, rpm_norm: f64) {
        let scale = heat_scale(self.thermal_span, load, rpm_norm);
        let fc = clamp(self.lp_base * scale * (1.0 + 0.35 * load), 10.0, self.f_max);
        self.d.set(self.tuned_delay(self.frequency * scale, fc));
        self.lp_f.set(fc);
        self.fb.set(-self.fb_mag(load));
    }

    #[inline]
    pub fn block(&mut self) {
        self.lp.set_freq(self.lp_f.tick());
    }

    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let d = self.d.tick();
        let fb = self.fb.tick();
        let y = self.lp.process(self.delay.read(d));
        self.delay.write(x + fb * y);
        self.dry * x + self.wet * y
    }
}

// ---------------------------------------------------------------------------
// Muffler: feed-forward comb chambers, decorrelated, then packing.
// ---------------------------------------------------------------------------

struct Stage {
    delay: DelayLine,
    t: f64,
    max_d: f64,
    taper: f64,
    d: Smooth,
    g: Smooth,
}

pub struct Muffler {
    sr: f64,
    stages: Vec<Stage>,
    branch_gain: f64,
    packing_base: f64,
    f_max: f64,
    thermal_span: f64,
    packing: Biquad,
    packing_f: Smooth,
    trim: f64,
    pub notches: Vec<f64>,
}

impl Muffler {
    pub fn peak_coincidence(delays: &[f64]) -> f64 {
        let (k_max, tol) = (6, 45.0);
        let mut cost = 0.0;
        for i in 0..delays.len() {
            for j in i + 1..delays.len() {
                for a in 1..=k_max {
                    for b in 1..=k_max {
                        let fa = a as f64 / delays[i];
                        let fb = b as f64 / delays[j];
                        if fa > 8000.0 || fb > 8000.0 {
                            continue;
                        }
                        let d = (fa - fb) / tol;
                        cost += (-d * d).exp() / (a * b) as f64;
                    }
                }
            }
        }
        cost
    }

    fn decorrelate(delays: &[f64], spread: f64) -> Vec<f64> {
        const STEPS: usize = 41;
        let mut out = delays.to_vec();
        for i in 1..out.len() {
            let (mut best, mut best_cost) = (out[i], f64::INFINITY);
            for s in 0..STEPS {
                let k = 1.0 + spread * ((2 * s) as f64 / (STEPS - 1) as f64 - 1.0);
                let mut trial = out[..=i].to_vec();
                trial[i] = delays[i] * k;
                let c = Self::peak_coincidence(&trial);
                if c < best_cost - 1e-12 {
                    best_cost = c;
                    best = delays[i] * k;
                }
            }
            out[i] = best;
        }
        out
    }

    pub fn new(sr: f64, chambers: &[f64], gas: f64, reflection: f64) -> Self {
        let chambers: Vec<f64> = chambers.iter().map(|&l| clamp(l, 0.02, 3.0)).collect();
        let gas = clamp(gas, 0.5, 2.5);
        let thermal_span = 0.025;
        let base: Vec<f64> = chambers.iter().map(|&l| pipe_delay(l, gas)).collect();
        let delays = Self::decorrelate(&base, 0.06);
        let refl = clamp(reflection, 0.0, 1.0);
        let branch_gain = clamp(0.55 + 0.30 * refl, 0.05, 0.9);
        let longest = chambers.iter().cloned().fold(0.0, f64::max);
        let packing_base = clamp(pipe_frequency(longest, gas) * 7.0, 500.0, 11000.0);
        let f_max = (0.49 * sr).min(20000.0);
        let mut peak = 1.0;
        let stages = delays
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let taper = 0.92f64.powi(i as i32);
                peak *= 1.0 + branch_gain * taper;
                let max_d = (t / (1.0 - thermal_span) * 1.5).max(0.005) * sr;
                Stage {
                    delay: DelayLine::new(max_d as usize + 4),
                    t,
                    max_d,
                    taper,
                    d: Smooth::audio(t * sr, TC_DELAY, sr),
                    g: Smooth::audio(branch_gain * taper, TC, sr),
                }
            })
            .collect();
        Muffler {
            sr,
            notches: delays.iter().map(|t| 1.0 / (2.0 * t)).collect(),
            stages,
            branch_gain,
            packing_base,
            f_max,
            thermal_span,
            packing: Biquad::lowpass(sr, clamp(packing_base, 10.0, f_max), 0.6),
            packing_f: Smooth::ctl(packing_base, TC, sr),
            trim: 1.0 / (peak * 0.72f64).max(1.0),
        }
    }

    pub fn update(&mut self, load: f64, rpm_norm: f64, valve: f64) {
        let scale = heat_scale(self.thermal_span, load, rpm_norm);
        let valve = clamp(valve, 0.0, 1.0);
        for s in &mut self.stages {
            s.d.set(clamp(s.t / scale * self.sr, 1.0, s.max_d));
            s.g.set(clamp(self.branch_gain * s.taper * (1.0 - 0.12 * load) * (1.0 - 0.65 * valve), 0.0, 0.95));
        }
        self.packing_f.set(clamp(
            self.packing_base * (1.0 + 0.30 * load) * (1.0 + 1.1 * valve) * scale,
            10.0,
            self.f_max,
        ));
    }

    #[inline]
    pub fn block(&mut self) {
        self.packing.set_freq(self.packing_f.tick());
    }

    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let mut node = x;
        for s in &mut self.stages {
            let d = s.d.tick();
            let g = s.g.tick();
            let y = node + g * s.delay.read(d);
            s.delay.write(node);
            node = y;
        }
        self.packing.process(node) * self.trim
    }
}

// ---------------------------------------------------------------------------
// Nonlinearity: the shock-steepening of large pressure waves.
// ---------------------------------------------------------------------------

pub struct Nonlinearity {
    max_drive: f64,
    idle_drive: f64,
    curve: AsymTanh,
    adaa: Adaa,
    dc: Biquad,
    drive: Smooth,
    makeup: Smooth,
}

const SHOCK_HEAD: f64 = 6.0;

impl Nonlinearity {
    pub fn new(sr: f64) -> Self {
        let (kp, kn) = (3.2f64, 2.0f64);
        let cp = 1.0 / (kp / 3.2).max(0.2) * 1.05;
        let cn = 1.0 / (kn / 3.2).max(0.2) * 0.85;
        let idle = 1.0;
        Nonlinearity {
            max_drive: 4.5,
            idle_drive: idle,
            curve: AsymTanh { cp, cn },
            adaa: Adaa::default(),
            dc: Biquad::highpass(sr, 22.0, 0.7),
            drive: Smooth::audio(idle, TC, sr),
            makeup: Smooth::audio(Self::makeup_for(idle), TC, sr),
        }
    }

    fn makeup_for(d: f64) -> f64 {
        clamp(1.0 / d.max(0.05).powf(0.70), 0.05, 4.0)
    }

    pub fn update(&mut self, p: &Params) {
        let load = clamp(p.load, 0.0, 1.0);
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let boost = clamp(p.boost, 0.0, 1.0);
        let overrun = clamp(p.overrun, 0.0, 1.0);
        let amp = clamp(load.powf(1.5) * (0.55 + 0.45 * rn) + 0.55 * boost * load, 0.0, 1.4);
        let od = 0.25 * overrun * (0.3 + 0.7 * rn) + 0.22 * clamp(p.valve, 0.0, 1.0) * (0.4 + 0.6 * load);
        let d = clamp(
            self.idle_drive + (self.max_drive - self.idle_drive) * clamp(amp + od, 0.0, 1.0),
            0.1,
            self.max_drive,
        );
        self.drive.set(d);
        self.makeup.set(Self::makeup_for(d));
    }

    #[inline(always)]
    pub fn process(&mut self, x: f64) -> f64 {
        let u = clamp(x * self.drive.tick(), -SHOCK_HEAD, SHOCK_HEAD);
        let y = self.adaa.process(&self.curve, u);
        self.dc.process(y) * self.makeup.tick()
    }
}

// ---------------------------------------------------------------------------
// The whole exhaust: banks → transit → collector → muffler → shock.
// ---------------------------------------------------------------------------

pub struct ExhaustSystem {
    banks: Vec<Waveguide>,
    transits: Vec<(DelayLine, f64, f64, Smooth)>,
    collector_gain: f64,
    collector: Waveguide,
    muffler: Muffler,
    nonlin: Nonlinearity,
    sr: f64,
    blk: usize,
}

impl ExhaustSystem {
    pub fn new(sr: f64, p: &EngineProfile) -> Self {
        let ex = &p.exhaust;
        let g = clamp(p.gas_temp_factor, 0.5, 2.5);
        let n = p.banks.len().clamp(1, 2);
        let mut banks = Vec::new();
        let mut transits = Vec::new();
        for i in 0..n {
            let len = if i == 1 { ex.bank_b.unwrap_or(ex.bank) } else { ex.bank };
            let wg = Waveguide::new(sr, len, g, ex.reflection, ex.damping);
            let t = wg.nominal_delay / 2.0;
            let max_d = (t * 2.0).max(0.005) * sr;
            transits.push((DelayLine::new(max_d as usize + 4), t, max_d, Smooth::audio(t * sr, TC_DELAY, sr)));
            banks.push(wg);
        }
        ExhaustSystem {
            collector_gain: 1.0 / (n as f64).sqrt(),
            collector: Waveguide::new(
                sr,
                ex.collector,
                g,
                clamp(ex.reflection * 0.7, 0.0, MAX_FEEDBACK),
                clamp(ex.damping * 1.5, 0.05, 2.0),
            ),
            muffler: Muffler::new(sr, &ex.muffler, g, ex.reflection),
            nonlin: Nonlinearity::new(sr),
            banks,
            transits,
            sr,
            blk: 0,
        }
    }

    pub fn bank_count(&self) -> usize {
        self.banks.len()
    }

    pub fn bank_frequencies(&self) -> Vec<f64> {
        self.banks.iter().map(|b| b.frequency).collect()
    }

    pub fn update(&mut self, p: &Params) {
        let load = clamp(p.load, 0.0, 1.0);
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let scale = heat_scale(0.05, load, rn);
        for (b, tr) in self.banks.iter_mut().zip(self.transits.iter_mut()) {
            b.update(load, rn);
            tr.3.set(clamp(tr.1 / scale * self.sr, 1.0, tr.2));
        }
        self.collector.update(load, rn);
        self.muffler.update(load, rn, p.valve);
        self.nonlin.update(p);
    }

    /// `inputs[i]` is bank i's input this sample.
    #[inline]
    pub fn process(&mut self, inputs: &[f64]) -> f64 {
        if self.blk == 0 {
            for b in &mut self.banks {
                b.block();
            }
            self.collector.block();
            self.muffler.block();
            self.blk = BLOCK;
        }
        self.blk -= 1;
        let mut sum = 0.0;
        for (i, (b, tr)) in self.banks.iter_mut().zip(self.transits.iter_mut()).enumerate() {
            let y = b.process(inputs[i]);
            let d = tr.3.tick();
            sum += tr.0.read(d);
            tr.0.write(y);
        }
        let c = self.collector.process(sum * self.collector_gain);
        self.nonlin.process(self.muffler.process(c))
    }
}

// ---------------------------------------------------------------------------
// Intake: fixed Helmholtz airbox + direct path + turbulence.
// ---------------------------------------------------------------------------

pub struct IntakeResonator {
    f0: f64,
    q0: f64,
    level: f64,
    helm: Biquad,
    helm_q: Smooth,
    helm_gain: Smooth,
    direct_lp: Biquad,
    direct_gain: Smooth,
    noise: Pinkish,
    noise_hp: Biquad,
    noise_bp: Biquad,
    noise_bp_f: Smooth,
    noise_bp_q: Smooth,
    noise_gain: Smooth,
    noise_to_helm: Smooth,
    blk: usize,
}

impl IntakeResonator {
    pub fn new(sr: f64, p: &EngineProfile) -> Self {
        let f_max = (0.49 * sr).min(20000.0);
        let f0 = clamp(p.intake.helmholtz, 10.0, 2000.0);
        let q0 = clamp(p.intake.q, 0.3, 30.0);
        IntakeResonator {
            f0,
            q0,
            level: clamp(p.intake.level, 0.0, 4.0),
            helm: Biquad::bandpass(sr, f0, q0),
            helm_q: Smooth::ctl(q0, 0.05, sr),
            helm_gain: Smooth::audio(0.0, TC, sr),
            direct_lp: Biquad::lowpass(sr, clamp(f0 * 4.0, 10.0, f_max), 0.7),
            direct_gain: Smooth::audio(0.0, TC, sr),
            noise: Pinkish::new(0x9e37_79b9),
            noise_hp: Biquad::highpass(sr, clamp(f0 * 0.8, 10.0, f_max), 0.7),
            noise_bp: Biquad::bandpass(sr, clamp(f0 * 3.0, 10.0, f_max), 0.9),
            noise_bp_f: Smooth::ctl(f0 * 3.0, TC, sr),
            noise_bp_q: Smooth::ctl(0.9, 0.05, sr),
            noise_gain: Smooth::audio(0.0, TC, sr),
            noise_to_helm: Smooth::audio(0.0, TC, sr),
            blk: 0,
        }
    }

    pub fn update(&mut self, p: &Params) {
        let load = clamp(p.load, 0.0, 1.0);
        let thr = clamp(p.throttle, 0.0, 1.0);
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let overrun = clamp(p.overrun, 0.0, 1.0);
        let excite = load.max(1e-3).powf(0.7);
        let flow = clamp(thr * (0.25 + 0.75 * rn), 0.0, 1.0);
        let coast = clamp(overrun * (0.15 + 0.85 * rn), 0.0, 1.0);
        self.helm_q.set(clamp(self.q0 * (0.55 + 0.45 * thr), 0.3, 30.0));
        self.helm_gain.set(clamp((0.12 + 0.88 * excite) * (0.35 + 0.65 * rn), 0.0, 4.0));
        self.direct_gain.set(clamp(0.30 * (0.2 + 0.8 * excite), 0.0, 4.0));
        self.noise_bp_f.set(clamp(self.f0 * (3.0 + 9.0 * flow) * (1.0 + 0.6 * coast), 10.0, 20000.0));
        self.noise_bp_q.set(clamp(0.9 + 0.7 * flow, 0.3, 6.0));
        self.noise_gain.set(clamp(0.42 * flow.powf(1.2) + 0.16 * coast, 0.0, 4.0));
        self.noise_to_helm.set(clamp(0.20 * flow + 0.05 * coast, 0.0, 2.0));
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        if self.blk == 0 {
            self.helm.set_freq_q(self.f0, self.helm_q.tick());
            self.noise_bp.set_freq_q(self.noise_bp_f.tick(), self.noise_bp_q.tick());
            self.blk = BLOCK;
        }
        self.blk -= 1;
        let n = self.noise_hp.process(self.noise.next());
        let h = self.helm.process(x + n * self.noise_to_helm.tick());
        let d = self.direct_lp.process(x);
        let nb = self.noise_bp.process(n);
        (h * self.helm_gain.tick() + d * self.direct_gain.tick() + nb * self.noise_gain.tick()) * self.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveguide_resonates_at_pipe_frequency() {
        let sr = 48000.0;
        let mut w = Waveguide::new(sr, 1.0, 1.28, 0.6, 0.35);
        w.update(0.3, 0.3);
        // settle the smoothers
        for _ in 0..(sr as usize) {
            w.block();
            w.process(0.0);
        }
        let f_expect = w.frequency * heat_scale(0.05, 0.3, 0.3);
        // Sweep: find the peak of the steady-state response.
        let mut best = (0.0, 0.0);
        let mut f = f_expect * 0.8;
        while f < f_expect * 1.2 {
            let mut ph = 0.0;
            let mut e = 0.0;
            for n in 0..(sr as usize / 4) {
                if n % BLOCK == 0 {
                    w.block();
                }
                let y = w.process((ph * 2.0 * std::f64::consts::PI).sin());
                ph += f / sr;
                if n > sr as usize / 8 {
                    e += y * y;
                }
            }
            if e > best.1 {
                best = (f, e);
            }
            f *= 1.01;
        }
        let err = (best.0 / f_expect - 1.0).abs();
        assert!(err < 0.03, "peak {} vs {}", best.0, f_expect);
    }
}
