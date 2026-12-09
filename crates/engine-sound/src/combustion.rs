//! The combustion event source: every cylinder's blowdown pulse as a discrete
//! event in time, with cycle-to-cycle variation and crank-speed ripple.
//!
//! Port of `combustion-worklet.js` + `combustionSpec` from `pulse.js`.
//! A pulse is `A · onset(t) · (1 - e^(-a·t)) · e^(-b·t)` over one 720° cycle;
//! the output is its pressure GRADIENT (what a pipe radiates), low-passed at the
//! radiation knee and scaled by a per-output calibration (0.25 RMS at 5 loads).
//!
//! Outputs `0..banks` feed the exhaust banks; output `banks` is the intake
//! (the same events shifted 360°).
//!
//! Cost: one pass over the live pulses per sample, with the exponentials
//! stepped multiplicatively instead of recomputed.

use crate::dsp::{Smooth, BLOCK};
use crate::profiles::EngineProfile;
use crate::util::{clamp, exp_neg_small, js_round, Rng};

const TABLE: usize = 8192;
const RADIATION_KNEE_ORDER: f64 = 24.0;
const KNEE_HALF_ORDERS: f64 = 2.0 * RADIATION_KNEE_ORDER;
const ONSET_S: f64 = 60e-6;
const MAX_PULSES: usize = 96;
pub const MAX_OUTPUTS: usize = 3;

#[derive(Clone, Copy, Debug)]
struct Event {
    out: usize,
    angle: f64,
    amp_trim: f64,
    decay_trim: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Pulse {
    out: usize,
    amp: f64,
    a: f64,
    b: f64,
    t: f64,
    ts: f64,
    ea: f64,
    eb: f64,
}

/// Everything derived from the profile; built off the audio thread.
#[derive(Clone, Debug)]
pub struct CombustionSpec {
    events: Vec<Event>,
    pub outputs: usize,
    attack: f64,
    decay: f64,
    hardness: f64,
    ccv: f64,
    jitter_deg: f64,
    gains: Vec<[f64; 5]>,
    seed: u32,
}

fn pulse_at(d: f64, a: f64, b: f64) -> f64 {
    if !(0.0..=1.0).contains(&d) {
        return 0.0;
    }
    (1.0 - (-a * d).exp()) * (-b * d).exp()
}

impl CombustionSpec {
    pub fn new(p: &EngineProfile) -> Self {
        let pu = &p.pulse;
        let jit = pu.jitter / 100.0;
        let seed0 = (p.cylinders as u64) * 2_654_435_761 + js_round(pu.attack * 97.0) as u64 + 7;
        let mut rnd = Rng::from_u64(seed0);
        let n_banks = p.banks.len().clamp(1, MAX_OUTPUTS - 1);
        let mut events = Vec::new();
        let mut intake = Vec::new();
        for b in 0..n_banks {
            for angle in p.bank_angles(b) {
                let amp_trim = 1.0 + (rnd.next_f64() * 2.0 - 1.0) * jit * 2.5;
                let ang_trim = (rnd.next_f64() * 2.0 - 1.0) * jit * 6.0;
                let decay_trim = 1.0 + (rnd.next_f64() * 2.0 - 1.0) * jit * 1.5;
                let u = (angle + ang_trim).rem_euclid(720.0) / 720.0;
                events.push(Event { out: b, angle: u, amp_trim, decay_trim });
                intake.push((angle + ang_trim + 360.0, amp_trim, decay_trim));
            }
        }
        for (a, amp_trim, decay_trim) in intake {
            events.push(Event { out: n_banks, angle: a.rem_euclid(720.0) / 720.0, amp_trim, decay_trim });
        }
        let hardness = clamp(pu.hardness, 0.0, 1.5) / 0.65;

        // Calibration: RMS of the low-passed gradient over one cycle at 5 loads.
        let n = TABLE;
        let k = 1.0 - (-2.0 * std::f64::consts::PI * KNEE_HALF_ORDERS / n as f64).exp();
        let mut gains = Vec::with_capacity(n_banks + 1);
        let mut cyc = vec![0.0; n];
        for o in 0..=n_banks {
            let mut row = [0.0; 5];
            for (li, slot) in row.iter_mut().enumerate() {
                let load = li as f64 / 4.0;
                let h = hardness * load;
                let a = pu.attack * (0.55 + 0.85 * h);
                let b0 = pu.decay * (1.25 - 0.35 * h);
                cyc.iter_mut().for_each(|v| *v = 0.0);
                for e in events.iter().filter(|e| e.out == o) {
                    for (i, c) in cyc.iter_mut().enumerate() {
                        let mut d = i as f64 / n as f64 - e.angle;
                        if d < 0.0 {
                            d += 1.0;
                        }
                        *c += e.amp_trim * pulse_at(d, a, b0 * e.decay_trim);
                    }
                }
                let (mut lp, mut ss) = (0.0, 0.0);
                for pass in 0..2 {
                    for i in 0..n {
                        let g = (cyc[i] - cyc[(i + n - 1) % n]) * n as f64;
                        lp += k * (g - lp);
                        if pass == 1 {
                            ss += lp * lp;
                        }
                    }
                }
                let rms = (ss / n as f64).sqrt();
                *slot = 0.25 / if rms > 0.0 { rms } else { 1.0 };
            }
            gains.push(row);
        }
        events.sort_by(|x, y| x.angle.partial_cmp(&y.angle).unwrap());
        let jit1 = if pu.jitter != 0.0 { pu.jitter } else { 1.0 };
        CombustionSpec {
            events,
            outputs: n_banks + 1,
            attack: pu.attack,
            decay: pu.decay,
            hardness,
            ccv: pu.ccv.unwrap_or(0.012 + 0.012 * jit1),
            jitter_deg: pu.jitter_deg.unwrap_or(0.4 + 0.5 * jit1),
            gains,
            seed: ((p.cylinders as u64 * 40503 + js_round(pu.attack * 131.0) as u64) & 0xffff_ffff) as u32,
        }
    }
}

/// Crank-speed ripple Δω/ω per firing (see `crankRipple` in pulse.js).
pub fn crank_ripple(p: &EngineProfile, rpm: f64, load: f64) -> f64 {
    let j = p.engine_inertia.max(0.02);
    let n = p.cylinders.max(1) as f64;
    let w = (rpm * std::f64::consts::PI / 30.0).max(40.0);
    let t = p.peak_torque * (0.12 + 0.88 * clamp(load, 0.0, 1.0));
    clamp(0.3 * t * (4.0 * std::f64::consts::PI / n) / (j * w * w), 0.0, 0.12)
}

/// Per-frame targets for the source.
#[derive(Clone, Copy, Debug, Default)]
pub struct CombustionControl {
    pub f0: f64,
    pub load: f64,
    pub amp: f64,
    pub rough: f64,
    pub ripple: f64,
    pub low: f64,
}

pub struct Combustion {
    spec: CombustionSpec,
    sr: f64,
    abs: f64,
    pulses: Vec<Pulse>,
    prev_p: [f64; MAX_OUTPUTS],
    lp: [f64; MAX_OUTPUTS],
    cycle_of: Vec<f64>,
    next_at: Vec<f64>,
    rng: Rng,
    v: f64,
    n_fire: f64,
    jitter_cycles: f64,
    // k-rate params, smoothed per block
    f0: Smooth,
    load: Smooth,
    amp: Smooth,
    rough: Smooth,
    ripple: Smooth,
    low: Smooth,
    // per-block derived
    blk_left: usize,
    dph: f64,
    lpk: f64,
    g0: usize,
    gf: f64,
    drag: f64,
}

impl Combustion {
    pub fn new(spec: CombustionSpec, sr: f64) -> Self {
        let next_at = spec.events.iter().map(|e| e.angle).collect();
        let cycle_of = vec![0.0; spec.events.len()];
        let n_fire = spec.events.iter().filter(|e| e.out < spec.outputs - 1).count() as f64;
        let rng = Rng::new(spec.seed);
        let jitter_cycles = spec.jitter_deg / 720.0;
        Combustion {
            sr,
            abs: 0.0,
            pulses: Vec::with_capacity(MAX_PULSES),
            prev_p: [0.0; MAX_OUTPUTS],
            lp: [0.0; MAX_OUTPUTS],
            cycle_of,
            next_at,
            rng,
            v: 0.0,
            n_fire,
            jitter_cycles,
            f0: Smooth::ctl(10.0, 0.02, sr),
            load: Smooth::ctl(0.0, 0.02, sr),
            amp: Smooth::ctl(0.0, 0.02, sr),
            rough: Smooth::ctl(0.0, 0.05, sr),
            ripple: Smooth::ctl(0.0, 0.02, sr),
            low: Smooth::ctl(0.0, 0.02, sr),
            blk_left: 0,
            dph: 0.0,
            lpk: 0.0,
            g0: 0,
            gf: 0.0,
            drag: 0.0,
            spec,
        }
    }

    pub fn outputs(&self) -> usize {
        self.spec.outputs
    }

    pub fn control(&mut self, c: &CombustionControl, immediate: bool) {
        let f0 = clamp(c.f0, 0.02, 4000.0);
        let set = |s: &mut Smooth, v: f64| if immediate { s.jump(v) } else { s.set(v) };
        set(&mut self.f0, f0);
        set(&mut self.load, c.load);
        set(&mut self.amp, c.amp);
        set(&mut self.rough, clamp(c.rough, 0.0, 1.0));
        set(&mut self.ripple, clamp(c.ripple, 0.0, 0.2));
        set(&mut self.low, clamp(c.low, 0.0, 1.0));
    }

    fn gauss(&mut self) -> f64 {
        self.rng.gauss()
    }

    fn schedule(&mut self, k: usize, load: f64, rough: f64, low: f64) {
        let spread = self.jitter_cycles * (0.6 + 1.4 * (1.0 - load)) * (1.0 + 2.0 * rough) * (1.0 + 0.8 * low);
        self.cycle_of[k] += 1.0;
        let g = self.gauss();
        self.next_at[k] = self.cycle_of[k] + self.spec.events[k].angle + clamp(g * spread, -0.02, 0.02);
    }

    fn fire(&mut self, k: usize, load: f64, rough: f64, low: f64, ripple: f64, past: f64, f0: f64) {
        let e = self.spec.events[k];
        let cov = self.spec.ccv * (0.7 + 2.3 * (1.0 - load) * (1.0 - load)) * (1.0 + 2.5 * rough) * (1.0 + low);
        let trim = 1.0 + (e.amp_trim - 1.0) * (1.0 + 1.5 * low);
        let g = self.gauss();
        let mut amp = trim * (1.0 + g * cov).max(0.15);
        if rough > 0.0 && self.rng.next_f64() < 0.06 * rough * rough {
            amp *= 0.12;
        }
        let h = self.spec.hardness * load;
        let a = self.spec.attack * (0.55 + 0.85 * h);
        let g2 = self.gauss();
        let b = self.spec.decay * (1.25 - 0.35 * h) * e.decay_trim * (1.0 + 0.5 * cov * g2);
        let ts = if f0 > 0.0 { past / f0 } else { 0.0 };
        let p = Pulse { out: e.out, amp, a, b, t: past, ts, ea: (-a * past).exp(), eb: (-b * past).exp() };
        if self.pulses.len() >= MAX_PULSES {
            self.pulses.swap_remove(0);
        }
        self.pulses.push(p);
        if e.out < self.spec.outputs - 1 {
            self.v += ripple * amp;
        }
    }

    fn block(&mut self) {
        let f0 = self.f0.tick();
        let load = clamp(self.load.tick(), 0.0, 1.0);
        self.amp.tick();
        self.rough.tick();
        let ripple = self.ripple.tick();
        self.low.tick();
        self.drag = ripple * self.n_fire;
        self.dph = f0 / self.sr;
        let gi = load * 4.0;
        self.g0 = (gi.floor() as usize).min(3);
        self.gf = gi - self.g0 as f64;
        let fc = (KNEE_HALF_ORDERS * f0).min(0.45 * self.sr);
        self.lpk = 1.0 - (-2.0 * std::f64::consts::PI * fc / self.sr).exp();
        self.blk_left = BLOCK;
    }

    /// One sample for every output into `out[..outputs]`.
    #[inline]
    pub fn process(&mut self, out: &mut [f64; MAX_OUTPUTS]) {
        if self.blk_left == 0 {
            self.block();
        }
        self.blk_left -= 1;
        let f0 = self.f0.value;
        let load = clamp(self.load.value, 0.0, 1.0);
        let rough = self.rough.value;
        let ripple = self.ripple.value;
        let low = self.low.value;
        let dph = self.dph;

        let dphv = dph * (1.0 + self.v);
        let invv = if dphv > 1e-9 { 1.0 / dphv } else { 0.0 };
        self.v -= (self.drag + 6.0 * self.v) * dph;
        self.v = clamp(self.v, -0.2, 0.2);
        self.abs += dphv;
        let abs = self.abs;
        for k in 0..self.next_at.len() {
            if abs >= self.next_at[k] {
                let past = (abs - self.next_at[k]).min(1.0);
                self.fire(k, load, rough, low, ripple, past, f0);
                self.schedule(k, load, rough, low);
                while self.next_at[k] < abs {
                    self.schedule(k, load, rough, low);
                }
            }
        }
        // Keep the crank counter small so f64 precision never degrades.
        if self.abs > 1024.0 {
            self.abs -= 1024.0;
            for k in 0..self.next_at.len() {
                self.next_at[k] -= 1024.0;
                self.cycle_of[k] -= 1024.0;
            }
        }

        let mut acc = [0.0; MAX_OUTPUTS];
        let dts = 1.0 / self.sr;
        let onset_lim = 4.0 * ONSET_S;
        let inv_on2 = 1.0 / (ONSET_S * ONSET_S);
        let mut j = 0;
        while j < self.pulses.len() {
            let p = &mut self.pulses[j];
            if p.t > 1.0 || p.b * p.t > 9.0 {
                self.pulses.swap_remove(j);
                continue;
            }
            let on = if p.ts < onset_lim { 1.0 - (-(p.ts * p.ts) * inv_on2).exp() } else { 1.0 };
            acc[p.out] += p.amp * on * (1.0 - p.ea) * p.eb;
            p.t += dphv;
            p.ts += dts;
            p.ea *= exp_neg_small(p.a * dphv);
            p.eb *= exp_neg_small(p.b * dphv);
            j += 1;
        }
        let amp = self.amp.value;
        for o in 0..self.spec.outputs {
            let grad = (acc[o] - self.prev_p[o]) * invv;
            self.prev_p[o] = acc[o];
            self.lp[o] += self.lpk * (grad - self.lp[o]);
            let g = &self.spec.gains[o];
            let gain = g[self.g0] + (g[self.g0 + 1] - g[self.g0]) * self.gf;
            out[o] = self.lp[o] * gain * amp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_at(engine: &str, rpm: f64, load: f64) -> Vec<f64> {
        let p = EngineProfile::builtin(engine).unwrap();
        let sr = 48000.0;
        let mut c = Combustion::new(CombustionSpec::new(&p), sr);
        c.control(&CombustionControl { f0: rpm / 120.0, load, amp: 1.0, ..Default::default() }, true);
        let mut o = [0.0; MAX_OUTPUTS];
        let mut ss = vec![0.0; c.outputs()];
        let n = sr as usize;
        for i in 0..n {
            c.process(&mut o);
            if i > n / 4 {
                for k in 0..c.outputs() {
                    ss[k] += o[k] * o[k];
                }
            }
        }
        ss.iter().map(|s| (s / (n as f64 * 0.75)).sqrt()).collect()
    }

    #[test]
    fn calibrated_level_is_near_quarter_rms() {
        for e in ["v8cross", "i4", "v12", "vtwin", "i6diesel"] {
            for r in rms_at(e, 3000.0, 0.5) {
                assert!(r > 0.12 && r < 0.45, "{e}: {r}");
            }
        }
    }
}
