//! Mechanical and aero layers: gear whine and rattle, the turbo, and the bank
//! of one-shot transients (bangs, crackles, clunks). Port of `layers.js`.

use crate::dsp::{
    cents, sin_cycles, Adaa, Automation, Biquad, ClampedTanh, Phasor, Pink, SawOsc, Seg, Smooth, White,
    BUTTERWORTH_Q_DB, BLOCK,
};
use crate::params::{Params, ShiftPhase};
use crate::profiles::{EngineProfile, GearboxKind, TurboConfig, VehicleProfile};
use crate::util::{clamp, Rng};
use std::sync::OnceLock;

const TC: f64 = 0.02;
const LOOKAHEAD: f64 = 0.004;

// ===========================================================================
// Transmission
// ===========================================================================

pub struct TransmissionLayer {
    sr: f64,
    straight: bool,
    teeth: Vec<f64>,
    final_drive: f64,
    scale: f64,
    cyl: f64,
    idle_rpm: f64,
    white: White,
    pink: Pink,
    mesh1: Phasor,
    mesh2: Phasor,
    runout: Phasor,
    tors: SawOsc,
    mesh_f: Smooth,
    runout_f: Smooth,
    tors_f: Smooth,
    mesh_h2: Smooth,
    mesh_gain: Smooth,
    rat_gain: Smooth,
    mesh_bp: Biquad,
    rat_bp1: Biquad,
    rat_bp2: Biquad,
    blk: usize,
}

impl TransmissionLayer {
    pub fn new(sr: f64, p: &EngineProfile, v: &VehicleProfile) -> Self {
        let straight = false;
        let teeth = if v.gear_teeth.is_empty() { vec![37.0, 31.0, 27.0, 24.0, 22.0, 20.0] } else { v.gear_teeth.clone() };
        TransmissionLayer {
            sr,
            straight,
            teeth,
            final_drive: clamp(v.final_drive, 1.0, 12.0),
            scale: 0.0,
            cyl: clamp(p.cylinders as f64, 1.0, 16.0),
            idle_rpm: p.idle_rpm,
            white: White::new(0x85eb_ca6b),
            pink: Pink::new(0x9e37_79b9),
            mesh1: Phasor::default(),
            mesh2: Phasor::default(),
            runout: Phasor::default(),
            tors: SawOsc::default(),
            mesh_f: Smooth::audio(500.0, TC, sr),
            runout_f: Smooth::audio(20.0, TC, sr),
            tors_f: Smooth::audio(60.0, TC, sr),
            mesh_h2: Smooth::audio(if straight { 0.55 } else { 0.20 }, TC, sr),
            mesh_gain: Smooth::audio(0.0, TC, sr),
            rat_gain: Smooth::audio(0.0, TC, sr),
            mesh_bp: Biquad::bandpass(sr, 500.0, if straight { 9.0 } else { 3.5 }),
            rat_bp1: Biquad::bandpass(sr, 1800.0, 2.0),
            rat_bp2: Biquad::bandpass(sr, 3600.0, 2.5),
            blk: 0,
        }
    }

    fn shaft_rpm(&mut self, p: &Params) -> f64 {
        let w = p.wheel_rpm.abs();
        if self.scale == 0.0 {
            let g = p.gear_ratio;
            if g > 0.05 && w > 50.0 && p.rpm > 200.0 && p.clutch_engaged > 0.9 {
                let implied = p.rpm / w;
                let as_wheel = (implied - g).abs();
                let as_shaft = (implied - g / self.final_drive).abs();
                self.scale = if as_wheel < as_shaft { self.final_drive } else { 1.0 };
            }
        }
        w * if self.scale > 0.0 { self.scale } else { 1.0 }
    }

    pub fn update(&mut self, p: &Params) {
        let gear = p.gear;
        let load = clamp(p.load, 0.0, 1.0);
        let rpm = p.rpm.max(0.0);
        let engaged = clamp(p.clutch_engaged, 0.0, 1.0);
        let shaft = self.shaft_rpm(p);
        let i = gear - 1;
        let mesh = if i >= 0 && (i as usize) < self.teeth.len() { shaft / 60.0 * self.teeth[i as usize] } else { 0.0 };
        let band = if mesh > 0.0 {
            let hf = 1.0 / (1.0 + (mesh / 1800.0).powf(2.4));
            clamp((mesh - 30.0) / 40.0, 0.0, 1.0) * hf
        } else {
            0.0
        };
        let driving = p.torque_sign >= 0.0;
        let tooth = if driving { 0.22 + 0.85 * load } else { 0.34 };
        let in_gear = if gear > 0 && p.gear_ratio.abs() > 1e-3 { 1.0 } else { 0.0 };
        let mute = if matches!(p.shift_phase, ShiftPhase::Open | ShiftPhase::Sync | ShiftPhase::Cut) { 0.05 } else { 1.0 };
        let rise = 0.45 + 0.55 * clamp(shaft / 2500.0, 0.0, 1.0);
        let cut_level = if self.straight { 1.0 } else { 0.42 };
        let whine = 0.065 * cut_level * in_gear * engaged * mute * tooth * band * rise;
        let mesh_hz = if mesh > 0.0 { clamp(mesh, 10.0, 20000.0) } else { 500.0 };
        self.mesh_f.set(mesh_hz);
        let h2 = if self.straight { 0.55 } else { 0.20 };
        self.mesh_h2.set(h2 / (1.0 + (mesh * 2.0 / 2600.0).powf(2.4)));
        self.runout_f.set(clamp(shaft / 60.0 * 2.0, 10.0, 20000.0));
        self.mesh_gain.set(whine);

        let d_rpm = clamp(p.d_rpm.abs() / 4000.0, 0.0, 1.0);
        let slip = clamp(p.clutch_slip.abs() / 800.0, 0.0, 1.0);
        let near_idle = clamp(1.0 - (rpm - self.idle_rpm) / (self.idle_rpm * 1.6).max(200.0), 0.0, 1.0);
        let idle_rattle = engaged * near_idle * (1.0 - 0.7 * load) * if in_gear > 0.0 { 0.4 } else { 1.0 };
        let lash_open = 1.0 - 0.65 * load * in_gear;
        let drive = clamp(0.5 * idle_rattle + 0.75 * d_rpm + 0.7 * slip, 0.0, 1.0) * lash_open;
        self.tors_f.set(clamp(self.cyl * p.f0, 10.0, 20000.0));
        self.rat_gain.set(0.09 * drive * clamp(rpm / (self.idle_rpm * 0.6).max(1.0), 0.0, 1.0));
    }

    #[inline]
    pub fn process(&mut self) -> f64 {
        if self.blk == 0 {
            self.mesh_bp.set_freq(self.mesh_f.value);
            self.blk = BLOCK;
        }
        self.blk -= 1;
        let sr = self.sr;
        let w = self.white.next();
        let pk = self.pink.next();
        let mf = self.mesh_f.tick();
        let mut out = 0.0;
        let mg = self.mesh_gain.tick();
        let h2 = self.mesh_h2.tick();
        let rf = self.runout_f.tick();
        if mg > 1e-7 {
            let s1 = sin_cycles(self.mesh1.step(mf / sr));
            let s2 = sin_cycles(self.mesh2.step(2.0 * mf / sr));
            let nz = self.mesh_bp.process(w) * if self.straight { 0.22 } else { 0.60 };
            let am = 0.85 + 0.15 * sin_cycles(self.runout.step(rf / sr));
            out += (s1 + s2 * h2 + nz) * am * mg;
        } else {
            self.mesh1.step(mf / sr);
            self.mesh2.step(2.0 * mf / sr);
            self.runout.step(rf / sr);
        }
        let rg = self.rat_gain.tick();
        let tf = self.tors_f.tick();
        let saw = self.tors.next(tf, sr);
        let b1 = self.rat_bp1.process(pk);
        let b2 = self.rat_bp2.process(pk);
        out += (b1 + 0.5 * b2) * (0.4 + 0.6 * saw) * rg;
        out
    }
}

// ===========================================================================
// Transients
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransientKind {
    Bang,
    Crackle,
    Clunk,
    Thump,
    Click,
}

struct Preset {
    combustion: bool,
    fa: f64,
    qa: f64,
    fb: f64,
    qb: f64,
    mix_b: f64,
    atk: f64,
    dec: f64,
    lvl: f64,
}

fn preset(k: TransientKind) -> Preset {
    use TransientKind::*;
    let p = |c, fa, qa, fb, qb, mix_b, atk, dec, lvl| Preset { combustion: c, fa, qa, fb, qb, mix_b, atk, dec, lvl };
    match k {
        Bang => p(true, 112.0, 1.6, 680.0, 2.0, 0.58, 0.0050, 0.190, 1.0),
        Crackle => p(true, 700.0, 3.0, 1850.0, 3.6, 0.62, 0.0030, 0.055, 0.5),
        Clunk => p(false, 330.0, 7.0, 1250.0, 6.0, 0.45, 0.0035, 0.075, 0.62),
        Thump => p(false, 95.0, 2.2, 320.0, 3.0, 0.35, 0.0040, 0.130, 0.8),
        Click => p(false, 1500.0, 5.0, 2800.0, 6.0, 0.40, 0.0018, 0.020, 0.16),
    }
}

/// A combustion report: exhaust pop/bang, for camera shake, flames, haptics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pop {
    /// Seconds on the synth's clock at which it sounds.
    pub time: f64,
    pub amp: f64,
}

struct Voice {
    noise: White,
    bp_a: Biquad,
    bp_b: Biquad,
    mix_b: f64,
    gain: Automation,
    busy_until: u64,
    start: u64,
    pending: Option<(f64, f64, f64, f64, f64)>,
    live: bool,
}

pub struct TransientBank {
    sr: f64,
    lookahead: u64,
    max_per_frame: usize,
    pub stolen: u64,
    pub fired: u64,
    pops: [Pop; 64],
    n_pops: usize,
    next_pop: u64,
    prev_phase: ShiftPhase,
    sync_clicks: u32,
    sync_next: u64,
    rng: Rng,
    voices: Vec<Voice>,
    n_comb: usize,
    cursor: [usize; 2],
    makeup: f64,
    cyl: f64,
    idle_rpm: f64,
    size_f: f64,
    size_a: f64,
    burst_count: usize,
    pub overrun_crackle: bool,
}

impl TransientBank {
    pub fn new(sr: f64, p: &EngineProfile) -> Self {
        let count = 16;
        let n_comb = ((count as f64 * 0.62).round() as usize).max(1);
        let voices = (0..count)
            .map(|i| Voice {
                noise: White::new(0x1000_0000 ^ (i as u32).wrapping_mul(0x9e37_79b9)),
                bp_a: Biquad::bandpass(sr, 1000.0, 6.0),
                bp_b: Biquad::bandpass(sr, 3000.0, 8.0),
                mix_b: 0.5,
                gain: Automation::new(0.0),
                busy_until: 0,
                start: 0,
                pending: None,
                live: false,
            })
            .collect();
        let cyl = clamp(p.cylinders as f64, 1.0, 16.0);
        TransientBank {
            sr,
            lookahead: (LOOKAHEAD * sr) as u64,
            max_per_frame: 18,
            stolen: 0,
            fired: 0,
            pops: [Pop::default(); 64],
            n_pops: 0,
            next_pop: 0,
            prev_phase: ShiftPhase::None,
            sync_clicks: 0,
            sync_next: 0,
            rng: Rng::new(0x2545_f491),
            voices,
            n_comb,
            cursor: [0, 0],
            makeup: 9.0,
            cyl,
            idle_rpm: p.idle_rpm,
            size_f: (6.0 / cyl).powf(0.35),
            size_a: (cyl / 6.0).powf(0.30),
            burst_count: clamp(1.0 + (cyl / 5.0).round(), 1.0, 3.0) as usize,
            overrun_crackle: true,
        }
    }

    /// Drain the combustion reports scheduled since the last call.
    pub fn take_pops(&mut self, out: &mut Vec<Pop>) {
        out.extend_from_slice(&self.pops[..self.n_pops]);
        self.n_pops = 0;
    }

    fn secs(&self, s: f64) -> u64 {
        (s.max(0.0) * self.sr) as u64
    }

    pub fn trigger(&mut self, kind: TransientKind, now: u64, at: u64, amp: f64, f_scale: f64, dec_scale: f64) {
        let pre = preset(kind);
        let t = at.max(now + self.lookahead);
        let peak = clamp(amp * pre.lvl, 0.0008, 4.0);
        let fs = clamp(f_scale, 0.2, 5.0);
        let dec = clamp(pre.dec * clamp(dec_scale, 0.2, 6.0), 0.004, 1.5);
        let t_atk = t + self.secs(pre.atk);
        let t_dec = t_atk + self.secs(dec);
        let end = t_dec + self.secs(0.002);
        let (lo, hi, bi) = if pre.combustion { (0, self.n_comb, 0) } else { (self.n_comb, self.voices.len(), 1) };
        let n = hi - lo;
        let mut idx = None;
        for k in 0..n {
            let i = (self.cursor[bi] + k) % n;
            if self.voices[lo + i].busy_until <= t {
                idx = Some(i);
                break;
            }
        }
        let i = idx.unwrap_or_else(|| {
            self.stolen += 1;
            (0..n).min_by_key(|&i| self.voices[lo + i].busy_until).unwrap()
        });
        self.cursor[bi] = (i + 1) % n;
        let v = &mut self.voices[lo + i];
        let nyq = 0.49 * self.sr;
        v.pending = Some((
            clamp(pre.fa * fs, 10.0, nyq),
            pre.qa,
            clamp(pre.fb * fs, 10.0, nyq),
            pre.qb,
            pre.mix_b,
        ));
        v.start = t;
        v.gain.schedule(now, &[(t, 0.0004, Seg::Set), (t_atk, peak, Seg::Linear), (t_dec, 0.0004, Seg::Exp), (end, 0.0, Seg::Set)]);
        v.busy_until = end;
        v.live = true;
        self.fired += 1;
        if pre.combustion && self.n_pops < self.pops.len() {
            self.pops[self.n_pops] = Pop { time: t as f64 / self.sr, amp: clamp(amp, 0.0, 1.0) };
            self.n_pops += 1;
        }
    }

    /// Per frame. `now` is the synth's sample clock.
    pub fn update(&mut self, p: &Params, now: u64) {
        let rpm = p.rpm.max(0.0);
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let la = self.lookahead;
        let mut budget = self.max_per_frame;
        let cut = clamp(p.ev.cut, 0.0, 1.0);
        if cut > 0.0 && budget > 0 {
            let count = budget.min(self.burst_count);
            let mut t = now as f64 / self.sr + LOOKAHEAD + self.rng.next_f64() * 0.008;
            for i in 0..count {
                let fall = 0.72f64.powi(i as i32) * (0.55 + 0.65 * self.rng.next_f64());
                let amp = clamp(0.55 * cut * self.size_a * fall * (0.5 + 0.7 * rn), 0.001, 1.0);
                let kind = if i == 0 || self.rng.next_f64() < 0.45 { TransientKind::Bang } else { TransientKind::Crackle };
                let fsc = self.size_f * (0.75 + 0.6 * self.rng.next_f64());
                let dsc = 0.7 + 0.8 * self.rng.next_f64();
                self.trigger(kind, now, self.secs(t), amp, fsc, dsc);
                t += 0.012 + self.rng.next_f64() * 0.048;
                budget -= 1;
            }
        }
        let pop_ev = clamp(p.ev.pop, 0.0, 1.0);
        if pop_ev > 0.0 && budget > 0 {
            let roll = self.rng.next_f64();
            let big = 0.5 * pop_ev + 0.5 * rn;
            let shape = if roll < 0.34 - 0.16 * big {
                0
            } else if roll < 0.80 - 0.10 * big {
                1
            } else {
                2
            };
            let max_run = clamp(((1.0 + 6.0 / self.cyl.max(3.0)) * (0.6 + 0.7 * self.rng.next_f64())).round(), 2.0, 3.0) as usize;
            let spread = [1, 2, max_run][shape];
            let count = budget.min(spread);
            let punch = [2.6, 2.0, 1.6][shape];
            let size = 0.42 + 1.05 * self.rng.next_f64() * self.rng.next_f64();
            let mut t = now as f64 / self.sr + LOOKAHEAD + self.rng.next_f64() * 0.006;
            for i in 0..count {
                let fall = 0.86f64.powi(i as i32) * (0.6 + 0.8 * self.rng.next_f64());
                let amp = clamp(punch * size * pop_ev * self.size_a * fall * (0.5 + 0.65 * rn), 0.001, 2.0);
                let kind = if i == 0 || self.rng.next_f64() < 0.5 { TransientKind::Bang } else { TransientKind::Crackle };
                let fsc = self.size_f * (0.62 + 0.7 * self.rng.next_f64()) * (1.0 - 0.22 * pop_ev);
                let dsc = 0.7 + 0.9 * self.rng.next_f64();
                self.trigger(kind, now, self.secs(t), amp, fsc, dsc);
                let gap = if shape == 2 { 0.55 } else { 1.0 };
                t += (0.055 + self.rng.next_f64() * 0.16) * (0.6 + 4.0 / self.cyl.max(3.0)) * gap;
                budget -= 1;
            }
        }
        let lash = clamp(p.ev.lash, 0.0, 1.0);
        if lash > 0.0 && budget > 0 {
            let t = now + la;
            let fsc = 0.9 + 0.25 * self.rng.next_f64();
            self.trigger(TransientKind::Clunk, now, t, clamp(0.5 * lash, 0.001, 1.0), fsc, 0.8 + 0.5 * lash);
            budget -= 1;
            if lash > 0.35 && budget > 0 {
                let r = self.rng.next_f64();
                let off = self.secs(0.018 + r * 0.012);
                self.trigger(TransientKind::Clunk, now, t + off, clamp(0.16 * lash, 0.001, 1.0), 1.3, 0.5);
                budget -= 1;
            }
        }
        let eng = clamp(p.ev.engage, 0.0, 1.0);
        if eng > 0.0 && budget > 0 {
            self.trigger(TransientKind::Thump, now, now + la, clamp(0.45 * eng, 0.001, 1.0), 1.0, 0.8 + 0.6 * eng);
            budget -= 1;
        }
        if p.shift_phase == ShiftPhase::Sync {
            if self.prev_phase != ShiftPhase::Sync {
                self.sync_clicks = 0;
                self.sync_next = now;
            }
            if self.sync_clicks < 1 && now >= self.sync_next && budget > 0 {
                let amp = 0.30 + 0.22 * self.rng.next_f64();
                let fsc = 0.85 + 0.4 * self.rng.next_f64();
                self.trigger(TransientKind::Click, now, now + la, amp, fsc, 1.0);
                self.sync_clicks += 1;
                let r = self.rng.next_f64();
                self.sync_next = now + self.secs(0.035 + r * 0.03);
                budget -= 1;
            }
        } else if self.prev_phase == ShiftPhase::Sync {
            self.sync_clicks = 0;
        }
        self.prev_phase = p.shift_phase;

        let pop = clamp(p.pop_intensity, 0.0, 1.0);
        let hot = self.overrun_crackle && pop > 0.30 && rpm > self.idle_rpm * 1.5 && !p.shifting;
        if !hot {
            self.next_pop = now;
            return;
        }
        if self.next_pop < now {
            let r = self.rng.next_f64();
            self.next_pop = now + self.secs(0.01 + r * 0.04);
        }
        let horizon = now + self.secs(0.12);
        let rate = 0.35 + 1.2 * pop * (0.35 + 0.65 * rn) * (self.cyl / 6.0);
        while self.next_pop < horizon && budget > 0 {
            let t = self.next_pop.max(now + la);
            let amp = clamp(
                0.30 * pop * self.size_a * (0.25 + 1.5 * self.rng.next_f64() * self.rng.next_f64()) * (0.45 + 0.55 * rn),
                0.001,
                1.0,
            );
            let kind = if self.rng.next_f64() < 0.4 { TransientKind::Bang } else { TransientKind::Crackle };
            let fsc = self.size_f * (0.7 + 0.9 * self.rng.next_f64());
            let dsc = 0.6 + 0.9 * self.rng.next_f64();
            self.trigger(kind, now, t, amp, fsc, dsc);
            let r = self.rng.next_f64() * self.rng.next_f64();
            self.next_pop = t + self.secs((0.25 + 2.2 * r) / rate.max(0.4));
            budget -= 1;
        }
        if self.next_pop < now {
            self.next_pop = now;
        }
    }

    /// One sample: (mechanical, combustion), both after the bank's makeup.
    #[inline]
    pub fn process(&mut self, t: u64) -> (f64, f64) {
        let (mut mech, mut comb) = (0.0, 0.0);
        for (i, v) in self.voices.iter_mut().enumerate() {
            if !v.live {
                continue;
            }
            if let Some((fa, qa, fb, qb, mb)) = v.pending {
                if t >= v.start {
                    v.bp_a.set_freq_q(fa, qa);
                    v.bp_b.set_freq_q(fb, qb);
                    v.bp_a.reset();
                    v.bp_b.reset();
                    v.mix_b = mb;
                    v.pending = None;
                }
            }
            let g = v.gain.tick(t);
            if !v.gain.active() && g == 0.0 {
                v.live = false;
                continue;
            }
            let n = v.noise.next();
            let y = (v.bp_a.process(n) + v.mix_b * v.bp_b.process(n)) * g;
            if i < self.n_comb {
                comb += y;
            } else {
                mech += y;
            }
        }
        (mech * self.makeup, comb * self.makeup)
    }
}

// ===========================================================================
// Turbo
// ===========================================================================

const TURBO_AIR_HZ: f64 = 11500.0;
const TURBO_AIR_DB: f64 = -4.5;
const TURBO_WHINE_MAX_HZ: f64 = 7200.0;
const BLADES: f64 = 11.0;

fn blade_table() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    T.get_or_init(|| {
        let n = 2048;
        // Real high-speed compressor blade-pass is dominated by fundamental + 2nd/3rd
        // harmonics; keeping harmonics <= 3 also prevents aliasing up to 7.5 kHz @ 48 kHz.
        let mut v: Vec<f64> = (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                let tau = 2.0 * std::f64::consts::PI * t;
                (tau).sin() + 0.24 * (2.0 * tau).sin() + 0.08 * (3.0 * tau).sin()
            })
            .collect();
        let m = v.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        v.iter_mut().for_each(|x| *x /= m);
        v
    })
}

/// The surge/flutter pulse shape, input -1..1 mapped across one cycle.
#[inline(always)]
fn surge_pulse(x: f64) -> f64 {
    const RISE: f64 = 0.24;
    let t = clamp((x + 1.0) * 0.5, 0.0, 1.0);
    let a = if t < RISE { 0.5 - 0.5 * (std::f64::consts::PI * t / RISE).cos() } else { 1.0 };
    a * (-4.5 * (t - RISE).max(0.0)).exp()
}

macro_rules! sm {
    ($sr:expr, $v:expr) => {
        Smooth::audio($v, TC, $sr)
    };
    ($sr:expr, $v:expr, $tc:expr) => {
        Smooth::audio($v, $tc, $sr)
    };
}

pub struct TurboLayer {
    sr: f64,
    // config
    inertia: f64,
    max_boost: f64,
    bov_level: f64,
    surge_trim: f64,
    valve: u8,
    flutter_hz: f64,
    screamer: bool,
    anti_lag: bool,
    boost_rpm: f64,
    whine_ref: f64,
    redline: f64,
    surge_level: f64,
    // state
    pub spool: f64,
    pub boost: f64,
    vent: f64,
    surge: f64,
    climb: f64,
    lift_rate: f64,
    lift_pitch: f64,
    lift_tau: f64,
    prev_throttle: f64,
    prev_shifting: bool,
    closed_t: f64,
    rng: Rng,
    // sources
    white: White,
    grain_noise: Pink,
    air_noise: Pink,
    blade_ph: Phasor,
    wander1: Phasor,
    wander2: Phasor,
    shaft_ph: Phasor,
    hi_ph: Phasor,
    fw_ph: Phasor,
    wg_saw: SawOsc,
    buzz_saw: SawOsc,
    surge_saw: SawOsc,
    grain_curve: ClampedTanh,
    grain_adaa: Adaa,
    // filters
    grain_bp: Biquad,
    whine_bp: Biquad,
    whine_noise_bp: Biquad,
    airflow_hp: Biquad,
    airflow_lp: Biquad,
    hiss_bp: Biquad,
    bov_bp: Biquad,
    bov_hiss_hp: Biquad,
    wg_bp: Biquad,
    buzz_bp: Biquad,
    surge_body: Biquad,
    surge_edge: Biquad,
    whoosh_bp: Biquad,
    surge_lp: Biquad,
    fw_bp: Biquad,
    air_lp: Biquad,
    air_shelf: Biquad,
    // smoothed controls
    whine_hz: Smooth,
    whine_gain: Smooth,
    whine_noise_gain: Smooth,
    airflow_gain: Smooth,
    airflow_lp_f: Smooth,
    wander_d1: Smooth,
    wander_d2: Smooth,
    grain_depth: Smooth,
    whine_drive: Smooth,
    grain_f: Smooth,
    shaft_f: Smooth,
    shaft_depth: Smooth,
    wg_f: Smooth,
    wg_bp_f: Smooth,
    wg_level: Smooth,
    wg_grain: Smooth,
    hiss_gain: Smooth,
    hiss_grain: Smooth,
    hiss_f: Smooth,
    whoosh_gain: Smooth,
    whoosh_grain: Smooth,
    whoosh_f: Smooth,
    buzz_f: Smooth,
    buzz_bp_f: Smooth,
    buzz_gain: Smooth,
    hi_f: Smooth,
    hi_gain: Smooth,
    hi_grain: Smooth,
    hi_wander: Smooth,
    surge_f: Smooth,
    surge_body_f: Smooth,
    surge_edge_f: Smooth,
    surge_chirp: Smooth,
    surge_jitter: Smooth,
    surge_body_lvl: Smooth,
    surge_edge_lvl: Smooth,
    fw_f: Smooth,
    hi_surge_lvl: Smooth,
    hi_chirp: Smooth,
    hi_chirp_n: Smooth,
    // BOV automation
    bov_f: Automation,
    bov_q: Automation,
    bov_gain: Automation,
    bov_hiss: Automation,
    blk: usize,
    last_pulse: f64,
    last_grain: f64,
}

pub struct TurboOut {
    /// Into the turbo bus.
    pub out: f64,
    /// Into every exhaust bank (the surge's body, heard through the pipe).
    pub surge_send: f64,
}

impl TurboLayer {
    pub fn new(sr: f64, p: &EngineProfile, t: &TurboConfig) -> Self {
        let bw = BUTTERWORTH_Q_DB;
        let redline = p.redline_rpm;
        let order = t.whine_order;
        let mut s = TurboLayer {
            sr,
            inertia: clamp(t.inertia, 0.05, 3.0),
            max_boost: clamp(t.max_boost, 0.0, 5.0),
            bov_level: clamp(t.bov, 0.0, 2.0),
            surge_trim: clamp(t.surge, 0.0, 3.0),
            valve: t.valve_kind(),
            flutter_hz: clamp(t.flutter_hz, 3.0, 30.0),
            screamer: t.has_screamer(),
            anti_lag: t.has_anti_lag(),
            boost_rpm: clamp(t.boost_rpm, 800.0, 9000.0).min(0.65 * redline),
            whine_ref: clamp(redline / 120.0 * order * 2.4, 1500.0, TURBO_WHINE_MAX_HZ),
            redline,
            surge_level: 1.0,
            spool: 0.0,
            boost: 0.0,
            vent: 0.0,
            surge: 0.0,
            climb: 0.0,
            lift_rate: 13.0,
            lift_pitch: 1.0,
            lift_tau: 0.26,
            prev_throttle: 0.0,
            prev_shifting: false,
            closed_t: 0.0,
            rng: Rng::new(0x51ed_270b),
            white: White::new(0x7f4a_7c15),
            grain_noise: Pink::new(0x2f6b_3c11),
            air_noise: Pink::new(0x0bad_5eed),
            blade_ph: Phasor::default(),
            wander1: Phasor::default(),
            wander2: Phasor::default(),
            shaft_ph: Phasor::default(),
            hi_ph: Phasor::default(),
            fw_ph: Phasor::default(),
            wg_saw: SawOsc::default(),
            buzz_saw: SawOsc::default(),
            surge_saw: SawOsc::default(),
            grain_curve: ClampedTanh::new(2.4 * 1.55, 2.4 * 0.45),
            grain_adaa: Adaa::default(),
            grain_bp: Biquad::bandpass(sr, 55.0, 0.6),
            whine_bp: Biquad::bandpass(sr, 1500.0, 1.5),
            whine_noise_bp: Biquad::bandpass(sr, 800.0, 6.0),
            airflow_hp: Biquad::highpass(sr, 280.0, 0.5),
            airflow_lp: Biquad::lowpass(sr, 1400.0, 0.5),
            hiss_bp: Biquad::bandpass(sr, 2000.0, 0.8),
            bov_bp: Biquad::bandpass(sr, 2400.0, 7.0),
            bov_hiss_hp: Biquad::highpass(sr, 1800.0, bw),
            wg_bp: Biquad::bandpass(sr, 1500.0, 0.6),
            buzz_bp: Biquad::bandpass(sr, 1500.0, 1.2),
            surge_body: Biquad::bandpass(sr, 3000.0, 1.1),
            surge_edge: Biquad::bandpass(sr, 5200.0, 0.8),
            whoosh_bp: Biquad::bandpass(sr, 5000.0, 0.7),
            surge_lp: Biquad::lowpass(sr, 6500.0, bw),
            fw_bp: Biquad::bandpass(sr, 7000.0, 3.0),
            air_lp: Biquad::lowpass(sr, TURBO_AIR_HZ, bw),
            air_shelf: Biquad::highshelf(sr, 2600.0, TURBO_AIR_DB),
            whine_hz: sm!(sr, 1000.0),
            whine_gain: sm!(sr, 0.0),
            whine_noise_gain: sm!(sr, 0.0),
            airflow_gain: sm!(sr, 0.0, 0.05),
            airflow_lp_f: sm!(sr, 1400.0),
            wander_d1: sm!(sr, 0.0, 0.08),
            wander_d2: sm!(sr, 0.0, 0.08),
            grain_depth: sm!(sr, 0.0, 0.05),
            whine_drive: sm!(sr, 1.0),
            grain_f: sm!(sr, 55.0),
            shaft_f: sm!(sr, 180.0),
            shaft_depth: sm!(sr, 0.0),
            wg_f: sm!(sr, 24.0, 0.05),
            wg_bp_f: sm!(sr, 1500.0),
            wg_level: sm!(sr, 0.0, 0.05),
            wg_grain: sm!(sr, 0.0, 0.05),
            hiss_gain: sm!(sr, 0.0),
            hiss_grain: sm!(sr, 0.0, 0.05),
            hiss_f: sm!(sr, 2000.0),
            whoosh_gain: sm!(sr, 0.0, 0.04),
            whoosh_grain: sm!(sr, 0.0, 0.05),
            whoosh_f: sm!(sr, 5000.0),
            buzz_f: sm!(sr, 60.0),
            buzz_bp_f: sm!(sr, 1500.0),
            buzz_gain: sm!(sr, 0.0),
            hi_f: sm!(sr, 6000.0),
            hi_gain: sm!(sr, 0.0),
            hi_grain: sm!(sr, 0.0, 0.05),
            hi_wander: sm!(sr, 0.0, 0.08),
            surge_f: sm!(sr, 16.0, 0.03),
            surge_body_f: sm!(sr, 3000.0, 0.04),
            surge_edge_f: sm!(sr, 5200.0, 0.04),
            surge_chirp: sm!(sr, 0.0, 0.04),
            surge_jitter: sm!(sr, 0.0, 0.04),
            surge_body_lvl: sm!(sr, 0.0, 0.03),
            surge_edge_lvl: sm!(sr, 0.0, 0.03),
            fw_f: sm!(sr, 7000.0, 0.03),
            hi_surge_lvl: sm!(sr, 0.0, 0.03),
            hi_chirp: sm!(sr, 0.0, 0.04),
            hi_chirp_n: sm!(sr, 0.0, 0.04),
            bov_f: Automation::new(2400.0),
            bov_q: Automation::new(7.0),
            bov_gain: Automation::new(0.0),
            bov_hiss: Automation::new(0.0),
            blk: 0,
            last_pulse: 0.0,
            last_grain: 0.0,
        };
        s.whine_hz.jump(s.whine_ref * (0.20 + 0.80 * 0.05f64.powf(1.15)));
        s
    }

    pub fn update(&mut self, p: &Params, now: u64) {
        let dt = clamp(p.dt, 0.0, 0.25);
        let load = clamp(p.load, 0.0, 1.0);
        let thr = clamp(p.throttle, 0.0, 1.0);
        let rn = clamp(p.rpm_norm, 0.0, 1.0);
        let shifting = p.shifting;
        let als = self.anti_lag && thr < 0.12 && rn > 0.15;
        let full = (0.6 * self.redline).max(self.boost_rpm + 1500.0);
        let on_gate = clamp((p.rpm - self.boost_rpm) / (full - self.boost_rpm), 0.0, 1.0);
        let flow_load = if p.limiter { load.max(0.95 * thr) } else { load };
        let drive = if als { 0.7 * (0.3 + 0.7 * rn) } else { clamp(flow_load * (0.08 + 0.92 * on_gate), 0.0, 1.0) };
        let coasting = thr < 0.12;
        let climb_now = clamp((drive - self.spool) * 3.0, 0.0, 1.0);
        self.climb += (climb_now - self.climb) * (dt / 0.08).min(1.0);
        let tau = if drive > self.spool {
            self.inertia * 1.1
        } else {
            self.inertia * if coasting { 0.45 } else { 1.3 }
        };
        let alpha = if dt > 0.0 { 1.0 - (-dt / tau.max(1e-3)).exp() } else { 0.0 };
        self.spool += (drive - self.spool) * alpha;
        let floor = 0.04 + 0.07 * rn;
        self.spool = clamp(if self.spool.is_finite() { self.spool.max(floor) } else { floor }, 0.0, 1.0);
        if self.vent > 0.0 {
            self.vent *= (-dt / 0.18).exp();
            if self.vent < 1e-3 {
                self.vent = 0.0;
            }
        }
        self.boost = clamp(self.spool * self.spool * (1.0 - 0.92 * self.vent), 0.0, 1.0);

        let sp = self.spool;
        // Real turbocharger blade-pass sweeps ~1.8 kHz (idle spin) -> ~4.5 kHz (mid boost) -> ~7.2 kHz (full boost)
        let whine_hz = (self.whine_ref * (0.20 + 0.80 * sp.max(0.05).powf(1.15))).max(1200.0);
        self.whine_hz.set(whine_hz);
        let aero = sp * sp;
        let flow = clamp(load.max(thr * 0.7), 0.0, 1.0);
        let whine_lvl = 0.065 * aero * (0.62 + 0.38 * flow);
        self.whine_gain.set(whine_lvl);
        self.whine_noise_gain.set(0.26 * aero * (0.5 + 0.5 * flow));
        self.airflow_gain.set(0.20 * (0.15 + 0.85 * sp) * sp * (0.25 + 0.75 * flow));
        self.airflow_lp_f.set(900.0 + 1300.0 * sp);
        let wander = 26.0 * (1.0 - 0.75 * sp);
        self.wander_d1.set(wander);
        self.wander_d2.set(wander * 0.4);
        self.grain_depth.set(whine_lvl * (0.55 - 0.30 * sp));
        self.whine_drive.set(0.8 + 0.5 * sp);
        self.grain_f.set(28.0 + 120.0 * sp);
        self.shaft_f.set(clamp(whine_hz / BLADES, 40.0, 900.0));
        self.shaft_depth.set(whine_lvl * (0.45 - 0.25 * sp));
        let near_ceiling = clamp((sp - 0.40) / 0.30, 0.0, 1.0) * clamp((rn - 0.40) / 0.30, 0.0, 1.0);
        let gate = near_ceiling * thr * if self.screamer { 1.3 } else { 0.7 };
        self.wg_f.set(18.0 + 12.0 * near_ceiling + 8.0 * rn);
        self.wg_bp_f.set(if self.screamer { 900.0 } else { 1400.0 } + 1300.0 * sp);
        self.wg_level.set(gate);
        self.wg_grain.set(gate * 0.5);
        let rush = 0.10 * aero * (0.45 + 0.55 * flow);
        self.hiss_gain.set(rush);
        self.hiss_grain.set(rush * 0.65);
        self.hiss_f.set(clamp(whine_hz * 1.4, 2200.0, 10500.0));
        let near_surge = clamp((self.boost - 0.12) / 0.45, 0.0, 1.0) * thr * (1.0 - 0.75 * rn);
        let whoosh = 0.18 * (near_surge + 0.6 * self.climb * sp.sqrt());
        self.whoosh_gain.set(whoosh);
        self.whoosh_grain.set(whoosh * 0.6);
        self.whoosh_f.set(clamp(4000.0 + 3500.0 * sp, 3000.0, 8000.0));
        let buzz = 0.07 * clamp((sp - 0.62) / 0.25, 0.0, 1.0) * flow;
        self.buzz_f.set(clamp(whine_hz / BLADES, 40.0, 900.0));
        self.buzz_bp_f.set(clamp(whine_hz * 1.15, 1000.0, 10000.0));
        self.buzz_gain.set(buzz);
        self.hi_f.set(clamp(7500.0 + 7000.0 * sp.powf(1.2), 5000.0, 15500.0));
        let hi = 0.022 * aero * (0.55 + 0.45 * flow);
        self.hi_gain.set(hi);
        self.hi_grain.set(hi * 0.4);
        self.hi_wander.set(12.0 * (1.0 - 0.6 * sp));

        let bov = clamp(p.ev.bov, 0.0, 1.0);
        if bov > 0.0 {
            self.fire_bov(now, bov);
        }
        self.step_surge(dt, thr, rn, shifting, p);
        self.prev_throttle = thr;
        self.prev_shifting = shifting;
    }

    fn step_surge(&mut self, dt: f64, thr: f64, rn: f64, shifting: bool, p: &Params) {
        const BODY: f64 = 6.5;
        const FW: f64 = 1.6;
        self.surge *= (-dt / self.lift_tau).exp();
        self.closed_t = if thr < 0.10 { self.closed_t + dt } else { 0.0 };
        if self.surge < 1e-3 {
            self.surge = 0.0;
        }
        let closed = thr < 0.10;
        let just_closed = closed && self.prev_throttle >= 0.25;
        let dropped = (self.prev_throttle - thr) > 0.2 && thr < 0.5;
        let shift_cut = shifting && !self.prev_shifting;
        let allow = if self.anti_lag { 0.0 } else { 1.0 };
        let head = clamp((self.spool - 0.12) / 0.28, 0.0, 1.0);
        let relief = if self.valve == 0 { 1.0 } else { clamp(1.0 - 0.9 * self.bov_level, 0.15, 1.0) };
        let stall = head * relief * allow;
        let shift_arm = match p.gearbox {
            GearboxKind::Dct => 0.35,
            GearboxKind::Auto => 0.15,
            GearboxKind::Manual => 1.0,
        };
        let arm = if just_closed || dropped {
            stall
        } else if shift_cut {
            stall * shift_arm
        } else {
            0.0
        };
        if arm > 0.0 {
            if self.surge < 0.1 {
                let (r1, r2, r3) = (self.rng.next_f64(), self.rng.next_f64(), self.rng.next_f64());
                self.lift_rate = self.flutter_hz * (0.7 + 0.45 * rn + 0.35 * self.boost) * (0.85 + 0.3 * r1);
                self.lift_pitch = (0.85 + 0.25 * rn) * (0.92 + 0.16 * r2);
                self.lift_tau = 0.10 + 0.10 * r3 + 0.04 * self.boost;
            }
            self.surge = self.surge.max(arm);
        }
        if closed && stall > 0.06 && self.closed_t < 0.15 {
            self.surge = self.surge.max(stall * 0.8);
        }
        let reopening = thr > 0.5 || thr > self.prev_throttle + 0.05;
        if !closed && !shifting && reopening {
            self.surge *= (-dt / 0.11).exp();
        }
        let s = clamp(self.surge, 0.0, 1.0);
        self.surge_f.set(clamp(self.lift_rate * (0.7 + 0.45 * s), 10.0, 20000.0));
        self.surge_body_f.set((2400.0 + 700.0 * s + 500.0 * rn) * self.lift_pitch);
        self.surge_edge_f.set((4600.0 + 600.0 * s + 600.0 * rn) * self.lift_pitch);
        self.surge_chirp.set(600.0 * s);
        self.surge_jitter.set(18.0 * s);
        let overrun = clamp(p.overrun, 0.0, 1.0);
        let engine_mix = (0.6 + 0.4 * rn) * (0.8 + 0.3 * overrun);
        let amp = self.surge_level * self.surge_trim;
        self.surge_body_lvl.set(BODY * amp * s * engine_mix);
        self.surge_edge_lvl.set(0.25 * amp * s * s * engine_mix);
        self.fw_f.set(clamp(5500.0 + 3500.0 * self.spool, 4500.0, 9500.0));
        self.hi_surge_lvl.set(FW * amp * s * engine_mix);
        self.hi_chirp.set(900.0 * s);
        self.hi_chirp_n.set(900.0 * s);
    }

    fn fire_bov(&mut self, now: u64, strength: f64) {
        if self.valve == 0 {
            return;
        }
        let recirc = self.valve == 2;
        let stored = clamp(self.boost, 0.0, 1.0);
        let amp = clamp(
            self.bov_level * 1.35 * strength * (0.15 + 0.85 * stored) * if recirc { 0.3 } else { 1.0 },
            0.0005,
            2.5,
        );
        let dur = clamp(0.11 + 0.26 * stored, 0.05, 0.5);
        let sr = self.sr;
        let at = |s: f64| now + ((LOOKAHEAD + s) * sr) as u64;
        let f_hi = clamp(if recirc { 1300.0 } else { 2600.0 } + 1800.0 * stored, 10.0, 20000.0);
        let f_lo = clamp(if recirc { 300.0 } else { 520.0 } + 180.0 * stored, 10.0, 20000.0);
        self.bov_f.schedule(now, &[(at(0.0), f_hi, Seg::Set), (at(dur * 0.8), f_lo, Seg::Exp)]);
        self.bov_q.schedule(
            now,
            &[(at(0.0), if recirc { 1.5 } else { 4.5 }, Seg::Set), (at(dur * 0.6), if recirc { 3.0 } else { 11.0 }, Seg::Linear)],
        );
        if !recirc {
            self.bov_hiss.schedule(
                now,
                &[
                    (at(0.0), 0.0004, Seg::Set),
                    (at(0.008), amp * 0.45, Seg::Linear),
                    (at(dur * 0.9), 0.0004, Seg::Exp),
                    (at(dur), 0.0, Seg::Set),
                ],
            );
        }
        self.bov_gain.schedule(
            now,
            &[
                (at(0.0), 0.0004, Seg::Set),
                (at(0.012), amp, Seg::Linear),
                (at(dur), 0.0004, Seg::Exp),
                (at(dur + 0.005), 0.0, Seg::Set),
            ],
        );
        self.vent = clamp(self.bov_level, 0.15, 1.0);
        self.spool *= 0.97;
    }

    /// Boost pressure as the sound hears it, bar.
    pub fn boost_bar(&self) -> f64 {
        self.boost * self.max_boost
    }

    #[inline]
    pub fn process(&mut self, t: u64) -> TurboOut {
        let sr = self.sr;
        if self.blk == 0 {
            // Filter frequencies, including the audio-rate chirps, per block.
            self.grain_bp.set_freq(self.grain_f.value);
            let wh = self.whine_hz.value;
            self.whine_bp.set_freq(clamp(wh * 1.25, 10.0, 20000.0));
            self.whine_noise_bp.set_freq(clamp(wh, 10.0, 20000.0));
            self.airflow_lp.set_freq(self.airflow_lp_f.value);
            self.hiss_bp.set_freq(self.hiss_f.value);
            self.wg_bp.set_freq(self.wg_bp_f.value);
            self.buzz_bp.set_freq(self.buzz_bp_f.value);
            self.whoosh_bp.set_freq(self.whoosh_f.value);
            let pc = self.last_pulse;
            self.surge_body.set_freq(clamp(self.surge_body_f.value + self.surge_chirp.value * pc, 10.0, 0.49 * sr));
            self.surge_edge.set_freq(self.surge_edge_f.value);
            self.fw_bp.set_freq(clamp(self.fw_f.value + self.hi_chirp_n.value * pc, 10.0, 0.49 * sr));
            self.bov_bp.set_freq_q(self.bov_f.value, self.bov_q.value);
            self.blk = BLOCK;
        }
        self.blk -= 1;
        self.bov_f.tick(t);
        self.bov_q.tick(t);

        let w = self.white.next();
        let g = self.grain_bp.process(self.grain_noise.next());
        self.last_grain = g;
        let w1 = sin_cycles(self.wander1.step(0.31 / sr));
        let w2 = sin_cycles(self.wander2.step(2.17 / sr));

        // whine
        let wh = self.whine_hz.tick();
        let det = self.wander_d1.tick() * w1 + self.wander_d2.tick() * w2;
        let tab = blade_table();
        let ph = self.blade_ph.step(wh * cents(det) / sr) * (tab.len() - 1) as f64;
        let i = ph as usize;
        let blade = tab[i] + (tab[i + 1] - tab[i]) * (ph - i as f64);
        let shaped = self.grain_adaa.process(&self.grain_curve, blade * self.whine_drive.tick());
        let shaft = sin_cycles(self.shaft_ph.step(self.shaft_f.tick() / sr));
        let wgain = self.whine_gain.tick() + self.grain_depth.tick() * g + self.shaft_depth.tick() * shaft;
        let mut bus = self.whine_bp.process(shaped) * wgain;
        bus += self.whine_noise_bp.process(w) * self.whine_noise_gain.tick();
        // airflow
        let air = self.airflow_lp.process(self.airflow_hp.process(self.air_noise.next()));
        self.airflow_lp_f.tick();
        bus += air * self.airflow_gain.tick();
        // rush
        self.hiss_f.tick();
        bus += self.hiss_bp.process(w) * (self.hiss_gain.tick() + self.hiss_grain.tick() * g);
        // BOV
        let bg = self.bov_gain.tick(t);
        let bh = self.bov_hiss.tick(t);
        if bg > 0.0 {
            bus += self.bov_bp.process(w) * bg;
        }
        if bh > 0.0 {
            bus += self.bov_hiss_hp.process(w) * bh;
        }
        // wastegate hunting
        let wgf = self.wg_f.tick() + 6.0 * g;
        let wgp = surge_pulse(self.wg_saw.next_ramp(clamp(wgf, 1.0, 400.0), sr));
        self.wg_bp_f.tick();
        let wgl = self.wg_level.tick() + self.wg_grain.tick() * g;
        if wgl.abs() > 1e-7 {
            bus += self.wg_bp.process(w) * (0.05 + wgp) * wgl;
        }
        // buzz
        let bz = self.buzz_saw.next(self.buzz_f.tick(), sr);
        self.buzz_bp_f.tick();
        bus += self.buzz_bp.process(bz) * self.buzz_gain.tick();

        let mut out = self.air_shelf.process(self.air_lp.process(bus));

        // high whistle
        let hf = self.hi_f.tick() * cents(self.hi_wander.tick() * w2);
        let hi = sin_cycles(self.hi_ph.step(hf / sr));
        out += hi * (self.hi_gain.tick() + self.hi_grain.tick() * g);

        // surge / flutter
        let sf = self.surge_f.tick() + self.surge_jitter.tick() * g;
        let pc = surge_pulse(self.surge_saw.next_ramp(clamp(sf, 0.5, 400.0), sr));
        self.last_pulse = pc;
        self.surge_body_f.tick();
        self.surge_chirp.tick();
        self.surge_edge_f.tick();
        let body = self.surge_body.process(w) * pc * self.surge_body_lvl.tick();
        let edge = self.surge_edge.process(w) * pc * self.surge_edge_lvl.tick();
        self.whoosh_f.tick();
        let whoosh = self.whoosh_bp.process(w) * (self.whoosh_gain.tick() + self.whoosh_grain.tick() * g);
        out += self.surge_lp.process(0.7 * (body + edge) + whoosh);
        let fwf = self.fw_f.tick();
        self.hi_chirp_n.tick();
        let fw_tone = sin_cycles(self.fw_ph.step((fwf + self.hi_chirp.tick() * pc) / sr));
        let fw = (fw_tone * 0.2 + self.fw_bp.process(w) * 3.2) * pc * self.hi_surge_lvl.tick();
        out += fw;
        let _ = self.grain_f.tick();
        TurboOut { out, surge_send: body * 0.55 }
    }
}
