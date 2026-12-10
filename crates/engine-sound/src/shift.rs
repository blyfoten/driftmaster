//! Gear-shift state machine: cut → open → sync → engage → lash → shuffle.
//!
//! The controller only issues COMMANDS (gear, gearbox-in-neutral, clutch
//! engagement, torque cut, throttle override, synchroniser target). Inertias,
//! the spring, the backlash and impact detection live in `physics.rs`; the
//! lash event is fired by the physics when contact actually happens.

use crate::params::ShiftPhase;
use crate::physics::Drivetrain;
use crate::profiles::GearboxKind;
use crate::util::{clamp, RPM_PER_RADS};

/// Per-gearbox character. `*_f` are fractions of `shift_time_ms`; `*_min` are
/// absolute floors in seconds.
#[derive(Clone, Copy, Debug)]
pub struct GearboxTiming {
    pub cut_f: f64,
    pub open_f: f64,
    pub sync_f: f64,
    pub engage_f: f64,
    pub cut_min: f64,
    pub open_min: f64,
    pub sync_min: f64,
    pub engage_min: f64,
    pub open_clutch: f64,
    pub engage_start: f64,
    pub cut_depth: f64,
    pub cut_bang: f64,
    pub blip: f64,
    pub blip_tol_rpm: f64,
    pub lash_max: f64,
    pub shuffle: f64,
    pub open_stretch: f64,
}

impl GearboxKind {
    pub fn timing(self) -> GearboxTiming {
        match self {
            GearboxKind::Manual => GearboxTiming {
                cut_f: 0.30, open_f: 0.30, sync_f: 0.15, engage_f: 0.35,
                cut_min: 0.030, open_min: 0.035, sync_min: 0.018, engage_min: 0.050,
                open_clutch: 0.0, engage_start: 0.0, cut_depth: 1.0, cut_bang: 0.85,
                blip: 0.85, blip_tol_rpm: 130.0, lash_max: 0.170, shuffle: 0.360, open_stretch: 2.6,
            },
            GearboxKind::Dct => GearboxTiming {
                cut_f: 0.30, open_f: 0.25, sync_f: 0.15, engage_f: 0.60,
                cut_min: 0.012, open_min: 0.010, sync_min: 0.008, engage_min: 0.028,
                open_clutch: 0.10, engage_start: 0.40, cut_depth: 1.0, cut_bang: 1.0,
                blip: 1.0, blip_tol_rpm: 60.0, lash_max: 0.090, shuffle: 0.260, open_stretch: 2.0,
            },
            GearboxKind::Auto => GearboxTiming {
                cut_f: 0.20, open_f: 0.25, sync_f: 0.18, engage_f: 0.90,
                cut_min: 0.020, open_min: 0.025, sync_min: 0.018, engage_min: 0.090,
                open_clutch: 0.0, engage_start: 0.12, cut_depth: 0.55, cut_bang: 0.15,
                blip: 0.35, blip_tol_rpm: 220.0, lash_max: 0.200, shuffle: 0.420, open_stretch: 1.6,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShiftController {
    pub kind: GearboxKind,
    k: GearboxTiming,
    s: f64,
    pub gear_count: usize,
    pub idle_rpm: f64,
    pub redline_rpm: f64,
    pub rev_match: bool,
    pub auto_shift: bool,
    pub up_frac_low: f64,
    pub up_frac_high: f64,
    pub down_frac_low: f64,
    pub down_frac_high: f64,
    pub kickdown_throttle: f64,
    pub min_shift_interval: f64,
    t_cut: f64,
    t_open: f64,
    t_sync: f64,
    t_engage: f64,
    pub phase: ShiftPhase,
    t: f64,
    from: i32,
    to: i32,
    is_down: bool,
    rev_target_w: f64,
    since_shift: f64,
    contact_seen: bool,
    blip_held: bool,
}

impl Default for ShiftController {
    fn default() -> Self {
        ShiftController::new(GearboxKind::Manual, 120.0, 6, 800.0, 7000.0, true, true)
    }
}

impl ShiftController {
    pub fn new(kind: GearboxKind, shift_time_ms: f64, gear_count: usize, idle_rpm: f64, redline_rpm: f64,
               auto_shift: bool, rev_match: bool) -> Self {
        let mut s = ShiftController {
            kind,
            k: kind.timing(),
            s: (shift_time_ms / 1000.0).max(0.02),
            gear_count,
            idle_rpm,
            redline_rpm,
            rev_match,
            auto_shift,
            up_frac_low: 0.55,
            up_frac_high: 0.936,
            down_frac_low: 0.28,
            down_frac_high: 0.44,
            kickdown_throttle: 0.85,
            min_shift_interval: 0.35,
            t_cut: 0.0,
            t_open: 0.0,
            t_sync: 0.0,
            t_engage: 0.0,
            phase: ShiftPhase::None,
            t: 0.0,
            from: 0,
            to: 0,
            is_down: false,
            rev_target_w: 0.0,
            since_shift: 999.0,
            contact_seen: false,
            blip_held: false,
        };
        s.reset();
        s
    }

    pub fn set_kind(&mut self, kind: GearboxKind) {
        self.kind = kind;
        self.k = kind.timing();
    }

    pub fn set_timing(&mut self, shift_time_ms: f64) {
        self.s = (shift_time_ms / 1000.0).max(0.02);
    }

    pub fn reset(&mut self) {
        self.phase = ShiftPhase::None;
        self.t = 0.0;
        self.from = 0;
        self.to = 0;
        self.is_down = false;
        self.rev_target_w = 0.0;
        self.since_shift = 999.0;
        self.contact_seen = false;
        self.blip_held = false;
    }

    /// Torque is interrupted (lash/shuffle are the aftermath, not the shift).
    pub fn shifting(&self) -> bool {
        matches!(self.phase, ShiftPhase::Cut | ShiftPhase::Open | ShiftPhase::Sync | ShiftPhase::Engage)
    }

    pub fn busy(&self) -> bool {
        self.phase != ShiftPhase::None
    }

    /// Request a gear (0 = neutral). Returns false if refused.
    pub fn request(&mut self, d: &mut Drivetrain, target: i32, force: bool) -> bool {
        if self.shifting() {
            return false;
        }
        if target < 0 || target as usize > self.gear_count {
            return false;
        }
        if target == d.gear {
            return false;
        }
        if !force && self.since_shift < self.min_shift_interval {
            return false;
        }
        if self.would_over_rev(d, target) {
            return false;
        }
        self.from = d.gear;
        self.to = target;
        self.is_down = target != 0 && (d.gear == 0 || target < d.gear);
        self.contact_seen = false;
        self.blip_held = false;

        let (k, s) = (self.k, self.s);
        self.t_cut = k.cut_min.max(k.cut_f * s);
        self.t_open = k.open_min.max(k.open_f * s);
        self.t_sync = k.sync_min.max(k.sync_f * s);
        self.t_engage = k.engage_min.max(k.engage_f * s);

        self.rev_target_w = if self.is_down && self.rev_match && target > 0 {
            clamp(d.geared_rpm(target), self.idle_rpm, self.redline_rpm * 0.97) / RPM_PER_RADS
        } else {
            0.0
        };
        self.phase = ShiftPhase::Cut;
        self.t = 0.0;

        // A shift cut is an interruption, not an explosion: gated on a hot pipe and luck.
        let heat = clamp((d.thermal.egt - 0.45) / 0.35, 0.0, 1.0);
        let mag = k.cut_bang * (0.25 + 0.75 * d.throttle) * k.cut_depth * heat;
        let p_fire = clamp((0.12 + 0.55 * heat) * k.cut_bang, 0.0, 0.9);
        if mag > 0.04 && d.rng.next_f64() < p_fire {
            d.ev.fire_cut(clamp(mag, 0.0, 1.0));
        }
        true
    }

    pub fn would_over_rev(&self, d: &Drivetrain, g: i32) -> bool {
        g > 0 && d.geared_rpm(g) > self.redline_rpm
    }

    pub fn upshift_rpm(&self, throttle: f64) -> f64 {
        let f = self.up_frac_low + (self.up_frac_high - self.up_frac_low) * clamp(throttle, 0.0, 1.0);
        (self.idle_rpm * 1.6).max(self.redline_rpm * f)
    }

    pub fn downshift_rpm(&self, throttle: f64) -> f64 {
        let f = self.down_frac_low + (self.down_frac_high - self.down_frac_low) * clamp(throttle, 0.0, 1.0);
        (self.idle_rpm * 1.15).max(self.redline_rpm * f)
    }

    fn auto(&mut self, d: &mut Drivetrain) {
        if !self.auto_shift || self.busy() || d.gear == 0 {
            return;
        }
        if self.since_shift < self.min_shift_interval {
            return;
        }
        let thr = d.throttle;
        let rpm = d.rpm();
        let up = self.upshift_rpm(thr);
        if rpm >= up && (d.gear as usize) < self.gear_count && thr > 0.05 {
            self.request(d, d.gear + 1, false);
            return;
        }
        let power = |d: &Drivetrain, x: f64| d.wot_torque(x) * x;
        if thr >= self.kickdown_throttle && (d.gear as usize) < self.gear_count && rpm > self.redline_rpm * 0.6 {
            let next = d.geared_rpm(d.gear + 1);
            if next > self.idle_rpm * 1.5 && power(d, next) >= power(d, rpm) {
                self.request(d, d.gear + 1, false);
                return;
            }
        }
        if d.gear > 1 {
            let lower = d.gear - 1;
            let lower_rpm = d.geared_rpm(lower);
            if lower_rpm >= up {
                return;
            }
            if rpm <= self.downshift_rpm(thr) {
                self.request(d, lower, false);
                return;
            }
            if thr >= self.kickdown_throttle
                && rpm < self.redline_rpm * 0.55
                && lower_rpm < self.redline_rpm * 0.92
                && power(d, lower_rpm) > power(d, rpm)
            {
                self.request(d, lower, false);
            }
        }
    }

    /// One physics sub-step: writes the command block on the drivetrain.
    pub fn step(&mut self, h: f64, d: &mut Drivetrain) {
        d.gearbox_neutral = false;
        d.syncing = false;
        d.fuel_cut = 0.0;
        d.throttle_override = None;
        d.clutch_cmd = None;
        d.clutch_rate = 0.0;

        if !self.busy() {
            self.since_shift += h;
            self.auto(d);
            if !self.busy() {
                d.shift_phase = ShiftPhase::None;
                d.shifting = false;
                return;
            }
        }

        self.t += h;
        let k = self.k;
        match self.phase {
            ShiftPhase::Cut => {
                d.fuel_cut = k.cut_depth;
                d.clutch_cmd = Some(1.0);
                if self.t >= self.t_cut {
                    self.enter(ShiftPhase::Open, d);
                }
            }
            ShiftPhase::Open => {
                d.gearbox_neutral = true;
                d.clutch_cmd = Some(k.open_clutch);
                d.clutch_rate = 60.0;
                if self.is_down && self.rev_target_w > 0.0 {
                    let err = self.rev_target_w - d.we;
                    let tol = k.blip_tol_rpm / RPM_PER_RADS;
                    if err > tol {
                        self.blip_held = true;
                    } else if err < 0.0 {
                        self.blip_held = false;
                    }
                    d.throttle_override = Some(if self.blip_held { k.blip } else { 0.0 });
                    let done = err.abs() <= tol;
                    if (self.t >= self.t_open && done) || self.t >= self.t_open * k.open_stretch {
                        self.enter(ShiftPhase::Sync, d);
                    }
                } else {
                    d.fuel_cut = k.cut_depth;
                    if k.cut_depth >= 1.0 {
                        d.throttle_override = Some(0.0);
                    }
                    if self.t >= self.t_open {
                        self.enter(ShiftPhase::Sync, d);
                    }
                }
            }
            ShiftPhase::Sync => {
                d.gearbox_neutral = true;
                d.clutch_cmd = Some(k.open_clutch);
                d.fuel_cut = k.cut_depth;
                if k.cut_depth >= 1.0 {
                    d.throttle_override = Some(0.0);
                }
                if self.to > 0 {
                    d.syncing = true;
                    d.sync_target_w = d.input_shaft_target_w(self.to);
                }
                let synced = self.to == 0 || (d.wg - d.sync_target_w).abs() < 3.0;
                if (self.t >= self.t_sync && synced) || self.t >= self.t_sync * 3.0 {
                    self.enter(ShiftPhase::Engage, d);
                }
            }
            ShiftPhase::Engage => {
                let u = clamp(self.t / self.t_engage, 0.0, 1.0);
                let s = u * u * (3.0 - 2.0 * u);
                d.clutch_cmd = Some(if self.to == 0 { 0.0 } else { k.engage_start + (1.0 - k.engage_start) * s });
                d.clutch_rate = 4.0 / self.t_engage;
                if d.lash_contacted_since {
                    self.contact_seen = true;
                }
                if self.t >= self.t_engage {
                    self.enter(ShiftPhase::Lash, d);
                }
            }
            ShiftPhase::Lash => {
                d.clutch_cmd = Some(if self.to == 0 { 0.0 } else { 1.0 });
                if d.lash_contacted_since {
                    self.contact_seen = true;
                }
                if self.contact_seen || self.t >= k.lash_max || self.to == 0 {
                    self.enter(ShiftPhase::Shuffle, d);
                }
            }
            ShiftPhase::Shuffle => {
                d.clutch_cmd = if self.to == 0 { Some(0.0) } else { None };
                if self.t >= k.shuffle {
                    self.phase = ShiftPhase::None;
                    self.t = 0.0;
                    self.since_shift = 0.0;
                    d.clutch_cmd = None;
                }
            }
            ShiftPhase::None => {}
        }
        d.shift_phase = self.phase;
        d.shifting = self.shifting();
    }

    fn enter(&mut self, next: ShiftPhase, d: &mut Drivetrain) {
        self.phase = next;
        self.t = 0.0;
        match next {
            ShiftPhase::Sync => {
                d.select_gear(self.to);
                if self.to > 0 {
                    d.sync_target_w = d.input_shaft_target_w(self.to);
                }
            }
            ShiftPhase::Engage => {
                d.gearbox_neutral = false;
                let slip_rpm = (d.we - d.wg).abs() * RPM_PER_RADS;
                d.ev.fire_engage(clamp(0.15 + slip_rpm / 1800.0, 0.0, 1.0));
                d.lash_contacted_since = false;
                self.contact_seen = false;
            }
            ShiftPhase::Lash => d.ev.fire_shift_done(1.0),
            _ => {}
        }
        let _ = self.from;
    }
}
