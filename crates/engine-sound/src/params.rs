//! The per-frame parameter block that drives every voice — the Rust form of
//! the original's `params` object (CONTRACT.md). Plain `Copy` data, so it can
//! be sent to the audio thread without allocation.

use crate::profiles::GearboxKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ShiftPhase {
    #[default]
    None,
    /// Fuel/ignition pulled; the unburnt charge is the shift bang.
    Cut,
    /// Clutch released, engine free (blipped up on a downshift).
    Open,
    /// Synchroniser matching the input shaft.
    Sync,
    /// Clutch closing over a real ramp.
    Engage,
    /// Torque back, driveline crossing its backlash.
    Lash,
    /// Torsional mode ringing down.
    Shuffle,
}

impl ShiftPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            ShiftPhase::None => "",
            ShiftPhase::Cut => "cut",
            ShiftPhase::Open => "open",
            ShiftPhase::Sync => "sync",
            ShiftPhase::Engage => "engage",
            ShiftPhase::Lash => "lash",
            ShiftPhase::Shuffle => "shuffle",
        }
    }
}

/// One-frame impulses, magnitude 0..1, non-zero for exactly one frame.
/// Hang camera shake, particles and haptics off these.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Events {
    /// Ignition cut at the start of a gear change (exhaust bang).
    pub cut: f64,
    /// Driveline backlash impact — the clunk.
    pub lash: f64,
    /// Clutch bite.
    pub engage: f64,
    /// Blow-off valve released.
    pub bov: f64,
    /// Gear change finished.
    pub shift_done: f64,
    /// Exhaust pop / bang.
    pub pop: f64,
}

/// Exhaust pops below this rpm are suppressed: too little gas, too cool a pipe.
pub const POP_MIN_RPM: f64 = 2000.0;

impl Events {
    /// Keep the largest magnitude this frame (`fireEvent` in the original).
    #[inline]
    pub fn fire_cut(&mut self, m: f64) {
        Self::raise(&mut self.cut, m)
    }
    #[inline]
    pub fn fire_lash(&mut self, m: f64) {
        Self::raise(&mut self.lash, m)
    }
    #[inline]
    pub fn fire_engage(&mut self, m: f64) {
        Self::raise(&mut self.engage, m)
    }
    #[inline]
    pub fn fire_bov(&mut self, m: f64) {
        Self::raise(&mut self.bov, m)
    }
    #[inline]
    pub fn fire_shift_done(&mut self, m: f64) {
        Self::raise(&mut self.shift_done, m)
    }
    #[inline]
    pub fn fire_pop(&mut self, m: f64, rpm: f64) {
        if rpm >= POP_MIN_RPM {
            Self::raise(&mut self.pop, m)
        }
    }
    #[inline]
    fn raise(slot: &mut f64, m: f64) {
        if m > *slot {
            *slot = if m > 1.0 { 1.0 } else { m };
        }
    }
    pub fn clear(&mut self) {
        *self = Events::default();
    }
}

/// Everything the voices need, refreshed once per frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    /// Frame delta, s.
    pub dt: f64,
    pub rpm: f64,
    /// rpm / 120 — Hz of one 720° engine cycle.
    pub f0: f64,
    /// 0..1 across idle..redline.
    pub rpm_norm: f64,
    /// d(rpm)/dt, rpm/s.
    pub d_rpm: f64,
    /// Raw pedal 0..1.
    pub throttle: f64,
    /// Bouncing off the limiter with the pedal down.
    pub limiter: bool,
    /// Smoothed combustion load 0..1.
    pub load: f64,
    /// 0..1 how far into deceleration fuel cut-off.
    pub overrun: f64,
    /// +1 driving, -1 engine braking.
    pub torque_sign: f64,
    /// 0 = neutral, 1..N.
    pub gear: i32,
    /// Total ratio incl. final drive, 0 in neutral.
    pub gear_ratio: f64,
    /// m/s.
    pub speed: f64,
    /// Driveshaft (propshaft) rpm.
    pub wheel_rpm: f64,
    /// Engine rpm minus gearbox input rpm.
    pub clutch_slip: f64,
    pub clutch_engaged: f64,
    /// 0..1 of the turbo's max boost.
    pub boost: f64,
    pub shifting: bool,
    pub shift_phase: ShiftPhase,
    pub gearbox: GearboxKind,
    pub ev: Events,
    pub turbo_speed: f64,
    /// Exhaust gas temperature state 0..1.
    pub egt: f64,
    pub dfco: f64,
    pub cut_rpm_n: f64,
    /// How hard the exhaust should be crackling right now, 0..1.
    pub pop_intensity: f64,
    // Filled by the synth from the live inputs:
    pub strain: f64,
    pub valve: f64,
    pub rough: f64,
}
