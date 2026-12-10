//! Drive the sound from a HOST game's drivetrain instead of ours.
//!
//! Most games already integrate their own engine and gearbox (driftmaster's
//! `Powertrain` is kinematic: rpm follows wheel speed). That gives rpm, pedal,
//! gear and speed, but none of the things that make an engine sound alive:
//! smoothed combustion load, overrun, the exhaust's thermal state and its pops,
//! turbo spool and blow-off, and the clunks and bangs of a gear change.
//! [`TelemetryDrive`] derives all of those from the telemetry, reusing the same
//! thermal and spool models as the full simulation, and fills a [`Params`].

use crate::params::{Events, Params, ShiftPhase};
use crate::physics::{ExhaustThermal, ThermalInputs, TurboSpool};
use crate::profiles::{EngineProfile, GearboxKind, TurboConfig, VehicleProfile};
use crate::shift::GearboxTiming;
use crate::util::{clamp, Rng, RPM_PER_RADS};

/// The host drivetrain's fixed description.
#[derive(Clone, Debug)]
pub struct TelemetryConfig {
    pub idle_rpm: f64,
    pub redline_rpm: f64,
    /// Forward gear ratios (excluding final drive), first gear first.
    pub gear_ratios: Vec<f64>,
    /// Reverse ratio magnitude, if any.
    pub reverse_ratio: f64,
    pub final_drive: f64,
    /// m, for wheel/driveshaft speed when the host doesn't supply it.
    pub wheel_radius: f64,
    pub gearbox: GearboxKind,
    /// How long the host's shifts take, ms.
    pub shift_time_ms: f64,
    pub turbo: Option<TurboConfig>,
    pub seed: u32,
}

impl TelemetryConfig {
    /// From this crate's own profiles.
    pub fn from_profiles(engine: &EngineProfile, vehicle: &VehicleProfile, turbo: Option<&TurboConfig>) -> Self {
        TelemetryConfig {
            idle_rpm: engine.idle_rpm,
            redline_rpm: engine.redline_rpm,
            gear_ratios: vehicle.gear_ratios.clone(),
            reverse_ratio: vehicle.gear_ratios.first().copied().unwrap_or(3.5),
            final_drive: vehicle.final_drive,
            wheel_radius: vehicle.wheel_radius,
            gearbox: vehicle.gearbox,
            shift_time_ms: vehicle.shift_time_ms,
            turbo: turbo.filter(|t| t.is_enabled()).cloned(),
            seed: 0x5eed_0001,
        }
    }
}

/// One frame of host telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct Telemetry {
    /// Frame time, s.
    pub dt: f64,
    pub rpm: f64,
    /// Accelerator pedal 0..1.
    pub throttle: f64,
    pub brake: f64,
    /// -1 reverse, 0 neutral, 1.. forward.
    pub gear: i32,
    /// Vehicle speed, m/s (sign ignored).
    pub speed: f64,
    /// Clutch engagement 0 (open) .. 1 (closed). `None` = closed unless shifting.
    pub clutch: Option<f64>,
    /// The host is cutting fuel itself (its own rev limiter), if it reports it.
    pub limiter: Option<bool>,
    /// Driven-wheel slip ratio, if known: wheelspin keeps the load up.
    pub wheel_slip: Option<f64>,
}

pub struct TelemetryDrive {
    cfg: TelemetryConfig,
    timing: GearboxTiming,
    thermal: ExhaustThermal,
    spool: TurboSpool,
    rng: Rng,
    ev: Events,
    params: Params,
    load: f64,
    overrun: f64,
    prev_rpm: f64,
    d_rpm: f64,
    prev_gear: i32,
    prev_throttle: f64,
    // limiter emulation
    limiter_cut: f64,
    // synthetic shift timeline
    phase: ShiftPhase,
    phase_t: f64,
    t_cut: f64,
    t_open: f64,
    t_sync: f64,
    t_engage: f64,
    shift_up: bool,
    shift_rpm_from: f64,
    lash_cool: f64,
    first: bool,
}

impl TelemetryDrive {
    pub fn new(cfg: TelemetryConfig) -> Self {
        let timing = cfg.gearbox.timing();
        let rng = Rng::new(cfg.seed);
        TelemetryDrive {
            prev_rpm: cfg.idle_rpm,
            timing,
            cfg,
            thermal: ExhaustThermal::default(),
            spool: TurboSpool::default(),
            rng,
            ev: Events::default(),
            params: Params::default(),
            load: 0.0,
            overrun: 0.0,
            d_rpm: 0.0,
            prev_gear: 0,
            prev_throttle: 0.0,
            limiter_cut: 0.0,
            phase: ShiftPhase::None,
            phase_t: 0.0,
            t_cut: 0.0,
            t_open: 0.0,
            t_sync: 0.0,
            t_engage: 0.0,
            shift_up: true,
            shift_rpm_from: 0.0,
            lash_cool: 0.0,
            first: true,
        }
    }

    pub fn config(&self) -> &TelemetryConfig {
        &self.cfg
    }

    pub fn set_turbo(&mut self, t: Option<TurboConfig>) {
        self.cfg.turbo = t.filter(|t| t.is_enabled());
    }

    pub fn egt(&self) -> f64 {
        self.thermal.egt
    }

    fn ratio(&self, gear: i32) -> f64 {
        if gear > 0 {
            self.cfg.gear_ratios.get(gear as usize - 1).copied().unwrap_or(1.0)
        } else if gear < 0 {
            self.cfg.reverse_ratio
        } else {
            0.0
        }
    }

    fn start_shift(&mut self, from: i32, to: i32, rpm: f64, throttle: f64) {
        let k = self.timing;
        let s = (self.cfg.shift_time_ms / 1000.0).max(0.02);
        self.t_cut = k.cut_min.max(k.cut_f * s);
        self.t_open = k.open_min.max(k.open_f * s);
        self.t_sync = k.sync_min.max(k.sync_f * s);
        self.t_engage = k.engage_min.max(k.engage_f * s);
        self.phase = ShiftPhase::Cut;
        self.phase_t = 0.0;
        self.shift_up = to > from;
        self.shift_rpm_from = rpm;
        let heat = clamp((self.thermal.egt - 0.45) / 0.35, 0.0, 1.0);
        let mag = k.cut_bang * (0.25 + 0.75 * throttle) * k.cut_depth * heat;
        let p_fire = clamp((0.12 + 0.55 * heat) * k.cut_bang, 0.0, 0.9);
        if mag > 0.04 && self.rng.next_f64() < p_fire {
            self.ev.fire_cut(clamp(mag, 0.0, 1.0));
        }
    }

    fn step_shift(&mut self, dt: f64, rpm: f64, throttle: f64) {
        if self.phase == ShiftPhase::None {
            return;
        }
        self.phase_t += dt;
        let k = self.timing;
        loop {
            let (dur, next) = match self.phase {
                ShiftPhase::Cut => (self.t_cut, ShiftPhase::Open),
                ShiftPhase::Open => (self.t_open, ShiftPhase::Sync),
                ShiftPhase::Sync => (self.t_sync, ShiftPhase::Engage),
                ShiftPhase::Engage => (self.t_engage, ShiftPhase::Lash),
                ShiftPhase::Lash => (k.lash_max * 0.5, ShiftPhase::Shuffle),
                ShiftPhase::Shuffle => (k.shuffle, ShiftPhase::None),
                ShiftPhase::None => return,
            };
            if self.phase_t < dur {
                return;
            }
            self.phase_t -= dur;
            match next {
                ShiftPhase::Engage => {
                    let slip = (rpm - self.shift_rpm_from).abs();
                    self.ev.fire_engage(clamp(0.15 + slip / 1800.0, 0.0, 1.0));
                }
                ShiftPhase::Lash => {
                    self.ev.fire_shift_done(1.0);
                    // Torque comes back on through the backlash.
                    let mag = clamp(0.12 + 0.55 * throttle * (0.5 + 0.5 * self.params.rpm_norm), 0.0, 1.0);
                    if mag > 0.05 {
                        self.ev.fire_lash(mag);
                        self.lash_cool = 0.3;
                    }
                }
                _ => {}
            }
            self.phase = next;
        }
    }

    /// Advance one host frame.
    pub fn step(&mut self, t: &Telemetry) -> &Params {
        let dt = clamp(t.dt, 0.0, 0.1);
        let idle = self.cfg.idle_rpm;
        let red = self.cfg.redline_rpm;
        let rpm = t.rpm.max(0.0);
        let pedal = clamp(t.throttle, 0.0, 1.0);
        let gear = t.gear;
        let speed = t.speed.abs();
        let rpm_n = clamp((rpm - idle) / (red - idle).max(1.0), 0.0, 1.0);

        if self.first {
            self.prev_gear = gear;
            self.prev_rpm = rpm;
            self.first = false;
        }
        if gear != self.prev_gear && dt > 0.0 {
            if gear != 0 && self.prev_gear != 0 {
                self.start_shift(self.prev_gear, gear, self.prev_rpm, pedal);
            } else if gear != 0 {
                // From neutral: just the clutch bite.
                self.ev.fire_engage(clamp(0.15 + rpm / 6000.0, 0.0, 0.6));
            }
            self.prev_gear = gear;
        }
        self.step_shift(dt, rpm, pedal);
        let shifting = matches!(self.phase, ShiftPhase::Cut | ShiftPhase::Open | ShiftPhase::Sync | ShiftPhase::Engage);
        let k = self.timing;

        // Rev limiter: the host's flag if given, else emulate the bounce.
        let limiter_active = match t.limiter {
            Some(l) => l,
            None => {
                if self.limiter_cut > 0.0 {
                    self.limiter_cut -= dt;
                    if self.limiter_cut <= 0.0 && rpm > red - 200.0 && pedal > 0.5 {
                        self.limiter_cut = 0.012;
                    }
                } else if rpm >= red - 40.0 && pedal > 0.5 {
                    self.limiter_cut = 0.05;
                }
                self.limiter_cut > 0.0
            }
        };

        // Effective throttle: the cut and the clutch-open phase of a shift take
        // the combustion away whatever the pedal says.
        let mut thr = pedal;
        if shifting {
            let in_cut = matches!(self.phase, ShiftPhase::Cut | ShiftPhase::Open | ShiftPhase::Sync);
            if in_cut {
                thr *= 1.0 - k.cut_depth;
                if !self.shift_up && matches!(self.phase, ShiftPhase::Open) {
                    thr = thr.max(k.blip * 0.6); // rev-match blip
                }
            }
        }
        if limiter_active {
            thr = 0.0;
        }
        // Light-load cruise: a kinematic host has no "load", only pedal. Wheel
        // slip and climbing rpm under throttle read as load.
        let slip_boost = t.wheel_slip.map(|s| clamp(s.abs() * 2.0, 0.0, 0.3)).unwrap_or(0.0);
        let raw_load = clamp(thr + slip_boost * thr, 0.0, 1.0);
        let ratio = self.ratio(gear);
        let cfg = &self.cfg;

        self.spool.step(dt, cfg.turbo.as_ref(), thr, rpm, red, limiter_active, &mut self.ev, &mut self.rng);
        let blip = if shifting && !self.shift_up && matches!(self.phase, ShiftPhase::Open) { Some(thr) } else { None };
        let ti = ThermalInputs {
            rpm,
            idle_rpm: idle,
            redline_rpm: red,
            thr,
            pedal,
            gearbox_neutral: gear == 0 || matches!(self.phase, ShiftPhase::Open | ShiftPhase::Sync),
            limiter_active,
            throttle_override: blip,
        };
        self.thermal.step(dt, &ti, &mut self.ev, &mut self.rng);

        // Driveline lash on tip-in / lift-off (the host has no compliant driveline).
        self.lash_cool = (self.lash_cool - dt).max(0.0);
        if gear != 0 && !shifting && self.lash_cool <= 0.0 && speed > 1.0 {
            let d = pedal - self.prev_throttle;
            if d.abs() > 0.35 {
                let mag = clamp(0.15 + 0.5 * d.abs() * (0.4 + 0.6 * rpm_n), 0.0, 0.8);
                self.ev.fire_lash(mag);
                self.lash_cool = 0.6;
            }
        }
        self.prev_throttle = pedal;

        let p = &mut self.params;
        p.dt = dt;
        p.rpm = rpm;
        p.f0 = rpm / 120.0;
        p.rpm_norm = rpm_n;
        if dt > 0.0 {
            let inst = (rpm - self.prev_rpm) / dt;
            self.d_rpm += (inst - self.d_rpm) * clamp(dt * 20.0, 0.0, 1.0);
        }
        self.prev_rpm = rpm;
        p.d_rpm = self.d_rpm;
        p.throttle = pedal;
        p.limiter = (limiter_active || rpm > red - 120.0) && pedal > 0.5;
        let sm = if dt > 0.0 { clamp(dt * 12.0, 0.0, 1.0) } else { 1.0 };
        self.load += (raw_load - self.load) * sm;
        p.load = clamp(self.load, 0.0, 1.0);
        let clutch = t.clutch.unwrap_or(if shifting { 0.3 } else { 1.0 });
        let coasting = thr < 0.05 && rpm > idle * 1.7 && gear != 0 && clutch > 0.5;
        let target = if coasting { 1.0 } else { 0.0 };
        self.overrun += (target - self.overrun) * if dt > 0.0 { clamp(dt * 8.0, 0.0, 1.0) } else { 1.0 };
        p.overrun = clamp(self.overrun, 0.0, 1.0);
        p.torque_sign = if coasting { -1.0 } else { 1.0 };
        p.gear = gear.max(0);
        p.gear_ratio = ratio * cfg.final_drive;
        p.speed = speed;
        let shaft_w = speed / cfg.wheel_radius.max(0.05) * cfg.final_drive;
        p.wheel_rpm = shaft_w * RPM_PER_RADS;
        p.clutch_slip = if ratio > 0.0 { rpm - p.wheel_rpm * ratio } else { 0.0 };
        p.clutch_engaged = clamp(clutch, 0.0, 1.0);
        p.boost = self.spool.boost;
        p.shifting = shifting;
        p.shift_phase = self.phase;
        p.gearbox = cfg.gearbox;
        p.ev = self.ev;
        self.ev.clear();
        p.turbo_speed = self.spool.speed;
        p.egt = self.thermal.egt;
        p.dfco = self.thermal.dfco;
        p.cut_rpm_n = self.thermal.cut_rpm_n;
        p.pop_intensity = self.thermal.pop_intensity(rpm);
        &self.params
    }

    pub fn params(&self) -> &Params {
        &self.params
    }
}
