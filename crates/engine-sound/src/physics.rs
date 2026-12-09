//! Vehicle drivetrain with a COMPLIANT driveline.
//!
//! ```text
//!   Je   engine + flywheel
//!          | clutch: Coulomb friction, capacity × engagement, stick/slip
//!   Jin  clutch disc + input shaft
//!          | gearbox: rigid ratio in gear, disconnected in neutral
//!   Jout output shaft + propshaft
//!          | TORSIONAL SPRING with BACKLASH
//!   Jv   wheels + vehicle, reflected through the final drive
//! ```
//!
//! Lash (clunk), shuffle and clutch slip fall out of the structure. Integration
//! is semi-implicit Euler on a fixed 0.5 ms sub-step. See the original's
//! `physics.js` for the full measured rationale behind each constant; the
//! launch controller in particular is the fifth attempt and must not be
//! simplified.
//!
//! The exhaust thermal model (which decides when it pops) and the turbo spool
//! are separate structs so [`crate::telemetry::TelemetryDrive`] can reuse them
//! when a host game supplies its own drivetrain.

use crate::params::{Events, Params, ShiftPhase, POP_MIN_RPM};
use crate::profiles::{DrivelineParams, EngineProfile, GearboxKind, TurboConfig, VehicleProfile};
use crate::shift::ShiftController;
use crate::util::{clamp, Rng, RADS_PER_RPM, RPM_PER_RADS};

const RHO_AIR: f64 = 1.225;
const G: f64 = 9.81;
pub const SUBSTEP: f64 = 1.0 / 2000.0;
const MAX_SUBSTEPS: usize = 240;
const J_INPUT_DEFAULT: f64 = 0.030;
const J_OUTPUT_DEFAULT: f64 = 0.020;
const WHEEL_J_PER_R2: f64 = 4.0 * 13.0;
const LASH_MIN_VEL: f64 = 0.20;
const LASH_REF_VEL: f64 = 15.0;
const LASH_VEL_EXP: f64 = 1.5;
const LASH_REARM: f64 = 0.055;
const LASH_COOL: f64 = 0.55;
const LASH_FATIGUE: f64 = 2.4;
const LASH_RELEASE: f64 = 0.85;
const LAUNCH_BLEND: f64 = 0.45;

// ===========================================================================
// Exhaust thermal state — decides whether and when the exhaust pops.
// ===========================================================================

/// Popping is unburnt fuel detonating in a HOT pipe, so it needs heat (EGT,
/// slow to cool) and fuel, which arrives at fuel-cut TRANSITIONS, not during
/// steady overrun. And it is a probability, not a consequence.
#[derive(Clone, Debug, Default)]
pub struct ExhaustThermal {
    pub egt: f64,
    pub dfco: f64,
    pub dfco_edge: f64,
    prev_dfco: f64,
    pub pop_charge: f64,
    prev_override: f64,
    thr_peak: f64,
    pub cut_rpm_n: f64,
    pop_refractory: f64,
    prev_limiter: bool,
    limiter_bark: f64,
}

pub struct ThermalInputs {
    pub rpm: f64,
    pub idle_rpm: f64,
    pub redline_rpm: f64,
    /// Effective throttle (after cuts and blips): heat in.
    pub thr: f64,
    /// The driver's pedal: fuel cut detection must read THIS.
    pub pedal: f64,
    pub gearbox_neutral: bool,
    pub limiter_active: bool,
    /// Rev-match blip level, if one is being applied.
    pub throttle_override: Option<f64>,
}

impl ExhaustThermal {
    pub fn step(&mut self, h: f64, i: &ThermalInputs, ev: &mut Events, rng: &mut Rng) {
        let rpm = i.rpm;
        let rpm_n = clamp((rpm - i.idle_rpm) / (i.redline_rpm - i.idle_rpm).max(1.0), 0.0, 1.0);

        let target = clamp(0.12 + 0.88 * i.thr.max(0.0).powf(0.6) * (0.35 + 0.65 * rpm_n), 0.0, 1.0);
        let tau = if target > self.egt { 5.0 } else { 26.0 };
        self.egt += (target - self.egt) * (h / tau).min(1.0);

        let pedal = i.pedal;
        let cutting = pedal < 0.06 && rpm > i.idle_rpm * 1.5 && !i.gearbox_neutral;
        self.dfco = if cutting { 1.0 } else { 0.0 };

        self.thr_peak = pedal.max(self.thr_peak - h / 0.7);
        self.pop_refractory = (self.pop_refractory - h).max(0.0);
        self.limiter_bark = (self.limiter_bark - h).max(0.0);

        // Limiter bark: a small dry report, rate-capped.
        if i.limiter_active && !self.prev_limiter && self.egt > 0.5 && self.limiter_bark <= 0.0 {
            self.limiter_bark = 0.34;
            ev.fire_pop(clamp(0.16 + 0.14 * rng.next_f64(), 0.0, 1.0), rpm);
        }
        self.prev_limiter = i.limiter_active;

        if self.dfco != self.prev_dfco {
            self.dfco_edge = 1.0;
            if self.dfco > 0.0 {
                // Entering fuel cut: the lift-off bang.
                let snap = clamp(self.thr_peak, 0.0, 1.0);
                let rev = rpm_n.powf(1.7);
                self.cut_rpm_n = rpm_n;
                let luck = 0.55 + rng.next_f64() * 0.95;
                self.pop_charge =
                    clamp(self.pop_charge + (0.5 + 2.1 * rev) * (0.4 + 0.6 * snap) * luck, 0.0, 3.4);
                let p_fire = clamp((self.egt - 0.42) / 0.34, 0.0, 1.0) * (0.18 + 0.82 * rev) * (0.45 + 0.55 * snap);
                if self.egt > 0.42 && self.pop_refractory <= 0.0 && rng.next_f64() < p_fire {
                    self.pop_refractory = 0.45;
                    ev.fire_pop(
                        clamp((self.egt - 0.35) * 1.25 * (0.10 + 1.30 * rev) * (0.35 + 0.65 * snap) * luck, 0.0, 1.0),
                        rpm,
                    );
                }
            } else {
                self.pop_charge = clamp(self.pop_charge + 0.35, 0.0, 3.4);
            }
        }
        self.prev_dfco = self.dfco;
        self.dfco_edge = (self.dfco_edge - h / 0.85).max(0.0);

        // Trailing edge of a rev-match blip: the downshift bang.
        let ov = i.throttle_override.unwrap_or(0.0);
        if self.prev_override > 0.3 && !(ov > 0.3) {
            self.pop_charge = clamp(self.pop_charge + 1.1 + 0.5 * rpm_n, 0.0, 2.6);
            let p_fire = clamp((self.egt - 0.32) / 0.30, 0.0, 1.0) * (0.35 + 0.65 * rpm_n);
            if self.egt > 0.32 && self.pop_refractory <= 0.0 && rng.next_f64() < p_fire {
                self.pop_refractory = 0.45;
                ev.fire_pop(clamp((self.egt - 0.25) * 1.45 * (0.5 + 0.5 * rpm_n), 0.0, 1.0), rpm);
            }
        }
        self.prev_override = ov;

        self.pop_charge = (self.pop_charge - h * (0.22 + 0.55 * (1.0 - self.dfco))).max(0.0);
    }

    /// Crackle intensity for the overrun stream: heat AND raw fuel, gated on
    /// the fuel-cut edge.
    pub fn pop_intensity(&self, rpm: f64) -> f64 {
        if rpm < POP_MIN_RPM {
            return 0.0;
        }
        clamp(
            (self.egt - 0.45).max(0.0) / 0.55
                * clamp(self.pop_charge, 0.0, 1.0)
                * (0.12 + 0.88 * self.dfco_edge)
                * (0.45 + 0.55 * self.cut_rpm_n),
            0.0,
            1.0,
        )
    }
}

// ===========================================================================
// Turbo spool (physics side: boost pressure and turbine speed)
// ===========================================================================

#[derive(Clone, Debug, Default)]
pub struct TurboSpool {
    /// 0..1 of max boost.
    pub boost: f64,
    /// Turbine speed 0..1 — distinct from boost pressure; the whistle tracks it.
    pub speed: f64,
    bov_arm: f64,
    boost_dump: f64,
    als_t: f64,
}

impl TurboSpool {
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, h: f64, t: Option<&TurboConfig>, thr: f64, rpm: f64, redline: f64,
                limiter_active: bool, ev: &mut Events, rng: &mut Rng) {
        let Some(t) = t else {
            self.boost = 0.0;
            return;
        };
        let onset = clamp(t.boost_rpm, 800.0, 9000.0).min(0.65 * redline);
        let full = (0.6 * redline).max(onset + 1500.0);
        let spool_rpm = clamp((rpm - onset) / (full - onset), 0.0, 1.0);
        let als = t.has_anti_lag() && thr < 0.12 && rpm > 0.3 * redline;
        let target = if als { 0.7 * spool_rpm } else { clamp(thr, 0.0, 1.0) * spool_rpm };
        if als {
            self.als_t -= h;
            if self.als_t <= 0.0 {
                self.als_t = 0.06 + 0.16 * rng.next_f64();
                ev.fire_pop(0.35 + 0.45 * rng.next_f64(), rpm);
            }
        }
        let tau = if self.boost_dump > 0.0 {
            0.05
        } else if target > self.boost {
            0.25 + t.inertia * 0.9
        } else {
            0.18 + t.inertia * 0.4
        };
        self.boost = clamp(self.boost + (target - self.boost) * (h / tau).min(1.0), 0.0, 1.0);
        if self.boost_dump > 0.0 {
            self.boost_dump -= h;
        }

        let windmill = if rpm > 900.0 { 0.12 + 0.20 * spool_rpm } else { 0.0 };
        let spin_target = clamp(windmill.max(target), 0.0, 1.0);
        let spin_tau = if spin_target > self.speed { 0.22 + t.inertia * 0.85 } else { 0.42 + t.inertia * 0.55 };
        self.speed = clamp(self.speed + (spin_target - self.speed) * (h / spin_tau).min(1.0), 0.0, 1.0);

        if thr > 0.45 {
            self.bov_arm = 1.0;
        } else if self.bov_arm > 0.0
            && thr < 0.12
            && self.boost > 0.18
            && !limiter_active
            && t.valve >= 0.5
            && !als
        {
            self.bov_arm = 0.0;
            self.boost_dump = 0.12;
            ev.fire_bov(clamp(self.boost * (0.4 + 0.6 * t.bov), 0.1, 1.0));
        }
    }

    pub fn boost_mult(&self, t: Option<&TurboConfig>) -> f64 {
        t.map(|t| 1.0 + 0.55 * self.boost * t.max_boost).unwrap_or(1.0)
    }
}

// ===========================================================================
// Drivetrain
// ===========================================================================

/// Construction options.
#[derive(Clone, Debug)]
pub struct DrivetrainOptions {
    pub driveline: DrivelineParams,
    pub drive_efficiency: f64,
    pub input_inertia: f64,
    pub output_inertia: f64,
    pub sub_step: f64,
    pub auto_shift: bool,
    pub rev_match: bool,
    /// rpm above idle the driver holds while slipping a launch.
    pub launch_flare_rpm: f64,
    /// rpm/s wind-up override; normally derived per gear.
    pub launch_rate: Option<f64>,
    /// Seed for the stochastic parts (pops, shift bangs).
    pub seed: u32,
}

impl Default for DrivetrainOptions {
    fn default() -> Self {
        DrivetrainOptions {
            driveline: DrivelineParams::default(),
            drive_efficiency: 0.92,
            input_inertia: J_INPUT_DEFAULT,
            output_inertia: J_OUTPUT_DEFAULT,
            sub_step: SUBSTEP,
            auto_shift: true,
            rev_match: true,
            launch_flare_rpm: 2400.0,
            launch_rate: None,
            seed: 0x1234_5678,
        }
    }
}

/// Dashboard snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrivetrainState {
    pub rpm: f64,
    pub speed: f64,
    pub speed_kmh: f64,
    pub gear: i32,
    pub throttle: f64,
    pub brake: f64,
    pub twist: f64,
    pub contact: i32,
    pub clutch: f64,
    pub driveline_torque: f64,
    pub boost: f64,
    pub phase: ShiftPhase,
    pub shifting: bool,
    pub limiter: bool,
    pub gear_count: usize,
    pub redline: f64,
    pub idle: f64,
}

pub struct Drivetrain {
    pub engine: EngineProfile,
    pub turbo: Option<TurboConfig>,
    pub vehicle: VehicleProfile,
    pub dl: DrivelineParams,
    eff: f64,
    je: f64,
    jin: f64,
    jout: f64,
    r: f64,
    fd: f64,
    ratios: Vec<f64>,
    gear_count: usize,
    jv: f64,
    sub_step: f64,
    launch_flare_rpm: f64,
    launch_rate_override: Option<f64>,
    pub launch_rate: f64,
    pub shift: ShiftController,
    is_auto: bool,

    pub throttle: f64,
    pub brake: f64,

    pub(crate) we: f64,
    pub(crate) wg: f64,
    wo: f64,
    ww: f64,
    twist: f64,
    dtwist: f64,
    contact: i32,
    clutch: f64,
    pub(crate) gear: i32,

    tp: f64,
    te: f64,
    load: f64,
    overrun: f64,
    limiter_cut: f64,
    limiter_active: bool,
    lash_timer: f64,
    pub(crate) lash_contacted_since: bool,
    launch_armed: bool,
    launch_i: f64,
    launch_t: f64,
    launch_ref: f64,
    lash_heat: f64,
    prev_rpm: f64,
    thr_eff: f64,

    pub thermal: ExhaustThermal,
    pub spool: TurboSpool,

    // Shift-controller command block, written every sub-step.
    pub(crate) gearbox_neutral: bool,
    pub(crate) syncing: bool,
    pub(crate) sync_target_w: f64,
    pub(crate) clutch_cmd: Option<f64>,
    pub(crate) clutch_rate: f64,
    pub(crate) fuel_cut: f64,
    pub(crate) throttle_override: Option<f64>,
    pub(crate) shift_phase: ShiftPhase,
    pub(crate) shifting: bool,

    pub(crate) ev: Events,
    pub(crate) rng: Rng,
    params: Params,
}

impl Drivetrain {
    pub fn new(engine: EngineProfile, turbo: Option<TurboConfig>, vehicle: VehicleProfile, opts: DrivetrainOptions) -> Self {
        let r = vehicle.wheel_radius;
        let gear_count = vehicle.gear_ratios.len();
        let shift = ShiftController::new(
            vehicle.gearbox,
            vehicle.shift_time_ms,
            gear_count,
            engine.idle_rpm,
            engine.redline_rpm,
            opts.auto_shift,
            opts.rev_match,
        );
        let we = engine.idle_rpm * RADS_PER_RPM;
        let mut d = Drivetrain {
            je: engine.engine_inertia.max(0.02),
            jin: opts.input_inertia,
            jout: opts.output_inertia,
            r,
            fd: vehicle.final_drive,
            ratios: vehicle.gear_ratios.clone(),
            gear_count,
            jv: vehicle.mass * r * r + WHEEL_J_PER_R2 * r * r,
            sub_step: opts.sub_step,
            launch_flare_rpm: opts.launch_flare_rpm,
            launch_rate_override: opts.launch_rate,
            launch_rate: 0.0,
            shift,
            is_auto: vehicle.gearbox == GearboxKind::Auto,
            eff: opts.drive_efficiency,
            dl: opts.driveline,
            engine,
            turbo,
            vehicle,
            throttle: 0.0,
            brake: 0.0,
            we,
            wg: we,
            wo: 0.0,
            ww: 0.0,
            twist: 0.0,
            dtwist: 0.0,
            contact: 0,
            clutch: 0.0,
            gear: 1,
            tp: 0.0,
            te: 0.0,
            load: 0.0,
            overrun: 0.0,
            limiter_cut: 0.0,
            limiter_active: false,
            lash_timer: 0.0,
            lash_contacted_since: false,
            launch_armed: true,
            launch_i: 0.0,
            launch_t: 0.0,
            launch_ref: 0.0,
            lash_heat: 0.0,
            prev_rpm: we * RPM_PER_RADS,
            thr_eff: 0.0,
            thermal: ExhaustThermal::default(),
            spool: TurboSpool::default(),
            gearbox_neutral: false,
            syncing: false,
            sync_target_w: 0.0,
            clutch_cmd: None,
            clutch_rate: 0.0,
            fuel_cut: 0.0,
            throttle_override: None,
            shift_phase: ShiftPhase::None,
            shifting: false,
            ev: Events::default(),
            rng: Rng::new(opts.seed),
            params: Params::default(),
        };
        d.launch_rate = d.launch_rate_for(1);
        d.write_params(0.0);
        d
    }

    // --- inputs --------------------------------------------------------------

    pub fn set_throttle(&mut self, v: f64) {
        self.throttle = clamp(v, 0.0, 1.0);
    }
    pub fn set_brake(&mut self, v: f64) {
        self.brake = clamp(v, 0.0, 1.0);
    }

    /// Swap the engine while driving; speed, gear and wind-up are preserved.
    pub fn set_engine(&mut self, engine: EngineProfile, turbo: Option<TurboConfig>) {
        self.je = engine.engine_inertia.max(0.02);
        self.shift.idle_rpm = engine.idle_rpm;
        self.shift.redline_rpm = engine.redline_rpm;
        let rpm = clamp(self.we * RPM_PER_RADS, engine.idle_rpm, engine.redline_rpm);
        self.we = rpm * RADS_PER_RPM;
        self.prev_rpm = rpm;
        let had_turbo = self.turbo.is_some();
        self.engine = engine;
        self.turbo = turbo;
        self.launch_rate = self.launch_rate_for(1);
        if !(had_turbo && self.turbo.is_some()) {
            self.spool.boost = 0.0;
        }
        self.limiter_cut = 0.0;
        self.limiter_active = false;
    }

    /// Update only the turbo tuning (no engine reset).
    pub fn set_turbo(&mut self, turbo: Option<TurboConfig>) {
        if turbo.is_none() {
            self.spool.boost = 0.0;
        }
        self.turbo = turbo;
    }

    /// Swap the vehicle while driving; road speed is preserved.
    pub fn set_vehicle(&mut self, vehicle: VehicleProfile) {
        let road_speed = self.speed();
        self.r = vehicle.wheel_radius;
        self.fd = vehicle.final_drive;
        self.ratios = vehicle.gear_ratios.clone();
        self.gear_count = self.ratios.len();
        self.jv = vehicle.mass * self.r * self.r + WHEEL_J_PER_R2 * self.r * self.r;
        self.is_auto = vehicle.gearbox == GearboxKind::Auto;
        self.shift.set_kind(vehicle.gearbox);
        self.shift.gear_count = self.gear_count;
        self.shift.set_timing(vehicle.shift_time_ms);
        self.shift.reset();
        self.vehicle = vehicle;
        self.launch_rate = self.launch_rate_for(1);
        self.gear = self.gear.clamp(0, self.gear_count as i32);
        self.ww = road_speed / self.r;
        self.wo = self.ww * self.fd;
        self.twist = 0.0;
        self.dtwist = 0.0;
        self.contact = 0;
    }

    pub fn set_auto_shift(&mut self, on: bool) {
        self.shift.auto_shift = on;
    }

    pub fn shift_up(&mut self) -> bool {
        if self.gear as usize >= self.gear_count {
            return false;
        }
        let g = self.gear + 1;
        self.request(g)
    }

    pub fn shift_down(&mut self) -> bool {
        if self.gear <= 1 {
            return false;
        }
        let g = self.gear - 1;
        self.request(g)
    }

    /// 0 = neutral, 1..N.
    pub fn set_gear(&mut self, n: i32) -> bool {
        self.request(n)
    }

    fn request(&mut self, g: i32) -> bool {
        let mut s = std::mem::take(&mut self.shift);
        let ok = s.request(self, g, true);
        self.shift = s;
        ok
    }

    // --- helpers -------------------------------------------------------------

    pub fn rpm(&self) -> f64 {
        self.we * RPM_PER_RADS
    }
    pub fn speed(&self) -> f64 {
        self.ww * self.r
    }
    pub fn gear(&self) -> i32 {
        self.gear
    }
    pub fn gear_count(&self) -> usize {
        self.gear_count
    }
    pub fn total_ratio(&self) -> f64 {
        if self.gear > 0 {
            self.ratios[self.gear as usize - 1] * self.fd
        } else {
            0.0
        }
    }

    pub fn geared_rpm(&self, g: i32) -> f64 {
        if g <= 0 || g as usize > self.gear_count {
            return 0.0;
        }
        self.ww.abs() * self.fd * self.ratios[g as usize - 1] * RPM_PER_RADS
    }

    /// rpm/s this car sustains in gear `g` once the clutch is home (×0.55).
    pub fn launch_rate_for(&self, g: i32) -> f64 {
        if let Some(r) = self.launch_rate_override {
            return r;
        }
        let i = (g.clamp(1, self.gear_count.max(1) as i32) - 1) as usize;
        let ratio = (self.ratios.get(i).copied().unwrap_or(1.0) * self.fd).abs();
        let ratio = if ratio > 0.0 { ratio } else { 1.0 };
        let wheel_force = self.engine.peak_torque * ratio * self.eff / self.r;
        let accel = wheel_force / self.vehicle.mass.max(1.0);
        let geared_rate = (accel / self.r) * ratio * RPM_PER_RADS;
        clamp(geared_rate * 0.55, 400.0, 12000.0)
    }

    pub(crate) fn input_shaft_target_w(&self, g: i32) -> f64 {
        if g <= 0 || g as usize > self.gear_count {
            return 0.0;
        }
        self.ww * self.fd * self.ratios[g as usize - 1]
    }

    pub(crate) fn select_gear(&mut self, g: i32) {
        self.gear = g.clamp(0, self.gear_count as i32);
    }

    fn jout_side(&self, gear: i32, locked: bool) -> f64 {
        if gear <= 0 {
            return self.jout;
        }
        let rg = self.ratios[gear as usize - 1];
        let up = if locked { self.je + self.jin } else { self.jin };
        up * rg * rg + self.jout
    }

    fn jveh_out(&self) -> f64 {
        self.jv / (self.fd * self.fd)
    }

    fn j_red(&self, gear: i32, locked: bool) -> f64 {
        1.0 / (1.0 / self.jout_side(gear, locked) + 1.0 / self.jveh_out())
    }

    /// First torsional mode for a gear, Hz (clutch locked).
    pub fn mode_hz(&self, gear: i32) -> f64 {
        let w = (self.dl.stiffness * (1.0 / self.jout_side(gear, true) + 1.0 / self.jveh_out())).sqrt();
        w / (2.0 * std::f64::consts::PI)
    }

    fn damp_coeff(&self) -> f64 {
        match self.dl.damping_ratio {
            None => self.dl.damping,
            Some(z) => {
                let locked = self.clutch > 0.5 && !self.gearbox_neutral;
                let j = self.j_red(if self.gear > 0 { self.gear } else { 1 }, locked);
                clamp(2.0 * z * (self.dl.stiffness * j.max(1e-4)).sqrt(), 1.0, 400.0)
            }
        }
    }

    pub fn state(&self) -> DrivetrainState {
        DrivetrainState {
            rpm: self.rpm(),
            speed: self.speed(),
            speed_kmh: self.speed() * 3.6,
            gear: self.gear,
            throttle: self.throttle,
            brake: self.brake,
            twist: self.twist,
            contact: self.contact,
            clutch: self.clutch,
            driveline_torque: self.tp,
            boost: self.spool.boost,
            phase: self.shift_phase,
            shifting: self.shifting,
            limiter: self.limiter_active,
            gear_count: self.gear_count,
            redline: self.engine.redline_rpm,
            idle: self.engine.idle_rpm,
        }
    }

    fn torque_factor(&self, rpm: f64) -> f64 {
        let k = (rpm - self.engine.peak_torque_rpm) / (self.engine.redline_rpm * 0.75);
        clamp(1.0 - 0.85 * k * k, 0.3, 1.0)
    }

    /// Net WOT torque at `rpm` on the current boost.
    pub fn wot_torque(&self, rpm: f64) -> f64 {
        self.engine.peak_torque * self.torque_factor(rpm) * self.spool.boost_mult(self.turbo.as_ref())
            - friction_torque(rpm, 1.0)
    }

    // --- stepping ------------------------------------------------------------

    /// Advance by `dt` seconds and return the refreshed params block.
    pub fn step(&mut self, dt: f64) -> &Params {
        if !(dt > 0.0) {
            self.params.dt = 0.0;
            self.params.ev = Events::default();
            return &self.params;
        }
        let dt = dt.min(0.1);
        let steps = ((dt / self.sub_step).ceil() as usize).clamp(1, MAX_SUBSTEPS);
        let h = dt / steps as f64;
        for _ in 0..steps {
            self.substep(h);
        }
        self.write_params(dt);
        &self.params
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    fn substep(&mut self, h: f64) {
        self.lash_contacted_since = false;
        let mut s = std::mem::take(&mut self.shift);
        s.step(h, self);
        self.shift = s;

        let in_gear = self.gear > 0 && !self.gearbox_neutral;
        let rg = if self.gear > 0 { self.ratios[self.gear as usize - 1] } else { 0.0 };
        let idle = self.engine.idle_rpm;
        let redline = self.engine.redline_rpm;

        // Rev limiter with hysteresis so it bounces.
        if self.limiter_cut > 0.0 {
            self.limiter_cut -= h;
            if self.limiter_cut <= 0.0 && self.rpm() > redline - 200.0 {
                self.limiter_cut = 0.012;
            }
        } else if self.rpm() >= redline {
            self.limiter_cut = 0.05;
        }
        self.limiter_active = self.limiter_cut > 0.0;

        let mut thr = self.throttle_override.unwrap_or(self.throttle);
        thr *= 1.0 - clamp(self.fuel_cut, 0.0, 1.0);
        if self.limiter_active {
            thr = 0.0;
        }
        self.thr_eff = thr;

        let rpm = self.rpm();
        self.spool.step(h, self.turbo.as_ref(), thr, rpm, redline, self.limiter_active, &mut self.ev, &mut self.rng);
        let ti = ThermalInputs {
            rpm,
            idle_rpm: idle,
            redline_rpm: redline,
            thr,
            pedal: self.throttle,
            gearbox_neutral: self.gearbox_neutral,
            limiter_active: self.limiter_active,
            throttle_override: self.throttle_override,
        };
        self.thermal.step(h, &ti, &mut self.ev, &mut self.rng);

        let mut te = thr * self.engine.peak_torque * self.torque_factor(rpm) * self.spool.boost_mult(self.turbo.as_ref())
            - friction_torque(rpm, thr);
        // Idle governor: feed-forward plus proportional, only ever adds torque.
        if self.throttle < 0.06 && rpm < idle * 1.25 && !self.limiter_active {
            let gov = friction_torque(idle, 0.0) + (idle - rpm) * 0.55;
            if gov > te {
                te = gov;
            }
        }
        self.te = te;

        // Driveline spring with backlash dead-band.
        let b = self.dl.backlash;
        let c_damp = self.damp_coeff();
        let mut tp = 0.0;
        if self.twist > b {
            tp = (self.dl.stiffness * (self.twist - b) + c_damp * self.dtwist).max(0.0);
        } else if self.twist < -b {
            tp = (self.dl.stiffness * (self.twist + b) + c_damp * self.dtwist).min(0.0);
        }
        self.tp = tp;

        self.step_clutch(h, in_gear);

        let (t_conv, t_turb) = if self.is_auto { self.converter(self.we, self.wg) } else { (0.0, 0.0) };

        let jgs = if in_gear { self.jin + self.jout / (rg * rg) } else { self.jin };
        let mut tgs = -gearbox_drag(self.wg);
        if in_gear {
            tgs -= tp / rg;
        }
        if self.syncing {
            let err = self.sync_target_w - self.wg;
            tgs += clamp(err * self.jin / 0.008, -400.0, 400.0);
        }
        tgs += t_turb;

        // Clutch: exact one-step constraint torque, capped at capacity.
        let a = te - t_conv;
        let bb = tgs;
        let jred = (self.je * jgs) / (self.je + jgs);
        let tcap = self.dl.clutch_torque_capacity * self.clutch * self.stall_guard();
        let tc = clamp(jred * ((self.we - self.wg) / h + a / self.je - bb / jgs), -tcap, tcap);

        self.we += h * (a - tc) / self.je;
        self.wg += h * (bb + tc) / jgs;

        let w_min = idle * 0.42 * RADS_PER_RPM;
        let w_max = redline * 1.015 * RADS_PER_RPM;
        self.we = clamp(self.we, w_min, w_max);

        if in_gear {
            self.wo = self.wg / rg;
        } else {
            self.wo += h * (-tp - gearbox_drag(self.wo) * 0.5) / self.jout;
        }

        self.step_vehicle(h, tp);

        self.dtwist = self.wo - self.ww * self.fd;
        self.twist += h * self.dtwist;
        if !(self.twist.abs() < 3.0) {
            self.twist = clamp(if self.twist.is_finite() { self.twist } else { 0.0 }, -3.0, 3.0);
        }
        self.detect_lash(h, b);
    }

    /// How much clutch torque the driver/ECU passes as revs approach idle.
    fn stall_guard(&self) -> f64 {
        let idle_w = self.engine.idle_rpm * RADS_PER_RPM;
        clamp((self.we - idle_w * 0.92) / (idle_w * 0.55), 0.0, 1.0)
    }

    fn step_clutch(&mut self, h: f64, in_gear: bool) {
        let mut rate = self.clutch_rate;
        let cmd = match self.clutch_cmd {
            Some(c) => c,
            None => {
                if self.is_auto {
                    let lock_ok = in_gear
                        && self.gear >= 2
                        && self.geared_rpm(self.gear) > self.engine.idle_rpm * 1.35
                        && self.throttle < 0.85;
                    rate = 2.5;
                    if lock_ok {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    self.launch_clutch(h, in_gear)
                }
            }
        };
        if !(rate > 0.0) {
            rate = self.dl.clutch_stiffness * 12.0;
        }
        self.clutch += (clamp(cmd, 0.0, 1.0) - self.clutch) * (h * rate).min(1.0);
        self.clutch = clamp(self.clutch, 0.0, 1.0);
    }

    /// Launch / crawl clutch control. See the original for the five attempts
    /// this replaced; the audible fault is a discontinuity in the rev RATE.
    fn launch_clutch(&mut self, h: f64, in_gear: bool) -> f64 {
        let idle = self.engine.idle_rpm;
        let geared = self.geared_rpm(self.gear);
        if !in_gear || self.gear == 0 {
            self.launch_i = 0.0;
            self.launch_t = 0.0;
            self.launch_ref = 0.0;
            self.launch_armed = true;
            return 0.0;
        }
        let flare = clamp(idle * 1.05 + self.throttle * self.launch_flare_rpm, idle, self.engine.redline_rpm * 0.9);
        if self.launch_armed && self.clutch > 0.985 && geared > flare * 0.75 {
            self.launch_armed = false;
        } else if !self.launch_armed && geared < idle * 0.95 {
            self.launch_armed = true;
        }
        if !self.launch_armed {
            self.launch_i = 0.0;
            self.launch_t = 0.0;
            self.launch_ref = 0.0;
            return 1.0;
        }
        // Sitting still off-throttle is not a launch: creep, and keep reset.
        if self.throttle < 0.05 && geared < idle * 0.5 {
            self.launch_t = 0.0;
            self.launch_ref = 0.0;
            self.launch_i = (self.launch_i - h / 0.20).max(0.0);
            return clamp(self.launch_i, 0.0, 0.22);
        }
        self.launch_t = (self.launch_t + h).min(4.0);

        let rate = self.launch_rate_for(self.gear);
        let slip0 = (flare - idle).max(300.0);
        let s = 1.8;
        let progress = clamp(geared / (slip0 * s).max(1.0), 0.0, 1.0);
        let target_slip = slip0 * (1.0 - progress);

        let slip_demand = geared + target_slip;
        let rpm = self.rpm();
        if !(self.launch_ref > 0.0) {
            self.launch_ref = (idle * 1.05).max(rpm);
        }
        let gap = slip_demand - self.launch_ref;
        let ref_rate = if gap > 0.0 { rate.min(gap / LAUNCH_BLEND) } else { gap / LAUNCH_BLEND };
        self.launch_ref += ref_rate * h;
        let ceiling = slip_demand.max(idle * 1.05);
        self.launch_ref = self.launch_ref.min(ceiling).min(rpm + slip0 * 0.5);
        self.launch_ref = self.launch_ref.max(idle * 1.05);
        // Absorb the flare.
        if rpm > self.launch_ref {
            self.launch_ref = rpm.min(ceiling);
        }
        let target_rpm = self.launch_ref;

        // Feed-forward, then a leaky PI trim.
        let cap = self.dl.clutch_torque_capacity * self.stall_guard();
        let hold_tq = self.te - self.je * ref_rate * RADS_PER_RPM;
        let hold_cmd = if cap > 1.0 { clamp(hold_tq / cap, 0.0, 1.0) } else { 0.0 };
        let e = (rpm - target_rpm) / target_rpm;
        self.launch_i = clamp(self.launch_i * (1.0 - (h / 0.6).min(1.0)) + 8.0 * e * h, -0.4, 0.5);
        let pi = clamp(hold_cmd + self.launch_i + 1.5 * e, 0.0, 1.0);
        // Forced convergence, floored at the feed-forward.
        let close = clamp((self.launch_t - 0.9) / 1.2, 0.0, 1.0);
        pi.max(close.min(hold_cmd))
    }

    /// Torque converter: (pump, turbine) torque.
    fn converter(&self, we: f64, wg: f64) -> (f64, f64) {
        let (k, kr) = (0.008, 0.0048);
        let cap = 4.0 * self.engine.peak_torque;
        if we > wg + 0.5 {
            let sr = clamp(wg / we.max(1e-3), 0.0, 1.0);
            let pump = clamp(k * we * we * (1.0 - sr * sr), 0.0, cap);
            let tr = 1.0 + (1.0 - sr).powf(1.2);
            return (pump, pump * tr);
        }
        if wg > we + 0.5 {
            let sr = clamp(we / wg.max(1e-3), 0.0, 1.0);
            let t = clamp(kr * wg * wg * (1.0 - sr * sr), 0.0, cap);
            return (-t, -t);
        }
        (0.0, 0.0)
    }

    fn step_vehicle(&mut self, h: f64, tp: f64) {
        let veh = &self.vehicle;
        let v = self.ww * self.r;
        let t_drive = if tp > 0.0 { tp * self.fd * self.eff } else { tp * self.fd };
        let f_aero = 0.5 * RHO_AIR * veh.drag_area * v * v;
        let t_aero = if v > 0.0 { f_aero * self.r } else { 0.0 };
        let g = veh.gravity.unwrap_or(G);
        let t_res = (veh.rolling_resistance * veh.mass * g + self.brake * veh.brake_force) * self.r;
        let t_net = t_drive - t_aero;
        if self.ww > 1e-6 {
            let w2 = self.ww + h * (t_net - t_res) / self.jv;
            self.ww = if w2 < 0.0 && t_net < t_res { 0.0 } else { w2.max(0.0) };
        } else {
            self.ww = if t_net > t_res { h * (t_net - t_res) / self.jv } else { 0.0 };
        }
    }

    fn detect_lash(&mut self, h: f64, b: f64) {
        self.lash_timer += h;
        self.lash_heat = (self.lash_heat - h / LASH_COOL).max(0.0);
        let side = if self.twist > b {
            1
        } else if self.twist < -b {
            -1
        } else {
            0
        };
        if side == 0 {
            if self.twist.abs() < b * LASH_RELEASE {
                self.contact = 0;
            }
            return;
        }
        if side == self.contact {
            return;
        }
        let v_impact = self.dtwist.abs();
        self.contact = side;
        if v_impact < LASH_MIN_VEL || self.lash_timer < LASH_REARM {
            return;
        }
        self.lash_timer = 0.0;
        self.lash_contacted_since = true;
        let fatigue = 1.0 / (1.0 + LASH_FATIGUE * self.lash_heat);
        self.lash_heat = (self.lash_heat + 1.0).min(3.0);
        let mag = clamp((v_impact / LASH_REF_VEL).powf(LASH_VEL_EXP) * fatigue, 0.001, 1.0);
        if mag < 0.05 {
            return;
        }
        self.ev.fire_lash(mag);
    }

    fn write_params(&mut self, dt: f64) {
        let rpm = self.rpm();
        let eng = &self.engine;
        let p = &mut self.params;
        p.dt = dt;
        p.rpm = rpm;
        p.f0 = rpm / 120.0;
        p.rpm_norm = clamp((rpm - eng.idle_rpm) / (eng.redline_rpm - eng.idle_rpm), 0.0, 1.0);
        p.d_rpm = if dt > 0.0 { (rpm - self.prev_rpm) / dt } else { 0.0 };
        self.prev_rpm = rpm;
        p.throttle = self.throttle;
        p.limiter = (self.limiter_active || rpm > eng.redline_rpm - 120.0) && self.throttle > 0.5;

        let raw = clamp(self.thr_eff, 0.0, 1.0);
        let sm = if dt > 0.0 { clamp(dt * 12.0, 0.0, 1.0) } else { 1.0 };
        self.load += (raw - self.load) * sm;
        p.load = clamp(self.load, 0.0, 1.0);

        let overrun_target =
            if self.thr_eff < 0.05 && rpm > eng.idle_rpm * 1.7 && self.gear > 0 && self.tp < -2.0 { 1.0 } else { 0.0 };
        self.overrun += (overrun_target - self.overrun) * if dt > 0.0 { clamp(dt * 8.0, 0.0, 1.0) } else { 1.0 };
        p.overrun = clamp(self.overrun, 0.0, 1.0);
        p.torque_sign = if self.tp > 1.0 {
            1.0
        } else if self.tp < -1.0 {
            -1.0
        } else if self.te >= 0.0 {
            1.0
        } else {
            -1.0
        };
        p.gear = self.gear;
        p.gear_ratio = if self.gear > 0 { self.ratios[self.gear as usize - 1] * self.fd } else { 0.0 };
        p.speed = self.ww * self.r;
        p.wheel_rpm = self.ww * self.fd * RPM_PER_RADS;
        p.clutch_slip = (self.we - self.wg) * RPM_PER_RADS;
        p.clutch_engaged = self.clutch;
        p.boost = self.spool.boost;
        p.shifting = self.shifting;
        p.gearbox = self.vehicle.gearbox;
        p.shift_phase = self.shift_phase;
        p.ev = self.ev;
        self.ev.clear();
        p.turbo_speed = self.spool.speed;
        p.egt = self.thermal.egt;
        p.dfco = self.thermal.dfco;
        p.cut_rpm_n = self.thermal.cut_rpm_n;
        p.pop_intensity = self.thermal.pop_intensity(rpm);
    }
}

/// Internal friction + pumping losses, N·m (quadratic term dominates up top).
pub fn friction_torque(rpm: f64, throttle: f64) -> f64 {
    (18.0 + 0.012 * rpm + 2.2e-6 * rpm * rpm) * (1.0 - 0.62 * throttle)
}

fn gearbox_drag(w: f64) -> f64 {
    0.006 * w
        + if w > 0.5 {
            0.4
        } else if w < -0.5 {
            -0.4
        } else {
            0.0
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gearbox::gear_vehicle;

    fn car(engine: &str, vehicle: &str) -> Drivetrain {
        let e = EngineProfile::builtin(engine).unwrap();
        let v = gear_vehicle(&e, &VehicleProfile::builtin(vehicle).unwrap());
        Drivetrain::new(e, None, v, DrivetrainOptions::default())
    }

    #[test]
    fn idles_at_idle() {
        let mut d = car("v8cross", "sports");
        d.set_gear(0);
        for _ in 0..300 {
            d.step(1.0 / 60.0);
        }
        assert!((d.rpm() - 700.0).abs() < 60.0, "{}", d.rpm());
    }

    #[test]
    fn launch_revs_never_go_backwards_and_car_moves() {
        for (e, v) in [("v8cross", "sports"), ("i4", "hatch"), ("v12", "supercar"), ("i6diesel", "truck"), ("rotary2", "hatch")] {
            let mut d = car(e, v);
            for _ in 0..30 {
                d.step(1.0 / 60.0);
            }
            d.set_throttle(1.0);
            let mut prev = d.rpm();
            let mut worst_drop: f64 = 0.0;
            for i in 0..(60 * 3) {
                d.step(1.0 / 60.0);
                let r = d.rpm();
                // Only during the launch (first gear, before any shift).
                if d.gear() == 1 && !d.state().shifting && i < 90 {
                    worst_drop = worst_drop.max(prev - r);
                }
                prev = r;
            }
            assert!(d.speed() > 8.0, "{e}/{v}: speed {}", d.speed());
            assert!(worst_drop < 60.0, "{e}/{v}: revs fell {worst_drop} rpm in a frame");
        }
    }

    #[test]
    fn upshifts_under_full_throttle() {
        let mut d = car("v8cross", "sports");
        d.set_throttle(1.0);
        for _ in 0..(60 * 12) {
            d.step(1.0 / 60.0);
        }
        assert!(d.gear() >= 3, "gear {}", d.gear());
        assert!(d.rpm() <= d.engine.redline_rpm * 1.02);
    }

    #[test]
    fn lift_produces_overrun_and_lash() {
        let mut d = car("v8cross", "sports");
        d.set_throttle(1.0);
        for _ in 0..(60 * 4) {
            d.step(1.0 / 60.0);
        }
        d.set_throttle(0.0);
        let mut lash = 0.0f64;
        let mut over = 0.0f64;
        for _ in 0..60 {
            let p = *d.step(1.0 / 60.0);
            lash = lash.max(p.ev.lash);
            over = over.max(p.overrun);
        }
        assert!(over > 0.5, "overrun {over}");
        assert!(lash > 0.0, "no lash clunk on lift-off");
    }
}
