//! Gear ratios designed for the engine AND the car it sits in.
//!
//! top gear   drag-limited top speed lands just past peak POWER rpm
//! first gear what the tyres can use at launch, bounded by a sensible spread
//! between    a progressive series: big steps low, close steps high
//!
//! The final drive stays the vehicle's own; only the box ratios change.

use crate::profiles::{EngineProfile, TurboConfig, VehicleProfile};
use crate::util::{clamp, RPM_PER_RADS};

const RHO_AIR: f64 = 1.225;
const G: f64 = 9.81;
/// Scales every overall ratio: below 1 lowers rpm at any road speed.
const RATIO_SCALE: f64 = 0.8;

/// Net wide-open-throttle torque at `rpm` (the law the physics integrates).
pub fn wot_torque(engine: &EngineProfile, turbo: Option<&TurboConfig>, rpm: f64, boost: f64) -> f64 {
    let k = (rpm - engine.peak_torque_rpm) / (engine.redline_rpm * 0.75);
    let shape = clamp(1.0 - 0.85 * k * k, 0.3, 1.0);
    let bm = turbo.map(|t| 1.0 + 0.55 * boost * t.max_boost).unwrap_or(1.0);
    let friction = (18.0 + 0.012 * rpm + 2.2e-6 * rpm * rpm) * (1.0 - 0.62);
    engine.peak_torque * shape * bm - friction
}

#[derive(Clone, Copy, Debug)]
pub struct PowerPeak {
    pub rpm: f64,
    /// W
    pub power: f64,
    /// N·m, the curve's maximum
    pub torque: f64,
}

pub fn power_peak(engine: &EngineProfile) -> PowerPeak {
    let mut best = PowerPeak { rpm: engine.redline_rpm, power: 0.0, torque: 0.0 };
    let mut rpm = engine.idle_rpm;
    while rpm <= engine.redline_rpm {
        let t = wot_torque(engine, None, rpm, 1.0);
        let p = t * rpm / RPM_PER_RADS;
        if p > best.power {
            best.power = p;
            best.rpm = rpm;
        }
        if t > best.torque {
            best.torque = t;
        }
        rpm += 25.0;
    }
    best
}

fn spread_range(n: usize) -> (f64, f64) {
    let n = n as f64;
    (2.6 + 0.4 * (n - 4.0), 3.8 + 0.8 * (n - 4.0))
}

#[derive(Clone, Debug)]
pub struct GearboxDesign {
    pub gear_ratios: Vec<f64>,
    pub gear_teeth: Vec<f64>,
    /// Drag-limited top speed of the design, m/s.
    pub top_speed: f64,
}

pub fn design_gearbox(engine: &EngineProfile, vehicle: &VehicleProfile, gears: Option<u32>) -> GearboxDesign {
    let want = gears
        .map(|g| g as f64)
        .or(if engine.gears > 0 { Some(engine.gears as f64) } else { None })
        .or(if !vehicle.gear_ratios.is_empty() { Some(vehicle.gear_ratios.len() as f64) } else { None })
        .unwrap_or(6.0);
    let n = clamp(want, 3.0, 10.0).round() as usize;
    let g = vehicle.gravity.unwrap_or(G);
    let eff = 0.92;
    let r = vehicle.wheel_radius;
    let fd = vehicle.final_drive;
    let m = vehicle.mass;
    let resist = |v: f64| 0.5 * RHO_AIR * vehicle.drag_area * v * v + vehicle.rolling_resistance * m * g;

    let pk = power_peak(engine);
    let rpm_top = (pk.rpm * 1.04).min(engine.redline_rpm * 0.9);
    let p_wheel = eff * wot_torque(engine, None, rpm_top, 1.0) * rpm_top / RPM_PER_RADS;
    let (mut lo, mut hi) = (0.0f64, 200.0f64);
    for _ in 0..60 {
        let v = 0.5 * (lo + hi);
        if resist(v) * v < p_wheel {
            lo = v;
        } else {
            hi = v;
        }
    }
    let v_top = lo;
    let r_top = (rpm_top / RPM_PER_RADS) * r / v_top.max(1.0);

    let r_grip = 0.6 * m * g * r / (pk.torque.max(1.0) * eff);
    let (s_min, s_max) = spread_range(n);
    let s = clamp(r_grip / r_top, s_min, s_max);

    let mut gear_ratios = Vec::with_capacity(n);
    for k in 1..=n {
        let x = ((n - k) as f64 / (n - 1) as f64).powf(1.15);
        let ratio = RATIO_SCALE * r_top * s.powf(x) / fd;
        gear_ratios.push((ratio * 1000.0).round() / 1000.0);
    }
    let gear_teeth = gear_ratios.iter().map(|ratio| clamp(16.0 + 6.5 * ratio, 17.0, 46.0).round()).collect();
    GearboxDesign { gear_ratios, gear_teeth, top_speed: v_top }
}

/// `vehicle` with its gearbox redesigned for `engine`.
pub fn gear_vehicle(engine: &EngineProfile, vehicle: &VehicleProfile) -> VehicleProfile {
    let d = design_gearbox(engine, vehicle, None);
    VehicleProfile { gear_ratios: d.gear_ratios, gear_teeth: d.gear_teeth, ..vehicle.clone() }
}
