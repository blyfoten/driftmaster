//! Physical descriptions of engines and vehicles. No audio here.
//!
//! Everything downstream is DERIVED from this data. A four-stroke fires each
//! cylinder once every two crank revolutions, so the fundamental period is 720°
//! and `f0 = rpm / 120`; engine orders are multiples of 0.5, and the half-orders
//! that give a cross-plane V8 its burble are a consequence of where the
//! cylinders sit in that cycle.
//!
//! Field names serialise in camelCase, matching the original's preset JSON.

use std::collections::BTreeMap;

/// Speed of sound, m/s (hot exhaust gas is faster; see `gas_temp_factor`).
pub const SPEED_OF_SOUND: f64 = 343.0;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct PulseShape {
    /// Blowdown attack rate (per cycle).
    pub attack: f64,
    /// Blowdown decay rate (per cycle).
    pub decay: f64,
    /// How much both sharpen with load (0.65 = reference).
    pub hardness: f64,
    /// Per-cylinder static spread, percent.
    pub jitter: f64,
    /// Override: cycle-to-cycle amplitude COV at full load.
    pub ccv: Option<f64>,
    /// Override: ignition timing jitter, degrees.
    pub jitter_deg: Option<f64>,
}

impl Default for PulseShape {
    fn default() -> Self {
        PulseShape { attack: 26.0, decay: 4.4, hardness: 0.55, jitter: 2.6, ccv: None, jitter_deg: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct ExhaustGeometry {
    /// Header/downpipe length, m.
    pub bank: f64,
    /// Optional different header length for bank index 1 (unequal headers).
    #[cfg_attr(feature = "serde", serde(rename = "bankB"))]
    pub bank_b: Option<f64>,
    /// Shared pipe after the banks merge, m.
    pub collector: f64,
    /// Open-end reflection magnitude, 0..1.
    pub reflection: f64,
    /// Wall-loss factor.
    pub damping: f64,
    /// Muffler chamber lengths, m.
    pub muffler: Vec<f64>,
}

impl Default for ExhaustGeometry {
    fn default() -> Self {
        ExhaustGeometry {
            bank: 1.75,
            bank_b: None,
            collector: 1.35,
            reflection: 0.63,
            damping: 0.34,
            muffler: vec![0.40, 0.26, 0.17],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct IntakeGeometry {
    /// Fixed airbox Helmholtz resonance, Hz.
    pub helmholtz: f64,
    pub q: f64,
    pub level: f64,
}

impl Default for IntakeGeometry {
    fn default() -> Self {
        IntakeGeometry { helmholtz: 78.0, q: 5.0, level: 0.30 }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct EngineProfile {
    pub label: String,
    /// Cylinder count (for a rotary: power pulses per 720°).
    pub cylinders: u32,
    pub firing_order: Vec<u32>,
    /// Cylinder numbers per exhaust bank.
    pub banks: Vec<Vec<u32>>,
    /// Per-cylinder crank-angle trim, degrees.
    pub pin_offsets: BTreeMap<u32, f64>,
    pub idle_rpm: f64,
    pub redline_rpm: f64,
    pub peak_torque: f64,
    pub peak_torque_rpm: f64,
    /// Forward gears this engine is built with (ratios are designed per car).
    pub gears: u32,
    pub engine_inertia: f64,
    pub gas_temp_factor: f64,
    pub pulse: PulseShape,
    pub exhaust: ExhaustGeometry,
    pub intake: IntakeGeometry,
    /// Overall level trim of the combustion voice.
    pub voice: f64,
}

impl Default for EngineProfile {
    fn default() -> Self {
        EngineProfile::builtin("v8cross").unwrap()
    }
}

/// Built-in engine ids, in the original's order.
pub const ENGINE_IDS: [&str; 16] = [
    "vtwin", "i3", "rotary2", "i4", "boxer4", "i5", "i6", "i6diesel", "v6", "v6tt", "flat6", "v8cross", "v8tt",
    "v8flat", "v10", "v12",
];

#[allow(clippy::too_many_arguments)]
fn eng(
    label: &str,
    cyl: u32,
    fo: &[u32],
    banks: &[&[u32]],
    pins: &[(u32, f64)],
    (idle, red, tq, tq_rpm, gears): (f64, f64, f64, f64, u32),
    (inertia, gas): (f64, f64),
    (attack, decay, hardness, jitter): (f64, f64, f64, f64),
    (bank, bank_b, collector, reflection, damping, muffler): (f64, Option<f64>, f64, f64, f64, [f64; 3]),
    (helmholtz, q, level): (f64, f64, f64),
    voice: f64,
) -> EngineProfile {
    EngineProfile {
        label: label.to_string(),
        cylinders: cyl,
        firing_order: fo.to_vec(),
        banks: banks.iter().map(|b| b.to_vec()).collect(),
        pin_offsets: pins.iter().copied().collect(),
        idle_rpm: idle,
        redline_rpm: red,
        peak_torque: tq,
        peak_torque_rpm: tq_rpm,
        gears,
        engine_inertia: inertia,
        gas_temp_factor: gas,
        pulse: PulseShape { attack, decay, hardness, jitter, ccv: None, jitter_deg: None },
        exhaust: ExhaustGeometry { bank, bank_b, collector, reflection, damping, muffler: muffler.to_vec() },
        intake: IntakeGeometry { helmholtz, q, level },
        voice,
    }
}

impl EngineProfile {
    /// One of the 16 built-in engines (see [`ENGINE_IDS`]).
    pub fn builtin(id: &str) -> Option<EngineProfile> {
        Some(match id {
            // 90° V-twin: fires at 0/270°, two cylinders in two pipes.
            "vtwin" => eng("V-twin 90° 1.2", 2, &[1, 2], &[&[1], &[2]], &[(2, -90.0)],
                (1150.0, 9500.0, 125.0, 8000.0, 6), (0.055, 1.34), (40.0, 6.5, 0.72, 2.0),
                (0.95, Some(1.10), 0.55, 0.50, 0.34, [0.16, 0.11, 0.075]), (165.0, 6.0, 0.40), 0.92),
            "i3" => eng("Inline-3 1.0", 3, &[1, 2, 3], &[&[1, 2, 3]], &[],
                (850.0, 6500.0, 200.0, 2200.0, 5), (0.16, 1.30), (34.0, 5.5, 0.62, 1.6),
                (1.45, None, 1.10, 0.55, 0.42, [0.32, 0.21, 0.14]), (105.0, 5.5, 0.34), 1.00),
            // Two-rotor Wankel: 4 pulses per 720°, long overlapping pulses.
            "rotary2" => eng("Rotary 1.3 twin-rotor", 4, &[1, 2, 3, 4], &[&[1, 2, 3, 4]], &[],
                (900.0, 9000.0, 220.0, 5500.0, 5), (0.14, 1.40), (18.0, 3.0, 0.70, 1.2),
                (1.05, None, 0.80, 0.52, 0.30, [0.20, 0.13, 0.09]), (145.0, 6.6, 0.46), 0.94),
            "i4" => eng("Inline-4 2.0", 4, &[1, 3, 4, 2], &[&[1, 2, 3, 4]], &[],
                (800.0, 7200.0, 240.0, 3900.0, 6), (0.19, 1.28), (38.0, 6.2, 0.66, 1.1),
                (1.30, None, 1.05, 0.52, 0.44, [0.30, 0.19, 0.12]), (118.0, 6.0, 0.32), 0.96),
            // The rumble is a header-length mismatch, not the firing order.
            "boxer4" => eng("Flat-4 boxer (unequal headers)", 4, &[1, 3, 2, 4], &[&[1, 3], &[2, 4]], &[(3, 6.0), (4, -6.0)],
                (800.0, 6800.0, 300.0, 3200.0, 6), (0.20, 1.27), (32.0, 5.4, 0.60, 2.2),
                (1.62, Some(0.98), 1.15, 0.58, 0.40, [0.34, 0.22, 0.15]), (100.0, 5.2, 0.36), 1.00),
            "i5" => eng("Inline-5 2.5", 5, &[1, 2, 4, 5, 3], &[&[1, 2, 3, 4, 5]], &[],
                (820.0, 7000.0, 360.0, 3200.0, 6), (0.24, 1.29), (33.0, 5.6, 0.64, 1.5),
                (1.38, None, 1.08, 0.56, 0.41, [0.31, 0.20, 0.13]), (108.0, 5.6, 0.34), 1.00),
            "i6" => eng("Inline-6 3.0", 6, &[1, 5, 3, 6, 2, 4], &[&[1, 2, 3, 4, 5, 6]], &[],
                (750.0, 7000.0, 420.0, 3000.0, 7), (0.27, 1.28), (30.0, 5.0, 0.58, 0.7),
                (1.55, None, 1.20, 0.54, 0.38, [0.33, 0.21, 0.14]), (95.0, 6.4, 0.33), 0.98),
            // Compression ignition: the sharpest pulse here, cool exhaust.
            "i6diesel" => eng("Inline-6 diesel 6.7", 6, &[1, 5, 3, 6, 2, 4], &[&[1, 2, 3, 4, 5, 6]], &[],
                (640.0, 4600.0, 950.0, 1900.0, 8), (0.62, 1.16), (68.0, 9.5, 0.88, 1.4),
                (1.35, None, 1.65, 0.52, 0.60, [0.46, 0.30, 0.20]), (88.0, 4.6, 0.24), 1.02),
            "v6" => eng("V6 60°", 6, &[1, 4, 2, 5, 3, 6], &[&[1, 2, 3], &[4, 5, 6]], &[],
                (780.0, 6800.0, 380.0, 3600.0, 6), (0.26, 1.28), (31.0, 5.2, 0.61, 1.3),
                (1.20, None, 1.05, 0.56, 0.40, [0.30, 0.20, 0.13]), (102.0, 5.8, 0.33), 0.98),
            // Twin-turbo build exhaust: cool gas, short headers, heavy damping.
            "v6tt" => eng("V6 3.8 twin-turbo build", 6, &[1, 4, 2, 5, 3, 6], &[&[1, 2, 3], &[4, 5, 6]], &[],
                (750.0, 7100.0, 640.0, 3600.0, 7), (0.29, 1.22), (29.0, 5.0, 0.60, 1.2),
                (0.95, None, 1.30, 0.50, 0.52, [0.34, 0.23, 0.15]), (112.0, 5.4, 0.30), 0.98),
            "flat6" => eng("Flat-6 3.8", 6, &[1, 6, 2, 4, 3, 5], &[&[1, 2, 3], &[4, 5, 6]], &[],
                (800.0, 8500.0, 420.0, 5000.0, 7), (0.22, 1.31), (44.0, 7.0, 0.74, 0.9),
                (0.85, None, 0.72, 0.48, 0.30, [0.22, 0.15, 0.10]), (138.0, 7.2, 0.42), 1.00),
            // Bank A fires at 0/270/540/630: uneven within a bank → the burble.
            "v8cross" => eng("V8 cross-plane 5.0", 8, &[1, 8, 7, 3, 6, 5, 4, 2], &[&[1, 2, 3, 4], &[5, 6, 7, 8]], &[],
                (700.0, 7000.0, 540.0, 4200.0, 6), (0.38, 1.26), (26.0, 4.4, 0.55, 2.6),
                (1.75, None, 1.35, 0.63, 0.34, [0.40, 0.26, 0.17]), (78.0, 5.0, 0.30), 1.06),
            "v8tt" => eng("V8 4.0 twin-turbo build", 8, &[1, 8, 7, 3, 6, 5, 4, 2], &[&[1, 2, 3, 4], &[5, 6, 7, 8]], &[],
                (660.0, 6800.0, 800.0, 3000.0, 8), (0.42, 1.21), (24.0, 4.2, 0.54, 2.4),
                (1.10, None, 1.55, 0.58, 0.55, [0.42, 0.28, 0.18]), (74.0, 4.8, 0.28), 1.05),
            // Banks alternate perfectly: no half-orders, a flat high scream.
            "v8flat" => eng("V8 flat-plane 4.5", 8, &[1, 5, 3, 7, 4, 8, 2, 6], &[&[1, 2, 3, 4], &[5, 6, 7, 8]], &[],
                (900.0, 9000.0, 460.0, 6000.0, 7), (0.25, 1.33), (52.0, 8.4, 0.82, 0.6),
                (0.78, None, 0.62, 0.44, 0.26, [0.18, 0.12, 0.08]), (155.0, 7.8, 0.44), 1.00),
            "v10" => eng("V10 5.2", 10, &[1, 6, 5, 10, 2, 7, 3, 8, 4, 9], &[&[1, 2, 3, 4, 5], &[6, 7, 8, 9, 10]], &[],
                (900.0, 8700.0, 560.0, 6500.0, 7), (0.30, 1.32), (48.0, 7.8, 0.80, 0.8),
                (0.82, None, 0.66, 0.46, 0.27, [0.19, 0.13, 0.09]), (148.0, 7.4, 0.45), 1.02),
            "v12" => eng("V12 6.5", 12, &[1, 7, 5, 11, 3, 9, 6, 12, 2, 8, 4, 10], &[&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]], &[],
                (850.0, 8500.0, 690.0, 5800.0, 8), (0.36, 1.31), (46.0, 7.4, 0.78, 0.5),
                (0.90, None, 0.70, 0.47, 0.28, [0.20, 0.14, 0.09]), (142.0, 7.0, 0.44), 1.04),
            _ => return None,
        })
    }

    /// Crank angle (0-720°) at which each cylinder fires, as (cylinder, angle).
    pub fn firing_angles(&self) -> Vec<(u32, f64)> {
        let n = self.cylinders.max(1) as f64;
        let interval = 720.0 / n;
        self.firing_order
            .iter()
            .enumerate()
            .map(|(i, &cyl)| {
                let trim = self.pin_offsets.get(&cyl).copied().unwrap_or(0.0);
                (cyl, (i as f64 * interval + trim + 720.0).rem_euclid(720.0))
            })
            .collect()
    }

    /// Sorted firing angles of one exhaust bank.
    pub fn bank_angles(&self, bank: usize) -> Vec<f64> {
        let all = self.firing_angles();
        let mut v: Vec<f64> = self.banks[bank]
            .iter()
            .filter_map(|c| all.iter().find(|(cc, _)| cc == c).map(|(_, a)| *a))
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    }

    /// Clamp everything a hand-edited preset could break into a usable range.
    pub fn sanitise(&mut self) {
        use crate::util::{clamp, fin};
        self.cylinders = self.cylinders.clamp(1, 16);
        if self.firing_order.is_empty() {
            self.firing_order = (1..=self.cylinders).collect();
        }
        if self.banks.is_empty() || self.banks.iter().any(|b| b.is_empty()) {
            self.banks = vec![self.firing_order.clone()];
        }
        self.idle_rpm = clamp(fin(self.idle_rpm, 800.0), 400.0, 2500.0);
        self.redline_rpm = clamp(fin(self.redline_rpm, 7000.0), 3000.0, 12000.0).max(self.idle_rpm + 500.0);
        self.peak_torque = clamp(fin(self.peak_torque, 300.0), 40.0, 1400.0);
        self.peak_torque_rpm = clamp(fin(self.peak_torque_rpm, 4000.0), 1200.0, 9000.0);
        self.gears = self.gears.clamp(3, 10);
        self.engine_inertia = clamp(fin(self.engine_inertia, 0.25), 0.02, 1.2);
        self.gas_temp_factor = clamp(fin(self.gas_temp_factor, 1.28), 0.8, 1.8);
        self.voice = clamp(fin(self.voice, 1.0), 0.2, 2.0);
        let p = &mut self.pulse;
        p.attack = clamp(fin(p.attack, 30.0), 5.0, 90.0);
        p.decay = clamp(fin(p.decay, 5.0), 1.0, 14.0);
        p.hardness = clamp(fin(p.hardness, 0.65), 0.0, 1.5);
        p.jitter = clamp(fin(p.jitter, 1.0), 0.0, 6.0);
        let e = &mut self.exhaust;
        e.bank = clamp(fin(e.bank, 1.2), 0.2, 2.5);
        e.bank_b = e.bank_b.map(|b| clamp(fin(b, e.bank), 0.2, 2.5));
        e.collector = clamp(fin(e.collector, 1.0), 0.2, 3.0);
        e.reflection = clamp(fin(e.reflection, 0.5), 0.05, 0.9);
        e.damping = clamp(fin(e.damping, 0.4), 0.1, 1.5);
        e.muffler.resize(3, 0.2);
        for m in e.muffler.iter_mut() {
            *m = clamp(fin(*m, 0.2), 0.0, 0.8);
        }
        let i = &mut self.intake;
        i.helmholtz = clamp(fin(i.helmholtz, 110.0), 40.0, 400.0);
        i.q = clamp(fin(i.q, 6.0), 0.5, 14.0);
        i.level = clamp(fin(i.level, 0.33), 0.0, 1.5);
    }
}

/// Quarter-wave resonance of a pipe, Hz.
pub fn pipe_frequency(length: f64, gas_temp_factor: f64) -> f64 {
    (SPEED_OF_SOUND * gas_temp_factor) / (4.0 * length.max(0.05))
}

/// Round-trip delay of a pipe, seconds.
pub fn pipe_delay(length: f64, gas_temp_factor: f64) -> f64 {
    (2.0 * length.max(0.05)) / (SPEED_OF_SOUND * gas_temp_factor)
}

// ---------------------------------------------------------------------------
// Vehicles
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum GearboxKind {
    #[default]
    Manual,
    /// Dual clutch: overlapping clutches, loudest shift bang.
    Dct,
    /// Torque-converter automatic: no hard cut, everything smeared.
    Auto,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct VehicleProfile {
    pub label: String,
    pub mass: f64,
    pub wheel_radius: f64,
    pub final_drive: f64,
    pub gear_ratios: Vec<f64>,
    /// Cd·A, m².
    pub drag_area: f64,
    pub rolling_resistance: f64,
    pub brake_force: f64,
    pub gearbox: GearboxKind,
    pub shift_time_ms: f64,
    pub gear_teeth: Vec<f64>,
    /// m/s², if the host runs its own gravity.
    pub gravity: Option<f64>,
}

impl Default for VehicleProfile {
    fn default() -> Self {
        VehicleProfile::builtin("sports").unwrap()
    }
}

pub const VEHICLE_IDS: [&str; 5] = ["hatch", "sports", "supercar", "muscle", "truck"];

impl VehicleProfile {
    pub fn builtin(id: &str) -> Option<VehicleProfile> {
        #[allow(clippy::too_many_arguments)]
        fn v(label: &str, mass: f64, r: f64, fd: f64, ratios: &[f64], drag: f64, roll: f64, brake: f64,
             gb: GearboxKind, shift: f64, teeth: &[f64]) -> VehicleProfile {
            VehicleProfile {
                label: label.into(), mass, wheel_radius: r, final_drive: fd, gear_ratios: ratios.to_vec(),
                drag_area: drag, rolling_resistance: roll, brake_force: brake, gearbox: gb,
                shift_time_ms: shift, gear_teeth: teeth.to_vec(), gravity: None,
            }
        }
        use GearboxKind::*;
        Some(match id {
            "hatch" => v("Hot hatch", 1320.0, 0.31, 4.05, &[3.31, 2.13, 1.48, 1.14, 0.95, 0.82], 0.68, 0.014, 9500.0,
                Manual, 130.0, &[37.0, 31.0, 27.0, 24.0, 22.0, 20.0]),
            "sports" => v("Sports car", 1450.0, 0.33, 3.73, &[3.55, 2.05, 1.39, 1.00, 0.82, 0.67], 0.62, 0.013, 12000.0,
                Manual, 95.0, &[39.0, 33.0, 28.0, 25.0, 22.0, 19.0]),
            "supercar" => v("Supercar (dual-clutch)", 1560.0, 0.34, 3.90, &[3.08, 2.19, 1.63, 1.29, 1.03, 0.84, 0.69], 0.60, 0.012, 15000.0,
                Dct, 45.0, &[41.0, 35.0, 30.0, 26.0, 23.0, 20.0, 18.0]),
            "muscle" => v("Muscle car", 1720.0, 0.35, 3.55, &[2.97, 2.07, 1.43, 1.00, 0.71], 0.78, 0.016, 11000.0,
                Manual, 150.0, &[35.0, 30.0, 26.0, 23.0, 20.0]),
            "truck" => v("Pickup (automatic)", 2400.0, 0.38, 3.73, &[4.17, 2.34, 1.52, 1.14, 0.87, 0.69], 1.05, 0.018, 13000.0,
                Auto, 190.0, &[43.0, 36.0, 31.0, 27.0, 24.0, 21.0]),
            _ => return None,
        })
    }
}

/// Driveline compliance: the torsional spring, damper and backlash.
#[derive(Clone, Debug, PartialEq)]
pub struct DrivelineParams {
    /// N·m per radian of twist, at the gearbox output.
    pub stiffness: f64,
    /// Target damping ratio; the coefficient is derived per gear. `None` = fixed `damping`.
    pub damping_ratio: Option<f64>,
    pub damping: f64,
    /// rad of free play.
    pub backlash: f64,
    pub clutch_torque_capacity: f64,
    pub clutch_stiffness: f64,
}

impl Default for DrivelineParams {
    fn default() -> Self {
        DrivelineParams {
            stiffness: 5200.0,
            damping_ratio: Some(0.22),
            damping: 13.0,
            backlash: 0.035,
            clutch_torque_capacity: 900.0,
            clutch_stiffness: 3.2,
        }
    }
}

/// The bolt-on turbo. Numeric flags (0/1) keep the JSON identical to the
/// original's presets; use the helper methods to read them.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase", default))]
pub struct TurboConfig {
    pub enabled: f64,
    /// Shaft inertia, s.
    pub inertia: f64,
    /// bar.
    pub max_boost: f64,
    /// Blade order of the whistle.
    pub whine_order: f64,
    /// rpm at which the turbine lights.
    pub boost_rpm: f64,
    /// 0 = no valve, 1 = atmospheric, 2 = recirculating.
    pub valve: f64,
    /// Valve capacity 0..1: big = "chiu", small = "stu-stu-stu".
    pub bov: f64,
    /// Flutter trim.
    pub surge: f64,
    pub flutter_hz: f64,
    pub screamer: f64,
    pub anti_lag: f64,
}

impl Default for TurboConfig {
    fn default() -> Self {
        TurboConfig {
            enabled: 0.0,
            inertia: 0.42,
            max_boost: 1.1,
            whine_order: 52.0,
            boost_rpm: 3500.0,
            valve: 1.0,
            bov: 0.40,
            surge: 1.0,
            flutter_hz: 13.0,
            screamer: 0.0,
            anti_lag: 0.0,
        }
    }
}

impl TurboConfig {
    pub fn is_enabled(&self) -> bool {
        self.enabled >= 0.5
    }
    pub fn has_screamer(&self) -> bool {
        self.screamer >= 0.5
    }
    pub fn has_anti_lag(&self) -> bool {
        self.anti_lag >= 0.5
    }
    /// 0 none, 1 atmospheric, 2 recirculating.
    pub fn valve_kind(&self) -> u8 {
        crate::util::clamp(self.valve, 0.0, 2.0).round() as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v8_cross_plane_bank_angles() {
        let p = EngineProfile::builtin("v8cross").unwrap();
        assert_eq!(p.bank_angles(0), vec![0.0, 270.0, 540.0, 630.0]);
    }

    #[test]
    fn vtwin_pin_offset() {
        let p = EngineProfile::builtin("vtwin").unwrap();
        assert_eq!(p.bank_angles(1), vec![270.0]);
    }

    #[test]
    fn all_builtins_exist() {
        for id in ENGINE_IDS {
            assert!(EngineProfile::builtin(id).is_some(), "{id}");
        }
        for id in VEHICLE_IDS {
            assert!(VehicleProfile::builtin(id).is_some(), "{id}");
        }
    }
}
