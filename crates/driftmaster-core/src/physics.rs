use glam::{Quat, Vec3};

use crate::math::Transform;
use std::f32::consts::PI;
use std::sync::OnceLock;

use crate::track::Track;

// ---------------------------------------------------------------------------
// Global constants
// ---------------------------------------------------------------------------

/// Fixed solver step. The tyre/wheel-spin loop is the stiffest part of the model
/// (natural frequency ~150 rad/s), so it needs a step well below 1/150 s.
pub const PHYSICS_DT: f32 = 1.0 / 300.0;
/// Upper bound on solver steps per rendered frame (keeps a stall from spiralling).
pub const MAX_SUBSTEPS: u32 = 20;

pub const GRAVITY: f32 = 9.81;
const AIR_DENSITY: f32 = 1.225;

/// Tyre load sensitivity: peak mu falls off as vertical load rises above the
/// static corner load. This is what makes lateral load transfer actually cost
/// grip, and is the origin of most steady-state under/oversteer balance.
const LOAD_SENSITIVITY: f32 = 0.20;

/// Carcass relaxation lengths (m). Forces build up over rolled distance rather
/// than instantaneously, which gives the tyre a natural lag and - crucially -
/// makes the model behave correctly all the way down to zero speed.
const RELAX_LON: f32 = 0.22;
const RELAX_LAT: f32 = 0.40;
/// Clamp on the stored carcass deflection, expressed in normalised slip units.
const DEFL_LIMIT: f32 = 8.0;
/// Relaxation floor (m/s). Without it the deflection state has no decay path at
/// zero speed, so a car braked to a standstill winds the carcass up like a
/// spring and shoves itself backwards when the brakes come off. This is the
/// standard low-speed extension; at 1.5 m/s it costs a few percent of slip at
/// walking pace and nothing at all at racing speed.
const RELAX_FLOOR: f32 = 1.5;

// ---------------------------------------------------------------------------
// Tyre force curve (normalised Magic Formula)
// ---------------------------------------------------------------------------

/// Normalised Pacejka-style shape function `f(s)` with `f(0) = 0`, a peak of
/// exactly `1.0` at `s = 1`, and a sliding plateau of `slide_ratio` as
/// `s -> inf`. `s` is the combined slip magnitude normalised by the surface's
/// peak slip, so `mu * Fz * f(s)` is the full force magnitude and the friction
/// ellipse falls out of the vector construction for free.
#[derive(Clone, Copy, Debug)]
pub struct TireCurve {
    pub b: f32,
    pub c: f32,
    pub e: f32,
}

impl TireCurve {
    pub fn new(slide_ratio: f32, e: f32) -> Self {
        let sr = slide_ratio.clamp(0.35, 0.98);
        // sin(C * pi/2) = slide_ratio, taking the descending branch.
        let c = 2.0 - (2.0 / PI) * sr.asin();
        // Place the peak at s = 1: B - E*(B - atan B) = tan(pi / 2C).
        let target = (PI / (2.0 * c)).tan();
        let (mut lo, mut hi) = (0.05_f32, 80.0_f32);
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if mid - e * (mid - mid.atan()) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Self { b: 0.5 * (lo + hi), c, e }
    }

    #[inline]
    pub fn eval(&self, s: f32) -> f32 {
        let bs = self.b * s;
        (self.c * (bs - self.e * (bs - bs.atan())).atan()).sin()
    }
}

// ---------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------

/// Road surface types with specific friction coefficients and base colors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SurfaceType {
    #[default]
    Asphalt,
    Gravel,
    SnowIce,
}

impl SurfaceType {
    #[inline]
    fn index(&self) -> usize {
        match self {
            SurfaceType::Asphalt => 0,
            SurfaceType::Gravel => 1,
            SurfaceType::SnowIce => 2,
        }
    }

    /// Peak friction coefficient (mu) for tire-surface interaction. These are
    /// competition-tyre numbers, not road-car ones: a rally car on its proper
    /// rubber for the surface, rather than a road tyre caught out on it.
    pub fn friction_coefficient(&self) -> f32 {
        match self {
            SurfaceType::Asphalt => 1.28,
            SurfaceType::Gravel => 0.84,
            SurfaceType::SnowIce => 0.34,
        }
    }

    /// Anisotropic peak `(mu_lon, mu_lat)` for longitudinal traction/braking vs
    /// lateral cornering. Rally gravel & studded snow tyres bite slightly harder
    /// longitudinally than in pure sideways sliding.
    #[inline]
    pub fn friction_lon_lat(&self) -> (f32, f32) {
        match self {
            SurfaceType::Asphalt => (1.30, 1.26),
            SurfaceType::Gravel => (0.89, 0.84),
            SurfaceType::SnowIce => (0.38, 0.34),
        }
    }

    /// Ambient road temperature (°C) used for tyre carcass cooling.
    #[inline]
    pub fn ambient_temp_c(&self) -> f32 {
        match self {
            SurfaceType::Asphalt => 26.0,
            SurfaceType::Gravel => 18.0,
            SurfaceType::SnowIce => -2.0,
        }
    }

    /// Slip ratio at which the longitudinal force peaks.
    pub fn peak_slip_ratio(&self) -> f32 {
        match self {
            SurfaceType::Asphalt => 0.115,
            SurfaceType::Gravel => 0.26,
            SurfaceType::SnowIce => 0.34,
        }
    }

    /// tan(slip angle) at which the lateral force peaks. Loose surfaces reach
    /// their peak much later, which is why gravel and snow slide progressively
    /// instead of snapping away.
    pub fn peak_tan_slip_angle(&self) -> f32 {
        match self {
            SurfaceType::Asphalt => 0.150,
            SurfaceType::Gravel => 0.34,
            SurfaceType::SnowIce => 0.44,
        }
    }

    /// Rolling resistance coefficient.
    pub fn rolling_resistance(&self) -> f32 {
        match self {
            SurfaceType::Asphalt => 0.014,
            SurfaceType::Gravel => 0.045,
            SurfaceType::SnowIce => 0.030,
        }
    }

    /// Force retained deep into the slide, as a fraction of peak. Loose gravel
    /// bulldozes and keeps almost all of it; tarmac loses about a third.
    pub fn tire_curve(&self) -> TireCurve {
        static CURVES: OnceLock<[TireCurve; 3]> = OnceLock::new();
        CURVES.get_or_init(|| {
            [
                TireCurve::new(0.80, 0.40), // asphalt: clear peak, but recoverable past it
                TireCurve::new(0.94, 0.35), // gravel: broad plateau, easy to hold
                TireCurve::new(0.90, 0.35), // snow / ice
            ]
        })[self.index()]
    }

    /// Primary sRGB colour for rendering the road segment. Returned as plain
    /// components so the core stays free of any renderer's colour type.
    pub fn color(&self) -> [f32; 3] {
        match self {
            SurfaceType::Asphalt => [0.16, 0.16, 0.18],
            SurfaceType::Gravel => [0.50, 0.38, 0.24],
            SurfaceType::SnowIce => [0.85, 0.92, 0.98],
        }
    }

    /// Descriptive surface label.
    pub fn label(&self) -> &'static str {
        match self {
            SurfaceType::Asphalt => "Asphalt (Dry Tarmac)",
            SurfaceType::Gravel => "Gravel (Loose Dirt)",
            SurfaceType::SnowIce => "Snow / Ice (Low Grip)",
        }
    }
}

// ---------------------------------------------------------------------------
// Wheel
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct Wheel {
    // --- fixed setup ---
    pub local_mount: Vec3,
    pub radius: f32,
    /// Strut length from the mount to the wheel centre at full droop.
    pub rest_length: f32,
    /// Usable suspension travel (equals `rest_length` here).
    pub travel: f32,
    pub spring: f32,
    pub bump_damping: f32,
    pub rebound_damping: f32,
    /// Rotational inertia of wheel + brake + hub (kg m^2).
    pub inertia: f32,
    pub is_front: bool,
    /// True when the wheel sits on the +X side, which in this coordinate
    /// system (X = up cross forward) is the left-hand side of the car.
    pub is_left: bool,

    // --- runtime state ---
    pub compression: f32,
    /// Real wheel angular velocity (rad/s). Positive = rolling forwards.
    pub spin: f32,
    /// Accumulated angle for the visual mesh (rad, wrapped).
    pub angular_rotation: f32,
    /// Road-wheel steer angle about the chassis up axis (rad).
    pub steer: f32,
    pub load: f32,
    pub grounded: bool,
    /// Longitudinal / lateral carcass deflection (m).
    pub defl_lon: f32,
    pub defl_lat: f32,
    pub slip_ratio: f32,
    pub slip_angle: f32,
    pub force_lon: f32,
    pub force_lat: f32,
    /// Dynamic suspension camber angle (rad, negative = top tilted inward).
    pub camber: f32,
    /// Tyre carcass temperature (°C).
    pub temp_c: f32,
    /// True when the contact patch is riding an apex rumble curb.
    pub on_curb: bool,
}

impl Wheel {
    pub fn new(local_mount: Vec3, is_front: bool) -> Self {
        // Matched to the 54/46 front-biased rally weight distribution (~1.65 Hz ride freq)
        let (spring, bump, rebound) = if is_front {
            (32_500.0, 3_600.0, 5_100.0)
        } else {
            (30_000.0, 3_300.0, 4_750.0)
        };
        let static_camber = if is_front { -0.032 } else { -0.021 };
        Self {
            local_mount,
            radius: 0.33,
            rest_length: 0.44,
            travel: 0.44,
            spring,
            bump_damping: bump,
            rebound_damping: rebound,
            inertia: 1.4,
            is_front,
            is_left: local_mount.x > 0.0,
            compression: 0.0,
            spin: 0.0,
            angular_rotation: 0.0,
            steer: 0.0,
            load: 0.0,
            grounded: false,
            defl_lon: 0.0,
            defl_lat: 0.0,
            slip_ratio: 0.0,
            slip_angle: 0.0,
            force_lon: 0.0,
            force_lat: 0.0,
            camber: static_camber,
            temp_c: 65.0,
            on_curb: false,
        }
    }

    fn reset_state(&mut self) {
        self.compression = 0.0;
        self.spin = 0.0;
        self.angular_rotation = 0.0;
        self.steer = 0.0;
        self.load = 0.0;
        self.grounded = false;
        self.defl_lon = 0.0;
        self.defl_lat = 0.0;
        self.slip_ratio = 0.0;
        self.slip_angle = 0.0;
        self.force_lon = 0.0;
        self.force_lat = 0.0;
        self.camber = if self.is_front { -0.032 } else { -0.021 };
        self.temp_c = 65.0;
        self.on_curb = false;
    }
}

/// Vehicle physical configuration preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VehiclePreset {
    /// Full-scale 1,250 kg 4WD turbocharged WRC / Rallycross car.
    #[default]
    RallycrossFullScale,
    /// 1:8 Traxxas Summit (56076-4) monster-trail RC car fitted with dual LiPo
    /// packs + Jetson TX2 dev board + CSI camera + 6-DOF IMU payload (~6.6 kg).
    TraxxasSummit,
}

impl VehiclePreset {
    pub fn label(&self) -> &'static str {
        match self {
            VehiclePreset::RallycrossFullScale => "1:1 WRC Rallycross 2.0T",
            VehiclePreset::TraxxasSummit => "1:8 Traxxas Summit (Jetson TX2)",
        }
    }

    pub fn toggle(&self) -> Self {
        match self {
            VehiclePreset::RallycrossFullScale => VehiclePreset::TraxxasSummit,
            VehiclePreset::TraxxasSummit => VehiclePreset::RallycrossFullScale,
        }
    }

    /// Recommended proportional circuit scale (`1.0` for full-size 1:1 WRC rallycross,
    /// `0.15` ~ 1:7 / 1:8 RC rallycross track for the Traxxas Summit: 2.7 m wide, ~157 m lap).
    pub fn track_scale(&self) -> f32 {
        match self {
            VehiclePreset::RallycrossFullScale => 1.0,
            VehiclePreset::TraxxasSummit => 0.15,
        }
    }
}

// ---------------------------------------------------------------------------
// Powertrain
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Powertrain {
    /// True for electric brushless/VESC RC drivetrains (instant stall torque,
    /// back-EMF falloff, no turbo boost or ICE clutch slip).
    pub is_electric: bool,
    /// Number of forward gears (6 for Rallycross, 2 for Traxxas Summit LO/HI).
    pub num_gears: i32,
    /// Traxxas Summit remote T-Lock axle differential lockers (open vs locked).
    pub t_lock: bool,
    /// Traxxas Summit 2-speed crawler low-range lock (`true` = LO 70.18:1, `false` = HI 25.34:1).
    pub lock_low_gear: bool,
    /// -1 = reverse, 0 = neutral, 1..=top = forward.
    pub gear: i32,
    pub rpm: f32,
    /// Live turbocharger manifold boost pressure (bar, 0.0..max_boost_bar).
    pub boost_bar: f32,
    pub max_boost_bar: f32,
    pub shift_timer: f32,
    /// How long the driver has been asking for the opposite direction while
    /// stationary. Reverse only engages after this passes `REVERSE_DWELL`, so
    /// braking to a standstill doesn't fire you backwards.
    pub direction_dwell: f32,
    pub idle_rpm: f32,
    pub redline_rpm: f32,
    /// Peak boosted torque (N m) for ICE, or peak stall/base torque (N m) for electric.
    pub peak_torque: f32,
    pub peak_torque_rpm: f32,
    pub final_drive: f32,
    /// index 0 = reverse magnitude, 1..=num_gears = forward gears.
    pub gear_ratios: [f32; 7],
    pub efficiency: f32,
    /// Centre differential torque split to the front axle.
    pub front_bias: f32,
    /// Viscous + mechanical 1.5-way plated LSD inside each axle.
    pub lsd_axle: f32,
    pub lsd_axle_max: f32,
    pub lsd_preload: f32,
    pub lsd_power_ramp: f32,
    pub lsd_coast_ramp: f32,
    /// Viscous coupling across the centre differential.
    pub lsd_centre: f32,
    pub lsd_centre_max: f32,
}

impl Default for Powertrain {
    fn default() -> Self {
        Self {
            is_electric: false,
            num_gears: 6,
            t_lock: false,
            lock_low_gear: false,
            gear: 1,
            rpm: 950.0,
            boost_bar: 0.0,
            max_boost_bar: 1.45,
            shift_timer: 0.0,
            direction_dwell: 0.0,
            idle_rpm: 950.0,
            redline_rpm: 7200.0,
            peak_torque: 380.0,
            peak_torque_rpm: 4600.0,
            final_drive: 5.2,
            gear_ratios: [3.40, 3.20, 2.15, 1.62, 1.28, 1.05, 0.85],
            efficiency: 0.90,
            front_bias: 0.40,
            lsd_axle: 45.0,
            lsd_axle_max: 950.0,
            lsd_preload: 65.0,
            lsd_power_ramp: 0.42,
            lsd_coast_ramp: 0.20,
            lsd_centre: 32.0,
            lsd_centre_max: 720.0,
        }
    }
}

impl Powertrain {
    /// 1:8 Traxxas Summit (56076-4) brushless VESC electric drivetrain (6S/2200kV class):
    /// - Exact stock 2-speed transmission overall ratios: LO = 70.18:1, HI = 25.34:1
    /// - Locked centre transfer case + silicone-damped open diffs / remote T-Lock axle lockers
    /// - High-output brushless stall torque (`0.72 N·m`, ~16 N·m axle torque) that effortlessly
    ///   breaks all 4 Canyon AT tires loose into donuts on dry asphalt and hits ~65 km/h in HI
    pub fn traxxas_summit() -> Self {
        Self {
            is_electric: true,
            num_gears: 2,
            t_lock: false,
            lock_low_gear: false,
            gear: 2, // Default to HI (25.34:1) for bashing/rally; press [G] for LO crawler
            rpm: 0.0,
            boost_bar: 0.0,
            max_boost_bar: 0.0,
            shift_timer: 0.0,
            direction_dwell: 0.0,
            idle_rpm: 0.0,
            redline_rpm: 53_500.0,
            peak_torque: 0.72,
            peak_torque_rpm: 18_000.0,
            final_drive: 1.0,
            // [Reverse (HI), Gear 1 = LO 70.18:1, Gear 2 = HI 25.34:1, ...]
            gear_ratios: [25.34, 70.18, 25.34, 0.0, 0.0, 0.0, 0.0],
            efficiency: 0.88,
            front_bias: 0.42,
            // Heavy Traxxas silicone diff fluid when T-Lock is OPEN (still lets outer wheels
            // differentiate cleanly, yet drives hard enough to rip donuts on full throttle)
            lsd_axle: 0.65,
            lsd_axle_max: 2.2,
            lsd_preload: 0.30,
            lsd_power_ramp: 0.18,
            lsd_coast_ramp: 0.08,
            // Rigid locked centre transfer case
            lsd_centre: 14.0,
            lsd_centre_max: 42.0,
        }
    }

    pub fn top_gear(&self) -> i32 {
        self.num_gears.clamp(1, (self.gear_ratios.len() - 1) as i32)
    }

    /// Signed overall ratio from the engine/motor to the wheels.
    pub fn total_ratio(&self) -> f32 {
        match self.gear {
            -1 => -self.gear_ratios[0] * self.final_drive,
            g if g >= 1 && g <= self.top_gear() => self.gear_ratios[g as usize] * self.final_drive,
            _ => 0.0,
        }
    }

    /// Torque curve at the crank/motor shaft:
    /// - Electric (`is_electric`): full peak torque from 0 rpm up to base speed, then
    ///   smooth back-EMF rolloff to `redline_rpm`.
    /// - Turbo ICE: off-boost NA arch rising to full `peak_torque` under manifold boost.
    pub fn engine_torque(&self, rpm: f32) -> f32 {
        if self.is_electric {
            let base_rpm = self.redline_rpm * 0.36;
            if rpm <= base_rpm {
                return self.peak_torque;
            }
            let frac = ((self.redline_rpm - rpm) / (self.redline_rpm - base_rpm).max(1.0))
                .clamp(0.0, 1.0);
            return (self.peak_torque * frac).max(0.0);
        }

        let span = if rpm < self.peak_torque_rpm {
            (self.peak_torque_rpm - self.idle_rpm).max(1.0)
        } else {
            (self.redline_rpm - self.peak_torque_rpm).max(1.0)
        };
        let x = (rpm - self.peak_torque_rpm) / span;
        let shape = 1.0 - 0.40 * x * x;
        let limiter = ((self.redline_rpm + 250.0 - rpm) / 250.0).clamp(0.0, 1.0);
        let boost_frac = (self.boost_bar / self.max_boost_bar.max(0.1)).clamp(0.0, 1.1);
        let boost_mul = 0.68 + 0.32 * boost_frac;
        (self.peak_torque * shape * boost_mul * limiter).max(0.0)
    }

    /// Pumping / friction drag (ICE) or brushless cogging + light ESC coasting drag (electric).
    fn engine_drag(&self, rpm: f32, throttle: f32) -> f32 {
        if self.is_electric {
            let speed_frac = (rpm / self.redline_rpm.max(1.0)).clamp(0.0, 1.0);
            (0.014 + 0.042 * speed_frac) * (1.0 - throttle).clamp(0.0, 1.0)
        } else {
            (14.0 + 0.0075 * rpm) * (1.0 - throttle).clamp(0.0, 1.0)
        }
    }

    pub fn gear_label(&self) -> String {
        if self.is_electric {
            return match self.gear {
                -1 => "R".to_string(),
                0 => "N".to_string(),
                1 => "LO".to_string(),
                _ => "HI".to_string(),
            };
        }
        match self.gear {
            -1 => "R".to_string(),
            0 => "N".to_string(),
            g => g.to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Vehicle
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Vehicle {
    pub preset: VehiclePreset,
    pub mass: f32,
    /// Principal moments of inertia: (pitch about X, yaw about Y, roll about Z).
    pub inertia: Vec3,
    pub velocity: Vec3,
    /// World-frame angular velocity (rad/s).
    pub angular_velocity: Vec3,
    /// World-frame linear acceleration from the last solver step (IMU source).
    pub linear_accel: Vec3,

    /// Driver-facing reference steer angle. Positive = steering left.
    pub steering_angle: f32,
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,

    pub wheels: [Wheel; 4],
    pub powertrain: Powertrain,

    /// Total brake torque at maximum pedal (N m across all four wheels).
    pub brake_torque: f32,
    pub brake_bias: f32,
    pub handbrake_torque: f32,

    pub arb_front: f32,
    pub arb_rear: f32,
    /// Kinematic roll-center height as a fraction of CG height (`0.0` = ground plane,
    /// `0.5` = halfway up to CG). Shortens sprung-body roll moment arm while transferring
    /// the balancing geometric load directly through the suspension links.
    pub roll_center_height: f32,
    /// User-tunable tyre compound grip multiplier (`1.0` = stock preset compound).
    pub tire_grip_mul: f32,

    /// Cd * A (m^2).
    pub drag_area: f32,
    /// Cl * A (m^2) for downforce.
    pub lift_area: f32,
    pub aero_balance: f32,

    pub wheelbase: f32,
    pub track_width: f32,

    // --- Scale-dependent tyre, damper, chassis & steering rack parameters ---
    pub relax_lon: f32,
    pub relax_lat: f32,
    pub relax_floor: f32,
    pub damper_knee: f32,
    /// Half-extents `(half_w, floor_depth_below_cg, half_l)` for chassis/bumper terrain contact.
    pub chassis_half_extents: Vec3,
    pub max_steer_lock: f32,
    pub steer_rate: f32,
    pub steer_return_rate: f32,
    pub steer_speed_ref: f32,

    /// Left-over frame time for the fixed-step integrator.
    pub accumulator: f32,
}

impl Default for Vehicle {
    fn default() -> Self {
        Self::rally_default()
    }
}

impl Vehicle {
    pub fn for_preset(preset: VehiclePreset) -> Self {
        match preset {
            VehiclePreset::RallycrossFullScale => Self::rally_default(),
            VehiclePreset::TraxxasSummit => Self::traxxas_summit(),
        }
    }

    pub fn rally_default() -> Self {
        // Mount points. +X is the left side (X = up x forward in this frame).
        // Authentic front-engined 4WD rallycross balance: 53.6% front / 46.4% rear
        // (wheelbase still 2.76 m) for crisp turn-in, trail-braking rotation, and
        // realistic jump attitude.
        let wheels = [
            Wheel::new(Vec3::new(1.00, 0.18, 1.28), true),   // 0: front-left
            Wheel::new(Vec3::new(-1.00, 0.18, 1.28), true),  // 1: front-right
            Wheel::new(Vec3::new(1.00, 0.18, -1.48), false), // 2: rear-left
            Wheel::new(Vec3::new(-1.00, 0.18, -1.48), false), // 3: rear-right
        ];

        let mass = 1250.0;
        // Box approximation, with the yaw term scaled up because a real car
        // carries a lot of its mass at the ends.
        let (w, h, l) = (1.85_f32, 1.25_f32, 4.30_f32);
        let inertia = Vec3::new(
            (mass / 12.0) * (h * h + l * l),       // pitch (about X)
            (mass / 12.0) * (w * w + l * l) * 1.27, // yaw   (about Y)
            (mass / 12.0) * (w * w + h * h),       // roll  (about Z)
        );

        Self {
            preset: VehiclePreset::RallycrossFullScale,
            mass,
            inertia,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            linear_accel: Vec3::ZERO,
            steering_angle: 0.0,
            throttle: 0.0,
            brake: 0.0,
            handbrake: false,
            wheels,
            powertrain: Powertrain::default(),
            brake_torque: 7_200.0,
            brake_bias: 0.62,
            handbrake_torque: 4_800.0,
            arb_front: 12_500.0,
            arb_rear: 15_500.0,
            roll_center_height: 0.0,
            tire_grip_mul: 1.0,
            drag_area: 0.90,
            lift_area: 0.72,
            aero_balance: 0.43,
            wheelbase: 2.76,
            track_width: 2.00,
            relax_lon: RELAX_LON,
            relax_lat: RELAX_LAT,
            relax_floor: RELAX_FLOOR,
            damper_knee: 0.28,
            chassis_half_extents: Vec3::new(0.92, 0.28, 2.05),
            max_steer_lock: MAX_STEER_LOCK,
            steer_rate: STEER_RATE,
            steer_return_rate: STEER_RETURN_RATE,
            steer_speed_ref: 26.0,
            accumulator: 0.0,
        }
    }

    /// 1:8 Traxxas Summit (Model 56076-4) monster-trail RC car carrying dual LiPo
    /// batteries + Jetson TX2 dev board + CSI camera + 6-DOF IMU payload (~6.6 kg).
    ///
    /// Verified real-world dimensions & drivetrain:
    /// - Wheelbase: `0.377 m` (377 mm)
    /// - Overall width: `0.471 m` (471 mm) over `3.8"` (96.5 mm) wide Canyon AT tires ->
    ///   true tire-centre track width `0.374 m` (`half_t = 0.187 m`)
    /// - 7.1" x 3.8" Canyon AT soft off-road tires (`radius = 0.090 m`)
    /// - Long-travel inboard GTR rocker suspension (`112 mm` travel, plush zero-ARB damping)
    /// - High-output brushless VESC drivetrain (~65 km/h HI), 2-speed `LO (70.18:1)` / `HI (25.34:1)`
    /// - Locked centre transfer case + silicone open diffs / remote T-Lock axle lockers
    /// - Dual 2075 waterproof steering servos (`6.2 rad/s` rack slew)
    pub fn traxxas_summit() -> Self {
        let make_summit_wheel = |local_mount: Vec3, is_front: bool| -> Wheel {
            // Plush long-travel Traxxas GTR inboard pushrod suspension (~112 mm travel):
            // firmer rear springs tame brushless launch squat while plush zero-ARB roll
            // stiffness lets the tall chassis heel dramatically onto two wheels on dry tarmac!
            let (spring, bump, rebound) = if is_front {
                (350.0, 19.0, 27.0)
            } else {
                (540.0, 27.0, 38.0)
            };
            let static_camber = if is_front { -0.022 } else { -0.014 };
            Wheel {
                local_mount,
                radius: 0.090,
                rest_length: 0.118,
                travel: 0.112,
                spring,
                bump_damping: bump,
                rebound_damping: rebound,
                // 0.0022 wheel/tire + ~0.0058 reflected brushless rotor & gearbox inertia
                inertia: 0.0080,
                is_front,
                is_left: local_mount.x > 0.0,
                compression: 0.0,
                spin: 0.0,
                angular_rotation: 0.0,
                steer: 0.0,
                load: 0.0,
                grounded: false,
                defl_lon: 0.0,
                defl_lat: 0.0,
                slip_ratio: 0.0,
                slip_angle: 0.0,
                force_lon: 0.0,
                force_lat: 0.0,
                camber: static_camber,
                temp_c: 45.0,
                on_curb: false,
            }
        };

        // 54.5% front / 45.5% rear (dual servos + front bulkhead + slightly forward TX2 mount)
        // with true 374 mm tire-centre track (`half_t = 0.187 m`, 471 mm outer width over 3.8" tires):
        // launches straight to ~65 km/h without flipping, rips open-diff donuts on command, and
        // heels heavily onto two wheels right to the edge of rolling over on dry asphalt!
        let half_t = 0.187;
        let wheels = [
            make_summit_wheel(Vec3::new(half_t, 0.036, 0.171), true),   // FL
            make_summit_wheel(Vec3::new(-half_t, 0.036, 0.171), true),  // FR
            make_summit_wheel(Vec3::new(half_t, 0.036, -0.206), false), // RL
            make_summit_wheel(Vec3::new(-half_t, 0.036, -0.206), false), // RR
        ];

        // 4.98 kg dry + ~0.85 kg dual LiPo + ~0.77 kg Jetson TX2/carrier/CSI/IMU rig
        let mass = 6.6;
        let (w, h, l) = (0.471_f32, 0.300_f32, 0.563_f32);
        let inertia = Vec3::new(
            (mass / 12.0) * (h * h + l * l) * 1.10, // pitch (about X)
            (mass / 12.0) * (w * w + l * l) * 1.10, // yaw   (about Y)
            (mass / 12.0) * (w * w + h * h) * 1.10, // roll  (about Z)
        );

        Self {
            preset: VehiclePreset::TraxxasSummit,
            mass,
            inertia,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            linear_accel: Vec3::ZERO,
            steering_angle: 0.0,
            throttle: 0.0,
            brake: 0.0,
            handbrake: false,
            wheels,
            powertrain: Powertrain::traxxas_summit(),
            brake_torque: 26.0,
            brake_bias: 0.55,
            handbrake_torque: 14.0,
            // Stock Traxxas Summit has NO anti-roll bars — plush independent travel gives
            // dramatic lean and inside-wheel lift on dry asphalt!
            arb_front: 0.0,
            arb_rear: 0.0,
            roll_center_height: 0.0,
            tire_grip_mul: 1.0,
            drag_area: 0.092,
            lift_area: 0.010,
            aero_balance: 0.45,
            wheelbase: 0.377,
            track_width: 0.374,
            relax_lon: 0.065,
            relax_lat: 0.115,
            relax_floor: 0.25,
            damper_knee: 0.15,
            chassis_half_extents: Vec3::new(0.18, 0.055, 0.27),
            max_steer_lock: 0.62,
            steer_rate: 6.2,
            steer_return_rate: 7.5,
            steer_speed_ref: 22.0,
            accumulator: 0.0,
        }
    }
}

/// Live-tunable vehicle chassis, suspension, and drivetrain setup parameters
/// exposed by the interactive in-game Vehicle Setup Editor (`[V]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleSetup {
    /// Shift of vehicle CG height relative to stock preset (metres; positive = higher CG).
    pub cg_height_offset_m: f32,
    /// Static front weight distribution percentage (`35.0..=65.0`).
    pub weight_front_pct: f32,
    /// Kinematic roll-center height as a percentage of CG height (`0.0..=85.0`).
    pub roll_center_pct: f32,
    /// Ground clearance / suspension ride-height offset relative to stock (metres).
    pub ride_height_offset_m: f32,
    /// Suspension spring & proportional damper stiffness multiplier (`0.40..=2.20`).
    pub spring_scale: f32,
    /// Anti-roll bar stiffness multiplier (`0.0..=2.50`; on stock-zero Summit, maps to `0..125 N/m`).
    pub arb_scale: f32,
    /// Front/rear drivetrain torque split (`0.0` = pure RWD, `50.0` = 50/50 4WD, `100.0` = pure FWD).
    pub front_power_pct: f32,
    /// Motor / engine peak torque & power multiplier (`0.40..=1.80`).
    pub power_scale: f32,
    /// Tyre compound peak friction multiplier (`0.50..=1.50`).
    pub tire_grip_mul: f32,
    /// Front brake bias percentage (`30.0..=80.0`).
    pub brake_bias_pct: f32,
}

impl VehicleSetup {
    pub fn default_for(preset: VehiclePreset) -> Self {
        let base = Vehicle::for_preset(preset);
        let z_f = base.wheels[0].local_mount.z;
        let z_r = -base.wheels[2].local_mount.z;
        let weight_front_pct = (z_r / (z_f + z_r).max(1e-3)) * 100.0;
        Self {
            cg_height_offset_m: 0.0,
            weight_front_pct: weight_front_pct.round(),
            roll_center_pct: base.roll_center_height * 100.0,
            ride_height_offset_m: 0.0,
            spring_scale: 1.0,
            arb_scale: if base.arb_front > 0.0 { 1.0 } else { 0.0 },
            front_power_pct: (base.powertrain.front_bias * 100.0).round(),
            power_scale: 1.0,
            tire_grip_mul: base.tire_grip_mul,
            brake_bias_pct: (base.brake_bias * 100.0).round(),
        }
    }
}

impl Vehicle {
    /// Applies a [`VehicleSetup`] live onto this vehicle from its clean preset baseline
    /// while preserving velocity, rotation, gear, RPM, and wheel spin states.
    pub fn apply_setup(&mut self, setup: &VehicleSetup) {
        let base = Vehicle::for_preset(self.preset);
        let is_rc = self.preset == VehiclePreset::TraxxasSummit;

        // 1. CG height & F/R weight distribution (preserve exact wheelbase)
        let cg_lim = if is_rc { 0.045 } else { 0.25 };
        let cg_off = setup.cg_height_offset_m.clamp(-cg_lim, cg_lim);
        let wf = (setup.weight_front_pct / 100.0).clamp(0.35, 0.65);
        let z_f = base.wheelbase * (1.0 - wf);
        let z_r = -base.wheelbase * wf;

        // 2. Ground clearance / suspension ride height & spring/damper stiffness
        let ride_lim_lo = if is_rc { -0.036 } else { -0.14 };
        let ride_lim_hi = if is_rc { 0.050 } else { 0.20 };
        let ride_off = setup.ride_height_offset_m.clamp(ride_lim_lo, ride_lim_hi);
        let sp_scale = setup.spring_scale.clamp(0.40, 2.20);
        // Scale damping by sqrt(spring_scale) so critical damping ratio zeta stays realistic!
        let damp_scale = sp_scale.sqrt();

        for i in 0..4 {
            let bw = base.wheels[i];
            let w = &mut self.wheels[i];
            // Raising CG lowers the wheel mounts relative to the CG origin
            w.local_mount.y = bw.local_mount.y - cg_off;
            w.local_mount.z = if bw.is_front { z_f } else { z_r };
            let min_rest = if is_rc { 0.055 } else { 0.22 };
            w.rest_length = (bw.rest_length + ride_off).max(min_rest);
            w.travel = (bw.travel + ride_off * 0.85).max(min_rest * 0.85);
            w.spring = bw.spring * sp_scale;
            w.bump_damping = bw.bump_damping * damp_scale;
            w.rebound_damping = bw.rebound_damping * damp_scale;
        }

        // 3. Roll center & Anti-roll bars
        self.roll_center_height = (setup.roll_center_pct / 100.0).clamp(0.0, 0.85);
        let arb_s = setup.arb_scale.clamp(0.0, 2.50);
        if base.arb_front > 0.0 || base.arb_rear > 0.0 {
            self.arb_front = base.arb_front * arb_s;
            self.arb_rear = base.arb_rear * arb_s;
        } else {
            // Optional aftermarket sway-bar kit for the Traxxas Summit (`0..2.5` -> `0..125 N/m`)
            self.arb_front = 46.0 * arb_s;
            self.arb_rear = 54.0 * arb_s;
        }

        // 4. Power distribution (F/R split + proportional centre-diff decoupling for pure RWD/FWD)
        let fb = (setup.front_power_pct / 100.0).clamp(0.0, 1.0);
        self.powertrain.front_bias = fb;
        let awd_lock = (4.0 * fb * (1.0 - fb)).clamp(0.0, 1.0).powf(1.5);
        self.powertrain.lsd_centre = base.powertrain.lsd_centre * awd_lock;
        self.powertrain.lsd_centre_max = base.powertrain.lsd_centre_max * awd_lock;

        // 5. Peak power, tyre compound grip, and brake bias
        self.powertrain.peak_torque = base.powertrain.peak_torque * setup.power_scale.clamp(0.40, 1.80);
        self.tire_grip_mul = setup.tire_grip_mul.clamp(0.50, 1.50);
        self.brake_bias = (setup.brake_bias_pct / 100.0).clamp(0.30, 0.80);
    }

    /// Estimated static CG height above flat ground (m) for live setup readouts.
    pub fn static_cg_height_m(&self) -> f32 {
        let wf_load = self.static_axle_corner_load(true);
        let wr_load = self.static_axle_corner_load(false);
        let wf = &self.wheels[0];
        let wr = &self.wheels[2];
        let comp_f = (wf_load / wf.spring.max(1.0)).clamp(0.0, wf.travel);
        let comp_r = (wr_load / wr.spring.max(1.0)).clamp(0.0, wr.travel);
        let hf = wf.radius + (wf.rest_length - comp_f) - wf.local_mount.y;
        let hr = wr.radius + (wr.rest_length - comp_r) - wr.local_mount.y;
        0.5 * (hf + hr)
    }

    /// Estimated static chassis belly ground clearance (m) for live setup readouts.
    pub fn static_ground_clearance_m(&self) -> f32 {
        (self.static_cg_height_m() - self.chassis_half_extents.y).max(0.0)
    }
}

impl Vehicle {
    /// Recommended CG spawn height above road surface for this preset.
    #[inline]
    pub fn spawn_height(&self) -> f32 {
        match self.preset {
            VehiclePreset::RallycrossFullScale => 0.55,
            VehiclePreset::TraxxasSummit => 0.18,
        }
    }

    /// Onboard camera mount `(local_offset, downward_pitch_deg)` in chassis space.
    #[inline]
    pub fn camera_mount(&self) -> (Vec3, f32) {
        match self.preset {
            VehiclePreset::RallycrossFullScale => (Vec3::new(0.0, 1.06, 0.52), 6.0),
            // Jetson TX2 CSI camera mounted atop the Traxxas Summit ExoCage (~0.37 m above ground)
            VehiclePreset::TraxxasSummit => (Vec3::new(0.0, 0.21, 0.07), 5.0),
        }
    }

    /// Chase camera `(back_distance, height, look_up_offset)` scaled to the vehicle size.
    #[inline]
    pub fn chase_camera_offsets(&self) -> (f32, f32, f32) {
        match self.preset {
            VehiclePreset::RallycrossFullScale => (7.5, 2.8, 0.8),
            VehiclePreset::TraxxasSummit => (1.75, 0.72, 0.16),
        }
    }

    /// Visual mesh scale for the chassis `.glb` relative to the 1:1 rally car mesh.
    #[inline]
    pub fn chassis_visual_scale(&self) -> Vec3 {
        match self.preset {
            VehiclePreset::RallycrossFullScale => Vec3::ONE,
            // Wide chunky 1:8 monster-truck stance (0.47 m wide x 0.56 m long)
            VehiclePreset::TraxxasSummit => Vec3::new(0.255, 0.255, 0.145),
        }
    }

    /// Visual mesh scale for each wheel `.glb` relative to the 1:1 0.33 m rally wheel.
    #[inline]
    pub fn wheel_visual_scale(&self) -> Vec3 {
        match self.preset {
            VehiclePreset::RallycrossFullScale => Vec3::ONE,
            // Fat 7.1" x 3.8" Canyon AT tires (r = 0.090 m, wide tread)
            VehiclePreset::TraxxasSummit => Vec3::new(0.42, 0.273, 0.273),
        }
    }

    /// Speed-sensitive road-wheel steering angle limit for this vehicle.
    #[inline]
    pub fn max_steer_for_speed(&self, speed_mps: f32) -> f32 {
        self.max_steer_lock / (1.0 + (speed_mps / self.steer_speed_ref.max(1.0)).powf(1.5))
    }

    /// Static vertical load on one corner, used as the tyre load reference.
    #[inline]
    pub fn static_corner_load(&self) -> f32 {
        self.mass * GRAVITY * 0.25
    }

    /// Axle-specific static corner load accounting for front/rear CG offset.
    #[inline]
    pub fn static_axle_corner_load(&self, is_front: bool) -> f32 {
        let z_f = self.wheels[0].local_mount.z.abs();
        let z_r = self.wheels[2].local_mount.z.abs();
        let wb = (z_f + z_r).max(0.1);
        let front_frac = z_r / wb;
        let frac = if is_front { front_frac } else { 1.0 - front_frac };
        self.mass * GRAVITY * frac * 0.5
    }

    pub fn reset(&mut self) {
        self.velocity = Vec3::ZERO;
        self.angular_velocity = Vec3::ZERO;
        self.linear_accel = Vec3::ZERO;
        self.steering_angle = 0.0;
        self.throttle = 0.0;
        self.brake = 0.0;
        self.handbrake = false;
        self.accumulator = 0.0;
        self.powertrain.gear = if self.powertrain.is_electric {
            if self.powertrain.lock_low_gear { 1 } else { 2 }
        } else {
            1
        };
        self.powertrain.rpm = self.powertrain.idle_rpm;
        self.powertrain.boost_bar = 0.0;
        self.powertrain.shift_timer = 0.0;
        self.powertrain.direction_dwell = 0.0;
        for w in self.wheels.iter_mut() {
            w.reset_state();
        }
    }
}

/// 6-DOF Virtual IMU sensor mounted at the vehicle's Center of Gravity (CG).
#[derive(Debug, Default, Clone)]
pub struct ImuSensorData {
    /// Specific force vector in body frame (m/s^2): Ax (Lateral), Ay (Vertical), Az (Longitudinal)
    pub accel_body: Vec3,
    /// Angular velocity rates in body frame (rad/s): Gx (Pitch rate), Gy (Yaw rate), Gz (Roll rate)
    pub gyro_body: Vec3,
    /// Vehicle forward speed in km/h
    pub speed_kmh: f32,
    /// Lateral acceleration in Gs
    pub lateral_g: f32,
    /// Longitudinal acceleration in Gs
    pub longitudinal_g: f32,
    /// Current surface under vehicle
    pub current_surface: SurfaceType,
    /// Individual suspension compressions [FL, FR, RL, RR]
    pub suspension_compression: [f32; 4],
    /// Vertical tyre load per corner (N)
    pub wheel_load: [f32; 4],
    /// Tyre slip angle per corner (deg)
    pub slip_angle_deg: [f32; 4],
    /// Tyre slip ratio per corner
    pub slip_ratio: [f32; 4],
    /// Chassis side-slip angle at the CG (deg)
    pub body_slip_deg: f32,
    pub engine_rpm: f32,
    pub gear: String,
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,
    pub steering_deg: f32,
    pub boost_bar: f32,
    pub preset: VehiclePreset,
    pub t_lock: bool,
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

/// Ackermann geometry: the inner wheel of a turn runs at a larger angle so both
/// front tyres share a common turn centre instead of fighting each other.
fn apply_steering_geometry(car: &mut Vehicle) {
    let s = car.steering_angle;
    let (inner, outer) = if s.abs() > 1.0e-4 {
        let radius = car.wheelbase / s.abs().tan();
        let half_track = car.track_width * 0.5;
        (
            (car.wheelbase / (radius - half_track).max(0.35)).atan(),
            (car.wheelbase / (radius + half_track)).atan(),
        )
    } else {
        (0.0, 0.0)
    };

    let sign = s.signum();
    for w in car.wheels.iter_mut() {
        if !w.is_front {
            w.steer = 0.0;
            continue;
        }
        // Positive steer angle turns left, so the left wheel is the inner one.
        let magnitude = if w.is_left == (s > 0.0) { inner } else { outer };
        w.steer = sign * magnitude;
    }
}

/// Minimum time in gear after a shift, and how much of it is a torque cut.
/// Rallycross sequential dog-box shifts crisply (~110 ms cut).
const SHIFT_LOCKOUT: f32 = 0.24;
const SHIFT_CUT: f32 = 0.11;

/// Advances the gearbox, turbocharger spool, 1.5-way mechanical plated LSDs,
/// and WRC hydraulic handbrake centre-diff decoupler, returning per-wheel
/// drive and brake torques (N m).
fn powertrain_step(car: &mut Vehicle, v_fwd: f32, dt: f32) -> ([f32; 4], [f32; 4]) {
    let wheel_radius = car.wheels[0].radius;
    let pt = &mut car.powertrain;
    pt.shift_timer = (pt.shift_timer - dt).max(0.0);

    // Forward / reverse selection. In reverse the pedals swap roles, matching
    // the "S = brake, then reverse" control scheme. The dwell means you have to
    // keep asking once you're stopped, so a hard stop stays a hard stop.
    let reverse_dwell = if pt.is_electric { 0.25 } else { 0.40 };
    let wants_opposite = if pt.gear == -1 {
        car.throttle > 0.5 && v_fwd > -0.5
    } else {
        pt.gear >= 1 && car.brake > 0.5 && v_fwd < 0.5 && v_fwd > -2.0
    };
    pt.direction_dwell = if wants_opposite { pt.direction_dwell + dt } else { 0.0 };

    if pt.direction_dwell > reverse_dwell && pt.shift_timer <= 0.0 {
        pt.gear = if pt.gear == -1 {
            if pt.is_electric && !pt.lock_low_gear { 2 } else { 1 }
        } else {
            -1
        };
        pt.shift_timer = if pt.is_electric { 0.12 } else { SHIFT_LOCKOUT };
        pt.direction_dwell = 0.0;
    }

    // Traxxas Summit 2-speed Hi/Lo live switch while driving forwards
    if pt.is_electric && pt.gear >= 1 {
        pt.gear = if pt.lock_low_gear { 1 } else { 2 };
    }

    let (throttle, brake) = if pt.gear == -1 {
        (car.brake, car.throttle)
    } else {
        (car.throttle, car.brake)
    };

    let total_ratio = pt.total_ratio();
    // When the WRC hydraulic handbrake decouples the centre diff, engine RPM
    // couples to the front driven axle instead of bogging against locked rears!
    let mean_spin = if car.handbrake {
        0.5 * (car.wheels[0].spin + car.wheels[1].spin)
    } else {
        0.25 * (car.wheels[0].spin + car.wheels[1].spin + car.wheels[2].spin + car.wheels[3].spin)
    };
    let shaft_rpm = mean_spin * total_ratio * 60.0 / (2.0 * PI);

    let clutch = if pt.is_electric {
        // Direct-drive brushless RC motor: no ICE clutch or turbo boost; motor RPM
        // follows shaft speed directly with fast electrical response.
        let target_rpm = shaft_rpm.abs().clamp(0.0, pt.redline_rpm + 500.0);
        pt.rpm += (target_rpm - pt.rpm) * (1.0 - (-dt * 45.0).exp());
        pt.boost_bar = 0.0;
        if pt.gear == 0 { 0.0 } else { 1.0 }
    } else {
        // Auto clutch: fully locked once the driveline is spinning above idle,
        // slipping (and holding the engine up at a launch speed) below that.
        let lock = (shaft_rpm.abs() / (pt.idle_rpm * 1.45)).clamp(0.0, 1.0);
        let launch_rpm = pt.idle_rpm + throttle * (pt.peak_torque_rpm * 0.85 - pt.idle_rpm);
        let target_rpm = (lock * shaft_rpm.abs() + (1.0 - lock) * launch_rpm)
            .clamp(pt.idle_rpm, pt.redline_rpm + 300.0);
        pt.rpm += (target_rpm - pt.rpm) * (1.0 - (-dt * 26.0).exp());

        // Turbocharger spool & rally Anti-Lag System (ALS):
        // Exhaust energy builds boost above ~2,100 rpm under throttle; on lift-off
        // above 3,800 rpm, rally ALS keeps ~0.35 bar ready so corner exits surge crisply.
        let rpm_spool = ((pt.rpm - 1900.0) / 2800.0).clamp(0.0, 1.0);
        let als_floor = if pt.rpm > 3800.0 { 0.24 * pt.max_boost_bar } else { 0.0 };
        let target_boost = (rpm_spool * throttle.powf(0.85) * pt.max_boost_bar).max(als_floor);
        let boost_rate = if target_boost > pt.boost_bar { 5.2 } else { 7.8 };
        pt.boost_bar += (target_boost - pt.boost_bar) * (1.0 - (-dt * boost_rate).exp());
        pt.boost_bar = pt.boost_bar.clamp(0.0, pt.max_boost_bar);

        // Sequential rally gearbox: shift decisions run off *road* speed with real
        // downshift over-rev protection (never money-shifting into a lower gear that
        // would exceed 78% redline, even during deep sideways slides).
        let road_rpm = (v_fwd.abs() / wheel_radius) * total_ratio.abs() * 60.0 / (2.0 * PI);
        if pt.shift_timer <= 0.0 && pt.gear >= 1 {
            if road_rpm > pt.redline_rpm * 0.93 && pt.gear < pt.top_gear() && throttle > 0.15 {
                pt.gear += 1;
                pt.shift_timer = SHIFT_LOCKOUT;
            } else if road_rpm < 3300.0 && pt.gear > 1 {
                let lower_ratio = pt.gear_ratios[(pt.gear - 1) as usize] * pt.final_drive;
                let lower_rpm = (v_fwd.abs() / wheel_radius) * lower_ratio * 60.0 / (2.0 * PI);
                let wheel_lower_rpm = mean_spin.abs() * lower_ratio * 60.0 / (2.0 * PI);
                if lower_rpm < pt.redline_rpm * 0.78 && wheel_lower_rpm < pt.redline_rpm * 0.88 {
                    pt.gear -= 1;
                    pt.shift_timer = SHIFT_LOCKOUT;
                    // Rev-match throttle blip on downshift
                    pt.rpm = (pt.rpm + 650.0).min(pt.redline_rpm * 0.88);
                }
            }
        }

        // Torque is cut only for the first part of the lockout; the rest is just a
        // minimum time in gear.
        if pt.gear == 0 || pt.shift_timer > SHIFT_LOCKOUT - SHIFT_CUT {
            0.0
        } else {
            lock.max(throttle.sqrt())
        }
    };

    let drag_torque = if pt.is_electric {
        // Electric motor cogging / ESC drag brake always opposes actual wheel spin
        // (zero at standstill so a parked electric vehicle never creeps backwards!).
        pt.engine_drag(pt.rpm, throttle) * (mean_spin * 2.5).tanh() * total_ratio.signum()
    } else {
        pt.engine_drag(pt.rpm, throttle)
    };
    let crank_torque = pt.engine_torque(pt.rpm) * throttle - drag_torque;
    let axle_torque = crank_torque * pt.total_ratio() * pt.efficiency * clutch;

    // Centre differential split + WRC hydraulic handbrake centre-diff decoupler!
    // Pulling the handbrake disconnects rear drive & centre lock so the rear axle
    // snaps loose cleanly while the fronts remain driven through the hairpin.
    let mut drive = [0.0_f32; 4];
    let (front_axle_t, rear_axle_t) = if car.handbrake {
        (axle_torque * 0.65, 0.0)
    } else {
        (axle_torque * pt.front_bias, axle_torque * (1.0 - pt.front_bias))
    };
    drive[0] = front_axle_t * 0.5;
    drive[1] = drive[0];
    drive[2] = rear_axle_t * 0.5;
    drive[3] = drive[2];

    // 1.5-way plated mechanical + viscous LSDs inside each axle — OR Traxxas Summit
    // remote T-Lock full-lock differentials when `pt.t_lock` is engaged!
    let (lsd_k, lsd_max, lsd_pre) = if pt.is_electric && pt.t_lock {
        (16.0, 26.0, 2.5)
    } else {
        (pt.lsd_axle, pt.lsd_axle_max, pt.lsd_preload)
    };
    let wheel_i = car.wheels[0].inertia;
    let front_ramp = if front_axle_t >= 0.0 { pt.lsd_power_ramp } else { pt.lsd_coast_ramp };
    let front_cap = (lsd_pre + front_ramp * front_axle_t.abs()).min(lsd_max);
    let front_dw = car.wheels[1].spin - car.wheels[0].spin;
    let mut front_lock =
        (front_dw * lsd_k + (front_dw * 3.0).tanh() * lsd_pre).clamp(-front_cap, front_cap);
    if pt.is_electric {
        // Deadbeat stability bound for lightweight RC wheel inertia (`2 * T * dt / I <= 0.85 * |dw|`)
        let max_db = 0.42 * wheel_i * front_dw.abs() / dt;
        front_lock = front_lock.clamp(-max_db, max_db);
    }
    drive[0] += front_lock;
    drive[1] -= front_lock;

    if !car.handbrake {
        let rear_ramp = if rear_axle_t >= 0.0 { pt.lsd_power_ramp } else { pt.lsd_coast_ramp };
        let rear_cap = (lsd_pre + rear_ramp * rear_axle_t.abs()).min(lsd_max);
        let rear_dw = car.wheels[3].spin - car.wheels[2].spin;
        let mut rear_lock =
            (rear_dw * lsd_k + (rear_dw * 3.0).tanh() * lsd_pre).clamp(-rear_cap, rear_cap);
        if pt.is_electric {
            let max_db = 0.42 * wheel_i * rear_dw.abs() / dt;
            rear_lock = rear_lock.clamp(-max_db, max_db);
        }
        drive[2] += rear_lock;
        drive[3] -= rear_lock;

        let front_avg = 0.5 * (car.wheels[0].spin + car.wheels[1].spin);
        let rear_avg = 0.5 * (car.wheels[2].spin + car.wheels[3].spin);
        let centre_dw = rear_avg - front_avg;
        let mut centre_lock =
            (centre_dw * pt.lsd_centre).clamp(-pt.lsd_centre_max, pt.lsd_centre_max);
        if pt.is_electric {
            // `drive += ±0.5 * centre_lock` -> Δ(centre_dw) = (centre_lock / I) * dt
            let max_db = 0.85 * wheel_i * centre_dw.abs() / dt;
            centre_lock = centre_lock.clamp(-max_db, max_db);
        }
        drive[0] += centre_lock * 0.5;
        drive[1] += centre_lock * 0.5;
        drive[2] -= centre_lock * 0.5;
        drive[3] -= centre_lock * 0.5;
    }

    // Brakes: torque capacity per corner, applied later as a spin-arresting
    // friction torque so lockup emerges instead of being scripted.
    let total_brake = brake.clamp(0.0, 1.0) * car.brake_torque;
    let mut brakes = [
        total_brake * car.brake_bias * 0.5,
        total_brake * car.brake_bias * 0.5,
        total_brake * (1.0 - car.brake_bias) * 0.5,
        total_brake * (1.0 - car.brake_bias) * 0.5,
    ];
    if car.handbrake {
        brakes[2] += car.handbrake_torque * 0.5;
        brakes[3] += car.handbrake_torque * 0.5;
    }

    (drive, brakes)
}

/// Maximum road-wheel steer angle at parking speed (~34 deg).
pub const MAX_STEER_LOCK: f32 = 0.60;
/// Steering rack speed, rad/s of road-wheel angle.
pub const STEER_RATE: f32 = 2.6;
/// Faster return to centre than turn-in - that asymmetry is what makes catching
/// a slide feel natural on a keyboard.
pub const STEER_RETURN_RATE: f32 = 4.5;

/// Road-wheel angle available at a given speed (rad).
///
/// Full lock while manoeuvring, wound back as speed builds. A controller that
/// wants a specific road-wheel angle needs this to turn it into rack input.
pub fn max_steer_angle(speed_mps: f32) -> f32 {
    MAX_STEER_LOCK / (1.0 + (speed_mps / 26.0).powf(1.5))
}

/// Drives the steering rack from a normalised input in `[-1, 1]`, positive left.
///
/// Speed-sensitive lock (full lock while manoeuvring, wound back to a realistic
/// road-wheel angle as speed builds) plus the asymmetric slew rate. Every
/// controller goes through here - keyboard and policy alike - so an agent
/// inhabits exactly the vehicle a human does instead of writing the road-wheel
/// angle directly and getting dynamics no driver could produce.
pub fn apply_steer_input(car: &mut Vehicle, input: f32, dt: f32) {
    let base_max = car.max_steer_for_speed(car.velocity.length());
    // When actively countersteering into a rally slide (`input` opposing rear slip
    // angle), open additional steering lock up to `car.max_steer_lock` so high-speed
    // drifts can be caught cleanly without sacrificing straight-ahead precision.
    let rear_slip = 0.5 * (car.wheels[2].slip_angle + car.wheels[3].slip_angle);
    let max_steer = if input * rear_slip < -0.02 {
        (base_max + rear_slip.abs() * 0.75).min(car.max_steer_lock)
    } else {
        base_max
    };

    let target = input.clamp(-1.0, 1.0) * max_steer;
    let returning =
        target.abs() < car.steering_angle.abs() || target * car.steering_angle < 0.0;
    let rate = if returning { car.steer_return_rate } else { car.steer_rate };
    let delta = (target - car.steering_angle).clamp(-rate * dt, rate * dt);
    car.steering_angle = (car.steering_angle + delta).clamp(-max_steer, max_steer);
}

/// Two-stage digressive rally damper (Reiger / Ohlins / Traxxas GTR valving):
/// firm low-speed damping for crisp roll/pitch control, blowing off to `0.42x`
/// above `knee` m/s so curbs, gravel washboard and jump landings are absorbed
/// cleanly without pogo-sticking the chassis.
#[inline]
fn digressive_damper(vel: f32, c_bump: f32, c_rebound: f32, knee: f32) -> f32 {
    const HIGH_RATIO: f32 = 0.42;
    let c = if vel < 0.0 { c_bump } else { c_rebound };
    let av = vel.abs();
    let mag = if av <= knee {
        av * c
    } else {
        (knee + (av - knee) * HIGH_RATIO) * c
    };
    vel.signum() * mag
}

/// One fixed-step integration of the full vehicle. Pure data in / data out —
/// the world arrives as a `&Track` argument rather than a global, so this can be
/// exercised head-lessly by the tests below and stepped across many independent
/// circuits in parallel by a trainer.
pub fn step(car: &mut Vehicle, transform: &mut Transform, track: &Track, dt: f32) {
    if dt <= 0.0 {
        return;
    }

    let rot = transform.rotation;
    let inv_rot = rot.inverse();
    let pos = transform.translation;
    let up = rot * Vec3::Y;
    let forward = rot * Vec3::Z;
    let vel = car.velocity;
    let omega = car.angular_velocity;

    apply_steering_geometry(car);
    let v_fwd = vel.dot(forward);
    let (drive_torque, brake_torque) = powertrain_step(car, v_fwd, dt);

    let fz_ref_front = car.static_axle_corner_load(true);
    let fz_ref_rear = car.static_axle_corner_load(false);

    // -- Pass 1: true strut-axis suspension geometry (sampling the terrain directly
    //    beneath the tilted wheel contact patch, not vertically below the top mount!)
    //    so the anti-roll bars see both sides accurately on slopes, curbs & roll.
    let mut ground = [None; 4];
    for i in 0..4 {
        let w = car.wheels[i];
        let mount = transform.transform_point(w.local_mount);
        let prev_strut = (w.rest_length - w.compression + w.radius).clamp(w.radius, w.rest_length + w.radius);
        let probe = mount - up * prev_strut;
        let g = track.sample_ground(probe.x, probe.z);
        let p0 = Vec3::new(probe.x, g.height, probe.z);
        let cos_n = up.dot(g.normal).clamp(0.25, 1.0);
        // Exact 3D ray-plane intersection distance along the tilted strut axis.
        let gap = (mount - p0).dot(g.normal) / cos_n - w.radius;
        let compression = (w.rest_length - gap).clamp(0.0, w.travel);
        car.wheels[i].compression = compression;
        car.wheels[i].grounded = compression > 0.0;
        car.wheels[i].on_curb = compression > 0.0 && g.on_curb;
        ground[i] = Some((mount, g));
    }

    let arb_front = (car.wheels[0].compression - car.wheels[1].compression) * car.arb_front;
    let arb_rear = (car.wheels[2].compression - car.wheels[3].compression) * car.arb_rear;
    let rc_frac = car.roll_center_height.clamp(0.0, 0.85);
    let prev_lat_front = car.wheels[0].force_lat + car.wheels[1].force_lat;
    let prev_lat_rear = car.wheels[2].force_lat + car.wheels[3].force_lat;

    let mut total_force = Vec3::new(0.0, -GRAVITY * car.mass, 0.0);
    let mut total_torque = Vec3::ZERO;
    let speed = vel.length();

    // -- Pass 2: suspension loads, camber kinematics, and rally tyre/surface forces.
    for i in 0..4 {
        let mut w = car.wheels[i];
        let Some((mount, g)) = ground[i] else { continue };

        // Dynamic MacPherson/double-wishbone camber curve (negative = top inward)
        let static_camber = if w.is_front { -0.032_f32 } else { -0.021_f32 };
        let comp_frac = w.compression / w.travel.max(0.05);
        let bump_camber = -0.048 * (comp_frac - 0.23);
        w.camber = (static_camber + bump_camber).clamp(-0.14, 0.06);

        if !w.grounded {
            // Airborne: bleed carcass deflection, cool tyre gently, spin wheel free
            // against bearing drag only.
            let decay = (-dt * 20.0).exp();
            w.defl_lon *= decay;
            w.defl_lat *= decay;
            w.load = 0.0;
            w.force_lon = 0.0;
            w.force_lat = 0.0;
            w.slip_ratio = 0.0;
            w.slip_angle = 0.0;
            w.temp_c += (20.0 - w.temp_c) * (0.04 + 0.004 * speed) * dt;
            let spin_change = drive_torque[i] / w.inertia * dt - w.spin * 0.4 * dt;
            let mut spin = w.spin + spin_change;
            let dw = brake_torque[i] / w.inertia * dt;
            spin = if spin.abs() <= dw { 0.0 } else { spin - dw * spin.signum() };
            w.spin = spin.clamp(-420.0, 420.0);
            w.angular_rotation = (w.angular_rotation + w.spin * dt) % (2.0 * PI);
            car.wheels[i] = w;
            continue;
        }

        let n = g.normal;
        let contact = mount - up * (w.rest_length - w.compression + w.radius);
        let arm = contact - pos;
        let mount_arm = mount - pos;
        let v_mount = vel + omega.cross(mount_arm);

        // Damper velocity relative to the ground, including the rate at which
        // the terrain/curb/washboard itself rises under the wheel.
        let terrain_rise = g.slope.x * v_mount.x + g.slope.y * v_mount.z;
        let susp_vel = (v_mount - Vec3::Y * terrain_rise).dot(up);
        let damper_force =
            digressive_damper(susp_vel, w.bump_damping, w.rebound_damping, car.damper_knee);

        // Dimensionally-invariant progressive hydraulic bump-stop in top 18% of travel
        let bump_frac = ((w.compression / w.travel.max(0.05)) - 0.82).max(0.0);
        let bump_force = bump_frac * bump_frac * (w.spring * w.travel * 6.5);
        let mut fz_spring = w.compression * w.spring - damper_force + bump_force;

        fz_spring += match i {
            0 => arb_front,
            1 => -arb_front,
            2 => arb_rear,
            _ => -arb_rear,
        };
        let fz_spring = fz_spring.max(0.0);

        // Kinematic Roll Center: fraction `rc_frac` of lateral force transfers directly
        // through suspension links (geometric load transfer on tyre normal load `fz` while
        // shortening the sprung-body roll moment arm by `h_rc`, conserving total weight transfer).
        let h_contact = (-arm.dot(up)).max(0.02);
        let h_rc = rc_frac * h_contact;
        let fz_geo = if rc_frac > 1e-4 {
            let axle_lat = if w.is_front { prev_lat_front } else { prev_lat_rear };
            let geo_transfer = axle_lat * h_rc / car.track_width.max(0.1);
            // Positive `axle_lat` pushes left (+X) -> loads right outside wheel (-X), unloads left (+X)
            if w.is_left { -geo_transfer } else { geo_transfer }
        } else {
            0.0
        };
        let fz = (fz_spring + fz_geo).max(0.0);
        w.load = fz;

        // Contact-plane basis for this wheel (`left_c = n x fwd_c` points +X / left).
        let heading = Quat::from_axis_angle(up, w.steer) * forward;
        let fwd_c = (heading - n * heading.dot(n)).normalize_or_zero();
        let left_c = n.cross(fwd_c);

        let v_contact = vel + omega.cross(arm);
        let v_lon = v_contact.dot(fwd_c);
        let v_lat = v_contact.dot(left_c);

        // Road-relative inclination angle (rad, positive = top of tyre leaning toward +left_c).
        // Left wheels have negative camber leaning toward -left_c; right wheels toward +left_c.
        let chassis_lean_left = up.dot(left_c).clamp(-0.7, 0.7).asin();
        let camber_sign = if w.is_left { 1.0 } else { -1.0 };
        let incl_left = chassis_lean_left + camber_sign * w.camber;
        // Effective road-relative camber (negative = top tilted inward toward turn centre is good)
        let camber_grip = (1.0 - 0.14 * (incl_left * 2.2).powi(2)).clamp(0.85, 1.02);

        // Transient brush carcass model (Pacejka single-contact-point relaxation).
        // Tread elements transit the contact patch at the faster of wheel rim speed
        // `|omega * r|` and ground patch speed `hypot(v_lon, v_lat)`, which naturally
        // bounds wheelspin slip ratio in [-1, 1] and lets the carcass relax promptly
        // the moment the wheels match ground speed — with zero special-case hacks.
        let relax_lon = car.relax_lon;
        let relax_lat = car.relax_lat;
        let v_sx = w.spin * w.radius - v_lon;
        let v_sy = -v_lat;
        let v_patch = v_lon.hypot(v_lat);
        let v_tread = (w.spin * w.radius).abs().max(v_patch);
        let decay = v_tread + car.relax_floor;
        w.defl_lon = (w.defl_lon + v_sx * dt) / (1.0 + decay / relax_lon * dt);
        w.defl_lat = (w.defl_lat + v_sy * dt) / (1.0 + decay / relax_lat * dt);
        w.defl_lon = w.defl_lon.clamp(-relax_lon * DEFL_LIMIT, relax_lon * DEFL_LIMIT);
        w.defl_lat = w.defl_lat.clamp(-relax_lat * DEFL_LIMIT, relax_lat * DEFL_LIMIT);

        let kappa = w.defl_lon / relax_lon;
        let tan_alpha = w.defl_lat / relax_lat;
        w.slip_ratio = kappa;
        w.slip_angle = tan_alpha.atan();

        let surface = g.surface;
        let fz_ref = if w.is_front { fz_ref_front } else { fz_ref_rear };
        let load_sens =
            (1.0 - LOAD_SENSITIVITY * ((fz / fz_ref).clamp(0.0, 3.0) - 1.0)).clamp(0.55, 1.30);

        // Thermal grip envelope: full grip from cool/warm through 110°C, gentle fade if
        // sustained locked-wheel abuse overheats the carcass past 115..145°C.
        let overheat = ((w.temp_c - 112.0) / 38.0).clamp(0.0, 1.0);
        let temp_grip = 1.0 - 0.10 * overheat;

        let (mu_lon_base, mu_lat_base) = surface.friction_lon_lat();
        let common_mul = g.grip_mul * load_sens * camber_grip * temp_grip * car.tire_grip_mul;
        let mu_lon = mu_lon_base * common_mul;
        let mu_lat = mu_lat_base * common_mul;

        // Anisotropic combined-slip friction ellipse: normalise each channel by its own peak,
        // evaluate one Pacejka curve, then scale longitudinal & lateral peaks cleanly.
        let sx = kappa / surface.peak_slip_ratio();
        let sy = tan_alpha / surface.peak_tan_slip_angle();
        let s = (sx * sx + sy * sy).sqrt();
        let curve = surface.tire_curve().eval(s);
        let (f_lon, mut f_lat) = if s > 1.0e-5 {
            let ux = sx / s;
            let uy = sy / s;
            (mu_lon * fz * curve * ux, mu_lat * fz * curve * uy)
        } else {
            (0.0, 0.0)
        };

        // Camber thrust: a tilted pneumatic tyre generates subtle lateral pull in the
        // direction its top leans (fades smoothly to zero at standstill so parked cars don't creep).
        let roll_fade = (v_lon.abs() / (car.relax_floor * 1.33).max(0.2)).clamp(0.0, 1.0);
        f_lat += 0.040 * fz * incl_left.sin() * roll_fade;

        w.force_lon = f_lon;
        w.force_lat = f_lat;

        // Loose-surface lateral plowing / bulldozing resistance (gravel & snow wedge):
        // pitching the car sideways scrubs speed naturally like a real Scandinavian flick,
        // while straight-line rolling (`sin_a ~= 0`) stays completely unhindered.
        let mut f_plow = Vec3::ZERO;
        if g.loose_depth > 0.01 {
            let v_horiz = fwd_c * v_lon + left_c * v_lat;
            let vh_len = v_horiz.length();
            if vh_len > 0.25 {
                let sin_a = w.slip_angle.sin();
                let plow_mag =
                    g.loose_depth * fz * 0.18 * (sin_a * sin_a) * (vh_len / 3.5).clamp(0.0, 1.0);
                f_plow = -(v_horiz / vh_len) * plow_mag;
            }
        }

        // Pneumatic trail self-aligning torque (Mz), scaled to wheel radius (0.121 * r).
        let trail = (0.121 * w.radius) * (1.0 - 0.50 * s) * (-0.42 * s).exp();
        let aligning_torque = n * (-trail * f_lat);

        // Update tyre carcass temperature from frictional slip power + surface/air cooling.
        let slip_power = (f_lon * v_sx + f_lat * v_sy).abs();
        let heat_scale = (1250.0 / car.mass.max(1.0)).powf(0.5);
        let ambient = surface.ambient_temp_c();
        let cool_rate = if surface == SurfaceType::SnowIce {
            0.09 + 0.008 * speed
        } else {
            0.035 + 0.004 * speed
        };
        w.temp_c = (w.temp_c
            + slip_power * 0.00045 * heat_scale * dt
            + (ambient - w.temp_c) * cool_rate * dt)
            .clamp(ambient, 155.0);

        // Wheel spin: drive torque against tyre reaction + surface/off-road rolling drag,
        // then brake torque applied as a friction clamp so it can lock cleanly.
        let rolling = -(w.spin * 5.0).tanh()
            * surface.rolling_resistance()
            * g.rolling_drag_mul
            * fz
            * w.radius;
        let mut spin = w.spin + (drive_torque[i] - f_lon * w.radius + rolling) / w.inertia * dt;
        let dw = brake_torque[i] / w.inertia * dt;
        spin = if spin.abs() <= dw { 0.0 } else { spin - dw * spin.signum() };
        w.spin = spin.clamp(-420.0, 420.0);
        w.angular_rotation = (w.angular_rotation + w.spin * dt) % (2.0 * PI);

        // Forces act at the contact patch (with lateral force shifted up by `h_rc` to the
        // kinematic Roll Center when `roll_center_height > 0`, while spring/damper vertical
        // load `fz_spring` acts on the sprung body so total weight transfer is conserved).
        let f_vert = n * fz_spring;
        let f_lon_vec = fwd_c * f_lon;
        let f_lat_vec = left_c * f_lat;
        let force = f_vert + f_lon_vec + f_lat_vec + f_plow;
        total_force += force;
        let arm_lat = arm + up * h_rc;
        total_torque += arm.cross(f_vert + f_lon_vec + f_plow) + arm_lat.cross(f_lat_vec) + aligning_torque;

        car.wheels[i] = w;
    }

    // -- Body-frame anisotropic aerodynamics (higher side-area drag during slides,
    //    and forward-airspeed downforce acting along chassis `-up` over crests & jumps).
    if speed > 0.01 {
        let v_body = inv_rot * vel;
        let half_rho = 0.5 * AIR_DENSITY;
        let side_drag_area = car.drag_area * 2.05;
        let vert_drag_area = car.drag_area * 1.55;
        let drag_body = Vec3::new(
            -half_rho * side_drag_area * v_body.x * v_body.x.abs(),
            -half_rho * vert_drag_area * v_body.y * v_body.y.abs(),
            -half_rho * car.drag_area * v_body.z * v_body.z.abs(),
        );
        total_force += rot * drag_body;

        let v_air_fwd = v_body.z.max(0.0);
        let downforce = half_rho * car.lift_area * v_air_fwd * v_air_fwd;
        if downforce > 0.0 {
            let z_f = car.wheels[0].local_mount.z;
            let z_r = car.wheels[2].local_mount.z;
            let front_arm = rot * Vec3::new(0.0, 0.0, z_f);
            let rear_arm = rot * Vec3::new(0.0, 0.0, z_r);
            let f_front = -up * (downforce * car.aero_balance);
            let f_rear = -up * (downforce * (1.0 - car.aero_balance));
            total_force += f_front + f_rear;
            total_torque += front_arm.cross(f_front) + rear_arm.cross(f_rear);
        }
    }

    // -- Chassis floor & bumper contact against the true 3D terrain normal,
    //    scaled cleanly to the vehicle's half-extents and mass (works identically
    //    from 1:8 RC crawlers up to 1:1 rallycross cars!).
    let ext = car.chassis_half_extents;
    let floor_k = car.mass * 208.0;
    let floor_c = car.mass * 8.8;
    let bumper_y = ext.y * 0.78;
    let bumper_z = ext.z * 1.10;
    for (sx, sy, sz) in [
        (ext.x, -ext.y, ext.z),
        (-ext.x, -ext.y, ext.z),
        (ext.x, -ext.y, -ext.z),
        (-ext.x, -ext.y, -ext.z),
        (0.0, bumper_y, bumper_z),
        (0.0, bumper_y, -bumper_z),
    ] {
        let corner = transform.transform_point(Vec3::new(sx, sy, sz));
        let h = track.height(corner.x, corner.z);
        if corner.y < h {
            let g = track.sample_ground(corner.x, corner.z);
            let n = g.normal;
            let arm = corner - pos;
            let v_pt = vel + omega.cross(arm);
            let pen = ((h - corner.y) * n.y.max(0.25)).min(ext.z.max(0.25));
            let v_n = v_pt.dot(n);
            let fn_mag = (pen * floor_k - v_n * floor_c).max(0.0);
            let tangential = v_pt - n * v_n;
            let friction = -tangential.normalize_or_zero() * fn_mag * 0.45;
            let f = n * fn_mag + friction;
            total_force += f;
            total_torque += arm.cross(f);
        }
    }

    // -- Integration.
    let accel = total_force / car.mass;
    car.linear_accel = accel;
    car.velocity += accel * dt;
    transform.translation += car.velocity * dt;

    // Rigid-body rotation solved in the body frame, including the gyroscopic
    // term, so pitch/roll/yaw stay properly coupled during flicks and jumps.
    let w_body = inv_rot * car.angular_velocity;
    // Small, physically motivated body-frame damping scaled to inertia/mass so
    // both 1,250 kg full-size cars and 6.6 kg 1:8 RC trucks stay crisp and lively.
    let mass_scale = car.mass / 1250.0;
    let damping = Vec3::new(
        60.0 * mass_scale,
        (90.0 + 3.5 * speed) * mass_scale,
        60.0 * mass_scale,
    ) * w_body;
    let t_body = inv_rot * total_torque - damping;
    let iw = car.inertia * w_body;
    let angular_accel = (t_body - w_body.cross(iw)) / car.inertia;
    let w_body = w_body + angular_accel * dt;
    car.angular_velocity = rot * w_body;

    let scaled_axis = car.angular_velocity * dt;
    if scaled_axis.length_squared() > 1.0e-16 {
        let delta = Quat::from_scaled_axis(scaled_axis);
        transform.rotation = (delta * rot).normalize();
    }

    // Numerical safety net: never let a bad frame poison the whole session.
    if !transform.translation.is_finite()
        || !car.velocity.is_finite()
        || !car.angular_velocity.is_finite()
        || !transform.rotation.is_finite()
    {
        let ground = track.height(0.0, -90.0);
        *transform = Transform::from_xyz(0.0, ground + car.spawn_height(), -90.0);
        car.reset();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const START_Z: f32 = -90.0;

    fn spawn() -> (Track, Vehicle, Transform) {
        let track = Track::default();
        let ground = track.height(0.0, START_Z);
        (
            track,
            Vehicle::rally_default(),
            Transform::from_xyz(0.0, ground + 0.55, START_Z),
        )
    }

    fn run(car: &mut Vehicle, tr: &mut Transform, track: &Track, seconds: f32) {
        let steps = (seconds / PHYSICS_DT).round() as usize;
        for _ in 0..steps {
            step(car, tr, track, PHYSICS_DT);
        }
    }

    #[test]
    fn tire_curve_peaks_at_unit_slip() {
        for slide in [0.72_f32, 0.87, 0.93] {
            let curve = TireCurve::new(slide, 0.38);
            assert!((curve.eval(1.0) - 1.0).abs() < 0.01, "peak {}", curve.eval(1.0));
            assert!(curve.eval(0.5) < curve.eval(1.0));
            assert!(curve.eval(3.0) < curve.eval(1.0), "no fall-off past the peak");
            assert!((curve.eval(400.0) - slide).abs() < 0.02, "slide plateau");
        }
    }

    #[test]
    fn settles_at_rest_without_creeping() {
        let (track, mut car, mut tr) = spawn();
        run(&mut car, &mut tr, &track, 4.0);

        assert!(tr.translation.is_finite());
        assert!(
            car.velocity.length() < 0.05,
            "car should sit still, |v| = {}",
            car.velocity.length()
        );
        assert!(
            car.angular_velocity.length() < 0.05,
            "car should not rock, |w| = {}",
            car.angular_velocity.length()
        );

        let ground = track.height(tr.translation.x, tr.translation.z);
        let ride = tr.translation.y - ground;
        assert!(ride > 0.35 && ride < 0.65, "ride height {ride}");

        // Static load should be shared roughly evenly across the four corners.
        let total: f32 = car.wheels.iter().map(|w| w.load).sum();
        let weight = car.mass * GRAVITY;
        assert!(
            (total - weight).abs() / weight < 0.05,
            "supported load {total} vs weight {weight}"
        );
    }

    #[test]
    fn reaches_100_kmh_in_a_plausible_time() {
        let (track, mut car, mut tr) = spawn();
        car.throttle = 1.0;

        let mut elapsed = 0.0_f32;
        let mut time_to_100 = None;
        while elapsed < 15.0 {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            elapsed += PHYSICS_DT;
            if car.velocity.length() * 3.6 >= 100.0 {
                time_to_100 = Some(elapsed);
                break;
            }
        }

        let t = time_to_100.expect("never reached 100 km/h under full throttle");
        assert!(t > 2.5 && t < 9.0, "0-100 km/h took {t} s");
        assert!(car.powertrain.gear >= 2, "gearbox never upshifted");
    }

    #[test]
    fn brakes_to_a_stop_at_about_one_g() {
        let (track, mut car, mut tr) = spawn();
        let forward = tr.rotation * Vec3::Z;
        car.velocity = forward * 25.0;
        car.powertrain.gear = 3;
        for w in car.wheels.iter_mut() {
            w.spin = 25.0 / w.radius;
        }
        run(&mut car, &mut tr, &track, 0.2); // let the suspension settle

        let start = tr.translation;
        car.brake = 1.0;
        car.throttle = 0.0;

        let mut elapsed = 0.0_f32;
        while elapsed < 12.0 && car.velocity.length() > 0.4 {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            elapsed += PHYSICS_DT;
        }

        assert!(car.velocity.length() <= 0.4, "car never stopped");
        let distance = (tr.translation - start).length();
        assert!(distance > 20.0 && distance < 60.0, "braking distance {distance} m");

        // And it must stay stopped rather than buzzing back and forth. Hold the
        // brake a moment longer the way a driver would, then come off it.
        run(&mut car, &mut tr, &track, 0.3);
        car.brake = 0.0;

        let a = tr.translation;
        run(&mut car, &mut tr, &track, 1.0);
        let b = tr.translation;
        run(&mut car, &mut tr, &track, 2.0);
        let c = tr.translation;

        assert!(
            car.velocity.length() < 0.05,
            "residual creep {} m/s",
            car.velocity.length()
        );
        // Whatever settling happens must die out, not continue as steady creep.
        let first = (b - a).length();
        let rest = (c - b).length();
        assert!(first < 0.35, "settled {first} m in the first second");
        assert!(rest < first * 0.35, "still drifting: {first} m then {rest} m");
    }

    #[test]
    fn reverse_needs_a_deliberate_hold() {
        let (track, mut car, mut tr) = spawn();
        run(&mut car, &mut tr, &track, 1.0);

        // A brief dab of brake at a standstill must not select reverse.
        car.brake = 1.0;
        let start = tr.translation;
        run(&mut car, &mut tr, &track, 0.3);
        assert_eq!(car.powertrain.gear, 1, "reverse engaged far too eagerly");
        assert!(
            (tr.translation - start).length() < 0.1,
            "car moved while stopped on the brakes"
        );

        // Keep asking and it does engage, and reverses under control.
        run(&mut car, &mut tr, &track, 2.5);
        assert_eq!(car.powertrain.gear, -1, "reverse never engaged");
        let v_fwd = car.velocity.dot(tr.rotation * Vec3::Z);
        assert!(v_fwd < -1.0, "not reversing (v_fwd = {v_fwd})");
        assert!(v_fwd > -20.0, "reverse is geared absurdly long ({v_fwd} m/s)");

        // Throttle brings it back to a forward gear.
        car.brake = 0.0;
        car.throttle = 1.0;
        run(&mut car, &mut tr, &track, 3.0);
        assert_eq!(car.powertrain.gear.signum(), 1, "never returned to forward");
    }

    #[test]
    fn cornering_stays_inside_the_friction_limit() {
        let (track, mut car, mut tr) = spawn();
        car.throttle = 0.35;
        run(&mut car, &mut tr, &track, 4.0);

        car.steering_angle = 0.16;
        let mut peak_lat = 0.0_f32;
        for _ in 0..(3.0 / PHYSICS_DT) as usize {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            let lat = (tr.rotation.inverse() * car.linear_accel).x.abs();
            peak_lat = peak_lat.max(lat);
        }

        assert!(peak_lat > 2.0, "barely turned, peak lateral {peak_lat} m/s^2");
        assert!(
            peak_lat < 1.45 * GRAVITY,
            "exceeded the friction budget, {peak_lat} m/s^2"
        );
        assert!(car.angular_velocity.y.abs() > 0.05, "no yaw response");
    }

    #[test]
    fn handbrake_locks_the_rear_axle() {
        let (track, mut car, mut tr) = spawn();
        car.throttle = 1.0;
        run(&mut car, &mut tr, &track, 4.0);

        car.throttle = 0.0;
        car.handbrake = true;
        run(&mut car, &mut tr, &track, 0.5);

        assert!(car.velocity.length() > 5.0, "test needs the car still moving");
        assert!(
            car.wheels[2].spin.abs() < 2.0 && car.wheels[3].spin.abs() < 2.0,
            "rear wheels not locked: {} / {}",
            car.wheels[2].spin,
            car.wheels[3].spin
        );
        assert!(
            car.wheels[2].slip_ratio < -0.5,
            "locked rear should show large negative slip ratio"
        );
        // WRC hydraulic centre-diff decoupler: front wheels stay free-rolling/driven
        // instead of being dragged down by the locked rear axle.
        assert!(
            car.wheels[0].spin > 10.0 && car.wheels[1].spin > 10.0,
            "front wheels should remain un-locked when centre diff decouples: {} / {}",
            car.wheels[0].spin,
            car.wheels[1].spin
        );
    }

    #[test]
    fn turbo_boost_spools_under_throttle_and_decays_on_lift() {
        let (track, mut car, mut tr) = spawn();
        car.throttle = 1.0;
        run(&mut car, &mut tr, &track, 2.5);
        let peak_boost = car.powertrain.boost_bar;
        assert!(
            peak_boost > 0.9,
            "turbo failed to spool under WOT: {peak_boost:.2} bar"
        );

        car.throttle = 0.0;
        run(&mut car, &mut tr, &track, 0.8);
        assert!(
            car.powertrain.boost_bar < peak_boost - 0.35,
            "boost did not dump on throttle lift: {peak_boost:.2} -> {:.2}",
            car.powertrain.boost_bar
        );
    }

    #[test]
    fn curbs_and_gravel_washboard_work_suspension_and_offroad_drag() {
        let track = Track::default();
        // Riding on the asphalt straight centreline vs riding the 1.25 m apex rumble curb
        let centre = track.sample_ground(0.0, -90.0);
        let curb = track.sample_ground(9.5, -90.0);
        let verge = track.sample_ground(13.0, -90.0);
        assert!(!centre.on_curb && curb.on_curb, "expected curb detection at 9.5 m");
        assert!(
            curb.height > centre.height + 0.03,
            "physical curb should rise above flat road ({:.3} vs {:.3})",
            curb.height,
            centre.height
        );
        assert!(
            verge.rolling_drag_mul > 1.5 && verge.grip_mul < 0.95,
            "off-road verge should increase rolling drag ({}) and lower grip ({})",
            verge.rolling_drag_mul,
            verge.grip_mul
        );

        // Gravel section has non-zero loose depth for sideways plowing resistance
        let gravel = track.sample_ground(175.0, 55.0);
        assert_eq!(gravel.surface, SurfaceType::Gravel);
        assert!(gravel.loose_depth > 0.4, "gravel should carry loose_depth");
    }

    #[test]
    fn summit_settles_launches_in_hi_and_lo_gears_and_stops_cleanly() {
        let track = Track::default();
        let ground = track.height(0.0, START_Z);
        let mut car = Vehicle::traxxas_summit();
        let mut tr = Transform::from_xyz(0.0, ground + car.spawn_height(), START_Z);

        // 1. Settles cleanly at rest (~15-19 cm CG ride height, ~64.7 N weight)
        run(&mut car, &mut tr, &track, 2.5);
        assert!(tr.translation.is_finite());
        assert!(
            car.velocity.length() < 0.04,
            "Summit should sit still, |v| = {}",
            car.velocity.length()
        );
        let ride = tr.translation.y - track.height(tr.translation.x, tr.translation.z);
        assert!(
            ride > 0.12 && ride < 0.22,
            "Summit CG ride height out of range: {ride:.3} m"
        );
        let total_load: f32 = car.wheels.iter().map(|w| w.load).sum();
        let weight = car.mass * GRAVITY;
        assert!(
            (total_load - weight).abs() / weight < 0.06,
            "Summit supported load {total_load:.1} N vs weight {weight:.1} N"
        );

        // 2. High Gear (25.34:1) full-throttle pull reaches ~60..72 km/h cleanly without flipping
        assert_eq!(car.powertrain.gear, 2);
        car.throttle = 1.0;
        run(&mut car, &mut tr, &track, 4.5);
        let hi_kmh = car.velocity.length() * 3.6;
        let up_y = (tr.rotation * Vec3::Y).y;
        println!(
            "[Summit HI WOT] speed={hi_kmh:.1} km/h rpm={:.0} up.y={up_y:.3} ride={:.3}m pos=({:.1},{:.1}) \
             FL(load={:.1},spin={:.1},flon={:.1}) RL(load={:.1},spin={:.1},flon={:.1}) RR(load={:.1},spin={:.1},flon={:.1}) \
             accel_z={:.2}",
            car.powertrain.rpm,
            tr.translation.y - track.height(tr.translation.x, tr.translation.z),
            tr.translation.x,
            tr.translation.z,
            car.wheels[0].load, car.wheels[0].spin, car.wheels[0].force_lon,
            car.wheels[2].load, car.wheels[2].spin, car.wheels[2].force_lon,
            car.wheels[3].load, car.wheels[3].spin, car.wheels[3].force_lon,
            (tr.rotation.inverse() * car.linear_accel).z,
        );
        assert!(up_y > 0.75, "Summit flipped on straight WOT launch (up.y = {up_y:.2})");
        assert!(
            hi_kmh > 58.0 && hi_kmh < 72.0,
            "Summit HI gear top speed out of range: {hi_kmh:.1} km/h (rpm={:.0}, gear={}, spin={:.1}, f_lon={:.2}, load={:.1}, y={:.3}, pitch={:.2})",
            car.powertrain.rpm,
            car.powertrain.gear,
            car.wheels[0].spin,
            car.wheels[0].force_lon,
            car.wheels[0].load,
            tr.translation.y,
            (tr.rotation * Vec3::Z).y
        );

        // 3. Brake cleanly to a standstill (then release before ESC reverse dwell engages)
        car.throttle = 0.0;
        car.brake = 1.0;
        let mut stop_t = 0.0_f32;
        while stop_t < 3.5 && car.velocity.length() > 0.25 {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            stop_t += PHYSICS_DT;
        }
        assert!(
            car.velocity.length() <= 0.25,
            "Summit failed to brake cleanly: {:.2} m/s after {stop_t:.2} s",
            car.velocity.length()
        );
        assert!(stop_t < 2.2, "Summit braking took too long: {stop_t:.2} s");
        // Continuing to hold brake engages ESC reverse cleanly
        run(&mut car, &mut tr, &track, 0.9);
        assert_eq!(car.powertrain.gear, -1, "Summit ESC reverse never engaged");
        car.brake = 0.0;
        car.throttle = 0.4;
        run(&mut car, &mut tr, &track, 1.0);
        car.throttle = 0.0;
        run(&mut car, &mut tr, &track, 0.5);

        // 4. Low Gear (70.18:1 crawler range) caps speed at ~14..28 km/h with huge torque
        car.powertrain.lock_low_gear = true;
        car.powertrain.gear = 1;
        car.throttle = 1.0;
        run(&mut car, &mut tr, &track, 2.5);
        let lo_kmh = car.velocity.length() * 3.6;
        println!("[Summit LO WOT] speed={lo_kmh:.1} km/h rpm={:.0}", car.powertrain.rpm);
        assert_eq!(car.powertrain.gear, 1);
        assert!(
            lo_kmh > 14.0 && lo_kmh < 28.0,
            "Summit LO crawler speed implausible: {lo_kmh:.1} km/h"
        );
    }

    #[test]
    fn summit_rips_asphalt_donuts_open_diff_and_lifts_inside_wheels() {
        let track = Track::default();
        let ground = track.height(0.0, START_Z);

        // Part A: Standing-start WOT + full steer on dry asphalt with T-Lock OFF -> rips donuts!
        let mut car = Vehicle::traxxas_summit();
        car.powertrain.t_lock = false;
        let mut tr = Transform::from_xyz(0.0, ground + car.spawn_height(), START_Z);
        run(&mut car, &mut tr, &track, 1.0);

        car.throttle = 1.0;
        let mut total_yaw_rad = 0.0_f32;
        let mut peak_yaw_rate = 0.0_f32;
        let mut peak_slip_deg = 0.0_f32;
        for _ in 0..(2.5 / PHYSICS_DT) as usize {
            apply_steer_input(&mut car, 1.0, PHYSICS_DT);
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            total_yaw_rad += car.angular_velocity.y * PHYSICS_DT;
            peak_yaw_rate = peak_yaw_rate.max(car.angular_velocity.y.abs());
            let bv = tr.rotation.inverse() * car.velocity;
            if bv.length() > 1.5 {
                peak_slip_deg = peak_slip_deg.max((-bv.x).atan2(bv.z).to_degrees().abs());
            }
        }
        println!(
            "[Summit Standing Donut OPEN diff] yaw_total={:.0} deg peak_yaw={:.2} rad/s peak_slip={:.1} deg",
            total_yaw_rad.to_degrees(),
            peak_yaw_rate,
            peak_slip_deg,
        );
        assert!(
            total_yaw_rad.to_degrees().abs() > 220.0,
            "Summit failed to spin donuts with open diffs (rotated {:.0} deg)",
            total_yaw_rad.to_degrees()
        );

        // Part B: Rolling entry (~32 km/h) sharp turn / donut on dry asphalt -> dramatic body roll
        // and inside-wheel lift to the edge of a traction roll!
        let mut car = Vehicle::traxxas_summit();
        car.powertrain.t_lock = false;
        // Start near right edge of the wide asphalt straight (-6 m) so the left turn stays 100% on tarmac
        let g2 = track.height(-6.0, START_Z);
        let mut tr = Transform::from_xyz(-6.0, g2 + car.spawn_height(), START_Z);
        car.velocity = Vec3::new(0.0, 0.0, 9.0); // ~32 km/h
        for w in car.wheels.iter_mut() {
            w.spin = 9.0 / w.radius;
        }
        run(&mut car, &mut tr, &track, 0.25);

        car.throttle = 0.65;
        let mut peak_roll_deg = 0.0_f32;
        let mut min_inside_fl = f32::INFINITY;
        let mut min_inside_rl = f32::INFINITY;
        let mut min_up_y = 1.0_f32;
        let mut rolling_yaw_deg = 0.0_f32;
        for _ in 0..(1.6 / PHYSICS_DT) as usize {
            apply_steer_input(&mut car, 1.0, PHYSICS_DT);
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            rolling_yaw_deg += (car.angular_velocity.y * PHYSICS_DT).to_degrees();
            let roll_deg = (tr.rotation * Vec3::X).y.asin().to_degrees().abs();
            peak_roll_deg = peak_roll_deg.max(roll_deg);
            min_up_y = min_up_y.min((tr.rotation * Vec3::Y).y);
            min_inside_fl = min_inside_fl.min(car.wheels[0].load);
            min_inside_rl = min_inside_rl.min(car.wheels[2].load);
        }
        println!(
            "[Summit Rolling Asphalt Turn/Donut] yaw_total={rolling_yaw_deg:.0} deg peak_roll={peak_roll_deg:.1} deg \
             min_inside_FL={min_inside_fl:.2} N min_inside_RL={min_inside_rl:.2} N min_up_y={min_up_y:.3}"
        );
        assert!(
            peak_roll_deg > 8.0,
            "Summit didn't lean dramatically on dry asphalt (peak roll {peak_roll_deg:.1} deg)"
        );
        assert!(
            min_inside_fl < 1.0 && min_inside_rl < 4.5,
            "Summit inside wheels didn't lift near rollover (FL={min_inside_fl:.1} N, RL={min_inside_rl:.1} N)"
        );
    }

    #[test]
    fn summit_t_lock_and_abusive_input_stay_finite() {
        let track = Track::default();
        let ground = track.height(0.0, START_Z);
        let mut car = Vehicle::traxxas_summit();
        car.powertrain.t_lock = true;
        let mut tr = Transform::from_xyz(0.0, ground + car.spawn_height(), START_Z);

        let mut seed = 0x5011_7701_u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        for frame in 0..(15.0 / PHYSICS_DT) as usize {
            if frame % 30 == 0 {
                car.throttle = if rnd() > 0.35 { 1.0 } else { 0.0 };
                car.brake = if rnd() > 0.72 { 1.0 } else { 0.0 };
                car.handbrake = rnd() > 0.85;
                apply_steer_input(&mut car, (rnd() - 0.5) * 2.0, 0.1);
            }
            step(&mut car, &mut tr, &track, PHYSICS_DT);
        }
        assert!(tr.translation.is_finite() && car.velocity.is_finite());
        assert!(car.angular_velocity.is_finite() && tr.rotation.is_finite());
        assert!(car.velocity.length() < 30.0, "Summit runaway speed {}", car.velocity.length());
    }

    #[test]
    fn lifting_throttle_mid_drift_recovers_lateral_traction_promptly() {
        let track = Track::default();
        let ground = track.height(-5.0, START_Z);
        let mut car = Vehicle::traxxas_summit();
        let mut tr = Transform::from_xyz(-5.0, ground + car.spawn_height(), START_Z);
        car.velocity = Vec3::new(0.0, 0.0, 7.5); // ~27 km/h rolling drift entry
        for w in car.wheels.iter_mut() {
            w.spin = 7.5 / w.radius;
        }
        run(&mut car, &mut tr, &track, 0.20);

        // Initiate a high-wheelspin dry-asphalt power slide
        car.throttle = 1.0;
        for _ in 0..(0.65 / PHYSICS_DT) as usize {
            apply_steer_input(&mut car, 1.0, PHYSICS_DT);
            step(&mut car, &mut tr, &track, PHYSICS_DT);
        }
        let spinning_slip_ratio = car.wheels[2].slip_ratio.abs().max(car.wheels[3].slip_ratio.abs());
        assert!(
            spinning_slip_ratio > 0.35,
            "expected wheelspin during WOT drift, got {spinning_slip_ratio:.2}"
        );

        // Lift off throttle & straighten wheel: wheels match ground speed and lateral traction hooks up!
        car.throttle = 0.0;
        let mut peak_recovery_lat_g = 0.0_f32;
        for _ in 0..(0.40 / PHYSICS_DT) as usize {
            apply_steer_input(&mut car, 0.0, PHYSICS_DT);
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            let lat_g = (tr.rotation.inverse() * car.linear_accel).x.abs() / GRAVITY;
            peak_recovery_lat_g = peak_recovery_lat_g.max(lat_g);
        }
        let settled_slip_ratio = 0.5 * (car.wheels[2].slip_ratio.abs() + car.wheels[3].slip_ratio.abs());
        assert!(
            settled_slip_ratio < 0.30,
            "longitudinal slip hung on after lifting throttle: {settled_slip_ratio:.2} \
             (FL={:+.2} FR={:+.2} RL={:+.2} RR={:+.2} lat_g={peak_recovery_lat_g:.2} v={:.1} spin_r={:.1})",
            car.wheels[0].slip_ratio,
            car.wheels[1].slip_ratio,
            car.wheels[2].slip_ratio,
            car.wheels[3].slip_ratio,
            car.velocity.length(),
            car.wheels[2].spin * car.wheels[2].radius,
        );
        assert!(
            peak_recovery_lat_g > 0.92,
            "lateral grip failed to hook up after lifting throttle: peak {peak_recovery_lat_g:.2} G"
        );
    }

    #[test]
    fn vehicle_setup_editor_adjusts_cg_roll_center_clearance_and_power_split() {
        let track = Track::default();
        let ground = track.height(-6.0, START_Z);

        // 1. Raising Roll Center reduces sprung-body roll angle in the same corner
        let measure_roll = |rc_pct: f32| -> f32 {
            let mut car = Vehicle::traxxas_summit();
            let mut setup = VehicleSetup::default_for(VehiclePreset::TraxxasSummit);
            setup.roll_center_pct = rc_pct;
            car.apply_setup(&setup);
            let mut tr = Transform::from_xyz(-6.0, ground + car.spawn_height(), START_Z);
            car.velocity = Vec3::new(0.0, 0.0, 9.0);
            for w in car.wheels.iter_mut() {
                w.spin = 9.0 / w.radius;
            }
            run(&mut car, &mut tr, &track, 0.25);
            car.throttle = 0.5;
            let mut peak_roll = 0.0_f32;
            for _ in 0..(1.0 / PHYSICS_DT) as usize {
                apply_steer_input(&mut car, 1.0, PHYSICS_DT);
                step(&mut car, &mut tr, &track, PHYSICS_DT);
                peak_roll = peak_roll.max((tr.rotation * Vec3::X).y.asin().to_degrees().abs());
            }
            peak_roll
        };
        let roll_low_rc = measure_roll(0.0);
        let roll_high_rc = measure_roll(65.0);
        assert!(
            roll_high_rc < roll_low_rc * 0.72,
            "raising Roll Center didn't reduce body roll: {roll_low_rc:.1}° -> {roll_high_rc:.1}°"
        );

        // 2. Ride height increases static ground clearance; CG offset changes static CG height
        let mut car = Vehicle::traxxas_summit();
        let base_cg = car.static_cg_height_m();
        let base_cl = car.static_ground_clearance_m();
        let mut setup = VehicleSetup::default_for(VehiclePreset::TraxxasSummit);
        setup.ride_height_offset_m = 0.030;
        setup.cg_height_offset_m = 0.015;
        car.apply_setup(&setup);
        assert!(car.static_ground_clearance_m() > base_cl + 0.035);
        assert!(car.static_cg_height_m() > base_cg + 0.035);

        // 3. Setting Front Power = 0% makes the car pure RWD (rears spin hard, fronts only roll)
        let mut car = Vehicle::traxxas_summit();
        let mut setup = VehicleSetup::default_for(VehiclePreset::TraxxasSummit);
        setup.front_power_pct = 0.0;
        car.apply_setup(&setup);
        let mut tr = Transform::from_xyz(0.0, ground + car.spawn_height(), START_Z);
        run(&mut car, &mut tr, &track, 0.6);
        car.throttle = 1.0;
        run(&mut car, &mut tr, &track, 0.35);
        assert!(
            car.wheels[2].spin > car.wheels[0].spin * 1.35,
            "0% front power should behave as pure RWD: FL={:.1} vs RL={:.1}",
            car.wheels[0].spin,
            car.wheels[2].spin
        );
    }

    #[test]
    fn body_rolls_and_dives_under_load() {
        let (track, mut car, mut tr) = spawn();
        car.throttle = 0.4;
        run(&mut car, &mut tr, &track, 3.0);

        let level_split = (car.wheels[0].load - car.wheels[1].load).abs();

        // Track peaks rather than the end state: the car builds enough speed to
        // run wide off the straight, and a wheel in the air would read zero.
        car.steering_angle = 0.14;
        let mut peak_split = 0.0_f32;
        let mut peak_roll = 0.0_f32;
        for _ in 0..(1.5 / PHYSICS_DT) as usize {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            if car.wheels.iter().all(|w| w.grounded) {
                peak_split = peak_split.max((car.wheels[0].load - car.wheels[1].load).abs());
                peak_roll = peak_roll.max((tr.rotation * Vec3::X).y.asin().abs());
            }
        }

        assert!(
            peak_split > level_split + 500.0,
            "no lateral load transfer: {level_split} -> {peak_split}"
        );
        assert!(peak_roll > 0.005, "chassis did not roll at all ({peak_roll} rad)");
        assert!(peak_roll < 0.25, "chassis rolled implausibly far ({peak_roll} rad)");
    }

    /// Not an assertion - a dyno sheet. Run with:
    /// `cargo test --release -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn characterisation_report() {
        // Acceleration sweep.
        let (track, mut car, mut tr) = spawn();
        car.throttle = 1.0;
        let mut t = 0.0_f32;
        let (mut t60, mut t100, mut t160) = (None, None, None);
        let mut shifts = Vec::new();
        let mut last_gear = car.powertrain.gear;
        while t < 40.0 {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            t += PHYSICS_DT;
            let kmh = car.velocity.length() * 3.6;
            if t60.is_none() && kmh >= 60.0 {
                t60 = Some(t);
            }
            if t100.is_none() && kmh >= 100.0 {
                t100 = Some(t);
            }
            if t160.is_none() && kmh >= 160.0 {
                t160 = Some(t);
            }
            if car.powertrain.gear != last_gear {
                shifts.push((car.powertrain.gear, kmh));
                last_gear = car.powertrain.gear;
            }
        }
        println!("--- acceleration (asphalt, standing start) ---");
        println!("  0-60  km/h : {:?}", t60);
        println!("  0-100 km/h : {:?}", t100);
        println!("  0-160 km/h : {:?}", t160);
        println!("  terminal   : {:.1} km/h @ {:.0} rpm in gear {}",
            car.velocity.length() * 3.6, car.powertrain.rpm, car.powertrain.gear);
        println!("  upshifts   : {:?}", shifts);

        // Braking from 100 km/h.
        let (track, mut car, mut tr) = spawn();
        car.powertrain.gear = 4;
        car.velocity = (tr.rotation * Vec3::Z) * 27.78;
        for w in car.wheels.iter_mut() {
            w.spin = 27.78 / w.radius;
        }
        run(&mut car, &mut tr, &track, 0.3);
        let start = tr.translation;
        car.brake = 1.0;
        let mut t = 0.0_f32;
        let mut peak_decel = 0.0_f32;
        while t < 10.0 && car.velocity.length() > 0.3 {
            step(&mut car, &mut tr, &track, PHYSICS_DT);
            t += PHYSICS_DT;
            peak_decel = peak_decel.max((tr.rotation.inverse() * car.linear_accel).z.abs());
        }
        println!("--- braking, 100 km/h to rest (asphalt) ---");
        println!("  distance   : {:.1} m in {:.2} s", (tr.translation - start).length(), t);
        println!("  peak decel : {:.2} G", peak_decel / GRAVITY);
        println!("  front slip ratio at lockup: {:+.2}", car.wheels[0].slip_ratio);

        // Steady-state cornering on each surface. Positions sit on the relevant
        // stretch of centreline, with a yaw that points down the track.
        let sites = [
            ("asphalt ", 0.0_f32, -90.0_f32, 0.0_f32, 24.0_f32),
            ("gravel  ", 175.0, 55.0, -2.96, 16.0),
            ("snow/ice", 104.0, -72.0, -2.70, 10.0),
        ];
        for (name, x, z, yaw, entry) in sites {
            let ground = track.height(x, z);
            let mut car = Vehicle::rally_default();
            let mut tr = Transform::from_xyz(x, ground + 0.55, z)
                .with_rotation(Quat::from_rotation_y(yaw));
            car.powertrain.gear = 3;
            car.velocity = (tr.rotation * Vec3::Z) * entry;
            for w in car.wheels.iter_mut() {
                w.spin = entry / w.radius;
            }
            run(&mut car, &mut tr, &track, 0.5);
            let entry_kmh = car.velocity.length() * 3.6;
            car.throttle = 0.20;
            car.steering_angle = 0.20;
            let mut peak = 0.0_f32;
            let mut peak_slip = 0.0_f32;
            for _ in 0..(2.0 / PHYSICS_DT) as usize {
                step(&mut car, &mut tr, &track, PHYSICS_DT);
                peak = peak.max((tr.rotation.inverse() * car.linear_accel).x.abs());
                let bv = tr.rotation.inverse() * car.velocity;
                if bv.length() > 1.0 {
                    peak_slip = peak_slip.max((-bv.x).atan2(bv.z).to_degrees().abs());
                }
            }
            let surface = track.surface(tr.translation.x, tr.translation.z);
            println!("--- cornering on {name} (entry {entry_kmh:5.1} km/h) ---");
            println!("  peak lateral         : {:.2} G", peak / GRAVITY);
            println!("  peak body slip angle : {peak_slip:.1} deg");
            println!("  exit speed / surface : {:.1} km/h, {}",
                car.velocity.length() * 3.6, surface.label());
        }
    }

    #[test]
    fn stays_finite_under_abusive_input() {
        let (track, mut car, mut tr) = spawn();
        let mut seed = 0x1234_5678_u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };

        for frame in 0..(30.0 / PHYSICS_DT) as usize {
            if frame % 40 == 0 {
                car.throttle = if rnd() > 0.4 { 1.0 } else { 0.0 };
                car.brake = if rnd() > 0.7 { 1.0 } else { 0.0 };
                car.handbrake = rnd() > 0.85;
                car.steering_angle = (rnd() - 0.5) * 1.1;
            }
            step(&mut car, &mut tr, &track, PHYSICS_DT);
        }

        assert!(tr.translation.is_finite() && car.velocity.is_finite());
        assert!(car.angular_velocity.is_finite() && tr.rotation.is_finite());
        assert!(
            car.velocity.length() < 120.0,
            "runaway speed {}",
            car.velocity.length()
        );
    }

    /// Throughput probe, not a correctness test. Run it explicitly:
    ///
    /// ```text
    /// cargo test --release throughput_probe -- --ignored --nocapture
    /// ```
    ///
    /// Reports how many solver sub-steps one core sustains and how that scales
    /// across threads. Divide by 300 for x-realtime; divide by 6 for
    /// environment steps at a 50 Hz control rate, which is the number that
    /// actually sizes a training run.
    ///
    /// Each thread builds its own `Track`, which is how a headless trainer would
    /// run it, so this measures the real parallel case rather than several
    /// threads contending on one shared index.
    #[test]
    #[ignore]
    fn throughput_probe() {
        use std::time::Instant;

        fn drive(car: &mut Vehicle, tr: &mut Transform, track: &Track, steps: usize) {
            for i in 0..steps {
                // Keep the solver in a realistic regime: on throttle, steering,
                // occasionally braking. A parked car takes different branches.
                let p = (i % 1800) as f32 / 1800.0;
                car.throttle = if p < 0.75 { 1.0 } else { 0.0 };
                car.brake = if (0.75..0.9).contains(&p) { 0.8 } else { 0.0 };
                car.steering_angle = (p * std::f32::consts::TAU).sin() * 0.35;
                step(car, tr, track, PHYSICS_DT);
            }
        }

        // Warm the caches before timing.
        {
            let (track, mut car, mut tr) = spawn();
            drive(&mut car, &mut tr, &track, 20_000);
        }

        const N: usize = 600_000;

        let (track, mut car, mut tr) = spawn();
        let t0 = Instant::now();
        drive(&mut car, &mut tr, &track, N);
        let single = N as f64 / t0.elapsed().as_secs_f64();
        println!(
            "\n1 thread : {single:>12.0} substeps/s  ({:.0}x realtime, {:.0} env steps/s)",
            single / 300.0,
            single / 6.0
        );

        for threads in [2usize, 4, 8] {
            let t0 = Instant::now();
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    std::thread::spawn(|| {
                        let (track, mut car, mut tr) = spawn();
                        drive(&mut car, &mut tr, &track, N);
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            let total = (N * threads) as f64 / t0.elapsed().as_secs_f64();
            println!(
                "{threads} threads: {total:>12.0} substeps/s  ({:.2}x scaling, \
                 {:.0} env steps/s)",
                total / single,
                total / 6.0
            );
        }
    }
}
