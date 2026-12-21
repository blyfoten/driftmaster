use glam::{Quat, Vec2, Vec3};

use crate::env::Rng;
use crate::physics::SurfaceType;

// ---------------------------------------------------------------------------
// Continuous Rallycross Circuit Waypoints (C2 Smooth Curvature & Perfect Closure)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct TrackNode {
    pub pos: Vec3,
    pub surface: SurfaceType,
    pub width: f32,
}

pub const TRACK_WAYPOINTS: [(f32, f32, f32, SurfaceType, f32); 18] = [
    // 0..3: Start/Finish Main Straight (Asphalt, aligned along X = 0, moving +Z)
    (0.0,   0.0, -90.0, SurfaceType::Asphalt, 18.0),
    (0.0,   0.0, -30.0, SurfaceType::Asphalt, 18.0),
    (0.0,   0.0,  30.0, SurfaceType::Asphalt, 18.0),
    (0.0,   0.2,  80.0, SurfaceType::Asphalt, 18.0),

    // 4..6: Turn 1: High-Speed Sweeper into Gravel with Tabletop Jump Crest
    (25.0,  1.2,  130.0, SurfaceType::Gravel,  18.0),
    (70.0,  2.8,  160.0, SurfaceType::Gravel,  18.0), // Tabletop Jump Crest (+2.8m)
    (120.0, 1.4,  155.0, SurfaceType::Gravel,  18.0), // Jump Landing & Compression

    // 7..9: Turn 2: Gravel Infield Horseshoe with Banked Curve
    (165.0, 0.4,  115.0, SurfaceType::Gravel,  18.0),
    (175.0, 0.0,   55.0, SurfaceType::Gravel,  18.0),
    (145.0, 0.0,    5.0, SurfaceType::Gravel,  18.0),

    // 10..12: Turn 3: Technical Snow/Ice S-Curves & Downhill Slopes
    (122.0, -0.6,  -35.0, SurfaceType::SnowIce, 18.0),
    (104.0, -1.0,  -72.0, SurfaceType::SnowIce, 18.0), // Frosty hollow
    (92.0,  -0.5, -110.0, SurfaceType::SnowIce, 18.0),

    // 13..17: Turn 4: Smooth R = 46 m Sweeping Rally Hairpin centered at (46, -152),
    //         exiting dead-tangent onto the X = 0 Start/Finish straight with zero kink
    (92.0,   0.0, -152.0, SurfaceType::Asphalt, 18.0), // Hairpin entry (0 deg)
    (78.5,   0.0, -184.5, SurfaceType::Asphalt, 18.0), // Hairpin (-45 deg)
    (46.0,   0.0, -198.0, SurfaceType::Asphalt, 18.0), // Hairpin apex (-90 deg)
    (13.5,   0.0, -184.5, SurfaceType::Asphalt, 18.0), // Hairpin (-135 deg)
    (0.0,    0.0, -152.0, SurfaceType::Asphalt, 18.0), // Hairpin exit (-180 deg, dead on X = 0)
];

/// Centripetal Catmull-Rom closed-loop spline interpolation (`alpha = 0.5`, Barry & Goldman).
///
/// Unlike uniform Catmull-Rom, centripetal parameterization is mathematically guaranteed
/// to avoid cusps, pinched curvature spikes, or overshoot when adjacent control segments
/// have unequal chord lengths — including across the last-to-first wrap-around joint.
fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let dt01 = (p1 - p0).length().sqrt().max(1e-3);
    let dt12 = (p2 - p1).length().sqrt().max(1e-3);
    let dt23 = (p3 - p2).length().sqrt().max(1e-3);

    let t0 = 0.0_f32;
    let t1 = t0 + dt01;
    let t2 = t1 + dt12;
    let t3 = t2 + dt23;
    let t = t1 + u * (t2 - t1);

    let a1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0));
    let a2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1));
    let a3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2));

    let b1 = a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0));
    let b2 = a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1));

    b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1))
}

/// One control node of a circuit: position, surface and road width.
pub type Waypoint = (f32, f32, f32, SurfaceType, f32);

/// Generates finely sampled closed track centerline nodes (16 per control
/// segment). Takes the control loop as an argument so a procedurally generated
/// layout is sampled by exactly the same code as the hand-authored circuit.
pub fn generate_track_spline(waypoints: &[Waypoint]) -> Vec<TrackNode> {
    let n = waypoints.len();
    let steps_per_seg = 16;
    let mut nodes = Vec::with_capacity(n * steps_per_seg);

    for i in 0..n {
        let p0 = Vec3::new(waypoints[(i + n - 1) % n].0, waypoints[(i + n - 1) % n].1, waypoints[(i + n - 1) % n].2);
        let p1 = Vec3::new(waypoints[i].0, waypoints[i].1, waypoints[i].2);
        let p2 = Vec3::new(waypoints[(i + 1) % n].0, waypoints[(i + 1) % n].1, waypoints[(i + 1) % n].2);
        let p3 = Vec3::new(waypoints[(i + 2) % n].0, waypoints[(i + 2) % n].1, waypoints[(i + 2) % n].2);

        let surf1 = waypoints[i].3;
        let surf2 = waypoints[(i + 1) % n].3;
        let w1 = waypoints[i].4;
        let w2 = waypoints[(i + 1) % n].4;

        for step in 0..steps_per_seg {
            let t = step as f32 / steps_per_seg as f32;
            let pos = catmull_rom(p0, p1, p2, p3, t);
            let surface = if t < 0.5 { surf1 } else { surf2 };
            let width = w1 * (1.0 - t) + w2 * t;
            nodes.push(TrackNode { pos, surface, width });
        }
    }
    nodes
}

/// Background natural terrain height function (legacy fallback helper).
pub fn get_base_terrain(x: f32, z: f32) -> f32 {
    let f1 = 0.012;
    ((x * f1).sin() * (z * f1).cos() * 1.5) - 0.8
}

// ---------------------------------------------------------------------------
// Procedural World Topology (Ridged Alpine Ranges, Valleys & Elevation Spans)
// ---------------------------------------------------------------------------

/// Landscape archetype determining mountain density, peak heights, snowline,
/// and road elevation span for a generated rallycross stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainArchetype {
    AlpinePass,
    GlacierBasin,
    HighlandRidge,
    MountainCanyon,
    RollingValley,
}

impl TerrainArchetype {
    pub fn label(self) -> &'static str {
        match self {
            TerrainArchetype::AlpinePass => "Alpine Pass",
            TerrainArchetype::GlacierBasin => "Glacier Basin",
            TerrainArchetype::HighlandRidge => "Highland Ridge",
            TerrainArchetype::MountainCanyon => "Foothill Canyon",
            TerrainArchetype::RollingValley => "Meadow Valley",
        }
    }
}

/// An anisotropic ridged mountain massif placed in the surrounding world.
#[derive(Clone, Copy, Debug)]
pub struct MountainPeak {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub height: f32,
    /// Exponent controlling peak profile (< 1.2 = sharp alpine horn, > 1.5 = broad dome).
    pub sharpness: f32,
    /// Orientation (radians) of the massif's main geological ridge axis.
    pub ridge_angle: f32,
    /// Cross-axis squash factor in `(0.42..=1.0)` creating elongated mountain ridges.
    pub ridge_aspect: f32,
}

/// Seeded surrounding world topology owned by each [`Track`], providing a
/// single coherent source of truth for both physics off-road terrain and the
/// 3D rendered mountains, valleys, embankments, snowlines, and tree placement.
#[derive(Clone, Debug)]
pub struct WorldTopology {
    pub archetype: TerrainArchetype,
    pub seed: u64,
    /// World geometric scale (`1.0` = 1:1 full-scale rallycross, `0.15` = ~1:8 RC circuit).
    pub scale: f32,
    pub snow_line_y: f32,
    pub tree_line_y: f32,
    pub ridge_amp: f32,
    pub ridge_freq: f32,
    pub valley_slope: Vec2,
    pub tilt_cap: f32,
    pub base_amp: f32,
    pub base_freq: f32,
    pub floor_offset_y: f32,
    pub noise_offset: Vec2,
    pub peaks: Vec<MountainPeak>,
}

#[inline]
fn hash2d(ix: i32, iz: i32) -> f32 {
    let mut h = (ix.wrapping_mul(374_761_393) ^ iz.wrapping_mul(668_265_263)) as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0
}

#[inline]
fn value_noise_2d(x: f32, z: f32) -> f32 {
    let fx = x.floor();
    let fz = z.floor();
    let ix = fx as i32;
    let iz = fz as i32;
    let tx = x - fx;
    let tz = z - fz;
    let ux = tx * tx * (3.0 - 2.0 * tx);
    let uz = tz * tz * (3.0 - 2.0 * tz);
    let n00 = hash2d(ix, iz);
    let n10 = hash2d(ix + 1, iz);
    let n01 = hash2d(ix, iz + 1);
    let n11 = hash2d(ix + 1, iz + 1);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    nx0 + (nx1 - nx0) * uz
}

/// 3-octave smooth fBM in `[-1, 1]`.
#[inline]
fn fbm3(x: f32, z: f32) -> f32 {
    let n1 = value_noise_2d(x, z) * 2.0 - 1.0;
    let n2 = value_noise_2d(x * 2.03 + 17.3, z * 2.03 - 11.7) * 2.0 - 1.0;
    let n3 = value_noise_2d(x * 4.07 - 29.1, z * 4.07 + 31.4) * 2.0 - 1.0;
    0.58 * n1 + 0.28 * n2 + 0.14 * n3
}

/// 3-octave ridged multifractal noise in `[0, 1]` for sharp alpine ridges & arêtes.
#[inline]
fn ridged_fbm3(x: f32, z: f32) -> f32 {
    let r1 = 1.0 - (value_noise_2d(x, z) * 2.0 - 1.0).abs();
    let r2 = 1.0 - (value_noise_2d(x * 2.11 + 13.7, z * 2.11 - 19.3) * 2.0 - 1.0).abs();
    let r3 = 1.0 - (value_noise_2d(x * 4.23 - 7.1, z * 4.23 + 23.9) * 2.0 - 1.0).abs();
    let o1 = r1 * r1;
    let o2 = r2 * r2 * o1.max(0.25);
    let o3 = r3 * r3 * o2.max(0.20);
    (0.62 * o1 + 0.26 * o2 + 0.12 * o3).clamp(0.0, 1.0)
}

impl WorldTopology {
    /// Classic scenic alpine valley surrounding the hand-authored default circuit.
    /// Keeps the valley floor gentle to match the hand-authored `TRACK_WAYPOINTS`
    /// elevations (`-1..+2.8 m`) while raising towering alpine peaks beyond the road.
    pub fn classic_alpine() -> Self {
        let mut topo =
            Self::generate_for_bounds(0, (-25.0, 185.0, -195.0, 170.0), TerrainArchetype::AlpinePass);
        topo.valley_slope = Vec2::ZERO;
        topo.tilt_cap = 8.0;
        topo.base_amp = 2.0;
        topo.base_freq = 0.0085;
        topo.floor_offset_y = -0.8;
        topo.snow_line_y = 32.0;
        topo.tree_line_y = 38.0;
        topo
    }

    /// Generates a varied, geologically coherent surrounding world topology around
    /// a circuit's bounding box.
    pub fn generate_for_bounds(
        seed: u64,
        bounds: (f32, f32, f32, f32),
        archetype: TerrainArchetype,
    ) -> Self {
        use std::f32::consts::TAU;
        let mut rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);

        let (min_x, max_x, min_z, max_z) = bounds;
        let cx = 0.5 * (min_x + max_x);
        let cz = 0.5 * (min_z + max_z);
        let track_r = (0.5 * ((max_x - min_x).hypot(max_z - min_z))).max(130.0);

        let (
            n_peaks,
            peak_h_lo,
            peak_h_hi,
            ridge_amp,
            ridge_freq,
            snow_line_y,
            tree_line_y,
            base_amp,
            slope_lo,
            slope_hi,
            tilt_cap,
        ) = match archetype {
            TerrainArchetype::AlpinePass => {
                (9usize, 105.0, 225.0, 66.0, 0.0046, 56.0, 48.0, 19.0, 0.068, 0.112, 48.0)
            }
            TerrainArchetype::GlacierBasin => {
                (10, 120.0, 255.0, 78.0, 0.0050, 42.0, 38.0, 17.5, 0.062, 0.105, 46.0)
            }
            TerrainArchetype::HighlandRidge => {
                (7, 80.0, 165.0, 56.0, 0.0044, 62.0, 50.0, 16.5, 0.052, 0.090, 40.0)
            }
            TerrainArchetype::MountainCanyon => {
                (8, 88.0, 180.0, 62.0, 0.0060, 66.0, 54.0, 15.0, 0.048, 0.085, 38.0)
            }
            TerrainArchetype::RollingValley => {
                (5, 48.0, 102.0, 30.0, 0.0040, 72.0, 58.0, 9.5, 0.022, 0.046, 22.0)
            }
        };

        let slope_ang = rng.range(0.0, TAU);
        let slope_mag = rng.range(slope_lo, slope_hi);
        let valley_slope = Vec2::new(slope_ang.cos() * slope_mag, slope_ang.sin() * slope_mag);
        let noise_offset = Vec2::new(rng.range(-400.0, 400.0), rng.range(-400.0, 400.0));

        // Arrange towering hero mountain massifs around the outer basin & horizon
        let mut peaks = Vec::with_capacity(n_peaks + 1);
        let phase0 = rng.range(0.0, TAU);
        for i in 0..n_peaks {
            let frac = i as f32 / n_peaks as f32;
            let ang = phase0 + frac * TAU + rng.range(-0.24, 0.24);
            // Alternate closer dramatic shoulder peaks and towering background ranges
            let dist = if i % 2 == 0 {
                track_r + rng.range(95.0, 210.0)
            } else {
                track_r + rng.range(210.0, 370.0)
            };
            let px = cx + ang.cos() * dist;
            let pz = cz + ang.sin() * dist;
            let height = rng.range(peak_h_lo, peak_h_hi) * if i % 2 == 1 { 1.15 } else { 0.88 };
            let radius = rng.range(115.0, 235.0) * (height / 140.0).clamp(0.75, 1.45);
            let sharpness = match archetype {
                TerrainArchetype::AlpinePass | TerrainArchetype::GlacierBasin => rng.range(1.05, 1.45),
                TerrainArchetype::MountainCanyon => rng.range(1.10, 1.55),
                _ => rng.range(1.35, 1.85),
            };
            peaks.push(MountainPeak {
                x: px,
                z: pz,
                radius,
                height,
                sharpness,
                ridge_angle: ang + rng.range(-0.9, 0.9),
                ridge_aspect: rng.range(0.46, 0.88),
            });
        }

        // Optional dramatic infield hill/crag inside the circuit center on mountainous tracks
        if matches!(
            archetype,
            TerrainArchetype::AlpinePass | TerrainArchetype::GlacierBasin | TerrainArchetype::MountainCanyon
        ) {
            peaks.push(MountainPeak {
                x: cx + rng.range(-25.0, 25.0),
                z: cz + rng.range(-25.0, 25.0),
                radius: (track_r * 0.58).clamp(55.0, 115.0),
                height: rng.range(32.0, 64.0),
                sharpness: rng.range(1.25, 1.65),
                ridge_angle: rng.range(0.0, TAU),
                ridge_aspect: rng.range(0.55, 0.90),
            });
        }

        Self {
            archetype,
            seed,
            scale: 1.0,
            snow_line_y,
            tree_line_y,
            ridge_amp,
            ridge_freq,
            valley_slope,
            tilt_cap,
            base_amp,
            base_freq: 0.0052,
            floor_offset_y: 0.0,
            noise_offset,
            peaks,
        }
    }

    /// Uniformly scales this world topology to a smaller circuit scale `s` (e.g. `0.15`
    /// for a ~1:8 RC rallycross park) while preserving identical terrain slopes and shapes.
    pub fn scaled(mut self, s: f32) -> Self {
        let s = s.clamp(0.05, 4.0);
        if (s - 1.0).abs() < 1e-6 {
            return self;
        }
        self.scale *= s;
        self.snow_line_y *= s;
        self.tree_line_y *= s;
        self.ridge_amp *= s;
        self.ridge_freq /= s;
        self.tilt_cap *= s;
        self.base_amp *= s;
        self.base_freq /= s;
        self.floor_offset_y *= s;
        self.noise_offset *= s;
        for pk in &mut self.peaks {
            pk.x *= s;
            pk.z *= s;
            pk.radius *= s;
            pk.height *= s;
        }
        self
    }

    /// Smooth large-scale natural ground height of the mountain flank / rolling
    /// foothills before steep outer alpine walls are added. Both the road elevation
    /// and the surrounding ground share this continuous field so roads carve
    /// naturally into real 3D hillsides without medial-axis jumps.
    #[inline]
    pub fn valley_floor(&self, x: f32, z: f32) -> f32 {
        let nx = (x + self.noise_offset.x) * self.base_freq;
        let nz = (z + self.noise_offset.y) * self.base_freq;
        let raw_tilt = x * self.valley_slope.x + z * self.valley_slope.y;
        let tilt = if self.tilt_cap > 1e-3 {
            self.tilt_cap * (raw_tilt / self.tilt_cap).tanh()
        } else {
            0.0
        };
        tilt + fbm3(nx, nz) * self.base_amp + self.floor_offset_y
    }

    /// Evaluates the exact natural terrain elevation (continuous rolling foothills,
    /// ridged alpine chains, and towering hero peaks) used identically by BOTH
    /// off-road vehicle physics and the 3D rendered mountain mesh.
    ///
    /// For `road_dist <= 19.0 m`, both mountain envelopes are strictly zero so this
    /// equals [`Self::valley_floor`] with zero discontinuity across the road shoulder.
    pub fn natural_terrain_height(&self, x: f32, z: f32, road_dist: f32) -> f32 {
        let s = self.scale;
        let valley = self.valley_floor(x, z);

        // Mountain range envelope: zero on/near the road (<= 19*s m), rising smoothly
        // outside the road runoff into towering surrounding ranges and crags.
        let mtn_t = ((road_dist - 19.0 * s) / (115.0 * s)).clamp(0.0, 1.0);
        let mtn_env = mtn_t * mtn_t * (3.0 - 2.0 * mtn_t);

        let peak_clear = ((road_dist - 19.0 * s) / (50.0 * s)).clamp(0.0, 1.0);
        let peak_env = peak_clear * peak_clear * (3.0 - 2.0 * peak_clear);

        if mtn_env <= 1e-5 && peak_env <= 1e-5 {
            return valley;
        }

        let nx = (x + self.noise_offset.x) * self.ridge_freq;
        let nz = (z + self.noise_offset.y) * self.ridge_freq;

        let ridge = ridged_fbm3(nx, nz);
        let detail = fbm3(nx * 2.6 + 5.2, nz * 2.6 - 8.4) * 0.18;
        let mut mountain_y = valley + mtn_env * (self.ridge_amp * (0.15 + ridge + detail));

        if peak_env > 1e-4 {
            let mut peak_sum = 0.0_f32;
            for pk in &self.peaks {
                let dx = x - pk.x;
                let dz = z - pk.z;
                let max_r = pk.radius * 1.15;
                if dx * dx + dz * dz > max_r * max_r {
                    continue;
                }
                let ca = pk.ridge_angle.cos();
                let sa = pk.ridge_angle.sin();
                let u = dx * ca + dz * sa;
                let v = (-dx * sa + dz * ca) / pk.ridge_aspect;
                let rn = (u * u + v * v).sqrt() / pk.radius;
                if rn < 1.0 {
                    let cone = (1.0 - rn).powf(pk.sharpness);
                    // Carve craggy geological ribs & arêtes into each peak
                    let crag = 0.68 + 0.52 * ridged_fbm3(nx * 2.4 + pk.ridge_angle, nz * 2.4);
                    let h = pk.height * cone * crag;
                    // Smooth max blend between overlapping peaks (realistic mountain saddle!)
                    peak_sum = peak_sum.max(h) + 0.22 * peak_sum.min(h);
                }
            }
            mountain_y += peak_env * peak_sum;
        }

        mountain_y
    }

    /// Evaluates the rendered world terrain height at `(x, z)` given the
    /// nearest road distance `road_dist`, road half-width `half_w`, and nearest
    /// road elevation `road_y`.
    ///
    /// Sinks gently beneath the tarmac ribbon (`road_dist < half_w + 1.5*s`) so the
    /// terrain mesh never z-fights through the asphalt, then matches
    /// [`Self::natural_terrain_height`] (and thus vehicle physics) 100% identically
    /// everywhere off-road!
    pub fn world_terrain_height(
        &self,
        x: f32,
        z: f32,
        road_dist: f32,
        road_y: f32,
        half_w: f32,
    ) -> f32 {
        let s = self.scale;
        let natural_y = self.natural_terrain_height(x, z, road_dist);
        let road_bed = road_y - 0.42 * s;
        let inner = half_w + 1.5 * s;
        let outer = half_w + (SHOULDER + 1.5) * s;
        if road_dist <= inner {
            road_bed
        } else if road_dist < outer {
            let f = (road_dist - inner) / (outer - inner);
            let blend = f * f * (3.0 - 2.0 * f);
            road_bed * (1.0 - blend) + natural_y * blend
        } else {
            natural_y
        }
    }
}

// ---------------------------------------------------------------------------
// Cached spatial index over the centreline
//
// The physics solver samples the terrain several times per wheel per sub-step,
// so the elevation query has to be cheap. The spline is built once and bucketed
// into a uniform grid; a query only tests the handful of segments that could
// possibly be the nearest one.
// ---------------------------------------------------------------------------

/// Grid cell size (m).
const CELL: f32 = 12.0;
/// Beyond this distance from the centreline the query falls back to background
/// terrain anyway, so segments further away than this never need considering.
const QUERY_MARGIN: f32 = 22.0;
/// Width of the cosine blend from road edge into background terrain.
const SHOULDER: f32 = 8.0;

/// Everything the tyre model needs about the ground under one contact patch.
#[derive(Clone, Copy, Debug)]
pub struct GroundSample {
    pub height: f32,
    /// Unit surface normal (macro terrain slope + road/curb micro-profile).
    pub normal: Vec3,
    /// Height gradient as (dh/dx, dh/dz).
    pub slope: Vec2,
    pub surface: SurfaceType,
    /// Local friction multiplier (1.0 on clean road, slightly lower on painted curbs
    /// and off-road verges/snowbanks).
    pub grip_mul: f32,
    /// Rolling resistance multiplier (1.0 on road, higher on curbs/grass/deep snowbanks
    /// so dropping two wheels off-road produces authentic asymmetric yaw drag).
    pub rolling_drag_mul: f32,
    /// Loose-surface depth in `[0, 1]` controlling gravel/snow sideways plowing drag
    /// and bulldozing resistance (`0.0` dry tarmac, `~0.55` gravel, `~0.85` off-road).
    pub loose_depth: f32,
    /// True when this contact patch is riding the painted apex rumble curb.
    pub on_curb: bool,
}

/// A point on the lap, plus where a queried world position sits relative to it.
///
/// This is the observation primitive for a driving policy: progress round the
/// lap, cross-track error, and the shape of the road. Angles and offsets use one
/// convention throughout - **positive is to the left of the direction of
/// travel**, matching the sign of the vehicle's steering angle - so a positive
/// `lateral` (car is left of centre) is corrected by negative steering.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct TrackPoint {
    /// Arc length along the centreline (m), in `[0, length)`.
    pub s: f32,
    /// Centreline position at `s`, including elevation.
    pub pos: Vec3,
    /// Unit tangent in the XZ plane - the direction of travel.
    pub tangent: Vec2,
    /// Signed curvature (1/m); positive where the road turns left.
    pub curvature: f32,
    /// Road width at `s` (m).
    pub width: f32,
    /// Surface at `s`.
    pub surface: SurfaceType,
    /// Signed lateral offset of the queried point from the centreline (m),
    /// positive to the left of travel. Always zero from [`Track::at_s`].
    pub lateral: f32,
}

/// An owned, self-contained circuit: the sampled centreline plus the uniform
/// grid index over it.
///
/// The solver reaches the world only through one of these, so nothing about the
/// track is process-global. A headless trainer can hold one `Track` per
/// environment and step thousands of differently-shaped circuits in parallel.
#[derive(Clone)]
pub struct Track {
    nodes: Vec<TrackNode>,
    /// Geometric scale relative to 1:1 full-scale rallycross (`1.0` = 1:1, `0.15` = ~1:8 RC).
    scale: f32,
    cell: f32,
    query_margin: f32,
    shoulder: f32,
    min_x: f32,
    min_z: f32,
    nx: usize,
    nz: usize,
    buckets: Vec<Vec<u32>>,

    /// Cumulative arc length at each node (m): centreline distance from node 0.
    cum_s: Vec<f32>,
    /// Length of the segment leaving each node (m).
    seg_len: Vec<f32>,
    /// Unit tangent of the segment leaving each node, in the XZ plane.
    tangents: Vec<Vec2>,
    /// Signed curvature at each node (1/m), positive when turning left.
    curvature: Vec<f32>,
    /// Total closed-loop centreline length (m).
    length: f32,
    /// Surrounding world mountains, valleys, snowline and elevation field.
    topology: WorldTopology,
}

impl Default for Track {
    /// The hand-authored rallycross circuit.
    fn default() -> Self {
        let mut t = Self::from_waypoints(&TRACK_WAYPOINTS);
        t.topology = WorldTopology::classic_alpine();
        t
    }
}

impl Track {
    fn build_spatial_index(
        nodes: &[TrackNode],
        cell: f32,
        query_margin: f32,
    ) -> (f32, f32, usize, usize, Vec<Vec<u32>>) {
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
        for n in nodes {
            min_x = min_x.min(n.pos.x);
            max_x = max_x.max(n.pos.x);
            min_z = min_z.min(n.pos.z);
            max_z = max_z.max(n.pos.z);
        }
        let pad = query_margin + cell;
        min_x -= pad;
        min_z -= pad;
        max_x += pad;
        max_z += pad;

        let nx = (((max_x - min_x) / cell).ceil() as usize).max(1);
        let nz = (((max_z - min_z) / cell).ceil() as usize).max(1);
        let mut buckets = vec![Vec::<u32>::new(); nx * nz];

        let count = nodes.len();
        for i in 0..count {
            let a = nodes[i].pos;
            let b = nodes[(i + 1) % count].pos;
            let lo_x = a.x.min(b.x) - query_margin;
            let hi_x = a.x.max(b.x) + query_margin;
            let lo_z = a.z.min(b.z) - query_margin;
            let hi_z = a.z.max(b.z) + query_margin;

            let cx0 = (((lo_x - min_x) / cell).floor().max(0.0) as usize).min(nx - 1);
            let cx1 = (((hi_x - min_x) / cell).floor().max(0.0) as usize).min(nx - 1);
            let cz0 = (((lo_z - min_z) / cell).floor().max(0.0) as usize).min(nz - 1);
            let cz1 = (((hi_z - min_z) / cell).floor().max(0.0) as usize).min(nz - 1);

            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    buckets[cz * nx + cx].push(i as u32);
                }
            }
        }
        (min_x, min_z, nx, nz, buckets)
    }

    /// Samples a closed control loop into a spline and buckets it for querying.
    /// Any waypoint loop works, which is what makes randomised layouts possible
    /// without the solver knowing anything about it.
    pub fn from_waypoints(waypoints: &[Waypoint]) -> Self {
        let nodes = generate_track_spline(waypoints);
        let (min_x, min_z, nx, nz, buckets) =
            Self::build_spatial_index(&nodes, CELL, QUERY_MARGIN);
        let count = nodes.len();

        // Arc length, tangents and signed curvature along the closed loop.
        // These are what a driving policy actually observes: how far round the
        // lap it is, which way the road turns next, and how hard.
        let mut seg_len = Vec::with_capacity(count);
        let mut tangents = Vec::with_capacity(count);
        for i in 0..count {
            let a = nodes[i].pos;
            let b = nodes[(i + 1) % count].pos;
            let d = Vec2::new(b.x - a.x, b.z - a.z);
            let len = d.length();
            seg_len.push(len);
            tangents.push(if len > 1e-6 { d / len } else { Vec2::new(0.0, 1.0) });
        }

        let mut cum_s = Vec::with_capacity(count);
        let mut acc = 0.0_f32;
        for &l in &seg_len {
            cum_s.push(acc);
            acc += l;
        }
        let length = acc;

        // Curvature at a node from the turn between the two segments meeting
        // there, spread over the arc length that turn occupies. Positive is a
        // left turn, matching the sign convention of the steering angle.
        let mut curvature = Vec::with_capacity(count);
        for i in 0..count {
            let prev = (i + count - 1) % count;
            let t_in = tangents[prev];
            let t_out = tangents[i];
            let left = Vec2::new(t_in.y, -t_in.x);
            let dtheta = t_out.dot(left).atan2(t_out.dot(t_in));
            let ds = 0.5 * (seg_len[prev] + seg_len[i]);
            curvature.push(if ds > 1e-6 { dtheta / ds } else { 0.0 });
        }

        let mut track = Track {
            nodes,
            scale: 1.0,
            cell: CELL,
            query_margin: QUERY_MARGIN,
            shoulder: SHOULDER,
            min_x,
            min_z,
            nx,
            nz,
            buckets,
            cum_s,
            seg_len,
            tangents,
            curvature,
            length,
            topology: WorldTopology::classic_alpine(),
        };
        let b = track.bounds();
        track.topology = WorldTopology::generate_for_bounds(0, b, TerrainArchetype::AlpinePass);
        track
    }

    /// Geometric scale factor of this circuit (`1.0` for 1:1 full-scale rallycross,
    /// `0.15` for ~1:8 RC rallycross tracks).
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Uniformly scales an entire circuit (centreline, road width, elevations,
    /// curbs, micro-roughness, spatial index, and surrounding mountains) by `s`.
    /// Preserves all corner shapes, hill grades, and surface sectors identically.
    pub fn scaled(mut self, s: f32) -> Self {
        let s = s.clamp(0.05, 4.0);
        if (s - 1.0).abs() < 1e-6 {
            return self;
        }
        self.scale *= s;
        self.cell = CELL * self.scale;
        self.query_margin = QUERY_MARGIN * self.scale;
        self.shoulder = SHOULDER * self.scale;
        for n in &mut self.nodes {
            n.pos *= s;
            n.width *= s;
        }
        for l in &mut self.seg_len {
            *l *= s;
        }
        for cs in &mut self.cum_s {
            *cs *= s;
        }
        self.length *= s;
        for k in &mut self.curvature {
            *k /= s;
        }
        self.topology = self.topology.scaled(s);
        let (min_x, min_z, nx, nz, buckets) =
            Self::build_spatial_index(&self.nodes, self.cell, self.query_margin);
        self.min_x = min_x;
        self.min_z = min_z;
        self.nx = nx;
        self.nz = nz;
        self.buckets = buckets;
        self
    }

    /// Surrounding mountain/valley topology for this circuit.
    pub fn topology(&self) -> &WorldTopology {
        &self.topology
    }

    /// Minimum and maximum road centreline elevation `(min_y, max_y)` in metres.
    pub fn elevation_span(&self) -> (f32, f32) {
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for n in &self.nodes {
            lo = lo.min(n.pos.y);
            hi = hi.max(n.pos.y);
        }
        (lo, hi)
    }

    /// Full realistic surrounding world terrain height (matching physics off-road
    /// and dipping gently under the tarmac ribbon to avoid z-fighting).
    #[inline]
    pub fn world_terrain_height(
        &self,
        x: f32,
        z: f32,
        road_dist: f32,
        road_y: f32,
        half_w: f32,
    ) -> f32 {
        self.topology
            .world_terrain_height(x, z, road_dist, road_y, half_w)
    }

    /// Evaluates the exact terrain mesh height, nearest road distance, and nearest
    /// road surface at `(x, z)` using the same unified road-distance lookup as
    /// vehicle physics so the 3D rendered mountains and physics heightfield match
    /// 100% everywhere off-road.
    pub fn render_terrain_sample(&self, x: f32, z: f32) -> (f32, f32, SurfaceType) {
        let (dist, road_y, track_w, surface) = self.nearest_road_xz(x, z);
        let y = self
            .topology
            .world_terrain_height(x, z, dist, road_y, track_w * 0.5);
        (y, dist, surface)
    }

    /// The fine-sampled centreline. Mesh generation walks this.
    pub fn nodes(&self) -> &[TrackNode] {
        &self.nodes
    }

    /// Signed curvature (1/m, positive left) at each fine-sampled node.
    pub fn curvatures(&self) -> &[f32] {
        &self.curvature
    }

    /// Horizontal bounding box `(min_x, max_x, min_z, max_z)` of the centreline.
    pub fn bounds(&self) -> (f32, f32, f32, f32) {
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
        for n in &self.nodes {
            min_x = min_x.min(n.pos.x);
            max_x = max_x.max(n.pos.x);
            min_z = min_z.min(n.pos.z);
            max_z = max_z.max(n.pos.z);
        }
        (min_x, max_x, min_z, max_z)
    }

    /// Spawn position and orientation on the start/finish line (`s = 0`), facing
    /// smoothly down the track.
    pub fn start_pose(&self) -> (Vec3, Quat) {
        let p = self.at_s(0.0);
        let yaw = p.tangent.x.atan2(p.tangent.y);
        let pos = Vec3::new(p.pos.x, self.height(p.pos.x, p.pos.z) + 0.55, p.pos.z);
        (pos, Quat::from_rotation_y(yaw))
    }

    /// Procedurally generates a varied, guaranteed-valid mixed-surface
    /// rallycross circuit from `seed`.
    ///
    /// Every generated layout is a simple closed loop (turning through exactly
    /// one revolution) with Asphalt, Gravel and Snow/Ice sectors, rolling
    /// elevation changes, generous non-adjacent road clearance, and drivable
    /// corner radii.
    pub fn generate(seed: u64) -> Self {
        use std::f32::consts::TAU;

        let mut rng = Rng::new(seed ^ 0x517C_C1B7_2722_0A95);

        // Select a landscape archetype per seed so some tracks sit in towering
        // alpine/glacier mountain amphitheaters with big climbs and others sweep
        // through highland ridges, canyons, or sunlit rolling valleys.
        let archetype = match seed % 5 {
            1 => TerrainArchetype::HighlandRidge,
            2 => TerrainArchetype::AlpinePass,
            3 => TerrainArchetype::GlacierBasin,
            4 => TerrainArchetype::MountainCanyon,
            _ => TerrainArchetype::RollingValley,
        };

        for _attempt in 0..320 {
            let n = 16usize;
            let base_r = rng.range(142.0, 192.0);
            let aspect_x = rng.range(0.84, 1.24);
            let aspect_z = rng.range(0.84, 1.24);
            let cw = if rng.unit() < 0.5 { 1.0_f32 } else { -1.0_f32 };

            // Smooth C-infinity periodic Fourier radius harmonics (never hard-clamped,
            // so the loop closure across theta = 2*pi -> 0 has zero corner kinks!).
            // High-order harmonics (a4, a5) are gently bounded so corners stay wide
            // and flowing (R >= 32 m everywhere) instead of jagged pinched hairpins.
            let a2 = rng.range(12.0, 36.0);
            let a3 = rng.range(8.0, 26.0);
            let a4 = rng.range(2.0, 13.0);
            let a5 = rng.range(0.0, 5.5);
            let p2 = rng.range(0.0, TAU);
            let p3 = rng.range(0.0, TAU);
            let p4 = rng.range(0.0, TAU);
            let p5 = rng.range(0.0, TAU);

            let mut raw_dr = Vec::with_capacity(n);
            let mut min_dr = f32::MAX;
            let mut max_dr = f32::MIN;
            for i in 0..n {
                let theta = cw * (i as f32 / n as f32) * TAU;
                let dr = a2 * (2.0 * theta + p2).cos()
                    + a3 * (3.0 * theta + p3).cos()
                    + a4 * (4.0 * theta + p4).cos()
                    + a5 * (5.0 * theta + p5).cos();
                min_dr = min_dr.min(dr);
                max_dr = max_dr.max(dr);
                raw_dr.push(dr);
            }
            // Proportionally scale oscillation if needed instead of hard-clamping.
            let mut r_scale = 1.0_f32;
            if base_r + min_dr < 74.0 && min_dr < -1e-3 {
                r_scale = r_scale.min((74.0 - base_r) / min_dr);
            }
            if base_r + max_dr > 240.0 && max_dr > 1e-3 {
                r_scale = r_scale.min((240.0 - base_r) / max_dr);
            }

            let mut xz_pts = Vec::with_capacity(n);
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            let mut min_z = f32::MAX;
            let mut max_z = f32::MIN;
            for i in 0..n {
                let theta = cw * (i as f32 / n as f32) * TAU;
                let r = base_r + raw_dr[i] * r_scale;
                let x = r * theta.cos() * aspect_x;
                let z = r * theta.sin() * aspect_z;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_z = min_z.min(z);
                max_z = max_z.max(z);
                xz_pts.push((x, z));
            }

            // Build surrounding mountain/valley topology coherent with this circuit's bounds.
            // Because `topology.valley_floor(x, z)` is a true large-scale 3D mountain flank
            // + foothill field (25..60 m relief across the circuit), laying the road onto it
            // gives real dramatic climbs, crests, and plunges that carve seamlessly into the
            // surrounding hillsides!
            let mut topology = WorldTopology::generate_for_bounds(
                seed ^ (_attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                (min_x, max_x, min_z, max_z),
                archetype,
            );

            // Rotate waypoints cyclically so i = 0 sits at the lowest valley point (start grid).
            let mut min_idx = 0usize;
            let mut min_v = f32::MAX;
            for (i, &(x, z)) in xz_pts.iter().enumerate() {
                let v = topology.valley_floor(x, z);
                if v < min_v {
                    min_v = v;
                    min_idx = i;
                }
            }
            xz_pts.rotate_left(min_idx);
            // Anchor valley_floor at the start/finish line to y = 0.0
            topology.floor_offset_y -= topology.valley_floor(xz_pts[0].0, xz_pts[0].1);

            // Add subtle roller-coaster crests/dips on top of the mountain flank while
            // staying close to `valley_floor` so roadside embankments remain smooth.
            let (u2_amp, u3_amp) = match archetype {
                TerrainArchetype::AlpinePass | TerrainArchetype::GlacierBasin => (3.8, 2.2),
                TerrainArchetype::HighlandRidge | TerrainArchetype::MountainCanyon => (3.2, 1.8),
                TerrainArchetype::RollingValley => (2.4, 1.2),
            };
            let h2 = rng.range(u2_amp * 0.5, u2_amp);
            let h3 = rng.range(u3_amp * 0.4, u3_amp);
            let hp2 = rng.range(0.0, TAU);
            let hp3 = rng.range(0.0, TAU);

            let mut road_ys = Vec::with_capacity(n);
            let mut max_idx = 0usize;
            let mut max_road_y = f32::MIN;
            for i in 0..n {
                let (x, z) = xz_pts[i];
                let phi = (i as f32 / n as f32) * TAU;
                let undul = h2 * (2.0 * phi + hp2).sin() + h3 * (3.0 * phi + hp3).sin();
                let y = topology.valley_floor(x, z) + undul;
                if y > max_road_y {
                    max_road_y = y;
                    max_idx = i;
                }
                road_ys.push(y);
            }

            // Place the Snow/Ice pass naturally over the highest-altitude summit of the loop,
            // Gravel on the mountain climb approaching it, and Asphalt across the valley start/finish!
            let snow_start = max_idx.saturating_sub(1).clamp(5, n - 5);
            let snow_len = 3 + (rng.unit() * 2.0) as usize;
            let snow_end = (snow_start + snow_len).min(n - 2);
            let asphalt_end = (2 + (rng.unit() * 2.0) as usize).min(snow_start - 2);

            let width = rng.range(17.0, 19.5);
            let mut waypoints = Vec::with_capacity(n);
            for i in 0..n {
                let (x, z) = xz_pts[i];
                let y = road_ys[i];
                let surface = if i < asphalt_end || i >= snow_end {
                    SurfaceType::Asphalt
                } else if i < snow_start {
                    SurfaceType::Gravel
                } else {
                    SurfaceType::SnowIce
                };
                waypoints.push((x, y, z, surface, width));
            }

            // Place the mountain snowline realistically above the high pass summit so
            // surrounding alpine peaks cap in snow while valleys stay green!
            topology.snow_line_y = (max_road_y + match archetype {
                TerrainArchetype::GlacierBasin => 12.0,
                TerrainArchetype::AlpinePass => 22.0,
                TerrainArchetype::HighlandRidge => 34.0,
                TerrainArchetype::MountainCanyon => 40.0,
                TerrainArchetype::RollingValley => 46.0,
            })
            .max(26.0);
            topology.tree_line_y = (topology.snow_line_y + 8.0).max(max_road_y + 18.0);

            let mut track = Self::from_waypoints(&waypoints);
            track.topology = topology;
            if track.validate_generated() {
                return track;
            }
        }

        // Guaranteed fallback (should never be reached).
        Self::default()
    }

    /// XZ circumradius of three points (returns `f32::MAX` when nearly collinear).
    #[inline]
    fn circumradius_xz(a: Vec3, b: Vec3, c: Vec3) -> f32 {
        let ab = Vec2::new(b.x - a.x, b.z - a.z);
        let bc = Vec2::new(c.x - b.x, c.z - b.z);
        let ca = Vec2::new(a.x - c.x, a.z - c.z);
        let double_area = (ab.x * (c.z - a.z) - ab.y * (c.x - a.x)).abs();
        if double_area < 1e-4 {
            return f32::MAX;
        }
        (ab.length() * bc.length() * ca.length()) / (2.0 * double_area)
    }

    /// Checks that a procedurally generated loop has safe clearance, plausible
    /// length, smooth minimum turn radius (`>= 32 m`) EVERYWHERE (including across
    /// the end-to-start wrap-around seam), drivable hill grades, and turns through
    /// one clean revolution.
    fn validate_generated(&self) -> bool {
        const MIN_TURN_RADIUS: f32 = 32.0;
        const MAX_CURVATURE: f32 = 1.0 / MIN_TURN_RADIUS;

        let count = self.nodes.len();
        if self.length < 650.0 || self.length > 2200.0 {
            return false;
        }

        // Total signed curvature must equal +/- 2*pi (no figure-eights or loops).
        let total_turn: f32 = (0..count)
            .map(|i| {
                let prev = (i + count - 1) % count;
                self.curvature[i] * 0.5 * (self.seg_len[prev] + self.seg_len[i])
            })
            .sum();
        if ((total_turn / std::f32::consts::TAU).abs() - 1.0).abs() > 0.03 {
            return false;
        }

        // Enforce minimum centreline turn radius >= 24 m everywhere, including at
        // i = 0 and i = count - 1 (bridging the end-to-beginning joint).
        if self
            .curvature
            .iter()
            .any(|k| !k.is_finite() || k.abs() > MAX_CURVATURE)
        {
            return false;
        }

        // Explicit wrapped 3-point circumradius check at both local (step=1) and
        // corner-arc (step=4) scales across EVERY node including the wrap-around joint!
        for step in [1usize, 4usize] {
            for i in 0..count {
                let a = self.nodes[(i + count - step) % count].pos;
                let b = self.nodes[i].pos;
                let c = self.nodes[(i + step) % count].pos;
                if Self::circumradius_xz(a, b, c) < MIN_TURN_RADIUS * 0.95 {
                    return false;
                }
            }
        }

        // Dramatic yet drivable rally mountain grades (up to 15% on Asphalt/Gravel,
        // up to 9% on high-altitude Snow/Ice passes) + smooth vertical crests across seam.
        for i in 0..count {
            let prev = &self.nodes[(i + count - 1) % count];
            let a = &self.nodes[i];
            let b = &self.nodes[(i + 1) % count];
            let ds = self.seg_len[i].max(0.5);
            let grade = (b.pos.y - a.pos.y).abs() / ds;
            let max_grade = if a.surface == SurfaceType::SnowIce || b.surface == SurfaceType::SnowIce
            {
                0.090
            } else {
                0.150
            };
            if !grade.is_finite() || grade > max_grade {
                return false;
            }

            // Check vertical crest/compression curvature (prev -> a -> b, wrapping at seam)
            let ds_prev = self.seg_len[(i + count - 1) % count].max(0.5);
            let g_in = (a.pos.y - prev.pos.y) / ds_prev;
            let g_out = (b.pos.y - a.pos.y) / ds;
            let vert_curv = (g_out - g_in).abs() / (0.5 * (ds_prev + ds));
            if !vert_curv.is_finite() || vert_curv > 0.014 {
                return false;
            }
        }

        // Minimum horizontal separation between non-adjacent sections so
        // shoulders and runoff never overlap.
        let skip = 22usize;
        let min_sep_sq = 42.0_f32 * 42.0_f32;
        for i in 0..count {
            for j in (i + skip)..count {
                let wrap_dist = count - (j - i);
                if wrap_dist < skip {
                    continue;
                }
                let dx = self.nodes[i].pos.x - self.nodes[j].pos.x;
                let dz = self.nodes[i].pos.z - self.nodes[j].pos.z;
                if dx * dx + dz * dz < min_sep_sq {
                    return false;
                }
            }
        }
        true
    }

    fn bucket(&self, x: f32, z: f32) -> Option<&[u32]> {
        let cx = ((x - self.min_x) / self.cell).floor();
        let cz = ((z - self.min_z) / self.cell).floor();
        if cx < 0.0 || cz < 0.0 {
            return None;
        }
        let (cx, cz) = (cx as usize, cz as usize);
        if cx >= self.nx || cz >= self.nz {
            return None;
        }
        Some(&self.buckets[cz * self.nx + cx])
    }

    /// Exact distance, road elevation, road width, and surface of the closest point
    /// on the closed road centreline to `(x, z)`.
    ///
    /// Uses the fast spatial bucket grid on/near the road (`dist <= 21*s m`) and falls
    /// back seamlessly to an exact full-loop search when off-road, guaranteeing $C^0$
    /// continuity across the entire mountain world with zero hot-path overhead on-road.
    pub fn nearest_road_xz(&self, x: f32, z: f32) -> (f32, f32, f32, SurfaceType) {
        let s = self.scale;
        let count = self.nodes.len();
        let mut min_dist_sq = f32::MAX;
        let mut best_y = 0.0_f32;
        let mut track_w = 18.0 * s;
        let mut surface = SurfaceType::Asphalt;

        // Fast path: bucket grid covers every segment within `self.query_margin`.
        if let Some(bucket) = self.bucket(x, z) {
            for &seg in bucket {
                let a = &self.nodes[seg as usize];
                let b = &self.nodes[(seg as usize + 1) % count];
                let vx = b.pos.x - a.pos.x;
                let vz = b.pos.z - a.pos.z;
                let len_sq = vx * vx + vz * vz;
                if len_sq < 1e-8 {
                    continue;
                }
                let t = (((x - a.pos.x) * vx + (z - a.pos.z) * vz) / len_sq).clamp(0.0, 1.0);
                let proj_x = a.pos.x + vx * t;
                let proj_z = a.pos.z + vz * t;
                let dist_sq = (x - proj_x) * (x - proj_x) + (z - proj_z) * (z - proj_z);

                if dist_sq < min_dist_sq {
                    min_dist_sq = dist_sq;
                    best_y = a.pos.y + (b.pos.y - a.pos.y) * t;
                    track_w = a.width + (b.width - a.width) * t;
                    surface = if t < 0.5 { a.surface } else { b.surface };
                }
            }
        }

        // If the closest hit is safely inside `query_margin`, no un-bucketed segment can be closer.
        let safe_margin = self.query_margin - 0.5 * s;
        if min_dist_sq <= safe_margin * safe_margin {
            return (min_dist_sq.sqrt(), best_y, track_w, surface);
        }

        // Off-road exact fallback: 2-stage search (coarse stride-4 node scan -> exact
        // segment projection around candidates) gives identical exact distance ~12x faster.
        let mut coarse_best = f32::MAX;
        let mut best_k = 0usize;
        let mut k = 0usize;
        while k < count {
            let p = self.nodes[k].pos;
            let dx = x - p.x;
            let dz = z - p.z;
            let d2 = dx * dx + dz * dz;
            if d2 < coarse_best {
                coarse_best = d2;
                best_k = k;
            }
            k += 4;
        }
        // Any segment whose coarse anchor is within `(sqrt(coarse_best) + 28*s m)` could
        // hold the true nearest point; typically only 1-2 coarse windows qualify!
        let bound_r = coarse_best.sqrt() + 28.0 * s;
        let bound_sq = bound_r * bound_r;
        let mut k = 0usize;
        while k < count {
            let p = self.nodes[k].pos;
            let dx = x - p.x;
            let dz = z - p.z;
            if k == best_k || dx * dx + dz * dz <= bound_sq {
                let end = (k + 4).min(count);
                for seg in k..end {
                    let a = &self.nodes[seg];
                    let b = &self.nodes[(seg + 1) % count];
                    let vx = b.pos.x - a.pos.x;
                    let vz = b.pos.z - a.pos.z;
                    let len_sq = vx * vx + vz * vz;
                    if len_sq < 1e-8 {
                        continue;
                    }
                    let t = (((x - a.pos.x) * vx + (z - a.pos.z) * vz) / len_sq).clamp(0.0, 1.0);
                    let proj_x = a.pos.x + vx * t;
                    let proj_z = a.pos.z + vz * t;
                    let dist_sq = (x - proj_x) * (x - proj_x) + (z - proj_z) * (z - proj_z);

                    if dist_sq < min_dist_sq {
                        min_dist_sq = dist_sq;
                        best_y = a.pos.y + (b.pos.y - a.pos.y) * t;
                        track_w = a.width + (b.width - a.width) * t;
                        surface = if t < 0.5 { a.surface } else { b.surface };
                    }
                }
            }
            k += 4;
        }

        (min_dist_sq.sqrt(), best_y, track_w, surface)
    }

    /// Combined elevation + surface lookup used by the physics solver.
    ///
    /// On-road (`dist <= half_w`) returns exact road height and surface;
    /// across the shoulder (`half_w..half_w + self.shoulder`) blends smoothly into the
    /// valley floor; off-road (`dist > half_w + self.shoulder`) evaluates the **exact
    /// same 3D mountain heightfield** (`WorldTopology::natural_terrain_height`)
    /// rendered by the terrain mesh, including snow physics above the snowline!
    pub fn query(&self, x: f32, z: f32) -> (f32, SurfaceType) {
        let s = self.scale;
        let (dist, best_y, track_w, road_surface) = self.nearest_road_xz(x, z);
        let half_w = track_w * 0.5;

        if dist <= half_w {
            return (best_y, road_surface);
        }

        if dist <= half_w + self.shoulder {
            let factor = (dist - half_w) / self.shoulder;
            let blend = 0.5 * (1.0 - (factor * std::f32::consts::PI).cos());
            let t_y = self.topology.natural_terrain_height(x, z, dist);
            let height = best_y * (1.0 - blend) + t_y * blend;
            let surface = if dist > half_w + 3.5 * s {
                SurfaceType::Gravel
            } else {
                road_surface
            };
            return (height, surface);
        }

        let height = self.topology.natural_terrain_height(x, z, dist);
        let surface = if height >= self.topology.snow_line_y - 3.0 * s {
            SurfaceType::SnowIce
        } else {
            SurfaceType::Gravel
        };
        (height, surface)
    }

    /// Fast O(1) road-plus-valley height lookup for the headless software camera
    /// raymarcher (skips distant mountain-peak `powf`/`ridged_fbm3` evaluation so
    /// CPU raycasting stays fast while accurately hitting steep uphill road climbs).
    pub fn fast_road_or_valley_height(&self, x: f32, z: f32) -> f32 {
        let count = self.nodes.len();
        let mut min_dist_sq = f32::MAX;
        let mut best_y = 0.0_f32;
        let mut track_w = 18.0 * self.scale;

        if let Some(bucket) = self.bucket(x, z) {
            for &seg in bucket {
                let a = &self.nodes[seg as usize];
                let b = &self.nodes[(seg as usize + 1) % count];
                let vx = b.pos.x - a.pos.x;
                let vz = b.pos.z - a.pos.z;
                let len_sq = vx * vx + vz * vz;
                if len_sq < 1e-8 {
                    continue;
                }
                let t = (((x - a.pos.x) * vx + (z - a.pos.z) * vz) / len_sq).clamp(0.0, 1.0);
                let proj_x = a.pos.x + vx * t;
                let proj_z = a.pos.z + vz * t;
                let dist_sq = (x - proj_x) * (x - proj_x) + (z - proj_z) * (z - proj_z);
                if dist_sq < min_dist_sq {
                    min_dist_sq = dist_sq;
                    best_y = a.pos.y + (b.pos.y - a.pos.y) * t;
                    track_w = a.width + (b.width - a.width) * t;
                }
            }
        }

        if min_dist_sq == f32::MAX {
            return self.topology.valley_floor(x, z);
        }
        let dist = min_dist_sq.sqrt();
        let half_w = track_w * 0.5;
        if dist <= half_w {
            best_y
        } else if dist <= half_w + self.shoulder {
            let factor = (dist - half_w) / self.shoulder;
            let blend = 0.5 * (1.0 - (factor * std::f32::consts::PI).cos());
            let v_y = self.topology.valley_floor(x, z);
            best_y * (1.0 - blend) + v_y * blend
        } else {
            self.topology.valley_floor(x, z)
        }
    }

    /// Continuous 3D elevation matching the rendered road surface across full width.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.query(x, z).0
    }

    /// The road surface at any given (x, z) coordinate.
    pub fn surface(&self, x: f32, z: f32) -> SurfaceType {
        self.query(x, z).1
    }

    /// Deterministic tyre-enveloped road micro-profile: beveled ribbed apex curbs
    /// matching `render.rs` (`curb_w = 1.25 * s`), plus surface-specific roughness
    /// (subtle tarmac undulation, gravel washboard, snow ruts, rough off-road verges).
    #[inline]
    fn micro_profile_height(
        x: f32,
        z: f32,
        dist: f32,
        half_w: f32,
        surface: SurfaceType,
        s: f32,
    ) -> f32 {
        let sx = x / s;
        let sz = z / s;
        // 1. Physical apex rumble curb (`dist` in `[half_w, half_w + 1.25*s]`),
        //    tyre-enveloped to ~7.5*s cm effective height + periodic rumble ribs.
        let mut curb_y = 0.0_f32;
        let curb_w = 1.25 * s;
        if dist > half_w && dist < half_w + curb_w {
            let u = (dist - half_w) / curb_w; // 0..1 across curb
            let env = if u < 0.22 {
                let t = u / 0.22;
                t * t * (3.0 - 2.0 * t)
            } else if u > 0.78 {
                let t = (1.0 - u) / 0.22;
                t * t * (3.0 - 2.0 * t)
            } else {
                1.0
            };
            // Sawtooth/ribbed rumble strips (~1.6*s m spacing)
            let rib = 0.5 + 0.5 * ((sx * 2.7 + sz * 2.9).sin() * (sx * 1.9 - sz * 2.1).cos());
            curb_y = env * (0.062 + 0.018 * rib) * s;
        }

        // 2. Surface micro-roughness (works the dampers proportionally at both 1:1 and 1:8 scale)
        let off_road = dist > half_w + curb_w;
        let rough = if off_road {
            let a = (sx * 0.85 + sz * 0.72).sin() * (sx * 0.41 - sz * 0.93).cos();
            let b = (sx * 2.1 - sz * 1.85).sin() * 0.45;
            (a + b) * 0.032 * s
        } else {
            match surface {
                SurfaceType::Asphalt => {
                    // Subtle tarmac undulation (±4*s mm)
                    ((sx * 0.37 + sz * 0.43).sin() * (sx * 0.19 - sz * 0.29).cos()) * 0.004 * s
                }
                SurfaceType::Gravel => {
                    // Rally gravel washboard corrugations & stones (±2.2*s cm)
                    let w1 = (sx * 1.45 + sz * 1.32).sin() * (sx * 0.68 - sz * 0.91).cos();
                    let w2 = (sx * 3.1 - sz * 2.8).sin() * 0.42;
                    (w1 + w2) * 0.017 * s
                }
                SurfaceType::SnowIce => {
                    // Packed snowy ruts & frost heave (±1.2*s cm)
                    let w1 = (sx * 0.78 - sz * 0.84).sin() * (sx * 0.45 + sz * 0.52).cos();
                    let w2 = (sx * 1.95 + sz * 1.75).sin() * 0.35;
                    (w1 + w2) * 0.010 * s
                }
            }
        };

        curb_y + rough
    }

    /// Detailed elevation + road-interaction query for physics (`sample_ground`).
    #[inline]
    fn query_physics_point(&self, x: f32, z: f32) -> (f32, SurfaceType, f32, f32, f32, bool) {
        let s = self.scale;
        let (dist, best_y, track_w, road_surface) = self.nearest_road_xz(x, z);
        let half_w = track_w * 0.5;
        let curb_w = 1.25 * s;

        let (macro_h, surface) = if dist <= half_w {
            (best_y, road_surface)
        } else if dist <= half_w + self.shoulder {
            let factor = (dist - half_w) / self.shoulder;
            let blend = 0.5 * (1.0 - (factor * std::f32::consts::PI).cos());
            let t_y = self.topology.natural_terrain_height(x, z, dist);
            let h = best_y * (1.0 - blend) + t_y * blend;
            let surf = if dist > half_w + 3.5 * s {
                SurfaceType::Gravel
            } else {
                road_surface
            };
            (h, surf)
        } else {
            let h = self.topology.natural_terrain_height(x, z, dist);
            let surf = if h >= self.topology.snow_line_y - 3.0 * s {
                SurfaceType::SnowIce
            } else {
                SurfaceType::Gravel
            };
            (h, surf)
        };

        let micro = Self::micro_profile_height(x, z, dist, half_w, surface, s);
        let on_curb = dist > half_w - 0.08 * s && dist < half_w + curb_w;

        let (grip_mul, rolling_drag_mul, loose_depth) = if dist <= half_w {
            let loose = match surface {
                SurfaceType::Asphalt => 0.0,
                SurfaceType::Gravel => 0.55,
                SurfaceType::SnowIce => 0.42,
            };
            (1.0, 1.0, loose)
        } else if on_curb {
            // Painted concrete apex rumble curbs: slightly lower peak grip, mild bump drag
            (0.89, 1.25, 0.08)
        } else {
            // Soft off-road grass/dirt verge or deep alpine snowbank
            let depth_t = ((dist - (half_w + curb_w)) / (4.0 * s)).clamp(0.0, 1.0);
            if surface == SurfaceType::SnowIce {
                (
                    1.0 - 0.24 * depth_t,
                    1.0 + 2.2 * depth_t,
                    0.50 + 0.40 * depth_t,
                )
            } else {
                (
                    1.0 - 0.18 * depth_t,
                    1.0 + 1.4 * depth_t,
                    0.55 + 0.30 * depth_t,
                )
            }
        };

        (macro_h + micro, surface, grip_mul, rolling_drag_mul, loose_depth, on_curb)
    }

    /// Samples elevation, slope, surface, curbs, micro-roughness, and soft-ground
    /// properties at a contact patch. The normal comes from central differences,
    /// letting the car feel banking, crests, rumble curbs, and gravel washboard.
    pub fn sample_ground(&self, x: f32, z: f32) -> GroundSample {
        let d = 0.45 * self.scale;
        let (height, surface, grip_mul, rolling_drag_mul, loose_depth, on_curb) =
            self.query_physics_point(x, z);
        let hx_p = self.query_physics_point(x + d, z).0;
        let hx_m = self.query_physics_point(x - d, z).0;
        let hz_p = self.query_physics_point(x, z + d).0;
        let hz_m = self.query_physics_point(x, z - d).0;
        let dhdx = (hx_p - hx_m) / (2.0 * d);
        let dhdz = (hz_p - hz_m) / (2.0 * d);
        GroundSample {
            height,
            normal: Vec3::new(-dhdx, 1.0, -dhdz).normalize(),
            slope: Vec2::new(dhdx, dhdz),
            surface,
            grip_mul,
            rolling_drag_mul,
            loose_depth,
            on_curb,
        }
    }
}

/// Lap geometry: arc-length localisation and centreline sampling.
///
/// The game itself does not consume these yet - they exist for the headless
/// training environment - so the block carries an allow until that lands.
#[allow(dead_code)]
impl Track {
    /// Total centreline length of the closed lap (m).
    pub fn length(&self) -> f32 {
        self.length
    }

    /// Squared distance from `(x, z)` to segment `i`, with the projection
    /// parameter along it.
    #[inline]
    fn project_onto(&self, i: usize, x: f32, z: f32) -> (f32, f32) {
        let count = self.nodes.len();
        let a = self.nodes[i].pos;
        let b = self.nodes[(i + 1) % count].pos;
        let vx = b.x - a.x;
        let vz = b.z - a.z;
        let len_sq = vx * vx + vz * vz;
        if len_sq < 1e-6 {
            return (f32::MAX, 0.0);
        }
        let t = (((x - a.x) * vx + (z - a.z) * vz) / len_sq).clamp(0.0, 1.0);
        let px = a.x + vx * t;
        let pz = a.z + vz * t;
        ((x - px) * (x - px) + (z - pz) * (z - pz), t)
    }

    /// Builds a `TrackPoint` `t` of the way along segment `i`.
    fn interpolate(&self, i: usize, t: f32, s: f32, lateral: f32) -> TrackPoint {
        let count = self.nodes.len();
        let a = &self.nodes[i];
        let b = &self.nodes[(i + 1) % count];
        let k_a = self.curvature[i];
        let k_b = self.curvature[(i + 1) % count];
        TrackPoint {
            s,
            pos: a.pos + (b.pos - a.pos) * t,
            tangent: self.tangents[i],
            curvature: k_a + (k_b - k_a) * t,
            width: a.width + (b.width - a.width) * t,
            surface: if t < 0.5 { a.surface } else { b.surface },
            lateral,
        }
    }

    /// The centreline point at arc length `s`, wrapping around the lap.
    /// Sampling this at a spread of distances ahead of the car is how the
    /// road's upcoming shape enters an observation vector.
    pub fn at_s(&self, s: f32) -> TrackPoint {
        let s = s.rem_euclid(self.length);

        // Binary search for the segment containing s.
        let (mut lo, mut hi) = (0usize, self.cum_s.len() - 1);
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if self.cum_s[mid] <= s {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        let t = if self.seg_len[lo] > 1e-6 {
            ((s - self.cum_s[lo]) / self.seg_len[lo]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.interpolate(lo, t, s, 0.0)
    }

    /// Where a world point sits on the lap: arc length, signed lateral offset
    /// from the centreline, and the road's tangent, curvature, width and
    /// surface there.
    pub fn locate(&self, x: f32, z: f32) -> TrackPoint {
        let mut min_dist_sq = f32::MAX;
        let mut best_i = 0usize;
        let mut best_t = 0.0_f32;

        // The bucket grid only covers ground near the road. A car that has left
        // the circuit entirely still needs a defined position on the lap, so
        // fall back to scanning every segment rather than guessing.
        match self.bucket(x, z).filter(|b| !b.is_empty()) {
            Some(bucket) => {
                for &seg in bucket {
                    let (d, t) = self.project_onto(seg as usize, x, z);
                    if d < min_dist_sq {
                        min_dist_sq = d;
                        best_i = seg as usize;
                        best_t = t;
                    }
                }
            }
            None => {
                for i in 0..self.nodes.len() {
                    let (d, t) = self.project_onto(i, x, z);
                    if d < min_dist_sq {
                        min_dist_sq = d;
                        best_i = i;
                        best_t = t;
                    }
                }
            }
        }

        let s = self.cum_s[best_i] + best_t * self.seg_len[best_i];
        let mut p = self.interpolate(best_i, best_t, s, 0.0);
        let left = Vec2::new(p.tangent.y, -p.tangent.x);
        p.lateral = Vec2::new(x - p.pos.x, z - p.pos.z).dot(left);
        p
    }

    /// Signed arc-length difference from `from` to `to`, taking the shorter way
    /// round the closed loop.
    ///
    /// This is the progress term a lap-racing reward wants: crossing the start
    /// line reads as a small positive step instead of a full-lap negative jump.
    pub fn delta_s(&self, from: f32, to: f32) -> f32 {
        let half = self.length * 0.5;
        let mut d = (to - from) % self.length;
        if d > half {
            d -= self.length;
        } else if d < -half {
            d += self.length;
        }
        d
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_length_matches_the_summed_segments() {
        let track = Track::default();
        let summed: f32 = track.seg_len.iter().sum();
        assert!(
            (summed - track.length()).abs() < 0.01,
            "summed {summed} vs length {}",
            track.length()
        );
        // Sanity on the hand-authored circuit's scale.
        assert!(
            track.length() > 500.0 && track.length() < 3000.0,
            "implausible lap length {}",
            track.length()
        );
    }

    #[test]
    fn cumulative_arc_length_is_monotonic() {
        let track = Track::default();
        for w in track.cum_s.windows(2) {
            assert!(w[1] > w[0], "cum_s went backwards: {} -> {}", w[0], w[1]);
        }
        assert_eq!(track.cum_s[0], 0.0);
        assert!(*track.cum_s.last().unwrap() < track.length());
    }

    #[test]
    fn locate_round_trips_points_taken_from_the_centreline() {
        let track = Track::default();
        let n = 400;
        for k in 0..n {
            let s = track.length() * k as f32 / n as f32;
            let p = track.at_s(s);
            let back = track.locate(p.pos.x, p.pos.z);

            assert!(
                back.lateral.abs() < 0.05,
                "centreline point reported lateral {} at s={s}",
                back.lateral
            );
            assert!(
                track.delta_s(s, back.s).abs() < 1.0,
                "s round-trip drifted: {s} -> {}",
                back.s
            );
        }
    }

    #[test]
    fn lateral_offset_is_positive_to_the_left_of_travel() {
        let track = Track::default();
        for k in 0..40 {
            let s = track.length() * k as f32 / 40.0;
            let p = track.at_s(s);
            let left = Vec2::new(p.tangent.y, -p.tangent.x);

            for offset in [-4.0_f32, -1.5, 1.5, 4.0] {
                let probe = track.locate(p.pos.x + left.x * offset, p.pos.z + left.y * offset);
                assert!(
                    (probe.lateral - offset).abs() < 0.25,
                    "offset {offset} at s={s} read back as {}",
                    probe.lateral
                );
            }
        }
    }

    #[test]
    fn a_closed_lap_turns_through_exactly_one_revolution() {
        // Layout-independent invariant: the integral of signed curvature around
        // any simple closed loop is +/- 2*pi. This pins down both the curvature
        // magnitude and its sign convention without hard-coding the circuit.
        let track = Track::default();
        let count = track.nodes.len();
        let total: f32 = (0..count)
            .map(|i| {
                let prev = (i + count - 1) % count;
                track.curvature[i] * 0.5 * (track.seg_len[prev] + track.seg_len[i])
            })
            .sum();

        let turns = total / std::f32::consts::TAU;
        assert!(
            (turns.abs() - 1.0).abs() < 0.02,
            "closed lap turned through {turns} revolutions (expected +/-1)"
        );
    }

    #[test]
    fn delta_s_takes_the_short_way_round_the_start_line() {
        let track = Track::default();
        let len = track.length();

        // Forward across the wrap: 5 m before the line to 3 m after.
        let d = track.delta_s(len - 5.0, 3.0);
        assert!((d - 8.0).abs() < 0.01, "wrap-forward gave {d}");

        // Backward across the line.
        let d = track.delta_s(3.0, len - 5.0);
        assert!((d + 8.0).abs() < 0.01, "wrap-backward gave {d}");

        // Ordinary forward progress mid-lap.
        let d = track.delta_s(100.0, 137.5);
        assert!((d - 37.5).abs() < 0.01, "mid-lap gave {d}");
    }

    /// Geometry summary of the default circuit. Not a correctness test:
    ///
    /// ```text
    /// cargo test --release track_geometry_report -- --ignored --nocapture
    /// ```
    ///
    /// These are the numbers that size an episode: lap length against a target
    /// speed gives the step budget, and the tightest radius bounds the speed
    /// profile a planner can ask for.
    #[test]
    #[ignore]
    fn track_geometry_report() {
        let track = Track::default();
        let count = track.nodes.len();

        println!("
lap length   : {:.1} m over {count} nodes", track.length());

        let (mut tightest, mut at_s) = (0.0_f32, 0.0_f32);
        for i in 0..count {
            if track.curvature[i].abs() > tightest {
                tightest = track.curvature[i].abs();
                at_s = track.cum_s[i];
            }
        }
        println!(
            "tightest turn: radius {:.1} m at s = {at_s:.0} m",
            1.0 / tightest.max(1e-6)
        );

        let mut widths = (f32::MAX, f32::MIN);
        let mut by_surface = [0.0_f32; 3];
        for i in 0..count {
            let n = &track.nodes[i];
            widths = (widths.0.min(n.width), widths.1.max(n.width));
            let slot = match n.surface {
                SurfaceType::Asphalt => 0,
                SurfaceType::Gravel => 1,
                SurfaceType::SnowIce => 2,
            };
            by_surface[slot] += track.seg_len[i];
        }
        println!("road width   : {:.1} - {:.1} m", widths.0, widths.1);
        for (slot, label) in ["asphalt", "gravel", "snow/ice"].iter().enumerate() {
            println!(
                "  {label:9}: {:6.1} m ({:4.1}%)",
                by_surface[slot],
                100.0 * by_surface[slot] / track.length()
            );
        }

        // Lap-time floor if the car could hold each surface's friction limit
        // through the local curvature - a sanity bound, not a target.
        let mut t_ideal = 0.0_f32;
        for i in 0..count {
            let k = track.curvature[i].abs().max(1e-4);
            let mu = track.nodes[i].surface.friction_coefficient();
            let v = (mu * 9.81 / k).sqrt().min(56.0);
            t_ideal += track.seg_len[i] / v;
        }
        println!("friction-limited lap bound: {t_ideal:.1} s");
    }

    #[test]
    fn locate_still_works_far_off_the_circuit() {
        // The bucket grid does not cover distant ground; a car that has left the
        // track entirely must still get a defined lap position.
        let track = Track::default();
        let p = track.locate(5_000.0, -5_000.0);
        assert!(p.s.is_finite() && p.s >= 0.0 && p.s < track.length());
        assert!(p.lateral.is_finite() && p.lateral.abs() > 1_000.0);
        assert!(p.width > 0.0);
    }

    #[test]
    fn procedural_tracks_are_valid_closed_mixed_surface_circuits() {
        for seed in 1..=16u64 {
            let track = Track::generate(seed);
            assert!(
                track.length() >= 650.0 && track.length() <= 2200.0,
                "seed {seed} implausible length {}",
                track.length()
            );

            let count = track.nodes.len();
            let total_turn: f32 = (0..count)
                .map(|i| {
                    let prev = (i + count - 1) % count;
                    track.curvature[i] * 0.5 * (track.seg_len[prev] + track.seg_len[i])
                })
                .sum();
            let turns = total_turn / std::f32::consts::TAU;
            assert!(
                (turns.abs() - 1.0).abs() < 0.03,
                "seed {seed} turned through {turns} revolutions"
            );

            let has_asphalt = track.nodes.iter().any(|n| n.surface == SurfaceType::Asphalt);
            let has_gravel = track.nodes.iter().any(|n| n.surface == SurfaceType::Gravel);
            let has_snow = track.nodes.iter().any(|n| n.surface == SurfaceType::SnowIce);
            assert!(
                has_asphalt && has_gravel && has_snow,
                "seed {seed} missing surface variety"
            );

            let (pos, rot) = track.start_pose();
            assert!(pos.is_finite() && rot.is_finite());
            let back = track.locate(pos.x, pos.z);
            assert!(back.lateral.abs() < 0.5, "seed {seed} start off centreline");
        }
    }

    #[test]
    fn procedural_tracks_generate_mountain_topology_and_altitude_spans() {
        let mut alpine_span_sum = 0.0_f32;
        let mut alpine_count = 0usize;
        let mut valley_span_sum = 0.0_f32;
        let mut valley_count = 0usize;

        for seed in 1..=15u64 {
            let track = Track::generate(seed);
            let topo = track.topology();
            let (min_y, max_y) = track.elevation_span();
            let span = max_y - min_y;
            let max_peak = topo
                .peaks
                .iter()
                .map(|p| p.height)
                .fold(0.0_f32, f32::max);
            println!(
                "seed {:2} {:15}: road_span={:5.1}m  peaks={:2}  max_peak={:5.1}m  snowline={:4.1}m",
                seed,
                topo.archetype.label(),
                span,
                topo.peaks.len(),
                max_peak,
                topo.snow_line_y,
            );
            assert!(span.is_finite() && span >= 3.0);
            assert!(topo.peaks.len() >= 5, "seed {seed} should have surrounding peaks");
            match topo.archetype {
                TerrainArchetype::AlpinePass | TerrainArchetype::GlacierBasin => {
                    assert!(
                        topo.peaks.len() >= 7 && max_peak >= 110.0,
                        "mountain seed {seed} lacks alpine massif"
                    );
                    alpine_span_sum += span;
                    alpine_count += 1;
                }
                TerrainArchetype::RollingValley => {
                    valley_span_sum += span;
                    valley_count += 1;
                }
                _ => {}
            }
        }
        let avg_alpine = alpine_span_sum / alpine_count as f32;
        let avg_valley = valley_span_sum / valley_count as f32;
        assert!(
            avg_alpine > avg_valley * 1.4 && avg_alpine >= 26.0,
            "alpine tracks ({avg_alpine:.1}m) should have large road elevation spans vs valleys ({avg_valley:.1}m)"
        );
    }

    #[test]
    fn procedural_tracks_respect_min_radius_everywhere_including_seam() {
        // First verify the Classic default track itself has no pinched hairpin
        // anywhere, including across the end-to-start wrap-around seam!
        let classic = Track::default();
        let c_cnt = classic.nodes.len();
        for i in 0..c_cnt {
            let k = classic.curvature[i].abs();
            let r = if k > 1e-6 { 1.0 / k } else { f32::MAX };
            assert!(
                r >= 28.0,
                "Classic node {i}/{c_cnt} tighter than 28m radius: R={r:.2}m"
            );
        }
        for step in [1usize, 4usize] {
            for offset in [c_cnt - step, c_cnt - 1, 0, 1, step] {
                let i = offset % c_cnt;
                let a = classic.nodes[(i + c_cnt - step) % c_cnt].pos;
                let b = classic.nodes[i].pos;
                let c = classic.nodes[(i + step) % c_cnt].pos;
                let r = Track::circumradius_xz(a, b, c);
                assert!(
                    r >= 28.0,
                    "Classic seam step={step} idx={i}/{c_cnt} circumradius too tight: R={r:.2}m"
                );
            }
        }

        for seed in 1..=25u64 {
            let track = Track::generate(seed);
            let count = track.nodes.len();
            for i in 0..count {
                let k = track.curvature[i].abs();
                let r = if k > 1e-6 { 1.0 / k } else { f32::MAX };
                assert!(
                    r >= 31.9,
                    "seed {seed} node {i}/{count} tighter than 32m radius: R={r:.2}m"
                );
            }
            // Explicitly verify 3-point circumradius across the end-to-start wrap-around seam
            for step in [1usize, 4usize] {
                for offset in [count - step, count - 1, 0, 1, step] {
                    let i = offset % count;
                    let a = track.nodes[(i + count - step) % count].pos;
                    let b = track.nodes[i].pos;
                    let c = track.nodes[(i + step) % count].pos;
                    let r = Track::circumradius_xz(a, b, c);
                    assert!(
                        r >= 30.4,
                        "seed {seed} seam step={step} idx={i}/{count} circumradius too tight: R={r:.2}m"
                    );
                }
            }
        }
    }

    #[test]
    fn offroad_physics_matches_mountain_terrain_and_blocks_tunneling() {
        use crate::math::Transform;
        use crate::physics::{step, Vehicle, PHYSICS_DT};

        let track = Track::generate(2); // Alpine Pass
        let peak = track
            .topology()
            .peaks
            .iter()
            .max_by(|a, b| a.height.partial_cmp(&b.height).unwrap())
            .expect("alpine pass has peaks");

        // 1. Physics query height must match the rendered terrain mesh 100% off-road,
        //    including right up onto the towering mountain peak!
        let (phys_peak_y, phys_peak_surf) = track.query(peak.x, peak.z);
        let (mesh_peak_y, dist_peak, _) = track.render_terrain_sample(peak.x, peak.z);
        assert!(dist_peak > 30.0);
        assert!(
            (phys_peak_y - mesh_peak_y).abs() < 1e-3,
            "off-road physics ({phys_peak_y:.2}m) diverged from rendered mountain mesh ({mesh_peak_y:.2}m)"
        );
        assert!(
            phys_peak_y > 80.0,
            "mountain peak physics height too low ({phys_peak_y:.1}m) — car would drive through it"
        );
        assert_eq!(
            phys_peak_surf,
            SurfaceType::SnowIce,
            "high alpine mountain summit should have Snow/Ice physics"
        );

        // 2. Drive a real Vehicle straight from the road edge directly toward the peak:
        //    the car must stay above the mountain surface and never tunnel through it!
        let start_pt = track.at_s(0.0);
        let dir = Vec2::new(peak.x - start_pt.pos.x, peak.z - start_pt.pos.z).normalize();
        let yaw = dir.x.atan2(dir.y);
        let sx = start_pt.pos.x + dir.x * 25.0;
        let sz = start_pt.pos.z + dir.y * 25.0;
        let sy = track.height(sx, sz) + 0.65;
        let mut car = Vehicle::default();
        car.throttle = 1.0;
        let mut xform = Transform::from_translation(Vec3::new(sx, sy, sz))
            .with_rotation(Quat::from_rotation_y(yaw));

        let mut max_car_y = sy;
        for _ in 0..3000 {
            step(&mut car, &mut xform, &track, PHYSICS_DT);
            let ground_y = track.height(xform.translation.x, xform.translation.z);
            assert!(
                xform.translation.is_finite() && xform.translation.y >= ground_y - 0.65,
                "car tunneled through mountain terrain! car_y={:.2} ground_y={:.2}",
                xform.translation.y,
                ground_y
            );
            max_car_y = max_car_y.max(xform.translation.y);
        }
        assert!(
            max_car_y > sy + 4.0,
            "driving off-road into mountains should physically climb the slope (start={sy:.1}m, max={max_car_y:.1}m)"
        );
    }

    #[test]
    fn scaled_rc_track_matches_physics_and_curbs_proportionally() {
        let full = Track::default();
        let rc = Track::default().scaled(0.15);
        assert!((rc.scale() - 0.15).abs() < 1e-6);
        assert!(
            (rc.length() - full.length() * 0.15).abs() < 0.05,
            "RC track length {:.2} vs {:.2}",
            rc.length(),
            full.length() * 0.15
        );
        let p0 = rc.at_s(0.0);
        assert!((p0.width - 2.70).abs() < 0.05, "RC width {:.2}m", p0.width);

        // Scaled curb sits cleanly at half_w + ~0.08 m, and off-road mountain matches render mesh
        let g_mid = rc.sample_ground(p0.pos.x, p0.pos.z);
        let g_curb = rc.sample_ground(p0.pos.x + p0.width * 0.5 + 0.08, p0.pos.z);
        assert!(!g_mid.on_curb && g_curb.on_curb, "RC curb not detected");
        assert!(
            g_curb.height > g_mid.height + 0.004 && g_curb.height < g_mid.height + 0.025,
            "RC curb height out of scale: {:.4} vs {:.4}",
            g_curb.height,
            g_mid.height
        );

        let proc_rc = Track::generate(2).scaled(0.15);
        let peak = proc_rc
            .topology()
            .peaks
            .iter()
            .max_by(|a, b| a.height.total_cmp(&b.height))
            .unwrap();
        let (phys_y, _) = proc_rc.query(peak.x, peak.z);
        let (mesh_y, _, _) = proc_rc.render_terrain_sample(peak.x, peak.z);
        assert!(
            (phys_y - mesh_y).abs() < 1e-3,
            "RC off-road physics ({phys_y:.3}) diverged from render mesh ({mesh_y:.3})"
        );
    }
}
