use bevy::prelude::*;
use bevy::render::mesh::{Indices, Mesh, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use crate::physics::{SurfaceType, TrackSegment};

// ---------------------------------------------------------------------------
// Continuous Rallycross Circuit Waypoints (C2 Smooth Curvature & Perfect Closure)
// ---------------------------------------------------------------------------

pub struct TrackNode {
    pub pos: Vec3,
    pub surface: SurfaceType,
    pub width: f32,
}

pub const TRACK_WAYPOINTS: [(f32, f32, f32, SurfaceType, f32); 17] = [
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
    (105.0, -0.6, -35.0, SurfaceType::SnowIce, 18.0),
    (65.0,  -1.0, -75.0, SurfaceType::SnowIce, 18.0), // Frosty hollow
    (40.0,  -0.5, -115.0, SurfaceType::SnowIce, 18.0),

    // 13..16: Turn 4: Wide Smooth Sweeping Hairpin (Radius ~28m, C2 continuous)
    (32.0,   0.0, -155.0, SurfaceType::Asphalt, 18.0), // Hairpin entry
    (12.0,   0.0, -185.0, SurfaceType::Asphalt, 18.0), // Hairpin apex 1
    (-14.0,  0.0, -180.0, SurfaceType::Asphalt, 18.0), // Hairpin apex 2
    (-10.0,  0.0, -145.0, SurfaceType::Asphalt, 18.0), // Hairpin exit aligning smoothly with Start
];

/// Catmull-Rom closed-loop spline interpolation with exact periodic wrap.
fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let f0 = -0.5 * t3 + t2 - 0.5 * t;
    let f1 = 1.5 * t3 - 2.5 * t2 + 1.0;
    let f2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
    let f3 = 0.5 * t3 - 0.5 * t2;
    p0 * f0 + p1 * f1 + p2 * f2 + p3 * f3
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

/// Background natural terrain height function.
pub fn get_base_terrain(x: f32, z: f32) -> f32 {
    let f1 = 0.012;
    ((x * f1).sin() * (z * f1).cos() * 1.5) - 0.8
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
    /// Unit surface normal.
    pub normal: Vec3,
    /// Height gradient as (dh/dx, dh/dz).
    pub slope: Vec2,
    pub surface: SurfaceType,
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
#[derive(Resource)]
pub struct Track {
    nodes: Vec<TrackNode>,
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
}

impl Default for Track {
    /// The hand-authored rallycross circuit.
    fn default() -> Self {
        Self::from_waypoints(&TRACK_WAYPOINTS)
    }
}

impl Track {
    /// Samples a closed control loop into a spline and buckets it for querying.
    /// Any waypoint loop works, which is what makes randomised layouts possible
    /// without the solver knowing anything about it.
    pub fn from_waypoints(waypoints: &[Waypoint]) -> Self {
        let nodes = generate_track_spline(waypoints);
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
        for n in &nodes {
            min_x = min_x.min(n.pos.x);
            max_x = max_x.max(n.pos.x);
            min_z = min_z.min(n.pos.z);
            max_z = max_z.max(n.pos.z);
        }
        let pad = QUERY_MARGIN + CELL;
        min_x -= pad;
        min_z -= pad;
        max_x += pad;
        max_z += pad;

        let nx = (((max_x - min_x) / CELL).ceil() as usize).max(1);
        let nz = (((max_z - min_z) / CELL).ceil() as usize).max(1);
        let mut buckets = vec![Vec::<u32>::new(); nx * nz];

        let count = nodes.len();
        for i in 0..count {
            let a = nodes[i].pos;
            let b = nodes[(i + 1) % count].pos;
            let lo_x = a.x.min(b.x) - QUERY_MARGIN;
            let hi_x = a.x.max(b.x) + QUERY_MARGIN;
            let lo_z = a.z.min(b.z) - QUERY_MARGIN;
            let hi_z = a.z.max(b.z) + QUERY_MARGIN;

            let cx0 = (((lo_x - min_x) / CELL).floor().max(0.0) as usize).min(nx - 1);
            let cx1 = (((hi_x - min_x) / CELL).floor().max(0.0) as usize).min(nx - 1);
            let cz0 = (((lo_z - min_z) / CELL).floor().max(0.0) as usize).min(nz - 1);
            let cz1 = (((hi_z - min_z) / CELL).floor().max(0.0) as usize).min(nz - 1);

            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    buckets[cz * nx + cx].push(i as u32);
                }
            }
        }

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

        Track {
            nodes,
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
        }
    }

    /// The fine-sampled centreline. Mesh generation walks this.
    pub fn nodes(&self) -> &[TrackNode] {
        &self.nodes
    }

    fn bucket(&self, x: f32, z: f32) -> Option<&[u32]> {
        let cx = ((x - self.min_x) / CELL).floor();
        let cz = ((z - self.min_z) / CELL).floor();
        if cx < 0.0 || cz < 0.0 {
            return None;
        }
        let (cx, cz) = (cx as usize, cz as usize);
        if cx >= self.nx || cz >= self.nz {
            return None;
        }
        Some(&self.buckets[cz * self.nx + cx])
    }

    /// Combined elevation + surface lookup. Both used to walk the whole spline
    /// independently; doing it once halves the work in the physics hot path.
    pub fn query(&self, x: f32, z: f32) -> (f32, SurfaceType) {
        let count = self.nodes.len();

        let mut min_dist_sq = f32::MAX;
        let mut best_y = 0.0_f32;
        let mut track_w = 18.0_f32;
        let mut surface = SurfaceType::Asphalt;

        if let Some(bucket) = self.bucket(x, z) {
            for &seg in bucket {
                let a = &self.nodes[seg as usize];
                let b = &self.nodes[(seg as usize + 1) % count];
                let vx = b.pos.x - a.pos.x;
                let vz = b.pos.z - a.pos.z;
                let len_sq = vx * vx + vz * vz;
                if len_sq < 1e-6 {
                    continue;
                }

                // Project (x, z) onto continuous line segment A-B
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

        if min_dist_sq == f32::MAX {
            // Nothing within the margin - pure background terrain.
            return (get_base_terrain(x, z), SurfaceType::Gravel);
        }

        let dist = min_dist_sq.sqrt();
        let half_w = track_w * 0.5;

        let height = if dist <= half_w {
            // Exact road surface elevation across full road width
            best_y
        } else if dist <= half_w + SHOULDER {
            // Smooth continuous cosine blend into terrain
            let factor = (dist - half_w) / SHOULDER;
            let blend = 0.5 * (1.0 - (factor * std::f32::consts::PI).cos());
            let t_y = get_base_terrain(x, z);
            best_y * (1.0 - blend) + t_y * blend
        } else {
            get_base_terrain(x, z)
        };

        let surface = if dist > 14.0 { SurfaceType::Gravel } else { surface };
        (height, surface)
    }

    /// Continuous 3D elevation matching the rendered road surface across full width.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.query(x, z).0
    }

    /// The road surface at any given (x, z) coordinate.
    pub fn surface(&self, x: f32, z: f32) -> SurfaceType {
        self.query(x, z).1
    }

    /// Samples elevation, slope and surface at a point. The normal comes from
    /// central differences, which is what lets the car lean into banking, lose
    /// grip over a crest and settle correctly on a slope.
    pub fn sample_ground(&self, x: f32, z: f32) -> GroundSample {
        const D: f32 = 0.6;
        let (height, surface) = self.query(x, z);
        let dhdx = (self.query(x + D, z).0 - self.query(x - D, z).0) / (2.0 * D);
        let dhdz = (self.query(x, z + D).0 - self.query(x, z - D).0) / (2.0 * D);
        GroundSample {
            height,
            normal: Vec3::new(-dhdx, 1.0, -dhdz).normalize(),
            slope: Vec2::new(dhdx, dhdz),
            surface,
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
// 3D Track & Environment Assembly (Single Continuous Closed Meshes - Zero Seams)
// ---------------------------------------------------------------------------

pub fn setup_track(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    track: Res<Track>,
) {
    // 1. Dynamic Sun & Sky Light
    commands.spawn(DirectionalLightBundle {
        directional_light: DirectionalLight {
            illuminance: 45_000.0,
            shadows_enabled: true,
            shadow_depth_bias: 0.04,
            shadow_normal_bias: 0.5,
            color: Color::srgb(1.0, 0.97, 0.92),
            ..default()
        },
        transform: Transform::from_xyz(90.0, 140.0, 90.0).looking_at(Vec3::new(60.0, 0.0, 0.0), Vec3::Y),
        ..default()
    });

    commands.insert_resource(AmbientLight {
        color: Color::srgb(0.80, 0.88, 1.0),
        brightness: 450.0,
    });

    let nodes = track.nodes();
    let total_nodes = nodes.len();

    // Compute continuous left/right vertex ribbons with correct outward perpendicular vectors
    let mut left_verts = Vec::with_capacity(total_nodes);
    let mut right_verts = Vec::with_capacity(total_nodes);
    let mut left_dirs = Vec::with_capacity(total_nodes);
    let mut right_dirs = Vec::with_capacity(total_nodes);

    for i in 0..total_nodes {
        let curr = &nodes[i];
        let next = &nodes[(i + 1) % total_nodes];
        let prev = &nodes[(i + total_nodes - 1) % total_nodes];

        let fwd = (next.pos - prev.pos).normalize_or_zero();
        let up = Vec3::Y;

        // In Bevy (+X is Right, +Y is Up, +Z is Forward):
        // right_dir = up.cross(fwd) = (fwd.z, 0, -fwd.x)
        let right_dir = up.cross(fwd).normalize();
        let left_dir = -right_dir;

        let half_w = curr.width * 0.5;
        let v_left = curr.pos + left_dir * half_w;
        let v_right = curr.pos + right_dir * half_w;

        left_verts.push(v_left);
        right_verts.push(v_right);
        left_dirs.push(left_dir);
        right_dirs.push(right_dir);
    }

    // 2. Single Continuous Closed-Loop Road Ribbon with Vertex Colors
    let mut road_pos = Vec::with_capacity(total_nodes * 2);
    let mut road_norm = Vec::with_capacity(total_nodes * 2);
    let mut road_col = Vec::with_capacity(total_nodes * 2);
    let mut road_uv = Vec::with_capacity(total_nodes * 2);
    let mut road_idx = Vec::with_capacity(total_nodes * 6);

    for i in 0..total_nodes {
        let vl = left_verts[i];
        let vr = right_verts[i];

        road_pos.push(vl.to_array());
        road_pos.push(vr.to_array());
        road_norm.push([0.0, 1.0, 0.0]);
        road_norm.push([0.0, 1.0, 0.0]);

        let col = match nodes[i].surface {
            SurfaceType::Asphalt => [0.22, 0.22, 0.24, 1.0],
            SurfaceType::Gravel => [0.55, 0.40, 0.26, 1.0],
            SurfaceType::SnowIce => [0.88, 0.94, 0.98, 1.0],
        };
        road_col.push(col);
        road_col.push(col);

        let v_coord = i as f32 * 0.4;
        road_uv.push([0.0, v_coord]);
        road_uv.push([1.0, v_coord]);

        let curr_i = (i * 2) as u32;
        let next_i = (((i + 1) % total_nodes) * 2) as u32;

        let i0 = curr_i;     // Left(i)
        let i1 = curr_i + 1; // Right(i)
        let i2 = next_i;     // Left(i+1)
        let i3 = next_i + 1; // Right(i+1)

        // Front-facing upward normal counter-clockwise winding: [i0, i2, i1, i1, i2, i3]
        road_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
    }

    let mut road_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    road_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, road_pos);
    road_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, road_norm);
    road_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, road_col);
    road_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, road_uv);
    road_mesh.insert_indices(Indices::U32(road_idx));

    commands.spawn((
        PbrBundle {
            mesh: meshes.add(road_mesh),
            material: materials.add(StandardMaterial {
                base_color: Color::WHITE,
                perceptual_roughness: 0.85,
                cull_mode: None, // Visible from all angles
                ..default()
            }),
            ..default()
        },
        TrackSegment {
            surface: SurfaceType::Asphalt,
            min_z: -200.0,
            max_z: 200.0,
        },
    ));

    // 3. Continuous 3D Corner Curbs & Outer Shoulders (Continuous Closed Ribbons)
    let curb_w = 1.2;
    let curb_h = 0.14;
    let shoulder_w = 3.5;

    let mut left_curb_pos = Vec::with_capacity(total_nodes * 2);
    let mut left_curb_col = Vec::with_capacity(total_nodes * 2);
    let mut left_curb_idx = Vec::with_capacity(total_nodes * 6);

    let mut right_curb_pos = Vec::with_capacity(total_nodes * 2);
    let mut right_curb_col = Vec::with_capacity(total_nodes * 2);
    let mut right_curb_idx = Vec::with_capacity(total_nodes * 6);

    let mut left_sh_pos = Vec::with_capacity(total_nodes * 2);
    let mut left_sh_idx = Vec::with_capacity(total_nodes * 6);

    let mut right_sh_pos = Vec::with_capacity(total_nodes * 2);
    let mut right_sh_idx = Vec::with_capacity(total_nodes * 6);

    for i in 0..total_nodes {
        let vl = left_verts[i];
        let vr = right_verts[i];
        let out_l = left_dirs[i] * curb_w;
        let out_r = right_dirs[i] * curb_w;

        // Alternating red/white stripes
        let curb_color = if (i / 4) % 2 == 0 {
            [0.92, 0.15, 0.12, 1.0] // Red
        } else {
            [0.96, 0.96, 0.96, 1.0] // White
        };

        // Left curb [0=outer, 1=inner]
        let cl_inner = vl + Vec3::Y * curb_h;
        let cl_outer = vl + out_l + Vec3::Y * curb_h;
        left_curb_pos.push(cl_outer.to_array());
        left_curb_pos.push(cl_inner.to_array());
        left_curb_col.push(curb_color);
        left_curb_col.push(curb_color);

        // Right curb [0=inner, 1=outer]
        let cr_inner = vr + Vec3::Y * curb_h;
        let cr_outer = vr + out_r + Vec3::Y * curb_h;
        right_curb_pos.push(cr_inner.to_array());
        right_curb_pos.push(cr_outer.to_array());
        right_curb_col.push(curb_color);
        right_curb_col.push(curb_color);

        // Shoulders (slope down into terrain)
        let sh_l_out = vl + out_l * (1.0 + shoulder_w / curb_w) - Vec3::Y * 0.15;
        left_sh_pos.push(sh_l_out.to_array());
        left_sh_pos.push(cl_outer.to_array());

        let sh_r_out = vr + out_r * (1.0 + shoulder_w / curb_w) - Vec3::Y * 0.15;
        right_sh_pos.push(cr_outer.to_array());
        right_sh_pos.push(sh_r_out.to_array());

        let curr_i = (i * 2) as u32;
        let next_i = (((i + 1) % total_nodes) * 2) as u32;

        let i0 = curr_i;
        let i1 = curr_i + 1;
        let i2 = next_i;
        let i3 = next_i + 1;

        // Upward normal CCW winding: [i0, i2, i1, i1, i2, i3]
        left_curb_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        right_curb_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        left_sh_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        right_sh_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
    }

    let mut left_curb_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    left_curb_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, left_curb_pos);
    left_curb_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; total_nodes * 2]);
    left_curb_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, left_curb_col);
    left_curb_mesh.insert_indices(Indices::U32(left_curb_idx));
    commands.spawn(PbrBundle {
        mesh: meshes.add(left_curb_mesh),
        material: materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.65,
            cull_mode: None,
            ..default()
        }),
        ..default()
    });

    let mut right_curb_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    right_curb_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, right_curb_pos);
    right_curb_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; total_nodes * 2]);
    right_curb_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, right_curb_col);
    right_curb_mesh.insert_indices(Indices::U32(right_curb_idx));
    commands.spawn(PbrBundle {
        mesh: meshes.add(right_curb_mesh),
        material: materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.65,
            cull_mode: None,
            ..default()
        }),
        ..default()
    });

    let shoulder_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.38, 0.30, 0.20),
        perceptual_roughness: 0.98,
        cull_mode: None,
        ..default()
    });

    let mut left_sh_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    left_sh_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, left_sh_pos);
    left_sh_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; total_nodes * 2]);
    left_sh_mesh.insert_indices(Indices::U32(left_sh_idx));
    commands.spawn(PbrBundle {
        mesh: meshes.add(left_sh_mesh),
        material: shoulder_mat.clone(),
        ..default()
    });

    let mut right_sh_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    right_sh_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, right_sh_pos);
    right_sh_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; total_nodes * 2]);
    right_sh_mesh.insert_indices(Indices::U32(right_sh_idx));
    commands.spawn(PbrBundle {
        mesh: meshes.add(right_sh_mesh),
        material: shoulder_mat,
        ..default()
    });

    // 4. Smooth 3D Rolling Terrain Mesh with Generous Track Clearance
    let terrain_res = 50;
    let terrain_size = 600.0;
    let step = terrain_size / terrain_res as f32;

    let mut t_positions = Vec::new();
    let mut t_normals = Vec::new();
    let mut t_uvs = Vec::new();
    let mut t_indices = Vec::new();

    let half_ts = terrain_size * 0.5;

    for r in 0..=terrain_res {
        for c in 0..=terrain_res {
            let x = (c as f32 * step) - half_ts + 60.0;
            let z = (r as f32 * step) - half_ts;

            // Compute distance to track centerline
            let mut min_d_sq = f32::MAX;
            for node in nodes.iter() {
                let dx = x - node.pos.x;
                let dz = z - node.pos.z;
                let d_sq = dx * dx + dz * dz;
                if d_sq < min_d_sq {
                    min_d_sq = d_sq;
                }
            }
            let d = min_d_sq.sqrt();
            let base_y = get_base_terrain(x, z);

            // If under track, stay well underneath (45cm clearance) so terrain never clips through
            let y = if d < 14.0 {
                let track_elev = track.height(x, z);
                track_elev - 0.45
            } else if d < 22.0 {
                let track_elev = track.height(x, z);
                let factor = (d - 14.0) / 8.0;
                (track_elev - 0.45) * (1.0 - factor) + base_y * factor
            } else {
                base_y
            };

            t_positions.push([x, y, z]);
            t_normals.push([0.0, 1.0, 0.0]);
            t_uvs.push([c as f32 / terrain_res as f32 * 20.0, r as f32 / terrain_res as f32 * 20.0]);
        }
    }

    for r in 0..terrain_res {
        for c in 0..terrain_res {
            let row1 = r * (terrain_res + 1);
            let row2 = (r + 1) * (terrain_res + 1);
            let i0 = (row1 + c) as u32;
            let i1 = (row1 + c + 1) as u32;
            let i2 = (row2 + c) as u32;
            let i3 = (row2 + c + 1) as u32;

            t_indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    let mut terrain_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    terrain_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, t_positions);
    terrain_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, t_normals);
    terrain_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, t_uvs);
    terrain_mesh.insert_indices(Indices::U32(t_indices));

    commands.spawn(PbrBundle {
        mesh: meshes.add(terrain_mesh),
        material: materials.add(StandardMaterial {
            base_color: Color::srgb(0.22, 0.38, 0.18),
            perceptual_roughness: 0.95,
            cull_mode: None,
            ..default()
        }),
        ..default()
    });

    // 5. Start / Finish Gantry Arch
    let gantry_mesh = meshes.add(Cuboid::new(26.0, 1.2, 0.6));
    let gantry_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.85, 0.0),
        metallic: 0.7,
        perceptual_roughness: 0.2,
        ..default()
    });
    commands.spawn(PbrBundle {
        mesh: gantry_mesh,
        material: gantry_mat,
        transform: Transform::from_xyz(0.0, 6.2, -90.0),
        ..default()
    });

    let pillar_mesh = meshes.add(Cylinder::new(0.4, 6.5));
    let pillar_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.3, 0.3, 0.35),
        perceptual_roughness: 0.5,
        ..default()
    });
    commands.spawn(PbrBundle {
        mesh: pillar_mesh.clone(),
        material: pillar_mat.clone(),
        transform: Transform::from_xyz(-12.0, 3.25, -90.0),
        ..default()
    });
    commands.spawn(PbrBundle {
        mesh: pillar_mesh,
        material: pillar_mat,
        transform: Transform::from_xyz(12.0, 3.25, -90.0),
        ..default()
    });

    // 6. Pine Trees along circuit
    let tree_trunk_mesh = meshes.add(Cylinder::new(0.25, 2.5));
    let tree_trunk_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.35, 0.22, 0.12),
        perceptual_roughness: 0.9,
        ..default()
    });
    let tree_leaves_mesh = meshes.add(Cone { radius: 2.2, height: 5.0 });
    let tree_leaves_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.10, 0.25, 0.12),
        perceptual_roughness: 0.85,
        ..default()
    });

    let tree_positions = [
        Vec3::new(60.0, 0.0, 40.0),
        Vec3::new(80.0, 0.0, 20.0),
        Vec3::new(110.0, 0.0, 60.0),
        Vec3::new(95.0, 0.0, -10.0),
        Vec3::new(-35.0, 0.0, -70.0),
        Vec3::new(-45.0, 0.0, 30.0),
        Vec3::new(30.0, 2.0, 160.0),
        Vec3::new(210.0, 0.0, 120.0),
        Vec3::new(215.0, 0.0, 40.0),
        Vec3::new(160.0, 0.0, -70.0),
    ];

    for pos in tree_positions {
        let ground_y = track.height(pos.x, pos.z);
        commands.spawn(PbrBundle {
            mesh: tree_trunk_mesh.clone(),
            material: tree_trunk_mat.clone(),
            transform: Transform::from_xyz(pos.x, ground_y + 1.25, pos.z),
            ..default()
        });
        commands.spawn(PbrBundle {
            mesh: tree_leaves_mesh.clone(),
            material: tree_leaves_mat.clone(),
            transform: Transform::from_xyz(pos.x, ground_y + 4.5, pos.z),
            ..default()
        });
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
}
