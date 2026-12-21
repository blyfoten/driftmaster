//! Persistent ground wheel tracks & tire skid marks rendered in a single
//! ring-buffered dynamic Bevy mesh.
//!
//! Draws surface-aware marks directly from the physics solver's per-wheel
//! contact patch, load, slip angle, and slip ratio:
//! - **Asphalt**: faint warm scrubbing under hard cornering -> deep pitch-black
//!   rubber streaks during donuts, burnouts, drifts, and brake lockups.
//! - **Gravel**: light rolling tire tracks -> deep churned dark-earth ruts when slipping.
//! - **Snow / Ice**: crisp carved snow grooves -> bold slush/shadow tracks when spinning.

use bevy::pbr::NotShadowCaster;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, Mesh, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::view::NoFrustumCulling;

use driftmaster_core::physics::{SurfaceType, VehiclePreset};

use crate::sim::{Car, Circuit};

/// Maximum quad segments kept in the ring buffer (~300+ m of 4-wheel marks in 1 draw call).
const MAX_QUADS: usize = 3_200;

#[derive(Clone, Copy)]
struct PrevEdge {
    left: Vec3,
    right: Vec3,
    center: Vec3,
    normal: Vec3,
    color: [f32; 4],
}

/// Resource owning the single ring-buffered tire-mark mesh and per-wheel ribbon state.
#[derive(Resource)]
pub struct TireMarks {
    mesh_handle: Handle<Mesh>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    cursor: usize,
    prev: [Option<PrevEdge>; 4],
}

impl TireMarks {
    /// Clears all ground tire marks (called on track switch or vehicle scale change).
    pub fn clear(&mut self, meshes: &mut Assets<Mesh>) {
        self.positions.fill([0.0, -10_000.0, 0.0]);
        self.normals.fill([0.0, 1.0, 0.0]);
        self.colors.fill([0.0, 0.0, 0.0, 0.0]);
        self.cursor = 0;
        self.prev = [None; 4];
        self.sync_mesh(meshes);
    }

    /// Breaks ribbon continuity across all 4 wheels without erasing existing marks
    /// (called on `[R]` reset so your previous donut marks stay on the tarmac!).
    pub fn break_ribbons(&mut self) {
        self.prev = [None; 4];
    }

    fn push_quad(&mut self, a: PrevEdge, b: PrevEdge) {
        let base = self.cursor * 4;
        self.positions[base] = a.left.to_array();
        self.positions[base + 1] = a.right.to_array();
        self.positions[base + 2] = b.left.to_array();
        self.positions[base + 3] = b.right.to_array();

        self.normals[base] = a.normal.to_array();
        self.normals[base + 1] = a.normal.to_array();
        self.normals[base + 2] = b.normal.to_array();
        self.normals[base + 3] = b.normal.to_array();

        self.colors[base] = a.color;
        self.colors[base + 1] = a.color;
        self.colors[base + 2] = b.color;
        self.colors[base + 3] = b.color;

        self.cursor = (self.cursor + 1) % MAX_QUADS;
    }

    fn sync_mesh(&self, meshes: &mut Assets<Mesh>) {
        if let Some(mesh) = meshes.get_mut(&self.mesh_handle) {
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions.clone());
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals.clone());
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors.clone());
        }
    }
}

/// Startup system spawning the single persistent tire-mark mesh entity.
pub fn setup_tire_marks(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let vert_count = MAX_QUADS * 4;
    let positions = vec![[0.0, -10_000.0, 0.0]; vert_count];
    let normals = vec![[0.0, 1.0, 0.0]; vert_count];
    let colors = vec![[0.0, 0.0, 0.0, 0.0]; vert_count];
    let mut indices = Vec::with_capacity(MAX_QUADS * 6);
    for q in 0..MAX_QUADS {
        let b = (q * 4) as u32;
        indices.extend_from_slice(&[b, b + 2, b + 1, b + 1, b + 2, b + 3]);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors.clone());
    mesh.insert_indices(Indices::U32(indices));

    let mesh_handle = meshes.add(mesh);
    let mat_handle = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.96,
        reflectance: 0.04,
        cull_mode: None,
        depth_bias: 2.0,
        ..default()
    });

    commands.spawn((
        PbrBundle {
            mesh: mesh_handle.clone(),
            material: mat_handle,
            ..default()
        },
        NotShadowCaster,
        NoFrustumCulling,
    ));

    commands.insert_resource(TireMarks {
        mesh_handle,
        positions,
        normals,
        colors,
        cursor: 0,
        prev: [None; 4],
    });
}

/// Emits continuous, surface-aware ground wheel tracks & slip skid marks each frame.
pub fn tire_marks_system(
    circuit: Res<Circuit>,
    mut marks: ResMut<TireMarks>,
    mut meshes: ResMut<Assets<Mesh>>,
    car_query: Query<(&Transform, &Car)>,
) {
    let Ok((car_tf, car)) = car_query.get_single() else {
        return;
    };

    let is_rc = car.preset == VehiclePreset::TraxxasSummit;
    let base_half_w = if is_rc { 0.052 } else { 0.145 };
    let lift = if is_rc { 0.008 } else { 0.022 };
    let min_step = if is_rc { 0.042 } else { 0.18 };
    let max_jump = if is_rc { 0.90 } else { 3.5 };
    let speed = car.velocity.length();

    let mut dirty = false;

    for wi in 0..4usize {
        let w = &car.wheels[wi];
        if !w.grounded || w.load < 1.0 {
            marks.prev[wi] = None;
            continue;
        }

        let contact_local = Vec3::new(
            w.local_mount.x,
            w.local_mount.y - (w.rest_length - w.compression) - w.radius,
            w.local_mount.z,
        );
        let world_contact = car_tf.transform_point(contact_local);
        let g = circuit.sample_ground(world_contact.x, world_contact.z);
        let n = g.normal;
        let center = Vec3::new(world_contact.x, g.height, world_contact.z) + n * lift;

        // Combine lateral slip angle and longitudinal wheelspin/lockup slip ratio
        let slip_lat = w.slip_angle.abs();
        let slip_lon = w.slip_ratio.abs();
        let wheel_spin_speed = (w.spin * w.radius).abs();
        let slip = (slip_lat * 2.15 + slip_lon * 1.45).clamp(0.0, 3.0);
        let load_ref = car.static_axle_corner_load(w.is_front).max(1.0);
        let load_mul = (w.load / load_ref).clamp(0.25, 1.35);

        // Moving check: either the car is rolling OR a tire is actively spinning in place
        let active_motion = speed > (if is_rc { 0.25 } else { 0.5 })
            || wheel_spin_speed > (if is_rc { 0.8 } else { 2.0 });

        let (rgb, alpha) = if !active_motion {
            ([0.04, 0.04, 0.05], 0.0)
        } else {
            match g.surface {
                SurfaceType::Asphalt => {
                    // Subtle scrubbing from slip > 0.14 -> pitch-black rubber on donuts/drifts/lockup
                    let t = ((slip - 0.14) / 0.65).clamp(0.0, 1.0);
                    let hb_boost = if !w.is_front && car.handbrake { 0.72 } else { 0.0 };
                    let a = (t.powf(0.82) * 0.84 * load_mul).max(hb_boost).min(0.88);
                    ([0.03, 0.03, 0.04], a)
                }
                SurfaceType::Gravel => {
                    // Always leaves light dirt tracks while rolling; deep dark-earth ruts when slipping
                    let t = (slip / 0.75).clamp(0.0, 1.0);
                    let a = ((0.22 + 0.58 * t) * load_mul).clamp(0.0, 0.82);
                    let r = 0.28 - 0.09 * t;
                    let gr = 0.18 - 0.06 * t;
                    let b = 0.09 - 0.03 * t;
                    ([r, gr, b], a)
                }
                SurfaceType::SnowIce => {
                    // Crisp carved snow/ice tracks while rolling; deep blue-grey grooves when spinning
                    let t = (slip / 0.75).clamp(0.0, 1.0);
                    let a = ((0.30 + 0.48 * t) * load_mul).clamp(0.0, 0.80);
                    ([0.46 - 0.10 * t, 0.55 - 0.10 * t, 0.68 - 0.08 * t], a)
                }
            }
        };

        let half_w = base_half_w * (1.0 + 0.28 * (slip / 1.4).clamp(0.0, 1.0));
        let col = [rgb[0], rgb[1], rgb[2], alpha];

        if alpha < 0.035 {
            // Smoothly taper off an active ribbon rather than chopping it abruptly
            if let Some(prev) = marks.prev[wi].take() {
                let d = center - prev.center;
                let dist = d.length();
                if dist >= min_step * 0.5 && dist < max_jump {
                    let dir = (d - n * d.dot(n)).normalize_or_zero();
                    let side = n.cross(dir).normalize_or_zero();
                    if side.length_squared() > 0.1 {
                        let fade_end = PrevEdge {
                            left: center + side * half_w,
                            right: center - side * half_w,
                            center,
                            normal: n,
                            color: [rgb[0], rgb[1], rgb[2], 0.0],
                        };
                        marks.push_quad(prev, fade_end);
                        dirty = true;
                    }
                }
            }
            continue;
        }

        match marks.prev[wi] {
            None => {
                // Start a new ribbon edge oriented across the wheel's travel/heading vector
                let move_v = if speed > 0.3 {
                    car.velocity
                } else {
                    car_tf.rotation * Vec3::Z
                };
                let dir = (move_v - n * move_v.dot(n)).normalize_or_zero();
                let side = n.cross(dir).normalize_or_zero();
                if side.length_squared() > 0.1 {
                    marks.prev[wi] = Some(PrevEdge {
                        left: center + side * half_w,
                        right: center - side * half_w,
                        center,
                        normal: n,
                        // Start faded at alpha=0 so ribbons taper in seamlessly
                        color: [rgb[0], rgb[1], rgb[2], 0.0],
                    });
                }
            }
            Some(prev) => {
                let d = center - prev.center;
                let dist = d.length();
                if dist > max_jump {
                    marks.prev[wi] = None;
                    continue;
                }
                if dist < min_step {
                    continue;
                }
                let dir = (d - n * d.dot(n)).normalize_or_zero();
                let side = n.cross(dir).normalize_or_zero();
                if side.length_squared() < 0.1 {
                    continue;
                }
                let curr = PrevEdge {
                    left: center + side * half_w,
                    right: center - side * half_w,
                    center,
                    normal: n,
                    color: col,
                };
                marks.push_quad(prev, curr);
                marks.prev[wi] = Some(curr);
                dirty = true;
            }
        }
    }

    if dirty {
        marks.sync_mesh(&mut meshes);
    }
}
