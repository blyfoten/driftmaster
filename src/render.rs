//! Building the visible circuit: road, curbs, shoulders, terrain and scenery.
//!
//! Geometry only. The centreline and its surfaces come from
//! `driftmaster_core::track`, which the solver queries directly; everything here
//! exists so a human can see where the road went.

use bevy::prelude::*;
use bevy::render::mesh::{Indices, Mesh, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;

use driftmaster_core::physics::SurfaceType;
use driftmaster_core::track::get_base_terrain;

use crate::sim::{Circuit, TrackSegment};

// ---------------------------------------------------------------------------
// 3D Track & Environment Assembly (Single Continuous Closed Meshes - Zero Seams)
// ---------------------------------------------------------------------------

pub fn setup_track(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    track: Res<Circuit>,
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

