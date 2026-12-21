//! Building the visible circuit: procedural PBR road & terrain, 3D beveled
//! curbs, alpine sky/atmosphere, and Sculta-authored `.glb` trackside props.
//!
//! Geometry & rendering only. The centreline and its surfaces come from
//! `driftmaster_core::track`, which the solver queries directly. Every entity
//! tied to a specific circuit carries [`TrackEntity`] so switching to a new
//! procedurally generated track cleanly rebuilds the entire 3D world.

use bevy::prelude::*;
use bevy::pbr::CascadeShadowConfigBuilder;
use bevy::render::mesh::{Indices, Mesh, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::texture::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};

use driftmaster_core::env::Rng;
use driftmaster_core::physics::SurfaceType;
use driftmaster_core::track::{TerrainArchetype, Track};

use crate::sim::{Circuit, TrackSegment};

/// Marker for every entity generated from the active [`Track`] so switching
/// tracks can despawn and rebuild the world cleanly.
#[derive(Component)]
pub struct TrackEntity;

/// Cached procedural PBR textures & Sculta `.glb` scene handles shared across
/// track rebuilds.
#[derive(Resource)]
pub struct WorldAssets {
    pub road_albedo: Handle<Image>,
    pub terrain_albedo: Handle<Image>,
    pub checker_albedo: Handle<Image>,
    pub gantry_scene: Handle<Scene>,
    pub pine_scene: Handle<Scene>,
    pub snow_pine_scene: Handle<Scene>,
    pub chevron_scene: Handle<Scene>,
    pub tire_barrier_scene: Handle<Scene>,
    pub marshal_booth_scene: Handle<Scene>,
    pub boulder_scene: Handle<Scene>,
    pub rally_car_scene: Handle<Scene>,
    pub rally_wheel_scene: Handle<Scene>,
    pub smoke_mesh: Handle<Mesh>,
    pub dust_mat: Handle<StandardMaterial>,
    pub snow_mat: Handle<StandardMaterial>,
    pub smoke_mat: Handle<StandardMaterial>,
}

/// One-time atmosphere, sunlight, sky dome and asset preloading.
pub fn setup_world_assets_and_sky(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    // Crisp alpine daylight sky background
    commands.insert_resource(ClearColor(Color::srgb(0.55, 0.75, 0.94)));

    // Warm alpine afternoon sun with crisp shadow cascades (proper Bevy 0.14 daylight lux)
    commands.spawn(DirectionalLightBundle {
        directional_light: DirectionalLight {
            illuminance: 92_000.0,
            shadows_enabled: true,
            shadow_depth_bias: 0.05,
            shadow_normal_bias: 0.6,
            color: Color::srgb(1.0, 0.97, 0.92),
            ..default()
        },
        cascade_shadow_config: CascadeShadowConfigBuilder {
            num_cascades: 4,
            minimum_distance: 0.2,
            maximum_distance: 280.0,
            first_cascade_far_bound: 24.0,
            ..default()
        }
        .into(),
        transform: Transform::from_xyz(120.0, 155.0, 95.0)
            .looking_at(Vec3::new(40.0, 0.0, 0.0), Vec3::Y),
        ..default()
    });

    commands.insert_resource(AmbientLight {
        color: Color::srgb(0.84, 0.90, 0.98),
        brightness: 1_500.0,
    });

    // Atmospheric gradient sky dome (follows world center; huge radius for distant mountain ranges)
    let sky_mesh = build_sky_dome_mesh(1850.0, 36, 18);
    commands.spawn(PbrBundle {
        mesh: meshes.add(sky_mesh),
        material: materials.add(StandardMaterial {
            base_color: Color::WHITE,
            unlit: true,
            cull_mode: None,
            fog_enabled: false,
            ..default()
        }),
        transform: Transform::from_xyz(0.0, -30.0, 0.0),
        ..default()
    });

    let road_albedo = images.add(make_road_texture(512));
    let terrain_albedo = images.add(make_terrain_texture(512));
    let checker_albedo = images.add(make_checker_texture(256));

    let smoke_mesh = meshes.add(Sphere::new(0.32).mesh().ico(1).unwrap());
    let dust_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.66, 0.52, 0.36, 0.55),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 1.0,
        ..default()
    });
    let snow_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.92, 0.96, 1.0, 0.65),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.9,
        ..default()
    });
    let smoke_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.76, 0.78, 0.80, 0.42),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 1.0,
        ..default()
    });

    commands.insert_resource(WorldAssets {
        road_albedo,
        terrain_albedo,
        checker_albedo,
        gantry_scene: asset_server.load("models/start_gantry.glb#Scene0"),
        pine_scene: asset_server.load("models/pine_tree.glb#Scene0"),
        snow_pine_scene: asset_server.load("models/snow_pine.glb#Scene0"),
        chevron_scene: asset_server.load("models/chevron_sign.glb#Scene0"),
        tire_barrier_scene: asset_server.load("models/tire_barrier.glb#Scene0"),
        marshal_booth_scene: asset_server.load("models/marshal_booth.glb#Scene0"),
        boulder_scene: asset_server.load("models/boulder.glb#Scene0"),
        rally_car_scene: asset_server.load("models/rally_car.glb#Scene0"),
        rally_wheel_scene: asset_server.load("models/rally_wheel.glb#Scene0"),
        smoke_mesh,
        dust_mat,
        snow_mat,
        smoke_mat,
    });
}

/// Startup system that builds the initial track meshes and props.
pub fn setup_track(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    track: Res<Circuit>,
    assets: Res<WorldAssets>,
) {
    spawn_track_world(&mut commands, &mut meshes, &mut materials, &track, &assets, 42);
}

/// Spawns all meshes and Sculta `.glb` props for `track`. Every spawned entity
/// carries [`TrackEntity`] so it can be cleanly replaced on track switch.
pub fn spawn_track_world(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    track: &Track,
    assets: &WorldAssets,
    scenery_seed: u64,
) {
    let ts = track.scale();
    let nodes = track.nodes();
    let curvatures = track.curvatures();
    let total_nodes = nodes.len();

    // Compute continuous left/right ribbons and true surface normals along the spline.
    let mut left_verts = Vec::with_capacity(total_nodes);
    let mut right_verts = Vec::with_capacity(total_nodes);
    let mut left_dirs = Vec::with_capacity(total_nodes);
    let mut right_dirs = Vec::with_capacity(total_nodes);
    let mut road_normals = Vec::with_capacity(total_nodes);
    let mut cum_dist = Vec::with_capacity(total_nodes);

    let mut acc_dist = 0.0_f32;
    for i in 0..total_nodes {
        let curr = &nodes[i];
        let next = &nodes[(i + 1) % total_nodes];
        let prev = &nodes[(i + total_nodes - 1) % total_nodes];

        let fwd3 = (next.pos - prev.pos).normalize_or_zero();
        let fwd_xz = Vec3::new(fwd3.x, 0.0, fwd3.z).normalize_or_zero();
        // +X is left in our Y-up, Z-forward frame; right_dir = Y x fwd points left in world,
        // matching the existing ribbon winding order [i0, i2, i1, i1, i2, i3].
        let side_a = Vec3::Y.cross(fwd_xz).normalize_or_zero();
        let side_b = -side_a;

        // True slope normal perpendicular to both track tangent and cross-track axis
        let normal = fwd3.cross(side_a).normalize_or_zero();
        let normal = if normal.y < 0.0 { -normal } else { normal };

        let half_w = curr.width * 0.5;
        left_verts.push(curr.pos + side_b * half_w);
        right_verts.push(curr.pos + side_a * half_w);
        left_dirs.push(side_b);
        right_dirs.push(side_a);
        road_normals.push(normal);

        cum_dist.push(acc_dist);
        acc_dist += (next.pos - curr.pos).length();
    }

    // 1. Single Continuous Closed-Loop Road Ribbon (textured + vertex surface tint,
    //    with a closing UV pair at `total_nodes` so the start/finish seam never stretches UVs)
    let mut road_pos = Vec::with_capacity((total_nodes + 1) * 2);
    let mut road_norm = Vec::with_capacity((total_nodes + 1) * 2);
    let mut road_col = Vec::with_capacity((total_nodes + 1) * 2);
    let mut road_uv = Vec::with_capacity((total_nodes + 1) * 2);
    let mut road_idx = Vec::with_capacity(total_nodes * 6);

    for i in 0..=total_nodes {
        let idx = i % total_nodes;
        road_pos.push(left_verts[idx].to_array());
        road_pos.push(right_verts[idx].to_array());
        road_norm.push(road_normals[idx].to_array());
        road_norm.push(road_normals[idx].to_array());

        let col = match nodes[idx].surface {
            SurfaceType::Asphalt => [0.12, 0.13, 0.15, 1.0],
            SurfaceType::Gravel => [0.86, 0.42, 0.16, 1.0],
            SurfaceType::SnowIce => [1.55, 1.75, 2.00, 1.0],
        };
        road_col.push(col);
        road_col.push(col);

        let v_coord = if i == total_nodes { acc_dist } else { cum_dist[i] } * (0.14 / ts);
        road_uv.push([0.0, v_coord]);
        road_uv.push([1.0, v_coord]);

        if i < total_nodes {
            let curr_i = (i * 2) as u32;
            let next_i = ((i + 1) * 2) as u32;
            road_idx.extend_from_slice(&[curr_i, next_i, curr_i + 1, curr_i + 1, next_i, next_i + 1]);
        }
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
                base_color_texture: Some(assets.road_albedo.clone()),
                perceptual_roughness: 0.78,
                reflectance: 0.35,
                cull_mode: None,
                ..default()
            }),
            ..default()
        },
        TrackSegment {
            surface: SurfaceType::Asphalt,
            min_z: -200.0,
            max_z: 200.0,
        },
        TrackEntity,
    ));

    // 2. Painted Checkered Start/Finish Line Strip flush on road at s = 0 (aligned to slope)
    {
        let start_pt = track.at_s(0.0);
        let n0 = road_normals[0];
        let fwd0 = (nodes[1 % total_nodes].pos - nodes[total_nodes - 1].pos).normalize_or_zero();
        let right0 = n0.cross(fwd0).normalize_or_zero();
        let fwd_ortho = right0.cross(n0).normalize_or_zero();
        let strip_rot = Quat::from_mat3(&bevy::math::Mat3::from_cols(right0, n0, fwd_ortho));
        let strip_mesh =
            Mesh::from(Plane3d::default().mesh().size(start_pt.width * 0.96, 3.2 * ts));
        commands.spawn((
            PbrBundle {
                mesh: meshes.add(strip_mesh),
                material: materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    base_color_texture: Some(assets.checker_albedo.clone()),
                    perceptual_roughness: 0.75,
                    ..default()
                }),
                transform: Transform::from_translation(
                    Vec3::new(
                        start_pt.pos.x,
                        track.height(start_pt.pos.x, start_pt.pos.z),
                        start_pt.pos.z,
                    ) + n0 * (0.04 * ts).max(0.008),
                )
                .with_rotation(strip_rot),
                ..default()
            },
            TrackEntity,
        ));
    }

    // 3. Continuous 3D Beveled Rumble Curbs & Sloped Outer Shoulders
    // Each curb slice has 4 profile vertices: inner-base -> inner-top -> outer-top -> outer-base
    let curb_w = 1.25_f32 * ts;
    let curb_h = 0.14_f32 * ts;
    let bevel = 0.22_f32 * ts;
    let shoulder_w = 4.2_f32 * ts;

    for side in 0..2 {
        let mut c_pos = Vec::with_capacity(total_nodes * 4);
        let mut c_norm = Vec::with_capacity(total_nodes * 4);
        let mut c_col = Vec::with_capacity(total_nodes * 4);
        let mut c_idx = Vec::with_capacity(total_nodes * 18);

        let mut s_pos = Vec::with_capacity(total_nodes * 2);
        let mut s_norm = Vec::with_capacity(total_nodes * 2);
        let mut s_col = Vec::with_capacity(total_nodes * 2);
        let mut s_idx = Vec::with_capacity(total_nodes * 6);

        for i in 0..total_nodes {
            let base_v = if side == 0 { left_verts[i] } else { right_verts[i] };
            let out_dir = if side == 0 { left_dirs[i] } else { right_dirs[i] };
            let n_up = road_normals[i];

            let is_red = (i / 3) % 2 == 0;
            let curb_color = match (nodes[i].surface, is_red) {
                (SurfaceType::SnowIce, true) => [0.88, 0.14, 0.12, 1.0],
                (SurfaceType::SnowIce, false) => [0.95, 0.97, 1.00, 1.0],
                (_, true) => [0.90, 0.14, 0.11, 1.0],
                (_, false) => [0.95, 0.95, 0.94, 1.0],
            };

            let p0 = base_v - out_dir * (0.04 * ts);
            let p1 = base_v + out_dir * bevel + n_up * curb_h;
            let p2 = base_v + out_dir * (curb_w - bevel) + n_up * curb_h;
            let p3 = base_v + out_dir * curb_w - n_up * (0.04 * ts);

            let n_in = (n_up - out_dir * 0.45).normalize();
            let n_out = (n_up + out_dir * 0.55).normalize();

            // Ordering keeps upward CCW winding on both sides
            let (pts, norms) = if side == 0 {
                ([p3, p2, p1, p0], [n_out, n_up, n_up, n_in])
            } else {
                ([p0, p1, p2, p3], [n_in, n_up, n_up, n_out])
            };

            for k in 0..4 {
                c_pos.push(pts[k].to_array());
                c_norm.push(norms[k].to_array());
                c_col.push(curb_color);
            }

            let curr_b = (i * 4) as u32;
            let next_b = (((i + 1) % total_nodes) * 4) as u32;
            for k in 0..3u32 {
                let i0 = curr_b + k;
                let i1 = curr_b + k + 1;
                let i2 = next_b + k;
                let i3 = next_b + k + 1;
                c_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }

            // Outer shoulder sloping smoothly down into the terrain heightfield
            let sh_in = base_v + out_dir * curb_w - Vec3::Y * (0.04 * ts);
            let sh_out_xz = base_v + out_dir * (curb_w + shoulder_w);
            let sh_out_y = track.height(sh_out_xz.x, sh_out_xz.z) - 0.12 * ts;
            let sh_out = Vec3::new(sh_out_xz.x, sh_out_y, sh_out_xz.z);
            let sh_n = (Vec3::Y + out_dir * 0.15).normalize();

            let sh_col = match nodes[i].surface {
                SurfaceType::Asphalt => [0.24, 0.33, 0.18, 1.0],
                SurfaceType::Gravel => [0.28, 0.31, 0.18, 1.0],
                SurfaceType::SnowIce => [0.42, 0.49, 0.56, 1.0],
            };

            if side == 0 {
                s_pos.push(sh_out.to_array());
                s_pos.push(sh_in.to_array());
            } else {
                s_pos.push(sh_in.to_array());
                s_pos.push(sh_out.to_array());
            }
            s_norm.push(sh_n.to_array());
            s_norm.push(sh_n.to_array());
            s_col.push(sh_col);
            s_col.push(sh_col);

            let sc = (i * 2) as u32;
            let sn = (((i + 1) % total_nodes) * 2) as u32;
            s_idx.extend_from_slice(&[sc, sn, sc + 1, sc + 1, sn, sn + 1]);
        }

        let mut curb_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        curb_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, c_pos);
        curb_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, c_norm);
        curb_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, c_col);
        curb_mesh.insert_indices(Indices::U32(c_idx));
        commands.spawn((
            PbrBundle {
                mesh: meshes.add(curb_mesh),
                material: materials.add(StandardMaterial {
                    base_color: Color::linear_rgb(1.25, 1.25, 1.25),
                    perceptual_roughness: 0.55,
                    cull_mode: None,
                    ..default()
                }),
                ..default()
            },
            TrackEntity,
        ));

        let mut sh_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        sh_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, s_pos);
        sh_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, s_norm);
        sh_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, s_col);
        sh_mesh.insert_indices(Indices::U32(s_idx));
        commands.spawn((
            PbrBundle {
                mesh: meshes.add(sh_mesh),
                material: materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    base_color_texture: Some(assets.terrain_albedo.clone()),
                    perceptual_roughness: 0.96,
                    cull_mode: None,
                    ..default()
                }),
                ..default()
            },
            TrackEntity,
        ));
    }

    // 4. High-Resolution Biome-Blended Alpine Terrain + Procedural Mountain Ranges
    let (min_x, max_x, min_z, max_z) = track.bounds();
    let cx = 0.5 * (min_x + max_x);
    let cz = 0.5 * (min_z + max_z);
    let span = (max_x - min_x).max(max_z - min_z) + 920.0 * ts;
    let terrain_res = 176usize;
    let step = span / terrain_res as f32;
    let half_span = span * 0.5;
    let topo = track.topology();

    let grid_n = terrain_res + 1;
    let mut heights = vec![0.0_f32; grid_n * grid_n];
    let mut nearest_surf = vec![SurfaceType::Asphalt; grid_n * grid_n];
    let mut nearest_dist = vec![f32::MAX; grid_n * grid_n];

    for r in 0..=terrain_res {
        for c in 0..=terrain_res {
            let x = cx - half_span + c as f32 * step;
            let z = cz - half_span + r as f32 * step;

            // Uses the exact same unified road-distance + mountain heightfield as physics!
            let (y, d, surf) = track.render_terrain_sample(x, z);

            let idx = r * grid_n + c;
            heights[idx] = y;
            nearest_surf[idx] = surf;
            nearest_dist[idx] = d;
        }
    }

    let mut t_positions = Vec::with_capacity(grid_n * grid_n);
    let mut t_normals = Vec::with_capacity(grid_n * grid_n);
    let mut t_colors = Vec::with_capacity(grid_n * grid_n);
    let mut t_uvs = Vec::with_capacity(grid_n * grid_n);
    let mut t_indices = Vec::with_capacity(terrain_res * terrain_res * 6);

    for r in 0..=terrain_res {
        for c in 0..=terrain_res {
            let idx = r * grid_n + c;
            let x = cx - half_span + c as f32 * step;
            let z = cz - half_span + r as f32 * step;
            let y = heights[idx];

            // Real finite-difference terrain normal
            let c_l = c.saturating_sub(1);
            let c_r = (c + 1).min(terrain_res);
            let r_d = r.saturating_sub(1);
            let r_u = (r + 1).min(terrain_res);
            let dhdx = (heights[r * grid_n + c_r] - heights[r * grid_n + c_l])
                / ((c_r - c_l).max(1) as f32 * step);
            let dhdz = (heights[r_u * grid_n + c] - heights[r_d * grid_n + c])
                / ((r_u - r_d).max(1) as f32 * step);
            let n = Vec3::new(-dhdx, 1.0, -dhdz).normalize();

            // Archetype & biome-aware coloring: meadows, highland heather, canyon scree,
            // exposed granite cliff faces, and realistic snow-capped peaks!
            let sx_w = x / ts;
            let sz_w = z / ts;
            let noise = ((sx_w * 0.045).sin() * (sz_w * 0.045).cos()) * 0.045
                + ((sx_w * 0.017 + 1.2).cos() * (sz_w * 0.019 - 0.7).sin()) * 0.03;
            let valley_grass = match topo.archetype {
                TerrainArchetype::GlacierBasin => Vec3::new(0.20, 0.30, 0.22),
                TerrainArchetype::HighlandRidge => Vec3::new(0.24, 0.34, 0.17),
                TerrainArchetype::MountainCanyon => Vec3::new(0.30, 0.33, 0.19),
                TerrainArchetype::AlpinePass | TerrainArchetype::RollingValley => {
                    Vec3::new(0.20, 0.37, 0.16)
                }
            };
            let mut col = match nearest_surf[idx] {
                SurfaceType::Asphalt => valley_grass,
                SurfaceType::Gravel => Vec3::new(0.36, 0.33, 0.21),
                SurfaceType::SnowIce => {
                    // Keep snowy terrain slightly cooler/darker grey-blue than the bright white road
                    // so snow roads and curbs remain clearly legible from the hood camera.
                    let snow_f =
                        (1.0 - (nearest_dist[idx] - 25.0 * ts).max(0.0) / (140.0 * ts)).clamp(0.35, 1.0);
                    valley_grass.lerp(Vec3::new(0.66, 0.74, 0.83), snow_f)
                }
            };

            // Sub-alpine dark conifer / heather darkening on mid-elevation foothills
            let sub_alpine = ((y - (topo.tree_line_y - 18.0 * ts)) / (24.0 * ts)).clamp(0.0, 0.55);
            col = col.lerp(Vec3::new(0.18, 0.24, 0.16), sub_alpine * 0.45);

            // Steep hillsides & mountain crags reveal stratified alpine granite / canyon rock
            let steep = (1.0 - n.y).clamp(0.0, 1.0);
            let rock_col = match topo.archetype {
                TerrainArchetype::MountainCanyon => Vec3::new(0.46, 0.38, 0.31),
                TerrainArchetype::GlacierBasin => Vec3::new(0.34, 0.38, 0.44),
                _ => Vec3::new(0.40, 0.41, 0.44),
            };
            let strata = (((y / ts) * 0.35).sin() * 0.04).clamp(-0.04, 0.04);
            let rock_f = ((steep - 0.055) * 4.5).clamp(0.0, 0.92);
            col = col.lerp(rock_col + Vec3::splat(strata), rock_f);

            // High alpine peaks get crisp snow caps, while near-vertical sheer cliff
            // faces shed snow so dark granite ribs cut dramatically through the snowpack!
            let alt_snow = ((y - topo.snow_line_y) / (26.0 * ts)).clamp(0.0, 0.92);
            let snow_hold = (1.0 - ((steep - 0.22) * 3.2).clamp(0.0, 0.85)).clamp(0.15, 1.0);
            let peak_f = (alt_snow * snow_hold).clamp(0.0, 0.90);
            col = col.lerp(Vec3::new(0.72, 0.78, 0.86), peak_f);

            col = (col + Vec3::splat(noise)).clamp(Vec3::splat(0.05), Vec3::splat(0.98));

            t_positions.push([x, y, z]);
            t_normals.push(n.to_array());
            t_colors.push([col.x, col.y, col.z, 1.0]);
            t_uvs.push([sx_w * 0.045, sz_w * 0.045]);
        }
    }

    for r in 0..terrain_res {
        for c in 0..terrain_res {
            let row1 = r * grid_n;
            let row2 = (r + 1) * grid_n;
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
    terrain_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, t_colors);
    terrain_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, t_uvs);
    terrain_mesh.insert_indices(Indices::U32(t_indices));

    commands.spawn((
        PbrBundle {
            mesh: meshes.add(terrain_mesh),
            material: materials.add(StandardMaterial {
                base_color: Color::WHITE,
                base_color_texture: Some(assets.terrain_albedo.clone()),
                perceptual_roughness: 0.96,
                cull_mode: None,
                ..default()
            }),
            ..default()
        },
        TrackEntity,
    ));

    // 5. Sculta Hero Trackside Structures: Start/Finish Gantry & Marshal Tower
    {
        let start_pt = track.at_s(0.0);
        let yaw = start_pt.tangent.x.atan2(start_pt.tangent.y);
        let gy = track.height(start_pt.pos.x, start_pt.pos.z);

        commands.spawn((
            SceneBundle {
                scene: assets.gantry_scene.clone(),
                transform: Transform::from_xyz(start_pt.pos.x, gy - 0.08 * ts, start_pt.pos.z)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::splat(ts)),
                ..default()
            },
            TrackEntity,
        ));

        // Marshal & timing tower overlooking the start straight
        let left_v = Vec2::new(start_pt.tangent.y, -start_pt.tangent.x);
        let booth_x =
            start_pt.pos.x + left_v.x * (start_pt.width * 0.5 + 8.5 * ts) + start_pt.tangent.x * 10.0 * ts;
        let booth_z =
            start_pt.pos.z + left_v.y * (start_pt.width * 0.5 + 8.5 * ts) + start_pt.tangent.y * 10.0 * ts;
        let booth_y = track.height(booth_x, booth_z);
        commands.spawn((
            SceneBundle {
                scene: assets.marshal_booth_scene.clone(),
                transform: Transform::from_xyz(booth_x, booth_y - 0.15 * ts, booth_z)
                    .with_rotation(Quat::from_rotation_y(yaw - std::f32::consts::FRAC_PI_2))
                    .with_scale(Vec3::splat(ts)),
                ..default()
            },
            TrackEntity,
        ));
    }

    // 6. Corner-Aware Sculta Rally Signage (Chevron Boards & Tire Barriers)
    // Placed automatically on the outside of sharp corners on ANY track!
    let mut last_sign_s = -20.0_f32 * ts;
    let mut last_barrier_s = -20.0_f32 * ts;
    for i in 0..total_nodes {
        let k = curvatures[i];
        // Normalised curvature (equivalent 1:1 curvature `k * ts`) so corners get identical props
        let abs_k_norm = k.abs() * ts;
        let s_here = cum_dist[i];

        // Positive curvature = turning left -> outside of corner is RIGHT (-left_dir).
        // Note: in world coords, side_a = Y x fwd points LEFT (+X in body frame).
        let curr = &nodes[i];
        let next = &nodes[(i + 1) % total_nodes];
        let prev = &nodes[(i + total_nodes - 1) % total_nodes];
        let fwd = Vec2::new(next.pos.x - prev.pos.x, next.pos.z - prev.pos.z).normalize_or_zero();
        let left_2d = Vec2::new(fwd.y, -fwd.x);
        let outside_2d = if k > 0.0 { -left_2d } else { left_2d };
        let half_w = curr.width * 0.5;

        if abs_k_norm > 0.020 && (s_here - last_sign_s) > 16.0 * ts {
            last_sign_s = s_here;
            let dist_out = half_w + 3.4 * ts;
            let sx = curr.pos.x + outside_2d.x * dist_out;
            let sz = curr.pos.z + outside_2d.y * dist_out;
            let sy = track.height(sx, sz);
            // Face oncoming traffic (opposite fwd, slightly angled inward toward the road)
            let face_dir = (-fwd * 0.85 - outside_2d * 0.52).normalize_or_zero();
            let yaw = face_dir.x.atan2(face_dir.y);
            commands.spawn((
                SceneBundle {
                    scene: assets.chevron_scene.clone(),
                    transform: Transform::from_xyz(sx, sy - 0.1 * ts, sz)
                        .with_rotation(Quat::from_rotation_y(yaw))
                        .with_scale(Vec3::splat(ts)),
                    ..default()
                },
                TrackEntity,
            ));
        }

        if abs_k_norm > 0.032 && (s_here - last_barrier_s) > 5.5 * ts {
            last_barrier_s = s_here;
            let dist_out = half_w + 2.35 * ts;
            let bx = curr.pos.x + outside_2d.x * dist_out;
            let bz = curr.pos.z + outside_2d.y * dist_out;
            let by = track.height(bx, bz);
            let yaw = fwd.x.atan2(fwd.y) + std::f32::consts::FRAC_PI_2;
            commands.spawn((
                SceneBundle {
                    scene: assets.tire_barrier_scene.clone(),
                    transform: Transform::from_xyz(bx, by - 0.05 * ts, bz)
                        .with_rotation(Quat::from_rotation_y(yaw))
                        .with_scale(Vec3::splat(ts)),
                    ..default()
                },
                TrackEntity,
            ));
        }
    }

    // 7. Dense Track-Aware Sculta Pine Forest & Alpine Boulders (respecting treeline & cliffs)
    let mut rng = Rng::new(scenery_seed ^ 0xA5A5_1337_CAFE_BABE);
    let mut placed_trees = 0usize;
    let max_trees = 210usize;
    let nature_scale = (ts * 1.45).min(1.0);

    for _ in 0..1400 {
        if placed_trees >= max_trees {
            break;
        }
        let x = rng.range(min_x - 210.0 * ts, max_x + 210.0 * ts);
        let z = rng.range(min_z - 210.0 * ts, max_z + 210.0 * ts);

        let (d, _near_y, near_w, near_surf) = track.nearest_road_xz(x, z);
        // Keep a generous rally runoff clearance so trees frame the stage without obstructing the road
        if d < near_w * 0.5 + 11.5 * ts || d > 215.0 * ts {
            continue;
        }

        let ground_y = terrain_height_approx(track, x, z);
        // Natural alpine treeline & cliff check: skip sheer rock faces and high peaks
        if ground_y > topo.tree_line_y {
            continue;
        }
        let d_probe = 2.5 * ts;
        let gx = terrain_height_approx(track, x + d_probe, z) - ground_y;
        let gz = terrain_height_approx(track, x, z + d_probe) - ground_y;
        if (gx * gx + gz * gz).sqrt() / d_probe > 0.62 {
            continue;
        }

        let scale = rng.range(0.85, 1.65) * nature_scale;
        let yaw = rng.range(0.0, std::f32::consts::TAU);
        let scene = if near_surf == SurfaceType::SnowIce || ground_y > topo.snow_line_y - 10.0 * ts {
            assets.snow_pine_scene.clone()
        } else {
            assets.pine_scene.clone()
        };

        commands.spawn((
            SceneBundle {
                scene,
                transform: Transform::from_xyz(x, ground_y - 0.40 * nature_scale, z)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::splat(scale)),
                ..default()
            },
            TrackEntity,
        ));
        placed_trees += 1;
    }

    // Scatter weathered granite boulders along banks, scree slopes and gravel hills
    let mut placed_rocks = 0usize;
    for _ in 0..420 {
        if placed_rocks >= 56 {
            break;
        }
        let x = rng.range(min_x - 160.0 * ts, max_x + 160.0 * ts);
        let z = rng.range(min_z - 160.0 * ts, max_z + 160.0 * ts);
        let (d, _near_y, near_w, _surf) = track.nearest_road_xz(x, z);
        if d < near_w * 0.5 + 9.0 * ts || d > 165.0 * ts {
            continue;
        }
        let ground_y = terrain_height_approx(track, x, z);
        let sx = rng.range(0.75, 2.25) * nature_scale;
        let sy = rng.range(0.60, 1.75) * nature_scale;
        let sz = rng.range(0.75, 2.25) * nature_scale;
        let yaw = rng.range(0.0, std::f32::consts::TAU);
        commands.spawn((
            SceneBundle {
                scene: assets.boulder_scene.clone(),
                transform: Transform::from_xyz(x, ground_y - 0.20 * nature_scale, z)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::new(sx, sy, sz)),
                ..default()
            },
            TrackEntity,
        ));
        placed_rocks += 1;
    }
}

/// Matches the visual terrain height (using `track.render_terrain_sample`) so
/// scattered trees and boulders sit firmly planted on hillsides and embankments.
fn terrain_height_approx(track: &Track, x: f32, z: f32) -> f32 {
    track.render_terrain_sample(x, z).0
}

// ---------------------------------------------------------------------------
// Procedural Sky Dome & Seamless PBR Textures
// ---------------------------------------------------------------------------

fn build_sky_dome_mesh(radius: f32, slices: usize, stacks: usize) -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();

    let sun_dir = Vec3::new(0.55, 0.65, 0.52).normalize();

    for st in 0..=stacks {
        let phi = (st as f32 / stacks as f32) * std::f32::consts::FRAC_PI_2 * 1.15 - 0.12;
        let y = phi.sin() * radius;
        let r = phi.cos() * radius;
        let elev = ((phi + 0.05) / std::f32::consts::FRAC_PI_2).clamp(0.0, 1.0);

        for sl in 0..=slices {
            let theta = (sl as f32 / slices as f32) * std::f32::consts::TAU;
            let x = theta.cos() * r;
            let z = theta.sin() * r;
            let dir = Vec3::new(x, y, z).normalize();

            // Horizon mist -> crisp alpine mid-sky -> deep zenith azure
            let horizon = Vec3::new(0.76, 0.86, 0.96);
            let mid = Vec3::new(0.42, 0.67, 0.94);
            let zenith = Vec3::new(0.16, 0.39, 0.78);
            let mut sky = if elev < 0.35 {
                horizon.lerp(mid, elev / 0.35)
            } else {
                mid.lerp(zenith, (elev - 0.35) / 0.65)
            };

            // Warm solar glow around the sun direction
            let sun_dot = dir.dot(sun_dir).max(0.0);
            sky += Vec3::new(1.0, 0.92, 0.75) * sun_dot.powf(24.0) * 0.55;
            sky += Vec3::new(1.0, 0.96, 0.86) * sun_dot.powf(3.0) * 0.08;

            // Soft wispy high-altitude cloud bands
            let cloud = ((theta * 3.0 + elev * 5.0).sin() * (theta * 7.0 - elev * 8.0).cos() * 0.5 + 0.5)
                .powf(3.0)
                * (1.0 - (elev - 0.32).abs() * 2.4).clamp(0.0, 1.0);
            sky = sky.lerp(Vec3::new(0.96, 0.97, 0.99), cloud * 0.35);
            sky = sky.clamp(Vec3::ZERO, Vec3::ONE);

            positions.push([x, y, z]);
            normals.push((-dir).to_array());
            colors.push([sky.x, sky.y, sky.z, 1.0]);
        }
    }

    let stride = slices + 1;
    for st in 0..stacks {
        for sl in 0..slices {
            let i0 = (st * stride + sl) as u32;
            let i1 = i0 + 1;
            let i2 = ((st + 1) * stride + sl) as u32;
            let i3 = i2 + 1;
            // Inward-facing triangles
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[inline]
fn hash2(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0
}

fn tiled_value_noise(u: f32, v: f32, period: u32) -> f32 {
    let fx = u * period as f32;
    let fy = v * period as f32;
    let x0 = (fx.floor() as i32).rem_euclid(period as i32) as u32;
    let y0 = (fy.floor() as i32).rem_euclid(period as i32) as u32;
    let x1 = (x0 + 1) % period;
    let y1 = (y0 + 1) % period;
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let n00 = hash2(x0, y0);
    let n10 = hash2(x1, y0);
    let n01 = hash2(x0, y1);
    let n11 = hash2(x1, y1);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

/// Procedural tileable road surface texture (multiplied by vertex surface tint).
/// Features micro-aggregate grain, subtle dual wheel-track wear grooves, crisp
/// roadside edge lines, and a faint dashed rally centerline.
fn make_road_texture(size: u32) -> Image {
    let mut data = vec![255u8; (size * size * 4) as usize];
    for py in 0..size {
        let v = py as f32 / size as f32;
        for px in 0..size {
            let u = px as f32 / size as f32;

            // Multi-octave grain for realistic tarmac/gravel/snow surface feel
            let n1 = tiled_value_noise(u, v, 16);
            let n2 = tiled_value_noise(u, v, 64);
            let n3 = tiled_value_noise(u, v, 192);
            let grain = 0.84 + 0.14 * n1 + 0.10 * n2 + 0.08 * n3;

            // Subtle longitudinal wheel ruts / rubber tracks around u = 0.32 & 0.68
            let rut_l = (-((u - 0.32) / 0.075).powi(2)).exp();
            let rut_r = (-((u - 0.68) / 0.075).powi(2)).exp();
            let mut shade = grain * (1.0 - 0.11 * (rut_l + rut_r));

            // Edge darkening where dust/marbles accumulate near the curbs
            let edge_dist = u.min(1.0 - u);
            if edge_dist < 0.025 {
                shade *= 0.82;
            }

            // Crisp continuous white roadside boundary lines (great visual cue!)
            let is_edge_line = (u > 0.032 && u < 0.052) || (u > 0.948 && u < 0.968);
            // Subtle dashed centerline
            let is_center_dash = (u - 0.5).abs() < 0.008 && (v % 0.5) < 0.24;

            let (r, g, b) = if is_edge_line {
                let wear = 0.90 + 0.10 * n2;
                (1.0 * wear, 1.0 * wear, 0.98 * wear)
            } else if is_center_dash {
                let wear = 0.85 + 0.12 * n2;
                (0.98 * wear, 0.92 * wear, 0.68 * wear)
            } else {
                // Keep base surface texture ~0.78 sRGB (~0.58 linear) so painted white/yellow
                // lane lines read crisply while Gravel and Snow/Ice retain vibrant sunlit albedo.
                let s = (shade * 0.78).clamp(0.45, 0.88);
                (s, s, s)
            };

            let idx = ((py * size + px) * 4) as usize;
            data[idx] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }

    let mut img = Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        anisotropy_clamp: 8,
        ..ImageSamplerDescriptor::linear()
    });
    img
}

/// Seamless organic grass / dirt / snow detail texture multiplied by biome vertex color.
fn make_terrain_texture(size: u32) -> Image {
    let mut data = vec![255u8; (size * size * 4) as usize];
    for py in 0..size {
        let v = py as f32 / size as f32;
        for px in 0..size {
            let u = px as f32 / size as f32;
            let n1 = tiled_value_noise(u, v, 8);
            let n2 = tiled_value_noise(u, v, 32);
            let n3 = tiled_value_noise(u, v, 128);
            let s = (0.76 + 0.22 * n1 + 0.14 * n2 + 0.10 * n3).clamp(0.55, 1.0);
            let idx = ((py * size + px) * 4) as usize;
            data[idx] = (s * 255.0) as u8;
            data[idx + 1] = ((s * 1.02).min(1.0) * 255.0) as u8;
            data[idx + 2] = ((s * 0.96) * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }
    let mut img = Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        anisotropy_clamp: 4,
        ..ImageSamplerDescriptor::linear()
    });
    img
}

/// Crisp checkered Start/Finish road marking texture.
fn make_checker_texture(size: u32) -> Image {
    let mut data = vec![255u8; (size * size * 4) as usize];
    let cols = 16;
    let rows = 4;
    for py in 0..size {
        let r = (py * rows / size) % 2;
        for px in 0..size {
            let c = (px * cols / size) % 2;
            let val = if (r + c) % 2 == 0 { 242u8 } else { 26u8 };
            let idx = ((py * size + px) * 4) as usize;
            data[idx] = val;
            data[idx + 1] = val;
            data[idx + 2] = val;
            data[idx + 3] = 255;
        }
    }
    Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}
