//! Tesla FSD-style real-time visualization of the camera model's estimated track.
//!
//! Visualizes **STRICTLY** what the onboard camera + 6-DOF IMU + CAN-bus perception
//! pipeline currently believes about the world — zero ground-truth `Track` access!
//!
//! Includes:
//! 1. **3D World-Space AR Overlay** (`RenderLayers::layer(1)` so it NEVER enters
//!    the AI's raw `SensorHoodCamera` pixels on layer 0!): glowing surface-colored
//!    perceived road boundaries, centerline, surface-transition warning bar, curb
//!    VIO feature ticks, and the iconic Tesla-blue planned path ribbon.
//! 2. **2D Bird's-Eye-View (BEV) FSD Panel** (top-right dynamic RGBA canvas):
//!    top-down estimated road corridor, 105 deg camera FOV cone, range arcs,
//!    Tesla-blue trajectory ribbon, ego car with live steered front wheels, VIO
//!    drift-velocity arrow, and per-wheel CAN-bus slip/lockup indicators.

use bevy::prelude::*;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::view::RenderLayers;

use driftmaster_core::physics::SurfaceType;
use driftmaster_core::vision_net::ground_truth_road_target;

use crate::sim::{Car, Circuit};
use crate::vision_bridge::Autopilot;

pub const BEV_W: usize = 240;
pub const BEV_H: usize = 300;

/// Toggleable resource + dynamic texture handle for the Tesla FSD visualizer.
#[derive(Resource)]
pub struct FsdVizState {
    pub enabled: bool,
    pub bev_image: Handle<Image>,
}

/// Marker on the top-right FSD BEV UI card so `[V]` can show/hide it cleanly.
#[derive(Component)]
pub struct FsdBevPanel;

/// Marker on the small FSD status footer text inside the BEV card.
#[derive(Component)]
pub struct FsdBevCaption;

pub struct FsdVisualizationPlugin;

impl Plugin for FsdVisualizationPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_fsd_viz).add_systems(
            Update,
            (
                toggle_fsd_viz_system,
                update_fsd_bev_canvas_system,
                draw_fsd_3d_ar_overlay_system,
            ),
        );
    }
}

fn setup_fsd_viz(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut gizmo_store: ResMut<GizmoConfigStore>,
) {
    // Route all 3D FSD AR gizmos exclusively to RenderLayer 1 so the player's
    // Hood/Chase cameras display them while SensorHoodCamera (layer 0) stays 100% pure!
    let (config, _) = gizmo_store.config_mut::<DefaultGizmoConfigGroup>();
    config.render_layers = RenderLayers::layer(1);
    config.line_width = 3.2;

    let img = Image::new_fill(
        Extent3d {
            width: BEV_W as u32,
            height: BEV_H as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[10, 16, 26, 235],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    let bev_handle = images.add(img);

    commands.insert_resource(FsdVizState {
        enabled: true,
        bev_image: bev_handle.clone(),
    });

    // Sleek Tesla FSD Bird's-Eye-View card pinned to top-right
    commands
        .spawn((
            NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    top: Val::Px(14.0),
                    right: Val::Px(14.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    padding: UiRect::all(Val::Px(8.0)),
                    row_gap: Val::Px(6.0),
                    border: UiRect::all(Val::Px(1.5)),
                    ..default()
                },
                background_color: BackgroundColor(Color::srgba(0.03, 0.06, 0.11, 0.84)),
                border_color: BorderColor(Color::srgba(0.16, 0.58, 0.96, 0.65)),
                ..default()
            },
            FsdBevPanel,
        ))
        .with_children(|parent| {
            parent.spawn(TextBundle::from_section(
                "FSD VISION - ESTIMATED TRACK",
                TextStyle {
                    font_size: 12.0,
                    color: Color::srgb(0.45, 0.86, 1.0),
                    ..default()
                },
            ));
            parent.spawn(ImageBundle {
                style: Style {
                    width: Val::Px(BEV_W as f32),
                    height: Val::Px(BEV_H as f32),
                    ..default()
                },
                image: UiImage::new(bev_handle),
                ..default()
            });
            parent.spawn((
                TextBundle::from_section(
                    "CYAN:Tarmac  AMBER:Gravel  ICE:Snow\nBLUE:Policy Path   [V] Toggle FSD",
                    TextStyle {
                        font_size: 10.5,
                        color: Color::srgb(0.76, 0.84, 0.94),
                        ..default()
                    },
                ),
                FsdBevCaption,
            ));
        });
}

fn toggle_fsd_viz_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut state: ResMut<FsdVizState>,
    mut panel_q: Query<&mut Visibility, With<FsdBevPanel>>,
) {
    if keyboard.just_pressed(KeyCode::KeyV) {
        state.enabled = !state.enabled;
        for mut vis in panel_q.iter_mut() {
            *vis = if state.enabled {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 3D World-Space Tesla FSD AR Overlay (RenderLayer 1 ONLY!)
// ---------------------------------------------------------------------------

fn surface_ar_color(s: SurfaceType) -> Color {
    match s {
        SurfaceType::Asphalt => Color::srgba(0.05, 0.88, 1.0, 0.92),
        SurfaceType::Gravel => Color::srgba(1.0, 0.72, 0.12, 0.95),
        SurfaceType::SnowIce => Color::srgba(0.62, 0.92, 1.0, 0.95),
    }
}

fn draw_fsd_3d_ar_overlay_system(
    mut gizmos: Gizmos,
    state: Res<FsdVizState>,
    autopilot: Res<Autopilot>,
    circuit: Res<Circuit>,
    car_query: Query<&Transform, With<Car>>,
) {
    if !state.enabled {
        return;
    }
    let Ok(car_tf) = car_query.get_single() else {
        return;
    };

    // Body-frame road plane sits ~0.49 m below the chassis CG; lift AR overlay +0.14 m above tarmac,
    // and add each slice's true 3D body-frame hill elevation `y_body` so both the emerald GT and
    // glowing CNN road hug 42 m alpine climbs and plunges!
    let ground_y_body = -0.35_f32;
    let to_world = |x_body: f32, y_body: f32, z_body: f32, y_lift: f32| -> Vec3 {
        car_tf.transform_point(Vec3::new(x_body, ground_y_body + y_body + y_lift, z_body))
    };

    // In Calibration Mode ([B] / --calibrate), also draw the ACTUAL Ground-Truth road
    // in crisp emerald green so you can visually verify CNN camera alignment in 3D!
    if autopilot.calibration_sine_wave {
        let core_tf = driftmaster_core::Transform {
            translation: car_tf.translation,
            rotation: car_tf.rotation,
        };
        let (_, gt_road) = ground_truth_road_target(&circuit, &core_tf, &autopilot.config);
        let gt_col = Color::srgba(0.14, 1.0, 0.45, 0.90);
        for w in gt_road.samples.windows(2) {
            let a = w[0];
            let b = w[1];
            if a.z > 82.0 {
                break;
            }
            let ha = a.width * 0.5;
            let hb = b.width * 0.5;
            gizmos.line(
                to_world(a.x + ha, a.y, a.z, 0.16),
                to_world(b.x + hb, b.y, b.z, 0.16),
                gt_col,
            );
            gizmos.line(
                to_world(a.x - ha, a.y, a.z, 0.16),
                to_world(b.x - hb, b.y, b.z, 0.16),
                gt_col,
            );
            gizmos.line(
                to_world(a.x, a.y, a.z, 0.14),
                to_world(b.x, b.y, b.z, 0.14),
                gt_col.with_alpha(0.55),
            );
        }
    }

    let road = autopilot.pilot.last_road();
    if !road.valid || road.samples.len() < 2 {
        return;
    }

    // Smooth perceived sample centerlines, 3D hill y(z), & widths gently for silky FSD-style AR lines
    let n = road.samples.len();
    let smooth: Vec<(f32, f32, f32, f32, SurfaceType)> = (0..n)
        .map(|i| {
            let lo = i.saturating_sub(1);
            let hi = (i + 1).min(n - 1);
            let cnt = (hi - lo + 1) as f32;
            let sx = (lo..=hi).map(|j| road.samples[j].x).sum::<f32>() / cnt;
            let sy = (lo..=hi).map(|j| road.samples[j].y).sum::<f32>() / cnt;
            let sw = (lo..=hi).map(|j| road.samples[j].width).sum::<f32>() / cnt;
            (road.samples[i].z, sx, sy, sw, road.samples[i].surface)
        })
        .collect();

    // Perceived left/right road boundaries & dashed centerline strictly from camera samples
    for (idx, w) in smooth.windows(2).enumerate() {
        let (az, ax, ay, aw, asurf) = w[0];
        let (bz, bx, by, bw, _) = w[1];
        if az > 82.0 {
            break;
        }
        let col = surface_ar_color(asurf);
        let half_a = aw * 0.5;
        let half_b = bw * 0.5;

        // Left & right glowing lane edges
        gizmos.line(
            to_world(ax + half_a, ay, az, 0.05),
            to_world(bx + half_b, by, bz, 0.05),
            col,
        );
        gizmos.line(
            to_world(ax - half_a, ay, az, 0.05),
            to_world(bx - half_b, by, bz, 0.05),
            col,
        );

        // Subtle cross-ribs every 5 slices so depth & perceived width read clearly
        if idx % 5 == 0 {
            let rib_col = col.with_alpha(0.14);
            gizmos.line(
                to_world(ax + half_a, ay, az, 0.02),
                to_world(ax - half_a, ay, az, 0.02),
                rib_col,
            );
        }

        // Dashed perceived centerline
        if idx % 2 == 0 {
            gizmos.line(
                to_world(ax, ay, az, 0.03),
                to_world(bx, by, bz, 0.03),
                Color::srgba(0.85, 0.96, 1.0, 0.40),
            );
        }
    }

    // Surface transition warning gate when camera spots lower-grip Gravel or Snow/Ice ahead
    if let Some(d_trans) = road.transition_dist {
        if d_trans < 54.0 {
            let cx = road.target_x_at(d_trans).unwrap_or(road.road_center_x);
            let cy = road.target_y_at(d_trans);
            let hw = road.road_width * 0.5;
            let warn_col = surface_ar_color(road.ahead_surface);
            gizmos.line(
                to_world(cx + hw, cy, d_trans, 0.12),
                to_world(cx - hw, cy, d_trans, 0.12),
                warn_col,
            );
            gizmos.line(
                to_world(cx + hw, cy, d_trans, 0.35),
                to_world(cx - hw, cy, d_trans, 0.35),
                warn_col.with_alpha(0.55),
            );
        }
    }

    // Visual Odometry detected curb-edge feature ticks
    let hw_nom = road.road_width * 0.5;
    for &(z, is_left) in &autopilot.pilot.vio().latest_curb_edges {
        let cx = road.target_x_at(z).unwrap_or(road.road_center_x);
        let cy = road.target_y_at(z);
        let ex = if is_left { cx + hw_nom } else { cx - hw_nom };
        gizmos.line(
            to_world(ex, cy, z, 0.05),
            to_world(ex, cy, z, 0.45),
            Color::srgba(1.0, 0.25, 0.55, 0.90),
        );
    }

    // Tesla FSD Blue Driving Path Ribbon ("Blue Tentacle")
    // Smoothly blends the car's current steered heading/velocity out onto the camera's
    // perceived 3D centerline so the driver sees the exact path the neural pilot is tracking.
    let steer_rad = autopilot.latest_veh.steering_angle;
    let slip_rad = autopilot.pilot.vio().body_slip_rad();
    let y0_r = road.target_y_at(2.3);
    let mut prev_c = to_world(0.0, y0_r, 2.3, 0.08);
    let mut prev_l = to_world(0.75, y0_r, 2.3, 0.06);
    let mut prev_r = to_world(-0.75, y0_r, 2.3, 0.06);

    let max_z = road
        .samples
        .last()
        .map_or(32.0, |s| s.z.min(42.0))
        .max(12.0);
    let steps = 16;
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let z = 2.3 + t * (max_z - 2.3);
        let road_x = road.target_x_at(z).unwrap_or(road.road_center_x);
        let road_y = road.target_y_at(z);
        // Immediate trajectory bends with steering + body slip, then smoothly merges to perceived lane
        let init_x = (z - 2.3) * (steer_rad * 0.55 - slip_rad * 0.65);
        let blend = (t * t * (3.0 - 2.0 * t)).clamp(0.0, 1.0);
        let px = init_x * (1.0 - blend) + road_x * blend;
        let half_ribbon = 0.78 * (1.0 - 0.35 * t);

        let cur_c = to_world(px, road_y, z, 0.08);
        let cur_l = to_world(px + half_ribbon, road_y, z, 0.06);
        let cur_r = to_world(px - half_ribbon, road_y, z, 0.06);

        let alpha = (1.0 - 0.65 * t).clamp(0.2, 0.95);
        let blue_core = Color::srgba(0.16, 0.60, 1.0, alpha);
        let blue_edge = Color::srgba(0.32, 0.85, 1.0, alpha * 0.72);

        gizmos.line(prev_c, cur_c, blue_core);
        gizmos.line(prev_l, cur_l, blue_edge);
        gizmos.line(prev_r, cur_r, blue_edge);

        prev_c = cur_c;
        prev_l = cur_l;
        prev_r = cur_r;
    }
}

// ---------------------------------------------------------------------------
// 2. 2D Tesla FSD Bird's-Eye-View (BEV) Dynamic RGBA Canvas
// ---------------------------------------------------------------------------

fn update_fsd_bev_canvas_system(
    state: Res<FsdVizState>,
    autopilot: Res<Autopilot>,
    circuit: Res<Circuit>,
    car_query: Query<&Transform, With<Car>>,
    mut images: ResMut<Assets<Image>>,
    mut cap_q: Query<&mut Text, With<FsdBevCaption>>,
) {
    if !state.enabled {
        return;
    }
    let Some(img) = images.get_mut(&state.bev_image) else {
        return;
    };

    let mut fb = Canvas::new(BEV_W, BEV_H, &mut img.data);
    fb.clear([10, 16, 26, 238]);

    let cx = (BEV_W / 2) as f32;
    let cy = (BEV_H - 34) as f32;
    let scale = 2.95_f32; // pixels per metre -> shows up to 88 m forward!

    let to_px = |x_m: f32, z_m: f32| -> (f32, f32) { (cx - x_m * scale, cy - z_m * scale) };

    // 1. Subtle 113-deg horizontal windshield camera FOV cone & concentric range rings (20..80 m)
    let half_fov = 56.5_f32.to_radians();
    let fov_len = 86.0_f32;
    let (fx_l, fy_l) = to_px(fov_len * half_fov.sin(), fov_len * half_fov.cos());
    let (fx_r, fy_r) = to_px(-fov_len * half_fov.sin(), fov_len * half_fov.cos());
    fb.draw_line_aa(cx, cy - 6.0, fx_l, fy_l, [36, 62, 96, 130]);
    fb.draw_line_aa(cx, cy - 6.0, fx_r, fy_r, [36, 62, 96, 130]);

    for &dist_m in &[20.0_f32, 40.0, 60.0, 80.0] {
        let r = dist_m * scale;
        let segs = 28;
        for i in 0..segs {
            let a0 = -half_fov + (i as f32 / segs as f32) * 2.0 * half_fov;
            let a1 = -half_fov + ((i + 1) as f32 / segs as f32) * 2.0 * half_fov;
            fb.draw_line_aa(
                cx - r * a0.sin(),
                cy - r * a0.cos(),
                cx - r * a1.sin(),
                cy - r * a1.cos(),
                [28, 46, 72, 115],
            );
        }
    }

    let road = autopilot.pilot.last_road();
    let vio = autopilot.pilot.vio();
    let veh = &autopilot.latest_veh;

    // 2. Camera-estimated road corridor (filled translucent surface + glowing edges)
    if road.valid && road.samples.len() >= 2 {
        for w in road.samples.windows(2) {
            let a = w[0];
            let b = w[1];
            if a.z > 88.0 {
                break;
            }
            let ha = a.width * 0.5;
            let hb = b.width * 0.5;
            let p0 = to_px(a.x + ha, a.z);
            let p1 = to_px(a.x - ha, a.z);
            let p2 = to_px(b.x - hb, b.z);
            let p3 = to_px(b.x + hb, b.z);

            let fill = match a.surface {
                SurfaceType::Asphalt => [26, 48, 68, 175],
                SurfaceType::Gravel => [88, 60, 24, 185],
                SurfaceType::SnowIce => [70, 122, 158, 195],
            };
            fb.fill_quad(p0, p1, p2, p3, fill);

            let edge = match a.surface {
                SurfaceType::Asphalt => [15, 224, 255, 245],
                SurfaceType::Gravel => [255, 184, 38, 250],
                SurfaceType::SnowIce => [170, 236, 255, 255],
            };
            fb.draw_thick_line(p0.0, p0.1, p3.0, p3.1, 1.5, edge);
            fb.draw_thick_line(p1.0, p1.1, p2.0, p2.1, 1.5, edge);

            // Centerline
            let c0 = to_px(a.x, a.z);
            let c1 = to_px(b.x, b.z);
            fb.draw_line_aa(c0.0, c0.1, c1.0, c1.1, [160, 225, 255, 115]);
        }

        // Surface transition warning bar across estimated road
        if let Some(d_trans) = road.transition_dist {
            if d_trans < 84.0 {
                let x_c = road.target_x_at(d_trans).unwrap_or(road.road_center_x);
                let hw = road.road_width * 0.5;
                let l = to_px(x_c + hw, d_trans);
                let r = to_px(x_c - hw, d_trans);
                let col = match road.ahead_surface {
                    SurfaceType::SnowIce => [145, 232, 255, 255],
                    SurfaceType::Gravel => [255, 190, 45, 255],
                    SurfaceType::Asphalt => [100, 230, 255, 255],
                };
                fb.draw_thick_line(l.0, l.1, r.0, r.1, 2.0, col);
            }
        }

        // Curb-edge VIO lock dots
        let hw = road.road_width * 0.5;
        for &(z, is_left) in &vio.latest_curb_edges {
            let x_c = road.target_x_at(z).unwrap_or(road.road_center_x);
            let ex = if is_left { x_c + hw } else { x_c - hw };
            let (px, py) = to_px(ex, z);
            fb.fill_circle(px, py, 2.2, [255, 65, 130, 240]);
        }

        // 3. Tesla-Blue Planned Path Ribbon ("Blue Tentacle")
        let steer_rad = veh.steering_angle;
        let slip_rad = vio.body_slip_rad();
        let max_z = road.samples.last().map_or(36.0, |s| s.z.min(62.0)).max(12.0);
        let mut prev = to_px(0.0, 2.2);
        for i in 1..=18 {
            let t = i as f32 / 18.0;
            let z = 2.2 + t * (max_z - 2.2);
            let road_x = road.target_x_at(z).unwrap_or(road.road_center_x);
            let init_x = (z - 2.2) * (steer_rad * 0.55 - slip_rad * 0.65);
            let blend = t * t * (3.0 - 2.0 * t);
            let x = init_x * (1.0 - blend) + road_x * blend;
            let cur = to_px(x, z);
            let alpha = ((1.0 - 0.55 * t) * 235.0) as u8;
            // Soft outer blue glow + bright Tesla-blue core
            fb.draw_thick_line(prev.0, prev.1, cur.0, cur.1, 3.8, [28, 130, 255, alpha / 2]);
            fb.draw_thick_line(prev.0, prev.1, cur.0, cur.1, 2.0, [65, 195, 255, alpha]);
            prev = cur;
        }
    }

    // In Calibration Mode ([B] / --calibrate), overlay exact Ground-Truth road in emerald green
    // right on top of the camera CNN prediction & compute live lateral error (m)!
    let mut cal_err_str: Option<String> = None;
    if autopilot.calibration_sine_wave {
        if let Ok(car_tf) = car_query.get_single() {
            let core_tf = driftmaster_core::Transform {
                translation: car_tf.translation,
                rotation: car_tf.rotation,
            };
            let (_, gt_road) = ground_truth_road_target(&circuit, &core_tf, &autopilot.config);
            for w in gt_road.samples.windows(2) {
                let a = w[0];
                let b = w[1];
                if a.z > 88.0 {
                    break;
                }
                let ha = a.width * 0.5;
                let hb = b.width * 0.5;
                let l0 = to_px(a.x + ha, a.z);
                let l1 = to_px(b.x + hb, b.z);
                let r0 = to_px(a.x - ha, a.z);
                let r1 = to_px(b.x - hb, b.z);
                let c0 = to_px(a.x, a.z);
                let c1 = to_px(b.x, b.z);
                fb.draw_line_aa(l0.0, l0.1, l1.0, l1.1, [45, 255, 125, 235]);
                fb.draw_line_aa(r0.0, r0.1, r1.0, r1.1, [45, 255, 125, 235]);
                fb.draw_line_aa(c0.0, c0.1, c1.0, c1.1, [45, 255, 125, 160]);
            }
            let e10 = (road.target_x_at(10.0).unwrap_or(0.0) - gt_road.target_x_at(10.0).unwrap_or(0.0)).abs();
            let e31 = (road.target_x_at(31.0).unwrap_or(0.0) - gt_road.target_x_at(31.0).unwrap_or(0.0)).abs();
            let e62 = (road.target_x_at(62.0).unwrap_or(0.0) - gt_road.target_x_at(62.0).unwrap_or(0.0)).abs();
            cal_err_str = Some(format!(
                "GREEN=GT  CYAN=CNN | Err @10/31/62m:\n{:.2}m / {:.2}m / {:.2}m  [B] Exit Calib",
                e10, e31, e62
            ));
        }
    }

    // 4. VIO Velocity / Drift-Slip Vector Arrow from Ego Car CG
    let spd = vio.speed();
    if spd > 1.0 {
        let len_m = (spd * 0.55).clamp(3.0, 14.0);
        let dir_x = vio.vel_body.x / spd;
        let dir_z = vio.vel_body.z / spd;
        let tip = to_px(dir_x * len_m, dir_z * len_m);
        let drifting = vio.body_slip_rad().abs() > 7.5_f32.to_radians();
        let vec_col = if drifting {
            [255, 210, 45, 245]
        } else {
            [60, 245, 150, 230]
        };
        fb.draw_thick_line(cx, cy, tip.0, tip.1, 1.5, vec_col);
        fb.fill_circle(tip.0, tip.1, 2.3, vec_col);
    }

    // 5. Ego Rally Car Silhouette + Live Steered Front Wheels + CAN-bus Wheel Slip Colors
    let car_hw = 1.02 * scale;
    let car_hl = 2.15 * scale;
    fb.fill_rect(
        cx - car_hw,
        cy - car_hl,
        cx + car_hw,
        cy + car_hl,
        [228, 236, 248, 245],
    );
    // Red rally stripe & dark windshield on ego icon
    fb.fill_rect(
        cx - car_hw + 1.5,
        cy - car_hl + 2.0,
        cx + car_hw - 1.5,
        cy - 1.0,
        [210, 45, 48, 245],
    );
    fb.fill_rect(
        cx - car_hw + 1.5,
        cy - 1.5,
        cx + car_hw - 1.5,
        cy + 3.0,
        [24, 34, 48, 255],
    );

    // 4 wheels colored by live CAN-bus wheel speed vs VIO chassis speed (green = grip,
    // orange/red = spinning faster than car, magenta = locking under brake/handbrake!)
    let ws = veh.wheel_speeds_mps();
    let v_ref = vio.vel_body.z;
    let wheel_offsets = [
        (1.15_f32, 1.38_f32, true),   // FL
        (-1.15_f32, 1.38_f32, true),  // FR
        (1.15_f32, -1.38_f32, false), // RL
        (-1.15_f32, -1.38_f32, false), // RR
    ];
    for (i, &(wx_m, wz_m, is_front)) in wheel_offsets.iter().enumerate() {
        let slip_v = ws[i] - v_ref;
        let w_col = if slip_v > 2.8 {
            [255, 95, 35, 255] // Wheelspin!
        } else if slip_v < -2.8 {
            [225, 70, 255, 255] // Lockup!
        } else {
            [70, 235, 145, 255] // Clean grip
        };
        let (wx, wy) = to_px(wx_m, wz_m);
        let ang = if is_front { -veh.steering_angle } else { 0.0 };
        let dx = ang.sin() * 3.8;
        let dy = -ang.cos() * 3.8;
        fb.draw_thick_line(wx - dx, wy - dy, wx + dx, wy + dy, 2.2, w_col);
    }

    // Update compact caption below the BEV canvas
    let pt = &autopilot.pilot.telemetry;
    for mut text in cap_q.iter_mut() {
        if let Some(ref cal) = cal_err_str {
            text.sections[0].value = cal.clone();
        } else {
            let mode_tag = if pt.neural_active {
                "CNN+PPO (NO ESP)"
            } else {
                "SENSOR-ONLY"
            };
            text.sections[0].value = format!(
                "{mode_tag} | Surf:{:?}->{:?}\nWheels(m/s): {:.0}/{:.0}/{:.0}/{:.0} [V] FSD",
                pt.near_surface, pt.ahead_surface, ws[0], ws[1], ws[2], ws[3]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal Fast 2D Software Rasterizer for the BEV RGBA Buffer
// ---------------------------------------------------------------------------

struct Canvas<'a> {
    w: usize,
    h: usize,
    data: &'a mut [u8],
}

impl<'a> Canvas<'a> {
    fn new(w: usize, h: usize, data: &'a mut [u8]) -> Self {
        Self { w, h, data }
    }

    fn clear(&mut self, rgba: [u8; 4]) {
        for px in self.data.chunks_exact_mut(4) {
            px.copy_from_slice(&rgba);
        }
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, rgba: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 4;
        let a = rgba[3] as f32 / 255.0;
        let inv = 1.0 - a;
        self.data[idx] = (rgba[0] as f32 * a + self.data[idx] as f32 * inv) as u8;
        self.data[idx + 1] = (rgba[1] as f32 * a + self.data[idx + 1] as f32 * inv) as u8;
        self.data[idx + 2] = (rgba[2] as f32 * a + self.data[idx + 2] as f32 * inv) as u8;
        self.data[idx + 3] = 245;
    }

    fn fill_rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, rgba: [u8; 4]) {
        let min_x = (x0.min(x1).floor() as i32).max(0);
        let max_x = (x0.max(x1).ceil() as i32).min(self.w as i32 - 1);
        let min_y = (y0.min(y1).floor() as i32).max(0);
        let max_y = (y0.max(y1).ceil() as i32).min(self.h as i32 - 1);
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                self.blend_px(x, y, rgba);
            }
        }
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, rgba: [u8; 4]) {
        let r2 = r * r;
        let min_x = ((cx - r).floor() as i32).max(0);
        let max_x = ((cx + r).ceil() as i32).min(self.w as i32 - 1);
        let min_y = ((cy - r).floor() as i32).max(0);
        let max_y = ((cy + r).ceil() as i32).min(self.h as i32 - 1);
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                if dx * dx + dy * dy <= r2 {
                    self.blend_px(x, y, rgba);
                }
            }
        }
    }

    fn draw_line_aa(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, rgba: [u8; 4]) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        if steps <= 0 {
            self.blend_px(x0 as i32, y0 as i32, rgba);
            return;
        }
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            self.blend_px((x0 + dx * t).round() as i32, (y0 + dy * t).round() as i32, rgba);
        }
    }

    fn draw_thick_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, radius: f32, rgba: [u8; 4]) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let steps = (dx.abs().max(dy.abs()) * 1.2).ceil() as i32;
        let r_i = radius.ceil() as i32;
        let r2 = radius * radius;
        for i in 0..=steps.max(1) {
            let t = i as f32 / steps.max(1) as f32;
            let px = x0 + dx * t;
            let py = y0 + dy * t;
            let bx = px.round() as i32;
            let by = py.round() as i32;
            for oy in -r_i..=r_i {
                for ox in -r_i..=r_i {
                    if (ox * ox + oy * oy) as f32 <= r2 {
                        self.blend_px(bx + ox, by + oy, rgba);
                    }
                }
            }
        }
    }

    fn fill_quad(
        &mut self,
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        p3: (f32, f32),
        rgba: [u8; 4],
    ) {
        self.fill_tri(p0, p1, p2, rgba);
        self.fill_tri(p0, p2, p3, rgba);
    }

    fn fill_tri(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), rgba: [u8; 4]) {
        let min_x = (a.0.min(b.0).min(c.0).floor() as i32).max(0);
        let max_x = (a.0.max(b.0).max(c.0).ceil() as i32).min(self.w as i32 - 1);
        let min_y = (a.1.min(b.1).min(c.1).floor() as i32).max(0);
        let max_y = (a.1.max(b.1).max(c.1).ceil() as i32).min(self.h as i32 - 1);

        let edge = |u: (f32, f32), v: (f32, f32), p: (f32, f32)| -> f32 {
            (p.0 - u.0) * (v.1 - u.1) - (p.1 - u.1) * (v.0 - u.0)
        };
        let area = edge(a, b, c);
        if area.abs() < 1e-3 {
            return;
        }
        let sgn = area.signum();
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = (x as f32 + 0.5, y as f32 + 0.5);
                if edge(a, b, p) * sgn >= 0.0
                    && edge(b, c, p) * sgn >= 0.0
                    && edge(c, a, p) * sgn >= 0.0
                {
                    self.blend_px(x, y, rgba);
                }
            }
        }
    }
}
