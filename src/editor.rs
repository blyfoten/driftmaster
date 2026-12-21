//! Live interactive Vehicle Setup Editor HUD (`[V]` to toggle).
//!
//! Lets the driver tune CG height, F/R weight distribution, kinematic Roll Center,
//! ground clearance / ride height, suspension stiffness, anti-roll bars, F/R power
//! distribution (pure RWD to pure FWD), motor power, tyre grip, and brake bias
//! in real time while driving — using either clickable `[-]` / `[+]` buttons or
//! keyboard arrow keys (`Up`/`Down` select, `Left`/`Right` adjust, `Backspace` reset).

use bevy::prelude::*;
use driftmaster_core::physics::{VehiclePreset, VehicleSetup};

use crate::sim::{ActiveVehiclePreset, Car};

const NUM_PARAMS: usize = 10;

/// Live vehicle setup editor state.
#[derive(Resource)]
pub struct VehicleEditorState {
    pub open: bool,
    pub selected: usize,
    pub preset: VehiclePreset,
    pub setup: VehicleSetup,
    pub dirty: bool,
}

impl VehicleEditorState {
    pub fn new(preset: VehiclePreset) -> Self {
        Self {
            open: false,
            selected: 0,
            preset,
            setup: VehicleSetup::default_for(preset),
            dirty: false,
        }
    }

    pub fn reset_for(&mut self, preset: VehiclePreset) {
        self.preset = preset;
        self.setup = VehicleSetup::default_for(preset);
        self.dirty = true;
    }

    fn adjust(&mut self, idx: usize, dir: f32) {
        let is_rc = self.preset == VehiclePreset::TraxxasSummit;
        let s = &mut self.setup;
        match idx {
            0 => {
                let (step, lim) = if is_rc { (0.003, 0.045) } else { (0.015, 0.25) };
                s.cg_height_offset_m = (s.cg_height_offset_m + dir * step).clamp(-lim, lim);
            }
            1 => {
                s.weight_front_pct = (s.weight_front_pct + dir * 1.0).clamp(35.0, 65.0);
            }
            2 => {
                s.roll_center_pct = (s.roll_center_pct + dir * 5.0).clamp(0.0, 85.0);
            }
            3 => {
                let (step, lo, hi) = if is_rc {
                    (0.004, -0.036, 0.050)
                } else {
                    (0.015, -0.14, 0.20)
                };
                s.ride_height_offset_m = (s.ride_height_offset_m + dir * step).clamp(lo, hi);
            }
            4 => {
                s.spring_scale = (s.spring_scale + dir * 0.10).clamp(0.40, 2.20);
            }
            5 => {
                s.arb_scale = (s.arb_scale + dir * 0.15).clamp(0.0, 2.50);
            }
            6 => {
                s.front_power_pct = (s.front_power_pct + dir * 5.0).clamp(0.0, 100.0);
            }
            7 => {
                s.power_scale = (s.power_scale + dir * 0.10).clamp(0.40, 1.80);
            }
            8 => {
                s.tire_grip_mul = (s.tire_grip_mul + dir * 0.05).clamp(0.50, 1.50);
            }
            9 => {
                s.brake_bias_pct = (s.brake_bias_pct + dir * 5.0).clamp(30.0, 80.0);
            }
            _ => {}
        }
        self.dirty = true;
    }

    fn row_label_and_value(&self, idx: usize) -> (&'static str, String) {
        let s = &self.setup;
        match idx {
            0 => (
                "CG Height",
                format!("{:+.0} mm", s.cg_height_offset_m * 1000.0),
            ),
            1 => (
                "Weight F/R",
                format!("{:.0}%F / {:.0}%R", s.weight_front_pct, 100.0 - s.weight_front_pct),
            ),
            2 => ("Roll Center", format!("{:.0}% CG", s.roll_center_pct)),
            3 => (
                "Clearance",
                format!("{:+.0} mm", s.ride_height_offset_m * 1000.0),
            ),
            4 => ("Suspension", format!("{:.0}%", s.spring_scale * 100.0)),
            5 => ("Anti-Roll Bar", format!("{:.0}%", s.arb_scale * 100.0)),
            6 => {
                let fp = s.front_power_pct;
                let tag = if fp <= 1.0 {
                    "RWD"
                } else if fp >= 99.0 {
                    "FWD"
                } else {
                    "4WD"
                };
                (
                    "Power F/R",
                    format!("{:.0}/{:.0} {tag}", fp, 100.0 - fp),
                )
            }
            7 => ("Motor Power", format!("{:.0}%", s.power_scale * 100.0)),
            8 => ("Tyre Grip", format!("{:.0}%", s.tire_grip_mul * 100.0)),
            9 => ("Brake Bias", format!("{:.0}% F", s.brake_bias_pct)),
            _ => ("", String::new()),
        }
    }
}

#[derive(Component)]
struct EditorRoot;

#[derive(Component)]
struct EditorSummaryText;

#[derive(Component)]
struct EditorRowText(usize);

#[derive(Component)]
struct EditorRowBg(usize);

#[derive(Component)]
struct EditorBtn {
    param: usize,
    delta: f32,
}

#[derive(Component)]
struct EditorResetBtn;

pub struct VehicleEditorPlugin;

impl Plugin for VehicleEditorPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_vehicle_editor_ui)
            .add_systems(Update, vehicle_editor_system);
    }
}

fn setup_vehicle_editor_ui(mut commands: Commands, preset: Res<ActiveVehiclePreset>) {
    commands.insert_resource(VehicleEditorState::new(preset.0));

    let btn_bg = Color::srgba(0.16, 0.24, 0.34, 0.95);

    commands
        .spawn((
            NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    right: Val::Px(14.0),
                    bottom: Val::Px(14.0),
                    width: Val::Px(332.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(3.0),
                    padding: UiRect::all(Val::Px(10.0)),
                    border: UiRect::all(Val::Px(1.5)),
                    ..default()
                },
                background_color: Color::srgba(0.05, 0.08, 0.12, 0.90).into(),
                border_color: Color::srgba(0.28, 0.72, 0.96, 0.88).into(),
                visibility: Visibility::Hidden,
                z_index: ZIndex::Global(20),
                ..default()
            },
            EditorRoot,
        ))
        .with_children(|root| {
            // Header
            root.spawn(TextBundle::from_section(
                "VEHICLE SETUP EDITOR  [TAB] Close",
                TextStyle {
                    font_size: 14.0,
                    color: Color::srgb(0.45, 0.92, 1.0),
                    ..default()
                },
            ));

            // Live computed CG / Clearance summary
            root.spawn((
                TextBundle::from_section(
                    "CG: --.- cm | Clearance: --.- cm",
                    TextStyle {
                        font_size: 12.0,
                        color: Color::srgb(0.76, 0.96, 0.82),
                        ..default()
                    },
                ),
                EditorSummaryText,
            ));

            // 10 interactive parameter rows
            for idx in 0..NUM_PARAMS {
                root.spawn((
                    NodeBundle {
                        style: Style {
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            justify_content: JustifyContent::SpaceBetween,
                            padding: UiRect::axes(Val::Px(6.0), Val::Px(3.0)),
                            ..default()
                        },
                        background_color: Color::srgba(0.10, 0.14, 0.20, 0.55).into(),
                        ..default()
                    },
                    EditorRowBg(idx),
                ))
                .with_children(|row| {
                    row.spawn((
                        TextBundle::from_section(
                            "",
                            TextStyle {
                                font_size: 12.5,
                                color: Color::srgb(0.92, 0.95, 0.98),
                                ..default()
                            },
                        ),
                        EditorRowText(idx),
                    ));

                    row.spawn(NodeBundle {
                        style: Style {
                            flex_direction: FlexDirection::Row,
                            column_gap: Val::Px(4.0),
                            ..default()
                        },
                        ..default()
                    })
                    .with_children(|btns| {
                        for (label, delta) in [("-", -1.0_f32), ("+", 1.0_f32)] {
                            btns.spawn((
                                ButtonBundle {
                                    style: Style {
                                        width: Val::Px(24.0),
                                        height: Val::Px(21.0),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        border: UiRect::all(Val::Px(1.0)),
                                        ..default()
                                    },
                                    background_color: btn_bg.into(),
                                    border_color: Color::srgba(0.40, 0.72, 0.92, 0.75).into(),
                                    ..default()
                                },
                                EditorBtn { param: idx, delta },
                            ))
                            .with_children(|b| {
                                b.spawn(TextBundle::from_section(
                                    label,
                                    TextStyle {
                                        font_size: 14.0,
                                        color: Color::WHITE,
                                        ..default()
                                    },
                                ));
                            });
                        }
                    });
                });
            }

            // Footer: Reset button + keyboard hint
            root.spawn(NodeBundle {
                style: Style {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    margin: UiRect::top(Val::Px(5.0)),
                    ..default()
                },
                ..default()
            })
            .with_children(|foot| {
                foot.spawn((
                    ButtonBundle {
                        style: Style {
                            padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        background_color: Color::srgba(0.35, 0.14, 0.14, 0.92).into(),
                        border_color: Color::srgba(0.95, 0.45, 0.40, 0.85).into(),
                        ..default()
                    },
                    EditorResetBtn,
                ))
                .with_children(|b| {
                    b.spawn(TextBundle::from_section(
                        "Reset Stock [Bksp]",
                        TextStyle {
                            font_size: 12.0,
                            color: Color::srgb(1.0, 0.90, 0.88),
                            ..default()
                        },
                    ));
                });

                foot.spawn(TextBundle::from_section(
                    "Arrows: Select / Tune",
                    TextStyle {
                        font_size: 11.5,
                        color: Color::srgb(0.68, 0.78, 0.86),
                        ..default()
                    },
                ));
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn vehicle_editor_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    active_preset: Res<ActiveVehiclePreset>,
    mut editor: ResMut<VehicleEditorState>,
    mut car_query: Query<&mut Car>,
    mut root_vis: Query<&mut Visibility, With<EditorRoot>>,
    mut summary_q: Query<&mut Text, (With<EditorSummaryText>, Without<EditorRowText>)>,
    mut row_text_q: Query<(&EditorRowText, &mut Text), Without<EditorSummaryText>>,
    mut row_bg_q: Query<(&EditorRowBg, &mut BackgroundColor)>,
    mut btn_q: Query<
        (&Interaction, &EditorBtn, &mut BackgroundColor),
        (Changed<Interaction>, Without<EditorRowBg>, Without<EditorResetBtn>),
    >,
    mut reset_q: Query<
        (&Interaction, &mut BackgroundColor),
        (Changed<Interaction>, With<EditorResetBtn>, Without<EditorRowBg>, Without<EditorBtn>),
    >,
) {
    // Keep editor synced when `[T]` toggles between 1:1 WRC and 1:8 Traxxas Summit
    if editor.preset != active_preset.0 {
        editor.reset_for(active_preset.0);
    }

    // `[TAB]` toggles the live Vehicle Setup Editor panel
    if keyboard.just_pressed(KeyCode::Tab) {
        editor.open = !editor.open;
    }

    for mut vis in root_vis.iter_mut() {
        *vis = if editor.open {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }

    // Keyboard navigation when editor is open (W/A/S/D stays 100% live for driving!)
    if editor.open {
        if keyboard.just_pressed(KeyCode::ArrowUp) {
            editor.selected = (editor.selected + NUM_PARAMS - 1) % NUM_PARAMS;
        }
        if keyboard.just_pressed(KeyCode::ArrowDown) {
            editor.selected = (editor.selected + 1) % NUM_PARAMS;
        }
        let step_mul = if keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight)
        {
            2.0
        } else {
            1.0
        };
        if keyboard.just_pressed(KeyCode::ArrowLeft) {
            let sel = editor.selected;
            editor.adjust(sel, -step_mul);
        }
        if keyboard.just_pressed(KeyCode::ArrowRight) {
            let sel = editor.selected;
            editor.adjust(sel, step_mul);
        }
        if keyboard.just_pressed(KeyCode::Backspace) {
            let preset = editor.preset;
            editor.reset_for(preset);
        }

        // Mouse button clicks on `[-]` / `[+]`
        for (interaction, btn, mut bg) in btn_q.iter_mut() {
            match *interaction {
                Interaction::Pressed => {
                    editor.selected = btn.param;
                    editor.adjust(btn.param, btn.delta);
                    *bg = Color::srgba(0.28, 0.58, 0.85, 1.0).into();
                }
                Interaction::Hovered => {
                    *bg = Color::srgba(0.22, 0.36, 0.52, 0.98).into();
                }
                Interaction::None => {
                    *bg = Color::srgba(0.16, 0.24, 0.34, 0.95).into();
                }
            }
        }

        // Mouse click on `Reset Stock`
        for (interaction, mut bg) in reset_q.iter_mut() {
            match *interaction {
                Interaction::Pressed => {
                    let preset = editor.preset;
                    editor.reset_for(preset);
                    *bg = Color::srgba(0.60, 0.20, 0.20, 1.0).into();
                }
                Interaction::Hovered => {
                    *bg = Color::srgba(0.48, 0.18, 0.18, 0.98).into();
                }
                Interaction::None => {
                    *bg = Color::srgba(0.35, 0.14, 0.14, 0.92).into();
                }
            }
        }
    }

    // Apply live setup changes directly to the Vehicle without interrupting driving
    if editor.dirty {
        editor.dirty = false;
        if let Ok(mut car) = car_query.get_single_mut() {
            car.apply_setup(&editor.setup);
        }
    }

    if !editor.open {
        return;
    }

    // Update live computed CG height & ground clearance readout
    if let Ok(car) = car_query.get_single() {
        let cg_cm = car.static_cg_height_m() * 100.0;
        let cl_cm = car.static_ground_clearance_m() * 100.0;
        for mut txt in summary_q.iter_mut() {
            txt.sections[0].value = format!(
                "{} | CG: {cg_cm:.1}cm | Clr: {cl_cm:.1}cm",
                if car.preset == VehiclePreset::TraxxasSummit {
                    "1:8 Summit"
                } else {
                    "1:1 WRC"
                }
            );
        }
    }

    for (row_idx, mut txt) in row_text_q.iter_mut() {
        let (label, val) = editor.row_label_and_value(row_idx.0);
        let marker = if row_idx.0 == editor.selected { ">" } else { " " };
        txt.sections[0].value = format!("{marker} {label:<13}: {val}");
    }

    for (row_bg, mut bg) in row_bg_q.iter_mut() {
        *bg = if row_bg.0 == editor.selected {
            Color::srgba(0.14, 0.30, 0.44, 0.85).into()
        } else {
            Color::srgba(0.10, 0.14, 0.20, 0.55).into()
        };
    }
}
