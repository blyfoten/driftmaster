#!/usr/bin/env bash
set -euo pipefail

# Generates all DriftMaster hero and trackside 3D assets using Sculta (sculta-3d).
# Coordinate convention:
#   Sculta (X, Y, Z) -> glTF/Bevy (X, Z, -Y)
#   So in Sculta: +X = left, +Z = up, -Y = forward (Bevy +Z).

OUT_DIR="assets/models"
PREVIEW_DIR="${1:-}"
mkdir -p "$OUT_DIR"
if [[ -n "$PREVIEW_DIR" ]]; then
  mkdir -p "$PREVIEW_DIR"
fi

run_sculta() {
  local name="$1"
  local extra_args=()
  if [[ -n "$PREVIEW_DIR" ]]; then
    extra_args+=(--render "${PREVIEW_DIR}/${name}.png")
  fi
  echo "=== Building ${name}.glb ==="
  npx -y sculta-3d eval --strict --scene --out "${OUT_DIR}/${name}.glb" "${extra_args[@]}"
}

# 1. WRC 4WD Rally Car Chassis (width ~1.96m, length ~4.30m, front at -Y = Bevy +Z)
# Wheel mounts are at (x=+-1.00, y=+-1.38 in Sculta, z=0.18). Hood camera sits at (0, -1.5, 0.56).
run_sculta rally_car <<'EOF'
# Main lower rally body with beveled nose/tail and widebody fenders
lower_body = box(1.88, 4.18, 0.44) | bevel(sharp, 0.08, segs=2) | move(0, 0, 0.04)
  | cut(cyl(0.41, 0.48, segs=20, axis=x), at=[(-0.88, -1.38, -0.08), (0.88, -1.38, -0.08), (-0.88, 1.38, -0.08), (0.88, 1.38, -0.08)])
  | mat("rally_red", color=(0.86, 0.09, 0.12), metallic=0.55, roughness=0.22)

# Wide-body WRC fender flares over all 4 wheel arches
_flare_fl = box(0.18, 0.92, 0.36) | bevel(sharp, 0.05) | move(0.95, -1.38, 0.06)
flares_front = _flare_fl | mirror(x) | mat("rally_red_flare", color=(0.84, 0.08, 0.11), metallic=0.55, roughness=0.22)
_flare_rl = box(0.20, 0.96, 0.38) | bevel(sharp, 0.05) | move(0.96, 1.38, 0.08)
flares_rear = _flare_rl | mirror(x) | mat("rally_red_flare", color=(0.84, 0.08, 0.11), metallic=0.55, roughness=0.22)

# Sculpted tapered hood (kept low around z=0.30 so hood cam at z=0.56 has a clean view)
hood = loft([
  (0.22, [(-0.82, -2.02), (0.82, -2.02), (0.86, -0.68), (-0.86, -0.68)]),
  (0.32, [(-0.72, -1.88), (0.72, -1.88), (0.80, -0.72), (-0.80, -0.72)])
]) | mat("rally_red_hood", color=(0.88, 0.10, 0.13), metallic=0.55, roughness=0.20)

# White racing side stripes & rally livery accent
_stripe_l = box(0.03, 2.75, 0.11) | move(0.95, 0.05, 0.12)
stripes = _stripe_l | mirror(x) | mat("livery_white", color=(0.95, 0.96, 0.98), metallic=0.1, roughness=0.3)

# Hood intercooler scoop (positioned behind hood cam so it never blocks camera)
scoop = loft([
  (0.31, [(-0.30, -1.32), (0.30, -1.32), (0.34, -0.82), (-0.34, -0.82)]),
  (0.39, [(-0.24, -1.24), (0.24, -1.24), (0.28, -0.86), (-0.28, -0.86)])
]) | mat("carbon_scoop", color=(0.11, 0.12, 0.14), metallic=0.3, roughness=0.4)

# Tapered WRC greenhouse / cabin (dark glass core + painted roof cap)
cabin_glass = loft([
  (0.26, [(-0.80, -0.76), (0.80, -0.76), (0.78, 1.38), (-0.78, 1.38)]),
  (0.84, [(-0.62, -0.18), (0.62, -0.18), (0.60, 1.05), (-0.60, 1.05)])
]) | mat("tinted_glass", color=(0.06, 0.08, 0.13), metallic=0.85, roughness=0.10)

roof_cap = loft([
  (0.82, [(-0.63, -0.18), (0.63, -0.18), (0.61, 1.06), (-0.61, 1.06)]),
  (0.88, [(-0.58, -0.12), (0.58, -0.12), (0.56, 1.02), (-0.56, 1.02)])
]) | mat("rally_white_roof", color=(0.94, 0.95, 0.97), metallic=0.25, roughness=0.25)

roof_vent = box(0.28, 0.32, 0.08) | bevel(sharp, 0.02) | move(0, 0.18, 0.91)
  | mat("carbon_vent", color=(0.12, 0.13, 0.15), metallic=0.3, roughness=0.4)

# Carbon front aero splitter, grille & rear diffuser
splitter = box(1.94, 0.42, 0.06) | bevel(sharp, 0.015) | move(0, -1.98, -0.19)
  | mat("carbon", color=(0.09, 0.09, 0.10), metallic=0.25, roughness=0.45)

grille = box(1.02, 0.08, 0.22) | move(0, -2.09, 0.01)
  | mat("grille", color=(0.05, 0.05, 0.06), metallic=0.4, roughness=0.6)

diffuser = box(1.70, 0.24, 0.16) | bevel(sharp, 0.02) | move(0, 2.02, -0.13)
  | mat("carbon_diff", color=(0.09, 0.09, 0.10), metallic=0.25, roughness=0.45)

# Twin exhaust tips
_exhaust_l = pipe(0.055, 0.042, 0.22, segs=16) | rot(90, 0, 0) | move(0.46, 2.13, -0.14)
exhausts = _exhaust_l | mirror(x) | mat("chrome", color=(0.82, 0.84, 0.88), metallic=0.95, roughness=0.15)

# Raised WRC rear wing with side endplates & struts
wing_blade = box(1.86, 0.34, 0.06) | rot(-8, 0, 0) | move(0, 1.88, 0.90)
  | mat("wing_carbon", color=(0.10, 0.10, 0.12), metallic=0.3, roughness=0.35)
_wing_end_l = box(0.04, 0.42, 0.28) | bevel(sharp, 0.01) | move(0.93, 1.88, 0.86)
wing_ends = _wing_end_l | mirror(x) | mat("rally_red_wing", color=(0.86, 0.09, 0.12), metallic=0.55, roughness=0.22)
_wing_strut_l = box(0.05, 0.16, 0.62) | move(0.50, 1.84, 0.57)
wing_struts = _wing_strut_l | mirror(x) | mat("wing_strut", color=(0.12, 0.12, 0.14), metallic=0.5, roughness=0.4)

# Rally headlights (emissive LED) & twin fog-lamp pod
_headlight_l = box(0.36, 0.09, 0.14) | bevel(sharp, 0.02) | move(0.66, -2.08, 0.11)
headlights = _headlight_l | mirror(x) | mat("headlight", color=(1.0, 0.98, 0.92), emissive=(0.95, 0.95, 1.0), roughness=0.1)

# Taillights
_taillight_l = box(0.44, 0.08, 0.14) | bevel(sharp, 0.02) | move(0.64, 2.08, 0.12)
taillights = _taillight_l | mirror(x) | mat("taillight", color=(0.9, 0.06, 0.05), emissive=(0.75, 0.04, 0.04), roughness=0.15)

# Rally mudflaps behind rear wheels
_flap_l = box(0.30, 0.03, 0.32) | move(0.84, 1.84, -0.14)
flaps = _flap_l | mirror(x) | mat("mudflap", color=(0.82, 0.10, 0.10), roughness=0.8)
EOF

# 2. WRC 6-Spoke Gold Alloy Rally Wheel (radius = 0.33m, width = 0.28m, axle along X)
run_sculta rally_wheel <<'EOF'
# Open-center rubber rally tire (main tread + beveled sidewalls so gold spokes shine cleanly)
tire_main = pipe(0.33, 0.208, 0.21, segs=28) | rot(0, 90, 0)
  | mat("tire_rubber", color=(0.09, 0.09, 0.10), metallic=0.05, roughness=0.90)
tire_shoulders = pipe(0.315, 0.205, 0.275, segs=28) | rot(0, 90, 0)
  | mat("tire_sidewall", color=(0.11, 0.11, 0.12), metallic=0.05, roughness=0.88)

# Gold WRC alloy rim barrel (slightly proud of inner tire opening)
rim_ring = pipe(0.212, 0.178, 0.282, segs=24) | rot(0, 90, 0)
  | mat("wrc_gold", color=(0.86, 0.67, 0.22), metallic=0.85, roughness=0.22)

# Inner brake rotor disc
rotor = cyl(0.160, 0.04, segs=24, axis=x)
  | mat("brake_steel", color=(0.55, 0.56, 0.58), metallic=0.9, roughness=0.35)

# Center hub cap
hub = cyl(0.058, 0.26, segs=16, axis=x)
  | mat("wrc_gold_hub", color=(0.88, 0.69, 0.24), metallic=0.85, roughness=0.20)

# 6 twin-sided alloy spokes visible cleanly from both outer and inner faces
spokes = box(0.24, 0.042, 0.37) | radial(6, r=0.0, axis=x)
  | mat("wrc_gold_spokes", color=(0.88, 0.69, 0.24), metallic=0.85, roughness=0.20)
EOF

# 3. Start/Finish Rallycross Truss Gantry (22m span across X, height 7.0m)
run_sculta start_gantry <<'EOF'
_pillar_l = box(0.75, 0.90, 7.0) | bevel(vertical, 0.06) | move(-11.4, 0, 3.5)
pillars = _pillar_l | mirror(x) | mat("steel_dark", color=(0.20, 0.22, 0.26), metallic=0.75, roughness=0.38)

_foot_l = box(1.4, 1.6, 0.55) | bevel(top_rim, 0.08) | move(-11.4, 0, 0.275)
feet = _foot_l | mirror(x) | mat("concrete", color=(0.52, 0.52, 0.50), roughness=0.92)

# Overhead main banner box
beam = box(23.8, 0.95, 1.35) | bevel(sharp, 0.06) | move(0, 0, 6.5)
  | mat("gantry_yellow", color=(0.95, 0.76, 0.08), metallic=0.25, roughness=0.32)

# Top & bottom red rally accent rails
rail_top = box(24.0, 1.05, 0.16) | move(0, 0, 7.22)
  | mat("gantry_red", color=(0.86, 0.12, 0.12), metallic=0.2, roughness=0.35)
rail_bot = box(24.0, 1.05, 0.16) | move(0, 0, 5.78)
  | mat("gantry_red", color=(0.86, 0.12, 0.12), metallic=0.2, roughness=0.35)

# Start light pods underneath the gantry (5 red-framed racing lights)
light_bar = box(5.4, 0.45, 0.48) | bevel(sharp, 0.04) | move(0, 0, 5.42)
  | mat("light_housing", color=(0.08, 0.08, 0.10), metallic=0.5, roughness=0.4)
lamps = cyl(0.14, 0.52, segs=14, axis=y) | array(5, (0.95, 0, 0)) | move(-1.90, 0, 5.42)
  | mat("green_lights", color=(0.15, 0.95, 0.35), emissive=(0.1, 0.85, 0.3), roughness=0.15)
EOF

# 4. Multi-Tier Alpine Pine Tree (evergreen)
run_sculta pine_tree <<'EOF'
trunk = cone(0.28, 0.12, 4.2, segs=10) | move(0, 0, 2.1)
  | mat("bark", color=(0.30, 0.19, 0.11), roughness=0.95)

tier1 = cone(2.55, 0.70, 3.0, segs=9) | move(0, 0, 3.1)
  | mat("pine_deep", color=(0.08, 0.21, 0.10), roughness=0.88)
tier2 = cone(2.10, 0.55, 2.8, segs=9) | rot(0, 0, 20) | move(0, 0, 5.0)
  | mat("pine_mid", color=(0.10, 0.25, 0.12), roughness=0.86)
tier3 = cone(1.55, 0.35, 2.5, segs=9) | rot(0, 0, 40) | move(0, 0, 6.7)
  | mat("pine_mid", color=(0.11, 0.27, 0.13), roughness=0.85)
tier4 = cone(0.95, 0.03, 2.2, segs=8) | rot(0, 0, 15) | move(0, 0, 8.3)
  | mat("pine_top", color=(0.13, 0.30, 0.14), roughness=0.84)
EOF

# 5. Snow-Dusted Alpine Pine Tree (for Snow/Ice sector)
run_sculta snow_pine <<'EOF'
trunk = cone(0.28, 0.12, 4.2, segs=10) | move(0, 0, 2.1)
  | mat("bark", color=(0.28, 0.18, 0.12), roughness=0.95)

tier1 = cone(2.55, 0.75, 2.8, segs=9) | move(0, 0, 3.0)
  | mat("pine_cold", color=(0.10, 0.20, 0.16), roughness=0.88)
snow1 = cone(2.48, 0.68, 0.65, segs=9) | move(0, 0, 4.15)
  | mat("snow_cap", color=(0.90, 0.94, 0.98), roughness=0.60)

tier2 = cone(2.05, 0.55, 2.6, segs=9) | rot(0, 0, 20) | move(0, 0, 4.9)
  | mat("pine_cold", color=(0.11, 0.22, 0.17), roughness=0.86)
snow2 = cone(1.98, 0.48, 0.60, segs=9) | rot(0, 0, 20) | move(0, 0, 5.95)
  | mat("snow_cap", color=(0.91, 0.95, 0.99), roughness=0.58)

tier3 = cone(1.45, 0.30, 2.3, segs=9) | rot(0, 0, 40) | move(0, 0, 6.6)
  | mat("pine_cold", color=(0.12, 0.24, 0.18), roughness=0.85)
snow3 = cone(1.38, 0.04, 1.55, segs=8) | rot(0, 0, 15) | move(0, 0, 8.05)
  | mat("snow_cap", color=(0.93, 0.96, 1.00), roughness=0.55)
EOF

# 6. Rally Corner Chevron Warning Signboard (high-contrast red & white)
run_sculta chevron_sign <<'EOF'
_post_l = cyl(0.06, 2.4, segs=8) | move(-0.75, 0.08, 1.2)
posts = _post_l | mirror(x) | mat("galv_post", color=(0.55, 0.58, 0.62), metallic=0.7, roughness=0.45)

board = box(2.2, 0.08, 1.15) | bevel(sharp, 0.02) | move(0, 0, 1.95)
  | mat("sign_white", color=(0.96, 0.96, 0.96), roughness=0.4)

# Bold red chevron stripes on the front (-Y = Bevy +Z) face
bar1 = box(0.42, 0.04, 1.02) | move(-0.65, -0.05, 1.95)
  | mat("sign_red", color=(0.90, 0.10, 0.10), roughness=0.35)
bar2 = box(0.42, 0.04, 1.02) | move(0.05, -0.05, 1.95)
  | mat("sign_red", color=(0.90, 0.10, 0.10), roughness=0.35)
bar3 = box(0.42, 0.04, 1.02) | move(0.75, -0.05, 1.95)
  | mat("sign_red", color=(0.90, 0.10, 0.10), roughness=0.35)
EOF

# 7. Stacked Rally Safety Tire Barrier (3.0m wide x 1.0m tall)
run_sculta tire_barrier <<'EOF'
t_red = pipe(0.44, 0.24, 0.34, segs=18) | move(-0.92, 0, 0.17)
  | mat("barrier_red", color=(0.86, 0.13, 0.11), roughness=0.82)
t_red_top = pipe(0.44, 0.24, 0.34, segs=18) | move(-0.92, 0, 0.52)
  | mat("barrier_red", color=(0.86, 0.13, 0.11), roughness=0.82)

t_wht = pipe(0.44, 0.24, 0.34, segs=18) | move(0.0, 0, 0.17)
  | mat("barrier_white", color=(0.93, 0.94, 0.95), roughness=0.78)
t_wht_top = pipe(0.44, 0.24, 0.34, segs=18) | move(0.0, 0, 0.52)
  | mat("barrier_white", color=(0.93, 0.94, 0.95), roughness=0.78)

t_red2 = pipe(0.44, 0.24, 0.34, segs=18) | move(0.92, 0, 0.17)
  | mat("barrier_red", color=(0.86, 0.13, 0.11), roughness=0.82)
t_red2_top = pipe(0.44, 0.24, 0.34, segs=18) | move(0.92, 0, 0.52)
  | mat("barrier_red", color=(0.86, 0.13, 0.11), roughness=0.82)

belt = box(2.85, 0.92, 0.12) | bevel(sharp, 0.02) | move(0, 0, 0.74)
  | mat("belt_rubber", color=(0.14, 0.14, 0.15), roughness=0.9)
EOF

# 8. Rally Marshal & Timing Tower
run_sculta marshal_booth <<'EOF'
_leg_fl = box(0.24, 0.24, 2.8) | move(-1.35, -1.35, 1.4)
_legs_f = _leg_fl | mirror(x)
legs = _legs_f | mirror(y) | mat("tower_steel", color=(0.24, 0.26, 0.30), metallic=0.7, roughness=0.45)

deck = box(3.6, 3.6, 0.24) | bevel(sharp, 0.03) | move(0, 0, 2.85)
  | mat("deck_wood", color=(0.45, 0.34, 0.22), roughness=0.85)

cabin_lower = box(3.1, 3.1, 1.15) | bevel(vertical, 0.05) | move(0, 0, 3.55)
  | mat("booth_white", color=(0.92, 0.93, 0.94), roughness=0.55)

stripe = box(3.16, 3.16, 0.24) | move(0, 0, 3.45)
  | mat("booth_orange", color=(0.94, 0.38, 0.08), roughness=0.4)

glass = box(2.96, 2.96, 1.05) | move(0, 0, 4.60)
  | mat("booth_glass", color=(0.08, 0.12, 0.18), metallic=0.85, roughness=0.12)

roof = loft([
  (5.12, [(-1.95, -1.95), (1.95, -1.95), (1.95, 1.95), (-1.95, 1.95)]),
  (5.65, [(-1.10, -1.10), (1.10, -1.10), (1.10, 1.10), (-1.10, 1.10)])
]) | mat("booth_roof", color=(0.22, 0.24, 0.28), metallic=0.5, roughness=0.45)
EOF

# 9. Natural Faceted Alpine Boulder
run_sculta boulder <<'EOF'
rock = loft([
  (-0.20, [(-1.35, -0.95), (1.15, -1.10), (1.50, 0.35), (0.45, 1.25), (-1.10, 0.90)]),
  (0.65,  [(-1.15, -0.75), (0.95, -0.88), (1.20, 0.25), (0.35, 1.00), (-0.85, 0.72)]),
  (1.25,  [(-0.55, -0.35), (0.45, -0.40), (0.58, 0.15), (0.15, 0.45), (-0.42, 0.32)])
]) | bevel(sharp, 0.12)
  | mat("granite", color=(0.42, 0.43, 0.45), roughness=0.95)
EOF

echo "All Sculta assets generated in ${OUT_DIR}/"
ls -lh "${OUT_DIR}"/*.glb
