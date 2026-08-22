# AGENTS.md - Developer & Agent Guide for DriftMaster

## 1. Project Overview
**DriftMaster** is a 3D 4WD rallycross racing simulation with realistic physics, raycast suspension, friction circle traction dynamics, mixed-surface terrain, and a real-time **6-DOF IMU sensor telemetry system** mounted at the vehicle Center of Gravity (CG).

Built with **Bevy 0.14** (Rust) alongside an interactive WebGL HTML5 companion.

---

## 2. Codebase Architecture

```
driftmaster/
├── Cargo.toml          # Bevy engine dependencies (bevy 0.14.2)
├── src/
│   ├── main.rs         # Game loop, UI overlay, input systems, camera rig, vehicle entity setup
│   ├── physics.rs      # Raycast suspension, 4WD AWD solver, friction circle, ARB, 6-DOF IMU sensor
│   └── track.rs        # Closed Catmull-Rom circuit spline, continuous elevation query, ribbon mesh generator
├── index.html          # WebGL companion interface
├── game.js             # WebGL Three.js implementation
└── style.css           # Terminal HUD styling
```

### Module Responsibilities
- **[src/physics.rs](file:///c:/git/driftmaster/src/physics.rs)**:
  - **Sub-Stepping**: Solves physics with 4 sub-steps per frame ($\Delta t_{\text{sub}} = \Delta t / 4$) for rock-solid numerical stability and zero spring jitter.
  - **Suspension Tuning**: Critically damped spring-damper system ($k = 24,000\,\text{N/m}$, $c = 4,500\,\text{N}\cdot\text{s/m}$, rest length $0.62\,\text{m}$, wheel radius $0.35\,\text{m}$).
  - **Anti-Roll Bars (ARB)**: Equal-and-opposite roll stabilizer torque across front ($6,000\,\text{N}\cdot\text{m/m}$) and rear ($5,000\,\text{N}\cdot\text{m/m}$) axles to prevent two-wheel tip-overs.
  - **Traction & Friction Circle**: Pythagorean friction budget reallocation ($F_{\text{lat}} = \sqrt{F_{\text{max}}^2 - F_{\text{lon}}^2} \cdot \tanh(12.0 \cdot \alpha)$) delivering dynamic lift-off steering grip restoration.
  - **6-DOF IMU Telemetry**: Specific body-frame acceleration $[A_x, A_y, A_z]$ (accelerometer) and body angular rates $[G_x, G_y, G_z]$ (gyroscope) queried directly from vehicle CG.
- **[src/track.rs](file:///c:/git/driftmaster/src/track.rs)**:
  - **Circuit Waypoints**: 17 Catmull-Rom control nodes interpolated into 272 fine-sampled spline nodes with $C^2$ continuous curvature and smooth tangent alignment at the start grid.
  - **Continuous Elevation**: `get_track_height(x, z)` uses exact line-segment projection:
    - On-road ($d \le W/2$): returns exact road elevation (zero sag/sinking).
    - Transition ($W/2 < d \le W/2 + 8.0$): smooth cosine blend into background rolling terrain.
  - **Unified Closed Ribbon Meshes**: Continuous closed indexed triangle strips for road, outward curbs, and shoulders with upward counter-clockwise winding `[i0, i2, i1, i1, i2, i3]`.
  - **Surfaces**: Asphalt ($\mu = 1.05$), Gravel ($\mu = 0.60$), Snow/Ice ($\mu = 0.18$).
- **[src/main.rs](file:///c:/git/driftmaster/src/main.rs)**:
  - Spawn coordinates: $(0.0, 0.65, -90.0)$ on the main straight.
  - Controls & Cameras: <kbd>W</kbd>/<kbd>S</kbd> (Throttle/Brake), <kbd>A</kbd>/<kbd>D</kbd> (Steering), <kbd>Space</kbd> (Handbrake), <kbd>C</kbd> (105° Hood / Chase camera), <kbd>R</kbd> (Reset).

---

## 3. Coordinate System & Math Conventions

- **Bevy 3D World**:
  - $+X$ = Right (Lateral)
  - $+Y$ = Up (Vertical)
  - $+Z$ = Forward (Longitudinal along start straight)
- **Outward Perpendicular Vector**:
  $$\vec{T} = \text{normalize}(\vec{P}_{i+1} - \vec{P}_{i-1})$$
  $$\vec{R}_{\text{right}} = \vec{Y}_{\text{up}} \times \vec{T} = (T_z, 0, -T_x)$$
  $$\vec{L}_{\text{left}} = -\vec{R}_{\text{right}}$$
- **Triangle Winding Order**:
  Counter-clockwise from top view: `[i0, i2, i1, i1, i2, i3]` with upward normals $[0.0, 1.0, 0.0]$.

---

## 4. Development & Verification Workflow

1. **Verify Compilation**:
   ```powershell
   cargo check
   ```
2. **Launch Game**:
   ```powershell
   cargo run
   ```
3. **Key Guidelines for Future Modifications**:
   - Always keep road meshes as continuous closed ribbons; do not create disconnected sub-quad entities that cause normal seams or shadow acne.
   - Maintain the 4-step physics sub-stepping in `vehicle_physics_system` to preserve spring-damper numerical stability.
   - When modifying `TRACK_WAYPOINTS`, ensure the start straight has at least 3 consecutive collinear points along $X=0$ for tangent alignment.
