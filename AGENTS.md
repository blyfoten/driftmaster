# AGENTS.md - Developer & Agent Guide for DriftMaster

## 1. Project Overview
**DriftMaster** is a 3D 4WD rallycross racing simulation with realistic physics, raycast suspension, friction circle traction dynamics, mixed-surface terrain, and a real-time **6-DOF IMU sensor telemetry system** mounted at the vehicle Center of Gravity (CG).

Built with **Bevy 0.14** (Rust) alongside an interactive WebGL HTML5 companion.

---

## 2. Codebase Architecture

The project is a two-crate workspace, split along one line: **`driftmaster-core`
has no game engine in it.** Nothing there knows about Bevy, a window, a renderer
or a wall clock, which is what lets the solver run at thousands of times realtime
from a trainer, cross-compile to a headless box, or link into a Python extension.

```
driftmaster/
├── Cargo.toml                    # workspace root + the game package (bevy 0.14.2)
├── crates/driftmaster-core/      # engine-free: glam only
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── math.rs               # rigid Transform (no scale)
│       ├── physics.rs            # raycast suspension, 4WD solver, brush tyre, ARB, IMU sample
│       ├── track.rs              # Catmull-Rom circuit, spatial index, arc-length localisation
│       ├── env.rs                # DriftEnv: headless RL environment
│       └── baseline.rs           # pure-pursuit reference driver
├── crates/driftmaster-wasm/      # WebAssembly bridge (`wasm32-unknown-unknown`) over driftmaster-core
├── src/                          # the Bevy game
│   ├── main.rs                   # app wiring, input, camera rig, vehicle entity setup
│   ├── sim.rs                    # ECS bridge: newtypes + systems driving the core
│   ├── render.rs                 # road/curb/shoulder/terrain mesh assembly
│   ├── skidmarks.rs              # persistent surface-aware tire skid marks
│   ├── editor.rs                 # live interactive Vehicle Setup Editor ([TAB])
│   └── ui.rs                     # telemetry HUD
└── web/                          # Three.js WebAssembly frontend powered by driftmaster-core
    ├── index.html
    ├── app.js
    ├── style.css
    └── pkg/driftmaster_wasm.wasm
```

**Keep the boundary.** If you find yourself reaching for `bevy::` inside
`driftmaster-core`, the thing you are adding belongs in `src/sim.rs` or
`src/render.rs` instead. The orphan rule means core types cannot implement
Bevy's `Component`/`Resource`, so `sim.rs` newtypes them - `Car(Vehicle)`,
`Circuit(Track)`, `Telemetry(ImuSensorData)` - each with `Deref`, so call sites
read unchanged.

### Module Responsibilities
- **[crates/driftmaster-core/src/physics.rs](file:///c:/git/driftmaster/crates/driftmaster-core/src/physics.rs)**:
  - **Fixed-Step Solver**: `step()` is a pure `(&mut Vehicle, &mut Transform, dt)` function run from an accumulator at a fixed $\Delta t = 1/300\,\text{s}$ (max `MAX_SUBSTEPS = 20` per frame). Being Bevy-free it is exercised directly by the unit tests at the bottom of the file.
  - **Powertrain**: Torque-curve engine (340 N·m @ 4,600 rpm, 7,200 rpm limiter) → auto clutch → 6-speed automatic + reverse (final drive 5.2) → 40/60 centre split with viscous LSDs on both axles and across the centre diff. Each wheel carries a real angular velocity state, so wheelspin, lockup and engine braking emerge rather than being scripted.
  - **Tyre Model**: Transient brush/relaxation carcass ($\sigma_x = 0.28\,\text{m}$, $\sigma_y = 0.45\,\text{m}$) feeding a normalised Magic Formula. Slip ratio and $\tan\alpha$ are each divided by their surface-specific peak, combined into one slip vector $s$, and evaluated once: $\vec{F} = \mu(F_z)\,F_z\,f(s)\,\hat{s}$. The friction ellipse is implicit, and the relaxation model stays well behaved down to zero speed (real stiction, no low-speed jitter or creep).
  - **Load Sensitivity**: $\mu = \mu_0\left(1 - 0.20\left(F_z/F_{z,0} - 1\right)\right)$ — this is what makes lateral load transfer actually cost grip and gives the car its handling balance.
  - **Suspension**: Raycast strut per corner ($k = 30/33\,\text{kN/m}$ front/rear, asymmetric bump/rebound damping, progressive bump stop, 0.44 m travel, wheel radius 0.33 m). Tyre forces are applied **at the contact patch**, so body roll, dive and squat fall out of the rigid-body solve.
  - **Anti-Roll Bars (ARB)**: Load transfer proportional to the left/right travel difference, front $12,000$ and rear $15,000\,\text{N/m}$ (rear-biased for a mild rally oversteer balance).
  - **Aerodynamics**: Drag ($C_dA = 0.90\,\text{m}^2$) and downforce ($C_lA = 0.70\,\text{m}^2$, 42% front) applied at the axle lines, giving a drag-limited top speed and genuine high-speed stability.
  - **Rigid Body**: Full inertia tensor with the gyroscopic $\vec{\omega} \times I\vec{\omega}$ term solved in the body frame. No blanket angular-velocity decay — rotation is stopped by tyre and aero forces alone.
  - **6-DOF IMU Telemetry**: Specific body-frame acceleration $[A_x, A_y, A_z]$ (accelerometer) and body angular rates $[G_x, G_y, G_z]$ (gyroscope) taken directly from the solver's force sum at the CG, plus per-corner load, slip angle, slip ratio and gear/rpm.
- **[crates/driftmaster-core/src/track.rs](file:///c:/git/driftmaster/crates/driftmaster-core/src/track.rs)**:
  - **Circuit Waypoints**: 17 Catmull-Rom control nodes interpolated into 272 fine-sampled spline nodes with $C^2$ continuous curvature and smooth tangent alignment at the start grid.
  - **Cached Spatial Index**: The spline is built once into a `OnceLock` and bucketed into a 12 m uniform grid, so a terrain query tests ~12 segments instead of all 272. `query_track(x, z)` returns elevation and surface together; `sample_ground(x, z)` adds the surface normal and gradient by central differences. The physics hot loop depends on these being cheap.
  - **Continuous Elevation**: `get_track_height(x, z)` uses exact line-segment projection:
    - On-road ($d \le W/2$): returns exact road elevation (zero sag/sinking).
    - Transition ($W/2 < d \le W/2 + 8.0$): smooth cosine blend into background rolling terrain.
  - **Unified Closed Ribbon Meshes**: Continuous closed indexed triangle strips for road, outward curbs, and shoulders with upward counter-clockwise winding `[i0, i2, i1, i1, i2, i3]`.
  - **Surfaces**: Asphalt ($\mu = 1.28$), Gravel ($\mu = 0.78$), Snow/Ice ($\mu = 0.34$). Competition-tyre values. Each surface also carries its own peak slip ratio / slip angle and post-peak sliding plateau — see `SurfaceType` in `physics.rs`. To change how grippy the car feels overall, `friction_coefficient()` is the first lever and the sliding plateau in `tire_curve()` is the second.
- **[crates/driftmaster-core/src/env.rs](file:///c:/git/driftmaster/crates/driftmaster-core/src/env.rs)**:
  - `DriftEnv`: the headless RL environment. `reset(seed)` drops the car at a random point on the lap; `reset_at(...)` is the deterministic version for evaluation. `step(Action)` runs one **50 Hz control tick over 6 solver sub-steps**.
  - Steering goes through `physics::apply_steer_input`, the same rate-limited rack the keyboard drives. Do not let a controller write `steering_angle` directly - it produces dynamics no driver could.
  - Reward is centreline progress, minus an off-track penalty, control jerk and a crash penalty. **Do not add a slip-angle bonus**: rewarding slip directly buys slow showboating, and `reward_tracks_progress_rather_than_slip` fails if someone tries.
  - Two behaviours worth knowing: holding the brake at a standstill engages *reverse* past `REVERSE_DWELL`, and reversing is ~180° of body slip, so the spin check requires a forward gear or it misfires.
- **[crates/driftmaster-core/src/baseline.rs](file:///c:/git/driftmaster/crates/driftmaster-core/src/baseline.rs)**:
  - `PursuitDriver`: pure-pursuit steering plus a friction-limited speed profile. Laps the default circuit in **45.6 s** against a 28.2 s friction bound, and survives ~75% of random starts. It never uses the handbrake and understeers on snow - that gap is what a learned policy is for.
- **[src/sim.rs](file:///c:/git/driftmaster/src/sim.rs)** and **[src/render.rs](file:///c:/git/driftmaster/src/render.rs)**: the Bevy side - ECS newtypes, the systems that drive the solver from frame time, and mesh assembly.
- **[src/main.rs](file:///c:/git/driftmaster/src/main.rs)**:
  - Spawn coordinates: $(0.0, 0.65, -90.0)$ on the main straight.
  - Controls & Cameras: <kbd>W</kbd>/<kbd>S</kbd> (Throttle/Brake), <kbd>A</kbd>/<kbd>D</kbd> (Steering), <kbd>Space</kbd> (Handbrake), <kbd>C</kbd> (105° Hood / Chase camera), <kbd>R</kbd> (Reset).
  - Gamepad (Xbox layout, via Bevy's gilrs backend, any number of pads merged): left stick X steers, **RT/LT are analog throttle/brake**, A or RB handbrake, Y camera, View/Back reset. Keyboard stays live alongside; the pad goes through the same `apply_steer_input` rate-limited rack.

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
- **Signed quantities: positive is LEFT.** With $+Y$ up and $+Z$ forward, $ec{Y} 	imes ec{T}$ points to the **left** of travel, so in the body frame $+X$ is the left-hand side. Everything signed follows that one convention - `Vehicle::steering_angle`, `TrackPoint::lateral`, `TrackPoint::curvature`, `Action::steer` and the body slip angle. A car sitting left of the centreline (`lateral > 0`) is corrected by *negative* steer. `a_closed_lap_turns_through_exactly_one_revolution` pins the curvature sign without hard-coding the circuit. (Note the $ec{R}_{	ext{right}}$ label above is the mesh code's own naming and does not match this frame; trust the code and this bullet.)

---

## 4. Development & Verification Workflow

1. **Verify Compilation**:
   ```powershell
   cargo check --workspace --all-targets
   ```
2. **Verify Vehicle Dynamics** (head-less, no window required):
   ```powershell
   cargo test -p driftmaster-core
   ```
   Prefer this over `cargo test --workspace` while working on the core: it skips
   Bevy entirely, so the edit-test loop is about 10 s instead of the ~10 minutes
   an LTO release build of the game costs. Run the full workspace before
   committing anything that touches `src/`.
   The suite asserts on behaviour, not implementation: the car settles at rest without creeping, reaches 100 km/h in a plausible time, stops from 25 m/s inside a realistic distance and stays stopped, generates lateral load transfer and body roll, locks the rear axle on the handbrake, keeps peak lateral acceleration inside the friction budget, and stays finite under 30 s of abusive input. **Run it after any physics change.**
3. **Launch Game**:
   ```powershell
   cargo run
   ```
4. **Key Guidelines for Future Modifications**:
   - Always keep road meshes as continuous closed ribbons; do not create disconnected sub-quad entities that cause normal seams or shadow acne.
   - Do not lower `PHYSICS_DT` below ~1/250 s. The wheel-spin/tyre-carcass loop has a natural frequency around 150 rad/s and will go unstable with a coarser step.
   - Keep tyre forces applied at the contact patch, not the hub. Moving them back to the hub silently removes all body roll, dive and squat.
   - Resist adding blanket damping (`velocity *= 0.98`) to fix an instability — it flattens the whole model's feel. Find the real cause instead.
   - When modifying `TRACK_WAYPOINTS`, ensure the start straight has at least 3 consecutive collinear points along $X=0$ for tangent alignment.
