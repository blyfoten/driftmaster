# DriftMaster: 3D 4WD Rallycross Sim & 6-DOF IMU Telemetry

A high-performance 3D Rallycross racing game and vehicle dynamics simulation built in **Rust (Bevy 0.14)** and **WebGL (Three.js)**. 

Featuring 4WD powertrain, 4-corner raycast suspension with spring-damper physics, realistic friction circle tire grip, multi-surface rallycross tracks with mixed traction, and a virtual **6-DOF IMU Sensor** (3-axis Accelerometer + 3-axis Gyroscope) mounted at the chassis Center of Gravity (CG).

---

## 🌟 Key Features

### 1. Full Powertrain & Raycast Suspension
- **Engine → Gearbox → Differentials**: A torque-curve engine (340 N·m @ 4,600 rpm, 7,200 rpm limiter) drives an auto clutch, a 6-speed automatic gearbox plus reverse, and a 40/60 centre differential with viscous limited-slip on both axles. **Every wheel carries its own angular velocity**, so wheelspin, brake lockup, engine braking and diff behaviour emerge from the solve instead of being scripted.
- **Independent 4-Wheel Suspension**: Raycast strut per corner with spring force ($F = k \cdot x$), asymmetric bump/rebound damping and a progressive bump stop ($k = 30$/$33\,\text{kN/m}$ front/rear, 0.44 m travel). Tyre forces act **at the contact patch**, so body roll, dive and squat come out of the rigid-body solve rather than being faked.
- **Rigid-Body Inertia Tensor**: Full inertia tensor including the gyroscopic $\vec{\omega} \times I\vec{\omega}$ term, solved in the body frame — no blanket angular damping propping the car up.
- **Aerodynamics**: Drag ($C_dA = 0.90\,\text{m}^2$) plus downforce ($C_lA = 0.70\,\text{m}^2$, 42% front) applied at the axle lines.

### 2. Transient Magic-Formula Tire Model
- **Relaxation-Length Carcass**: Slip builds over rolled distance ($\sigma_x = 0.22\,\text{m}$, $\sigma_y = 0.40\,\text{m}$) rather than instantaneously, giving the tyre a natural lag — and real stiction at a standstill, with no low-speed jitter or creep.
- **Combined Slip in One Curve**: Slip ratio $\kappa$ and $\tan\alpha$ are each normalised by the surface's peak slip, combined into a single slip vector $\vec{s}$, and evaluated once:
  $$\vec{F} = \mu(F_z)\,F_z\,f(|\vec{s}|)\,\hat{s}, \qquad f(1) = 1$$
  The friction ellipse is implicit, and $f$ falls away past the peak to a sliding plateau — so the tyre has a real breakaway point and a distinct sliding regime, not just a hard clamp.
- **Load Sensitivity**: $\mu = \mu_0\left(1 - 0.20\left(F_z/F_{z,0} - 1\right)\right)$, which is what makes weight transfer actually cost grip and gives the car its under/oversteer balance.
- Measured behaviour: 0–100 km/h in 4.4 s, 201 km/h rev-limited top speed, 100 km/h → rest in 34 m at 1.41 G peak, and steady-state lateral grip of **1.30 G on asphalt, 0.70 G on gravel, 0.31 G on snow** — tracking each surface's $\mu$ almost exactly.

### 3. Mixed-Surface Rallycross Track
Traverse continuous track segments with distinct friction coefficients ($\mu$) and visual textures:
| Surface | Friction ($\mu$) | Characteristics |
| :--- | :---: | :--- |
| **Asphalt** | **1.28** | High grip, fast cornering, sharp turn-in, dark tarmac visual |
| **Gravel** | **0.78** | Moderate grip, loose gravel slides, dust particle plumes, earth tones |
| **Snow / Ice** | **0.34** | Low grip, extended braking distances, slippery drift transitions, ice reflections |

These are competition-tyre coefficients — a rally car on the right rubber for the surface, not a road car caught out on it. Loose surfaces also reach their peak at a much larger slip angle and keep almost all of their grip once sliding, which is why gravel and snow slide progressively instead of snapping away.

### 4. 6-DOF Virtual IMU Sensor (Center of Gravity Mount)
- **Strapdown Accelerometer (Specific Force)**:
  $$\vec{a}_{\text{body}} = R^{-1}(\vec{a}_{\text{world}} - \vec{g}_{\text{world}})$$
  Reads exact lateral ($A_x$), vertical ($A_y$), and longitudinal ($A_z$) specific force experienced at the Center of Gravity (including gravity offset).
- **Strapdown Gyroscope**:
  $$\vec{\omega}_{\text{body}} = R^{-1}(\vec{\omega}_{\text{world}})$$
  Reads Pitch Rate ($G_x$), Yaw Rate ($G_y$), and Roll Rate ($G_z$) in body coordinates.
- **Live G-G Acceleration Diagram**: Visualizes real-time lateral and longitudinal acceleration vectors overlaid against the active friction circle boundary.

### 5. Cameras & Visuals
- **105° Wide-Angle Hood Action Cam**: Cockpit/bumper action viewpoint with realistic ultra-wide field of view.
- **Chase / Orbit Cam**: 3rd-person smooth following camera (toggled with `C`).
- **Dynamic Wheels**: Wheels visually turn with steering angle, spin with road speed, and compress vertically along suspension travel.

---

## 🎮 Controls

| Action | Key |
| :--- | :--- |
| **Throttle (Accelerate)** | <kbd>W</kbd> / <kbd>▲ Up</kbd> |
| **Brake / Reverse** | <kbd>S</kbd> / <kbd>▼ Down</kbd> |
| **Steer Left / Right** | <kbd>A</kbd> <kbd>D</kbd> / <kbd>◄</kbd> <kbd>►</kbd> |
| **Handbrake** | <kbd>Space</kbd> (locks the rear axle — combined slip does the rest) |
| **Toggle Camera** | <kbd>C</kbd> (Switch 105° Hood Cam ↔ Chase Cam) |
| **Reset Vehicle** | <kbd>R</kbd> (Respawn at start line) |

---

## 🚀 Running the Project

### Option A: Interactive Browser Simulation (Instant / Zero-Install)
Open `index.html` directly in any modern web browser or serve via:
```bash
# Using Python
python -m http.server 8080

# Using Node / npx
npx serve .
```
Then navigate to `http://localhost:8080` in your browser.

### Option B: Native Rust (Bevy 0.14)
Once the Rust toolchain (`cargo`, `rustc`) is installed:
```bash
cargo run --release
```

Verify the vehicle dynamics head-lessly (no window needed):
```bash
cargo test --release                              # behavioural assertions
cargo test --release -- --ignored --nocapture     # dyno sheet: 0-100, braking, per-surface grip
```

---

## 📁 Project Architecture

```
driftmaster/
├── Cargo.toml          # Rust package config (Bevy 0.14)
├── src/
│   ├── main.rs         # Bevy app entry, camera systems, input loop
│   ├── physics.rs      # Raycast suspension, friction circle, 6-DOF IMU
│   ├── track.rs        # Multi-surface track generator & materials
│   └── ui.rs           # Real-time HUD telemetry readout
├── index.html          # Interactive WebGL 3D simulator HTML
├── game.js             # Three.js 3D rally engine & physics matching Rust
├── style.css           # Cyber-rally telemetry dashboard design system
└── README.md           # Documentation & physics reference
```
