# DriftMaster: 3D 4WD Rallycross Sim & 6-DOF IMU Telemetry

A high-performance 3D Rallycross racing game and vehicle dynamics simulation built in **Rust (Bevy 0.14)** and **WebGL (Three.js)**. 

Featuring 4WD powertrain, 4-corner raycast suspension with spring-damper physics, realistic friction circle tire grip, multi-surface rallycross tracks with mixed traction, and a virtual **6-DOF IMU Sensor** (3-axis Accelerometer + 3-axis Gyroscope) mounted at the chassis Center of Gravity (CG).

---

## 🌟 Key Features

### 1. 4WD Powertrain & Raycast Suspension
- **Independent 4-Wheel Suspension**: Each corner calculates raycast ground penetration, spring displacement force ($F_{\text{spring}} = k \cdot x$), and viscous damping ($F_{\text{damper}} = -c \cdot v_{\text{susp}}$) with $k = 32,000\,\text{N/m}$ and $c = 2,800\,\text{N}\cdot\text{s/m}$.
- **4WD Torque Distribution**: Drive torque (9,200–9,500 N) distributed equally across all 4 wheels, with engine braking drag and rear handbrake lockup.
- **Rigid-Body Inertia Tensor**: 3-axis moment of inertia box approximation for realistic pitch, roll, and yaw dynamics during high-speed weight transfers and Scandinavian flicks.

### 2. Realistic Friction Circle Tire Grip
- **Vector-Summed Tire Force**: Longitudinal force ($F_{\text{lon}}$) and lateral cornering force ($F_{\text{lat}} = -C_{\alpha} \cdot v_{\text{slip},\text{lat}}$) are vectorially clamped to the peak friction circle:
  $$\sqrt{F_{\text{lon}}^2 + F_{\text{lat}}^2} \le \mu \cdot F_N$$
- As throttle or braking increases, available lateral grip decreases realistically, enabling power slides, drifts, and counter-steering.

### 3. Mixed-Surface Rallycross Track
Traverse continuous track segments with distinct friction coefficients ($\mu$) and visual textures:
| Surface | Friction ($\mu$) | Characteristics |
| :--- | :---: | :--- |
| **Asphalt** | **1.05** | High grip, fast cornering, sharp turn-in, dark tarmac visual |
| **Gravel** | **0.60** | Moderate grip, loose gravel slides, dust particle plumes, earth tones |
| **Snow / Ice** | **0.18** | Ultra-low grip, extended braking distances, slippery drift transitions, ice reflections |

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
| **Handbrake** | <kbd>Space</kbd> |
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
