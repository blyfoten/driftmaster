# engine-sound

Procedural engine audio for games. Each cylinder's blowdown is a discrete
combustion event placed by the engine's real firing geometry. The events drive
digital-waveguide header pipes, a collector, a muffler and shock
steepening, plus intake, gear whine, turbo, pops and clunks.

It is a Rust port of [Engine_Sim](https://github.com/YigitSalihEmecen/Engine_Sim)
by Yigit Salih Emecen (MIT, see `NOTICE`). The port is restructured for a game
audio thread:

* There is no allocation, locking or I/O in `update` or `render`.
* Filter coefficients update every 32 samples; gains glide per sample.
* Waveshapers use first-order ADAA instead of 2–4× oversampling.
* The convolution reverb is replaced by an 8-line FDN. Its RT60 and level are
  matched to the original's impulse response.
* Every pipe is a sample-accurate delay loop, phase-compensated against its own
  loss filter. Web Audio can't put a delay shorter than 128 samples in a cycle,
  so the original fell back to band-pass filters for short pipes.

**Cost:** 2.2–3.6 % of one core per engine at 48 kHz (27–45× realtime). The
worst case is a V12 with turbo. Run `cargo run --release --example bench` for
the full table.

## Quick listen

```sh
cargo run --release --example render_wav -- v8cross sports 0 v8.wav   # scripted drive → WAV
cargo run --release --example play --features cpal -- v6tt supercar 1  # live, type 0-9 + Enter
```

There are 16 built-in engines: `vtwin i3 rotary2 i4 boxer4 i5 i6 i6diesel v6
v6tt flat6 v8cross v8tt v8flat v10 v12`. There are 5 vehicles: `hatch sports
supercar muscle truck`.

## Architecture

```text
 game thread                                        audio callback
 ───────────                                        ──────────────
 Drivetrain (our physics)  ─┐
   or                       ├─ Params ─ SynthController ══SPSC══▶ SynthRenderer ─▶ out
 TelemetryDrive (host's)   ─┘      (per frame)  ◀══ pops, retired synths ══╛
```

* **`Params`** is a plain `Copy` block sent once per frame. It holds rpm, load,
  overrun, gear, boost, shift phase, and one-frame **events** (cut, lash,
  engage, bov, pop, shift_done). Use the events for camera shake, haptics and
  exhaust flames.
* **`EngineSynth`** holds every voice and the output chain. Build it off the
  audio thread: construction runs the pulse calibration and the muffler search.
* **`realtime::channel`** splits a synth into a `SynthController` and a
  `SynthRenderer`:
  * The `SynthController` (game thread) builds replacement synths when the
    engine or turbo changes.
  * The `SynthRenderer` (audio thread) cross-fades a new synth in over 40 ms.
    It sends the old one back to be dropped on the game thread.
  * Events that don't fit a full queue are merged into the next frame, so none
    are lost.
* **`EngineSim`** runs our drivetrain and the synth on one thread. Use it for
  offline rendering and tests.

## Adding it to driftmaster

The crate is already a workspace member on the `engine-sound` branch. It
doesn't depend on driftmaster.

### 1. Telemetry adapter

driftmaster's `Powertrain` is kinematic: rpm follows wheel speed, and there is
no clutch or driveline state. `TelemetryDrive` rebuilds what the sound needs
from that: load, overrun, exhaust heat and pops, turbo spool and BOV, and a
full cut → open → sync → engage → lash timeline on each gear change. It uses
the same thermal and spool models as the full simulation.

```rust
use engine_sound::*;

// Once, at spawn. `pt` is driftmaster_core::physics::Powertrain, `car` the Vehicle.
let mut sound = SoundConfig::builtin("i4").unwrap().with_turbo(true); // rally 2.0T
sound.engine.idle_rpm = pt.idle_rpm as f64;        // keep the synth's rpm scale
sound.engine.redline_rpm = pt.redline_rpm as f64;  // equal to the host's
sound.engine.peak_torque = pt.peak_torque as f64;
sound.engine.peak_torque_rpm = pt.peak_torque_rpm as f64;

let tcfg = TelemetryConfig {
    idle_rpm: pt.idle_rpm as f64,
    redline_rpm: pt.redline_rpm as f64,
    gear_ratios: pt.gear_ratios[1..].iter().map(|&r| r as f64).collect(), // [0] is reverse
    reverse_ratio: pt.gear_ratios[0] as f64,
    final_drive: pt.final_drive as f64,
    wheel_radius: car.wheels[0].radius as f64,
    gearbox: GearboxKind::Dct,   // driftmaster shifts in 0.30 s with a 0.16 s cut
    shift_time_ms: 160.0,
    turbo: sound.turbo().cloned(),
    seed: 1,
};
let mut drive = TelemetryDrive::new(tcfg);

// Gear teeth and final drive are only used for the gear-whine pitch.
let mut veh = VehicleProfile::builtin("hatch").unwrap();
veh.final_drive = pt.final_drive as f64;
veh.gear_ratios = pt.gear_ratios[1..].iter().map(|&r| r as f64).collect();
let (mut ctl, ren) = realtime::channel(48_000.0, sound, veh);

// Every frame, after physics::step:
let p = *drive.step(&Telemetry {
    dt: dt as f64,
    rpm: pt.rpm as f64,
    throttle: car.throttle as f64,
    brake: car.brake as f64,
    gear: pt.gear,
    speed: speed_mps as f64,
    clutch: None,              // or expose driftmaster's local `clutch` value
    limiter: None,             // emulated from rpm/redline if None
    wheel_slip: Some(slip),    // optional: wheelspin keeps the load up
});
ctl.frame(&p, &Inputs { distance: cam_distance01, ..Default::default() });
ctl.poll();
if p.ev.pop > 0.0 { /* flames, camera kick */ }
```

### 2. Playing it in Bevy 0.14

There are two options:

* **Its own cpal stream (simplest, lowest latency).** Move `ren` into a cpal
  output callback, as `examples/play.rs` does. Bevy's own audio is a separate
  stream, and the two coexist.
* **Through `bevy_audio`.** Enable the `rodio` feature, which matches
  bevy_audio 0.14's rodio 0.18. Then wrap `ren` in a `Decodable` asset whose
  decoder is `engine_sound::rodio_source::EngineSource`:

  ```rust
  #[derive(Asset, TypePath)]
  struct EngineAudio(std::sync::Arc<std::sync::Mutex<Option<engine_sound::realtime::SynthRenderer>>>);
  impl bevy::audio::Decodable for EngineAudio {
      type DecoderItem = f32;
      type Decoder = engine_sound::rodio_source::EngineSource;
      fn decoder(&self) -> Self::Decoder {
          engine_sound::rodio_source::EngineSource::new(self.0.lock().unwrap().take().expect("played once"))
      }
  }
  // app.add_audio_source::<EngineAudio>();
  ```

  rodio pulls audio in its own thread, so the same real-time rules apply.

### 3. Using our drivetrain instead

`physics::Drivetrain` is a compliant driveline: clutch stick-slip, backlash,
torsional shuffle, a launch controller, a torque converter and a rev limiter.
Its `step(dt)` returns `Params` directly, so it can replace the telemetry
adapter for a car whose gearbox you want to sound fully mechanical. It does
not compute tyre forces, though. Feed `speed` back from the host, or use it
only for the engine side.

## Live controls

All of these are 0..1.

| Input | What it does |
|---|---|
| `Inputs::strain` | Climbing or towing: more load at the same throttle. |
| `Inputs::aggression` | Opens the active exhaust valve: shallower muffler, more rasp. |
| `Inputs::roughness` | Engine health: cycle variation and misfires. |
| `Inputs::distance` | Air absorption, level drop, more room. |
| `Inputs::environment` | Open road to tunnel. |

Use `EngineSynth::set_position(x)` (or `SoundConfig::position`) for exterior
(0) to cabin (1). `SoundConfig` also carries `mix`, `tone`, `eq` and `fx`;
changes to those apply live with no rebuild. With the `serde` feature,
`SoundConfig::{from_json,to_json}` read and write the original's preset JSON
(camelCase field names).

## Deliberate departures from the original

* **Combustion source.** Only the AudioWorklet event source is ported. The
  wavetable fallback, its misfire gates and the detune LFO that only applied
  to it are omitted.
* **Waveguide delay.** It is re-tuned at every update. The original tuned it
  once, then wrote `nominal / scale`, which detuned the pipe from its own loss
  filter.
* **Reverb.** It is mono in and mono out. The original's stereo widener
  downmixed it anyway.
* **Compressors.** They have no hidden auto-makeup. The original divided it
  back out, so the net level is the same.
* **Turbo modulation.** Audio-rate modulation of turbo filter *frequencies*
  (the chirps) is applied every 32 samples, not every sample. Oscillator
  frequency modulation is still per sample.
