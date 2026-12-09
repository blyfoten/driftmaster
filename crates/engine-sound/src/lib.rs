//! # engine-sound
//!
//! Procedural engine audio: per-cylinder combustion events from the real
//! firing geometry, digital-waveguide exhaust pipes, muffler, intake, gear
//! whine, turbo, pops and bangs — driven by a compliant drivetrain simulation
//! or by a host game's own telemetry.
//!
//! A Rust port of [Engine_Sim](https://github.com/YigitSalihEmecen/Engine_Sim)
//! (MIT, Yigit Salih Emecen), restructured for a game: no allocation and no
//! locks on the audio thread, block-rate coefficient updates, ADAA instead of
//! oversampling, and an FDN instead of convolution.
//!
//! ## Three ways in
//!
//! * [`sim::EngineSim`] — our drivetrain + synth on one thread (offline, tools).
//! * [`realtime::channel`] — split into a game-thread controller and an
//!   audio-thread renderer; feed it [`params::Params`] from either
//!   [`physics::Drivetrain`] or [`telemetry::TelemetryDrive`].
//! * `rodio_source::EngineSource` (feature `rodio`) — a `rodio::Source`.

pub mod character;
pub mod combustion;
pub mod dsp;
pub mod exhaust;
pub mod fx;
pub mod gearbox;
pub mod layers;
pub mod params;
pub mod physics;
pub mod profiles;
pub mod realtime;
#[cfg(feature = "rodio")]
pub mod rodio_source;
pub mod shift;
pub mod sim;
pub mod synth;
pub mod telemetry;
pub mod util;

pub use layers::Pop;
pub use params::{Events, Params, ShiftPhase};
pub use physics::{Drivetrain, DrivetrainOptions};
pub use profiles::{EngineProfile, GearboxKind, TurboConfig, VehicleProfile, ENGINE_IDS, VEHICLE_IDS};
pub use sim::EngineSim;
pub use synth::{EngineSynth, Inputs, Mix, SoundConfig};
pub use telemetry::{Telemetry, TelemetryConfig, TelemetryDrive};
