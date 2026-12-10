//! Engine-free core of DriftMaster: vehicle dynamics, circuit geometry, the
//! headless training environment and a classical reference driver.
//!
//! Nothing here depends on Bevy, a window, a renderer or a wall clock. That is
//! deliberate - it is what lets the solver be driven at thousands of times
//! realtime from a trainer, cross-compiled for a headless box, or linked into a
//! Python extension, none of which want a game engine attached.
//!
//! The game crate on top adds rendering, input and the ECS wiring.

pub mod baseline;
pub mod camera;
pub mod drift_pilot;
pub mod env;
pub mod math;
pub mod physics;
pub mod policy;
pub mod track;
pub mod trained_weights;
pub mod vision;
pub mod vision_net;

pub use math::Transform;
