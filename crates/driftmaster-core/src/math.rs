//! The small slice of transform maths the solver needs.
//!
//! `glam` supplies the vector and quaternion types - the same ones Bevy
//! re-exports, so they pass across the crate boundary untouched. Only a rigid
//! transform is missing, and the engine's version of that carries a scale the
//! vehicle never uses.

use glam::{Quat, Vec3};

/// Position and orientation. No scale: a rigid body does not have one, and
/// leaving it out keeps `transform_point` to a rotate and an add.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Transform {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Transform {
            translation: Vec3::new(x, y, z),
            rotation: Quat::IDENTITY,
        }
    }

    pub fn from_translation(translation: Vec3) -> Self {
        Transform {
            translation,
            rotation: Quat::IDENTITY,
        }
    }

    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Takes a point from local space into world space.
    #[inline]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        self.rotation * point + self.translation
    }

    /// The body's forward axis (+Z) in world space.
    #[inline]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::Z
    }
}
