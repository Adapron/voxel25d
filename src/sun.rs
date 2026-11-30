//! Directional light state for shading: an azimuth/elevation sun that the
//! player can rotate.
//!
//! The renderer only receives the resulting unit vector, so this module owns
//! all of the angle bookkeeping. World axes match the rest of the project:
//! `+x` is screen right, `+y` is screen down, and `+z` is up (toward the
//! camera).

use glam::Vec3;

/// Azimuth of the default sun, in radians. Chosen so the default direction
/// matches the old hard-coded `(0.4, -0.55, 0.73)` (`atan2(-0.55, 0.4)`).
pub const DEFAULT_AZIMUTH: f32 = -0.942_000_04;
/// Elevation of the default sun above the horizon, in radians (~47°), matching
/// `(0.4, -0.55, 0.73)`.
pub const DEFAULT_ELEVATION: f32 = 0.820_790_4;
/// Azimuth change per rotation step, in radians (~8.6°).
pub const ROTATE_STEP: f32 = 0.15;

/// Wraps an angle into `[-PI, PI)`. Non-finite input becomes `0`.
fn wrap_angle(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let two_pi = std::f32::consts::TAU;
    let wrapped = angle % two_pi;
    if wrapped >= std::f32::consts::PI {
        wrapped - two_pi
    } else if wrapped < -std::f32::consts::PI {
        wrapped + two_pi
    } else {
        wrapped
    }
}

/// The sun as an azimuth around `+z` plus an elevation above the horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    azimuth: f32,
    elevation: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self {
            azimuth: DEFAULT_AZIMUTH,
            elevation: DEFAULT_ELEVATION,
        }
    }
}

impl Sun {
    /// Creates a sun. Non-finite angles fall back to the defaults and the
    /// elevation is clamped to the upper hemisphere.
    pub fn new(azimuth: f32, elevation: f32) -> Self {
        let fallback = Self::default();
        let azimuth = if azimuth.is_finite() {
            wrap_angle(azimuth)
        } else {
            fallback.azimuth
        };
        let elevation = if elevation.is_finite() {
            elevation.clamp(0.0, std::f32::consts::FRAC_PI_2)
        } else {
            fallback.elevation
        };
        Self { azimuth, elevation }
    }

    /// Azimuth in `[-PI, PI)`.
    pub fn azimuth(&self) -> f32 {
        self.azimuth
    }

    /// Elevation in `[0, PI/2]`.
    pub fn elevation(&self) -> f32 {
        self.elevation
    }

    /// Rotates the sun around `+z` by `delta` radians. Non-finite deltas are
    /// ignored.
    pub fn rotate(&mut self, delta: f32) {
        if delta.is_finite() {
            self.azimuth = wrap_angle(self.azimuth + delta);
        }
    }

    /// Unit vector pointing from the surface toward the sun.
    pub fn direction(&self) -> Vec3 {
        let (sin_el, cos_el) = self.elevation.sin_cos();
        let (sin_az, cos_az) = self.azimuth.sin_cos();
        Vec3::new(cos_el * cos_az, cos_el * sin_az, sin_el)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_is_unit_and_above_the_horizon() {
        for azimuth in [-3.0, -1.0, 0.0, 1.0, 3.0] {
            let sun = Sun::new(azimuth, 0.82);
            let direction = sun.direction();
            assert!((direction.length() - 1.0).abs() < 1e-5);
            assert!(direction.z > 0.0, "{direction:?}");
        }
    }

    #[test]
    fn default_matches_the_original_sun_direction() {
        let direction = Sun::default().direction();
        let expected = Vec3::new(0.4, -0.55, 0.73).normalize();
        assert!(
            (direction - expected).length() < 1e-4,
            "{direction:?} vs {expected:?}"
        );
    }

    #[test]
    fn rotation_turns_the_azimuth_and_keeps_the_elevation() {
        let mut sun = Sun::new(0.0, 0.5);
        let elevation = sun.elevation();
        let before = sun.direction();
        sun.rotate(std::f32::consts::FRAC_PI_2);
        assert!((sun.azimuth() - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert_eq!(sun.elevation(), elevation);
        // A quarter turn about +z maps +x to +y.
        let after = sun.direction();
        assert!((after.x - before.y).abs() < 1e-5, "{after:?}");
        assert!(after.z > 0.0);
    }

    #[test]
    fn azimuth_wraps_into_range() {
        let mut sun = Sun::new(std::f32::consts::PI - 0.1, 0.5);
        sun.rotate(0.2);
        let wrapped = sun.azimuth();
        assert!(
            (-std::f32::consts::PI..std::f32::consts::PI).contains(&wrapped),
            "{wrapped}"
        );
        assert!((wrapped - (-std::f32::consts::PI + 0.1)).abs() < 1e-5);
    }

    #[test]
    fn invalid_input_is_sanitised() {
        let mut sun = Sun::new(f32::NAN, f32::INFINITY);
        assert_eq!(sun, Sun::default());
        let azimuth = sun.azimuth();
        sun.rotate(f32::NAN);
        assert_eq!(sun.azimuth(), azimuth);

        // Elevation is clamped to the upper hemisphere.
        assert_eq!(Sun::new(0.0, 9.0).elevation(), std::f32::consts::FRAC_PI_2);
        assert_eq!(Sun::new(0.0, -9.0).elevation(), 0.0);
    }

    #[test]
    fn full_turn_returns_to_the_start() {
        let before = Sun::default().direction();
        let mut sun = Sun::default();
        sun.rotate(std::f32::consts::TAU);
        assert!((sun.direction() - before).length() < 1e-4);

        // Many small steps accumulate the same way as one big step.
        let mut stepped = Sun::default();
        for _ in 0..40 {
            stepped.rotate(ROTATE_STEP);
        }
        let mut single = Sun::default();
        single.rotate(40.0 * ROTATE_STEP);
        assert!((stepped.direction() - single.direction()).length() < 1e-4);
    }
}
