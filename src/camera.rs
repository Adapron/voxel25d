//! Minimal 2D camera: a world-space position (in voxel units) and a zoom factor.
//!
//! The camera knows nothing about the GPU or the voxel world.

use glam::Vec2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// World-space (x, y) the camera looks straight down at, in voxel units.
    pub position: Vec2,
    zoom: f32,
    zoom_min: f32,
    zoom_max: f32,
}

impl Camera {
    /// Creates a camera. The zoom limits are sorted and sanitised; the initial
    /// zoom is clamped into them.
    pub fn new(position: Vec2, zoom: f32, zoom_min: f32, zoom_max: f32) -> Self {
        let lo = zoom_min.min(zoom_max).max(f32::EPSILON);
        let hi = zoom_min.max(zoom_max).max(lo);
        let mut camera = Self {
            position,
            zoom: lo,
            zoom_min: lo,
            zoom_max: hi,
        };
        camera.set_zoom(zoom);
        camera
    }

    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    pub fn zoom_limits(&self) -> (f32, f32) {
        (self.zoom_min, self.zoom_max)
    }

    /// Moves the camera by `delta` world units.
    pub fn translate(&mut self, delta: Vec2) {
        if delta.is_finite() {
            self.position += delta;
        }
    }

    /// Sets the zoom, clamped to the limits. Non-finite values are ignored.
    pub fn set_zoom(&mut self, zoom: f32) {
        if zoom.is_finite() {
            self.zoom = zoom.clamp(self.zoom_min, self.zoom_max);
        }
    }

    /// Multiplies the zoom by `factor` (> 0), clamped to the limits.
    pub fn zoom_by(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            self.set_zoom(self.zoom * factor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera::new(Vec2::new(10.0, 20.0), 1.0, 0.5, 4.0)
    }

    #[test]
    fn translation_is_additive() {
        let mut c = camera();
        c.translate(Vec2::new(1.0, -2.0));
        c.translate(Vec2::new(0.5, 0.5));
        assert_eq!(c.position, Vec2::new(11.5, 18.5));
    }

    #[test]
    fn translation_ignores_non_finite_input() {
        let mut c = camera();
        c.translate(Vec2::new(f32::NAN, 1.0));
        assert_eq!(c.position, Vec2::new(10.0, 20.0));
    }

    #[test]
    fn zoom_multiplies() {
        let mut c = camera();
        c.zoom_by(2.0);
        assert_eq!(c.zoom(), 2.0);
        c.zoom_by(0.5);
        assert_eq!(c.zoom(), 1.0);
    }

    #[test]
    fn zoom_respects_limits() {
        let mut c = camera();
        c.zoom_by(100.0);
        assert_eq!(c.zoom(), 4.0);
        c.zoom_by(1e-6);
        assert_eq!(c.zoom(), 0.5);
        c.set_zoom(-3.0);
        assert_eq!(c.zoom(), 0.5);
    }

    #[test]
    fn invalid_zoom_factors_are_ignored() {
        let mut c = camera();
        c.zoom_by(0.0);
        c.zoom_by(-1.0);
        c.zoom_by(f32::NAN);
        c.zoom_by(f32::INFINITY);
        assert_eq!(c.zoom(), 1.0);
    }

    #[test]
    fn constructor_clamps_and_sorts_limits() {
        let c = Camera::new(Vec2::ZERO, 10.0, 4.0, 0.5);
        assert_eq!(c.zoom_limits(), (0.5, 4.0));
        assert_eq!(c.zoom(), 4.0);
    }

    #[test]
    fn zoom_and_translation_are_independent() {
        let mut c = camera();
        c.translate(Vec2::new(3.0, 3.0));
        c.zoom_by(2.0);
        assert_eq!(c.position, Vec2::new(13.0, 23.0));
        c.translate(Vec2::new(-3.0, -3.0));
        assert_eq!(c.zoom(), 2.0);
    }
}
