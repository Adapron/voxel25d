//! CPU reference implementation and source of truth for GPU per-layer origins.
//!
//! WGSL uploads and consumes the origin table produced by this module; it does
//! not duplicate snapping or projection formulas.
//!
//! # Model
//!
//! The camera hovers at height `camera_height` above the layer stack and looks
//! straight down. A layer at height `z` has depth
//! `d = camera_height - z * layer_height` (distance along the view axis). A
//! layer is a plane parallel to the screen, so the whole layer is scaled
//! uniformly:
//!
//! ```text
//! pixels_per_voxel = zoom * focal / d            (proportional to 1/d)
//! origin_px        = viewport/2 - camera.position * pixels_per_voxel
//! screen_px(x, y)  = origin_px + (x, y) * pixels_per_voxel
//! ```
//!
//! World +x is screen right and world +y is screen down (image convention).
//! Higher layers are closer, so they are drawn larger and slide faster when the
//! camera moves: that is the parallax. Depths `d <= near` are invalid and
//! rejected (`None`), which also covers `d == 0`, negatives and NaN.

use glam::{IVec2, Vec2, Vec3};

use crate::camera::Camera;
use crate::world::WORLD_LAYERS;

pub const FP_BITS: u32 = 16;
pub const FP_SCALE: i64 = 1i64 << FP_BITS;
const GPU_FRAC_BITS: u32 = 32;
const GPU_FIXED_ONE: f64 = (1u64 << GPU_FRAC_BITS) as f64;

/// `vec4` slots in the per-layer origin table uploaded to the GPU. Each slot
/// packs two layer origins, so this is half the layer stack (rounded up).
pub const LAYER_ORIGIN_SLOTS: usize = (WORLD_LAYERS as usize).div_ceil(2);

/// Layer the per-layer view offsets and snapping chain are anchored to.
///
/// This is deliberately a fixed constant rather than the top of the stack: the
/// offsets of every terrain layer must not move when [`WORLD_LAYERS`] grows.
/// Anchoring at the old top layer (the 120-layer stack's layer 119) keeps the
/// terrain exactly where it was and lets the extra layers extend upward.
pub const ORIGIN_REFERENCE_LAYER: u32 = 119;

/// Convert a positive ratio to the project's 16.16 fixed-point representation.
pub fn fixed_ratio(ratio: f32) -> i32 {
    if !ratio.is_finite() {
        return 0;
    }
    (ratio.clamp(0.0, 1.0) * FP_SCALE as f32).round() as i32
}

/// Floor integer division, including for negative values.
fn floor_div(numerator: i64, denominator: i64) -> i64 {
    numerator.div_euclid(denominator)
}

/// Apply a nested fixed-point floor chain. The first value is the position for
/// the fastest layer; each stage is 16.16 and must be in [0, 1].
pub fn nested_floor_offsets(n: i64, stages: &[i32]) -> Vec<i64> {
    let mut offsets = Vec::with_capacity(stages.len() + 1);
    offsets.push(n);
    for &stage in stages {
        let stage = i64::from(stage).clamp(0, FP_SCALE);
        let next = floor_div(offsets.last().copied().unwrap_or(0) * stage, FP_SCALE);

        offsets.push(next);
    }
    offsets
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Focal length in pixels: pixels per voxel at depth 1 and zoom 1.
    pub focal: f32,
    /// Height of the camera above layer 0, in layers.
    pub camera_height: f32,
    /// Minimum valid depth (> 0). Layers at or nearer than this are not drawn.
    pub near: f32,
    /// layer height
    pub layer_height: f32,
}

impl Default for Projection {
    fn default() -> Self {
        Self {
            focal: 200.0,
            camera_height: 24.0,
            near: 0.5,
            layer_height: 0.13,
        }
    }
}

impl Projection {
    /// Farthest depth used to normalise depth-buffer values.
    pub fn far(&self) -> f32 {
        self.camera_height + 1.0 * self.layer_height
    }

    /// Depth of the layer plane at height `layer_z`, or `None` if invalid.
    pub fn depth(&self, layer_z: f32) -> Option<f32> {
        let d = self.camera_height - layer_z * self.layer_height;

        (d.is_finite() && d > self.near.max(f32::EPSILON)).then_some(d)
    }

    /// Pixels per voxel for a given depth, or `None` if the depth is invalid.
    pub fn scale_at_depth(&self, depth: f32, zoom: f32) -> Option<f32> {
        (depth.is_finite() && depth > self.near.max(f32::EPSILON) && zoom > 0.0)
            .then(|| zoom * self.focal / (depth))
    }

    /// Pixels per voxel for the layer at height `layer_z`.
    pub fn layer_scale(&self, layer_z: f32, zoom: f32) -> Option<f32> {
        self.scale_at_depth(self.depth(layer_z)?, zoom)
    }

    pub fn hash(layer_z: f32) -> f32 {
        let mut h = layer_z.to_bits() as u64;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^= h >> 33;
        let hash = (h & 0xFFFFFFFF) as u32;
        (hash as f32 / 0xFFFFFFFFu32.cast_signed() as f32) * 2.0 - 1.0
    }

    /// Screen position (pixels) of the layer's world origin (0, 0).
    ///
    /// The result comes from the same per-layer GPU-origin table uploaded to
    /// WGSL, so CPU texel lookup and GPU rasterization cannot diverge.
    pub fn layer_origin(
        &self,
        layer_z: f32,
        camera: &Camera,
        viewport: Vec2,
        snap: bool,
    ) -> Option<Vec2> {
        self.depth(layer_z)?;
        let layer = layer_z as usize;
        if layer_z < 0.0 || layer_z.fract() != 0.0 || layer >= WORLD_LAYERS as usize {
            return None;
        }
        Some(gpu_layer_origins(camera, self, viewport, snap)[layer])
    }

    /// Projects a world position `(x, y, z)` to screen pixels (exact, unsnapped).
    pub fn project(&self, world: Vec3, camera: &Camera, viewport: Vec2) -> Option<Vec2> {
        let scale = self.layer_scale(world.z, camera.zoom())?;
        Some(viewport * 0.5 + (world.truncate() - camera.position) * scale)
    }

    /// Inverse of [`project`](Self::project) on the plane at height `layer_z`.
    pub fn unproject(
        &self,
        screen: Vec2,
        layer_z: f32,
        camera: &Camera,
        viewport: Vec2,
    ) -> Option<Vec2> {
        let scale = self.layer_scale(layer_z, camera.zoom())?;
        Some(camera.position + (screen - viewport * 0.5) / scale)
    }

    /// Integer texel of layer `layer_z` covered by the screen pixel centre
    /// `pixel_center`. Matches the fragment shader.
    pub fn texel_at(
        &self,
        pixel_center: Vec2,
        layer_z: f32,
        camera: &Camera,
        viewport: Vec2,
        snap: bool,
    ) -> Option<IVec2> {
        let scale = self.layer_scale(layer_z, camera.zoom())?;
        let origin = self.layer_origin(layer_z, camera, viewport, snap)?;
        let t = ((pixel_center - origin) / scale).floor();
        Some(IVec2::new(t.x as i32, t.y as i32))
    }

    /// Maps a valid depth to the `[0, 1]` depth-buffer range (linear, nearer = smaller).
    pub fn ndc_depth(&self, depth: f32) -> f32 {
        ((depth - self.near) / (self.far() - self.near)).clamp(0.0, 1.0)
    }
}

/// Snapped per-layer offsets used by the shared CPU/GPU origin table.
///
/// This is the sole implementation of the nested 32-bit fixed-point snapping
/// chain. WGSL receives the resulting origins and performs no snapping math.
///
/// The chain is anchored at [`ORIGIN_REFERENCE_LAYER`], not the top of the
/// stack, so layers below the anchor keep identical offsets no matter how many
/// layers are added above. Layers above the anchor are walked outward with the
/// same chain (their ratios exceed one, since they are nearer the camera).
pub fn gpu_snapped_offsets(
    camera: &Camera,
    projection: &Projection,
    snap: bool,
) -> ([i32; WORLD_LAYERS as usize], [i32; WORLD_LAYERS as usize]) {
    let (off_x, off_y) = snapped_layer_offsets(
        camera,
        projection,
        snap,
        WORLD_LAYERS as usize,
        reference_layer() as usize,
    );
    (
        off_x.try_into().expect("offset count matches the stack"),
        off_y.try_into().expect("offset count matches the stack"),
    )
}

/// [`ORIGIN_REFERENCE_LAYER`], clamped to a valid layer of the current stack.
fn reference_layer() -> u32 {
    ORIGIN_REFERENCE_LAYER.min(WORLD_LAYERS.saturating_sub(1))
}

/// Builds the snapped offset tables for an explicit stack height and reference
/// layer. Taking both as parameters lets the tests prove that the terrain-layer
/// offsets are independent of the stack height.
fn snapped_layer_offsets(
    camera: &Camera,
    projection: &Projection,
    snap: bool,
    layer_count: usize,
    reference: usize,
) -> (Vec<i32>, Vec<i32>) {
    let mut off_x = vec![0i32; layer_count];
    let mut off_y = vec![0i32; layer_count];

    if !snap || layer_count == 0 || reference >= layer_count {
        return (off_x, off_y);
    }

    let Some(reference_depth) = projection.depth(reference as f32) else {
        return (off_x, off_y);
    };
    let reference_depth = reference_depth as f64;

    let pixels_per_voxel = projection.focal as f64 * camera.zoom() as f64 / reference_depth;
    if !pixels_per_voxel.is_finite() {
        return (off_x, off_y);
    }

    let root_x = (camera.position.x as f64 * pixels_per_voxel).floor() as i64;
    let root_y = (camera.position.y as f64 * pixels_per_voxel).floor() as i64;
    // Vertical offset that "angles" the view: layers below the reference sit
    // progressively lower on screen, layers above it sit higher.
    let tilt = |z: usize| -> i64 {
        ((reference as f64 - z as f64) * projection.layer_height as f64 * 20.0).round() as i64
    };

    // Layers at or below the anchor, farthest first (ratio <= 1).
    let (mut prev_depth, mut cur_x, mut cur_y) = (reference_depth, root_x, root_y);
    for z in (0..reference).rev() {
        let Some(depth) = projection.depth(z as f32) else {
            break;
        };
        let depth = depth as f64;
        let ratio = (prev_depth / depth).clamp(0.0, 1.0);
        let ratio_fx = (ratio * GPU_FIXED_ONE).round() as u64;
        let phase = gpu_layer_phase(z);
        cur_x = gpu_step(cur_x, ratio_fx, phase);
        cur_y = gpu_step(cur_y, ratio_fx, phase);
        off_x[z] = gpu_to_i32(root_x.saturating_sub(cur_x));
        off_y[z] = gpu_to_i32(root_y.saturating_sub(cur_y) + tilt(z));
        prev_depth = depth;
    }

    // Layers above the anchor, nearest last (ratio > 1). Stop at the first
    // layer that reaches the near plane; anything above it cannot be drawn.
    let (mut prev_depth, mut cur_x, mut cur_y) = (reference_depth, root_x, root_y);
    for z in (reference + 1)..layer_count {
        let Some(depth) = projection.depth(z as f32) else {
            break;
        };
        let depth = depth as f64;
        let ratio = prev_depth / depth;
        let ratio_fx = (ratio * GPU_FIXED_ONE).round() as u64;
        let phase = gpu_layer_phase(z);
        cur_x = gpu_step(cur_x, ratio_fx, phase);
        cur_y = gpu_step(cur_y, ratio_fx, phase);
        off_x[z] = gpu_to_i32(root_x.saturating_sub(cur_x));
        off_y[z] = gpu_to_i32(root_y.saturating_sub(cur_y) + tilt(z));
        prev_depth = depth;
    }

    (off_x, off_y)
}

/// Exact origin of the reference layer, before per-layer offsets.
pub fn gpu_exact_global_origin(
    camera: &Camera,
    projection: &Projection,
    viewport: Vec2,
    snap: bool,
) -> [f32; 2] {
    if !snap {
        return [0.0, 0.0];
    }

    let reference = reference_layer();
    let Some(depth) = projection.depth(reference as f32) else {
        return [0.0, 0.0];
    };

    let scale = camera.zoom() * projection.focal / depth;
    let exact = viewport * 0.5 - camera.position * scale;
    [exact.x.round(), exact.y.round()]
}

/// Complete per-layer origin table uploaded to the GPU.
pub fn gpu_layer_origins(
    camera: &Camera,
    projection: &Projection,
    viewport: Vec2,
    snap: bool,
) -> [Vec2; WORLD_LAYERS as usize] {
    let mut origins = [Vec2::ZERO; WORLD_LAYERS as usize];

    if snap {
        let (offset_x, offset_y) = gpu_snapped_offsets(camera, projection, true);
        let global = gpu_exact_global_origin(camera, projection, viewport, true);
        let global = Vec2::new(global[0], global[1]);
        for z in 0..WORLD_LAYERS as usize {
            if projection.depth(z as f32).is_some() {
                origins[z] = global + Vec2::new(offset_x[z] as f32, offset_y[z] as f32);
            }
        }
    } else {
        for (z, origin) in origins.iter_mut().enumerate() {
            if let Some(scale) = projection.layer_scale(z as f32, camera.zoom()) {
                *origin = viewport * 0.5 - camera.position * scale;
            }
        }
    }

    origins
}

#[inline]
fn gpu_to_i32(value: i64) -> i32 {
    value.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

#[inline]
fn gpu_layer_phase(z: usize) -> u64 {
    (z as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> GPU_FRAC_BITS
}

#[inline]
fn gpu_step(value: i64, ratio: u64, phase: u64) -> i64 {
    ((value as i128 * ratio as i128 + phase as i128) >> GPU_FRAC_BITS) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: Vec2 = Vec2::new(1280.0, 720.0);

    fn proj() -> Projection {
        Projection {
            focal: 100.0,
            camera_height: 20.0,
            near: 0.5,
            layer_height: 1.0,
        }
    }

    fn cam(x: f32, y: f32, zoom: f32) -> Camera {
        Camera::new(Vec2::new(x, y), zoom, 0.1, 10.0)
    }

    fn close(a: Vec2, b: Vec2) -> bool {
        (a - b).abs().max_element() < 1e-3
    }

    #[test]
    fn point_under_camera_projects_to_viewport_centre() {
        let p = proj().project(Vec3::new(5.0, 7.0, 3.0), &cam(5.0, 7.0, 1.0), VIEW);
        assert!(close(p.unwrap(), VIEW * 0.5));
    }

    #[test]
    fn horizontal_change_moves_screen_x_only() {
        let c = cam(0.0, 0.0, 1.0);
        let a = proj().project(Vec3::new(0.0, 0.0, 0.0), &c, VIEW).unwrap();
        let b = proj().project(Vec3::new(2.0, 0.0, 0.0), &c, VIEW).unwrap();
        // depth 20, scale = 100 / 20 = 5 px/voxel
        assert!(close(b - a, Vec2::new(10.0, 0.0)));
    }

    #[test]
    fn vertical_change_moves_screen_y_only_downwards() {
        let c = cam(0.0, 0.0, 1.0);
        let a = proj().project(Vec3::new(0.0, 0.0, 0.0), &c, VIEW).unwrap();
        let b = proj().project(Vec3::new(0.0, 3.0, 0.0), &c, VIEW).unwrap();
        assert!(close(b - a, Vec2::new(0.0, 15.0)));
    }

    #[test]
    fn scale_is_inversely_proportional_to_depth() {
        let p = proj();
        for z in [0.0, 4.0, 10.0, 15.0] {
            let d = p.depth(z).unwrap();
            let s = p.layer_scale(z, 1.0).unwrap();
            assert!((s * d - p.focal).abs() < 1e-3, "s*d must equal focal");
        }
        // Halving the depth doubles the scale: z=10 -> d=10, z=0 -> d=20.
        let near = p.layer_scale(10.0, 1.0).unwrap();
        let far = p.layer_scale(0.0, 1.0).unwrap();
        assert!((near / far - 2.0).abs() < 1e-5);
    }

    #[test]
    fn layer_height_changes_apparent_layer_separation() {
        let mut p = proj();
        p.layer_height = 1.0;
        let close_depth = p.depth(5.0).unwrap();
        let close_scale = p.layer_scale(5.0, 1.0).unwrap();

        p.layer_height = 2.0;
        let wider_depth = p.depth(5.0).unwrap();
        let wider_scale = p.layer_scale(5.0, 1.0).unwrap();

        assert!(close_depth > wider_depth);
        assert!(wider_scale > close_scale);
        assert!((close_depth - 15.0).abs() < 1e-5);
        assert!((wider_depth - 10.0).abs() < 1e-5);
    }

    #[test]
    fn higher_layers_move_faster_under_camera_translation() {
        let p = proj();
        let before = cam(0.0, 0.0, 1.0);
        let after = cam(1.0, 0.0, 1.0);
        let world_low = Vec3::new(4.0, 0.0, 0.0);
        let world_high = Vec3::new(4.0, 0.0, 10.0);
        let shift =
            |w: Vec3| p.project(w, &after, VIEW).unwrap() - p.project(w, &before, VIEW).unwrap();
        // Moving the camera +1 voxel shifts content by -scale pixels.
        assert!(close(shift(world_low), Vec2::new(-5.0, 0.0)));
        assert!(close(shift(world_high), Vec2::new(-10.0, 0.0)));
    }

    #[test]
    fn zoom_scales_offsets_from_centre() {
        let p = proj();
        let w = Vec3::new(3.0, -2.0, 5.0);
        let a = p.project(w, &cam(0.0, 0.0, 1.0), VIEW).unwrap() - VIEW * 0.5;
        let b = p.project(w, &cam(0.0, 0.0, 2.5), VIEW).unwrap() - VIEW * 0.5;
        assert!(close(b, a * 2.5));
    }

    #[test]
    fn invalid_depths_are_rejected() {
        let p = proj();
        let c = cam(0.0, 0.0, 1.0);
        for z in [
            20.0,
            19.9,
            19.5,
            25.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(p.depth(z).is_none(), "z = {z}");
            assert!(p.project(Vec3::new(1.0, 1.0, z), &c, VIEW).is_none());
            assert!(p.layer_scale(z, 1.0).is_none());
        }
        assert!(p.scale_at_depth(0.0, 1.0).is_none());
        assert!(p.scale_at_depth(-1.0, 1.0).is_none());
        assert!(p.layer_scale(0.0, 0.0).is_none());
        // Never yields inf/NaN for anything it accepts.
        let s = p.layer_scale(19.0, 1.0).unwrap();
        assert!(s.is_finite() && s > 0.0);
    }

    #[test]
    fn project_unproject_round_trip() {
        let p = proj();
        let c = cam(12.0, -3.0, 1.7);
        for &w in &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(40.5, 17.25, 6.0),
            Vec3::new(-8.0, 90.0, 11.0),
        ] {
            let s = p.project(w, &c, VIEW).unwrap();
            let back = p.unproject(s, w.z, &c, VIEW).unwrap();
            assert!(close(back, w.truncate()), "{back:?} vs {w:?}");
        }
    }

    #[test]
    fn texel_lookup_is_consistent_with_projection() {
        let p = proj();
        let c = cam(33.3, 21.7, 1.3);
        for z in [0.0, 5.0, 11.0] {
            for t in [IVec2::new(0, 0), IVec2::new(10, 4), IVec2::new(95, 95)] {
                let centre = Vec3::new(t.x as f32 + 0.5, t.y as f32 + 0.5, z);
                let px = p.project(centre, &c, VIEW).unwrap();
                assert_eq!(p.texel_at(px, z, &c, VIEW, false), Some(t));
            }
        }
    }

    #[test]
    fn nested_floor_offsets_never_reverse_pairwise_gaps() {
        let stages = [fixed_ratio(0.9), fixed_ratio(0.9)];
        let mut previous: Option<Vec<i64>> = None;

        for n in -5000..=5000 {
            let offsets = nested_floor_offsets(n, &stages);
            if let Some(prev) = previous {
                for i in 0..offsets.len() {
                    for j in (i + 1)..offsets.len() {
                        let gap = offsets[i] - offsets[j];
                        let previous_gap = prev[i] - prev[j];
                        assert!(
                            gap >= previous_gap,
                            "gap({i},{j}) shrank from {previous_gap} to {gap} at N={n}"
                        );
                    }
                }
            }
            previous = Some(offsets);
        }
    }

    #[test]
    fn nested_floor_offsets_use_true_floor_for_negative_camera() {
        assert_eq!(nested_floor_offsets(-1, &[fixed_ratio(0.5)]), vec![-1, -1]);
        assert_eq!(nested_floor_offsets(-3, &[fixed_ratio(0.9)]), vec![-3, -3]);
    }

    #[test]
    fn ndc_depth_is_monotonic_and_in_range() {
        let p = proj();
        let mut last = -1.0;
        for z in (0..=19).rev().map(|z| z as f32) {
            // descending z => increasing depth
            let d = p.depth(z);
            if let Some(d) = d {
                let n = p.ndc_depth(d);
                assert!((0.0..=1.0).contains(&n));
                if z < 19.0 {
                    assert!(n > last);
                }
                last = n;
            }
        }
    }

    #[test]
    fn default_projection_keeps_every_layer_in_front_of_the_camera() {
        // The whole renderable stack - including the layers above the terrain
        // that objects and splines use - must be visible with the default
        // camera. If this fails, the stack was raised past what the camera can
        // see; raise `camera_height` (or lower `layer_height`) with it.
        let p = Projection::default();
        let mut lowest_scale = f32::INFINITY;
        for z in 0..WORLD_LAYERS {
            let scale = p
                .layer_scale(z as f32, 1.0)
                .unwrap_or_else(|| panic!("layer {z} of {WORLD_LAYERS} is behind the camera"));
            assert!(scale.is_finite() && scale > 0.0);
            lowest_scale = lowest_scale.min(scale);
        }
        // Higher layers are closer and therefore magnified, never the reverse.
        let bottom = p.layer_scale(0.0, 1.0).unwrap();
        assert!(p.layer_scale((WORLD_LAYERS - 1) as f32, 1.0).unwrap() > bottom);
        assert!(lowest_scale > 0.0);
    }

    #[test]
    fn layer_origin_slots_pack_two_origins_and_match_the_stack() {
        assert!(LAYER_ORIGIN_SLOTS * 2 >= WORLD_LAYERS as usize);
        assert!((LAYER_ORIGIN_SLOTS - 1) * 2 < WORLD_LAYERS as usize);
    }

    #[test]
    fn terrain_layer_offsets_are_independent_of_the_stack_height() {
        // The core of "chunks stay as they are": raising the renderable stack
        // must not move a single terrain layer. Compare the same camera against
        // the old 120-layer stack and a much taller one.
        let p = Projection::default();
        let c = cam(13.0, -7.0, 1.3);
        let reference = ORIGIN_REFERENCE_LAYER as usize;
        let (x_short, y_short) = snapped_layer_offsets(&c, &p, true, 120, reference);
        let (x_tall, y_tall) = snapped_layer_offsets(&c, &p, true, 240, reference);
        for z in 0..crate::world::TERRAIN_LAYERS as usize {
            assert_eq!(x_short[z], x_tall[z], "x offset for layer {z} moved");
            assert_eq!(y_short[z], y_tall[z], "y offset for layer {z} moved");
        }

        // The exact origin is the reference layer's, never the current top.
        let global = gpu_exact_global_origin(&c, &p, VIEW, true);
        let depth = p.depth(reference as f32).unwrap();
        let scale = c.zoom() * p.focal / depth;
        let exact = VIEW * 0.5 - c.position * scale;
        assert_eq!(global, [exact.x.round(), exact.y.round()]);
    }
}
