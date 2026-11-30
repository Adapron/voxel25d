//! CPU-side curves: control-point polylines rendered as voxels.
//!
//! A [`Curve`] is a sequence of 3D control points, each carrying a material,
//! evaluated as a clamped **uniform cubic B-spline**. The spline is rasterised
//! onto the existing voxel lattice: every sample is snapped to the nearest
//! whole voxel on its layer, and each resulting voxel takes the material of the
//! control point nearest to that snapped voxel. Transparent materials are never
//! emitted, so a curve only ever draws opaque voxels.
//!
//! The renderer uploads the rasterised voxels and draws them with the same
//! per-layer projection and pixel snapping as terrain and objects. Control
//! point positions are mutable at runtime; [`CurveWorld`] caches the rasterised
//! voxels and only rebuilds them when a curve changes.

use std::collections::HashSet;

use glam::Vec3;

use crate::world::{Material, WORLD_LAYERS};

/// Samples taken per B-spline segment when rasterising onto voxels. More samples
/// make the snapped chain smoother; eight is plenty at voxel resolution.
const SAMPLES_PER_SEGMENT: u32 = 8;

/// A curve control point: a world position and the material the curve uses
/// around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    /// World position in voxels. `z` is a world layer (fractional layers are
    /// snapped when rasterising).
    pub position: Vec3,
    pub material: Material,
}

impl CurvePoint {
    pub fn new(position: Vec3, material: Material) -> Self {
        Self { position, material }
    }
}

/// One opaque voxel produced by rasterising a curve. Coordinates are whole
/// world voxels and `layer` is the world layer, so the renderer can project the
/// voxel with the shared layer projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveVoxel {
    pub x: i32,
    pub y: i32,
    pub layer: u32,
    pub material: Material,
}

/// A curve defined by a sequence of control points.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve {
    points: Vec<CurvePoint>,
}

impl Curve {
    pub fn new(points: Vec<CurvePoint>) -> Self {
        Self { points }
    }

    pub fn points(&self) -> &[CurvePoint] {
        &self.points
    }

    /// Mutable control points. Callers must refresh the owning [`CurveWorld`]
    /// (or use its mutating helpers) so the cached voxels are rebuilt.
    pub fn points_mut(&mut self) -> &mut [CurvePoint] {
        &mut self.points
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Sets a control point's position. Returns `false` for an out-of-range
    /// index or a non-finite position.
    pub fn set_position(&mut self, index: usize, position: Vec3) -> bool {
        if !position.is_finite() {
            return false;
        }
        match self.points.get_mut(index) {
            Some(point) => {
                point.position = position;
                true
            }
            None => false,
        }
    }

    /// Moves a control point by `delta`. Non-finite deltas are ignored.
    pub fn translate_point(&mut self, index: usize, delta: Vec3) -> bool {
        let Some(point) = self.points.get(index) else {
            return false;
        };
        self.set_position(index, point.position + delta)
    }

    /// Evaluates the clamped uniform cubic B-spline at `segments`/`t`.
    ///
    /// The returned point is in world space. The curve is only defined for
    /// `segment < segment_count()`.
    pub fn sample(&self, segment: usize, t: f32) -> Option<Vec3> {
        let control = self.control_positions();
        let segments = segment_count(control.len())?;
        if segment >= segments {
            return None;
        }
        Some(bspline_point(&control, segment, t.clamp(0.0, 1.0)))
    }

    /// Number of cubic segments in the evaluated spline.
    pub fn segment_count(&self) -> usize {
        self.control_positions().len().saturating_sub(3)
    }

    /// Rasterises the curve onto whole voxels.
    ///
    /// The result is sorted by `(layer, x, y)` and contains no duplicates and no
    /// transparent or Air materials.
    pub fn rasterize(&self) -> Vec<CurveVoxel> {
        if self.points.is_empty() {
            return Vec::new();
        }
        if self.points.len() == 1 {
            let mut voxels = Vec::new();
            let mut seen = HashSet::new();
            self.emit_voxel(self.points[0].position, &mut seen, &mut voxels);
            return voxels;
        }

        let control = self.control_positions();
        let Some(segments) = segment_count(control.len()) else {
            return Vec::new();
        };

        // Sample the spline densely. Consecutive samples are then walked across
        // layers so a steep segment still fills every layer it crosses.
        let mut samples = Vec::with_capacity(segments * (SAMPLES_PER_SEGMENT as usize + 1));
        for segment in 0..segments {
            for step in 0..=SAMPLES_PER_SEGMENT {
                let t = step as f32 / SAMPLES_PER_SEGMENT as f32;
                samples.push(bspline_point(&control, segment, t));
            }
        }

        let mut seen = HashSet::new();
        let mut voxels = Vec::new();
        for pair in samples.windows(2) {
            self.emit_between(pair[0], pair[1], &mut seen, &mut voxels);
        }
        if let Some(&last) = samples.last() {
            self.emit_between(last, last, &mut seen, &mut voxels);
        }

        voxels.sort_by_key(|v| (v.layer, v.x, v.y));
        voxels
    }

    /// Clamped control positions: the first and last input points are repeated
    /// twice so the uniform B-spline starts and ends exactly on them.
    fn control_positions(&self) -> Vec<Vec3> {
        let mut control = Vec::with_capacity(self.points.len() + 4);
        if let (Some(first), Some(last)) = (self.points.first(), self.points.last()) {
            control.push(first.position);
            control.push(first.position);
            control.extend(self.points.iter().map(|p| p.position));
            control.push(last.position);
            control.push(last.position);
        }
        control
    }

    /// Emits the voxels between two consecutive spline samples, interpolating
    /// `(x, y)` at every whole layer the segment crosses.
    fn emit_between(
        &self,
        a: Vec3,
        b: Vec3,
        seen: &mut HashSet<(i32, i32, u32)>,
        voxels: &mut Vec<CurveVoxel>,
    ) {
        if !a.is_finite() || !b.is_finite() {
            return;
        }
        let lo = a.z.round().min(b.z.round()).max(0.0);
        let hi = a.z.round().max(b.z.round()).min((WORLD_LAYERS - 1) as f32);
        if lo > hi {
            return;
        }
        let dz = b.z - a.z;
        for layer in lo as i32..=hi as i32 {
            let t = if dz.abs() > f32::EPSILON {
                (layer as f32 - a.z) / dz
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let point = a.lerp(b, t);
            self.emit_voxel(point, seen, voxels);
        }
    }

    /// Snaps a world position to the nearest whole voxel and records it if it is
    /// new and its material is opaque.
    fn emit_voxel(
        &self,
        point: Vec3,
        seen: &mut HashSet<(i32, i32, u32)>,
        voxels: &mut Vec<CurveVoxel>,
    ) {
        if !point.is_finite() {
            return;
        }
        let x = point.x.round() as i32;
        let y = point.y.round() as i32;
        let layer = point.z.round().clamp(0.0, (WORLD_LAYERS - 1) as f32) as u32;

        if !seen.insert((x, y, layer)) {
            return;
        }

        let material =
            self.nearest_material(Vec3::new(x as f32 + 0.5, y as f32 + 0.5, layer as f32));
        if material == Material::Air || material.is_transparent() {
            return;
        }
        voxels.push(CurveVoxel {
            x,
            y,
            layer,
            material,
        });
    }

    /// Material of the control point nearest to a snapped voxel centre.
    fn nearest_material(&self, centre: Vec3) -> Material {
        let mut best = self.points[0].material;
        let mut best_distance = f32::INFINITY;
        for point in &self.points {
            let distance = (point.position - centre).length_squared();
            if distance < best_distance {
                best_distance = distance;
                best = point.material;
            }
        }
        best
    }
}

/// Number of cubic segments for `control_len` control positions.
fn segment_count(control_len: usize) -> Option<usize> {
    control_len.checked_sub(3).filter(|&n| n > 0)
}

/// Uniform cubic B-spline point for one segment of four control positions.
fn bspline_point(control: &[Vec3], segment: usize, t: f32) -> Vec3 {
    let p0 = control[segment];
    let p1 = control[segment + 1];
    let p2 = control[segment + 2];
    let p3 = control[segment + 3];

    let t2 = t * t;
    let t3 = t2 * t;
    let b0 = (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0;
    let b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    let b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    let b3 = t3 / 6.0;

    p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3
}

/// The set of curves plus a cache of their rasterised voxels.
#[derive(Clone, Debug, Default)]
pub struct CurveWorld {
    curves: Vec<Curve>,
    voxels: Vec<CurveVoxel>,
    dirty: bool,
    revision: u64,
}

impl CurveWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a curve and returns its index.
    pub fn add(&mut self, curve: Curve) -> usize {
        self.curves.push(curve);
        self.mark_dirty();
        self.curves.len() - 1
    }

    pub fn curves(&self) -> &[Curve] {
        &self.curves
    }

    /// Mutable access to a curve. Marks the voxel cache dirty.
    pub fn curve_mut(&mut self, index: usize) -> Option<&mut Curve> {
        self.mark_dirty();
        self.curves.get_mut(index)
    }

    /// Sets a control point position of curve `curve`. Marks the cache dirty.
    pub fn set_position(&mut self, curve: usize, point: usize, position: Vec3) -> bool {
        self.mark_dirty();
        self.curves
            .get_mut(curve)
            .is_some_and(|c| c.set_position(point, position))
    }

    /// Moves a control point of curve `curve`. Marks the cache dirty.
    pub fn translate_point(&mut self, curve: usize, point: usize, delta: Vec3) -> bool {
        self.mark_dirty();
        self.curves
            .get_mut(curve)
            .is_some_and(|c| c.translate_point(point, delta))
    }

    pub fn len(&self) -> usize {
        self.curves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.curves.is_empty()
    }

    /// Monotonic counter bumped on every mutation, so the renderer can skip
    /// re-uploading an unchanged voxel set.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Rebuilds the cached voxel list if any curve changed since the last call.
    pub fn refresh(&mut self) {
        if !self.dirty {
            return;
        }
        self.voxels.clear();
        for curve in &self.curves {
            self.voxels.extend(curve.rasterize());
        }
        self.dirty = false;
    }

    /// Rasterised voxels of every curve, rebuilding the cache if needed.
    pub fn voxels(&mut self) -> &[CurveVoxel] {
        self.refresh();
        &self.voxels
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
        self.revision = self.revision.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f32, y: f32, z: f32, material: Material) -> CurvePoint {
        CurvePoint::new(Vec3::new(x, y, z), material)
    }

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).abs().max_element() < 1e-4
    }

    #[test]
    fn empty_curve_has_no_voxels() {
        assert!(Curve::new(Vec::new()).rasterize().is_empty());
        assert_eq!(Curve::new(Vec::new()).segment_count(), 0);
    }

    #[test]
    fn single_point_curve_draws_one_voxel() {
        let voxels = Curve::new(vec![point(3.4, -2.6, 5.0, Material::Orb)]).rasterize();
        assert_eq!(voxels.len(), 1);
        assert_eq!(
            voxels[0],
            CurveVoxel {
                x: 3,
                y: -3,
                layer: 5,
                material: Material::Orb
            }
        );
    }

    #[test]
    fn curve_starts_and_ends_on_its_control_points() {
        let points = vec![
            point(0.0, 0.0, 10.0, Material::Orb),
            point(10.0, 4.0, 12.0, Material::Orb),
            point(20.0, -3.0, 14.0, Material::Orb),
            point(30.0, 2.0, 16.0, Material::Orb),
        ];
        let curve = Curve::new(points.clone());
        let segments = curve.segment_count();
        assert!(segments >= 1);
        assert!(close(
            curve.sample(0, 0.0).unwrap(),
            points.first().unwrap().position
        ));
        assert!(close(
            curve.sample(segments - 1, 1.0).unwrap(),
            points.last().unwrap().position
        ));
    }

    #[test]
    fn spline_is_continuous_across_segment_boundaries() {
        let curve = Curve::new(vec![
            point(0.0, 0.0, 0.0, Material::Orb),
            point(8.0, 3.0, 2.0, Material::Orb),
            point(16.0, -4.0, 4.0, Material::Orb),
            point(24.0, 1.0, 6.0, Material::Orb),
            point(32.0, 0.0, 8.0, Material::Orb),
        ]);
        for segment in 0..curve.segment_count() - 1 {
            let end = curve.sample(segment, 1.0).unwrap();
            let start = curve.sample(segment + 1, 0.0).unwrap();
            assert!(close(end, start), "segment {segment}: {end:?} vs {start:?}");
        }
    }

    #[test]
    fn voxels_are_snapped_unique_and_sorted() {
        let curve = Curve::new(vec![
            point(0.2, 0.7, 4.1, Material::Grass),
            point(6.6, 3.4, 6.3, Material::Grass),
            point(12.9, 8.8, 9.2, Material::Grass),
        ]);
        let voxels = curve.rasterize();
        assert!(!voxels.is_empty());

        let mut seen = HashSet::new();
        for voxel in &voxels {
            assert!(seen.insert((voxel.x, voxel.y, voxel.layer)));
            assert!(voxel.layer < WORLD_LAYERS);
        }
        let mut sorted = voxels.clone();
        sorted.sort_by_key(|v| (v.layer, v.x, v.y));
        assert_eq!(voxels, sorted);
    }

    #[test]
    fn transparent_and_air_materials_are_never_emitted() {
        let all_water = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Water),
            point(10.0, 0.0, 20.0, Material::Water),
            point(20.0, 0.0, 20.0, Material::Water),
        ]);
        assert!(all_water.rasterize().is_empty());

        let mixed = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Water),
        ]);
        let voxels = mixed.rasterize();
        assert!(!voxels.is_empty());
        assert!(voxels.iter().all(|v| v.material != Material::Water));
    }

    #[test]
    fn material_follows_the_nearest_control_point() {
        let curve = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Grass),
            point(40.0, 0.0, 20.0, Material::Stone),
        ]);
        let voxels = curve.rasterize();
        let left = voxels.iter().find(|v| v.x <= 10).expect("left voxels");
        let right = voxels.iter().find(|v| v.x >= 30).expect("right voxels");
        assert_eq!(left.material, Material::Grass);
        assert_eq!(right.material, Material::Stone);
    }

    #[test]
    fn steep_segments_fill_every_layer() {
        let curve = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(0.0, 0.0, 24.0, Material::Orb),
            point(0.0, 0.0, 30.0, Material::Orb),
        ]);
        let layers: HashSet<u32> = curve.rasterize().iter().map(|v| v.layer).collect();
        for layer in 20..=30 {
            assert!(layers.contains(&layer), "missing layer {layer}");
        }
    }

    #[test]
    fn non_finite_control_points_are_skipped() {
        let curve = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(f32::NAN, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]);
        // Must not panic and must not emit garbage coordinates.
        for voxel in curve.rasterize() {
            assert!(voxel.x > -(1 << 24) && voxel.x < (1 << 24));
            assert!(voxel.layer < WORLD_LAYERS);
        }
    }

    #[test]
    fn setting_positions_validates_input() {
        let mut curve = Curve::new(vec![point(0.0, 0.0, 20.0, Material::Orb)]);
        assert!(curve.set_position(0, Vec3::new(4.0, 5.0, 6.0)));
        assert_eq!(curve.points()[0].position, Vec3::new(4.0, 5.0, 6.0));
        assert!(!curve.set_position(0, Vec3::new(f32::NAN, 0.0, 0.0)));
        assert!(!curve.set_position(9, Vec3::ZERO));
        assert!(curve.translate_point(0, Vec3::new(1.0, 0.0, 0.0)));
        assert_eq!(curve.points()[0].position, Vec3::new(5.0, 5.0, 6.0));
    }

    #[test]
    fn curve_world_flattens_and_caches_until_mutated() {
        let mut world = CurveWorld::new();
        let a = world.add(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]));
        world.add(Curve::new(vec![
            point(0.0, 20.0, 22.0, Material::Grass),
            point(10.0, 20.0, 22.0, Material::Grass),
        ]));

        let first = world.voxels().to_vec();
        assert!(!first.is_empty());
        // Unchanged curves reuse the cached voxels.
        assert_eq!(world.voxels(), first.as_slice());

        // Moving a control point changes the rasterisation.
        assert!(world.set_position(a, 1, Vec3::new(10.0, 0.0, 40.0)));
        let second = world.voxels().to_vec();
        assert_ne!(first, second);
    }

    #[test]
    fn curve_mut_marks_the_cache_dirty() {
        let mut world = CurveWorld::new();
        let index = world.add(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]));
        let before = world.voxels().to_vec();
        if let Some(curve) = world.curve_mut(index) {
            curve.points_mut()[1].position.x = 30.0;
        }
        assert_ne!(world.voxels(), before.as_slice());
    }

    #[test]
    fn revision_only_changes_on_mutation() {
        let mut world = CurveWorld::new();
        assert_eq!(world.revision(), 0);
        let index = world.add(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]));
        assert_eq!(world.revision(), 1);

        let _ = world.voxels();
        let _ = world.voxels();
        assert_eq!(world.revision(), 1, "reading voxels must not bump revision");

        assert!(world.translate_point(index, 0, Vec3::new(1.0, 0.0, 0.0)));
        assert_eq!(world.revision(), 2);
    }
}
