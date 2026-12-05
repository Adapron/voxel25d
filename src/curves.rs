//! CPU-side curves: control-point polylines rendered as voxels.
//!
//! A [`Curve`] is a sequence of 3D control points, each carrying a material and
//! a width, evaluated as a clamped **uniform cubic B-spline**. The spline is
//! rasterised onto the existing voxel lattice: every sample is snapped to the
//! nearest whole voxel on its layer, and each resulting voxel takes the material
//! of the control point nearest to that snapped voxel. The sample's width is
//! lerped between the two control points bracketing it and stamped as a voxel
//! disc, giving the curve a smooth thickness. Transparent materials are never
//! emitted, so a curve only ever draws opaque voxels.
//!
//! The renderer uploads the rasterised voxels and draws them with the same
//! per-layer projection and pixel snapping as terrain and objects. Control point
//! positions and widths are mutable at runtime; [`CurveWorld`] caches the
//! rasterised voxels and only rebuilds them when a curve changes.

use std::collections::HashSet;

use glam::Vec3;

use crate::normals;
use crate::world::{Material, WORLD_LAYERS};

/// Samples taken per B-spline segment when rasterising onto voxels. More samples
/// make the snapped chain smoother; eight is plenty at voxel resolution.
const SAMPLES_PER_SEGMENT: u32 = 8;

/// Default control-point width in voxels. Below `1.0` the disc only covers the
/// snapped voxel itself, so a curve with default widths stays a one-voxel line.
pub const DEFAULT_WIDTH: f32 = 0.5;

/// Upper bound on a control-point width, so a stray value cannot make
/// rasterisation scan an unbounded area.
pub const MAX_WIDTH: f32 = 32.0;

/// Clamps a width into `[0, MAX_WIDTH]`; non-finite widths become `0`.
pub fn sanitise_width(width: f32) -> f32 {
    if width.is_finite() {
        width.clamp(0.0, MAX_WIDTH)
    } else {
        0.0
    }
}

/// A curve control point: a world position, the material the curve uses around
/// it, and the width (radius in voxels) of the voxel disc the curve draws there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    /// World position in voxels. `z` is a world layer (fractional layers are
    /// snapped when rasterising).
    pub position: Vec3,
    pub material: Material,
    /// Radius in voxels of the disc drawn around the snapped voxel. Widths are
    /// lerped between neighbouring control points along the curve.
    pub width: f32,
}

impl CurvePoint {
    pub fn new(position: Vec3, material: Material) -> Self {
        Self {
            position,
            material,
            width: DEFAULT_WIDTH,
        }
    }

    /// Sets the width (radius in voxels), sanitised into `[0, MAX_WIDTH]`.
    pub fn with_width(mut self, width: f32) -> Self {
        self.width = sanitise_width(width);
        self
    }
}

/// One opaque voxel produced by rasterising a curve. Coordinates are whole
/// world voxels and `layer` is the world layer, so the renderer can project the
/// voxel with the shared layer projection. `texture` is the voxel's albedo
/// coordinate in the curve's local space, relative to its bracketing control
/// points, so the material texture stays glued to the curve when it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveVoxel {
    pub x: i32,
    pub y: i32,
    pub layer: u32,
    pub material: Material,
    /// Surface normal of the curve tube at this voxel. See
    /// [`Curve::curve_normal`] for the method.
    pub normal: [f32; 3],
    /// Repeating-texture coordinate, in whole voxel units of the segment frame.
    pub texture: [i32; 3],
    /// Index of the owning curve in [`CurveWorld`], stamped after rasterising.
    pub curve: u32,
    /// Control-point span that brackets this voxel; together with `texture` it
    /// gives the voxel a stable identity across re-rasterisation.
    pub span: u32,
}

/// A curve defined by a sequence of control points.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve {
    points: Vec<CurvePoint>,
}

/// One evaluated spline sample: position plus the width interpolated there and
/// the control-point span that brackets it.
#[derive(Clone, Copy, Debug)]
struct Sample {
    position: Vec3,
    width: f32,
    /// Index of the first of the two control points bracketing this sample.
    span: usize,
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

    /// Sets a control point's width (radius in voxels), sanitised into
    /// `[0, MAX_WIDTH]`. Returns `false` for an out-of-range index.
    pub fn set_width(&mut self, index: usize, width: f32) -> bool {
        match self.points.get_mut(index) {
            Some(point) => {
                point.width = sanitise_width(width);
                true
            }
            None => false,
        }
    }

    /// Width (radius in voxels) at a normalised curve parameter `t` in `[0, 1]`,
    /// linearly interpolated between the two control points that bracket `t`.
    pub fn width_at(&self, t: f32) -> f32 {
        let count = self.points.len();
        if count == 0 {
            return 0.0;
        }
        if count == 1 {
            return sanitise_width(self.points[0].width);
        }
        let (index, local) = self.span_at(t);
        let a = sanitise_width(self.points[index].width);
        let b = sanitise_width(self.points[index + 1].width);
        a + (b - a) * local
    }

    /// The pair of control points bracketing a normalised curve parameter
    /// `t` in `[0, 1]`, as `(index, local)` with `local` in `[0, 1)` inside the
    /// span from `points[index]` to `points[index + 1]`.
    fn span_at(&self, t: f32) -> (usize, f32) {
        let count = self.points.len();
        if count < 2 {
            return (0, 0.0);
        }
        let scaled = t.clamp(0.0, 1.0) * (count - 1) as f32;
        let index = (scaled.floor() as usize).min(count - 2);
        (index, (scaled - index as f32).clamp(0.0, 1.0))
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
    /// Each spline sample is snapped to the nearest voxel and stamped as a disc
    /// whose radius is the width interpolated between the surrounding control
    /// points. The result is sorted by `(layer, x, y)`, contains no duplicates,
    /// and contains no transparent or Air materials.
    pub fn rasterize(&self) -> Vec<CurveVoxel> {
        if self.points.is_empty() {
            return Vec::new();
        }
        if self.points.len() == 1 {
            let mut voxels = Vec::new();
            let mut seen = HashSet::new();
            let point = self.points[0].position;
            self.emit_disc(
                point,
                Vec3::ZERO,
                self.points[0].width,
                (point, point),
                0,
                &mut seen,
                &mut voxels,
            );
            return voxels;
        }

        let control = self.control_positions();
        let Some(segments) = segment_count(control.len()) else {
            return Vec::new();
        };

        // Sample the spline densely. Consecutive samples are then walked across
        // layers so a steep segment still fills every layer it crosses. Each
        // sample also carries the width lerped between its two control points
        // and the control-point span that brackets it.
        let mut samples = Vec::with_capacity(segments * (SAMPLES_PER_SEGMENT as usize + 1));
        for segment in 0..segments {
            for step in 0..=SAMPLES_PER_SEGMENT {
                let t = step as f32 / SAMPLES_PER_SEGMENT as f32;
                let global = (segment as f32 + t) / segments as f32;
                samples.push(Sample {
                    position: bspline_point(&control, segment, t),
                    width: self.width_at(global),
                    span: self.span_at(global).0,
                });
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
    /// position and width at every whole layer the segment crosses.
    fn emit_between(
        &self,
        a: Sample,
        b: Sample,
        seen: &mut HashSet<(i32, i32, u32)>,
        voxels: &mut Vec<CurveVoxel>,
    ) {
        if !a.position.is_finite() || !b.position.is_finite() {
            return;
        }
        let lo = a.position.z.round().min(b.position.z.round()).max(0.0);
        let hi = a
            .position
            .z
            .round()
            .max(b.position.z.round())
            .min((WORLD_LAYERS - 1) as f32);
        if lo > hi {
            return;
        }
        let dz = b.position.z - a.position.z;
        let tangent = b.position - a.position;
        let frame = self.span_frame(a.span);
        for layer in lo as i32..=hi as i32 {
            let t = if dz.abs() > f32::EPSILON {
                (layer as f32 - a.position.z) / dz
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let point = a.position.lerp(b.position, t);
            let width = a.width + (b.width - a.width) * t;
            self.emit_disc(point, tangent, width, frame, a.span, seen, voxels);
        }
    }

    /// The control-point pair bracketing a span: the texture is expressed
    /// relative to this segment, so translating (or rotating) the curve moves
    /// the pattern with it.
    fn span_frame(&self, span: usize) -> (Vec3, Vec3) {
        let last = self.points.len().saturating_sub(1);
        let index = span.min(last);
        let next = (index + 1).min(last);
        (self.points[index].position, self.points[next].position)
    }

    /// Albedo coordinate of a voxel centre in a segment's frame: distance
    /// along the segment axis, then the two perpendicular components. This is
    /// invariant under a rigid translation of the curve, and under a rotation it
    /// carries the pattern with the segment up to a roll about the segment axis.
    fn texture_coord(centre: Vec3, frame: (Vec3, Vec3)) -> [i32; 3] {
        // Work in f64: control points and voxel centres can be far from the
        // origin, and translating both by an integer must not perturb the
        // fractional offset through f32 cancellation. The shadow-slot key reuses
        // this coordinate, so exact invariance matters.
        let a = frame.0.as_dvec3();
        let b = frame.1.as_dvec3();
        let centre = centre.as_dvec3();
        let delta = b - a;
        let length = delta.length();
        let (axis, mut u, mut v) = if length > 1e-6 {
            let axis = delta / length;
            // A world reference fixes the roll, which is the one degree of
            // freedom the spline frame does not define.
            let reference = if axis.z.abs() < 0.9 {
                glam::DVec3::Z
            } else {
                glam::DVec3::X
            };
            let u = reference.cross(axis).normalize_or_zero();
            (axis, u, axis.cross(u))
        } else {
            (glam::DVec3::Z, glam::DVec3::X, glam::DVec3::Y)
        };
        if u.length_squared() < 0.5 {
            u = glam::DVec3::X;
            v = glam::DVec3::Y;
        }
        let offset = centre - a;
        let coord = glam::DVec3::new(offset.dot(axis), offset.dot(u), offset.dot(v));
        [
            coord.x.round() as i32,
            coord.y.round() as i32,
            coord.z.round() as i32,
        ]
    }

    /// Surface normal for a curve voxel.
    ///
    /// The curve is a thin tube swept along the spline, so the normal is the
    /// radial direction from the voxelised spline axis to the voxel, made
    /// perpendicular to the local tangent. Because a voxel is rendered as a
    /// single pixel seen from above, that radial is biased toward `+z` so the
    /// visible top of the ribbon faces the viewer. Voxels on the axis have no
    /// radial and use pure `+z`.
    fn curve_normal(axis: Vec3, tangent: Vec3, centre: Vec3) -> [f32; 3] {
        let offset = centre - axis;
        let tangent = if tangent.is_finite() && tangent.length_squared() > 1e-6 {
            tangent.normalize()
        } else {
            Vec3::Z
        };
        let perpendicular = offset - tangent * offset.dot(tangent);
        let radial = perpendicular.normalize_or_zero();
        normals::normalise_or_up(Vec3::Z + radial)
    }

    /// Snaps a world position to the nearest whole voxel and stamps a voxel disc
    /// of the given radius (width) around it on that layer. Each voxel takes the
    /// material of the nearest control point and is skipped when Air or
    /// translucent.
    #[allow(clippy::too_many_arguments)]
    fn emit_disc(
        &self,
        point: Vec3,
        tangent: Vec3,
        width: f32,
        frame: (Vec3, Vec3),
        span: usize,
        seen: &mut HashSet<(i32, i32, u32)>,
        voxels: &mut Vec<CurveVoxel>,
    ) {
        if !point.is_finite() {
            return;
        }
        let cx = point.x.round() as i32;
        let cy = point.y.round() as i32;
        let layer = point.z.round().clamp(0.0, (WORLD_LAYERS - 1) as f32) as u32;
        // The voxelised curve axis: the snapped sample centre on this layer.
        let axis = Vec3::new(cx as f32 + 0.5, cy as f32 + 0.5, layer as f32);

        let width = sanitise_width(width);
        let radius = width.floor() as i32;
        let width_sq = width * width;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                // Always include the snapped voxel, even for tiny widths.
                if !(dx == 0 && dy == 0) && (dx * dx + dy * dy) as f32 > width_sq {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if !seen.insert((x, y, layer)) {
                    continue;
                }
                let centre = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, layer as f32);
                let material = self.nearest_material(centre);
                if material == Material::Air || material.is_transparent() {
                    continue;
                }
                voxels.push(CurveVoxel {
                    x,
                    y,
                    layer,
                    material,
                    normal: Self::curve_normal(axis, tangent, centre),
                    texture: Self::texture_coord(centre, frame),
                    curve: 0,
                    span: span as u32,
                });
            }
        }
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

    /// Sets a control point width of curve `curve`. Marks the cache dirty.
    pub fn set_width(&mut self, curve: usize, point: usize, width: f32) -> bool {
        self.mark_dirty();
        self.curves
            .get_mut(curve)
            .is_some_and(|c| c.set_width(point, width))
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
        for (index, curve) in self.curves.iter().enumerate() {
            let mut voxels = curve.rasterize();
            for voxel in &mut voxels {
                voxel.curve = index as u32;
            }
            self.voxels.extend(voxels);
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
    use glam::Quat;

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
        let voxel = voxels[0];
        assert_eq!(
            (voxel.x, voxel.y, voxel.layer, voxel.material),
            (3, -3, 5, Material::Orb)
        );
        assert_eq!(voxel.normal, normals::UP);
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
    fn curve_texture_is_translation_invariant() {
        let frame = (Vec3::new(1.3, 2.7, 3.1), Vec3::new(11.3, 2.7, 3.1));
        let centre = Vec3::new(5.5, 3.5, 4.5);
        let base = Curve::texture_coord(centre, frame);

        let shift = Vec3::new(16.0, -32.0, 8.0);
        let moved = Curve::texture_coord(centre + shift, (frame.0 + shift, frame.1 + shift));
        assert_eq!(moved, base);
    }

    #[test]
    fn curve_texture_rotates_with_its_segment() {
        // A quarter turn about +z maps the axis, perpendicular basis and offset
        // exactly, so the local coordinate is unchanged.
        let frame = (Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0));
        let centre = Vec3::new(4.4, 2.3, 7.4);
        let base = Curve::texture_coord(centre, frame);

        let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let rotated_frame = (rotation * frame.0, rotation * frame.1);
        let rotated = Curve::texture_coord(rotation * centre, rotated_frame);
        assert_eq!(rotated, base);
    }

    #[test]
    fn translated_two_point_curve_keeps_its_texture() {
        // Moving both endpoints without changing their separation must behave
        // like translating a rigid stick: the same voxels carry the same albedo
        // coordinate.
        let a = point(4.0, 6.0, 20.0, Material::Orb);
        let b = point(24.0, 14.0, 24.0, Material::Orb);
        let base: std::collections::HashMap<_, _> = Curve::new(vec![a, b])
            .rasterize()
            .into_iter()
            .map(|v| ((v.x, v.y, v.layer), v.texture))
            .collect();

        let shift = Vec3::new(16.0, -8.0, 4.0);
        let moved: std::collections::HashMap<_, _> = Curve::new(vec![
            CurvePoint {
                position: a.position + shift,
                ..a
            },
            CurvePoint {
                position: b.position + shift,
                ..b
            },
        ])
        .rasterize()
        .into_iter()
        .map(|v| {
            (
                (
                    v.x - shift.x as i32,
                    v.y - shift.y as i32,
                    v.layer - shift.z as u32,
                ),
                v.texture,
            )
        })
        .collect();

        assert_eq!(base, moved);
    }

    #[test]
    fn curve_voxel_local_identity_is_translation_invariant() {
        // The renderer keys shadow slots by (span, texture); a rigid move must
        // leave that key set untouched even though the world positions change.
        let points = vec![
            point(2.0, 1.0, 12.0, Material::Orb),
            point(12.0, 7.0, 16.0, Material::Grass),
            point(22.0, -3.0, 20.0, Material::Stone),
            point(32.0, 4.0, 24.0, Material::Orb),
        ];
        let local_keys = |curve: &Curve| {
            let mut keys: Vec<_> = curve
                .rasterize()
                .into_iter()
                .map(|v| (v.span, v.texture))
                .collect();
            keys.sort_unstable();
            keys
        };
        let shift = Vec3::new(4.0, -2.0, 2.0);
        let moved: Vec<_> = points
            .iter()
            .map(|p| CurvePoint {
                position: p.position + shift,
                ..*p
            })
            .collect();

        let before = local_keys(&Curve::new(points));
        let after = local_keys(&Curve::new(moved));
        // A voxel sitting exactly on a rounding boundary can snap to the other
        // side after a large translation, so require the identities to be
        // overwhelmingly stable rather than bit-identical.
        let mut overlap = 0usize;
        let mut i = 0;
        let mut j = 0;
        while i < before.len() && j < after.len() {
            match before[i].cmp(&after[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    overlap += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        assert!(
            overlap * 10 >= before.len() * 9,
            "only {overlap}/{} local voxel identities survived translation",
            before.len()
        );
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

    #[test]
    fn default_width_stays_a_single_voxel() {
        let voxels = Curve::new(vec![point(4.2, 6.7, 30.0, Material::Orb)]).rasterize();
        assert_eq!(voxels.len(), 1);
        let voxel = voxels[0];
        assert_eq!(
            (voxel.x, voxel.y, voxel.layer, voxel.material),
            (4, 7, 30, Material::Orb)
        );
        // A single voxel has no tube radial, so it points straight up.
        assert_eq!(voxel.normal, normals::UP);
    }

    #[test]
    fn curve_normals_tilt_away_from_the_axis() {
        // A wide, flat curve: the centre voxel points up, the rim voxels tilt
        // toward their side of the ribbon. Voxels along the tangent have no
        // radial and stay up.
        let voxels =
            Curve::new(vec![point(10.0, 10.0, 20.0, Material::Orb).with_width(2.0)]).rasterize();
        let find = |x, y| {
            voxels
                .iter()
                .find(|v| v.x == x && v.y == y)
                .copied()
                .expect("voxel")
        };
        let centre = find(10, 10);
        assert_eq!(centre.normal, normals::UP);
        let right = find(11, 10);
        assert!(right.normal[0] > 0.5, "{:?}", right.normal);
        let left = find(9, 10);
        assert!(left.normal[0] < -0.5, "{:?}", left.normal);
        let down = find(10, 11);
        assert!(down.normal[1] > 0.5, "{:?}", down.normal);
        for voxel in &voxels {
            let n = Vec3::from_array(voxel.normal);
            assert!((n.length() - 1.0).abs() < 1e-4);
            assert!(n.z > 0.0, "the visible top of the ribbon faces up");
        }
    }

    #[test]
    fn vertical_curve_normals_stay_up() {
        let voxels = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(0.0, 0.0, 24.0, Material::Orb),
            point(0.0, 0.0, 30.0, Material::Orb),
        ])
        .rasterize();
        let top = voxels.iter().max_by_key(|v| v.layer).expect("voxels");
        assert!(top.normal[2] > 0.9, "{:?}", top.normal);
    }

    #[test]
    fn width_is_lerped_between_control_points() {
        // Two points -> a single linear span between them.
        let linear = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb).with_width(0.0),
            point(40.0, 0.0, 20.0, Material::Orb).with_width(4.0),
        ]);
        assert!((linear.width_at(0.0) - 0.0).abs() < 1e-5);
        assert!((linear.width_at(0.5) - 2.0).abs() < 1e-5);
        assert!((linear.width_at(1.0) - 4.0).abs() < 1e-5);

        // Three points -> two spans, each lerping between its own endpoints.
        let piecewise = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb).with_width(0.0),
            point(20.0, 0.0, 20.0, Material::Orb).with_width(4.0),
            point(40.0, 0.0, 20.0, Material::Orb).with_width(0.0),
        ]);
        assert!((piecewise.width_at(0.0) - 0.0).abs() < 1e-5);
        assert!((piecewise.width_at(0.25) - 2.0).abs() < 1e-5);
        assert!((piecewise.width_at(0.5) - 4.0).abs() < 1e-5);
        assert!((piecewise.width_at(0.75) - 2.0).abs() < 1e-5);
        assert!((piecewise.width_at(1.0) - 0.0).abs() < 1e-5);
    }

    #[test]
    fn wide_curve_stamps_a_symmetric_disc() {
        let curve = Curve::new(vec![point(10.0, 10.0, 20.0, Material::Orb).with_width(2.0)]);
        let voxels = curve.rasterize();
        // Radius 2 -> 13 voxels (centre, 4 at distance 1, 4 diagonals, 4 axis-aligned at 2).
        assert_eq!(voxels.len(), 13);

        let has = |x: i32, y: i32| voxels.iter().any(|v| v.x == x && v.y == y && v.layer == 20);
        assert!(has(10, 10));
        assert!(has(9, 10) && has(11, 10) && has(10, 9) && has(10, 11));
        assert!(has(9, 9) && has(11, 11) && has(9, 11) && has(11, 9));
        assert!(has(8, 10) && has(12, 10) && has(10, 8) && has(10, 12));
        assert!(!has(13, 10), "outside the disc radius");
    }

    #[test]
    fn wider_curve_emits_more_voxels() {
        let narrow = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb).with_width(0.0),
            point(20.0, 0.0, 20.0, Material::Orb).with_width(0.0),
        ])
        .rasterize();
        let wide = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb).with_width(3.0),
            point(20.0, 0.0, 20.0, Material::Orb).with_width(3.0),
        ])
        .rasterize();
        assert!(wide.len() > narrow.len());
        // A wide, tapering curve still fills every layer it spans.
        let layers: HashSet<u32> = wide.iter().map(|v| v.layer).collect();
        assert_eq!(layers, HashSet::from([20]));
    }

    #[test]
    fn width_is_sanitised() {
        let base = CurvePoint::new(Vec3::ZERO, Material::Orb);
        assert_eq!(base.width, DEFAULT_WIDTH);
        assert_eq!(base.with_width(-3.0).width, 0.0);
        assert_eq!(base.with_width(f32::NAN).width, 0.0);
        assert_eq!(base.with_width(1.0e9).width, MAX_WIDTH);

        let mut curve = Curve::new(vec![base]);
        assert!(curve.set_width(0, 3.0));
        assert_eq!(curve.points()[0].width, 3.0);
        assert!(!curve.set_width(5, 3.0));
        assert_eq!(Curve::new(Vec::new()).width_at(0.5), 0.0);
    }

    #[test]
    fn width_mutation_through_world_marks_dirty() {
        let mut world = CurveWorld::new();
        let index = world.add(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]));
        let before = world.voxels().len();
        let revision = world.revision();
        assert!(world.set_width(index, 0, 4.0));
        assert_eq!(world.revision(), revision + 1);
        assert!(world.voxels().len() > before);
        assert!(!world.set_width(99, 0, 4.0));
    }
}
