//! CPU-side spline curves: control-point polylines drawn as voxels.
//!
//! A [`Curve`] is a sequence of 3D control points, each carrying a material and
//! a width, evaluated as a clamped **uniform cubic B-spline**. The CPU owns only
//! these control points; the GPU rasterises the spline onto the voxel lattice
//! (`src/shaders/curves_raster.wgsl`), so no individual layer or voxel ever
//! reaches the CPU.
//!
//! A [`CurveTree`] arranges curves into a parent/child hierarchy. Each node's
//! control points live in an [`Attachment`] frame on its parent's spline, so a
//! moved or reshaped parent carries its whole subtree. Root nodes have no parent
//! and behave exactly like independent curves.
//!
//! [`CurveTree::refresh`] resolves every node into world-space control points
//! (parents before children) and exposes a [`CurveGeometry`]: the flattened
//! per-node control-point slices, their sample offsets, a conservative voxel
//! budget and the world-space hull the rasteriser can touch. Moving a control
//! point therefore only uploads control points; the GPU rebuilds the voxels.

use glam::Vec3;

use crate::world::{Material, WORLD_LAYERS};

/// Samples taken per B-spline segment by the GPU rasteriser. More samples make
/// the snapped chain smoother; eight is plenty at voxel resolution. Mirrors
/// `SAMPLES_PER_SEGMENT` in `src/shaders/curves_raster.wgsl`.
pub const SAMPLES_PER_SEGMENT: u32 = 8;

/// Default control-point width in voxels. Below `1.0` the disc only covers the
/// snapped voxel itself, so a curve with default widths stays a one-voxel line.
pub const DEFAULT_WIDTH: f32 = 0.5;

/// Upper bound on a control-point width, so a stray value cannot make
/// rasterisation scan an unbounded area.
pub const MAX_WIDTH: f32 = 32.0;

/// Pixel-art leaf card size in whole voxels. Mirrors `LEAF_WIDTH` and
/// `LEAF_HEIGHT` in `leaves.wgsl`; bit 0 of a leaf's variant transposes them.
pub const LEAF_CARD_WIDTH: u32 = 3;
pub const LEAF_CARD_HEIGHT: u32 = 5;

/// Leaf cards generated per voxel of control-polygon length. Each card covers
/// `LEAF_CARD_WIDTH * LEAF_CARD_HEIGHT` voxels, so this is about one seventh of
/// the old one-voxel-leaf count and roughly twice its total green area.
pub const LEAVES_PER_VOXEL: f32 = 5.25 / (LEAF_CARD_WIDTH * LEAF_CARD_HEIGHT) as f32;

/// Hard cap on the leaves generated for one spline node, so a pathological
/// control polygon cannot explode the leaf budget.
pub const MAX_LEAVES_PER_NODE: u32 = 512;

/// Largest accepted leaf-density multiplier. `0` disables leaf generation.
pub const MAX_LEAF_DENSITY: f32 = 8.0;

/// Clamps a leaf-density multiplier into `[0, MAX_LEAF_DENSITY]`; non-finite
/// values fall back to the neutral `1.0`.
pub fn sanitise_leaf_density(density: f32) -> f32 {
    if density.is_finite() {
        density.clamp(0.0, MAX_LEAF_DENSITY)
    } else {
        1.0
    }
}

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

    /// Mutable control points. Callers must refresh the owning [`CurveTree`]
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

    /// Evaluates the spline at a normalised parameter `t` in `[0, 1]`.
    ///
    /// Unlike [`Curve::sample`], which takes a segment index, this spans the
    /// whole curve. `t == 0` is the first control point and `t == 1` the last.
    pub fn evaluate(&self, t: f32) -> Option<Vec3> {
        let control = self.control_positions();
        let segments = segment_count(control.len())?;
        let scaled = sanitise_parameter(t) * segments as f32;
        let segment = (scaled.floor() as usize).min(segments - 1);
        let local = (scaled - segment as f32).clamp(0.0, 1.0);
        Some(bspline_point(&control, segment, local))
    }

    /// Normalised tangent of the spline at a normalised parameter `t`.
    ///
    /// The clamped cubic B-spline has a zero derivative at its exact endpoints,
    /// so degenerate derivatives fall back to the segment chord. Returns `None`
    /// only for an empty curve.
    pub fn tangent(&self, t: f32) -> Option<Vec3> {
        let control = self.control_positions();
        let segments = segment_count(control.len())?;
        let scaled = sanitise_parameter(t) * segments as f32;
        let segment = (scaled.floor() as usize).min(segments - 1);
        let local = (scaled - segment as f32).clamp(0.0, 1.0);
        let derivative = bspline_derivative(&control, segment, local);
        if derivative.length_squared() > 1e-8 {
            return Some(derivative.normalize());
        }
        let chord = control[segment + 3] - control[segment];
        (chord.length_squared() > 1e-8).then(|| chord.normalize())
    }

    /// Length of the control polygon in world voxels.
    ///
    /// This is the cheap CPU-side length estimate used to size the leaf
    /// budget; the GPU still evaluates the actual spline. Non-finite points
    /// contribute no length.
    pub fn polyline_length(&self) -> f32 {
        let mut length = 0.0;
        for pair in self.points.windows(2) {
            let delta = pair[1].position - pair[0].position;
            if delta.is_finite() {
                length += delta.length();
            }
        }
        if length.is_finite() { length } else { 0.0 }
    }

    /// Leaves the GPU should generate for this spline at the baseline density.
    /// Roots get a sparser budget because their upper stem is the only part
    /// the crown exposes.
    pub fn leaf_count(&self, is_root: bool) -> u32 {
        self.leaf_count_with_density(is_root, 1.0)
    }

    /// Leaves the GPU should generate for this spline, scaled by a density
    /// multiplier. `0` disables leaves for the spline.
    pub fn leaf_count_with_density(&self, is_root: bool, density_scale: f32) -> u32 {
        let length = self.polyline_length();
        let density_scale = sanitise_leaf_density(density_scale);
        if length <= 0.0 || density_scale <= 0.0 {
            return 0;
        }
        let density = if is_root {
            LEAVES_PER_VOXEL * 0.5
        } else {
            LEAVES_PER_VOXEL
        } * density_scale;
        (length * density)
            .ceil()
            .clamp(1.0, MAX_LEAVES_PER_NODE as f32) as u32
    }

    /// Re-expresses the curve in another frame. Positions are mapped through
    /// [`CurveFrame`]; materials and widths are unchanged.
    pub fn transformed(&self, frame: &CurveFrame) -> Curve {
        Curve::new(
            self.points
                .iter()
                .map(|point| CurvePoint {
                    position: frame.to_world(point.position),
                    material: point.material,
                    width: point.width,
                })
                .collect(),
        )
    }

    /// Number of spline samples the GPU evaluates for this curve.
    ///
    /// One GPU invocation per sample; each invocation walks the interval to the
    /// next sample (the final one repeats itself) exactly like the CPU
    /// rasteriser used to.
    pub fn sample_count(&self) -> u32 {
        match self.points.len() {
            0 => 0,
            1 => 1,
            count => (count as u64 + 1)
                .saturating_mul(SAMPLES_PER_SEGMENT as u64 + 1)
                .min(u32::MAX as u64) as u32,
        }
    }

    /// Conservative upper bound on the voxels rasterising this curve can emit.
    ///
    /// Sizes the GPU voxel buffer without the CPU ever touching a voxel: every
    /// sample pair stamps at most one full width-max disc per layer it crosses.
    pub fn voxel_bound(&self) -> u32 {
        if self.points.is_empty() {
            return 0;
        }
        if self.points.len() == 1 {
            return disc_area(self.points[0].width);
        }
        let control = self.control_positions();
        let Some(segments) = segment_count(control.len()) else {
            return 0;
        };
        let steps = SAMPLES_PER_SEGMENT;
        let mut total = 0u64;
        let mut previous: Option<(Vec3, f32)> = None;
        for segment in 0..segments {
            for step in 0..=steps {
                let t = step as f32 / steps as f32;
                let global = (segment as f32 + t) / segments as f32;
                let sample = (bspline_point(&control, segment, t), self.width_at(global));
                if let Some((position, width)) = previous {
                    total = total.saturating_add(
                        u64::from(layer_span(position, sample.0))
                            * u64::from(disc_area(width.max(sample.1))),
                    );
                }
                previous = Some(sample);
            }
        }
        if let Some((_, width)) = previous {
            total = total.saturating_add(u64::from(disc_area(width)));
        }
        total.min(u32::MAX as u64) as u32
    }

    /// World-space hull the rasteriser can touch, as
    /// `[min_x, min_y, max_x + 1, max_y + 1]`, or `None` for an empty curve.
    ///
    /// B-spline samples stay inside the control-point hull, so padding the
    /// control points by their widths bounds every snapped disc.
    pub fn voxel_bounds(&self) -> Option<[i32; 4]> {
        let mut bounds: Option<[i32; 4]> = None;
        for point in &self.points {
            if !point.position.is_finite() {
                continue;
            }
            let pad = sanitise_width(point.width).ceil() + 1.0;
            let lo_x = (point.position.x - pad).floor() as i32;
            let lo_y = (point.position.y - pad).floor() as i32;
            let hi_x = (point.position.x + pad).ceil() as i32 + 1;
            let hi_y = (point.position.y + pad).ceil() as i32 + 1;
            bounds = Some(match bounds {
                None => [lo_x, lo_y, hi_x, hi_y],
                Some(b) => [
                    b[0].min(lo_x),
                    b[1].min(lo_y),
                    b[2].max(hi_x),
                    b[3].max(hi_y),
                ],
            });
        }
        bounds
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
}

/// Number of cubic segments for `control_len` control positions.
fn segment_count(control_len: usize) -> Option<usize> {
    control_len.checked_sub(3).filter(|&n| n > 0)
}

/// Voxels covered by a disc of the given radius, `(2r + 1)^2` clamped to `u32`.
fn disc_area(width: f32) -> u32 {
    let radius = sanitise_width(width).floor() as u64;
    let side = radius.saturating_mul(2).saturating_add(1);
    side.saturating_mul(side).min(u32::MAX as u64) as u32
}

/// Whole layers the interval between two spline samples can stamp.
fn layer_span(a: Vec3, b: Vec3) -> u32 {
    if !a.is_finite() || !b.is_finite() {
        return 0;
    }
    let lo = a.z.round().min(b.z.round()).max(0.0);
    let hi = a.z.round().max(b.z.round()).min((WORLD_LAYERS - 1) as f32);
    if lo > hi { 0 } else { (hi - lo) as u32 + 1 }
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

/// Derivative of the uniform cubic B-spline with respect to its local `t`.
fn bspline_derivative(control: &[Vec3], segment: usize, t: f32) -> Vec3 {
    let p0 = control[segment];
    let p1 = control[segment + 1];
    let p2 = control[segment + 2];
    let p3 = control[segment + 3];

    let t2 = t * t;
    let d0 = -(1.0 - t) * (1.0 - t) / 2.0;
    let d1 = 1.5 * t2 - 2.0 * t;
    let d2 = -1.5 * t2 + t + 0.5;
    let d3 = 0.5 * t2;

    p0 * d0 + p1 * d1 + p2 * d2 + p3 * d3
}

/// Clamps a normalised spline parameter into `[0, 1]`; non-finite becomes `0`.
fn sanitise_parameter(t: f32) -> f32 {
    if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Sanitises a roll angle: non-finite becomes `0`.
fn sanitise_roll(roll: f32) -> f32 {
    if roll.is_finite() { roll } else { 0.0 }
}

/// Identifier of a spline node in a [`CurveTree`].
///
/// Nodes are created in order and [`CurveTree::add_child`] only attaches to an
/// existing node, so a child always has a larger index than its parent. Every
/// tree walk that needs parents before children can therefore iterate node
/// indices in ascending order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CurveNodeId(usize);

impl CurveNodeId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Where and how a child spline attaches to its parent spline.
///
/// The attachment frame sits at parameter [`Attachment::t`] on the parent,
/// with its local `+z` along the parent's tangent. The child's control points
/// are expressed in that frame, so moving or deforming the parent moves and
/// rotates the child with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attachment {
    /// Normalised position along the parent spline, clamped into `[0, 1]`.
    pub t: f32,
    /// Roll around the parent tangent, in radians.
    pub roll: f32,
}

impl Attachment {
    /// Attaches at parameter `t` with no roll.
    pub fn at(t: f32) -> Self {
        Self {
            t: sanitise_parameter(t),
            roll: 0.0,
        }
    }

    /// Sets the roll around the parent tangent, in radians.
    pub fn with_roll(mut self, roll: f32) -> Self {
        self.roll = sanitise_roll(roll);
        self
    }
}

/// A rigid coordinate frame anchored on a spline.
///
/// `origin` is the sample position and `z` the unit tangent, with `x` and `y`
/// completing a right-handed basis fixed by a world reference. This is the
/// frame a child spline's local control points live in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveFrame {
    pub origin: Vec3,
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
}

impl CurveFrame {
    /// The world frame: origin at zero, axes aligned with the world axes.
    pub const IDENTITY: CurveFrame = CurveFrame {
        origin: Vec3::ZERO,
        x: Vec3::X,
        y: Vec3::Y,
        z: Vec3::Z,
    };

    /// Builds the attachment frame at parameter `t` on `curve`.
    ///
    /// Returns `None` for an empty curve. The zero tangent at a clamped
    /// B-spline endpoint falls back to `+z`, matching a straight stem.
    pub fn from_curve(curve: &Curve, t: f32, roll: f32) -> Option<Self> {
        let origin = curve.evaluate(t)?;
        let tangent = curve.tangent(t).unwrap_or(Vec3::Z);
        Some(Self::from_origin_tangent(origin, tangent, roll))
    }

    /// Builds a frame from an origin and a tangent direction.
    pub fn from_origin_tangent(origin: Vec3, tangent: Vec3, roll: f32) -> Self {
        let z = if tangent.is_finite() && tangent.length_squared() > 1e-8 {
            tangent.normalize()
        } else {
            Vec3::Z
        };
        // A fixed reference axis keeps the roll reproducible. When the tangent
        // is parallel to it, use the next axis instead.
        let reference = if z.dot(Vec3::X).abs() < 0.95 {
            Vec3::X
        } else {
            Vec3::Z
        };
        let mut x = reference.cross(z).normalize_or_zero();
        if x.length_squared() < 0.5 {
            x = Vec3::Y.cross(z).normalize_or_zero();
        }
        let mut y = z.cross(x);
        let roll = sanitise_roll(roll);
        if roll != 0.0 {
            let (s, c) = roll.sin_cos();
            let rotated = x * c + y * s;
            y = y * c - x * s;
            x = rotated;
        }
        Self { origin, x, y, z }
    }

    /// Maps a local point into world space.
    pub fn to_world(self, local: Vec3) -> Vec3 {
        self.origin + self.to_world_direction(local)
    }

    /// Maps a local direction into world space (no translation).
    pub fn to_world_direction(self, local: Vec3) -> Vec3 {
        self.x * local.x + self.y * local.y + self.z * local.z
    }

    /// Maps a world point into this frame's local space.
    pub fn to_local(self, world: Vec3) -> Vec3 {
        self.to_local_direction(world - self.origin)
    }

    /// Maps a world direction into this frame's local space (no translation).
    pub fn to_local_direction(self, world: Vec3) -> Vec3 {
        Vec3::new(world.dot(self.x), world.dot(self.y), world.dot(self.z))
    }
}

/// One spline in a [`CurveTree`].
#[derive(Clone, Debug)]
pub struct CurveNode {
    /// Control points in the node's local frame: world space for a root, or
    /// the parent's attachment frame for a child.
    curve: Curve,
    parent: Option<CurveNodeId>,
    attachment: Option<Attachment>,
    children: Vec<CurveNodeId>,
}

impl CurveNode {
    /// Control points in the node's local frame.
    pub fn curve(&self) -> &Curve {
        &self.curve
    }

    /// Parent node, or `None` for a root.
    pub fn parent(&self) -> Option<CurveNodeId> {
        self.parent
    }

    /// Attachment to the parent, or `None` for a root.
    pub fn attachment(&self) -> Option<Attachment> {
        self.attachment
    }

    /// Direct child nodes, in creation order.
    pub fn children(&self) -> &[CurveNodeId] {
        &self.children
    }
}

/// One node's resolved world-space curve plus its slice of the GPU sample list.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveNodeGeometry {
    pub curve: Curve,
    /// First spline sample owned by this node in the flattened sample list.
    pub sample_start: u32,
    /// One GPU invocation per sample; the final sample repeats itself.
    pub sample_count: u32,
    /// First leaf voxel owned by this node in the flattened leaf list.
    pub leaf_start: u32,
    /// Leaves the GPU generates around this node.
    pub leaf_count: u32,
    /// Whether this node is a root, so the generator can keep leaves on the
    /// exposed upper stem rather than the buried base.
    pub is_root: bool,
}

/// Everything the GPU needs to rasterise a [`CurveTree`], derived from control
/// points only.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CurveGeometry {
    /// World-space curve of every node, in topological (parent-first) order.
    pub nodes: Vec<CurveNodeGeometry>,
    /// Total spline samples across every node (one GPU invocation each).
    pub samples: u32,
    /// Conservative upper bound on emitted voxels; sizes the GPU voxel buffer.
    pub voxel_bound: u32,
    /// Total leaf voxels across every node. The GPU generates one instanced
    /// quad per leaf unless the renderer's capacity caps it.
    pub leaves: u32,
    /// World-space hull `[min_x, min_y, max_x + 1, max_y + 1]`, if non-empty.
    pub bounds: Option<[i32; 4]>,
}

/// A forest of splines with parent/child attachments.
///
/// Each node owns a [`Curve`] in its parent's attachment frame. [`refresh`]
/// resolves the world-space control points of every node top-down, so
/// translating or reshaping a parent carries its whole subtree with it. Root
/// nodes have no parent and behave exactly like independent curves.
///
/// [`refresh`]: CurveTree::refresh
#[derive(Clone, Debug)]
pub struct CurveTree {
    nodes: Vec<CurveNode>,
    roots: Vec<CurveNodeId>,
    geometry: CurveGeometry,
    dirty: bool,
    revision: u64,
    leaf_density: f32,
}

impl Default for CurveTree {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            roots: Vec::new(),
            geometry: CurveGeometry::default(),
            dirty: false,
            revision: 0,
            leaf_density: 1.0,
        }
    }
}

impl CurveTree {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the multiplier applied to every node's baseline leaf budget.
    /// `0` disables leaves. Values outside the supported range are clamped and
    /// non-finite values fall back to `1.0`.
    pub fn set_leaf_density(&mut self, density: f32) {
        let density = sanitise_leaf_density(density);
        if density != self.leaf_density {
            self.leaf_density = density;
            self.mark_dirty();
        }
    }

    /// Adds an independent root spline and returns its node id.
    pub fn add_root(&mut self, curve: Curve) -> CurveNodeId {
        let id = CurveNodeId(self.nodes.len());
        self.nodes.push(CurveNode {
            curve,
            parent: None,
            attachment: None,
            children: Vec::new(),
        });
        self.roots.push(id);
        self.mark_dirty();
        id
    }

    /// Adds a child spline attached to `parent` at `attachment`.
    ///
    /// Returns `None` when `parent` does not exist.
    pub fn add_child(
        &mut self,
        parent: CurveNodeId,
        attachment: Attachment,
        curve: Curve,
    ) -> Option<CurveNodeId> {
        if parent.index() >= self.nodes.len() {
            return None;
        }
        let id = CurveNodeId(self.nodes.len());
        self.nodes.push(CurveNode {
            curve,
            parent: Some(parent),
            attachment: Some(attachment),
            children: Vec::new(),
        });
        self.nodes[parent.index()].children.push(id);
        self.mark_dirty();
        Some(id)
    }

    pub fn node(&self, id: CurveNodeId) -> Option<&CurveNode> {
        self.nodes.get(id.index())
    }

    /// Mutable access to a node. Marks the voxel cache dirty.
    pub fn node_mut(&mut self, id: CurveNodeId) -> Option<&mut CurveNode> {
        self.mark_dirty();
        self.nodes.get_mut(id.index())
    }

    /// Control points of a node in its local frame.
    pub fn curve(&self, id: CurveNodeId) -> Option<&Curve> {
        self.nodes.get(id.index()).map(CurveNode::curve)
    }

    /// Mutable control points of a node. Marks the voxel cache dirty.
    pub fn curve_mut(&mut self, id: CurveNodeId) -> Option<&mut Curve> {
        self.mark_dirty();
        self.nodes.get_mut(id.index()).map(|node| &mut node.curve)
    }

    pub fn nodes(&self) -> &[CurveNode] {
        &self.nodes
    }

    /// Root node ids, in creation order.
    pub fn roots(&self) -> &[CurveNodeId] {
        &self.roots
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Resolves a node's world-space curve by composing every ancestor frame.
    pub fn world_curve(&self, id: CurveNodeId) -> Option<Curve> {
        let node = self.nodes.get(id.index())?;
        match node.parent {
            None => Some(node.curve.clone()),
            Some(parent) => {
                let parent_curve = self.world_curve(parent)?;
                let attachment = node.attachment?;
                let frame = CurveFrame::from_curve(&parent_curve, attachment.t, attachment.roll)
                    .unwrap_or(CurveFrame::IDENTITY);
                Some(node.curve.transformed(&frame))
            }
        }
    }

    /// Sets a control point position of node `node`. Marks the cache dirty.
    pub fn set_position(&mut self, node: CurveNodeId, point: usize, position: Vec3) -> bool {
        self.mark_dirty();
        self.nodes
            .get_mut(node.index())
            .is_some_and(|n| n.curve.set_position(point, position))
    }

    /// Moves a control point of node `node`. Marks the cache dirty.
    pub fn translate_point(&mut self, node: CurveNodeId, point: usize, delta: Vec3) -> bool {
        self.mark_dirty();
        self.nodes
            .get_mut(node.index())
            .is_some_and(|n| n.curve.translate_point(point, delta))
    }

    /// Sets a control point width of node `node`. Marks the cache dirty.
    pub fn set_width(&mut self, node: CurveNodeId, point: usize, width: f32) -> bool {
        self.mark_dirty();
        self.nodes
            .get_mut(node.index())
            .is_some_and(|n| n.curve.set_width(point, width))
    }

    /// Translates every control point of `node`, carrying its subtree along.
    /// Non-finite deltas are ignored.
    pub fn translate_branch(&mut self, node: CurveNodeId, delta: Vec3) -> bool {
        if !delta.is_finite() {
            return false;
        }
        self.mark_dirty();
        match self.nodes.get_mut(node.index()) {
            Some(node) => {
                for point in node.curve.points_mut() {
                    point.position += delta;
                }
                true
            }
            None => false,
        }
    }

    /// Monotonic counter bumped on every mutation, so the renderer can skip
    /// re-uploading an unchanged voxel set.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Rebuilds the cached geometry if any node changed since the last call.
    ///
    /// World curves are resolved in node order, which is a valid topological
    /// order because a parent is always created before its children.
    pub fn refresh(&mut self) {
        if !self.dirty {
            return;
        }
        let mut geometry = CurveGeometry::default();
        let mut bounds: Option<[i32; 4]> = None;
        for node in &self.nodes {
            let world_curve = match node.parent {
                None => node.curve.clone(),
                Some(parent) => {
                    let parent_curve = &geometry
                        .nodes
                        .get(parent.index())
                        .expect("a node's parent is always created first")
                        .curve;
                    let attachment = node.attachment.unwrap_or_else(|| Attachment::at(0.0));
                    let frame = CurveFrame::from_curve(parent_curve, attachment.t, attachment.roll)
                        .unwrap_or(CurveFrame::IDENTITY);
                    node.curve.transformed(&frame)
                }
            };
            let sample_count = world_curve.sample_count();
            if let Some(node_bounds) = world_curve.voxel_bounds() {
                bounds = Some(match bounds {
                    None => node_bounds,
                    Some(b) => [
                        b[0].min(node_bounds[0]),
                        b[1].min(node_bounds[1]),
                        b[2].max(node_bounds[2]),
                        b[3].max(node_bounds[3]),
                    ],
                });
            }
            geometry.voxel_bound = geometry
                .voxel_bound
                .saturating_add(world_curve.voxel_bound());
            let is_root = node.parent.is_none();
            let leaf_count = world_curve.leaf_count_with_density(is_root, self.leaf_density);
            geometry.nodes.push(CurveNodeGeometry {
                curve: world_curve,
                sample_start: geometry.samples,
                sample_count,
                leaf_start: geometry.leaves,
                leaf_count,
                is_root,
            });
            geometry.samples = geometry.samples.saturating_add(sample_count);
            geometry.leaves = geometry.leaves.saturating_add(leaf_count);
        }
        geometry.bounds = bounds;
        self.geometry = geometry;
        self.dirty = false;
    }

    /// Resolved world-space curves and their GPU sample layout, refreshing the
    /// cache if needed.
    pub fn geometry(&mut self) -> &CurveGeometry {
        self.refresh();
        &self.geometry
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
        (a - b).length() < 1e-4
    }

    #[test]
    fn empty_curve_has_no_samples_or_voxels() {
        let curve = Curve::new(Vec::new());
        assert_eq!(curve.sample_count(), 0);
        assert_eq!(curve.voxel_bound(), 0);
        assert_eq!(curve.voxel_bounds(), None);
    }

    #[test]
    fn a_single_point_is_one_sample_and_a_disc_budget() {
        let curve = Curve::new(vec![point(4.2, 6.7, 30.0, Material::Orb)]);
        assert_eq!(curve.sample_count(), 1);
        // Default width stamps a single voxel.
        assert_eq!(curve.voxel_bound(), 1);
        let bounds = curve.voxel_bounds().expect("bounds");
        assert!(bounds[0] <= 4 && bounds[2] > 4);
        assert!(bounds[1] <= 7 && bounds[3] > 7);
    }

    #[test]
    fn sample_count_follows_the_segment_schedule() {
        // n points -> n + 1 cubic segments, each with SAMPLES_PER_SEGMENT + 1
        // samples (shared endpoints are sampled twice, matching the GPU loop).
        for points in 2..6 {
            let curve = Curve::new(
                (0..points)
                    .map(|i| point(i as f32 * 10.0, 0.0, 20.0, Material::Orb))
                    .collect(),
            );
            let segments = curve.segment_count();
            assert_eq!(segments, points + 1);
            assert_eq!(
                curve.sample_count(),
                (segments as u32) * (SAMPLES_PER_SEGMENT + 1)
            );
        }
    }

    #[test]
    fn voxel_bound_grows_with_width_and_length() {
        let narrow = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb).with_width(0.0),
            point(20.0, 0.0, 20.0, Material::Orb).with_width(0.0),
        ]);
        let wide = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb).with_width(3.0),
            point(20.0, 0.0, 20.0, Material::Orb).with_width(3.0),
        ]);
        assert!(wide.voxel_bound() > narrow.voxel_bound());
        assert!(narrow.voxel_bound() > 0);
    }

    #[test]
    fn voxel_bounds_contain_every_control_point_and_move_with_it() {
        let curve = Curve::new(vec![
            point(10.0, 10.0, 20.0, Material::Orb).with_width(2.0),
            point(40.0, 18.0, 20.0, Material::Orb).with_width(2.0),
        ]);
        let bounds = curve.voxel_bounds().expect("bounds");
        assert!(bounds[0] <= 8 && bounds[2] >= 43);
        assert!(bounds[1] <= 8 && bounds[3] >= 21);

        let moved = Curve::new(vec![
            point(15.0, 10.0, 20.0, Material::Orb).with_width(2.0),
            point(45.0, 18.0, 20.0, Material::Orb).with_width(2.0),
        ]);
        let moved_bounds = moved.voxel_bounds().expect("bounds");
        assert_eq!(moved_bounds[0], bounds[0] + 5);
        assert_eq!(moved_bounds[2], bounds[2] + 5);
        assert_eq!(moved_bounds[1], bounds[1]);
        assert_eq!(moved_bounds[3], bounds[3]);
    }

    #[test]
    fn evaluate_spans_the_whole_curve() {
        let curve = Curve::new(vec![
            point(0.0, 0.0, 10.0, Material::Orb),
            point(10.0, 0.0, 10.0, Material::Orb),
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]);
        assert!(close(
            curve.evaluate(0.0).unwrap(),
            Vec3::new(0.0, 0.0, 10.0)
        ));
        assert!(close(
            curve.evaluate(1.0).unwrap(),
            Vec3::new(10.0, 0.0, 20.0)
        ));
        let tangent = curve.tangent(0.5).expect("tangent");
        assert!((tangent.length() - 1.0).abs() < 1e-4);
        assert!(Curve::new(Vec::new()).evaluate(0.5).is_none());
    }

    #[test]
    fn attachment_frame_is_orthonormal() {
        let frame = CurveFrame::from_origin_tangent(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(0.2, -0.1, 1.0),
            0.7,
        );
        for axis in [frame.x, frame.y, frame.z] {
            assert!((axis.length() - 1.0).abs() < 1e-4);
        }
        assert!(frame.x.dot(frame.y).abs() < 1e-4);
        assert!(frame.y.dot(frame.z).abs() < 1e-4);
        assert!(frame.z.dot(frame.x).abs() < 1e-4);
        assert!(close(frame.x.cross(frame.y), frame.z));

        let local = Vec3::new(1.5, -2.0, 0.25);
        let round_trip = frame.to_local(frame.to_world(local));
        assert!(close(local, round_trip));
        // A vertical tangent still yields a usable frame (the common trunk
        // case).
        let vertical = CurveFrame::from_origin_tangent(Vec3::ZERO, Vec3::Z, 0.0);
        assert!((vertical.z - Vec3::Z).length() < 1e-4);
        assert!(vertical.x.length() > 0.5);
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
    fn geometry_slices_samples_in_node_order() {
        let mut tree = CurveTree::new();
        let trunk = tree.add_root(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(0.0, 0.0, 30.0, Material::Orb),
        ]));
        let child = tree
            .add_child(
                trunk,
                Attachment::at(1.0),
                Curve::new(vec![point(0.0, 0.0, 0.0, Material::Orb)]),
            )
            .expect("child");
        let geometry = tree.geometry();
        assert_eq!(geometry.nodes.len(), 2);
        assert_eq!(geometry.nodes[0].sample_start, 0);
        assert_eq!(
            geometry.nodes[0].sample_count,
            geometry.nodes[0].curve.sample_count()
        );
        assert_eq!(
            geometry.nodes[1].sample_start,
            geometry.nodes[0].sample_count
        );
        assert_eq!(geometry.nodes[1].sample_count, 1);
        assert_eq!(
            geometry.samples,
            geometry.nodes[0].sample_count + geometry.nodes[1].sample_count
        );
        assert!(geometry.voxel_bound >= 2);
        assert!(tree.node(child).is_some());
    }

    #[test]
    fn leaf_budget_is_contiguous_and_deterministic() {
        let mut tree = CurveTree::new();
        let trunk = tree.add_root(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(0.0, 0.0, 30.0, Material::Orb),
        ]));
        tree.add_child(
            trunk,
            Attachment::at(1.0),
            Curve::new(vec![
                point(0.0, 0.0, 0.0, Material::Orb),
                point(8.0, 0.0, 0.0, Material::Orb),
            ]),
        )
        .expect("child");

        let geometry = tree.geometry().clone();
        assert!(geometry.leaves > 0);
        let mut next = 0;
        for node in &geometry.nodes {
            assert_eq!(node.leaf_start, next);
            next += node.leaf_count;
        }
        assert_eq!(next, geometry.leaves);
        assert!(geometry.nodes.iter().all(|node| node.leaf_count > 0));

        let again = tree.geometry().clone();
        assert_eq!(geometry, again);
    }

    #[test]
    fn leaf_counts_scale_with_length_and_are_capped() {
        let short = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(20.0, 0.0, 20.0, Material::Orb),
        ]);
        let long = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(8000.0, 0.0, 20.0, Material::Orb),
        ]);
        assert!(short.leaf_count(false) > 0);
        assert!(long.leaf_count(false) > short.leaf_count(false));
        assert_eq!(long.leaf_count(false), MAX_LEAVES_PER_NODE);
        assert!(short.leaf_count_with_density(false, 2.0) > short.leaf_count(false));
        assert_eq!(short.leaf_count_with_density(false, 0.0), 0);
        // A root stem spends its leaves on the exposed upper part only.
        assert!(short.leaf_count(true) < short.leaf_count(false));
        assert_eq!(Curve::new(Vec::new()).leaf_count(false), 0);
        assert_eq!(
            Curve::new(vec![point(1.0, 2.0, 20.0, Material::Orb)]).leaf_count(false),
            0
        );
    }

    #[test]
    fn moving_a_parent_carries_its_child_geometry() {
        let mut tree = CurveTree::new();
        let trunk = tree.add_root(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(0.0, 0.0, 30.0, Material::Orb),
        ]));
        tree.add_child(
            trunk,
            Attachment::at(1.0),
            Curve::new(vec![point(0.0, 5.0, 0.0, Material::Orb)]),
        )
        .expect("child");
        let before = tree.geometry().nodes[1].curve.points()[0].position;

        let delta = Vec3::new(4.0, 0.0, 0.0);
        assert!(tree.translate_branch(trunk, delta));
        let after = tree.geometry().nodes[1].curve.points()[0].position;
        assert!(close(after, before + delta), "{before} -> {after}");
    }

    #[test]
    fn revision_only_changes_on_mutation() {
        let mut tree = CurveTree::new();
        let node = tree.add_root(Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]));
        let revision = tree.revision();
        tree.geometry();
        assert_eq!(tree.revision(), revision);
        assert!(tree.set_width(node, 0, 4.0));
        assert_eq!(tree.revision(), revision + 1);
        assert!(!tree.set_width(CurveNodeId(99), 0, 4.0));
    }

    #[test]
    fn a_lone_root_resolves_to_its_own_control_points() {
        let mut tree = CurveTree::new();
        tree.add_root(Curve::new(vec![
            point(1.0, 2.0, 20.0, Material::Orb),
            point(9.0, 2.0, 24.0, Material::Orb),
        ]));
        let geometry = tree.geometry();
        assert_eq!(geometry.nodes.len(), 1);
        assert_eq!(
            geometry.nodes[0].curve.points()[0].position,
            Vec3::new(1.0, 2.0, 20.0)
        );
        assert_eq!(
            geometry.nodes[0].curve.points()[1].position,
            Vec3::new(9.0, 2.0, 24.0)
        );
    }

    #[test]
    fn attachment_rejects_a_missing_parent() {
        let mut tree = CurveTree::new();
        let result = tree.add_child(
            CurveNodeId(0),
            Attachment::at(0.5),
            Curve::new(vec![point(0.0, 0.0, 0.0, Material::Dirt)]),
        );
        assert!(result.is_none());
        assert!(tree.is_empty());
    }

    #[test]
    fn non_finite_control_points_are_skipped() {
        let mut curve = Curve::new(vec![
            point(0.0, 0.0, 20.0, Material::Orb),
            point(10.0, 0.0, 20.0, Material::Orb),
        ]);
        assert!(!curve.set_position(0, Vec3::new(f32::NAN, 0.0, 20.0)));
        assert!(curve.set_position(0, Vec3::new(1.0, 0.0, 20.0)));
    }
}
