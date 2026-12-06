//! Deterministic procedural trees built from the [`CurveTree`] hierarchy.
//!
//! [`oak`] grows a branch-only deciduous skeleton: a tapering trunk, a ring of
//! main limbs and recursively smaller sub-branches. It is purely procedural but
//! reproducible: the same [`OakConfig`] always yields the same tree, because the
//! generator uses a small fixed PRNG seeded from the config and iterates only
//! ordered collections (never a hash map). Leaves are intentionally not emitted;
//! the example is the branch structure.

use glam::Vec3;

use crate::curves::{
    Attachment, Curve, CurveFrame, CurveNodeId, CurvePoint, CurveTree, sanitise_leaf_density,
};
use crate::world::Material;

/// Unscaled trunk length in voxels.
const TRUNK_LENGTH: f32 = 22.0;
/// Unscaled trunk radius (voxels) at the base and just below the crown.
const TRUNK_RADIUS_BASE: f32 = 3.0;
const TRUNK_RADIUS_TOP: f32 = 1.4;
/// Unscaled length and radius of a main limb.
const LIMB_LENGTH: f32 = 13.0;
const LIMB_RADIUS: f32 = 1.6;
/// A branch shorter than this is not split further.
const MIN_BRANCH_LENGTH: f32 = 2.0;
/// Length and radius multipliers from a branch to its children.
const LENGTH_DECAY: f32 = 0.62;
const RADIUS_DECAY: f32 = 0.6;
/// Hard cap on generated nodes, so a pathological config cannot explode.
const MAX_NODES: usize = 4096;
/// Golden angle, used to spread successive branches around their parent.
const GOLDEN_ANGLE: f32 = 2.399_963_2;

/// Tunables for [`oak`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OakConfig {
    /// PRNG seed. The same seed always produces the same tree.
    pub seed: u64,
    /// Overall size multiplier applied to lengths, positions and widths.
    pub scale: f32,
    /// Material used for every branch voxel.
    pub material: Material,
    /// Recursive generations above the main limbs (`0` = trunk + limbs).
    pub depth: u32,
    /// Number of main limbs grown from the trunk.
    pub limbs: u32,
    /// Multiplier on the baseline per-node GPU leaf budget. `0` disables
    /// leaves; values outside `[0, 8]` are clamped.
    pub leaf_density: f32,
}

impl Default for OakConfig {
    fn default() -> Self {
        Self {
            seed: 0x0A11_CE77_5EED_1234,
            scale: 1.0,
            material: Material::Dirt,
            depth: 3,
            limbs: 7,
            leaf_density: 1.5,
        }
    }
}

impl OakConfig {
    /// Scale, clamped to a positive, finite range.
    fn scale(self) -> f32 {
        if self.scale.is_finite() {
            self.scale.clamp(0.1, 10.0)
        } else {
            1.0
        }
    }

    /// Depth, capped so a bad value cannot generate an enormous tree.
    fn depth(self) -> u32 {
        self.depth.min(5)
    }

    /// Limb count, capped for the same reason.
    fn limbs(self) -> u32 {
        self.limbs.clamp(1, 24)
    }

    fn leaf_density(self) -> f32 {
        sanitise_leaf_density(self.leaf_density)
    }
}

/// Grow a procedural oak skeleton with its base at `base` (`base.z` is the
/// first layer). Branches only: no leaves.
pub fn oak(base: Vec3, config: &OakConfig) -> CurveTree {
    let scale = config.scale();
    let material = config.material;
    let max_depth = config.depth();
    let mut rng = Rng::new(config.seed);
    let mut tree = CurveTree::new();
    tree.set_leaf_density(config.leaf_density());
    if !base.is_finite() {
        return tree;
    }

    // Trunk: a tapering stem whose direction slowly leans and wobbles.
    let trunk_points = 6;
    let trunk_len = TRUNK_LENGTH * scale;
    let step = trunk_len / (trunk_points - 1) as f32;
    let lean = rng.range(0.0, std::f32::consts::TAU);
    let mut points = Vec::with_capacity(trunk_points as usize);
    let mut position = base;
    let mut direction = Vec3::Z;
    for i in 0..trunk_points {
        let f = i as f32 / (trunk_points - 1) as f32;
        let radius = lerp(TRUNK_RADIUS_BASE, TRUNK_RADIUS_TOP, f) * scale;
        points.push(CurvePoint::new(position, material).with_width(radius));
        if i + 1 < trunk_points {
            let sway = Vec3::new((lean + f * 2.4).cos(), (lean + f * 2.4).sin(), 0.0) * 0.08;
            let bias = Vec3::new(lean.cos(), lean.sin(), 0.0) * 0.05;
            direction = (direction + (sway + bias) * 0.9).normalize();
            position += direction * step;
        }
    }
    let trunk_curve = Curve::new(points);
    let trunk = tree.add_root(trunk_curve.clone());

    // Main limbs: spread around the upper half of the trunk, each recursing
    // into smaller branches.
    let limbs = config.limbs();
    let mut yaw = rng.range(0.0, std::f32::consts::TAU);
    for i in 0..limbs {
        let spread = if limbs == 1 {
            0.7
        } else {
            0.38 + 0.58 * i as f32 / (limbs - 1) as f32
        };
        let attach_t = (spread + rng.range(-0.03, 0.03)).clamp(0.0, 1.0);
        let tilt = rng.range(45.0, 70.0).to_radians();
        let length = rng.range(0.85, 1.15) * LIMB_LENGTH * scale;
        let radius = rng.range(0.85, 1.1) * LIMB_RADIUS * scale;
        grow(
            &mut tree,
            config,
            &mut rng,
            trunk,
            &trunk_curve,
            attach_t,
            0.0,
            yaw,
            tilt,
            length,
            radius,
            0,
            max_depth,
        );
        yaw += GOLDEN_ANGLE + rng.range(-0.3, 0.3);
    }

    tree
}

/// Grows one branch and recurses into its children.
#[allow(clippy::too_many_arguments)]
fn grow(
    tree: &mut CurveTree,
    config: &OakConfig,
    rng: &mut Rng,
    parent: CurveNodeId,
    parent_world: &Curve,
    attach_t: f32,
    roll: f32,
    yaw: f32,
    tilt: f32,
    length: f32,
    radius: f32,
    depth: u32,
    max_depth: u32,
) {
    if tree.len() >= MAX_NODES || length < MIN_BRANCH_LENGTH {
        return;
    }
    let attachment = Attachment::at(attach_t).with_roll(roll);
    let Some(frame) = CurveFrame::from_curve(parent_world, attachment.t, attachment.roll) else {
        return;
    };

    // Grow along local +z (the parent's tangent) and bend toward world up. The
    // direction starts tilted away from the parent axis by `tilt`.
    let up_local = frame.to_local_direction(Vec3::Z).normalize_or(Vec3::Z);
    let mut direction =
        Vec3::new(yaw.cos() * tilt.sin(), yaw.sin() * tilt.sin(), tilt.cos()).normalize();
    let segments = 4u32;
    let step = length / segments as f32;
    let mut position = Vec3::ZERO;
    let mut points = Vec::with_capacity((segments + 1) as usize);
    for i in 0..=segments {
        let f = i as f32 / segments as f32;
        let width = radius * lerp(1.0, 0.55, f);
        points.push(CurvePoint::new(position, config.material).with_width(width));
        if i < segments {
            let jitter = Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-0.2, 0.5),
            );
            // Older branches reach up more strongly to form a rounded crown.
            let upward = 0.22 + 0.03 * depth as f32;
            direction = (direction + up_local * upward + jitter * 0.16).normalize();
            position += direction * step;
        }
    }

    let local = Curve::new(points);
    let world = local.transformed(&frame);
    let Some(node) = tree.add_child(parent, attachment, local) else {
        return;
    };
    if depth >= max_depth {
        return;
    }

    let children = match depth {
        0 => 3,
        1 => 3,
        _ => 2,
    };
    let child_length = length * LENGTH_DECAY;
    for child in 0..children {
        let spread = (child + 1) as f32 / (children + 1) as f32;
        let child_t = lerp(0.42, 0.94, spread) + rng.range(-0.04, 0.04);
        let child_yaw = yaw + GOLDEN_ANGLE * child as f32 + rng.range(-0.5, 0.5);
        let child_tilt = rng.range(24.0, 55.0).to_radians();
        let child_len = child_length * rng.range(0.85, 1.15);
        let child_radius = (radius * RADIUS_DECAY).max(0.35 * config.scale());
        if child_len < MIN_BRANCH_LENGTH {
            continue;
        }
        grow(
            tree,
            config,
            rng,
            node,
            &world,
            child_t,
            0.0,
            child_yaw,
            child_tilt,
            child_len,
            child_radius,
            depth + 1,
            max_depth,
        );
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Tiny deterministic PRNG (SplitMix64), so the generator needs no dependency
/// and never touches OS randomness.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Vec3 {
        Vec3::new(16.0, 16.0, 60.0)
    }

    /// World-space hull of every resolved control point, plus the z span.
    fn bounds(tree: &mut CurveTree) -> ([i32; 3], [i32; 3]) {
        let geometry = tree.geometry();
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        for node in &geometry.nodes {
            for point in node.curve.points() {
                let p = point.position;
                min[0] = min[0].min(p.x.floor() as i32);
                min[1] = min[1].min(p.y.floor() as i32);
                min[2] = min[2].min(p.z.round() as i32);
                max[0] = max[0].max(p.x.ceil() as i32);
                max[1] = max[1].max(p.y.ceil() as i32);
                max[2] = max[2].max(p.z.round() as i32);
            }
        }
        (min, max)
    }

    #[test]
    fn oak_is_deterministic_and_reproducible() {
        let config = OakConfig::default();
        let mut first = oak(base(), &config);
        let mut second = oak(base(), &config);
        assert!(!first.is_empty());
        assert_eq!(first.len(), second.len());
        assert_eq!(first.geometry(), second.geometry());
    }

    #[test]
    fn different_seeds_grow_different_trees() {
        let mut one = oak(base(), &OakConfig::default());
        let mut other = oak(
            base(),
            &OakConfig {
                seed: 0xDEAD_BEEF,
                ..OakConfig::default()
            },
        );
        assert_ne!(one.geometry(), other.geometry());
    }

    #[test]
    fn oak_has_a_hierarchy_and_only_branch_material() {
        let config = OakConfig::default();
        let mut tree = oak(base(), &config);
        // More nodes than a single stem, and every node has a parent except
        // the trunk root.
        assert!(tree.len() > config.limbs() as usize);
        assert_eq!(tree.roots().len(), 1);
        let mut rooted = 0;
        let mut children = 0;
        for node in tree.nodes() {
            match node.parent() {
                None => rooted += 1,
                Some(_) => children += 1,
            }
        }
        assert_eq!(rooted, 1);
        assert_eq!(children + 1, tree.len());
        assert!(tree.nodes().iter().any(|node| !node.children().is_empty()));

        let geometry = tree.geometry();
        assert!(!geometry.nodes.is_empty());
        assert!(geometry.samples > 0);
        assert!(geometry.voxel_bound > 0);
        assert!(geometry.bounds.is_some());
        assert!(
            geometry
                .nodes
                .iter()
                .flat_map(|node| node.curve.points())
                .all(|point| point.material == config.material)
        );
        assert!(
            geometry
                .nodes
                .iter()
                .flat_map(|node| node.curve.points())
                .all(|point| point.position.z < crate::world::WORLD_LAYERS as f32)
        );
    }

    #[test]
    fn scale_multiplies_the_tree_size() {
        let small = OakConfig {
            scale: 0.5,
            ..OakConfig::default()
        };
        let large = OakConfig {
            scale: 2.0,
            ..OakConfig::default()
        };
        let mut small_tree = oak(base(), &small);
        let mut large_tree = oak(base(), &large);
        let (small_min, small_max) = bounds(&mut small_tree);
        let (large_min, large_max) = bounds(&mut large_tree);

        let small_span = [small_max[0] - small_min[0], small_max[2] - small_min[2]];
        let large_span = [large_max[0] - large_min[0], large_max[2] - large_min[2]];
        assert!(large_span[0] > small_span[0] * 2);
        assert!(large_span[1] > small_span[1] * 2);
        assert!(large_tree.geometry().voxel_bound > small_tree.geometry().voxel_bound);
    }

    #[test]
    fn leaf_density_scales_the_budget_and_can_disable_leaves() {
        let default = OakConfig::default();
        assert!(default.leaf_density > 1.0);
        let mut sparse = oak(
            base(),
            &OakConfig {
                leaf_density: 0.5,
                ..default
            },
        );
        let mut dense = oak(
            base(),
            &OakConfig {
                leaf_density: 2.0,
                ..default
            },
        );
        let mut bare = oak(
            base(),
            &OakConfig {
                leaf_density: 0.0,
                ..default
            },
        );
        let sparse = sparse.geometry().leaves;
        let dense = dense.geometry().leaves;
        assert!(sparse > 0);
        assert!(dense > sparse * 2);
        assert_eq!(bare.geometry().leaves, 0);
    }

    #[test]
    fn invalid_base_produces_an_empty_tree() {
        let mut tree = oak(Vec3::new(f32::NAN, 0.0, 0.0), &OakConfig::default());
        assert!(tree.is_empty());
        let geometry = tree.geometry();
        assert!(geometry.nodes.is_empty());
        assert_eq!(geometry.samples, 0);
        assert_eq!(geometry.bounds, None);
    }

    #[test]
    fn trunk_moves_its_whole_crown() {
        let mut tree = oak(base(), &OakConfig::default());
        let trunk = tree.roots()[0];
        let branch = tree
            .nodes()
            .iter()
            .position(|node| node.parent().is_some())
            .expect("a branch");
        let before: Vec<Vec3> = tree.geometry().nodes[branch]
            .curve
            .points()
            .iter()
            .map(|point| point.position)
            .collect();
        assert!(!before.is_empty());

        let delta = Vec3::new(4.0, 0.0, 0.0);
        assert!(tree.translate_branch(trunk, delta));
        let after: Vec<Vec3> = tree.geometry().nodes[branch]
            .curve
            .points()
            .iter()
            .map(|point| point.position)
            .collect();
        assert_eq!(after.len(), before.len());
        for (a, b) in after.iter().zip(&before) {
            assert!((*a - (*b + delta)).length() < 1e-3, "{b} -> {a}");
        }
    }
}
