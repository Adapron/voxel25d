//! Per-voxel surface normals shared by the CPU-generated objects and curves.
//!
//! Every voxel is drawn as a single pixel, so a normal describes the *overall
//! local surface orientation* rather than the face of a voxel cube. The
//! terrain derives its normals on the GPU (see `shaders/terrain.wgsl`) from the
//! height field plus the exposed faces and diagonals; objects and curves use the
//! helpers here during their CPU generation.
//!
//! The occupancy estimate below inspects all 26 neighbours, not just the six
//! face neighbours: a near-surface voxel that is only *diagonally* adjacent to
//! open space (for example one step inside a cliff) still has no face exposed,
//! yet it must contribute to the surface orientation. A voxel surrounded by
//! open space, or one that is fully enclosed, has no preferred direction and
//! falls back to [`UP`].
//!
//! Object templates do not leave enclosed voxels at [`UP`]: `ObjectTemplate::new`
//! floods the nearest exposed voxel's normal inward so subsurface voxels shade
//! consistently with the surface above them. The helper here stays the pure
//! per-voxel estimate used by curves and as that seed.

use glam::{IVec3, Vec3};

/// Fallback normal for voxels with no exposed surface (isolated or enclosed).
pub const UP: [f32; 3] = [0.0, 0.0, 1.0];

/// Normalises `v`, falling back to [`UP`] when `v` is zero or non-finite.
pub fn normalise_or_up(v: Vec3) -> [f32; 3] {
    if !v.is_finite() {
        return UP;
    }
    let length_squared = v.length_squared();
    if length_squared <= 1e-12 {
        return UP;
    }
    let n = v / length_squared.sqrt();
    [n.x, n.y, n.z]
}

/// Average direction toward the open voxels in the 26-neighbourhood of
/// `centre`.
///
/// `is_open` reports whether a neighbour is air/translucent. Face, edge and
/// corner neighbours all contribute, each as a unit vector, so a voxel that is
/// only diagonally adjacent to open space gets a diagonal normal instead of a
/// zero one. An isolated voxel has a symmetric neighbourhood and a fully
/// enclosed one has none, so both return [`UP`].
pub fn open_direction_normal(centre: IVec3, is_open: impl Fn(IVec3) -> bool) -> [f32; 3] {
    let mut sum = Vec3::ZERO;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                if is_open(centre + IVec3::new(dx, dy, dz)) {
                    sum += Vec3::new(dx as f32, dy as f32, dz as f32).normalize();
                }
            }
        }
    }
    normalise_or_up(sum)
}

/// Packs one normal component into the 8-bit signed-normalised range used by
/// the GPU normal textures.
pub fn snorm8(component: f32) -> u8 {
    let clamped = if component.is_finite() {
        component.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    ((clamped * 127.0).round() as i8) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: [f32; 3], expected: [f32; 3]) -> bool {
        (Vec3::from_array(actual) - Vec3::from_array(expected)).length() < 1e-5
    }

    #[test]
    fn isolated_voxel_points_up() {
        let normal = open_direction_normal(IVec3::ZERO, |_| true);
        assert_eq!(normal, UP);
    }

    #[test]
    fn enclosed_voxel_points_up() {
        let normal = open_direction_normal(IVec3::ZERO, |_| false);
        assert_eq!(normal, UP);
    }

    #[test]
    fn flat_top_points_up() {
        // Everything at or below z = 0 is solid; the voxel sits on the surface.
        let solid = |p: IVec3| p.z <= 0;
        let normal = open_direction_normal(IVec3::ZERO, |p| !solid(p));
        assert!(close(normal, UP), "{normal:?}");
    }

    #[test]
    fn exposed_side_points_outward() {
        // Everything with x < 0 is solid; the voxel is the exposed +x face.
        let solid = |p: IVec3| p.x < 0;
        let normal = open_direction_normal(IVec3::ZERO, |p| !solid(p));
        assert!(close(normal, [1.0, 0.0, 0.0]), "{normal:?}");
    }

    #[test]
    fn diagonal_exposure_tilts_the_normal() {
        // Only the +x +y +z corner neighbour is open: no face is exposed.
        let open = |p: IVec3| p == IVec3::new(1, 1, 1);
        let normal = open_direction_normal(IVec3::ZERO, open);
        let expected = 1.0 / 3.0f32.sqrt();
        assert!(close(normal, [expected, expected, expected]), "{normal:?}");
        // It must be a real diagonal, not a vertical fallback.
        assert!(normal[0] > 0.5 && normal[2] > 0.5);
    }

    #[test]
    fn normalise_or_up_rejects_degenerate_input() {
        assert_eq!(normalise_or_up(Vec3::ZERO), UP);
        assert_eq!(normalise_or_up(Vec3::new(f32::NAN, 0.0, 0.0)), UP);
        assert!(close(normalise_or_up(Vec3::new(0.0, 0.0, 4.0)), UP));
    }

    #[test]
    fn snorm8_covers_the_signed_range() {
        assert_eq!(snorm8(1.0), 127);
        assert_eq!(snorm8(-1.0), (-127i8) as u8);
        assert_eq!(snorm8(0.0), 0);
        assert_eq!(snorm8(2.0), 127);
        assert_eq!(snorm8(f32::NAN), 0);
    }
}
