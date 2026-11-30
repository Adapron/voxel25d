//! CPU-side shadow-grid geometry.
//!
//! Shadows are evaluated per visible voxel, not per screen pixel. This module
//! owns the world-aligned grid that maps a world voxel coordinate to a bit in a
//! dense GPU bitmask, and the bounds of that grid. The per-voxel ray traversal
//! (DDA) and the bitmask itself live in `src/shaders/shadows.wgsl`.
//!
//! The grid covers every loaded terrain chunk plus every placed object and
//! rasterised curve voxel, so a single bitmask can describe all opaque shadow
//! casters and receivers. The GPU builds the caster section from the analytic
//! terrain and scatters object and curve voxels into the same section.

use crate::world::WORLD_LAYERS;

/// Maximum grid extent along either horizontal axis. Keeps the dense bitmask
/// bounded even if an object or curve is far from the loaded chunks. Whatever
/// falls outside is treated as empty by the shader.
pub const SHADOW_GRID_MAX_DIM: u32 = 384;
/// Maximum DDA travel distance in voxels. Also bounds the cost of a nearly
/// horizontal sun direction, where a ray never leaves the layer stack.
pub const SHADOW_MAX_DISTANCE: f32 = 256.0;
/// Bits per bitmask word. Mirrors the `u32` word size in the shader.
pub const SHADOW_BITS_PER_WORD: u32 = 32;
/// Number of grids stored in one buffer: the caster bitmask followed by the
/// per-voxel shadow result.
pub const SHADOW_GRID_SECTIONS: u32 = 2;

/// A world-aligned voxel grid covering `size` columns and every world layer.
///
/// `origin` is the world coordinate of the grid's minimum corner; the grid
/// spans `[origin, origin + size)` in `x` and `y` and `[0, WORLD_LAYERS)` in
/// `z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowGrid {
    origin: [i32; 2],
    size: [u32; 2],
}

impl ShadowGrid {
    /// Builds a grid covering the world-space box `[min, max)`.
    ///
    /// Returns `None` for an empty box. Oversized boxes are clamped to
    /// [`SHADOW_GRID_MAX_DIM`] around their centre so a single far-away caster
    /// cannot allocate an unbounded bitmask.
    pub fn covering(min: [i32; 2], max: [i32; 2]) -> Option<Self> {
        if max[0] <= min[0] || max[1] <= min[1] {
            return None;
        }
        let (origin_x, width) = clamp_axis(min[0], max[0], SHADOW_GRID_MAX_DIM);
        let (origin_y, height) = clamp_axis(min[1], max[1], SHADOW_GRID_MAX_DIM);
        Some(Self {
            origin: [origin_x, origin_y],
            size: [width, height],
        })
    }

    /// Builds a grid covering the union of required and preferred world-space
    /// boxes `[required_min, required_max)` and `[preferred_min, preferred_max)`.
    ///
    /// Returns `None` for an empty box. If the preferred box is entirely
    /// outside the limits imposed by [`SHADOW_GRID_MAX_DIM`], the clamped
    /// preferred box is used as the grid extents instead.
    pub fn covering_required(
        required_min: [i32; 2],
        required_max: [i32; 2],
        preferred_min: [i32; 2],
        preferred_max: [i32; 2],
    ) -> Option<Self> {
        if required_max[0] <= required_min[0] || required_max[1] <= required_min[1] {
            return Self::covering(preferred_min, preferred_max);
        }

        let union_span_x = (preferred_max[0] as i64) - (preferred_min[0] as i64);
        let union_span_y = (preferred_max[1] as i64) - (preferred_min[1] as i64);
        if union_span_x > 0
            && union_span_y > 0
            && union_span_x <= SHADOW_GRID_MAX_DIM as i64
            && union_span_y <= SHADOW_GRID_MAX_DIM as i64
        {
            return Self::covering(preferred_min, preferred_max);
        }

        // A distant object or curve must not displace the grid away from loaded
        // terrain. Preserve a valid window for every required chunk; secondary
        // casters outside that window are simply outside the bounded grid.
        Self::covering(required_min, required_max)
    }

    pub fn origin(&self) -> [i32; 2] {
        self.origin
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Words used by one section (casters or shadow result) of the bitmask.
    pub fn words_per_section(&self) -> u32 {
        let bits = self.size[0] * self.size[1] * WORLD_LAYERS;
        bits.div_ceil(SHADOW_BITS_PER_WORD)
    }

    /// Whether a world voxel lies inside the grid.
    pub fn contains(&self, x: i32, y: i32, z: u32) -> bool {
        self.index(x, y, z).is_some()
    }

    /// Dense bit index of a world voxel, or `None` when outside the grid.
    pub fn index(&self, x: i32, y: i32, z: u32) -> Option<u32> {
        if z >= WORLD_LAYERS {
            return None;
        }
        let local_x = x.checked_sub(self.origin[0])?;
        let local_y = y.checked_sub(self.origin[1])?;
        if local_x < 0
            || local_y < 0
            || local_x as u32 >= self.size[0]
            || local_y as u32 >= self.size[1]
        {
            return None;
        }
        let local_x = local_x as u32;
        let local_y = local_y as u32;
        Some((z * self.size[1] + local_y) * self.size[0] + local_x)
    }

    /// Reads a dense bitmask for a world voxel. Out-of-grid voxels are unset.
    pub fn bit(&self, words: &[u32], x: i32, y: i32, z: u32) -> bool {
        let Some(index) = self.index(x, y, z) else {
            return false;
        };
        let word = index / SHADOW_BITS_PER_WORD;
        let bit = index % SHADOW_BITS_PER_WORD;
        words
            .get(word as usize)
            .is_some_and(|word| word & (1 << bit) != 0)
    }
}

/// Clamps one axis of a box to `max_dim`, keeping the centre fixed.
fn clamp_axis(min: i32, max: i32, max_dim: u32) -> (i32, u32) {
    let span = (max as i64) - (min as i64);
    debug_assert!(span > 0);
    if span <= max_dim as i64 {
        return (min, span as u32);
    }
    let centre = (min as i64) + span / 2;
    let half = (max_dim / 2) as i64;
    let origin = (centre - half).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    (origin, max_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_maps_world_voxels_in_z_y_x_order() {
        let grid = ShadowGrid::covering([-2, 5], [2, 8]).unwrap();
        assert_eq!(grid.origin(), [-2, 5]);
        assert_eq!(grid.size(), [4, 3]);
        assert_eq!(grid.index(-2, 5, 0), Some(0));
        assert_eq!(grid.index(-1, 5, 0), Some(1));
        assert_eq!(grid.index(-2, 6, 0), Some(4));
        assert_eq!(grid.index(-2, 5, 1), Some(12));
        assert_eq!(grid.index(1, 7, 0), Some(11));
    }

    #[test]
    fn out_of_grid_voxels_have_no_index() {
        let grid = ShadowGrid::covering([0, 0], [4, 4]).unwrap();
        assert_eq!(grid.index(-1, 0, 0), None);
        assert_eq!(grid.index(0, -1, 0), None);
        assert_eq!(grid.index(4, 0, 0), None);
        assert_eq!(grid.index(0, 4, 0), None);
        assert_eq!(grid.index(0, 0, WORLD_LAYERS), None);
        assert!(!grid.contains(0, 0, WORLD_LAYERS));
    }

    #[test]
    fn bit_reads_match_the_written_word() {
        let grid = ShadowGrid::covering([0, 0], [2, 2]).unwrap();
        let mut words = vec![0u32; grid.words_per_section() as usize];
        let index = grid.index(1, 1, 7).unwrap();
        let word = index / SHADOW_BITS_PER_WORD;
        let bit = index % SHADOW_BITS_PER_WORD;
        words[word as usize] |= 1 << bit;

        assert!(grid.bit(&words, 1, 1, 7));
        assert!(!grid.bit(&words, 0, 0, 7));
        assert!(!grid.bit(&words, 1, 1, 6));
        // Out-of-grid lookups are always unset, even past the end of the slice.
        assert!(!grid.bit(&[], 1, 1, 7));
    }

    #[test]
    fn words_cover_every_bit() {
        let grid = ShadowGrid::covering([0, 0], [3, 5]).unwrap();
        let bits = 3 * 5 * WORLD_LAYERS;
        assert_eq!(
            grid.words_per_section(),
            bits.div_ceil(SHADOW_BITS_PER_WORD)
        );
        assert!(grid.words_per_section() * SHADOW_BITS_PER_WORD >= bits);
    }

    #[test]
    fn empty_box_has_no_grid() {
        assert_eq!(ShadowGrid::covering([0, 0], [0, 4]), None);
        assert_eq!(ShadowGrid::covering([4, 4], [2, 2]), None);
    }

    #[test]
    fn required_chunks_remain_in_grid_when_scene_is_far_apart() {
        let grid = ShadowGrid::covering_required(
            [0, 0],
            [288, 288],
            [-1000, -1000],
            [1000, 1000],
        )
        .unwrap();

        assert!(grid.contains(0, 0, 0));
        assert!(grid.contains(287, 287, WORLD_LAYERS - 1));
    }

    #[test]
    fn oversized_box_is_clamped_around_its_centre() {
        let grid = ShadowGrid::covering([-1000, -1000], [1000, 1000]).unwrap();
        assert_eq!(grid.size(), [SHADOW_GRID_MAX_DIM, SHADOW_GRID_MAX_DIM]);
        assert!(grid.origin()[0] <= 0 && grid.origin()[0] + SHADOW_GRID_MAX_DIM as i32 >= 0);
        assert!(grid.origin()[1] <= 0 && grid.origin()[1] + SHADOW_GRID_MAX_DIM as i32 >= 0);
    }
}
