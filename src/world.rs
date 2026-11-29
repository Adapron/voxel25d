//! Materials, chunk layout, and the swappable demo chunk generator.
//!
//! The world is never stored on the CPU as a grid. A [`ChunkGenerator`] is a
//! pure function of a chunk position and in-chunk voxel coordinates; the
//! renderer evaluates it one layer at a time while uploading to the GPU and
//! then drops the scratch buffer.

/// Voxels per chunk along each horizontal axis.
pub const CHUNK_SIZE: u32 = 32;
/// Number of chunks along the x axis.
pub const CHUNKS_X: u32 = 3;
/// Number of chunks along the y axis.
pub const CHUNKS_Y: u32 = 3;

/// Total world width in voxels (x): the chunk grid tiled end to end.
pub const WORLD_W: u32 = CHUNK_SIZE * CHUNKS_X;
/// Total world depth in voxels (y): the chunk grid tiled end to end.
pub const WORLD_H: u32 = CHUNK_SIZE * CHUNKS_Y;
/// Number of stacked layers (z). Every chunk spans the full layer stack.
pub const WORLD_LAYERS: u32 = 120;

/// Number of material slots in the GPU palette.
pub const MATERIAL_SLOTS: usize = 8;

/// Material identifiers. These are stored in the GPU layer textures as `u8`.
///
/// They are plain indices: colours live in the palette ([`Material::display`]),
/// not in the identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Material {
    Air = 0,
    Grass = 1,
    Dirt = 2,
    Stone = 3,
    Water = 4,
}

/// Deterministic display properties of a material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Display {
    /// Colour of even texels (RGBA). Alpha 0 means "draw nothing" (Air).
    pub primary: [f32; 4],
    /// Colour of odd (checkerboard) texels. Makes individual voxels visible.
    pub secondary: [f32; 4],
}

impl Material {
    pub const ALL: [Material; 5] = [
        Material::Air,
        Material::Grass,
        Material::Dirt,
        Material::Stone,
        Material::Water,
    ];

    pub fn id(self) -> u8 {
        self as u8
    }

    /// Display properties. Every non-Air material, Water included, is fully
    /// opaque (alpha 1), which keeps hardware depth testing valid.
    pub fn display(self) -> Display {
        let solid = |a: [f32; 3], b: [f32; 3]| Display {
            primary: [a[0], a[1], a[2], 1.0],
            secondary: [b[0], b[1], b[2], 1.0],
        };
        match self {
            Material::Air => Display {
                primary: [0.0; 4],
                secondary: [0.0; 4],
            },
            Material::Grass => solid([0.30, 0.65, 0.22], [0.26, 0.58, 0.19]),
            Material::Dirt => solid([0.50, 0.33, 0.18], [0.45, 0.29, 0.15]),
            Material::Stone => solid([0.55, 0.56, 0.60], [0.48, 0.49, 0.53]),
            // Placeholder: flat, fully opaque blue.
            Material::Water => solid([0.10, 0.30, 0.85], [0.10, 0.30, 0.85]),
        }
    }
}

/// Palette as uploaded to the GPU: `[primary, secondary]` per material slot.
pub fn palette() -> [[f32; 4]; MATERIAL_SLOTS * 2] {
    let mut table = [[0.0; 4]; MATERIAL_SLOTS * 2];
    for m in Material::ALL {
        let d = m.display();
        table[m.id() as usize * 2] = d.primary;
        table[m.id() as usize * 2 + 1] = d.secondary;
    }
    table
}

// ---------------------------------------------------------------------------
// Chunks and the demo generator
// ---------------------------------------------------------------------------

/// Position of a chunk in the horizontal chunk grid.
///
/// A chunk covers `CHUNK_SIZE x CHUNK_SIZE` voxels and spans every layer. Its
/// world-space voxel origin is `(x * CHUNK_SIZE, y * CHUNK_SIZE)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkPos {
    pub x: i32,
    pub y: i32,
}

impl ChunkPos {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// World-space voxel offset of the chunk's local origin.
    pub fn world_offset(self) -> [i32; 2] {
        [self.x * CHUNK_SIZE as i32, self.y * CHUNK_SIZE as i32]
    }
}

/// Every chunk position that makes up the demo world.
pub fn chunk_positions() -> [ChunkPos; (CHUNKS_X * CHUNKS_Y) as usize] {
    let mut positions = [ChunkPos::new(0, 0); (CHUNKS_X * CHUNKS_Y) as usize];
    let mut i = 0;
    for cy in 0..CHUNKS_Y as i32 {
        for cx in 0..CHUNKS_X as i32 {
            positions[i] = ChunkPos::new(cx, cy);
            i += 1;
        }
    }
    positions
}

/// A chunk generator: a pure, deterministic function mapping a chunk position
/// and an in-chunk voxel coordinate `(x, y, z)` to a [`Material`].
///
/// Keeping this behind a type alias (rather than hard-coding one world) is the
/// seam for swapping in a more sophisticated generator later.
pub type ChunkGenerator = fn(ChunkPos, x: u32, y: u32, z: u32) -> Material;

/// The demo generator: a flat world of grass over dirt over stone.
///
/// The surface sits at a constant height of 4 layers, so every chunk tiles
/// cleanly against its neighbours with no gaps or seams.
pub fn flat_world(_chunk: ChunkPos, _x: u32, _y: u32, z: u32) -> Material {
    match z {
        0 => Material::Stone,
        1 | 2 => Material::Dirt,
        3 => Material::Grass,
        _ => Material::Air,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_world_is_deterministic() {
        let chunk = ChunkPos::new(0, 0);
        for z in 0..WORLD_LAYERS {
            for y in (0..CHUNK_SIZE).step_by(3) {
                for x in (0..CHUNK_SIZE).step_by(2) {
                    assert_eq!(flat_world(chunk, x, y, z), flat_world(chunk, x, y, z));
                }
            }
        }
    }

    #[test]
    fn flat_world_stacks_stone_dirt_grass() {
        let chunk = ChunkPos::new(0, 0);
        assert_eq!(flat_world(chunk, 0, 0, 0), Material::Stone);
        assert_eq!(flat_world(chunk, 0, 0, 1), Material::Dirt);
        assert_eq!(flat_world(chunk, 0, 0, 2), Material::Dirt);
        assert_eq!(flat_world(chunk, 0, 0, 3), Material::Grass);
        assert_eq!(flat_world(chunk, 0, 0, 4), Material::Air);
    }

    #[test]
    fn air_is_the_only_transparent_material() {
        for m in Material::ALL {
            let alpha = m.display().primary[3];
            assert_eq!(alpha == 0.0, m == Material::Air, "{m:?}");
        }
        assert_eq!(Material::Water.display().primary[3], 1.0);
    }

    #[test]
    fn ids_are_unique_and_fit_the_palette() {
        for (i, a) in Material::ALL.iter().enumerate() {
            assert!((a.id() as usize) < MATERIAL_SLOTS);
            for b in &Material::ALL[i + 1..] {
                assert_ne!(a.id(), b.id());
            }
        }
        assert_eq!(Material::Air.id(), 0);
    }

    #[test]
    fn chunk_positions_tile_both_axes() {
        let positions = chunk_positions();
        assert_eq!(positions.len(), (CHUNKS_X * CHUNKS_Y) as usize);
        for cx in 0..CHUNKS_X as i32 {
            for cy in 0..CHUNKS_Y as i32 {
                assert!(positions.contains(&ChunkPos::new(cx, cy)));
            }
        }
    }

    #[test]
    fn chunk_world_offsets_tile_without_gaps() {
        assert_eq!(ChunkPos::new(0, 0).world_offset(), [0, 0]);
        assert_eq!(ChunkPos::new(1, 0).world_offset(), [CHUNK_SIZE as i32, 0]);
        assert_eq!(ChunkPos::new(0, 1).world_offset(), [0, CHUNK_SIZE as i32]);
        assert_eq!(WORLD_W, CHUNK_SIZE * CHUNKS_X);
        assert_eq!(WORLD_H, CHUNK_SIZE * CHUNKS_Y);
    }

    #[test]
    fn every_chunk_contains_all_terrain_materials() {
        for chunk in chunk_positions() {
            let mut seen = [false; MATERIAL_SLOTS];
            for z in 0..WORLD_LAYERS {
                for y in 0..CHUNK_SIZE {
                    for x in 0..CHUNK_SIZE {
                        seen[flat_world(chunk, x, y, z).id() as usize] = true;
                    }
                }
            }
            assert!(
                seen[Material::Stone.id() as usize],
                "stone missing in {chunk:?}"
            );
            assert!(
                seen[Material::Dirt.id() as usize],
                "dirt missing in {chunk:?}"
            );
            assert!(
                seen[Material::Grass.id() as usize],
                "grass missing in {chunk:?}"
            );
            assert!(
                seen[Material::Air.id() as usize],
                "air missing in {chunk:?}"
            );
        }
    }
}
