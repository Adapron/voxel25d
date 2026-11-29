//! Materials, chunk layout, and the swappable demo chunk generator.
//!
//! The world is an infinite plane tiled with chunks; it is never stored on the
//! CPU as a grid. A [`ChunkGenerator`] is a pure function of a chunk position
//! and in-chunk voxel coordinates; the renderer evaluates it one layer at a
//! time while uploading to the GPU and then drops the scratch buffer.

/// Voxels per chunk along each horizontal axis.
pub const CHUNK_SIZE: u32 = 32;
/// Number of stacked layers (z). Every chunk spans the full layer stack.
pub const WORLD_LAYERS: u32 = 120;

/// Number of material slots in the GPU palette.
pub const MATERIAL_SLOTS: usize = 8;

/// Opacity of the water surface. Between 0 (Air) and 1 (opaque), which marks it
/// as a transparent material rendered in the transparent pass.
pub const WATER_ALPHA: f32 = 0.6;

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

    /// Display properties. Air has alpha 0 and draws nothing; Water has
    /// `WATER_ALPHA` (translucent) and is rendered in the transparent pass; every
    /// other material is fully opaque.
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
            Material::Water => Display {
                primary: [0.10, 0.30, 0.85, WATER_ALPHA],
                secondary: [0.10, 0.30, 0.85, WATER_ALPHA],
            },
        }
    }

    /// Whether this material is translucent (`0 < alpha < 1`) and therefore goes
    /// through the transparent pass instead of the opaque pass.
    pub fn is_transparent(self) -> bool {
        let alpha = self.display().primary[3];
        alpha > 0.0 && alpha < 1.0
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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

/// Layer the demo lake's water surface sits on, one above the grass surface.
pub const WATER_LAYER: u32 = 4;
/// World-space centre of the lake (the middle of the starting chunk).
const LAKE_CENTRE: [i32; 2] = [CHUNK_SIZE as i32 / 2, CHUNK_SIZE as i32 / 2];
/// Radius (in voxels) of the circular lake.
const LAKE_RADIUS: i32 = 18;

/// Demo generator: the flat terrain plus a shallow circular lake of translucent
/// water centred on the world origin, so the transparent pass has something to
/// render.
pub fn demo_world(chunk: ChunkPos, x: u32, y: u32, z: u32) -> Material {
    let base = flat_world(chunk, x, y, z);
    if base != Material::Air {
        return base;
    }
    if z == WATER_LAYER {
        let [ox, oy] = chunk.world_offset();
        let dx = ox + x as i32 - LAKE_CENTRE[0];
        let dy = oy + y as i32 - LAKE_CENTRE[1];
        if dx * dx + dy * dy <= LAKE_RADIUS * LAKE_RADIUS {
            return Material::Water;
        }
    }
    Material::Air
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
    fn air_draws_nothing_and_water_is_translucent() {
        assert_eq!(Material::Air.display().primary[3], 0.0);
        assert!(!Material::Air.is_transparent());

        let alpha = Material::Water.display().primary[3];
        assert!(alpha > 0.0 && alpha < 1.0, "{alpha}");
        assert_eq!(alpha, WATER_ALPHA);
        assert!(Material::Water.is_transparent());

        for m in [Material::Grass, Material::Dirt, Material::Stone] {
            assert_eq!(m.display().primary[3], 1.0);
            assert!(!m.is_transparent());
        }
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
    fn chunk_world_offset_scales_by_chunk_size() {
        assert_eq!(ChunkPos::new(0, 0).world_offset(), [0, 0]);
        assert_eq!(ChunkPos::new(1, 0).world_offset(), [CHUNK_SIZE as i32, 0]);
        assert_eq!(
            ChunkPos::new(0, -1).world_offset(),
            [0, -(CHUNK_SIZE as i32)]
        );
        assert_eq!(
            ChunkPos::new(3, -2).world_offset(),
            [3 * CHUNK_SIZE as i32, -2 * CHUNK_SIZE as i32]
        );
    }

    #[test]
    fn flat_world_is_independent_of_chunk_position() {
        let a = ChunkPos::new(0, 0);
        let b = ChunkPos::new(-7, 11);
        for z in 0..WORLD_LAYERS {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    assert_eq!(flat_world(a, x, y, z), flat_world(b, x, y, z));
                }
            }
        }
    }

    #[test]
    fn every_chunk_contains_all_terrain_materials() {
        // Sample an infinite region, including negative chunk coordinates.
        for cy in -2..=2 {
            for cx in -2..=2 {
                let chunk = ChunkPos::new(cx, cy);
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

    #[test]
    fn demo_world_matches_flat_world_except_water_layer() {
        let chunk = ChunkPos::new(0, 0);
        for z in 0..WORLD_LAYERS {
            if z == WATER_LAYER {
                continue;
            }
            for y in (0..CHUNK_SIZE).step_by(3) {
                for x in (0..CHUNK_SIZE).step_by(2) {
                    assert_eq!(demo_world(chunk, x, y, z), flat_world(chunk, x, y, z));
                }
            }
        }
    }

    #[test]
    fn demo_world_lake_is_circular_and_centred() {
        let origin = ChunkPos::new(0, 0);
        // The lake centre (world 16,16) is water, one layer above the grass.
        assert_eq!(demo_world(origin, 16, 16, WATER_LAYER), Material::Water);
        assert_eq!(demo_world(origin, 16, 16, WATER_LAYER - 1), Material::Grass);

        // Near the centre is water; the far corner of the chunk is outside the
        // radius and stays Air.
        assert_eq!(demo_world(origin, 8, 16, WATER_LAYER), Material::Water);
        assert_eq!(demo_world(origin, 0, 0, WATER_LAYER), Material::Air);

        // The lake is localised: far-away chunks have no water.
        let far = ChunkPos::new(10, 10);
        assert_eq!(demo_world(far, 16, 16, WATER_LAYER), Material::Air);
    }

    #[test]
    fn demo_world_is_deterministic() {
        let chunk = ChunkPos::new(-3, 7);
        for z in 0..WORLD_LAYERS {
            for y in (0..CHUNK_SIZE).step_by(5) {
                for x in (0..CHUNK_SIZE).step_by(4) {
                    assert_eq!(demo_world(chunk, x, y, z), demo_world(chunk, x, y, z));
                }
            }
        }
    }
}
