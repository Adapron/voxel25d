//! Materials and chunk layout for the GPU-generated world.
//!
//! The world is an infinite plane tiled with chunks. Voxel material ids are
//! generated on the GPU by the Perlin-noise compute shader in
//! `shaders/terrain.wgsl`, so voxel data never lives on the CPU. This module
//! only defines the shared material ids/palette and the chunk geometry.

/// Voxels per chunk along each horizontal axis.
pub const CHUNK_SIZE: u32 = 32;
/// Number of stacked layers (z). Every chunk spans the full layer stack.
pub const WORLD_LAYERS: u32 = 120;
/// Maximum terrain height in voxels. Mirrors `MAX_HEIGHT` in
/// `shaders/terrain.wgsl`; layers above this are always Air and are culled on
/// the CPU.
pub const MAX_TERRAIN_HEIGHT: u32 = 60;

/// Number of material slots in the GPU palette.
pub const MATERIAL_SLOTS: usize = 8;

/// Opacity of the water surface. Between 0 (Air) and 1 (opaque), which marks it
/// as a transparent material rendered in the transparent pass.
pub const WATER_ALPHA: f32 = 0.4;

/// Material identifiers. These are stored in the GPU layer textures as `u32`.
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
    Orb = 5,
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
    pub const ALL: [Material; 6] = [
        Material::Air,
        Material::Grass,
        Material::Dirt,
        Material::Stone,
        Material::Water,
        Material::Orb,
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
            Material::Orb => solid([0.96, 0.76, 0.28], [0.86, 0.64, 0.20]),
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
// Chunks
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_draws_nothing_and_water_is_translucent() {
        assert_eq!(Material::Air.display().primary[3], 0.0);
        assert!(!Material::Air.is_transparent());

        let alpha = Material::Water.display().primary[3];
        assert!(alpha > 0.0 && alpha < 1.0, "{alpha}");
        assert_eq!(alpha, WATER_ALPHA);
        assert!(Material::Water.is_transparent());

        for m in [
            Material::Grass,
            Material::Dirt,
            Material::Stone,
            Material::Orb,
        ] {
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
    fn terrain_height_fits_the_layer_stack() {
        const {
            assert!(MAX_TERRAIN_HEIGHT < WORLD_LAYERS);
            // The per-layer origin table packs two origins per vec4.
            assert!(WORLD_LAYERS.is_multiple_of(2));
        }
    }
}
