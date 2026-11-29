//! Materials and the deterministic demo world.
//!
//! The world is never stored on the CPU as a grid. [`demo_material`] is a pure
//! function of `(x, y, z)`; the renderer evaluates it one layer at a time while
//! uploading to the GPU and then drops the scratch buffer.

/// World width in voxels (x).
pub const WORLD_W: u32 = 96 * 2;
/// World depth in voxels (y).
pub const WORLD_H: u32 = 96 * 2;
/// Number of stacked layers (z).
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
// Demo world
// ---------------------------------------------------------------------------

type Rect = (i32, i32, i32, i32); // x0, y0, x1, y1 (exclusive)

const VOID: Rect = (60, 20, 76, 34); // hole through every layer
const LAKE_CENTRE: (i32, i32) = (24, 70);
const LAKE_RADIUS: i32 = 13;
const PLATEAU: Rect = (66, 58, 92, 90);
const DESERT: Rect = (4, 4, 28, 30);
const GRID_PAD: Rect = (4, 36, 32, 58);
const PYRAMID_CENTRE: (i32, i32) = (46, 48);
const TOWER: Rect = (72, 40, 76, 44);
const ARCH_SPAN: Rect = (54, 24, 82, 30);
const FLOATING_PLATFORM: Rect = (14, 62, 34, 80);

fn inside(r: Rect, x: i32, y: i32) -> bool {
    x >= r.0 && x < r.2 && y >= r.1 && y < r.3
}

/// Height (number of solid terrain layers) of the column at `(x, y)`.
fn terrain_height(x: i32, y: i32) -> i32 {
    if inside(PLATEAU, x, y) {
        return 3;
    }
    let dist = (x - PYRAMID_CENTRE.0)
        .abs()
        .max((y - PYRAMID_CENTRE.1).abs());
    if dist < 18 {
        1 + (18 - dist) // stepped pyramid: 1..=7 layers
    } else {
        1
    }
}

fn terrain_top(x: i32, y: i32, height: i32) -> Material {
    let (dx, dy) = (x - LAKE_CENTRE.0, y - LAKE_CENTRE.1);
    if height == 1 && dx * dx + dy * dy < LAKE_RADIUS * LAKE_RADIUS {
        Material::Water
    } else if inside(PLATEAU, x, y) {
        Material::Stone
    } else if inside(DESERT, x, y) {
        Material::Dirt
    } else if inside(GRID_PAD, x, y) && (x % 4 == 0 || y % 4 == 0) {
        Material::Stone // regular lines: a pattern for judging pixel stability
    } else {
        Material::Grass
    }
}

fn structure(x: i32, y: i32, z: i32) -> Option<Material> {
    // Striped tower: alternating stone/dirt layers, rising to layer 10.
    if inside(TOWER, x, y) && z <= 10 {
        return Some(if z % 2 == 0 {
            Material::Stone
        } else {
            Material::Dirt
        });
    }
    // Arch/bridge: two pillars and a slab at layer 8 spanning the void.
    if inside(ARCH_SPAN, x, y) {
        let pillar = x < ARCH_SPAN.0 + 2 || x >= ARCH_SPAN.2 - 2;
        if z == 8 {
            return Some(Material::Dirt);
        }
        if pillar && (1..8).contains(&z) {
            return Some(Material::Stone);
        }
    }
    // Floating slab above the lake at layer 4.
    if inside(FLOATING_PLATFORM, x, y) && z == 4 {
        return Some(Material::Stone);
    }
    None
}

/// Material of the voxel at integer coordinates `(x, y, z)`. Pure and deterministic.
pub fn demo_material(x: u32, y: u32, z: u32) -> Material {
    let (x, y, z) = (x as i32, y as i32, z as i32);

    if let Some(m) = structure(x, y, z) {
        return m;
    }
    if inside(VOID, x, y) {
        return Material::Air;
    }
    let height = terrain_height(x, y);
    if z >= height {
        Material::Air
    } else if z == height - 1 {
        terrain_top(x, y, height)
    } else if z + 3 >= height {
        Material::Dirt
    } else {
        Material::Stone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_is_deterministic() {
        for z in 0..WORLD_LAYERS {
            for y in (0..WORLD_H).step_by(7) {
                for x in (0..WORLD_W).step_by(5) {
                    assert_eq!(demo_material(x, y, z), demo_material(x, y, z));
                }
            }
        }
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
    fn demo_contains_every_material_and_empty_space() {
        let mut seen = [false; MATERIAL_SLOTS];
        for z in 0..WORLD_LAYERS {
            for y in 0..WORLD_H {
                for x in 0..WORLD_W {
                    seen[demo_material(x, y, z).id() as usize] = true;
                }
            }
        }
        for m in Material::ALL {
            assert!(seen[m.id() as usize], "{m:?} missing from demo world");
        }
    }
}
