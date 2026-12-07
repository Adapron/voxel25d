//! Procedural grass patches.
//!
//! A grass patch is a small voxel volume holding a handful of blades. Patches
//! are baked once at startup into a few reusable templates; the renderer
//! instances those templates across the terrain and animates each layer by
//! shearing its quad. The CPU owns only the templates (a few hundred voxels
//! each); world grass instances are scattered on the GPU per chunk.

use std::f32::consts::TAU;

use crate::objects::ObjectTemplate;
use crate::world::Material;

/// Number of baked patch templates. Each bunch is assembled from two of them.
pub const GRASS_TEMPLATES: usize = 4;
/// Layers a grass patch may occupy.
pub const GRASS_HEIGHT: u32 = 6;
/// Smallest and largest allowed patch footprint, in voxels.
pub const GRASS_MIN_PATCH_SIZE: u32 = 2;
pub const GRASS_MAX_PATCH_SIZE: u32 = 16;
pub const GRASS_DEFAULT_PATCH_SIZE: u32 = 4;
/// Fraction of patch slots that spawn a bunch when density is at its default.
pub const GRASS_DEFAULT_DENSITY: f32 = 0.35;
/// Fraction of a template's columns that contain a blade. Patch templates are
/// baked with a fixed internal fill; `GrassConfig::density` controls how many
/// patch slots are populated.
const GRASS_BLADE_FILL: f32 = 0.55;

/// Runtime grass settings, exposed as CLI flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassConfig {
    /// Footprint edge of one patch template, in world voxels.
    pub patch_size: u32,
    /// Fraction of patch slots in a chunk that spawn a grass bunch.
    pub density: f32,
}

impl Default for GrassConfig {
    fn default() -> Self {
        Self {
            patch_size: GRASS_DEFAULT_PATCH_SIZE,
            density: GRASS_DEFAULT_DENSITY,
        }
    }
}

impl GrassConfig {
    /// Clamps the settings into valid ranges. A non-finite density falls back
    /// to the default instead of disabling grass accidentally.
    pub fn sanitised(self) -> Self {
        let density = if self.density.is_finite() {
            self.density.clamp(0.0, 1.0)
        } else {
            GRASS_DEFAULT_DENSITY
        };
        Self {
            patch_size: self
                .patch_size
                .clamp(GRASS_MIN_PATCH_SIZE, GRASS_MAX_PATCH_SIZE),
            density,
        }
    }

    /// Number of patch slots along one chunk edge.
    pub fn slots_per_axis(self) -> u32 {
        crate::world::CHUNK_SIZE.div_ceil(self.patch_size)
    }
}

/// One baked patch template.
#[derive(Clone, Debug, PartialEq)]
pub struct GrassTemplate {
    /// Material/normal volume and per-layer bounds, ready to upload.
    pub template: ObjectTemplate,
    /// Deterministic seed used to grow the blades.
    pub seed: u32,
}

/// Builds every patch template for the given settings. The result is a pure
/// function of the settings: the same config always produces the same blades.
pub fn build_templates(config: GrassConfig) -> Vec<GrassTemplate> {
    let config = config.sanitised();
    (0..GRASS_TEMPLATES)
        .map(|index| {
            let seed = 0x9E37_79B9u32.wrapping_add((index as u32).wrapping_mul(0x85EB_CA77));
            GrassTemplate {
                template: build_template(config.patch_size, seed, index as u32),
                seed,
            }
        })
        .collect()
}

/// Builds one patch: a `size x size x GRASS_HEIGHT` volume of `Material::Grass`
/// blades. Each blade starts in its own column and leans in a hashed direction;
/// some are nearly straight, most are not.
fn build_template(size: u32, seed: u32, index: u32) -> ObjectTemplate {
    let air = Material::Air.id() as u32;
    let grass = Material::Grass.id() as u32;
    let dim = [size, size, GRASS_HEIGHT];
    let mut voxels = vec![air; (size * size * GRASS_HEIGHT) as usize];
    for y in 0..size {
        for x in 0..size {
            let h =
                hash_u32(seed ^ x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ index);
            if rand01(h) > GRASS_BLADE_FILL {
                continue;
            }

            let height = 3 + (rand01(hash_u32(h ^ 0x27D4_EB2F)) * (GRASS_HEIGHT - 2) as f32) as u32;
            let angle = rand01(hash_u32(h ^ 0x1656_67B1)) * TAU;
            let lean_roll = rand01(hash_u32(h ^ 0x2545_F491));
            let lean = if lean_roll < 0.15 {
                0.0
            } else {
                0.35 + lean_roll * 1.45
            };
            let (sin, cos) = angle.sin_cos();

            for layer in 0..height.min(GRASS_HEIGHT) {
                let t = if height <= 1 {
                    0.0
                } else {
                    layer as f32 / (height - 1) as f32
                };
                let bend = lean * t * t;
                let px = (x as f32 + cos * bend).round() as i32;
                let py = (y as f32 + sin * bend).round() as i32;
                if px < 0 || py < 0 || px >= size as i32 || py >= size as i32 {
                    continue;
                }
                let voxel = ((layer * size + py as u32) * size + px as u32) as usize;
                voxels[voxel] = grass;
            }
        }
    }

    // A patch template with no blades would be invisible and wastes an instance
    // slot; fall back to a single straight blade in the centre.
    if !voxels.contains(&grass) && size > 0 {
        let c = size / 2;
        for layer in 0..3.min(GRASS_HEIGHT) {
            let voxel = ((layer * size + c) * size + c) as usize;
            voxels[voxel] = grass;
        }
    }

    ObjectTemplate::new(dim, voxels)
}

/// Deterministic 32-bit integer hash (Wang-style avalanche) used for template
/// growth. No OS randomness, so a config always produces the same patches.
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// Uniform float in `[0, 1)` from a 32-bit hash.
fn rand01(hash: u32) -> f32 {
    (hash >> 8) as f32 / ((1u32 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(template: &ObjectTemplate) -> usize {
        template
            .voxels
            .iter()
            .filter(|&&v| v == Material::Grass.id() as u32)
            .count()
    }

    #[test]
    fn config_is_sanitised() {
        let c = GrassConfig {
            patch_size: 1,
            density: f32::NAN,
        }
        .sanitised();
        assert_eq!(c.patch_size, GRASS_MIN_PATCH_SIZE);
        assert_eq!(c.density, GRASS_DEFAULT_DENSITY);

        let c = GrassConfig {
            patch_size: 999,
            density: 2.0,
        }
        .sanitised();
        assert_eq!(c.patch_size, GRASS_MAX_PATCH_SIZE);
        assert_eq!(c.density, 1.0);
    }

    #[test]
    fn templates_are_deterministic() {
        let config = GrassConfig {
            patch_size: 5,
            density: 0.4,
        };
        assert_eq!(build_templates(config), build_templates(config));
        assert_eq!(build_templates(config).len(), GRASS_TEMPLATES);
    }

    #[test]
    fn templates_have_blades_and_valid_layers() {
        let config = GrassConfig::default();
        for template in build_templates(config) {
            assert_eq!(
                template.template.size,
                [config.patch_size, config.patch_size, GRASS_HEIGHT]
            );
            assert_eq!(
                template.template.voxels.len(),
                (config.patch_size * config.patch_size * GRASS_HEIGHT) as usize
            );
            assert!(solid(&template.template) > 0);
            assert_eq!(template.template.bounds.len(), GRASS_HEIGHT as usize);
        }
    }

    #[test]
    fn some_blades_lean() {
        // A leaning blade must widen the template's horizontal extent beyond a
        // single straight column. At least one template should show that.
        let config = GrassConfig {
            patch_size: 6,
            density: 0.5,
        };
        let leaning = build_templates(config).into_iter().any(|template| {
            template
                .template
                .bounds
                .iter()
                .any(|bounds| bounds[2] - bounds[0] > 1 || bounds[3] - bounds[1] > 1)
        });
        assert!(leaning);
    }

    #[test]
    fn slots_per_axis_covers_chunk() {
        for patch in GRASS_MIN_PATCH_SIZE..=GRASS_MAX_PATCH_SIZE {
            let config = GrassConfig {
                patch_size: patch,
                density: 1.0,
            };
            assert!(config.slots_per_axis() * patch >= crate::world::CHUNK_SIZE);
        }
    }
}
