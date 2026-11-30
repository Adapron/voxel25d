//! Object type definitions: one builder per object shape plus the map that
//! registers them.
//!
//! To add an object type, write a `fn() -> ObjectTemplate` builder below and add
//! one [`ObjectDefinition`] to [`DEFINITIONS`]. The registry builds each
//! template once on first use, and the renderer derives everything else from
//! [`registry`]: names, sizes, layer counts, textures, bounds and draws.

use std::sync::OnceLock;

use glam::Vec3;

use crate::objects::ObjectTemplate;
use crate::world::Material;

/// Registered name of the demo sphere.
pub const SPHERE: &str = "sphere";

/// Diameter of the demo sphere in voxels.
pub const SPHERE_DIAMETER: u32 = 11;

/// One built registry entry: a registered name and its generated template.
pub struct ObjectEntry {
    pub name: &'static str,
    pub template: ObjectTemplate,
}

/// One object type definition: its registered name and the builder for its
/// template.
pub struct ObjectDefinition {
    pub name: &'static str,
    /// Builds the template. Called once per process by [`registry`].
    pub build: fn() -> ObjectTemplate,
}

/// Every object type the renderer knows about.
pub const DEFINITIONS: &[ObjectDefinition] = &[
    ObjectDefinition {
        name: SPHERE,
        build: sphere,
    },
    ObjectDefinition {
        name: "cube",

        build: || {
            let side = SPHERE_DIAMETER;
            let voxels = vec![Material::Orb.id() as u32; (side * side * side) as usize];
            let bounds = vec![[0, 0, side, side]; side as usize];

            ObjectTemplate {
                size: [side, side, side],
                voxels,
                bounds,
            }
        },
    },
    ObjectDefinition {
        name: "cylinder",
        build: || {
            let side = SPHERE_DIAMETER;
            let height = SPHERE_DIAMETER * 4;
            let mut voxels = vec![Material::Air.id() as u32; (side * side * height) as usize];
            let mut bounds = vec![[side, side, 0, 0]; height as usize];
            let radius_sq = (side as f32 * 0.5).powi(2);
            for z in 0..height {
                for y in 0..side {
                    for x in 0..side {
                        let offset = Vec3::new(
                            x as f32 + 0.5 - side as f32 * 0.5,
                            y as f32 + 0.5 - side as f32 * 0.5,
                            0.0,
                        );
                        if offset.length_squared() > radius_sq {
                            continue;
                        }
                        let index = ((z * side + y) * side + x) as usize;
                        voxels[index] = Material::Orb.id() as u32;
                        let b = &mut bounds[z as usize];
                        b[0] = b[0].min(x);
                        b[1] = b[1].min(y);
                        b[2] = b[2].max(x + 1);
                        b[3] = b[3].max(y + 1);
                    }
                }
            }

            ObjectTemplate {
                size: [side, side, height],
                voxels,
                bounds,
            }
        },
    },
];

/// The name -> generated-template map, built once on first use.
pub fn registry() -> &'static [ObjectEntry] {
    static REGISTRY: OnceLock<Vec<ObjectEntry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        DEFINITIONS
            .iter()
            .map(|definition| ObjectEntry {
                name: definition.name,
                template: (definition.build)(),
            })
            .collect()
    })
}

/// A solid sphere `SPHERE_DIAMETER` voxels across, made of [`Material::Orb`].
fn sphere() -> ObjectTemplate {
    let d = SPHERE_DIAMETER;
    let centre = d as f32 * 0.5;
    let radius_sq = centre * centre;
    let mut voxels = vec![Material::Air.id() as u32; (d * d * d) as usize];
    let mut bounds = vec![[d, d, 0, 0]; d as usize];

    for z in 0..d {
        for y in 0..d {
            for x in 0..d {
                let offset = Vec3::new(
                    x as f32 + 0.5 - centre,
                    y as f32 + 0.5 - centre,
                    z as f32 + 0.5 - centre,
                );
                if offset.length_squared() > radius_sq {
                    continue;
                }
                let index = ((z * d + y) * d + x) as usize;
                voxels[index] = Material::Orb.id() as u32;
                let b = &mut bounds[z as usize];
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x + 1);
                b[3] = b[3].max(y + 1);
            }
        }
    }

    ObjectTemplate {
        size: [d, d, d],
        voxels,
        bounds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn orb() -> u32 {
        Material::Orb.id() as u32
    }

    #[test]
    fn sphere_is_centered_and_closed() {
        let t = sphere();
        assert_eq!(t.size, [SPHERE_DIAMETER; 3]);
        assert_eq!(
            t.voxels.len(),
            (SPHERE_DIAMETER * SPHERE_DIAMETER * SPHERE_DIAMETER) as usize
        );
        assert_eq!(t.bounds.len(), SPHERE_DIAMETER as usize);

        let c = SPHERE_DIAMETER / 2;
        assert_eq!(t.voxel(c, c, c), orb());
        assert_eq!(t.voxel(0, 0, 0), Material::Air.id() as u32);
        assert_eq!(
            t.voxel(
                SPHERE_DIAMETER - 1,
                SPHERE_DIAMETER - 1,
                SPHERE_DIAMETER - 1
            ),
            Material::Air.id() as u32
        );
    }

    #[test]
    fn sphere_bounds_are_tight_on_every_layer() {
        let t = sphere();
        for (z, bounds) in t.bounds.iter().enumerate() {
            assert!(
                bounds[2] > bounds[0] && bounds[3] > bounds[1],
                "layer {z} is empty: {bounds:?}"
            );
            // Recomputing the box from the voxel mask must match.
            let mut expected = [SPHERE_DIAMETER, SPHERE_DIAMETER, 0, 0];
            for y in 0..SPHERE_DIAMETER {
                for x in 0..SPHERE_DIAMETER {
                    if t.voxel(x, y, z as u32) == orb() {
                        expected[0] = expected[0].min(x);
                        expected[1] = expected[1].min(y);
                        expected[2] = expected[2].max(x + 1);
                        expected[3] = expected[3].max(y + 1);
                    }
                }
            }
            assert_eq!(*bounds, expected, "layer {z}");
        }
    }

    #[test]
    fn sphere_is_symmetric_and_only_uses_orb() {
        let t = sphere();
        let d = SPHERE_DIAMETER;
        for z in 0..d {
            for y in 0..d {
                for x in 0..d {
                    let m = t.voxel(x, y, z);
                    assert!(m == Material::Air.id() as u32 || m == orb());
                    assert_eq!(m, t.voxel(d - 1 - x, y, z));
                    assert_eq!(m, t.voxel(x, d - 1 - y, z));
                    assert_eq!(m, t.voxel(x, y, d - 1 - z));
                }
            }
        }
    }

    #[test]
    fn registry_builds_every_definition_once() {
        let built = registry();
        assert_eq!(built.len(), DEFINITIONS.len());
        assert!(built.iter().any(|entry| entry.name == SPHERE));
        // Same backing storage on repeated calls.
        assert!(std::ptr::eq(built, registry()));
    }

    #[test]
    fn cylinder_uses_extended_height() {
        let cylinder = registry()
            .iter()
            .find(|entry| entry.name == "cylinder")
            .expect("cylinder must be registered");
        let height = SPHERE_DIAMETER * 4;

        assert_eq!(
            cylinder.template.size,
            [SPHERE_DIAMETER, SPHERE_DIAMETER, height]
        );
        assert_eq!(
            cylinder.template.voxels.len(),
            (SPHERE_DIAMETER * SPHERE_DIAMETER * height) as usize
        );
        assert_eq!(cylinder.template.bounds.len(), height as usize);
    }
}
