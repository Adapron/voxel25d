//! CPU-side objects: a placed object is only its type plus a position.
//!
//! Every object type has a small, immutable voxel template (material ids per
//! local layer and a tight bounding box per layer). Templates are precomputed
//! once and uploaded once per type; instances of the same type share that GPU
//! texture. The CPU never stores a copy of the world or of placed objects'
//! voxels.

use glam::Vec3;

use crate::world::{Material, WORLD_LAYERS};

/// Diameter of the demo sphere in voxels.
pub const SPHERE_DIAMETER: u32 = 11;

/// The kinds of object that exist in the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectType {
    Sphere,
}

impl ObjectType {
    pub const ALL: [ObjectType; 1] = [ObjectType::Sphere];

    /// Local template extent: `[width, height, layer_count]`.
    pub fn dimensions(self) -> [u32; 3] {
        match self {
            ObjectType::Sphere => {
                let d = SPHERE_DIAMETER;
                [d, d, d]
            }
        }
    }

    /// Number of world layers this object spans.
    pub fn layer_count(self) -> u32 {
        self.dimensions()[2]
    }

    /// Precomputed voxel template for this type.
    ///
    /// This is deliberately cheap enough to build at startup and is meant to be
    /// called once per type (it allocates). Never call it per frame or per
    /// instance; the GPU keeps the uploaded copy and shares it.
    pub fn template(self) -> ObjectTemplate {
        match self {
            ObjectType::Sphere => sphere_template(),
        }
    }
}

/// A precomputed object shape, ready to be uploaded as one texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectTemplate {
    /// Local extent `[width, height, layer_count]`.
    pub size: [u32; 3],
    /// Material ids, `x` fastest, then `y`, then local layer.
    pub voxels: Vec<u32>,
    /// Tight `[min_x, min_y, max_x, max_y]` (max exclusive) per local layer.
    /// Empty layers start as a degenerate box so the renderer culls them.
    pub bounds: Vec<[u32; 4]>,
}

impl ObjectTemplate {
    pub fn layer_count(&self) -> u32 {
        self.size[2]
    }

    /// Material id at a local voxel, or `Air` when out of range.
    pub fn voxel(&self, x: u32, y: u32, z: u32) -> u32 {
        if x >= self.size[0] || y >= self.size[1] || z >= self.size[2] {
            return Material::Air.id() as u32;
        }
        let index = ((z * self.size[1] + y) * self.size[0] + x) as usize;
        self.voxels.get(index).copied().unwrap_or(0)
    }
}

fn sphere_template() -> ObjectTemplate {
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

/// A placed object. The CPU stores only its type and position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub kind: ObjectType,
    /// `x, y` are the object's minimum corner in world voxel coordinates;
    /// `z` is the base world layer (rounded to a layer on upload).
    pub position: Vec3,
}

impl Object {
    pub fn new(kind: ObjectType, position: Vec3) -> Self {
        Self { kind, position }
    }

    /// Base world layer, sanitised into `[0, WORLD_LAYERS - 1]`.
    pub fn base_layer(&self) -> u32 {
        if !self.position.z.is_finite() {
            return 0;
        }
        self.position
            .z
            .round()
            .clamp(0.0, (WORLD_LAYERS - 1) as f32) as u32
    }

    /// Highest world layer occupied by this object, inclusive.
    pub fn top_layer(&self) -> u32 {
        (self.base_layer() + self.kind.layer_count() - 1).min(WORLD_LAYERS - 1)
    }
}

/// The set of placed objects.
#[derive(Clone, Debug, Default)]
pub struct ObjectWorld {
    objects: Vec<Object>,
}

impl ObjectWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an object and returns its index.
    pub fn add(&mut self, object: Object) -> usize {
        self.objects.push(object);
        self.objects.len() - 1
    }

    pub fn objects(&self) -> &[Object] {
        &self.objects
    }

    pub fn objects_mut(&mut self) -> &mut [Object] {
        &mut self.objects
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    pub fn count_of(&self, kind: ObjectType) -> usize {
        self.objects.iter().filter(|o| o.kind == kind).count()
    }

    /// Sets the base layer of object `index`, clamped so the whole object stays
    /// inside the layer stack. Returns the applied layer, or `None` if `index`
    /// is out of range.
    pub fn set_base_layer(&mut self, index: usize, layer: u32) -> Option<u32> {
        let object = self.objects.get_mut(index)?;
        let max_base = WORLD_LAYERS.saturating_sub(object.kind.layer_count());
        let layer = layer.min(max_base);
        object.position.z = layer as f32;
        Some(layer)
    }

    /// Moves object `index` by `delta` layers, clamped to the layer stack.
    pub fn nudge_layer(&mut self, index: usize, delta: i32) -> Option<u32> {
        let current = self.objects.get(index)?.base_layer();
        let target = (i64::from(current) + i64::from(delta)).clamp(0, i64::from(u32::MAX)) as u32;
        self.set_base_layer(index, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_template_is_centered_and_closed() {
        let t = ObjectType::Sphere.template();
        assert_eq!(t.size, [SPHERE_DIAMETER; 3]);
        assert_eq!(
            t.voxels.len(),
            (SPHERE_DIAMETER * SPHERE_DIAMETER * SPHERE_DIAMETER) as usize
        );
        assert_eq!(t.bounds.len(), SPHERE_DIAMETER as usize);

        let c = SPHERE_DIAMETER / 2;
        assert_eq!(t.voxel(c, c, c), Material::Orb.id() as u32);
        assert_eq!(t.voxel(0, 0, 0), Material::Air.id() as u32);
        assert_eq!(
            t.voxel(
                SPHERE_DIAMETER - 1,
                SPHERE_DIAMETER - 1,
                SPHERE_DIAMETER - 1
            ),
            Material::Air.id() as u32
        );

        for (z, b) in t.bounds.iter().enumerate() {
            assert!(b[2] > b[0] && b[3] > b[1], "layer {z} empty: {b:?}");
            assert!(b[2] <= SPHERE_DIAMETER && b[3] <= SPHERE_DIAMETER);
            // Bounds are tight: recomputing them from the mask must match.
            let mut expected = [SPHERE_DIAMETER, SPHERE_DIAMETER, 0, 0];
            for y in 0..SPHERE_DIAMETER {
                for x in 0..SPHERE_DIAMETER {
                    if t.voxel(x, y, z as u32) == Material::Orb.id() as u32 {
                        expected[0] = expected[0].min(x);
                        expected[1] = expected[1].min(y);
                        expected[2] = expected[2].max(x + 1);
                        expected[3] = expected[3].max(y + 1);
                    }
                }
            }
            assert_eq!(*b, expected, "layer {z}");
        }
    }

    #[test]
    fn sphere_template_is_symmetric_and_only_uses_orb() {
        let t = ObjectType::Sphere.template();
        let d = SPHERE_DIAMETER;
        for z in 0..d {
            for y in 0..d {
                for x in 0..d {
                    let m = t.voxel(x, y, z);
                    assert!(m == Material::Air.id() as u32 || m == Material::Orb.id() as u32);
                    assert_eq!(m, t.voxel(d - 1 - x, y, z));
                    assert_eq!(m, t.voxel(x, d - 1 - y, z));
                    assert_eq!(m, t.voxel(x, y, d - 1 - z));
                }
            }
        }
    }

    #[test]
    fn object_base_layer_is_sanitised() {
        let o = Object::new(ObjectType::Sphere, Vec3::new(0.0, 0.0, 12.6));
        assert_eq!(o.base_layer(), 13);
        assert_eq!(o.top_layer(), 13 + ObjectType::Sphere.layer_count() - 1);

        let nan = Object::new(ObjectType::Sphere, Vec3::new(0.0, 0.0, f32::NAN));
        assert_eq!(nan.base_layer(), 0);

        let high = Object::new(ObjectType::Sphere, Vec3::new(0.0, 0.0, 10_000.0));
        assert_eq!(high.base_layer(), WORLD_LAYERS - 1);
        assert_eq!(high.top_layer(), WORLD_LAYERS - 1);
    }

    #[test]
    fn nudging_clamps_to_layer_stack() {
        let mut world = ObjectWorld::new();
        world.add(Object::new(ObjectType::Sphere, Vec3::ZERO));
        assert_eq!(world.nudge_layer(0, 5), Some(5));
        assert_eq!(world.objects()[0].base_layer(), 5);

        let top = WORLD_LAYERS - ObjectType::Sphere.layer_count();
        assert_eq!(world.nudge_layer(0, 1_000_000), Some(top));
        assert_eq!(world.nudge_layer(0, 1), Some(top));
        assert_eq!(world.nudge_layer(0, -1_000_000), Some(0));

        assert_eq!(world.nudge_layer(9, 1), None);
        assert_eq!(world.set_base_layer(9, 10), None);
    }
}
