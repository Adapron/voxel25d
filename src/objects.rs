//! CPU-side objects: placed objects and the registry of object types.
//!
//! A placed object is only its type plus a position. Each object type's voxel
//! shape is generated once by a builder in [`crate::object_defs`] and cached in
//! the registry, then uploaded once to the GPU and shared by every instance of
//! that type. The CPU never stores a copy of the world or of placed objects'
//! voxels.

use glam::Vec3;

use crate::object_defs;
use crate::world::{Material, WORLD_LAYERS};

/// A precomputed object shape, ready to be uploaded as one texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectTemplate {
    /// Local extent `[width, height, layer_count]`.
    pub size: [u32; 3],
    /// Material ids, `x` fastest, then `y`, then local layer.
    pub voxels: Vec<u32>,
    /// Tight `[min_x, min_y, max_x, max_y]` (max exclusive) per local layer.
    /// Empty layers are `[width, height, 0, 0]` so the renderer culls them.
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

/// Handle to a registered object type.
///
/// Handles can only come from [`ObjectType::all`] or [`ObjectType::from_name`],
/// so an `ObjectType` always resolves in the registry. Adding an object type
/// means adding a builder and an entry in [`crate::object_defs::DEFINITIONS`];
/// nothing here or in the renderer has to change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectType(usize);

impl ObjectType {
    /// Every registered object type.
    pub fn all() -> impl Iterator<Item = ObjectType> {
        (0..object_defs::registry().len()).map(ObjectType)
    }

    /// Resolves a registered name, e.g. `"sphere"`.
    pub fn from_name(name: &str) -> Option<ObjectType> {
        object_defs::registry()
            .iter()
            .position(|entry| entry.name == name)
            .map(ObjectType)
    }

    pub fn name(self) -> &'static str {
        object_defs::registry()[self.0].name
    }

    /// The type's generated template, cached for the process lifetime.
    pub fn template(self) -> &'static ObjectTemplate {
        &object_defs::registry()[self.0].template
    }

    /// Local extent `[width, height, layer_count]`.
    pub fn dimensions(self) -> [u32; 3] {
        self.template().size
    }

    /// Number of world layers this object spans.
    pub fn layer_count(self) -> u32 {
        self.template().layer_count()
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

    fn sphere() -> ObjectType {
        ObjectType::from_name(object_defs::SPHERE).expect("sphere must be registered")
    }

    #[test]
    fn every_definition_is_registered_and_well_formed() {
        let registry = object_defs::registry();
        assert_eq!(registry.len(), object_defs::DEFINITIONS.len());
        assert!(!registry.is_empty());

        let names: Vec<&str> = ObjectType::all().map(|kind| kind.name()).collect();
        assert_eq!(names.len(), registry.len());
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), registry.len(), "object names must be unique");

        for kind in ObjectType::all() {
            assert!(!kind.name().is_empty());
            let template = kind.template();
            let [width, height, layers] = kind.dimensions();
            assert_eq!(kind.layer_count(), layers);
            assert!(width > 0 && height > 0 && layers > 0, "{}", kind.name());
            assert_eq!(template.voxels.len(), (width * height * layers) as usize);
            assert_eq!(template.bounds.len(), layers as usize);
            for bounds in &template.bounds {
                assert!(bounds[0] <= width && bounds[1] <= height);
                assert!(bounds[2] <= width && bounds[3] <= height);
            }
        }
    }

    #[test]
    fn names_resolve_both_ways() {
        for kind in ObjectType::all() {
            assert_eq!(ObjectType::from_name(kind.name()), Some(kind));
        }
        assert_eq!(ObjectType::from_name("no-such-object"), None);
        assert_eq!(sphere().name(), object_defs::SPHERE);
    }

    #[test]
    fn object_base_layer_is_sanitised() {
        let o = Object::new(sphere(), Vec3::new(0.0, 0.0, 12.6));
        assert_eq!(o.base_layer(), 13);
        assert_eq!(o.top_layer(), 13 + sphere().layer_count() - 1);

        let nan = Object::new(sphere(), Vec3::new(0.0, 0.0, f32::NAN));
        assert_eq!(nan.base_layer(), 0);

        let high = Object::new(sphere(), Vec3::new(0.0, 0.0, 10_000.0));
        assert_eq!(high.base_layer(), WORLD_LAYERS - 1);
        assert_eq!(high.top_layer(), WORLD_LAYERS - 1);
    }

    #[test]
    fn nudging_clamps_to_layer_stack() {
        let mut world = ObjectWorld::new();
        world.add(Object::new(sphere(), Vec3::ZERO));
        assert_eq!(world.nudge_layer(0, 5), Some(5));
        assert_eq!(world.objects()[0].base_layer(), 5);

        let top = WORLD_LAYERS - sphere().layer_count();
        assert_eq!(world.nudge_layer(0, 1_000_000), Some(top));
        assert_eq!(world.nudge_layer(0, 1), Some(top));
        assert_eq!(world.nudge_layer(0, -1_000_000), Some(0));

        assert_eq!(world.nudge_layer(9, 1), None);
        assert_eq!(world.set_base_layer(9, 10), None);
    }

    #[test]
    fn placed_objects_are_grouped_by_type() {
        let mut world = ObjectWorld::new();
        let kind = sphere();
        world.add(Object::new(kind, Vec3::ZERO));
        world.add(Object::new(kind, Vec3::new(4.0, 4.0, 0.0)));
        assert_eq!(world.count_of(kind), 2);
        assert_eq!(world.len(), 2);
    }
}
