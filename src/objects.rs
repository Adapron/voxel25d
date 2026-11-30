//! CPU-side objects: placed objects and the registry of object types.
//!
//! A placed object is only its type plus a position. Each object type's voxel
//! shape is generated once by a builder in [`crate::object_defs`] and cached in
//! the registry, then uploaded once to the GPU and shared by every instance of
//! that type. The CPU never stores a copy of the world or of placed objects'
//! voxels.

use glam::{IVec3, Vec3};

use crate::normals;
use crate::object_defs;
use crate::world::{Material, WORLD_LAYERS};

/// A precomputed object shape, ready to be uploaded as one texture.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectTemplate {
    /// Local extent `[width, height, layer_count]`.
    pub size: [u32; 3],
    /// Material ids, `x` fastest, then `y`, then local layer.
    pub voxels: Vec<u32>,
    /// Per-voxel surface normal, same order as `voxels`. Computed during
    /// generation from the 26-neighbourhood, so voxels exposed only
    /// diagonally get a diagonal normal and enclosed ones fall back to `+z`.
    pub normals: Vec<[f32; 3]>,
    /// Tight `[min_x, min_y, max_x, max_y]` (max exclusive) per local layer.
    /// Empty layers are `[width, height, 0, 0]` so the renderer culls them.
    pub bounds: Vec<[u32; 4]>,
}

impl ObjectTemplate {
    /// Builds a template from a voxel mask, deriving the per-layer bounds and
    /// the per-voxel surface normals.
    pub fn new(size: [u32; 3], voxels: Vec<u32>) -> Self {
        let [width, height, layers] = size;
        assert_eq!(
            voxels.len(),
            (width * height * layers) as usize,
            "voxel mask must match the template size"
        );
        let bounds = layer_bounds(size, &voxels);
        let normals = template_normals(size, &voxels);
        Self {
            size,
            voxels,
            normals,
            bounds,
        }
    }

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

    /// Surface normal at a local voxel, or `+z` when out of range.
    pub fn normal(&self, x: u32, y: u32, z: u32) -> [f32; 3] {
        if x >= self.size[0] || y >= self.size[1] || z >= self.size[2] {
            return normals::UP;
        }
        let index = ((z * self.size[1] + y) * self.size[0] + x) as usize;
        self.normals.get(index).copied().unwrap_or(normals::UP)
    }
}

/// Tight non-Air bounding box per local layer.
fn layer_bounds(size: [u32; 3], voxels: &[u32]) -> Vec<[u32; 4]> {
    let [width, height, layers] = size;
    let mut bounds = vec![[width, height, 0, 0]; layers as usize];
    for z in 0..layers {
        for y in 0..height {
            for x in 0..width {
                let index = ((z * height + y) * width + x) as usize;
                if voxels[index] == Material::Air.id() as u32 {
                    continue;
                }
                let b = &mut bounds[z as usize];
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x + 1);
                b[3] = b[3].max(y + 1);
            }
        }
    }
    bounds
}

/// Per-voxel normals for an object template. The template floats in air, so
/// neighbours outside its local extent count as open.
fn template_normals(size: [u32; 3], voxels: &[u32]) -> Vec<[f32; 3]> {
    let [width, height, layers] = size;
    let (w, h, l) = (width as i32, height as i32, layers as i32);
    voxels
        .iter()
        .enumerate()
        .map(|(index, &material)| {
            if material == Material::Air.id() as u32 {
                return normals::UP;
            }
            let x = (index as u32 % width) as i32;
            let y = ((index as u32 / width) % height) as i32;
            let z = (index as u32 / (width * height)) as i32;
            normals::open_direction_normal(IVec3::new(x, y, z), |p: IVec3| {
                if p.x < 0 || p.y < 0 || p.z < 0 || p.x >= w || p.y >= h || p.z >= l {
                    return true;
                }
                let index = ((p.z * h + p.y) * w + p.x) as usize;
                voxels[index] == Material::Air.id() as u32
            })
        })
        .collect()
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
    revision: u64,
}

impl ObjectWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an object and returns its index.
    pub fn add(&mut self, object: Object) -> usize {
        self.objects.push(object);
        self.mark_dirty();
        self.objects.len() - 1
    }

    pub fn objects(&self) -> &[Object] {
        &self.objects
    }

    /// Mutable access to the placed objects. Marks the set dirty because the
    /// caller may change positions.
    pub fn objects_mut(&mut self) -> &mut [Object] {
        self.mark_dirty();
        &mut self.objects
    }

    /// Monotonic counter bumped on every mutation, so the renderer can skip
    /// rebuilding derived data (such as the shadow caster grid).
    pub fn revision(&self) -> u64 {
        self.revision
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
        self.mark_dirty();
        Some(layer)
    }

    /// Moves object `index` by `delta` layers, clamped to the layer stack.
    pub fn nudge_layer(&mut self, index: usize, delta: i32) -> Option<u32> {
        let current = self.objects.get(index)?.base_layer();
        let target = (i64::from(current) + i64::from(delta)).clamp(0, i64::from(u32::MAX)) as u32;
        self.set_base_layer(index, target)
    }

    fn mark_dirty(&mut self) {
        self.revision = self.revision.wrapping_add(1);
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
            assert_eq!(template.normals.len(), template.voxels.len());
            assert_eq!(template.bounds.len(), layers as usize);
            for bounds in &template.bounds {
                assert!(bounds[0] <= width && bounds[1] <= height);
                assert!(bounds[2] <= width && bounds[3] <= height);
            }
            for (voxel, normal) in template.voxels.iter().zip(&template.normals) {
                assert!(
                    (glam::Vec3::from_array(*normal).length() - 1.0).abs() < 1e-4,
                    "{} has a non-unit normal",
                    kind.name()
                );
                if *voxel == Material::Air.id() as u32 {
                    assert_eq!(*normal, normals::UP);
                }
            }
        }
    }

    #[test]
    fn mutations_bump_the_revision() {
        let kind = ObjectType::from_name("cube").expect("cube must be registered");
        let mut world = ObjectWorld::new();
        let start = world.revision();
        let index = world.add(Object::new(kind, Vec3::new(0.0, 0.0, 64.0)));
        assert_ne!(world.revision(), start);

        let after_add = world.revision();
        world.set_base_layer(index, 40);
        assert_ne!(world.revision(), after_add);

        let after_layer = world.revision();
        world.objects_mut();
        assert_ne!(world.revision(), after_layer);
    }

    #[test]
    fn cube_face_normals_point_along_their_axes() {
        let cube = ObjectType::from_name("cube")
            .expect("cube must be registered")
            .template();
        let side = cube.size[0];
        let mid = side / 2;
        let close = |a: [f32; 3], b: [f32; 3]| {
            (glam::Vec3::from_array(a) - glam::Vec3::from_array(b)).length() < 1e-5
        };
        assert!(close(cube.normal(mid, mid, side - 1), normals::UP), "top");
        assert!(close(cube.normal(mid, mid, 0), [0.0, 0.0, -1.0]), "bottom");
        assert!(close(cube.normal(0, mid, mid), [-1.0, 0.0, 0.0]), "-x side");
        assert!(
            close(cube.normal(side - 1, mid, mid), [1.0, 0.0, 0.0]),
            "+x side"
        );
    }

    #[test]
    fn sphere_surface_normals_point_outward() {
        let template = sphere().template();
        let d = template.size[0] as f32;
        let centre = glam::Vec3::splat(d * 0.5);
        let air = Material::Air.id() as u32;
        for z in 0..template.size[2] {
            for y in 0..template.size[1] {
                for x in 0..template.size[0] {
                    if template.voxel(x, y, z) == air {
                        continue;
                    }
                    // Enclosed voxels fall back to +z and are never visible.
                    let mut exposed = false;
                    for (dx, dy, dz) in [
                        (1i32, 0i32, 0i32),
                        (-1, 0, 0),
                        (0, 1, 0),
                        (0, -1, 0),
                        (0, 0, 1),
                        (0, 0, -1),
                    ] {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        let nz = z as i32 + dz;
                        if nx < 0
                            || ny < 0
                            || nz < 0
                            || template.voxel(nx as u32, ny as u32, nz as u32) == air
                        {
                            exposed = true;
                        }
                    }
                    if !exposed {
                        continue;
                    }
                    let radial =
                        glam::Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) - centre;
                    if radial.length_squared() < 1e-6 {
                        continue;
                    }
                    let normal = glam::Vec3::from_array(template.normal(x, y, z));
                    assert!(
                        normal.dot(radial.normalize()) > 0.0,
                        "normal at ({x}, {y}, {z}) points inward: n={normal:?} radial={radial:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn diagonal_only_exposure_gets_a_diagonal_normal() {
        // A 3x3x3 block with one corner removed: the centre voxel has every face
        // neighbour solid and is only diagonally adjacent to open space.
        let orb = Material::Orb.id() as u32;
        let mut voxels = vec![orb; 27];
        voxels[26] = Material::Air.id() as u32;
        let template = ObjectTemplate::new([3, 3, 3], voxels);
        let normal = glam::Vec3::from_array(template.normal(1, 1, 1));
        let expected = 1.0 / 3.0f32.sqrt();
        assert!(
            (normal - glam::Vec3::splat(expected)).length() < 1e-5,
            "{normal:?}"
        );
    }

    #[test]
    fn template_rejects_mismatched_sizes() {
        assert!(std::panic::catch_unwind(|| ObjectTemplate::new([2, 2, 2], vec![0; 7])).is_err());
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
