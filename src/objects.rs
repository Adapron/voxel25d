//! CPU-side objects: placed objects and the registry of object types.
//!
//! A placed object is its type, position and rotation. Each object type's voxel
//! shape is generated once by a builder in [`crate::object_defs`] and cached in
//! the registry, then uploaded once to the GPU as the immutable source that
//! every placed instance resamples into its own rotated volume each frame. The
//! CPU never stores a copy of the world or of placed objects' voxels.

use std::collections::VecDeque;

use glam::{IVec3, Quat, Vec2, Vec3};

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
    /// diagonally get a diagonal normal. Fully enclosed voxels inherit the
    /// normal of the nearest exposed voxel: the 2.5D projection lets interior
    /// voxels peek out around an object's silhouette, so they must shade like
    /// the surface above them instead of falling back to a flat `+z`.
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

    /// Side of the smallest cube that holds the template under any rotation.
    ///
    /// Rotation happens on the GPU by resampling the template into a cube of
    /// this size (the template's space diagonal rounded up), so the same volume
    /// allocation serves every orientation.
    pub fn rotation_extent(&self) -> u32 {
        let [w, h, l] = self.size;
        let w = f64::from(w);
        let h = f64::from(h);
        let l = f64::from(l);
        (w * w + h * h + l * l).sqrt().ceil().max(1.0) as u32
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
///
/// Exposed voxels use the 26-neighbourhood average. A fully enclosed voxel has
/// no open neighbour, so a flat `+z` fallback would shade it unlike the surface
/// around it; that is visible because the 2.5D projection draws every layer at
/// its own scale, letting interior voxels peek out at the silhouette. Instead we
/// flood the nearest exposed voxel's normal inward, so subsurface voxels shade
/// as a continuation of the surface they sit under. The template is uploaded
/// once and the GPU rotation pass rotates these normals with the rest of the
/// volume.
fn template_normals(size: [u32; 3], voxels: &[u32]) -> Vec<[f32; 3]> {
    let [width, height, layers] = size;
    let (w, h, l) = (width as i32, height as i32, layers as i32);
    let air = Material::Air.id() as u32;
    let index_of = |p: IVec3| ((p.z * h + p.y) * w + p.x) as usize;
    let open_at = |p: IVec3| {
        p.x < 0
            || p.y < 0
            || p.z < 0
            || p.x >= w
            || p.y >= h
            || p.z >= l
            || voxels[index_of(p)] == air
    };
    let coords_of = |index: usize| {
        let x = (index as u32 % width) as i32;
        let y = ((index as u32 / width) % height) as i32;
        let z = (index as u32 / (width * height)) as i32;
        IVec3::new(x, y, z)
    };

    let mut computed = vec![normals::UP; voxels.len()];
    let mut filled = vec![false; voxels.len()];
    let mut frontier = VecDeque::new();

    // Seed with every solid voxel that touches open space (26-neighbourhood), so
    // diagonal-only exposure still gets a real diagonal normal.
    for (index, &material) in voxels.iter().enumerate() {
        if material == air {
            continue;
        }
        let centre = coords_of(index);
        let mut exposed = false;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    if open_at(centre + IVec3::new(dx, dy, dz)) {
                        exposed = true;
                    }
                }
            }
        }
        if exposed {
            computed[index] = normals::open_direction_normal(centre, open_at);
            filled[index] = true;
            frontier.push_back(index);
        }
    }

    // Flood the nearest seed's normal into enclosed voxels. Seeds are visited in
    // index order and the frontier expands over face neighbours, so the result is
    // deterministic.
    while let Some(index) = frontier.pop_front() {
        let normal = computed[index];
        let centre = coords_of(index);
        for step in [
            IVec3::X,
            IVec3::NEG_X,
            IVec3::Y,
            IVec3::NEG_Y,
            IVec3::Z,
            IVec3::NEG_Z,
        ] {
            let neighbour = centre + step;
            if neighbour.x < 0
                || neighbour.y < 0
                || neighbour.z < 0
                || neighbour.x >= w
                || neighbour.y >= h
                || neighbour.z >= l
            {
                continue;
            }
            let neighbour_index = index_of(neighbour);
            if filled[neighbour_index] || voxels[neighbour_index] == air {
                continue;
            }
            filled[neighbour_index] = true;
            computed[neighbour_index] = normal;
            frontier.push_back(neighbour_index);
        }
    }

    computed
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

    /// Side of the cube the renderer resamples this type into when rotated.
    pub fn rotation_extent(self) -> u32 {
        self.template().rotation_extent()
    }
}

/// A placed object. The CPU stores only its type, position, rotation and
/// whether it receives shadows; the rotated voxel layers are generated on the
/// GPU every frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub kind: ObjectType,
    /// `x, y` are the object's minimum corner in world voxel coordinates;
    /// `z` is the base world layer (rounded to a layer on upload).
    pub position: Vec3,
    /// Orientation of the object about its centre. Identity for an unrotated
    /// object.
    pub rotation: Quat,
    /// Whether the object samples shadows. When `false` every voxel is lit
    /// (directional shading from its normal still applies) while the object
    /// keeps casting shadows onto everything else.
    pub receives_shadows: bool,
}

/// A rotation with non-finite or near-zero length is replaced by identity so a
/// bad value can never reach the GPU transform.
fn sanitised_rotation(rotation: Quat) -> Quat {
    if rotation.is_finite() && rotation.length_squared() > 1e-12 {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    }
}

impl Object {
    pub fn new(kind: ObjectType, position: Vec3) -> Self {
        Self {
            kind,
            position,
            rotation: Quat::IDENTITY,
            receives_shadows: true,
        }
    }

    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = sanitised_rotation(rotation);
        self
    }

    /// Sets whether this object receives shadows. Builders start with shadow
    /// reception enabled.
    pub fn with_receives_shadows(mut self, receives_shadows: bool) -> Self {
        self.receives_shadows = receives_shadows;
        self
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

    /// Side of the cube volume generated for this object's current rotation.
    pub fn rotated_extent(&self) -> u32 {
        self.kind.rotation_extent()
    }

    /// World-space minimum corner `(x, y)` of the rotated cube volume. It is
    /// centred on the unrotated object's centre so the object does not drift
    /// when it turns.
    pub fn rotated_origin(&self) -> Vec2 {
        let [width, height, _] = self.kind.dimensions();
        let extent = self.rotated_extent() as f32;
        Vec2::new(
            self.position.x + width as f32 * 0.5 - extent * 0.5,
            self.position.y + height as f32 * 0.5 - extent * 0.5,
        )
    }

    /// World layer of local layer 0 in the rotated cube volume. Rounded so the
    /// cube is centred on the unrotated object's centre.
    pub fn rotated_base_layer(&self) -> u32 {
        let extent = self.rotated_extent();
        let [_, _, layers] = self.kind.dimensions();
        if !self.position.z.is_finite() {
            return 0;
        }
        let centred = self.position.z + layers as f32 * 0.5 - extent as f32 * 0.5;
        let max_base = WORLD_LAYERS.saturating_sub(extent) as f32;
        centred.round().clamp(0.0, max_base) as u32
    }

    /// Highest world layer occupied by this object's rotated volume, inclusive.
    pub fn top_layer(&self) -> u32 {
        (self.rotated_base_layer() + self.rotated_extent() - 1).min(WORLD_LAYERS - 1)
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

    /// Sets the base layer of object `index`, clamped so the whole rotated
    /// volume stays inside the layer stack. Returns the applied layer, or `None`
    /// if `index` is out of range.
    pub fn set_base_layer(&mut self, index: usize, layer: u32) -> Option<u32> {
        let object = self.objects.get_mut(index)?;
        let max_base = WORLD_LAYERS.saturating_sub(object.rotated_extent());
        let layer = layer.min(max_base);
        object.position.z = layer as f32;
        self.mark_dirty();
        Some(layer)
    }

    /// Sets object `index`'s orientation, returning the sanitised rotation.
    /// Returns `None` if `index` is out of range.
    pub fn set_rotation(&mut self, index: usize, rotation: Quat) -> Option<Quat> {
        let object = self.objects.get_mut(index)?;
        let rotation = sanitised_rotation(rotation);
        if object.rotation != rotation {
            object.rotation = rotation;
            self.mark_dirty();
        }
        Some(rotation)
    }

    /// Composes `delta` onto object `index`'s orientation. Returns the new
    /// rotation, or `None` if `index` is out of range.
    pub fn rotate(&mut self, index: usize, delta: Quat) -> Option<Quat> {
        let current = self.objects.get(index)?.rotation;
        self.set_rotation(index, current * delta)
    }

    /// Moves object `index` by `delta` layers, clamped to the layer stack.
    pub fn nudge_layer(&mut self, index: usize, delta: i32) -> Option<u32> {
        let current = self.objects.get(index)?.base_layer();
        let target = (i64::from(current) + i64::from(delta)).clamp(0, i64::from(u32::MAX)) as u32;
        self.set_base_layer(index, target)
    }

    /// Sets whether object `index` receives shadows. Returns the new value, or
    /// `None` if `index` is out of range. The object still casts shadows.
    pub fn set_receives_shadows(&mut self, index: usize, receives: bool) -> Option<bool> {
        let changed = {
            let object = self.objects.get_mut(index)?;
            let changed = object.receives_shadows != receives;
            object.receives_shadows = receives;
            changed
        };
        if changed {
            self.mark_dirty();
        }
        Some(receives)
    }

    /// Flips whether object `index` receives shadows. Returns the new value, or
    /// `None` if `index` is out of range.
    pub fn toggle_receives_shadows(&mut self, index: usize) -> Option<bool> {
        let receives = self.objects.get(index)?.receives_shadows;
        self.set_receives_shadows(index, !receives)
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
                    // Fully enclosed voxels inherit a nearby surface normal;
                    // they are only visible through the 2.5D layer parallax.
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
    fn enclosed_voxels_inherit_the_nearest_surface_normal() {
        // A solid 5x5x5 block: only the boundary is exposed. Interior voxels are
        // one step under a face and must adopt that face's normal, so a rotated
        // object's visible subsurface voxels shade like the surface around them.
        let orb = Material::Orb.id() as u32;
        let block = ObjectTemplate::new([5, 5, 5], vec![orb; 125]);
        let close = |a: [f32; 3], b: [f32; 3]| {
            (glam::Vec3::from_array(a) - glam::Vec3::from_array(b)).length() < 1e-5
        };
        assert!(close(block.normal(3, 2, 2), [1.0, 0.0, 0.0]), "+x interior");
        assert!(
            close(block.normal(1, 2, 2), [-1.0, 0.0, 0.0]),
            "-x interior"
        );
        assert!(close(block.normal(2, 2, 3), [0.0, 0.0, 1.0]), "+z interior");
        assert!(
            close(block.normal(2, 2, 1), [0.0, 0.0, -1.0]),
            "-z interior"
        );

        // Every solid voxel now carries a unit normal; Air keeps the fallback.
        let air = Material::Air.id() as u32;
        for z in 0..5 {
            for y in 0..5 {
                for x in 0..5 {
                    let normal = block.normal(x, y, z);
                    assert!(
                        (glam::Vec3::from_array(normal).length() - 1.0).abs() < 1e-4,
                        "non-unit normal at ({x}, {y}, {z}): {normal:?}"
                    );
                    assert_eq!(block.voxel(x, y, z), orb);
                }
            }
        }
        let mut with_air = vec![orb; 125];
        with_air[0] = air;
        let hollow = ObjectTemplate::new([5, 5, 5], with_air);
        assert_eq!(hollow.normal(0, 0, 0), normals::UP);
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
    fn rotation_extent_covers_the_template_diagonal() {
        for kind in ObjectType::all() {
            let [w, h, l] = kind.dimensions();
            let extent = kind.rotation_extent();
            assert!(extent >= w.max(h).max(l));
            let diagonal = ((w * w + h * h + l * l) as f64).sqrt();
            assert!(f64::from(extent) >= diagonal);
            assert!(f64::from(extent) < diagonal + 1.0);
        }
    }

    #[test]
    fn rotated_volume_is_centred_on_the_object() {
        let kind = sphere();
        let object = Object::new(kind, Vec3::new(10.0, 20.0, 30.0));
        let [w, h, l] = kind.dimensions();
        let extent = kind.rotation_extent() as f32;
        let origin = object.rotated_origin();
        // The cube's centre matches the unrotated object's centre in x and y.
        assert!((origin.x + extent * 0.5 - (10.0 + w as f32 * 0.5)).abs() < 1e-5);
        assert!((origin.y + extent * 0.5 - (20.0 + h as f32 * 0.5)).abs() < 1e-5);
        // And on the layer axis, up to the one-layer rounding.
        let centre = object.rotated_base_layer() as f32 + extent * 0.5;
        assert!((centre - (30.0 + l as f32 * 0.5)).abs() <= 0.5 + 1e-5);
    }

    #[test]
    fn rotation_setters_sanitise_and_bump_the_revision() {
        let mut world = ObjectWorld::new();
        let index = world.add(Object::new(sphere(), Vec3::ZERO));

        let start = world.revision();
        let applied = world
            .set_rotation(index, Quat::from_axis_angle(Vec3::X, 0.5))
            .expect("object exists");
        assert!((applied.length() - 1.0).abs() < 1e-5);
        assert_ne!(world.revision(), start);

        // Re-applying the same rotation does not dirty the world.
        let steady = world.revision();
        world.set_rotation(index, applied);
        assert_eq!(world.revision(), steady);

        // A degenerate rotation becomes identity.
        let identity = world
            .set_rotation(index, Quat::from_array([0.0, 0.0, 0.0, 0.0]))
            .expect("object exists");
        assert_eq!(identity, Quat::IDENTITY);
        assert_eq!(world.objects()[index].rotation, Quat::IDENTITY);

        assert_eq!(world.set_rotation(9, Quat::IDENTITY), None);
        assert_eq!(world.rotate(9, Quat::IDENTITY), None);
    }

    #[test]
    fn shadow_reception_defaults_on_and_toggles() {
        let mut world = ObjectWorld::new();
        let index = world.add(Object::new(sphere(), Vec3::ZERO));
        assert!(world.objects()[index].receives_shadows);
        assert!(
            !Object::new(sphere(), Vec3::ZERO)
                .with_receives_shadows(false)
                .receives_shadows
        );

        let after_add = world.revision();
        assert_eq!(world.toggle_receives_shadows(index), Some(false));
        assert!(!world.objects()[index].receives_shadows);
        assert_ne!(world.revision(), after_add);

        let after_toggle = world.revision();
        assert_eq!(world.set_receives_shadows(index, false), Some(false));
        assert_eq!(world.revision(), after_toggle, "unchanged value is a no-op");

        assert_eq!(world.toggle_receives_shadows(index), Some(true));
        assert!(world.objects()[index].receives_shadows);
        assert_eq!(world.toggle_receives_shadows(9), None);
        assert_eq!(world.set_receives_shadows(9, false), None);
    }

    #[test]
    fn rotations_compose() {
        let mut world = ObjectWorld::new();
        let index = world.add(Object::new(sphere(), Vec3::ZERO));
        let initial = world.objects()[index].rotation;
        let delta = Quat::from_axis_angle(Vec3::Y, 0.25);
        let composed = world.rotate(index, delta).expect("object exists");
        assert_eq!(composed, initial * delta);
    }

    #[test]
    fn object_base_layer_is_sanitised() {
        let o = Object::new(sphere(), Vec3::new(0.0, 0.0, 12.6));
        assert_eq!(o.base_layer(), 13);
        assert_eq!(
            o.top_layer(),
            o.rotated_base_layer() + sphere().rotation_extent() - 1
        );
        assert_eq!(o.rotated_extent(), sphere().rotation_extent());

        let nan = Object::new(sphere(), Vec3::new(0.0, 0.0, f32::NAN));
        assert_eq!(nan.base_layer(), 0);
        assert_eq!(nan.rotated_base_layer(), 0);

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

        let top = WORLD_LAYERS - sphere().rotation_extent();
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
