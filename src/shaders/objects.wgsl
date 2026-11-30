// Opaque object render pass.
//
// Objects are drawn after the terrain opaque pass and before the transparent
// pass, so the hardware depth buffer resolves occlusion against terrain and
// water blends over them. Each object instance contributes one quad per local
// layer; the fragment shader looks up that layer in the object type's shared
// material and normal textures and discards Air.
//
// Nothing per-instance is precomputed on the CPU except the position. The
// object type's voxel layers and per-layer bounds are uploaded once and shared
// by every instance of that type. The per-frame upload is one small instance
// record per object.
//
// The projection mirrors src/projection.rs exactly. Globals/layer origins and
// the projection helpers are duplicated from opaque.wgsl because WGSL has no
// `#include`.

const WORLD_LAYERS: u32 = 120u;
// Edge length of each material's cubic albedo block. Mirrors
// `MATERIAL_TEXTURE_SIZE` in src/textures.rs.
const TEXTURE_SIZE: u32 = 16u;
// Objects are drawn after terrain at the same layer; a tiny bias lets them win
// the tie without noticeably changing occlusion against neighbouring layers.
const DEPTH_BIAS: f32 = 2e-5;
// Fraction of the albedo kept where the surface faces away from the sun.
const AMBIENT: f32 = 0.35;

struct Globals {
    viewport: vec2<f32>,
    zoom: f32,
    focal: f32,
    camera_height: f32,
    near: f32,
    far: f32,
    layer_count: u32,
    layer_height: f32,
    fps: u32,
    show_normals: u32,
    _pad0: f32,
    sun_direction: vec3<f32>,
    _pad1: f32,
};

struct ObjectInstance {
    // World-space minimum corner (x, y) of the object's footprint.
    origin: vec2<f32>,
    // Base world layer of local layer 0.
    base_layer: u32,
    _padding: u32,
};

struct ObjectType {
    // Index of this type's first object in the instance array.
    object_start: u32,
    // Local layers per instance (also the instance grouping size).
    layer_count: u32,
    // Local footprint size (x, y), for texture bounds checks.
    size: vec2<u32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
// Opacity in `.a` per material id.
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 8>;
@group(0) @binding(2) var<uniform> layer_origins: array<vec4<f32>, 60>;
// [origin.xy, base_layer] per placed object, grouped by type.
@group(0) @binding(3) var<storage, read> object_instances: array<ObjectInstance>;
// One cubic albedo block per material, stacked along the depth axis.
@group(0) @binding(4) var material_textures: texture_3d<f32>;

// One texture, bounds table and normal texture per object type, shared by all
// its instances.
@group(1) @binding(0) var object_layers: texture_2d_array<u32>;
@group(1) @binding(1) var<uniform> object_type: ObjectType;
// Tight [min_x, min_y, max_x, max_y] (max exclusive) per local layer.
@group(1) @binding(2) var<storage, read> object_bounds: array<vec4<u32>>;
// Per-voxel surface normal, same layout as `object_layers`.
@group(1) @binding(3) var object_normals: texture_2d_array<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) layer: u32,
    @location(1) @interpolate(flat) local_layer: u32,
    @location(2) @interpolate(flat) origin: vec2<f32>,
};

// Depth of layer z, or a non-positive value when invalid.
fn layer_depth(z: u32) -> f32 {
    let d = g.camera_height - f32(z) * g.layer_height;
    if d > max(g.near, 1e-6) {
        return d;
    }
    return -1.0;
}

fn layer_scale(d: f32) -> f32 {
    return g.zoom * g.focal / d; // pixels per voxel, proportional to 1/d
}

fn layer_origin(layer: u32) -> vec2<f32> {
    let packed = layer / 2u;
    let packed_origin = layer_origins[packed];
    if (layer % 2u) == 0u {
        return packed_origin.xy;
    }
    return packed_origin.zw;
}

// Positive remainder so negative world coordinates still map into [0, modulus).
fn positive_mod(value: i32, modulus: i32) -> i32 {
    return ((value % modulus) + modulus) % modulus;
}

@vertex
fn vs_objects(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let group = max(object_type.layer_count, 1u);
    let local_layer = inst % group;
    let object_index = object_type.object_start + inst / group;
    let object = object_instances[object_index];

    let layer = object.base_layer + local_layer;
    out.layer = layer;
    out.local_layer = local_layer;
    out.origin = object.origin;

    let d = layer_depth(layer);
    let bounds = object_bounds[local_layer];
    if layer >= WORLD_LAYERS
        || d <= 0.0
        || bounds.z <= bounds.x
        || bounds.w <= bounds.y {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // degenerate, off-screen
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let scale = layer_scale(d);
    let min_world = object.origin + vec2<f32>(f32(bounds.x), f32(bounds.y));
    let bounds_size = vec2<f32>(f32(bounds.z - bounds.x), f32(bounds.w - bounds.y));
    let px = layer_origin(layer)
        + min_world * scale
        + corners[vi] * bounds_size * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0) - DEPTH_BIAS;
    out.pos = vec4<f32>(ndc, max(depth, 0.0), 1.0);
    return out;
}

// Directional shading from the voxel normal. The normal overlay replaces the
// shaded albedo with the classic RGB normal encoding.
fn shade(normal: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = max(dot(normal, g.sun_direction), 0.0);
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse);
}

@fragment
fn fs_objects(in: VsOut) -> @location(0) vec4<f32> {
    let d = layer_depth(in.layer);
    if d <= 0.0 {
        discard;
    }
    let scale = layer_scale(d);
    let layer_origin_px = layer_origin(in.layer);
    let local = vec2<i32>(floor((in.pos.xy - (layer_origin_px + in.origin * scale)) / scale));
    let size = vec2<i32>(object_type.size);
    if any(local < vec2<i32>(0)) || any(local >= size) {
        discard;
    }

    let material = textureLoad(object_layers, local, i32(in.local_layer), 0).r;

    // Sample the same world-space repeating texture as the terrain pass, so an
    // object voxel at (x, y, z) uses the same albedo as terrain there.
    let tex_size = i32(TEXTURE_SIZE);
    let world_xy = vec2<i32>(round(in.origin)) + local;
    let coord = vec3<i32>(
        positive_mod(world_xy.x, tex_size),
        positive_mod(world_xy.y, tex_size),
        i32(material) * tex_size + positive_mod(i32(in.layer), tex_size),
    );
    let alpha = palette[material].a;
    if alpha < 1.0 {
        discard; // Air and translucent materials are not drawn by this pass
    }
    let normal = textureLoad(object_normals, local, i32(in.local_layer), 0).xyz;
    return vec4<f32>(shade(normal, textureLoad(material_textures, coord, 0).rgb), 1.0);
}
