// Transparent voxel render pass.
//
// Translucent materials (0 < alpha < 1) are drawn after the opaque pass,
// farthest (lowest) layer first so alpha "over" blending composites correctly
// back-to-front. They test against the opaque depth buffer but never write
// depth, so a translucent voxel can only blend over the opaque surface and can
// never hide it. Air and opaque materials are discarded here.
//
// Like the opaque pass, this draws a voxel volume: a stack of material/normal
// layer textures with a per-layer bounds table, instanced per (instance x local
// layer). Only terrain chunks contain translucent material, so only chunks are
// drawn here, but the volume layout is identical to opaque.wgsl.
//
// The projection mirrors src/projection.rs exactly. The Globals layout and the
// projection/sampling helpers below are duplicated from opaque.wgsl because WGSL
// has no `#include`.

const WORLD_LAYERS: u32 = 120u;
// Edge length of each material's cubic albedo block. Mirrors
// `MATERIAL_TEXTURE_SIZE` in src/textures.rs.
const TEXTURE_SIZE: u32 = 16u;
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

// One drawn instance of a volume; mirrors `VoxelInstanceGpu` in src/gpu/types.rs.
struct VoxelInstance {
    origin: vec2<f32>,
    base_layer: u32,
    _padding: u32,
};

// Per-volume uniform; mirrors `VolumeUniform` in src/gpu/types.rs.
struct VolumeInfo {
    instance_start: u32,
    layer_count: u32,
    size: vec2<u32>,
    inverse: array<vec4<f32>, 3>,
    source_half: vec4<f32>,
    dest_half: vec4<f32>,
    texture_origin: vec4<f32>,
    local_shadow: u32,
    _shadow_padding0: u32,
    _shadow_padding1: u32,
    _shadow_padding2: u32,
};

@group(0) @binding(0) var<uniform> g: Globals;
// Opacity in `.a` per material id.
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 8>;
// Per-layer origins are uploaded from the shared src/projection.rs implementation.
@group(0) @binding(2) var<uniform> layer_origins: array<vec4<f32>, 60>;
@group(0) @binding(3) var<storage, read> instances: array<VoxelInstance>;
// One cubic albedo block per material, stacked along the depth axis.
@group(0) @binding(4) var material_textures: texture_3d<f32>;

@group(1) @binding(0) var volume_layers: texture_2d_array<u32>;
@group(1) @binding(1) var<uniform> volume: VolumeInfo;
@group(1) @binding(2) var<storage, read> volume_bounds: array<vec4<u32>>;
@group(1) @binding(3) var volume_normals: texture_2d_array<f32>;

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

// Shading helpers, identical to the opaque pass.
fn transform(rows: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rows[0].xyz, v),
        dot(rows[1].xyz, v),
        dot(rows[2].xyz, v),
    );
}

fn texture_coord(local: vec2<i32>, local_layer: u32) -> vec3<i32> {
    let centre = vec3<f32>(f32(local.x), f32(local.y), f32(local_layer))
        + vec3<f32>(0.5)
        - volume.dest_half.xyz;
    let sampled = transform(volume.inverse, centre)
        + volume.source_half.xyz
        + volume.texture_origin.xyz;
    return vec3<i32>(floor(sampled));
}

fn material_color(material: u32, coord: vec3<i32>) -> vec4<f32> {
    let size = i32(TEXTURE_SIZE);
    let texel = vec3<i32>(
        positive_mod(coord.x, size),
        positive_mod(coord.y, size),
        i32(material) * size + positive_mod(coord.z, size),
    );
    return vec4<f32>(textureLoad(material_textures, texel, 0).rgb, palette[material].a);
}

fn shade(normal: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = max(dot(normal, g.sun_direction), 0.0);
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse);
}

// Transparent pass: farthest (lowest) local layer first so alpha "over"
// blending composites correctly back-to-front.
@vertex
fn vs_transparent(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let group = max(volume.layer_count, 1u);
    let local_layer = inst % group;
    let instance = instances[volume.instance_start + inst / group];

    let layer = instance.base_layer + local_layer;
    out.layer = layer;
    out.local_layer = local_layer;
    out.origin = instance.origin;

    let d = layer_depth(layer);
    let bounds = volume_bounds[local_layer];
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
    let min_world = instance.origin + vec2<f32>(f32(bounds.x), f32(bounds.y));
    let bounds_size = vec2<f32>(f32(bounds.z - bounds.x), f32(bounds.w - bounds.y));
    let px = layer_origin(layer)
        + min_world * scale
        + corners[vi] * bounds_size * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0);
    out.pos = vec4<f32>(ndc, depth, 1.0);
    return out;
}

@fragment
fn fs_transparent(in: VsOut) -> @location(0) vec4<f32> {
    let d = layer_depth(in.layer);
    if d <= 0.0 {
        discard;
    }
    let scale = layer_scale(d);
    let layer_origin_px = layer_origin(in.layer);
    let local = vec2<i32>(floor((in.pos.xy - (layer_origin_px + in.origin * scale)) / scale));
    let size = vec2<i32>(volume.size);
    if any(local < vec2<i32>(0)) || any(local >= size) {
        discard;
    }

    let material = textureLoad(volume_layers, local, i32(in.local_layer), 0).r;
    let alpha = palette[material].a;
    if alpha <= 0.0 || alpha >= 1.0 {
        discard; // Air and opaque materials
    }
    let normal = textureLoad(volume_normals, local, i32(in.local_layer), 0).xyz;
    let albedo = material_color(material, texture_coord(local, in.local_layer)).rgb;
    return vec4<f32>(shade(normal, albedo), alpha);
}
