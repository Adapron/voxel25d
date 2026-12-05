// Unified opaque voxel render pass.
//
// Draws every opaque voxel volume in one render pass: terrain chunks and placed
// objects are the same kind of thing to this pass. Each volume is a stack of
// material/normal layer textures with a tight per-layer bounds table, and is
// instanced once per (volume instance x local layer). A chunk is just a volume
// whose single instance is snapped to its world offset; an object type is a
// volume with one instance per placed object.
//
// One instanced quad per volume layer bounds the layer on screen; per-voxel work
// happens in the fragment shader: look up the material and its surface normal,
// discard Air and translucent materials, otherwise write colour + the layer's
// depth. The hardware depth test resolves per-pixel occlusion between layers and
// between volumes. There is no voxel geometry.
//
// Layers are drawn nearest (highest) first for early depth rejection. A tiny
// depth bias makes a later-drawn volume (an object over terrain) win a same-layer
// tie without changing occlusion against neighbouring layers.
//
// The projection mirrors src/projection.rs exactly. The Globals layout and the
// projection/sampling helpers below are duplicated in transparent.wgsl because
// WGSL has no `#include`.

const WORLD_LAYERS: u32 = 120u;
// Edge length of each material's cubic albedo block. Mirrors
// `MATERIAL_TEXTURE_SIZE` in src/textures.rs.
const TEXTURE_SIZE: u32 = 16u;
// Same-layer tie bias; objects are drawn after terrain.
const DEPTH_BIAS: f32 = 2e-5;
// Fraction of the albedo kept where the surface faces away from the sun.
const AMBIENT: f32 = 0.35;
// Shadow source selectors stored in `VolumeInfo.local_shadow`. Chunks read the
// shared world-space mask, objects their own local volume, and objects with
// shadow reception disabled are always lit. Mirrors the `SHADOW_SOURCE_*`
// constants in src/gpu/types.rs.
const SHADOW_SOURCE_WORLD: u32 = 0u;
const SHADOW_SOURCE_LOCAL: u32 = 1u;
const SHADOW_SOURCE_NONE: u32 = 2u;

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

// Mirrors `ShadowParams` in src/gpu/types.rs. The grid maps a world voxel to a
// bit in the shared per-voxel shadow mask.
struct ShadowParams {
    origin: vec2<i32>,
    size: vec2<u32>,
    sun_direction: vec3<f32>,
    _padding: f32,
};

// One drawn instance of a volume: a chunk (snapped to its world offset) or a
// placed object. Layout mirrors `VoxelInstanceGpu` in src/gpu/types.rs.
struct VoxelInstance {
    // World-space minimum corner (x, y) of the volume footprint.
    origin: vec2<f32>,
    // World layer of local layer 0.
    base_layer: u32,
    _padding: u32,
};

// Per-volume uniform. Layout mirrors `VolumeUniform` in src/gpu/types.rs.
struct VolumeInfo {
    // Index of this volume's first instance in the shared instance array.
    instance_start: u32,
    // Local layers per instance (also the instance grouping size).
    layer_count: u32,
    // Local footprint size (x, y), for texture bounds checks.
    size: vec2<u32>,
    // Rows of the inverse rotation that maps a destination voxel centre back
    // into the volume's texture space. Identity for terrain chunks.
    inverse: array<vec4<f32>, 3>,
    // Half the source extent, re-centring the coordinate in template space.
    source_half: vec4<f32>,
    // Half the destination extent, subtracted from the destination voxel centre.
    dest_half: vec4<f32>,
    // World offset added to the sampled coordinate (chunks only).
    texture_origin: vec4<f32>,
    // Shadow source selector: 0 = world-space mask (chunks), 1 = this volume's
    // local shadow volume (objects), 2 = shadows disabled (always lit).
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
// One record per drawn volume instance (chunks first, then objects by type).
@group(0) @binding(3) var<storage, read> instances: array<VoxelInstance>;
// One cubic albedo block per material, stacked along the depth axis.
@group(0) @binding(4) var material_textures: texture_3d<f32>;
// Per-voxel hard shadow mask, computed once per visible voxel by shadows.wgsl.
@group(0) @binding(5) var<storage, read> shadow_scene: array<u32>;
@group(0) @binding(6) var<uniform> shadow_params: ShadowParams;

// Group 1 is the volume currently being drawn: its material layers, uniform,
// per-layer bounds and surface normals.
@group(1) @binding(0) var volume_layers: texture_2d_array<u32>;
@group(1) @binding(1) var<uniform> volume: VolumeInfo;
// Tight [min_x, min_y, max_x, max_y] (max exclusive) per local layer.
@group(1) @binding(2) var<storage, read> volume_bounds: array<vec4<u32>>;
// Per-voxel surface normal, same layout as `volume_layers`.
@group(1) @binding(3) var volume_normals: texture_2d_array<f32>;
// Per-object shadow result in the object's own template space. Chunks bind a
// dummy all-lit texture and take the world-space mask instead.
@group(1) @binding(4) var volume_shadow: texture_2d_array<u32>;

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

// Applies the rows of a rotation matrix to a vector.
fn transform(rows: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rows[0].xyz, v),
        dot(rows[1].xyz, v),
        dot(rows[2].xyz, v),
    );
}

// The albedo coordinate of a drawn voxel. Terrain chunks are the identity
// transform plus their world offset, so this reproduces the old world-space
// lookup; a rotated object maps the destination voxel back into its original
// template, so its texture stays glued to the object.
fn texture_coord(local: vec2<i32>, local_layer: u32) -> vec3<i32> {
    let centre = vec3<f32>(f32(local.x), f32(local.y), f32(local_layer))
        + vec3<f32>(0.5)
        - volume.dest_half.xyz;
    let sampled = transform(volume.inverse, centre)
        + volume.source_half.xyz
        + volume.texture_origin.xyz;
    return vec3<i32>(floor(sampled));
}

// Repeating 3D albedo lookup. `coord` is the voxel's texture-space coordinate,
// so a material samples its block at (x mod size, y mod size, material * size +
// z mod size). The material's alpha still comes from the palette, preserving the
// Air/translucent/opaque split.
fn material_color(material: u32, coord: vec3<i32>) -> vec4<f32> {
    let size = i32(TEXTURE_SIZE);
    let texel = vec3<i32>(
        positive_mod(coord.x, size),
        positive_mod(coord.y, size),
        i32(material) * size + positive_mod(coord.z, size),
    );
    return vec4<f32>(textureLoad(material_textures, texel, 0).rgb, palette[material].a);
}

// Whether the per-voxel shadow pass left this world voxel unlit. The mask is
// indexed by world voxel, so every pixel covering the voxel reuses one bit.
// Voxels outside the grid are treated as lit.
fn shadowed(world: vec3<i32>) -> bool {
    if world.z < 0 || world.z >= i32(WORLD_LAYERS) {
        return false;
    }
    let lx = world.x - shadow_params.origin.x;
    let ly = world.y - shadow_params.origin.y;
    if lx < 0 || ly < 0 || u32(lx) >= shadow_params.size.x || u32(ly) >= shadow_params.size.y {
        return false;
    }
    let bits = shadow_params.size.x * shadow_params.size.y * WORLD_LAYERS;
    let section_words = (bits + 31u) / 32u;
    let index = (u32(world.z) * shadow_params.size.y + u32(ly)) * shadow_params.size.x
        + u32(lx);
    // The bit is set when the voxel can see the sun.
    let word = shadow_scene[section_words + index / 32u];
    return (word & (1u << (index % 32u))) == 0u;
}

// Whether the per-object shadow pass left the template voxel unlit. The value
// lives in the object's own template space, so it follows the object across
// translation and rotation until the next rebuild harvests new bits. Missing
// texels are treated as lit; a drawn voxel always maps onto a harvested one.
fn local_shadowed(local: vec2<i32>, local_layer: u32) -> bool {
    let coord = texture_coord(local, local_layer);
    let dims = vec2<i32>(textureDimensions(volume_shadow));
    let layers = i32(textureNumLayers(volume_shadow));
    if any(coord.xy < vec2<i32>(0))
        || any(coord.xy >= dims)
        || coord.z < 0
        || coord.z >= layers {
        return false;
    }
    return textureLoad(volume_shadow, coord.xy, coord.z, 0).r == 0u;
}

// Directional shading from the voxel normal. The normal overlay replaces the
// shaded albedo with the classic RGB normal encoding so the whole field can be
// inspected. A hard shadow removes the sun term but keeps ambient light.
fn shade_lit(normal: vec3<f32>, albedo: vec3<f32>, lit: bool) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = max(dot(normal, g.sun_direction), 0.0);
    let sun_visibility = select(0.0, 1.0, lit);
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse * sun_visibility);
}

fn shade(normal: vec3<f32>, albedo: vec3<f32>, world: vec3<i32>) -> vec3<f32> {
    return shade_lit(normal, albedo, !shadowed(world));
}

// Opaque pass: nearest (highest) local layer first, for early depth rejection.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let group = max(volume.layer_count, 1u);
    let local_layer = group - 1u - (inst % group);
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
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0) - DEPTH_BIAS;
    out.pos = vec4<f32>(ndc, max(depth, 0.0), 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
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
    if alpha < 1.0 {
        discard; // Air and transparent materials go through the transparent pass
    }
    let normal = textureLoad(volume_normals, local, i32(in.local_layer), 0).xyz;
    // World texel coordinates index the per-voxel shadow mask.
    let world_xy = vec2<i32>(round(in.origin)) + local;
    let world = vec3<i32>(world_xy.x, world_xy.y, i32(in.layer));
    let albedo = material_color(material, texture_coord(local, in.local_layer)).rgb;
    var color: vec3<f32>;
    if volume.local_shadow == SHADOW_SOURCE_LOCAL {
        color = shade_lit(normal, albedo, !local_shadowed(local, in.local_layer));
    } else if volume.local_shadow == SHADOW_SOURCE_NONE {
        // Shadow reception disabled: keep the sun term but never sample a
        // shadow. Directional shading from the normal still applies.
        color = shade_lit(normal, albedo, true);
    } else {
        color = shade(normal, albedo, world);
    }
    return vec4<f32>(color, 1.0);
}
