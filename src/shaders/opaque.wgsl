// Opaque layer render pass.
//
// One instanced quad per layer, per chunk. The quad only bounds the layer on
// screen. Per-voxel work happens in the fragment shader: look up the material
// and its surface normal, discard Air and translucent materials, otherwise
// write colour + the layer's depth. The hardware depth test resolves per-pixel
// occlusion between layers. There is no voxel geometry.
//
// Layers are drawn nearest (highest) first for early depth rejection.
//
// The projection mirrors src/projection.rs exactly. The Globals/ChunkUniform
// layouts and the projection/sampling helpers below are duplicated in
// transparent.wgsl because WGSL has no `#include`.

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

struct ChunkUniform {
    offset: vec2<f32>,
    _padding: vec2<f32>,
};

// Edge length of each material's cubic albedo block. Mirrors
// `MATERIAL_TEXTURE_SIZE` in src/textures.rs.
const TEXTURE_SIZE: u32 = 16u;
// Fraction of the albedo kept where the surface faces away from the sun.
const AMBIENT: f32 = 0.35;

@group(0) @binding(0) var<uniform> g: Globals;
// Opacity in `.a` per material id.
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 8>;
@group(0) @binding(2) var layers: texture_2d_array<u32>;
@group(0) @binding(3) var<storage, read> layer_bounds: array<vec4<u32>, 120>;
@group(0) @binding(4) var<uniform> layer_origins: array<vec4<f32>, 60>;
@group(0) @binding(5) var<uniform> chunk: ChunkUniform;
// One cubic albedo block per material, stacked along the depth axis.
@group(0) @binding(6) var material_textures: texture_3d<f32>;
// Per-voxel surface normal, same layout as `layers`.
@group(0) @binding(7) var chunk_normals: texture_2d_array<f32>;

// Per-layer origins are uploaded from the shared src/projection.rs implementation.
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) layer: u32,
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

// Shared per-layer vertex projection. `layer` is the world layer to project.
fn project_vertex(vi: u32, layer: u32) -> VsOut {
    var out: VsOut;
    out.layer = layer;

    let d = layer_depth(layer);
    if d <= 0.0 {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // degenerate, off-screen
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let scale = layer_scale(d);
    let bounds = layer_bounds[layer];
    if bounds.z <= bounds.x || bounds.w <= bounds.y {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let min_world = chunk.offset + vec2<f32>(f32(bounds.x), f32(bounds.y));
    let bounds_size = vec2<f32>(f32(bounds.z - bounds.x), f32(bounds.w - bounds.y));
    let px = layer_origin(layer)
        + min_world * scale
        + corners[vi] * bounds_size * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0);
    out.pos = vec4<f32>(ndc, depth, 1.0);
    return out;
}

// Positive remainder so negative world coordinates still map into [0, modulus).
fn positive_mod(value: i32, modulus: i32) -> i32 {
    return ((value % modulus) + modulus) % modulus;
}

// Repeating 3D albedo lookup. `world` is the voxel's whole-world coordinate, so
// a material at (x, y, z) samples its texture at (x mod size, y mod size,
// z mod size). The material's alpha still comes from the palette, preserving the
// Air/translucent/opaque split.
fn material_color(material: u32, world: vec3<i32>) -> vec4<f32> {
    let size = i32(TEXTURE_SIZE);
    let coord = vec3<i32>(
        positive_mod(world.x, size),
        positive_mod(world.y, size),
        i32(material) * size + positive_mod(world.z, size),
    );
    return vec4<f32>(textureLoad(material_textures, coord, 0).rgb, palette[material].a);
}

// Directional shading from the voxel normal. The normal overlay replaces the
// shaded albedo with the classic RGB normal encoding so the whole field can be
// inspected.
fn shade(normal: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = max(dot(normal, g.sun_direction), 0.0);
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse);
}

// Samples the chunk textures for the pixel covered by `in`. Discards
// out-of-bounds pixels (which are outside the chunk's non-Air bounds and should
// not draw).
fn sample_voxel(in: VsOut) -> vec4<f32> {
    let d = layer_depth(in.layer);
    let scale = layer_scale(d);
    let origin = layer_origin(in.layer) + chunk.offset * scale;

    // in.pos.xy is the pixel centre (x + 0.5, y + 0.5).
    let texel = vec2<i32>(floor((in.pos.xy - origin) / scale));
    let size = vec2<i32>(textureDimensions(layers));
    if any(texel < vec2<i32>(0)) || any(texel >= size) {
        discard;
    }

    let material = textureLoad(layers, texel, i32(in.layer), 0).r;
    let normal = textureLoad(chunk_normals, texel, i32(in.layer), 0).xyz;
    // World texel coordinates keep the texture continuous across chunk borders.
    let world_texel = texel + vec2<i32>(chunk.offset);
    let world = vec3<i32>(world_texel.x, world_texel.y, i32(in.layer));
    let color = material_color(material, world);
    return vec4<f32>(shade(normal, color.rgb), color.a);
}

// Opaque pass: nearest (highest) layer first, for early depth rejection.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    return project_vertex(vi, g.layer_count - 1u - inst);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let color = sample_voxel(in);
    if color.a < 1.0 {
        discard; // Air and transparent materials go through the transparent pass
    }
    return vec4<f32>(color.rgb, 1.0);
}
