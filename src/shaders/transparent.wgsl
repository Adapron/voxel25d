// Transparent layer render pass.
//
// Translucent materials (0 < alpha < 1) are drawn after the opaque pass,
// farthest (lowest) layer first so alpha "over" blending composites correctly
// back-to-front. They test against the opaque depth buffer but never write
// depth, so a translucent voxel can only blend over the opaque surface and can
// never hide it. Air and opaque materials are discarded here.
//
// The projection mirrors src/projection.rs exactly. The Globals/ChunkUniform
// layouts and the projection/sampling helpers below are duplicated from
// opaque.wgsl because WGSL has no `#include`.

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
    _padding: u32,
};

struct ChunkUniform {
    offset: vec2<f32>,
    _padding: vec2<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
// [primary, secondary] colour per material id.
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 16>;
@group(0) @binding(2) var layers: texture_2d_array<u32>;
@group(0) @binding(3) var<storage, read> layer_bounds: array<vec4<u32>, 120>;
@group(0) @binding(4) var<uniform> layer_origins: array<vec4<f32>, 60>;
@group(0) @binding(5) var<uniform> chunk: ChunkUniform;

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

// The material id and checkerboard parity of the voxel under a pixel.
struct Voxel {
    material: u32,
    checker: bool,
}

// Samples the chunk texture for the pixel covered by `in`. Discards out-of-bounds
// pixels (which are outside the chunk's non-Air bounds and should not draw).
fn sample_voxel(in: VsOut) -> Voxel {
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
    // Checkerboard uses world texel coordinates so it stays continuous across
    // chunk boundaries.
    let world_texel = texel + vec2<i32>(chunk.offset);
    let checker = u32((world_texel.x + world_texel.y) & 1) == 1u;
    return Voxel(material, checker);
}

// Resolves the palette colour (with checkerboard) for a sampled voxel.
fn voxel_color(v: Voxel) -> vec4<f32> {
    var color = palette[v.material * 2u];
    if v.checker {
        color = palette[v.material * 2u + 1u];
    }
    return color;
}

// Transparent pass: farthest (lowest) layer first so alpha "over" blending
// composites correctly back-to-front.
@vertex
fn vs_transparent(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    return project_vertex(vi, inst);
}

@fragment
fn fs_transparent(in: VsOut) -> @location(0) vec4<f32> {
    let color = voxel_color(sample_voxel(in));
    if color.a <= 0.0 || color.a >= 1.0 {
        discard; // Air and opaque materials
    }
    return color; // straight alpha; blended by the transparent pipeline
}
