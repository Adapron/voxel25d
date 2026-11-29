// Layered 2.5D voxel renderer.
//
// One instanced quad per layer, per chunk. The quad only bounds the layer on
// screen. Per-voxel work happens in the fragment shader: look up the material,
// discard Air, otherwise write colour + the layer's depth. The hardware depth
// test then resolves per-pixel occlusion between layers. There is no voxel
// geometry.
//
// Opaque materials are drawn front-to-back with depth writes (vs_main/fs_main).
// Transparent materials (0 < alpha < 1) are drawn afterwards, back-to-front,
// testing but never writing depth and alpha-blending over the opaque surface
// (vs_transparent/fs_transparent). Air is discarded by both passes.
//
// The projection mirrors src/projection.rs exactly.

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
@group(0) @binding(3) var<uniform> layer_bounds: array<vec4<u32>, 120>;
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
    if bounds.z == 0u || bounds.w == 0u {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let min_world = chunk.offset + vec2<f32>(f32(bounds.x), f32(bounds.y));
    let bounds_size = vec2<f32>(f32(bounds.z), f32(bounds.w));
    let px = layer_origin(layer)
        + min_world * scale
        + corners[vi] * bounds_size * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0);
    out.pos = vec4<f32>(ndc, depth, 1.0);
    return out;
}

// Opaque pass: nearest (highest) layer first, for early depth rejection.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    return project_vertex(vi, g.layer_count - 1u - inst);
}

// Transparent pass: farthest (lowest) layer first so alpha "over" blending
// composites correctly back-to-front.
@vertex
fn vs_transparent(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    return project_vertex(vi, inst);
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let color = voxel_color(sample_voxel(in));
    if color.a < 1.0 {
        discard; // Air and transparent materials go through the transparent pass
    }
    return vec4<f32>(color.rgb, 1.0);
}

@fragment
fn fs_transparent(in: VsOut) -> @location(0) vec4<f32> {
    let color = voxel_color(sample_voxel(in));
    if color.a <= 0.0 || color.a >= 1.0 {
        discard; // Air and opaque materials
    }
    return color; // straight alpha; blended by the transparent pipeline
}

@vertex
fn vs_overlay(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(positions[vi], 0.0, 1.0);
}

@vertex
fn vs_text(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(positions[vi], 0.0, 1.0);
}

@group(0) @binding(0) var text_atlas: texture_2d<f32>;
@group(0) @binding(1) var text_sampler: sampler;

@fragment
fn fs_text(@builtin(position) in: vec4<f32>) -> @location(0) vec4<f32> {
    let px = u32(clamp(in.x, 0.0, 1279.0));
    let py = u32(clamp(in.y, 0.0, 719.0));

    if px >= 6u && px <= 198u && py >= 6u && py <= 38u {
        var panel = vec4<f32>(0.02, 0.03, 0.06, 0.78);
        if px >= 14u && px < 198u && py >= 6u && py < 38u {
            let uv = vec2<f32>(f32(px - 14u) / 184.0, f32(py - 6u) / 32.0);
            let coverage = textureSample(text_atlas, text_sampler, uv).r;
            if coverage > 0.05 {
                panel = vec4<f32>(0.95, 0.98, 1.0, coverage);
            }
        }
        return panel;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
