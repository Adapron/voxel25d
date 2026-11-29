// Layered 2.5D voxel renderer.
//
// One instanced quad per layer, drawn front to back. The quad only bounds the
// layer on screen. Per-voxel work happens in the fragment shader: look up the
// material, discard Air, otherwise write colour + the layer's depth. The
// hardware depth test then resolves per-pixel occlusion between layers.
// There is no voxel geometry.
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

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    // Front to back: nearest (highest) layer first, for early depth rejection.
    let layer = g.layer_count - 1u - inst;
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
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
    let primary = palette[material * 2u];
    if primary.a <= 0.0 {
        discard; // Air: contributes nothing and writes no depth
    }
    // Checkerboard uses world texel coordinates so it stays continuous across
    // chunk boundaries.
    let world_texel = texel + vec2<i32>(chunk.offset);
    let odd = u32((world_texel.x + world_texel.y) & 1) == 1u;
    var color = primary;
    if odd {
        color = palette[material * 2u + 1u];
    }
    return vec4<f32>(color.rgb, 1.0);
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

// ---------------------------------------------------------------------------
// GPU terrain generation (Perlin noise)
// ---------------------------------------------------------------------------
//
// Voxel material ids are generated here and written straight into each chunk's
// storage texture, so they never pass through the CPU. Swap `height` and/or
// `material_at` to change the world.

const MAX_HEIGHT: f32 = 60.0;
const WATER_LEVEL: f32 = MAX_HEIGHT / 3.0;
const NOISE_FREQUENCY: f32 = 0.025;
const OCTAVES: i32 = 4;

// Deterministic 2D gradient noise (Perlin-style, no permutation table).
fn hash22(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)),
                      dot(p, vec2<f32>(269.5, 183.3)));
    return -1.0 + 2.0 * fract(sin(q) * 43758.5453123);
}

fn perlin(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f); // smoothstep

    let g00 = hash22(i + vec2<f32>(0.0, 0.0));
    let g10 = hash22(i + vec2<f32>(1.0, 0.0));
    let g01 = hash22(i + vec2<f32>(0.0, 1.0));
    let g11 = hash22(i + vec2<f32>(1.0, 1.0));

    let n00 = dot(g00, f - vec2<f32>(0.0, 0.0));
    let n10 = dot(g10, f - vec2<f32>(1.0, 0.0));
    let n01 = dot(g01, f - vec2<f32>(0.0, 1.0));
    let n11 = dot(g11, f - vec2<f32>(1.0, 1.0));

    let nx0 = mix(n00, n10, u.x);
    let nx1 = mix(n01, n11, u.x);
    return mix(nx0, nx1, u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amplitude = 0.5;
    var frequency = 1.0;
    for (var octave = 0; octave < OCTAVES; octave = octave + 1) {
        value += amplitude * perlin(p * frequency);
        frequency = frequency * 2.0;
        amplitude = amplitude * 0.5;
    }
    return value;
}

// Terrain surface height in [0, MAX_HEIGHT] for a world-space (x, y) column.
fn height(world: vec2<f32>) -> f32 {
    return (fbm(world * NOISE_FREQUENCY) * 0.5 + 0.5) * MAX_HEIGHT;
}

fn material_at(z: u32, h: f32) -> u32 {
    let zf = f32(z);
    if zf < h - 3.0 {
        return 3u; // Stone
    }
    if zf < h {
        return 2u; // Dirt
    }
    if zf < h + 1.0 {
        return 1u; // Grass
    }
    if zf < WATER_LEVEL {
        return 4u; // Water
    }
    return 0u; // Air
}

struct NoiseParams {
    chunk_offset: vec2<f32>,
    _padding: vec2<f32>,
};

@group(0) @binding(0) var chunk_layers: texture_storage_2d_array<r32uint, write>;
@group(0) @binding(1) var<uniform> params: NoiseParams;

@compute @workgroup_size(8, 8, 1)
fn cs_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(chunk_layers);
    if gid.x >= size.x || gid.y >= size.y || gid.z >= textureNumLayers(chunk_layers) {
        return;
    }
    let world = params.chunk_offset + vec2<f32>(f32(gid.x), f32(gid.y));
    let h = height(world);
    let material = material_at(gid.z, h);
    textureStore(chunk_layers, vec2<i32>(gid.xy), i32(gid.z), vec4<u32>(material, 0u, 0u, 0u));
}
