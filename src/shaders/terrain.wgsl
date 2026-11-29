// GPU terrain generation (Perlin noise): chunk-generation compute pass.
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
    return (fbm(world * NOISE_FREQUENCY) * 1.0 + 0.5) * MAX_HEIGHT;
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
@group(0) @binding(2) var<storage, read_write> bounds: array<atomic<u32>, 480>; // [minX, minY, maxX, maxY] for 120 layers

@compute @workgroup_size(8, 8, 1)
fn cs_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(chunk_layers);
    if gid.z >= textureNumLayers(chunk_layers) {
        return;
    }

    if gid.x >= size.x || gid.y >= size.y {
        return;
    }

    let world = params.chunk_offset + vec2<f32>(f32(gid.x), f32(gid.y));
    let h = height(world);
    let material = material_at(gid.z, h);
    textureStore(chunk_layers, vec2<i32>(gid.xy), i32(gid.z), vec4<u32>(material, 0u, 0u, 0u));

    if material != 0u {
        let base = gid.z * 4u;
        atomicMin(&bounds[base], gid.x);
        atomicMin(&bounds[base + 1u], gid.y);
        atomicMax(&bounds[base + 2u], gid.x + 1u);
        atomicMax(&bounds[base + 3u], gid.y + 1u);
    }
}
