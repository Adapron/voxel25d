// GPU terrain generation (Perlin noise): chunk-generation compute pass.
//
// Voxel material ids are generated here and written straight into each chunk's
// storage texture, so they never pass through the CPU. Per-voxel surface
// normals are generated alongside them into a second chunk texture and used for
// directional shading. Swap `height` and/or `material_at` to change the world.
//
// Each invocation owns one (x, y) column and walks every generated layer, so the
// 3x3 neighbouring heights (the height-field gradient) are evaluated once per
// column instead of once per voxel.

const MAX_HEIGHT: f32 = 60.0;
const WATER_LEVEL: f32 = MAX_HEIGHT / 3.0;
const NOISE_FREQUENCY: f32 = 0.025;
const OCTAVES: i32 = 4;
// Number of layers that can contain terrain. Mirrors `MAX_TERRAIN_HEIGHT + 1`
// in src/world.rs; layers above are Air and keep their empty bounds.
const GENERATED_LAYERS: u32 = 61u;
// How strongly exposed faces and diagonals tilt the height-field normal.
const EXPOSURE_GAIN: f32 = 1.0;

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

// Whether a material blocks the surface: Air and translucent Water are open.
fn occludes(material: u32) -> bool {
    return material != 0u && material != 4u;
}

// Material of the column `dx`, `dy` (-1..1) away from the current one, using the
// precomputed 3x3 height block.
fn neighbour_material(heights: array<f32, 9>, dx: i32, dy: i32, z: i32) -> u32 {
    let h = heights[u32((dy + 1) * 3 + (dx + 1))];
    return material_at(u32(z), h);
}

// Height-field surface normal at the centre column, from central differences of
// the precomputed neighbouring heights. +z is up.
fn height_normal(heights: array<f32, 9>) -> vec3<f32> {
    let dx = heights[1 * 3 + 2] - heights[1 * 3 + 0];
    let dy = heights[2 * 3 + 1] - heights[0 * 3 + 1];
    let n = vec3<f32>(-dx, -dy, 2.0);
    let len = length(n);
    if len > 0.0 {
        return n / len;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

// Whether the neighbour of (x, y, z) at offset `d` is open. The world is an
// infinite height field, so neighbouring columns come from the height block and
// the ground continues below layer 0.
fn neighbour_open(heights: array<f32, 9>, z: i32, d: vec3<i32>) -> bool {
    let nz = z + d.z;
    if nz < 0 {
        return false;
    }
    if nz >= i32(GENERATED_LAYERS) {
        return true;
    }
    return !occludes(neighbour_material(heights, d.x, d.y, nz));
}

// Average direction toward open neighbours over the full 26-neighbourhood. Face,
// edge and corner neighbours all count, so near-surface subsurface voxels that
// are only diagonally adjacent to open space still get a diagonal normal.
// Returns zero when the neighbourhood is symmetric (isolated or enclosed).
fn exposure_normal(heights: array<f32, 9>, z: i32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let d = vec3<i32>(dx, dy, dz);
                if neighbour_open(heights, z, d) {
                    sum += normalize(vec3<f32>(f32(dx), f32(dy), f32(dz)));
                }
            }
        }
    }
    let len = length(sum);
    if len > 1e-5 {
        return sum / len;
    }
    return vec3<f32>(0.0);
}

// Surface normal of a solid terrain voxel: the height-field gradient tilted
// toward any exposed faces/diagonals. Isolated and fully enclosed voxels fall
// back to straight up.
fn terrain_normal(heights: array<f32, 9>, z: i32) -> vec3<f32> {
    let base = height_normal(heights);
    let n = base + EXPOSURE_GAIN * exposure_normal(heights, z);
    let len = length(n);
    if len > 1e-4 {
        return n / len;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

struct NoiseParams {
    chunk_offset: vec2<f32>,
    _padding: vec2<f32>,
};

@group(0) @binding(0) var chunk_layers: texture_storage_2d_array<r32uint, write>;
@group(0) @binding(1) var<uniform> params: NoiseParams;
@group(0) @binding(2) var<storage, read_write> bounds: array<atomic<u32>>; // [minX, minY, maxX, maxY] per terrain layer
@group(0) @binding(3) var chunk_normals: texture_storage_2d_array<rgba8snorm, write>;
// Per-column surface layer in the low 16 bits; bit 16 marks a column where
// grass may grow (top material is Grass and the surface is not too steep).
@group(0) @binding(4) var chunk_surface: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(chunk_layers);
    if gid.x >= size.x || gid.y >= size.y {
        return;
    }

    let base = params.chunk_offset + vec2<f32>(f32(gid.x), f32(gid.y));

    // 3x3 neighbourhood heights: the centre column plus its eight horizontal
    // neighbours, which supply both the gradient and the occupancy checks.
    var heights: array<f32, 9>;
    for (var j = 0; j < 3; j = j + 1) {
        for (var i = 0; i < 3; i = i + 1) {
            heights[j * 3 + i] = height(base + vec2<f32>(f32(i - 1), f32(j - 1)));
        }
    }
    let h = heights[1 * 3 + 1];

    for (var z: u32 = 0u; z < GENERATED_LAYERS; z = z + 1u) {
        let material = material_at(z, h);
        textureStore(chunk_layers, vec2<i32>(gid.xy), i32(z), vec4<u32>(material, 0u, 0u, 0u));

        var normal = vec3<f32>(0.0, 0.0, 1.0);
        if material != 0u {
            // Still water has a flat surface normal; solids follow the terrain.
            if material != 4u {
                normal = terrain_normal(heights, i32(z));
            }
            let bound = z * 4u;
            atomicMin(&bounds[bound], gid.x);
            atomicMin(&bounds[bound + 1u], gid.y);
            atomicMax(&bounds[bound + 2u], gid.x + 1u);
            atomicMax(&bounds[bound + 3u], gid.y + 1u);
        }
        textureStore(chunk_normals, vec2<i32>(gid.xy), i32(z), vec4<f32>(normal, 0.0));
    }

    // Grass grows from the top solid layer, only on up-facing grass columns.
    // The height field is not clamped by `height`, so clamp the stored layer
    // and let `material_at` reject columns whose top generated layer is not
    // Grass (water, or terrain above the generated stack).
    let surface = u32(clamp(ceil(h), 0.0, f32(GENERATED_LAYERS - 1u)));
    var grassable = 0u;
    if (material_at(surface, h) == 1u) {
        let normal = terrain_normal(heights, i32(surface));
        if (normal.z > 0.55) {
            grassable = 0x10000u;
        }
    }
    textureStore(chunk_surface, vec2<i32>(gid.xy), vec4<u32>(surface | grassable, 0u, 0u, 0u));
}
