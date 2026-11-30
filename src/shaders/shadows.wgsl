// Per-voxel hard shadows: scene assembly and sun-ray traversal.
//
// Shadows are resolved once per opaque voxel, not per screen pixel. The first
// section of `scene` is a dense world-aligned caster bitmask containing terrain
// (built analytically per column) plus every placed-object and curve voxel. The
// second section stores one bit per voxel, set when that voxel sees the sun.
//
// `cs_shadow` walks each grid column. An opaque voxel with an opaque voxel
// directly above it cannot see the sun (a ray leaving its top face immediately
// enters that voxel), so it is marked shadowed without traversal. Only the top
// of each vertical opaque run starts a DDA ray. The opaque and curve fragment
// shaders then sample the bit for their own world voxel, so every pixel covering
// that voxel reuses the same answer.
//
// The same functions generate terrain in terrain.wgsl; WGSL has no `#include`,
// so `height`/`material_at` and their constants are duplicated here. The caster
// bitmask makes DDA steps a single bit read inside the grid, with an analytic
// fallback only for rays that leave the grid.
//
// One hard shadow from the sun direction, no soft shadows and no other lights.

const WORLD_LAYERS: u32 = 120u;
const BITS_PER_WORD: u32 = 32u;
// A ray farther than this many voxels from its origin stops, which also bounds
// the cost of a sun at the horizon whose rays never leave the stack.
const MAX_DISTANCE: f32 = 256.0;
const MAX_STEPS: u32 = 512u;

// Terrain generation constants, duplicated from terrain.wgsl.
const MAX_HEIGHT: f32 = 60.0;
const WATER_LEVEL: f32 = MAX_HEIGHT / 3.0;
const NOISE_FREQUENCY: f32 = 0.025;
const OCTAVES: i32 = 4;
const GENERATED_LAYERS: u32 = 61u;

struct ShadowParams {
    // World coordinate of the grid's minimum corner.
    origin: vec2<i32>,
    // Grid extent in columns.
    size: vec2<u32>,
    // Unit world-space direction toward the sun.
    sun_direction: vec3<f32>,
    _padding: f32,
};

// Mirrors `CurveVoxelGpu` in src/gpu/types.rs.
struct CurveVoxel {
    x: i32,
    y: i32,
    layer: u32,
    material: u32,
    normal: vec3<f32>,
    _padding: f32,
};

// Group 0: the dense scene bitmask, its grid parameters and the curve voxels.
// The first `words_per_section()` words hold opaque caster voxels (terrain,
// objects and curves); the second section holds the shadow result.
@group(0) @binding(0) var<storage, read_write> scene: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> params: ShadowParams;
@group(0) @binding(2) var<storage, read> curve_voxels: array<CurveVoxel>;

// ---------------------------------------------------------------------------
// Terrain (duplicated from terrain.wgsl so a shadow ray can query the infinite
// analytic height field without a chunk texture)
// ---------------------------------------------------------------------------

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

// Air and translucent Water let the sun through; everything else occludes.
fn terrain_occludes(wx: i32, wy: i32, z: i32) -> bool {
    if z < 0 || z >= i32(GENERATED_LAYERS) {
        return false;
    }
    let material = material_at(u32(z), height(vec2<f32>(f32(wx), f32(wy))));
    return material != 0u && material != 4u;
}

// ---------------------------------------------------------------------------
// Grid helpers
// ---------------------------------------------------------------------------

fn words_per_section() -> u32 {
    return (params.size.x * params.size.y * WORLD_LAYERS + BITS_PER_WORD - 1u) / BITS_PER_WORD;
}

fn grid_index(lx: u32, ly: u32, z: u32) -> u32 {
    return (z * params.size.y + ly) * params.size.x + lx;
}

fn in_grid(lx: i32, ly: i32) -> bool {
    return lx >= 0
        && ly >= 0
        && u32(lx) < params.size.x
        && u32(ly) < params.size.y;
}

fn set_bit(index: u32) {
    atomicOr(&scene[index / BITS_PER_WORD], 1u << (index % BITS_PER_WORD));
}

// Marks a voxel as lit in the shadow-result section (the second section). A
// cleared bit means shadowed, which is also the correct default for every voxel
// underneath another opaque voxel.
fn set_lit(lx: u32, ly: u32, z: u32) {
    let index = grid_index(lx, ly, z);
    let word = words_per_section() + index / BITS_PER_WORD;
    atomicOr(&scene[word], 1u << (index % BITS_PER_WORD));
}

// Reads a bit from the caster section of the grid.
fn caster_bit(lx: u32, ly: u32, z: u32) -> bool {
    let index = grid_index(lx, ly, z);
    let word = atomicLoad(&scene[index / BITS_PER_WORD]);
    return (word & (1u << (index % BITS_PER_WORD))) != 0u;
}

// Whether a world voxel blocks the sun. Inside the grid the caster bitmask
// already contains both terrain and object/curve voxels, so a DDA step is a
// single bit read. Only rays that leave the grid fall back to the analytic
// height field.
fn occludes(wx: i32, wy: i32, z: i32) -> bool {
    if z < 0 || z >= i32(WORLD_LAYERS) {
        return false;
    }
    let lx = wx - params.origin.x;
    let ly = wy - params.origin.y;
    if in_grid(lx, ly) {
        return caster_bit(u32(lx), u32(ly), u32(z));
    }
    return terrain_occludes(wx, wy, z);
}

// ---------------------------------------------------------------------------
// DDA ray traversal
// ---------------------------------------------------------------------------

// Walks the voxel grid from the top face of the casting voxel along the sun
// direction. Returns whether an opaque voxel blocks the ray before it leaves
// the layer stack or travels `MAX_DISTANCE`. Starting on the top face (rather
// than at the voxel centre) keeps the caster from shadowing itself.
fn sun_blocked(start: vec3<f32>) -> bool {
    let sun = params.sun_direction;
    let length_sq = dot(sun, sun);
    if length_sq < 1e-12 {
        return false;
    }
    let dir = sun * inverseSqrt(length_sq);

    // The tiny lift keeps the first cell on the air side of the top face.
    let p = start + vec3<f32>(0.0, 0.0, 1e-4);
    var cell = vec3<i32>(floor(p));
    let step = vec3<i32>(sign(dir));

    var t_delta = vec3<f32>(1e30);
    var t_max = vec3<f32>(1e30);
    if dir.x != 0.0 {
        t_delta.x = abs(1.0 / dir.x);
        let boundary = select(f32(cell.x), f32(cell.x) + 1.0, dir.x > 0.0);
        t_max.x = (boundary - p.x) / dir.x;
    }
    if dir.y != 0.0 {
        t_delta.y = abs(1.0 / dir.y);
        let boundary = select(f32(cell.y), f32(cell.y) + 1.0, dir.y > 0.0);
        t_max.y = (boundary - p.y) / dir.y;
    }
    if dir.z != 0.0 {
        t_delta.z = abs(1.0 / dir.z);
        let boundary = select(f32(cell.z), f32(cell.z) + 1.0, dir.z > 0.0);
        t_max.z = (boundary - p.z) / dir.z;
    }

    var travelled = 0.0;
    for (var i = 0u; i < MAX_STEPS; i = i + 1u) {
        if cell.z >= i32(WORLD_LAYERS) {
            return false; // above every caster
        }
        if occludes(cell.x, cell.y, cell.z) {
            return true;
        }

        // Advance across the nearest voxel boundary.
        var axis = 0u;
        if t_max.x <= t_max.y && t_max.x <= t_max.z {
            axis = 0u;
        } else if t_max.y <= t_max.z {
            axis = 1u;
        } else {
            axis = 2u;
        }
        if axis == 0u {
            cell.x = cell.x + step.x;
            travelled = t_max.x;
            t_max.x = t_max.x + t_delta.x;
        } else if axis == 1u {
            cell.y = cell.y + step.y;
            travelled = t_max.y;
            t_max.y = t_max.y + t_delta.y;
        } else {
            cell.z = cell.z + step.z;
            travelled = t_max.z;
            t_max.z = t_max.z + t_delta.z;
        }
        if travelled > MAX_DISTANCE {
            return false;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Scene assembly
// ---------------------------------------------------------------------------

// Clears both bitmask sections (casters and shadow result).
@compute @workgroup_size(64)
fn cs_clear_scene(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = words_per_section() * 2u;
    if gid.x >= total {
        return;
    }
    atomicStore(&scene[gid.x], 0u);
}

// Clears only the shadow-result section, keeping the caster bitmask. Used when
// only the sun moved, so the scene does not have to be rebuilt.
@compute @workgroup_size(64)
fn cs_clear_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let words = words_per_section();
    if gid.x >= words {
        return;
    }
    atomicStore(&scene[words + gid.x], 0u);
}

// Writes the analytic terrain into the caster section: one contiguous run of
// solid voxels from layer 0 to `ceil(height)`. One invocation per column keeps
// the Perlin evaluation to one per column, not one per voxel.
@compute @workgroup_size(8, 8)
fn cs_build_terrain(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let wx = i32(gid.x) + params.origin.x;
    let wy = i32(gid.y) + params.origin.y;
    var top = i32(ceil(height(vec2<f32>(f32(wx), f32(wy)))));
    if top >= i32(GENERATED_LAYERS) {
        top = i32(GENERATED_LAYERS) - 1;
    }
    for (var z = 0; z <= top; z = z + 1) {
        set_bit(grid_index(gid.x, gid.y, u32(z)));
    }
}

// Scatters rasterised curve voxels into the caster section. The CPU rasteriser
// never emits Air or translucent voxels, so every record is an opaque caster.
@compute @workgroup_size(64)
fn cs_scatter_curves(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&curve_voxels) {
        return;
    }
    let voxel = curve_voxels[gid.x];
    if voxel.layer >= WORLD_LAYERS {
        return;
    }
    let lx = voxel.x - params.origin.x;
    let ly = voxel.y - params.origin.y;
    if !in_grid(lx, ly) {
        return;
    }
    set_bit(grid_index(u32(lx), u32(ly), voxel.layer));
}

// ---------------------------------------------------------------------------
// Per-visible-voxel shadow evaluation
// ---------------------------------------------------------------------------

// Resolves the shadow bit of every opaque voxel in the column. A voxel with an
// opaque voxel directly above it can never see the sun (the ray starts on its
// top face and immediately enters that voxel), so it is marked shadowed without
// a traversal. Only the top of each vertical opaque run needs a DDA ray. Every
// screen pixel that later covers one of these voxels reuses its single bit.
@compute @workgroup_size(8, 8)
fn cs_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let wx = i32(gid.x) + params.origin.x;
    let wy = i32(gid.y) + params.origin.y;

    for (var z: u32 = 0u; z < WORLD_LAYERS; z = z + 1u) {
        if !caster_bit(gid.x, gid.y, z) {
            continue;
        }
        var blocked = z + 1u < WORLD_LAYERS && caster_bit(gid.x, gid.y, z + 1u);
        if !blocked {
            // Top face of this run: the surface a sun ray leaves from.
            let start = vec3<f32>(f32(wx) + 0.5, f32(wy) + 0.5, f32(z) + 1.0);
            blocked = sun_blocked(start);
        }
        if !blocked {
            set_lit(gid.x, gid.y, z);
        }
    }
}
