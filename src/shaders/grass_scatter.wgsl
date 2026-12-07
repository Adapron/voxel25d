// Per-chunk grass scatter.
//
// The terrain pass leaves a per-column surface layer and a "grassable" flag in
// `chunk_surface`. This pass walks a `slots x slots` grid of patch slots over
// the chunk and appends one bunch instance to two independent grass templates.
// The CPU never learns how many bunches exist: the counters and indirect draw
// arguments stay on the GPU.

const CHUNK_SIZE: u32 = 32u;
const WORLD_LAYERS: u32 = 180u;
const GRASS_TEMPLATES: u32 = 4u;
const GRASS_HEIGHT: u32 = 6u;

struct GrassScatterParams {
    chunk_offset: vec2<f32>,
    patch_size: f32,
    density: f32,
    seed: u32,
    capacity: u32,
    slots: u32,
    _padding: u32,
};

struct GrassInstance {
    origin: vec2<f32>,
    base_layer: u32,
    _padding: u32,
};

@group(0) @binding(0) var chunk_surface: texture_2d<u32>;
@group(0) @binding(1) var<uniform> params: GrassScatterParams;
@group(0) @binding(2) var<storage, read_write> instances: array<GrassInstance>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
// 4 draw arguments per template: vertex count, instance count, first vertex,
// first instance.
@group(0) @binding(4) var<storage, read_write> indirect: array<u32>;

fn hash_u32(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rand01(hash: u32) -> f32 {
    return f32(hash >> 8u) * (1.0 / 16777216.0);
}

fn append(template_index: u32, instance: GrassInstance) {
    let index = atomicAdd(&counters[template_index], 1u);
    if (index < params.capacity) {
        instances[template_index * params.capacity + index] = instance;
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_scatter_grass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.slots || gid.y >= params.slots) {
        return;
    }

    let slot_seed = hash_u32(
        params.seed
            ^ (gid.x * 0x9e3779b1u)
            ^ (gid.y * 0x85ebca77u),
    );
    if (rand01(slot_seed) >= params.density) {
        return;
    }

    // Look up the surface at the patch centre. One bit decides whether the
    // whole bunch is allowed to grow; the same centre is used for shadows.
    let half = params.patch_size * 0.5;
    let centre = vec2<i32>(
        clamp(
            i32(floor(f32(gid.x) * params.patch_size + half)),
            0,
            i32(CHUNK_SIZE - 1u),
        ),
        clamp(
            i32(floor(f32(gid.y) * params.patch_size + half)),
            0,
            i32(CHUNK_SIZE - 1u),
        ),
    );
    let packed = textureLoad(chunk_surface, centre, 0).r;
    if ((packed & 0x10000u) == 0u) {
        return;
    }
    let surface_layer = packed & 0xffffu;
    let base_layer = min(surface_layer + 1u, WORLD_LAYERS - GRASS_HEIGHT);

    let world = params.chunk_offset
        + vec2<f32>(f32(gid.x), f32(gid.y)) * params.patch_size;
    let jitter = vec2<f32>(
        rand01(hash_u32(slot_seed ^ 0x68e31da4u)),
        rand01(hash_u32(slot_seed ^ 0xb5297a4du)),
    ) * params.patch_size;
    // Keep bunches on the voxel grid; fractional origins make every blade edge
    // land on half pixels.
    let origin = world + floor(jitter);
    let instance = GrassInstance(origin, base_layer, 0u);

    // Two independent groups per bunch. Pick distinct templates and make sure
    // instances of the same template at the same origin still get different
    // phases in the draw shader (the template index participates in its hash).
    let first = slot_seed % GRASS_TEMPLATES;
    let second = (first + 1u + (hash_u32(slot_seed ^ 0x1b56c4e9u) % (GRASS_TEMPLATES - 1u)))
        % GRASS_TEMPLATES;
    append(first, instance);
    append(second, instance);
}

// Publishes one indirect draw per template region. The vertex shader expands
// each instance into `GRASS_HEIGHT` layer quads.
@compute @workgroup_size(1)
fn cs_grass_indirect() {
    for (var template_id = 0u; template_id < GRASS_TEMPLATES; template_id = template_id + 1u) {
        let count = min(atomicLoad(&counters[template_id]), params.capacity);
        indirect[template_id * 4u] = 6u;
        indirect[template_id * 4u + 1u] = count * GRASS_HEIGHT;
        indirect[template_id * 4u + 2u] = 0u;
        indirect[template_id * 4u + 3u] = 0u;
    }
}
