// Scatters one object type's opaque voxels into the per-voxel shadow caster
// bitmask. Object voxel data already lives in the shared per-type volume
// texture, so this pass reads it exactly as the render passes do; it never
// creates a CPU or second GPU copy of an object.
//
// `dispatch_workgroups(x = ceil(footprint / 64), y = placed instances, 1)` means
// one workgroup per instance, so no per-type instance count has to be uploaded.

const WORLD_LAYERS: u32 = 120u;
const BITS_PER_WORD: u32 = 32u;

// Mirrors `ShadowParams` in src/gpu/types.rs.
struct ShadowParams {
    origin: vec2<i32>,
    size: vec2<u32>,
    sun_direction: vec3<f32>,
    _padding: f32,
};

// Mirrors `VoxelInstanceGpu` in src/gpu/types.rs.
struct VoxelInstance {
    origin: vec2<f32>,
    base_layer: u32,
    _padding: u32,
};

// Mirrors `VolumeUniform` in src/gpu/types.rs. This pass only needs the prefix;
// the rest is the draw pass's albedo transform.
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

@group(0) @binding(0) var<storage, read_write> scene: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> params: ShadowParams;
@group(1) @binding(0) var<storage, read> instances: array<VoxelInstance>;
@group(2) @binding(0) var volume_layers: texture_2d_array<u32>;
@group(2) @binding(1) var<uniform> volume: VolumeInfo;

fn in_grid(lx: i32, ly: i32) -> bool {
    return lx >= 0
        && ly >= 0
        && u32(lx) < params.size.x
        && u32(ly) < params.size.y;
}

@compute @workgroup_size(64)
fn cs_scatter_objects(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let size = volume.size;
    let layers = max(volume.layer_count, 1u);
    let columns = size.x * size.y;
    if gid.x >= columns * layers {
        return;
    }
    let instance_index = volume.instance_start + wid.y;
    if instance_index >= arrayLength(&instances) {
        return;
    }
    let instance = instances[instance_index];

    let local_layer = gid.x / columns;
    let cell = gid.x % columns;
    let ly = cell / size.x;
    let lx = cell % size.x;
    let material = textureLoad(
        volume_layers,
        vec2<i32>(i32(lx), i32(ly)),
        i32(local_layer),
        0,
    ).r;
    if material == 0u {
        return; // Air. Object types are opaque-only, so any other id occludes.
    }
    let layer = instance.base_layer + local_layer;
    if layer >= WORLD_LAYERS {
        return;
    }
    let wx = i32(round(instance.origin.x)) + i32(lx);
    let wy = i32(round(instance.origin.y)) + i32(ly);
    let glx = wx - params.origin.x;
    let gly = wy - params.origin.y;
    if !in_grid(glx, gly) {
        return;
    }
    let index = (layer * params.size.y + u32(gly)) * params.size.x + u32(glx);
    atomicOr(&scene[index / BITS_PER_WORD], 1u << (index % BITS_PER_WORD));
}
