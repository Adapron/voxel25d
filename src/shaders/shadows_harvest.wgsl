// Harvests a finished world-space shadow rebuild into the objects' local shadow
// volumes and the curves' per-voxel shadow buffer.
//
// Objects: each solid template voxel is mapped through the pose the rebuild
// started from, and the world result bit at that pose is written to the
// template texel the opaque pass samples.
// Curves: each rasterised voxel stores its world result bit in a stable local
// slot, so a moved spline keeps those bits until the next harvest.
// Sampling the world mask directly at the current position is what made a moved
// object or spline black: its new voxels had never been written.
//
// `dispatch_workgroups(ceil(template voxels / 64), 1, 1)` per object; one
// instance per object volume, and the template extent is a compile-time-free
// lookup. Curves dispatch `ceil(curve voxels / 64)` with no extra bind group.
//
// Bindings:
//   group 0: the rebuild's scene bitmask and grid (shared with the ray passes)
//   group 1: source template, captured pose and this object's local shadows

const WORLD_LAYERS: u32 = 120u;
const BITS_PER_WORD: u32 = 32u;

// Mirrors `ShadowParams` in src/gpu/types.rs.
struct ShadowParams {
    origin: vec2<i32>,
    size: vec2<u32>,
    sun_direction: vec3<f32>,
    _padding: f32,
};

// Mirrors `RotateParams` in src/gpu/types.rs.
struct RotateParams {
    inverse: array<vec4<f32>, 3>,
    forward: array<vec4<f32>, 3>,
    source_size: vec4<f32>,
    dest_size: vec4<f32>,
};

// Mirrors `HarvestParams` in src/gpu/types.rs.
struct HarvestParams {
    rotate: RotateParams,
    origin: vec2<f32>,
    base_layer: u32,
    _padding: u32,
};

// Mirrors `CurveVoxelGpu` in src/gpu/types.rs.
struct CurveVoxel {
    x: i32,
    y: i32,
    layer: u32,
    material: u32,
    normal: vec3<f32>,
    _padding: f32,
    texture: vec3<i32>,
    shadow_slot: u32,
};

/// Mirrors `CurveHarvestParams` in src/gpu/types.rs.
struct CurveHarvestParams {
    count: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
};

@group(0) @binding(0) var<storage, read_write> scene: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> params: ShadowParams;
@group(0) @binding(2) var<storage, read> curve_voxels: array<CurveVoxel>;
@group(0) @binding(4) var<storage, read_write> curve_shadows: array<u32>;
@group(0) @binding(5) var<uniform> curve_harvest: CurveHarvestParams;
@group(1) @binding(0) var source_layers: texture_2d_array<u32>;
@group(1) @binding(1) var<uniform> harvest: HarvestParams;
@group(1) @binding(2) var local_shadow: texture_storage_2d_array<r32uint, write>;

fn in_grid(lx: i32, ly: i32) -> bool {
    return lx >= 0
        && ly >= 0
        && u32(lx) < params.size.x
        && u32(ly) < params.size.y;
}

fn words_per_section() -> u32 {
    return (params.size.x * params.size.y * WORLD_LAYERS + BITS_PER_WORD - 1u) / BITS_PER_WORD;
}

fn transform(rows: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rows[0].xyz, v),
        dot(rows[1].xyz, v),
        dot(rows[2].xyz, v),
    );
}

fn bit(index: u32) -> u32 {
    return 1u << (index % BITS_PER_WORD);
}

@compute @workgroup_size(64)
fn cs_harvest_objects(@builtin(global_invocation_id) gid: vec3<u32>) {
    let source = vec3<u32>(harvest.rotate.source_size.xyz);
    let cells = source.x * source.y;
    if gid.x >= cells * source.z {
        return;
    }
    let sz = gid.x / cells;
    let rem = gid.x % cells;
    let sy = rem / source.x;
    let sx = rem % source.x;

    if textureLoad(source_layers, vec2<i32>(i32(sx), i32(sy)), i32(sz), 0).r == 0u {
        return; // Air in the template; the draw never samples it.
    }

    // Template cell -> rotated-cube cell at the pose the mask was built with.
    let centre = vec3<f32>(f32(sx), f32(sy), f32(sz)) + vec3<f32>(0.5)
        - harvest.rotate.source_size.xyz * 0.5;
    let dest_cont = transform(harvest.rotate.forward, centre)
        + harvest.rotate.dest_size.xyz * 0.5;
    let dest = vec3<i32>(round(dest_cont));
    if any(vec3<f32>(dest) < vec3<f32>(0.0))
        || any(vec3<f32>(dest) >= harvest.rotate.dest_size.xyz) {
        return;
    }

    let layer = harvest.base_layer + u32(dest.z);
    if layer >= WORLD_LAYERS {
        return;
    }
    let wx = i32(round(harvest.origin.x)) + dest.x;
    let wy = i32(round(harvest.origin.y)) + dest.y;
    let glx = wx - params.origin.x;
    let gly = wy - params.origin.y;

    // Outside the bounded grid the mask treats voxels as lit. Inside it, only
    // harvest where the rebuild placed a caster: an Air fallback bit would
    // otherwise turn a solid template voxel black.
    var lit = true;
    if in_grid(glx, gly) {
        let index = (layer * params.size.y + u32(gly)) * params.size.x + u32(glx);
        let caster = atomicLoad(&scene[index / BITS_PER_WORD]);
        if (caster & bit(index)) == 0u {
            return;
        }
        let result = atomicLoad(&scene[words_per_section() + index / BITS_PER_WORD]);
        lit = (result & bit(index)) != 0u;
    }

    textureStore(
        local_shadow,
        vec2<i32>(i32(sx), i32(sy)),
        i32(sz),
        vec4<u32>(select(0u, 1u, lit)),
    );
}

@compute @workgroup_size(64)
fn cs_harvest_curves(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= curve_harvest.count {
        return;
    }
    let voxel = curve_voxels[gid.x];
    let slot = voxel.shadow_slot;
    if slot >= arrayLength(&curve_shadows) {
        return;
    }
    let glx = voxel.x - params.origin.x;
    let gly = voxel.y - params.origin.y;
    if voxel.layer >= WORLD_LAYERS || !in_grid(glx, gly) {
        curve_shadows[slot] = 1u;
        return;
    }
    let index = (voxel.layer * params.size.y + u32(gly)) * params.size.x + u32(glx);
    // The rebuild may not have reached this curve voxel yet. Keep its previous
    // bit instead of turning a drawn voxel black; the next harvest will fill in
    // the real result.
    let caster = atomicLoad(&scene[index / BITS_PER_WORD]);
    if (caster & bit(index)) == 0u {
        return;
    }
    let result = atomicLoad(&scene[words_per_section() + index / BITS_PER_WORD]);
    curve_shadows[slot] = select(0u, 1u, (result & bit(index)) != 0u);
}
