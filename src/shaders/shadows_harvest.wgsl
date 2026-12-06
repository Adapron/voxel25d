// Harvests a finished world-space shadow rebuild into the objects' local shadow
// volumes and the curves' per-voxel shadow buffer.
//
// Objects: each solid template voxel is mapped to the destination texel the
// rotation pass actually sampled it from at the rebuild's pose, and that texel's
// world result bit is written to the template texel the opaque pass samples.
// Resolving the destination texel with a round-trip search (not a plain forward
// round) keeps the harvested bit aligned with the drawn voxel as the object
// turns. A template voxel the pose culls is written lit, so a rotation can never
// leave a stale shadow behind.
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

const WORLD_LAYERS: u32 = 180u;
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

// Destination texel -> template voxel. This mirrors `cs_rotate` exactly: the
// rotate pass maps a destination texel centre back through the inverse rotation
// and takes `floor` of the re-centred template coordinate.
fn template_cell(rotate: RotateParams, dest: vec3<i32>) -> vec3<i32> {
    let dest_centre = vec3<f32>(f32(dest.x), f32(dest.y), f32(dest.z)) + vec3<f32>(0.5)
        - rotate.dest_size.xyz * 0.5;
    let src_centre = transform(rotate.inverse, dest_centre);
    return vec3<i32>(floor(src_centre + rotate.source_size.xyz * 0.5));
}

fn in_dest(rotate: RotateParams, cell: vec3<i32>) -> bool {
    return cell.x >= 0
        && cell.y >= 0
        && cell.z >= 0
        && f32(cell.x) < rotate.dest_size.x
        && f32(cell.y) < rotate.dest_size.y
        && f32(cell.z) < rotate.dest_size.z;
}

// Template voxel -> a destination texel that the rotate pass sampled it from.
//
// Forward-mapping the template centre and rounding is not the inverse of the
// rotate pass's `floor(inverse(...))`: it can land one cell off, which used to
// harvest a neighbouring world voxel's shadow (and, when that neighbour had no
// caster, leave the stale bit in place). Search the 3x3x3 neighbourhood for a
// destination texel that round-trips to this template voxel, in a fixed order so
// the choice is deterministic. Returns (-1, -1, -1) when the pose culls this
// template voxel entirely.
fn dest_cell(rotate: RotateParams, source: vec3<i32>) -> vec3<i32> {
    let centre = vec3<f32>(f32(source.x), f32(source.y), f32(source.z)) + vec3<f32>(0.5)
        - rotate.source_size.xyz * 0.5;
    let dest_centre = transform(rotate.forward, centre) + rotate.dest_size.xyz * 0.5;
    let base = vec3<i32>(floor(dest_centre - vec3<f32>(0.5)));
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let candidate = base + vec3<i32>(dx, dy, dz);
                if in_dest(rotate, candidate)
                    && all(template_cell(rotate, candidate) == source) {
                    return candidate;
                }
            }
        }
    }
    return vec3<i32>(-1, -1, -1);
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

    // The destination texel that sampled this template voxel at the rebuild's
    // pose, so the world bit written here is the one the draw pass will read.
    let dest = dest_cell(
        harvest.rotate,
        vec3<i32>(i32(sx), i32(sy), i32(sz)),
    );
    if !in_dest(harvest.rotate, dest) {
        // The pose culls this template voxel. Keep it lit rather than leaving a
        // stale bit from an older pose; the next rebuild will fill it in.
        textureStore(
            local_shadow,
            vec2<i32>(i32(sx), i32(sy)),
            i32(sz),
            vec4<u32>(1u),
        );
        return;
    }

    let layer = harvest.base_layer + u32(dest.z);
    var lit = true;
    if layer < WORLD_LAYERS {
        let wx = i32(round(harvest.origin.x)) + dest.x;
        let wy = i32(round(harvest.origin.y)) + dest.y;
        let glx = wx - params.origin.x;
        let gly = wy - params.origin.y;
        // Outside the bounded grid the mask treats voxels as lit. Inside it, use
        // the result only where the rebuild actually placed a caster: the
        // template voxel may map to a destination texel that resampling left empty,
        // and an unset result bit must not turn a drawn voxel black.
        if in_grid(glx, gly) {
            let index = (layer * params.size.y + u32(gly)) * params.size.x + u32(glx);
            let caster = atomicLoad(&scene[index / BITS_PER_WORD]);
            if (caster & bit(index)) != 0u {
                let result = atomicLoad(&scene[words_per_section() + index / BITS_PER_WORD]);
                lit = (result & bit(index)) != 0u;
            }
        }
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
