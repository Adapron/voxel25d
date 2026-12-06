// GPU curve rasteriser.
//
// The CPU owns only the control points of every spline node (src/curves.rs).
// This module evaluates the clamped uniform cubic B-spline, snaps every sample
// to the voxel lattice, stamps width discs, assigns normals and the local
// albedo coordinate, and writes one `CurveVoxel` per unique voxel. The render
// pass (`curves.wgsl`) and the shadow caster scatter (`shadows.wgsl`) then read
// that buffer directly, so no individual layer or voxel ever reaches the CPU.
//
// One invocation per spline sample (the final sample repeats itself), mirroring
// the former CPU rasteriser exactly. A voxel covered by several sample discs is
// emitted once: a linear-probe hash set keyed by (node, x, y, layer) claims it,
// and the record is then derived from the voxel alone (the first covering
// sample wins), so the result does not depend on dispatch order.
//
// Bindings:
//   group 0: 0 raster params, 1 control points, 2 node slices, 3 dedup keys,
//            4 output voxels, 5 append counter, 6 active shadow mask,
//            7 shadow grid params, 8 palette, 9 indirect args

const WORLD_LAYERS: u32 = 180u;
// Mirrors `SAMPLES_PER_SEGMENT` in src/curves.rs.
const SAMPLES_PER_SEGMENT: u32 = 8u;
// Mirrors `MAX_WIDTH` in src/curves.rs.
const MAX_WIDTH: f32 = 32.0;

struct RasterParams {
    total_samples: u32,
    node_count: u32,
    // Voxel buffer capacity; the append counter never writes past it.
    capacity: u32,
    // `key_capacity - 1`, the dedup table's linear-probe mask.
    key_mask: u32,
};

struct CurvePoint {
    position: vec3<f32>,
    width: f32,
    material: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct CurveNode {
    point_start: u32,
    point_count: u32,
    sample_start: u32,
    sample_count: u32,
};

struct CurveVoxel {
    x: i32,
    y: i32,
    layer: u32,
    material: u32,
    normal: vec3<f32>,
    _padding: f32,
    texture: vec3<i32>,
    lit: u32,
};

// Mirrors `ShadowParams` in src/gpu/types.rs.
struct ShadowParams {
    origin: vec2<i32>,
    size: vec2<u32>,
    sun_direction: vec3<f32>,
    _padding: f32,
};

@group(0) @binding(0) var<uniform> params: RasterParams;
@group(0) @binding(1) var<storage, read> points: array<CurvePoint>;
@group(0) @binding(2) var<storage, read> nodes: array<CurveNode>;
@group(0) @binding(3) var<storage, read_write> keys: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> voxels: array<CurveVoxel>;
@group(0) @binding(5) var<storage, read_write> counter: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> shadow_scene: array<u32>;
@group(0) @binding(7) var<uniform> shadow_params: ShadowParams;
@group(0) @binding(8) var<uniform> palette: array<vec4<f32>, 8>;
// 0..3 draw arguments (6 vertices, instance count, 0, 0); 4..6 dispatch args.
@group(0) @binding(9) var<storage, read_write> indirect: array<u32>;

fn is_finite3(value: vec3<f32>) -> bool {
    return all(abs(value) < vec3<f32>(3.4e38));
}

fn normalize_or_zero(value: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (!is_finite3(value) || length_squared <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return value / sqrt(length_squared);
}

fn sanitise_width(width: f32) -> f32 {
    if (width >= 0.0 && width <= MAX_WIDTH) {
        return width;
    }
    if (width > MAX_WIDTH) {
        return MAX_WIDTH;
    }
    return 0.0;
}

struct Sample {
    position: vec3<f32>,
    width: f32,
    span: u32,
};

struct Span {
    index: u32,
    local: f32,
};

struct Frame {
    a: vec3<f32>,
    b: vec3<f32>,
};

// Control point at clamped index `c`, matching the CPU's repeated endpoints.
fn control_point(node: CurveNode, c: u32) -> CurvePoint {
    let last = node.point_count - 1u;
    let index = clamp(i32(c) - 2, 0, i32(last));
    return points[node.point_start + u32(index)];
}

fn bspline_point(node: CurveNode, segment: u32, t: f32) -> vec3<f32> {
    let p0 = control_point(node, segment).position;
    let p1 = control_point(node, segment + 1u).position;
    let p2 = control_point(node, segment + 2u).position;
    let p3 = control_point(node, segment + 3u).position;
    let t2 = t * t;
    let t3 = t2 * t;
    let b0 = (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0;
    let b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    let b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    let b3 = t3 / 6.0;
    return p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
}

fn span_at(node: CurveNode, t: f32) -> Span {
    let count = node.point_count;
    if (count < 2u) {
        return Span(0u, 0.0);
    }
    let scaled = clamp(t, 0.0, 1.0) * f32(count - 1u);
    let index = min(u32(floor(scaled)), count - 2u);
    return Span(index, clamp(scaled - f32(index), 0.0, 1.0));
}

fn width_at(node: CurveNode, t: f32) -> f32 {
    let count = node.point_count;
    if (count == 0u) {
        return 0.0;
    }
    if (count == 1u) {
        return sanitise_width(points[node.point_start].width);
    }
    let span = span_at(node, t);
    let a = sanitise_width(points[node.point_start + span.index].width);
    let b = sanitise_width(points[node.point_start + span.index + 1u].width);
    return a + (b - a) * span.local;
}

fn sample_at(node: CurveNode, sample: u32) -> Sample {
    let count = node.point_count;
    if (count == 1u) {
        let p = points[node.point_start];
        return Sample(p.position, sanitise_width(p.width), 0u);
    }
    let steps = SAMPLES_PER_SEGMENT + 1u;
    let segments = count + 1u;
    let segment = sample / steps;
    let step = sample % steps;
    let t = f32(step) / f32(SAMPLES_PER_SEGMENT);
    let global = (f32(segment) + t) / f32(segments);
    return Sample(
        bspline_point(node, segment, t),
        width_at(node, global),
        span_at(node, global).index,
    );
}

fn span_frame(node: CurveNode, span: u32) -> Frame {
    let last = node.point_count - 1u;
    let index = min(span, last);
    let next = min(index + 1u, last);
    return Frame(
        points[node.point_start + index].position,
        points[node.point_start + next].position,
    );
}

fn nearest_material(node: CurveNode, centre: vec3<f32>) -> u32 {
    var best = points[node.point_start].material;
    var best_distance = 3.4e38;
    for (var i = 0u; i < node.point_count; i = i + 1u) {
        let point = points[node.point_start + i];
        let distance = dot(point.position - centre, point.position - centre);
        if (distance < best_distance) {
            best_distance = distance;
            best = point.material;
        }
    }
    return best;
}

// Albedo coordinate in the segment frame: distance along the control-point
// chord, then two perpendicular components. Translation-invariant, so the
// texture stays glued to the spline.
fn texture_coord(centre: vec3<f32>, frame: Frame) -> vec3<i32> {
    let delta = frame.b - frame.a;
    let length = length(delta);
    var axis = vec3<f32>(0.0, 0.0, 1.0);
    var u = vec3<f32>(1.0, 0.0, 0.0);
    var v = vec3<f32>(0.0, 1.0, 0.0);
    if (length > 1e-6) {
        axis = delta / length;
        let reference = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(axis.z) < 0.9);
        u = normalize_or_zero(cross(reference, axis));
        v = cross(axis, u);
    }
    if (dot(u, u) < 0.5) {
        u = vec3<f32>(1.0, 0.0, 0.0);
        v = vec3<f32>(0.0, 1.0, 0.0);
    }
    let offset = centre - frame.a;
    return vec3<i32>(round(vec3<f32>(
        dot(offset, axis),
        dot(offset, u),
        dot(offset, v),
    )));
}

// Thin-tube normal: the radial direction from the snapped spline axis to the
// voxel, made perpendicular to the tangent, biased toward +z because a voxel is
// seen from above.
fn curve_normal(axis: vec3<f32>, tangent: vec3<f32>, centre: vec3<f32>) -> vec3<f32> {
    let offset = centre - axis;
    var direction = tangent;
    if (!is_finite3(direction) || dot(direction, direction) <= 1e-6) {
        direction = vec3<f32>(0.0, 0.0, 1.0);
    } else {
        direction = normalize(direction);
    }
    let perpendicular = offset - direction * dot(offset, direction);
    let radial = normalize_or_zero(perpendicular);
    let normal = vec3<f32>(0.0, 0.0, 1.0) + radial;
    let length_squared = dot(normal, normal);
    if (length_squared <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return normal / sqrt(length_squared);
}

fn words_per_section() -> u32 {
    return (shadow_params.size.x * shadow_params.size.y * WORLD_LAYERS + 31u) / 32u;
}

// The current world-space shadow bit of a voxel. A voxel with no caster in the
// completed mask (a newly moved spline position) stays lit instead of turning
// black until the next rebuild reaches it.
fn shadow_lit(wx: i32, wy: i32, z: u32) -> u32 {
    if (z >= WORLD_LAYERS) {
        return 1u;
    }
    let lx = wx - shadow_params.origin.x;
    let ly = wy - shadow_params.origin.y;
    if (lx < 0 || ly < 0 || u32(lx) >= shadow_params.size.x || u32(ly) >= shadow_params.size.y) {
        return 1u;
    }
    let index = (z * shadow_params.size.y + u32(ly)) * shadow_params.size.x + u32(lx);
    let bit = 1u << (index % 32u);
    let caster = shadow_scene[index / 32u];
    if ((caster & bit) == 0u) {
        return 1u;
    }
    let result = shadow_scene[words_per_section() + index / 32u];
    return select(0u, 1u, (result & bit) != 0u);
}

fn hash_voxel(node: u32, x: i32, y: i32, layer: u32) -> u32 {
    var h = node * 0x9E3779B1u;
    h = (h ^ bitcast<u32>(x)) * 0x85EBCA77u;
    h = (h ^ bitcast<u32>(y)) * 0xC2B2AE3Du;
    h = (h ^ layer) * 0x27D4EB2Fu;
    h = h ^ (h >> 15u);
    // Zero marks an empty slot, so never return it.
    return h | 1u;
}

// Claims a voxel in the per-rasterisation hash set. Returns false when another
// invocation already claimed it.
fn claim(key: u32) -> bool {
    var slot = key & params.key_mask;
    for (var probe = 0u; probe < 32u; probe = probe + 1u) {
        let previous = atomicCompareExchangeWeak(&keys[slot], 0u, key);
        if (previous.exchanged) {
            return true;
        }
        if (previous.old_value == key) {
            return false;
        }
        slot = (slot + 1u) & params.key_mask;
    }
    return false;
}

// Builds the record for one voxel from the first sample pair that covers it, so
// every invocation that reaches the same voxel computes identical data.
fn record_for_voxel(node_index: u32, node: CurveNode, x: i32, y: i32, layer: u32) -> CurveVoxel {
    let centre = vec3<f32>(f32(x) + 0.5, f32(y) + 0.5, f32(layer));
    let count = node.sample_count;
    var material = 0u;
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    var texture = vec3<i32>(0, 0, 0);
    var found = false;

    for (var sample = 0u; sample < count && !found; sample = sample + 1u) {
        let a = sample_at(node, sample);
        var b = a;
        if (sample + 1u < count) {
            b = sample_at(node, sample + 1u);
        }
        // Same rounded layer range `emit_between` stamps, so every claimed
        // voxel is found by at least the pair that emitted it.
        let lo = u32(round(max(min(a.position.z, b.position.z), 0.0)));
        let hi = u32(round(min(max(a.position.z, b.position.z), f32(WORLD_LAYERS - 1u))));
        if (layer < lo || layer > hi) {
            continue;
        }
        let dz = b.position.z - a.position.z;
        var t = 0.0;
        if (abs(dz) > 1e-6) {
            t = clamp((f32(layer) - a.position.z) / dz, 0.0, 1.0);
        }
        let point = mix(a.position, b.position, t);
        let width = sanitise_width(a.width + (b.width - a.width) * t);
        let cx = i32(round(point.x));
        let cy = i32(round(point.y));
        let dx = x - cx;
        let dy = y - cy;
        if (!(dx == 0 && dy == 0) && f32(dx * dx + dy * dy) > width * width) {
            continue;
        }
        let axis = vec3<f32>(f32(cx) + 0.5, f32(cy) + 0.5, f32(layer));
        material = nearest_material(node, centre);
        normal = curve_normal(axis, b.position - a.position, centre);
        texture = texture_coord(centre, span_frame(node, a.span));
        found = true;
    }

    var record: CurveVoxel;
    if (!found) {
        return record; // zero material = Air, skipped by the caller
    }
    record.x = x;
    record.y = y;
    record.layer = layer;
    record.material = material;
    record.normal = normal;
    record.texture = texture;
    record.lit = shadow_lit(x, y, layer);
    return record;
}

fn emit_disc(
    node_index: u32,
    node: CurveNode,
    point: vec3<f32>,
    width: f32,
    layer: u32,
) {
    if (!is_finite3(point)) {
        return;
    }
    let cx = i32(round(point.x));
    let cy = i32(round(point.y));
    let clamped = sanitise_width(width);
    let radius = i32(floor(clamped));
    let width_squared = clamped * clamped;
    for (var dy = -radius; dy <= radius; dy = dy + 1) {
        for (var dx = -radius; dx <= radius; dx = dx + 1) {
            if (!(dx == 0 && dy == 0) && f32(dx * dx + dy * dy) > width_squared) {
                continue;
            }
            let x = cx + dx;
            let y = cy + dy;
            if (!claim(hash_voxel(node_index, x, y, layer))) {
                continue;
            }
            let record = record_for_voxel(node_index, node, x, y, layer);
            if (record.material == 0u || palette[record.material].a < 1.0) {
                continue; // Air or translucent: curves are opaque only
            }
            let index = atomicAdd(&counter[0], 1u);
            if (index < params.capacity) {
                voxels[index] = record;
            }
        }
    }
}

// Walks one sample interval, interpolating position and width at every whole
// layer it crosses, exactly like the CPU rasteriser did.
fn emit_between(node_index: u32, node: CurveNode, a: Sample, b: Sample) {
    if (!is_finite3(a.position) || !is_finite3(b.position)) {
        return;
    }
    let lo = max(min(a.position.z, b.position.z), 0.0);
    let hi = min(max(a.position.z, b.position.z), f32(WORLD_LAYERS - 1u));
    if (lo > hi) {
        return;
    }
    let first = u32(round(lo));
    let last = u32(round(hi));
    let dz = b.position.z - a.position.z;
    for (var layer = first; layer <= last; layer = layer + 1u) {
        var t = 0.0;
        if (abs(dz) > 1e-6) {
            t = clamp((f32(layer) - a.position.z) / dz, 0.0, 1.0);
        }
        let point = mix(a.position, b.position, t);
        let width = a.width + (b.width - a.width) * t;
        emit_disc(node_index, node, point, width, layer);
    }
}

@compute @workgroup_size(64)
fn cs_clear_curve_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > params.key_mask) {
        return;
    }
    atomicStore(&keys[gid.x], 0u);
}

@compute @workgroup_size(64)
fn cs_rasterize_curves(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.total_samples || params.node_count == 0u) {
        return;
    }
    // Nodes are uploaded with strictly increasing sample ranges.
    var lo = 0u;
    var hi = params.node_count;
    for (var step = 0u; step < 32u; step = step + 1u) {
        if (lo + 1u >= hi) {
            break;
        }
        let mid = (lo + hi) / 2u;
        if (nodes[mid].sample_start <= gid.x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let node = nodes[lo];
    if (gid.x < node.sample_start || gid.x >= node.sample_start + node.sample_count) {
        return;
    }
    let sample = gid.x - node.sample_start;
    let a = sample_at(node, sample);
    var b = a;
    if (sample + 1u < node.sample_count) {
        b = sample_at(node, sample + 1u);
    }
    emit_between(lo, node, a, b);
}

// Publishes the live voxel count as indirect draw/dispatch arguments.
@compute @workgroup_size(1)
fn cs_curve_indirect() {
    let count = min(atomicLoad(&counter[0]), params.capacity);
    indirect[0] = 6u;
    indirect[1] = count;
    indirect[2] = 0u;
    indirect[3] = 0u;
    indirect[4] = (count + 63u) / 64u;
    indirect[5] = 1u;
    indirect[6] = 1u;
}
