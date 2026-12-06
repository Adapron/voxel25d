// GPU leaf particle generator.
//
// The CPU uploads only spline control points and a per-node leaf budget
// (derived from the control polygon's length). This compute pass turns every
// budget slot into one deterministic leaf card: it evaluates the same clamped
// uniform cubic B-spline the curve rasteriser uses, offsets the sample radially
// from the branch, and orients the card. The particle array and the indirect
// draw arguments never round-trip through the CPU.
//
// One invocation per leaf. The record is a pure function of (seed, node, leaf
// index), so a moved control point regenerates exactly the same leaf identity
// at its new place instead of reshuffling the canopy.

const WORLD_LAYERS: u32 = 180u;
const TAU: f32 = 6.2831853;

struct LeafParams {
    total_leaves: u32,
    node_count: u32,
    // Instance buffer capacity; the published count never exceeds it.
    capacity: u32,
    seed: u32,
};

// Mirrors `CurvePointGpu` in src/gpu/types.rs.
struct CurvePoint {
    position: vec3<f32>,
    width: f32,
    material: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// Mirrors `LeafNodeGpu` in src/gpu/types.rs.
struct LeafNode {
    point_start: u32,
    point_count: u32,
    leaf_start: u32,
    leaf_count: u32,
    is_root: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// Mirrors `LeafInstanceGpu` in src/gpu/types.rs.
struct LeafInstance {
    position: vec3<f32>,
    size: f32,
    axis: vec3<f32>,
    width: f32,
    normal: vec3<f32>,
    phase: f32,
    color: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: LeafParams;
@group(0) @binding(1) var<storage, read> points: array<CurvePoint>;
@group(0) @binding(2) var<storage, read> nodes: array<LeafNode>;
@group(0) @binding(3) var<storage, read_write> leaves: array<LeafInstance>;
// 0..3 draw arguments (6 vertices, instance count, 0, 0).
@group(0) @binding(4) var<storage, read_write> indirect: array<u32>;

fn hash_u32(value: u32) -> u32 {
    var h = value;
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h * 0x846CA68Bu;
    h = h ^ (h >> 16u);
    return h;
}

// Deterministic uniform value in [0, 1) from three identifiers.
fn random01(a: u32, b: u32, c: u32) -> f32 {
    let h = hash_u32(a ^ hash_u32(b ^ hash_u32(c)));
    return f32(h) * (1.0 / 4294967296.0);
}

fn normalize_or_zero(value: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return value / sqrt(length_squared);
}

// Control point at clamped index `c`, matching the CPU's repeated endpoints.
fn control_point(node: LeafNode, c: u32) -> CurvePoint {
    let last = node.point_count - 1u;
    let index = clamp(i32(c) - 2, 0, i32(last));
    return points[node.point_start + u32(index)];
}

fn bspline_point(node: LeafNode, segment: u32, t: f32) -> vec3<f32> {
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

fn bspline_derivative(node: LeafNode, segment: u32, t: f32) -> vec3<f32> {
    let p0 = control_point(node, segment).position;
    let p1 = control_point(node, segment + 1u).position;
    let p2 = control_point(node, segment + 2u).position;
    let p3 = control_point(node, segment + 3u).position;
    let t2 = t * t;
    let d0 = -(1.0 - t) * (1.0 - t) / 2.0;
    let d1 = 1.5 * t2 - 2.0 * t;
    let d2 = -1.5 * t2 + t + 0.5;
    let d3 = 0.5 * t2;
    return p0 * d0 + p1 * d1 + p2 * d2 + p3 * d3;
}

struct Span {
    index: u32,
    local: f32,
};

fn span_at(node: LeafNode, t: f32) -> Span {
    let count = node.point_count;
    if (count < 2u) {
        return Span(0u, 0.0);
    }
    let scaled = clamp(t, 0.0, 1.0) * f32(count - 1u);
    let index = min(u32(floor(scaled)), count - 2u);
    return Span(index, clamp(scaled - f32(index), 0.0, 1.0));
}

fn width_at(node: LeafNode, t: f32) -> f32 {
    let count = node.point_count;
    if (count == 0u) {
        return 0.0;
    }
    if (count == 1u) {
        return points[node.point_start].width;
    }
    let span = span_at(node, t);
    let a = points[node.point_start + span.index].width;
    let b = points[node.point_start + span.index + 1u].width;
    return a + (b - a) * span.local;
}

// Finds the node owning a global leaf index. `leaf_start` is strictly
// increasing because nodes with no leaves are not uploaded.
fn node_for_leaf(index: u32) -> LeafNode {
    var lo = 0u;
    var hi = params.node_count;
    for (var step = 0u; step < 32u; step = step + 1u) {
        if (lo + 1u >= hi) {
            break;
        }
        let mid = (lo + hi) / 2u;
        if (nodes[mid].leaf_start <= index) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return nodes[lo];
}

@compute @workgroup_size(64)
fn cs_generate_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.total_leaves || params.node_count == 0u) {
        return;
    }

    let node = node_for_leaf(index);
    if (index < node.leaf_start || index >= node.leaf_start + node.leaf_count) {
        return;
    }
    if (node.point_count == 0u) {
        return;
    }

    let seed = params.seed;
    var position = vec3<f32>(0.0);
    var tangent = vec3<f32>(0.0, 0.0, 1.0);
    var branch_width = 0.0;
    if (node.point_count == 1u) {
        let point = points[node.point_start];
        position = point.position;
        branch_width = point.width;
    } else {
        // Draw along the node, biased to the exposed upper stem for a root.
        let u = random01(index, 17u, seed);
        var t = u;
        if (node.is_root != 0u) {
            t = 0.45 + 0.55 * u;
        }
        let segments = f32(node.point_count + 1u);
        let scaled = t * segments;
        var segment = u32(floor(scaled));
        segment = min(segment, node.point_count);
        let local = clamp(scaled - f32(segment), 0.0, 1.0);
        position = bspline_point(node, segment, local);
        branch_width = width_at(node, t);

        let derivative = bspline_derivative(node, segment, local);
        tangent = normalize_or_zero(derivative);
        if (dot(tangent, tangent) < 0.5) {
            let chord =
                control_point(node, segment + 3u).position - control_point(node, segment).position;
            tangent = normalize_or_zero(chord);
        }
        if (dot(tangent, tangent) < 0.5) {
            tangent = vec3<f32>(0.0, 0.0, 1.0);
        }
    }

    // Radial frame around the branch tangent, then push the leaf just outside
    // the branch surface so it reads as foliage rather than a bump.
    let reference = select(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
        abs(tangent.z) < 0.9,
    );
    var radial_x = normalize_or_zero(cross(reference, tangent));
    var radial_y = cross(tangent, radial_x);
    if (dot(radial_x, radial_x) < 0.5) {
        radial_x = vec3<f32>(1.0, 0.0, 0.0);
        radial_y = vec3<f32>(0.0, 1.0, 0.0);
    }
    let angle = random01(index, 23u, seed) * TAU;
    let radial = radial_x * cos(angle) + radial_y * sin(angle);
    let spread = branch_width + 0.28 + random01(index, 29u, seed) * 0.75;
    var centre = position + radial * spread;
    centre.z = centre.z + (random01(index, 31u, seed) - 0.5) * 0.9 + 0.12;

    // Orient the card: long axis roughly along the branch, normal roughly
    // outward, with a little per-leaf jitter so the canopy is not uniform.
    let jx = (random01(index, 37u, seed) - 0.5) * 0.7;
    let jy = (random01(index, 41u, seed) - 0.5) * 0.7;
    let jz = (random01(index, 43u, seed) - 0.5) * 0.5;
    let jitter = vec3<f32>(jx, jy, jz);
    var normal = normalize_or_zero(radial + vec3<f32>(0.0, 0.0, 0.45) + jitter);
    var axis = normalize_or_zero(tangent * 0.65 + radial * 0.25 + jitter * 1.4);
    if (dot(axis, axis) < 0.5) {
        axis = normalize_or_zero(cross(normal, vec3<f32>(0.0, 0.0, 1.0)));
    }
    if (dot(normal, normal) < 0.5) {
        normal = vec3<f32>(0.0, 0.0, 1.0);
    }
    if (dot(axis, axis) < 0.5) {
        axis = vec3<f32>(0.0, 1.0, 0.0);
    }

    var record: LeafInstance;
    record.position = centre;
    record.axis = axis;
    record.normal = normal;
    record.size = 0.5 + random01(index, 47u, seed) * 0.45;
    record.width = 0.3 + random01(index, 53u, seed) * 0.22;
    record.phase = random01(index, 59u, seed) * TAU;
    record.color = random01(index, 61u, seed);
    // An out-of-stack leaf collapses; the vertex shader culls zero-size cards.
    if (centre.z < 0.0 || centre.z > f32(WORLD_LAYERS - 1u)) {
        record.size = 0.0;
        record.width = 0.0;
    }
    leaves[index] = record;
}

@compute @workgroup_size(1)
fn cs_leaf_indirect() {
    let count = min(params.total_leaves, params.capacity);
    indirect[0] = 6u;
    indirect[1] = count;
    indirect[2] = 0u;
    indirect[3] = 0u;
}
