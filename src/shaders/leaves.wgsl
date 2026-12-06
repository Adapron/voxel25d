// Leaf card render pass.
//
// The leaf generator (src/shaders/leaves_generate.wgsl) writes one instance per
// leaf; this pass expands each into a two-triangle card and draws them all with
// a single indirect draw folded into the opaque pass. Projection, per-layer
// origins and depth bias mirror the voxel and curve passes. Wind is evaluated
// per vertex from a tiny per-frame uniform, so a static canopy costs no compute
// dispatch and no CPU particle work.

const WORLD_LAYERS: u32 = 180u;
// Drawn after terrain, objects and curves. A slightly larger bias than the
// curve pass makes a leaf win a same-layer tie against the branch voxel it
// grows from while still losing to any nearer layer.
const DEPTH_BIAS: f32 = 3e-5;
const AMBIENT: f32 = 0.32;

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
    show_normals: u32,
    _pad0: f32,
    sun_direction: vec3<f32>,
    _pad1: f32,
};

// Mirrors `ShadowParams` in src/gpu/types.rs.
struct ShadowParams {
    origin: vec2<i32>,
    size: vec2<u32>,
    sun_direction: vec3<f32>,
    _padding: f32,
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

// Mirrors `LeafRenderParams` in src/gpu/types.rs.
struct LeafRenderParams {
    time: f32,
    wind: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<uniform> layer_origins: array<vec4<f32>, 90>;
@group(0) @binding(2) var<storage, read> leaves: array<LeafInstance>;
@group(0) @binding(3) var<storage, read> shadow_scene: array<u32>;
@group(0) @binding(4) var<uniform> shadow_params: ShadowParams;
@group(0) @binding(5) var<uniform> leaf_params: LeafRenderParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) normal: vec3<f32>,
    @location(1) @interpolate(flat) lit: u32,
    @location(2) @interpolate(flat) color: f32,
    @location(3) uv: vec2<f32>,
};

fn layer_depth(z: f32) -> f32 {
    let d = g.camera_height - z * g.layer_height;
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

// Leaves sit at fractional layers, so interpolate between the snapped origins
// of the bounding integer layers. This keeps a card consistent with the layer
// stack instead of snapping it to one plane.
fn layer_origin_at(z: f32) -> vec2<f32> {
    let lo_f = clamp(floor(z), 0.0, f32(WORLD_LAYERS - 1u));
    let hi_f = min(lo_f + 1.0, f32(WORLD_LAYERS - 1u));
    let f = clamp(z - lo_f, 0.0, 1.0);
    return mix(layer_origin(u32(lo_f)), layer_origin(u32(hi_f)), f);
}

fn normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared <= 1e-12) {
        return fallback;
    }
    return value / sqrt(length_squared);
}

fn words_per_section() -> u32 {
    return (shadow_params.size.x * shadow_params.size.y * WORLD_LAYERS + 31u) / 32u;
}

// The active world-space shadow bit of a voxel. A position with no caster in
// the completed mask stays lit, matching the curve rasteriser's policy for a
// freshly moved spline.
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

@vertex
fn vs_leaves(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let leaf = leaves[inst];
    out.normal = leaf.normal;
    out.color = leaf.color;

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vi];
    out.uv = corner;

    // A zero-size card is a leaf the generator culled (outside the layer stack).
    if (leaf.size <= 0.0 || leaf.width <= 0.0) {
        out.lit = 1u;
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let axis = normalize_or(leaf.axis, vec3<f32>(0.0, 1.0, 0.0));
    let normal = normalize_or(
        leaf.normal - axis * dot(leaf.normal, axis),
        normalize_or(cross(axis, vec3<f32>(0.0, 0.0, 1.0)), vec3<f32>(1.0, 0.0, 0.0)),
    );
    let side = cross(normal, axis);
    out.normal = normal;

    // Model-space expansion, then a small GPU-side sway. The tip (corner.x > 0)
    // moves more than the stem, which reads as a leaf fluttering in wind.
    var world = leaf.position
        + axis * (corner.x * leaf.size)
        + side * (corner.y * leaf.width);
    let sway = sin(
        leaf_params.time * 1.7 + leaf.phase + leaf.position.x * 0.11 + leaf.position.y * 0.07
    );
    let flutter = sin(
        leaf_params.time * 3.3 + leaf.phase * 2.0 + corner.x * 2.0 + corner.y * 1.3
    );
    let weight = (0.55 + 0.45 * corner.x) * leaf.size * leaf_params.wind;
    world.x = world.x + (sway * 0.8 + flutter * 0.15) * weight;
    world.y = world.y + (sway * 0.45 + flutter * 0.22) * weight;

    let z = clamp(world.z, 0.0, f32(WORLD_LAYERS - 1u));
    let d = layer_depth(z);
    if (d <= 0.0) {
        out.lit = 1u;
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let scale = layer_scale(d);
    let px = layer_origin_at(z) + world.xy * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0) - DEPTH_BIAS;
    out.pos = vec4<f32>(ndc, max(depth, 0.0), 1.0);

    let shadow_z = u32(clamp(round(leaf.position.z), 0.0, f32(WORLD_LAYERS - 1u)));
    out.lit = shadow_lit(i32(floor(leaf.position.x)), i32(floor(leaf.position.y)), shadow_z);
    return out;
}

// Directional shading with the hard-shadow bit. A card is two-sided, so the sun
// term uses the absolute normal dot; the normal overlay matches the voxel passes.
fn shade(normal: vec3<f32>, albedo: vec3<f32>, lit: bool) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = abs(dot(normal, g.sun_direction));
    let sun_visibility = select(0.0, 1.0, lit);
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse * sun_visibility);
}

@fragment
fn fs_leaves(in: VsOut) -> @location(0) vec4<f32> {
    let x = clamp(in.uv.x, -1.0, 1.0);
    let y = in.uv.y;
    // Elliptical blade with pointed tips.
    let profile = sqrt(max(0.0, 1.0 - x * x));
    if (abs(y) > profile) {
        discard;
    }
    let vein = select(1.0, 0.72, abs(y) < 0.10 * profile);
    let green = mix(
        vec3<f32>(0.14, 0.32, 0.10),
        vec3<f32>(0.40, 0.68, 0.20),
        in.color,
    );
    let along = 0.86 + 0.14 * (1.0 - abs(x));
    let albedo = green * (along * vein);
    let lit = in.lit != 0u;
    return vec4<f32>(shade(in.normal, albedo, lit), 1.0);
}
