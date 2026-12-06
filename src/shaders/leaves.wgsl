// Leaf voxel render pass.
//
// The leaf generator (src/shaders/leaves_generate.wgsl) writes one instance per
// leaf voxel; this pass expands each into the same screen-facing quad the
// opaque and curve passes use and draws them all with a single indirect draw
// folded into the opaque pass. Instances are snapped to whole world voxels, so
// leaves share the scene's layer grid, per-layer origins, scale and depth bias.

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
    color: f32,
    normal: vec3<f32>,
    _pad0: f32,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<uniform> layer_origins: array<vec4<f32>, 90>;
@group(0) @binding(2) var<storage, read> leaves: array<LeafInstance>;
@group(0) @binding(3) var<storage, read> shadow_scene: array<u32>;
@group(0) @binding(4) var<uniform> shadow_params: ShadowParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) normal: vec3<f32>,
    @location(1) @interpolate(flat) lit: u32,
    @location(2) @interpolate(flat) color: f32,
};

fn layer_depth(z: u32) -> f32 {
    let d = g.camera_height - f32(z) * g.layer_height;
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
    out.normal = normalize_or(leaf.normal, vec3<f32>(0.0, 0.0, 1.0));
    out.color = leaf.color;

    // The generator stores whole world voxels, but round here as well so the
    // draw always lands on the same grid as terrain and curve voxels.
    let voxel = vec3<i32>(round(leaf.position));
    if (voxel.z < 0 || voxel.z >= i32(WORLD_LAYERS)) {
        out.lit = 1u;
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // culled leaf
        return out;
    }
    let layer = u32(voxel.z);
    let d = layer_depth(layer);
    if (d <= 0.0) {
        out.lit = 1u;
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    // Same footprint as an opaque/curve voxel: a unit quad on its layer.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let scale = layer_scale(d);
    let min_world = vec2<f32>(f32(voxel.x), f32(voxel.y));
    let px = layer_origin(layer) + (min_world + corners[vi]) * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0) - DEPTH_BIAS;
    out.pos = vec4<f32>(ndc, max(depth, 0.0), 1.0);
    out.lit = shadow_lit(voxel.x, voxel.y, layer);
    return out;
}

// Directional shading with the hard-shadow bit. A leaf voxel is drawn from one
// side only, but using the absolute normal dot keeps a leaf lit when the
// generated normal points away from the degenerate view direction.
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
    let green = mix(
        vec3<f32>(0.14, 0.32, 0.10),
        vec3<f32>(0.40, 0.68, 0.20),
        in.color,
    );
    let lit = in.lit != 0u;
    return vec4<f32>(shade(in.normal, green, lit), 1.0);
}
