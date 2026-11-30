// Curve render pass.
//
// Curves are evaluated and rasterised on the CPU (see src/curves.rs): every
// spline sample is snapped to the nearest whole voxel on its layer, and each
// voxel takes the material of the nearest control point. This pass draws one
// screen-facing quad per opaque curve voxel, projecting it with the same
// per-layer origins, scale and pixel snapping as the terrain and object passes.
// Transparent materials are discarded, so curves only ever draw opaque voxels.
//
// The projection mirrors src/projection.rs exactly. Globals/layer origins and
// the projection helpers are duplicated from opaque.wgsl because WGSL has no
// `#include`.

const WORLD_LAYERS: u32 = 120u;
// Drawn after terrain and objects; a tiny bias lets a curve win a same-layer tie
// against them while still being occluded by any nearer layer.
const DEPTH_BIAS: f32 = 2e-5;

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
    _padding: u32,
};

// One rasterised curve voxel: whole world voxel coordinates, its world layer and
// a material id. Layout mirrors `CurveVoxelGpu` in src/gpu.rs.
struct CurveVoxel {
    x: i32,
    y: i32,
    layer: u32,
    material: u32,
};

@group(0) @binding(0) var<uniform> g: Globals;
// [primary, secondary] colour per material id.
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 16>;
// Per-layer origins are uploaded from the shared src/projection.rs implementation.
@group(0) @binding(2) var<uniform> layer_origins: array<vec4<f32>, 60>;
@group(0) @binding(3) var<storage, read> curve_voxels: array<CurveVoxel>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) layer: u32,
    @location(1) @interpolate(flat) material: u32,
    @location(2) @interpolate(flat) checker: u32,
};

// Depth of layer z, or a non-positive value when invalid.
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

@vertex
fn vs_curves(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let voxel = curve_voxels[inst];
    out.layer = voxel.layer;
    out.material = voxel.material;
    // Match the terrain checkerboard, which is keyed on world texel parity.
    out.checker = u32((voxel.x + voxel.y) & 1);

    let d = layer_depth(voxel.layer);
    if voxel.layer >= WORLD_LAYERS || d <= 0.0 {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // degenerate, off-screen
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    // The voxel is already snapped to whole world coordinates, so its quad
    // covers exactly that voxel's footprint on the layer.
    let scale = layer_scale(d);
    let min_world = vec2<f32>(f32(voxel.x), f32(voxel.y));
    let px = layer_origin(voxel.layer) + (min_world + corners[vi]) * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0) - DEPTH_BIAS;
    out.pos = vec4<f32>(ndc, max(depth, 0.0), 1.0);
    return out;
}

@fragment
fn fs_curves(in: VsOut) -> @location(0) vec4<f32> {
    var color = palette[in.material * 2u];
    if in.checker == 1u {
        color = palette[in.material * 2u + 1u];
    }
    if color.a < 1.0 {
        discard; // Air and translucent materials are not drawn by the curve pass
    }
    return vec4<f32>(color.rgb, 1.0);
}
