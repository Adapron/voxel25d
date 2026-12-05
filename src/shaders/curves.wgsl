// Curve render pass.
//
// Curves are evaluated and rasterised on the CPU (see src/curves.rs): every
// spline sample is snapped to the nearest whole voxel on its layer, and each
// voxel takes the material of the nearest control point and a normal derived
// from the spline. This pass draws one screen-facing quad per opaque curve
// voxel, projecting it with the same per-layer origins, scale and pixel snapping
// as the terrain and object passes.
// Transparent materials are discarded, so curves only ever draw opaque voxels.
//
// The projection mirrors src/projection.rs exactly. Globals/layer origins and
// the projection helpers are duplicated from opaque.wgsl because WGSL has no
// `#include`.

const WORLD_LAYERS: u32 = 120u;
// Edge length of each material's cubic albedo block. Mirrors
// `MATERIAL_TEXTURE_SIZE` in src/textures.rs.
const TEXTURE_SIZE: u32 = 16u;
// Drawn after terrain and objects; a tiny bias lets a curve win a same-layer tie
// against them while still being occluded by any nearer layer.
const DEPTH_BIAS: f32 = 2e-5;
// Fraction of the albedo kept where the surface faces away from the sun.
const AMBIENT: f32 = 0.35;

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

// One rasterised curve voxel: whole world voxel coordinates, its world layer, a
// material id, its generated surface normal and its albedo coordinate in the
// curve's local (control-point-relative) space. Layout mirrors `CurveVoxelGpu`
// in src/gpu/types.rs.
struct CurveVoxel {
    x: i32,
    y: i32,
    layer: u32,
    material: u32,
    normal: vec3<f32>,
    _padding: f32,
    texture: vec3<i32>,
    _padding2: i32,
};

@group(0) @binding(0) var<uniform> g: Globals;
// Opacity in `.a` per material id.
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 8>;
// Per-layer origins are uploaded from the shared src/projection.rs implementation.
@group(0) @binding(2) var<uniform> layer_origins: array<vec4<f32>, 60>;
@group(0) @binding(3) var<storage, read> curve_voxels: array<CurveVoxel>;
// One cubic albedo block per material, stacked along the depth axis.
@group(0) @binding(4) var material_textures: texture_3d<f32>;
// Per-voxel hard shadow mask, computed once per visible voxel by shadows.wgsl.
@group(0) @binding(5) var<storage, read> shadow_scene: array<u32>;
@group(0) @binding(6) var<uniform> shadow_params: ShadowParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) layer: u32,
    @location(1) @interpolate(flat) material: u32,
    @location(2) @interpolate(flat) voxel_xy: vec2<i32>,
    @location(3) @interpolate(flat) normal: vec3<f32>,
    @location(4) @interpolate(flat) texture: vec3<i32>,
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

// Positive remainder so negative world coordinates still map into [0, modulus).
fn positive_mod(value: i32, modulus: i32) -> i32 {
    return ((value % modulus) + modulus) % modulus;
}

@vertex
fn vs_curves(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let voxel = curve_voxels[inst];
    out.layer = voxel.layer;
    out.material = voxel.material;
    out.voxel_xy = vec2<i32>(voxel.x, voxel.y);
    out.normal = voxel.normal;
    out.texture = voxel.texture;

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

// Whether the per-voxel shadow pass left this world voxel unlit. The mask is
// indexed by world voxel, so every pixel covering the voxel reuses one bit.
// Voxels outside the grid are treated as lit.
fn shadowed(world: vec3<i32>) -> bool {
    if world.z < 0 || world.z >= i32(WORLD_LAYERS) {
        return false;
    }
    let lx = world.x - shadow_params.origin.x;
    let ly = world.y - shadow_params.origin.y;
    if lx < 0 || ly < 0 || u32(lx) >= shadow_params.size.x || u32(ly) >= shadow_params.size.y {
        return false;
    }
    let bits = shadow_params.size.x * shadow_params.size.y * WORLD_LAYERS;
    let section_words = (bits + 31u) / 32u;
    let index = (u32(world.z) * shadow_params.size.y + u32(ly)) * shadow_params.size.x
        + u32(lx);
    // The bit is set when the voxel can see the sun.
    let word = shadow_scene[section_words + index / 32u];
    return (word & (1u << (index % 32u))) == 0u;
}

// Directional shading from the voxel normal. The normal overlay replaces the
// shaded albedo with the classic RGB normal encoding. A hard shadow removes the
// sun term but keeps ambient light.
fn shade(normal: vec3<f32>, albedo: vec3<f32>, world: vec3<i32>) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = max(dot(normal, g.sun_direction), 0.0);
    let sun_visibility = select(1.0, 0.0, shadowed(world));
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse * sun_visibility);
}

@fragment
fn fs_curves(in: VsOut) -> @location(0) vec4<f32> {
    let alpha = palette[in.material].a;
    if alpha < 1.0 {
        discard; // Air and translucent materials are not drawn by the curve pass
    }

    // Albedo is sampled in the curve's local space, so the texture stays glued
    // to the spline instead of sliding through the world.
    let size = i32(TEXTURE_SIZE);
    let coord = vec3<i32>(
        positive_mod(in.texture.x, size),
        positive_mod(in.texture.y, size),
        i32(in.material) * size + positive_mod(in.texture.z, size),
    );
    let world = vec3<i32>(in.voxel_xy.x, in.voxel_xy.y, i32(in.layer));
    return vec4<f32>(shade(in.normal, textureLoad(material_textures, coord, 0).rgb, world), 1.0);
}
