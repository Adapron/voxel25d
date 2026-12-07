// Grass patch render pass.
//
// A bunch is drawn as a small voxel volume with one quad per layer. Two
// independent template instances overlap to form one bunch; each instance gets
// its own phase, so the two groups move independently. Every layer quad is
// translated by a continuous wind + player shear, and the fragment samples the
// template at the inverse-translated coordinate. That makes the whole layer
// shear as a rigid texture translation, with different layers moving by
// different amounts (a bend) and no per-blade quads.
//
// Shadows are intentionally coarse: one centre point per bunch decides whether
// the whole bunch is lit. Grass never casts.

const WORLD_LAYERS: u32 = 180u;
// Edge length of each material's cubic albedo block. Mirrors
// `MATERIAL_TEXTURE_SIZE` in src/textures.rs.
const TEXTURE_SIZE: u32 = 16u;
// Same-layer tie bias; grass is drawn after terrain, before objects/curves.
const DEPTH_BIAS: f32 = 2e-5;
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

struct ShadowParams {
    origin: vec2<i32>,
    size: vec2<u32>,
    sun_direction: vec3<f32>,
    _padding: f32,
};

struct GrassParams {
    time: f32,
    wind_strength: f32,
    wind_frequency: f32,
    wind_speed: f32,
    wind_direction: vec2<f32>,
    player_position: vec2<f32>,
    player_velocity: vec2<f32>,
    player_radius: f32,
    player_strength: f32,
    _padding: vec4<f32>,
};

struct GrassVolumeInfo {
    layer_count: u32,
    template_index: u32,
    capacity: u32,
    _padding: u32,
    size: vec2<u32>,
    patch_size: f32,
    _padding2: f32,
};

struct GrassInstance {
    origin: vec2<f32>,
    base_layer: u32,
    _padding: u32,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 8>;
@group(0) @binding(2) var<uniform> layer_origins: array<vec4<f32>, 90>;
@group(0) @binding(3) var material_textures: texture_3d<f32>;
@group(0) @binding(4) var<storage, read> shadow_scene: array<u32>;
@group(0) @binding(5) var<uniform> shadow_params: ShadowParams;
@group(0) @binding(6) var<uniform> params: GrassParams;

@group(1) @binding(0) var volume_layers: texture_2d_array<u32>;
@group(1) @binding(1) var<uniform> volume: GrassVolumeInfo;
@group(1) @binding(2) var<storage, read> volume_bounds: array<vec4<u32>>;
@group(1) @binding(3) var volume_normals: texture_2d_array<f32>;
// A filterable solid/air mask. Bilinear sampling keeps the blade silhouette
// moving sub-voxel while the albedo/normal stay nearest (voxel-consistent).
@group(1) @binding(4) var volume_mask: texture_2d_array<f32>;
@group(1) @binding(5) var mask_sampler: sampler;

@group(2) @binding(0) var<storage, read> instances: array<GrassInstance>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) layer: u32,
    @location(1) @interpolate(flat) local_layer: u32,
    @location(2) @interpolate(flat) origin: vec2<f32>,
    @location(3) @interpolate(flat) shear: vec2<f32>,
    @location(4) @interpolate(flat) lit: u32,
};

fn layer_depth(z: u32) -> f32 {
    let d = g.camera_height - f32(z) * g.layer_height;
    if d > max(g.near, 1e-6) {
        return d;
    }
    return -1.0;
}

fn layer_scale(d: f32) -> f32 {
    return g.zoom * g.focal / d;
}

fn layer_origin(layer: u32) -> vec2<f32> {
    let packed = layer / 2u;
    let packed_origin = layer_origins[packed];
    if (layer % 2u) == 0u {
        return packed_origin.xy;
    }
    return packed_origin.zw;
}

fn positive_mod(value: i32, modulus: i32) -> i32 {
    return ((value % modulus) + modulus) % modulus;
}

fn normalize_or_zero(value: vec2<f32>) -> vec2<f32> {
    let length_squared = dot(value, value);
    if (length_squared <= 1e-12) {
        return vec2<f32>(0.0);
    }
    return value * inverseSqrt(length_squared);
}

fn hash_u32(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn instance_phase(origin: vec2<f32>, template_id: u32) -> f32 {
    let h = hash_u32(
        bitcast<u32>(origin.x)
            ^ (bitcast<u32>(origin.y) * 0x9e3779b1u)
            ^ (template_id * 0x85ebca77u),
    );
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn patch_centre(origin: vec2<f32>) -> vec2<f32> {
    return origin + vec2<f32>(volume.patch_size * 0.5);
}

// Travelling wind wave plus a small per-bunch flutter. `h` keeps the root
// anchored and bends the tip.
fn wind_offset(origin: vec2<f32>, phase: f32, h: f32) -> vec2<f32> {
    let direction = normalize_or_zero(params.wind_direction);
    let side = vec2<f32>(-direction.y, direction.x);
    let angle = dot(origin, direction) * params.wind_frequency + phase * 6.2831853;
    let gust = 0.65 + 0.35 * sin(params.time * 0.31 + dot(origin, vec2<f32>(0.07, 0.11)));
    let wave = sin(params.time * params.wind_speed + angle);
    let flutter = sin(params.time * 3.1 + angle * 2.3) * 0.2;
    let bend = (wave * gust + flutter) * params.wind_strength * pow(h, 1.6);
    let cross = sin(params.time * 1.7 + angle * 1.3) * 0.25
        * params.wind_strength * pow(h, 1.6);
    return direction * bend + side * cross;
}

// The player's ground position parts the patch away from itself, with a bias
// along the movement direction. Speed-gated, so a stationary camera has no
// effect.
fn player_offset(origin: vec2<f32>, h: f32) -> vec2<f32> {
    let delta = patch_centre(origin) - params.player_position;
    let d2 = dot(delta, delta);
    let speed = length(params.player_velocity);
    if (speed < 1e-3) {
        return vec2<f32>(0.0);
    }
    let falloff = exp(-d2 / (params.player_radius * params.player_radius));
    let radial = delta * inverseSqrt(max(d2, 1e-4));
    let direction = normalize_or_zero(
        radial * 0.65 + (params.player_velocity / speed) * 0.35,
    );
    let amount = falloff * min(speed, 60.0) * params.player_strength * h * h;
    return direction * amount;
}

fn words_per_section() -> u32 {
    return (shadow_params.size.x * shadow_params.size.y * WORLD_LAYERS + 31u) / 32u;
}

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
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    let layers = max(volume.layer_count, 1u);
    let local_layer = layers - 1u - (inst % layers);
    let index = volume.template_index * volume.capacity + inst / layers;
    let instance = instances[index];

    let layer = instance.base_layer + local_layer;
    out.layer = layer;
    out.local_layer = local_layer;
    out.origin = instance.origin;

    let d = layer_depth(layer);
    let bounds = volume_bounds[local_layer];
    if layer >= WORLD_LAYERS
        || d <= 0.0
        || bounds.z <= bounds.x
        || bounds.w <= bounds.y {
        out.shear = vec2<f32>(0.0);
        out.lit = 1u;
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let h = f32(local_layer) / f32(max(layers - 1u, 1u));
    let phase = instance_phase(instance.origin, volume.template_index);
    let shear = wind_offset(instance.origin, phase, h) + player_offset(instance.origin, h);
    out.shear = shear;

    // One shadow sample per bunch: the patch centre decides the whole bunch.
    let centre_shear = wind_offset(instance.origin, phase, 0.5)
        + player_offset(instance.origin, 0.5);
    let centre = patch_centre(instance.origin) + centre_shear;
    let centre_layer = min(instance.base_layer + layers / 2u, WORLD_LAYERS - 1u);
    out.lit = shadow_lit(i32(round(centre.x)), i32(round(centre.y)), centre_layer);

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let scale = layer_scale(d);
    let min_world = instance.origin + vec2<f32>(f32(bounds.x), f32(bounds.y)) + shear;
    let bounds_size = vec2<f32>(f32(bounds.z - bounds.x), f32(bounds.w - bounds.y));
    let px = layer_origin(layer) + min_world * scale + corners[vi] * bounds_size * scale;
    let ndc = vec2<f32>(px.x / g.viewport.x * 2.0 - 1.0, 1.0 - px.y / g.viewport.y * 2.0);
    let depth = clamp((d - g.near) / (g.far - g.near), 0.0, 1.0) - DEPTH_BIAS;
    out.pos = vec4<f32>(ndc, max(depth, 0.0), 1.0);
    return out;
}

fn shade_lit(normal: vec3<f32>, albedo: vec3<f32>, lit: bool) -> vec3<f32> {
    if g.show_normals != 0u {
        return normal * 0.5 + vec3<f32>(0.5);
    }
    let diffuse = max(dot(normal, g.sun_direction), 0.0);
    let sun_visibility = select(0.0, 1.0, lit);
    return albedo * (AMBIENT + (1.0 - AMBIENT) * diffuse * sun_visibility);
}

@fragment
fn fs_grass(in: VsOut) -> @location(0) vec4<f32> {
    let d = layer_depth(in.layer);
    if d <= 0.0 {
        discard;
    }
    let scale = layer_scale(d);
    let layer_origin_px = layer_origin(in.layer);
    let q = (in.pos.xy - (layer_origin_px + in.origin * scale)) / scale;
    let source = q - in.shear;
    let local = vec2<i32>(floor(source));
    let size = vec2<i32>(volume.size);
    if any(local < vec2<i32>(0)) || any(local >= size) {
        discard;
    }

    // Sub-voxel silhouette: sample the solid/air mask linearly.
    let uv = (source + vec2<f32>(0.5)) / vec2<f32>(size);
    let mask = textureSampleLevel(volume_mask, mask_sampler, uv, i32(in.local_layer), 0.0).r;
    if (mask < 0.5) {
        discard;
    }

    let material = textureLoad(volume_layers, local, i32(in.local_layer), 0).r;
    let alpha = palette[material].a;
    if alpha < 1.0 {
        discard;
    }
    let normal = textureLoad(volume_normals, local, i32(in.local_layer), 0).xyz;
    let coord = vec3<i32>(
        positive_mod(local.x, i32(TEXTURE_SIZE)),
        positive_mod(local.y, i32(TEXTURE_SIZE)),
        i32(material) * i32(TEXTURE_SIZE) + positive_mod(i32(in.local_layer), i32(TEXTURE_SIZE)),
    );
    let albedo = textureLoad(material_textures, coord, 0).rgb;
    return vec4<f32>(shade_lit(normal, albedo, in.lit != 0u), 1.0);
}
