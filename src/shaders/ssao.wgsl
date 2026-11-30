// Screen-space ambient occlusion: raw occlusion term.
//
// Runs at the half-resolution scene size after the transparent pass, using the
// depth buffer left behind by the scene passes. For every covered pixel it
// reconstructs the world position from the linear depth (mirrors
// `Projection::unproject_depth` in src/projection.rs), samples a small
// hemisphere kernel around it in world space, projects those samples back to
// the screen, and measures how much nearer geometry sits in the neighbourhood.
//
// The result is a single occlusion factor written to an `ao` target, which
// `ssao_blur.wgsl` smooths and `ssao_composite.wgsl` multiplies into the scene.
// The kernel is rotated per pixel to hide the low sample count, so the raw
// output is deliberately noisy and is never shown without the blur.
//
// The reconstruction needs the depth-dependent vertical shear of snapped mode,
// so the camera, projection and shear are passed in as a uniform rather than
// derived here. Sampling uses textureLoad, so no sampler is bound.

struct SsaoParams {
    viewport: vec2<f32>,
    near: f32,
    far: f32,
    zoom: f32,
    focal: f32,
    camera_height: f32,
    layer_height: f32,
    camera_xy: vec2<f32>,
    top_depth: f32,
    shear_px_per_depth: f32,
    radius: f32,
    strength: f32,
    bias: f32,
    _padding: f32,
};

@group(0) @binding(0) var depth_texture: texture_depth_2d;
@group(0) @binding(1) var<uniform> params: SsaoParams;

const KERNEL_SIZE: u32 = 12u;
const TAU: f32 = 6.28318530718;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_ssao(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vi], 0.0, 1.0);
    return out;
}

fn buffer_depth_to_view_depth(raw: f32) -> f32 {
    return params.near + clamp(raw, 0.0, 1.0) * (params.far - params.near);
}

fn depth_shear(d: f32) -> f32 {
    return (d - params.top_depth) * params.shear_px_per_depth;
}

// Pixel centre -> world position. Inverse of `screen_from_world`.
fn world_from_screen(pixel: vec2<f32>, raw_depth: f32) -> vec3<f32> {
    let d = buffer_depth_to_view_depth(raw_depth);
    let scale = params.zoom * params.focal / max(d, 1e-6);
    let rel = pixel - params.viewport * 0.5;
    let rel_y = rel.y - depth_shear(d);
    let world_xy = params.camera_xy + vec2<f32>(rel.x, rel_y) / scale;
    let world_z = (params.camera_height - d) / max(params.layer_height, 1e-6);
    return vec3<f32>(world_xy, world_z);
}

// World position -> pixel centre. Mirrors `Projection::project_depth`.
fn screen_from_world(world: vec3<f32>) -> vec2<f32> {
    let d = params.camera_height - world.z * params.layer_height;
    let scale = params.zoom * params.focal / max(d, 1e-6);
    return params.viewport * 0.5
        + (world.xy - params.camera_xy) * scale
        + vec2<f32>(0.0, depth_shear(d));
}

// Surface normal from the world-space derivatives of the depth-reconstructed
// position. The layer stack is a height field seen from above, so the normal is
// forced to point towards the camera.
fn reconstruct_normal(coord: vec2<i32>, position: vec3<f32>) -> vec3<f32> {
    let last = vec2<i32>(params.viewport) - vec2<i32>(1);
    let right = clamp(coord + vec2<i32>(1, 0), vec2<i32>(0), last);
    let down = clamp(coord + vec2<i32>(0, 1), vec2<i32>(0), last);
    let raw_right = textureLoad(depth_texture, right, 0);
    let raw_down = textureLoad(depth_texture, down, 0);
    if (raw_right >= 1.0 || raw_down >= 1.0) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let pr = world_from_screen(vec2<f32>(right) + 0.5, raw_right);
    let pd = world_from_screen(vec2<f32>(down) + 0.5, raw_down);
    let raw_normal = cross(pr - position, pd - position);
    let len = length(raw_normal);
    if (len < 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    var normal = raw_normal / len;
    if (normal.z < 0.0) {
        normal = -normal;
    }
    return normal;
}

// Tangent basis whose `z` column is the surface normal.
fn kernel_basis(normal: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.y) > 0.99);
    let tangent = normalize(cross(up, normal));
    let bitangent = cross(normal, tangent);
    return mat3x3<f32>(tangent, bitangent, normal);
}

// Per-pixel rotation so the small kernel does not band on flat surfaces.
fn hash_angle(cell: vec2<i32>) -> f32 {
    let x = bitcast<u32>(cell.x);
    let y = bitcast<u32>(cell.y);
    var h = (x * 1597334677u) ^ (y * 3812015801u) ^ (x >> 16u);
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = h ^ (h >> 13u);
    return (f32(h & 0xffffu) / 65535.0) * TAU;
}

@fragment
fn fs_ssao(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy);
    let raw = textureLoad(depth_texture, coord, 0);
    if (raw >= 1.0) {
        return vec4<f32>(1.0); // cleared depth: no occluders, no occlusion
    }

    let position = world_from_screen(in.pos.xy, raw);
    let basis = kernel_basis(reconstruct_normal(coord, position));

    var kernel = array<vec3<f32>, 12>(
        vec3<f32>(0.42, 0.31, 0.85),
        vec3<f32>(-0.51, 0.22, 0.83),
        vec3<f32>(0.18, -0.47, 0.86),
        vec3<f32>(-0.24, -0.36, 0.90),
        vec3<f32>(0.66, -0.18, 0.73),
        vec3<f32>(-0.72, -0.12, 0.68),
        vec3<f32>(0.34, 0.68, 0.65),
        vec3<f32>(-0.38, 0.62, 0.69),
        vec3<f32>(0.08, 0.10, 0.99),
        vec3<f32>(-0.12, -0.06, 0.99),
        vec3<f32>(0.55, 0.52, 0.65),
        vec3<f32>(-0.58, 0.45, 0.68),
    );

    let angle = hash_angle(coord);
    let rotation = mat2x2<f32>(cos(angle), sin(angle), -sin(angle), cos(angle));
    let size = vec2<i32>(params.viewport);

    var occlusion = 0.0;
    for (var i: u32 = 0u; i < KERNEL_SIZE; i = i + 1u) {
        let offset = kernel[i];
        let rotated = vec3<f32>(rotation * offset.xy, offset.z);
        let sample_position = position + basis * rotated * params.radius;

        // Samples pushed outside the valid depth range cannot be projected.
        let sample_view_depth =
            params.camera_height - sample_position.z * params.layer_height;
        if (sample_view_depth <= params.near) {
            continue;
        }
        let sample_coord = vec2<i32>(floor(screen_from_world(sample_position)));
        if (any(sample_coord < vec2<i32>(0)) || any(sample_coord >= size)) {
            continue;
        }

        let sample_raw = textureLoad(depth_texture, sample_coord, 0);
        if (sample_raw >= 1.0) {
            continue; // background cannot occlude
        }
        let stored_depth = buffer_depth_to_view_depth(sample_raw);
        let delta = sample_view_depth - stored_depth;
        if (delta > params.bias) {
            occlusion += clamp(1.0 - delta / params.radius, 0.0, 1.0);
        }
    }

    let ao = clamp(1.0 - params.strength * occlusion / f32(KERNEL_SIZE), 0.0, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}
