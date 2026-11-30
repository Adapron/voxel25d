// Screen-space ambient occlusion: separable smoothing pass.
//
// The raw occlusion term from `ssao.wgsl` is rotated per pixel to hide its low
// sample count, which leaves it visibly noisy. This pass runs twice (horizontal
// then vertical) over the half-resolution AO target, which is far cheaper than
// a single two-dimensional kernel of the same support.
//
// The weights are bilateral: a Gaussian along the blur axis multiplied by a
// depth-similarity term from the same depth buffer the occlusion pass used.
// Occlusion therefore smooths within a surface but never bleeds across a depth
// step (an object silhouette or a layer edge), which would show up as dark
// halos. Background pixels (cleared depth) blur only with other background
// pixels; since their AO is 1.0 that branch is an identity.

struct BlurParams {
    // One texel step along the blur axis, in pixels. Horizontal is (1, 0).
    texel_step: vec2<f32>,
    // Taps on each side of the centre pixel.
    radius: f32,
    // View-depth difference at which a tap's weight falls to zero.
    depth_threshold: f32,
};

@group(0) @binding(0) var ao_in: texture_2d<f32>;
@group(0) @binding(1) var depth_texture: texture_depth_2d;
@group(0) @binding(2) var<uniform> params: BlurParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_blur(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vi], 0.0, 1.0);
    return out;
}

fn gaussian_weight(tap: f32) -> f32 {
    let sigma = max(params.radius * 0.5, 1.0);
    let t = tap / sigma;
    return exp(-0.5 * t * t);
}

// Zero between surfaces at different depths, tapering to full weight on the
// centre surface. Background pairs always blur together (their AO is 1.0).
fn depth_weight(centre: f32, other: f32) -> f32 {
    let centre_background = centre >= 1.0;
    let other_background = other >= 1.0;
    if (centre_background != other_background) {
        return 0.0;
    }
    if (centre_background) {
        return 1.0;
    }
    let diff = abs(centre - other);
    return clamp(1.0 - diff / max(params.depth_threshold, 1e-5), 0.0, 1.0);
}

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(ao_in));
    let coord = vec2<i32>(in.pos.xy);
    let centre_depth = textureLoad(depth_texture, coord, 0);

    var sum = textureLoad(ao_in, coord, 0).r;
    var weight_sum = 1.0;

    let taps = i32(params.radius);
    for (var i: i32 = 1; i <= taps; i = i + 1) {
        let offset = vec2<i32>(params.texel_step * f32(i));
        for (var s: i32 = -1; s <= 1; s = s + 2) {
            let sample_coord = coord + offset * s;
            if (any(sample_coord < vec2<i32>(0)) || any(sample_coord >= size)) {
                continue;
            }
            let weight =
                gaussian_weight(f32(i)) * depth_weight(centre_depth, textureLoad(depth_texture, sample_coord, 0));
            if (weight <= 0.0) {
                continue;
            }
            sum += textureLoad(ao_in, sample_coord, 0).r * weight;
            weight_sum += weight;
        }
    }

    let ao = clamp(sum / max(weight_sum, 1e-5), 0.0, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}
