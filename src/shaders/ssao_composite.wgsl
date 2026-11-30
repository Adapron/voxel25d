// Screen-space ambient occlusion: final composite.
//
// Multiplies the smoothed occlusion term into the scene colour at the same
// half-resolution texel grid. Both inputs are loaded with textureLoad, so the
// multiply is texel-exact and the blit that follows stays a plain upsample.

@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var ao: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vi], 0.0, 1.0);
    return out;
}

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy);
    let color = textureLoad(scene, coord, 0);
    let occlusion = clamp(textureLoad(ao, coord, 0).r, 0.0, 1.0);
    return vec4<f32>(color.rgb * occlusion, color.a);
}
