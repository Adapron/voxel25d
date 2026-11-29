// Text overlay render pass.
//
// A single full-screen triangle. The fragment shader composites the FPS text
// atlas over a translucent panel in the top-left corner.

@vertex
fn vs_text(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(positions[vi], 0.0, 1.0);
}

@group(0) @binding(0) var text_atlas: texture_2d<f32>;
@group(0) @binding(1) var text_sampler: sampler;

@fragment
fn fs_text(@builtin(position) in: vec4<f32>) -> @location(0) vec4<f32> {
    let px = u32(clamp(in.x, 0.0, 1279.0));
    let py = u32(clamp(in.y, 0.0, 719.0));

    if px >= 6u && px <= 198u && py >= 6u && py <= 38u {
        var panel = vec4<f32>(0.02, 0.03, 0.06, 0.78);
        if px >= 14u && px < 198u && py >= 6u && py < 38u {
            let uv = vec2<f32>(f32(px - 14u) / 184.0, f32(py - 6u) / 32.0);
            let coverage = textureSample(text_atlas, text_sampler, uv).r;
            if coverage > 0.05 {
                panel = vec4<f32>(0.95, 0.98, 1.0, coverage);
            }
        }
        return panel;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
