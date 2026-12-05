// Shared text overlay.
//
// The CPU bakes the bundled monospace face into `atlas` and uploads one quad per
// glyph in `glyphs`. `vs_panel`/`fs_panel` draw the translucent debug panel and
// `vs_text`/`fs_text` draw the glyph quads over it. Every coordinate is in the
// real viewport pixels from `params.viewport`; glyphs are clipped to the panel
// rectangle carried by their instance, so there is no hardcoded resolution and
// text from one panel cannot spill into another.

struct TextParams {
    viewport: vec2<f32>,
    panel_origin: vec2<f32>,
    panel_size: vec2<f32>,
    pad0: vec2<f32>,
    panel_color: vec4<f32>,
};

struct GlyphInstance {
    // Top-left corner in screen pixels.
    pos: vec2<f32>,
    // Quad size in pixels.
    size: vec2<f32>,
    uv_min: vec2<f32>,
    uv_max: vec2<f32>,
    color: vec4<f32>,
    // (x0, y0, x1, y1) clip rectangle in pixels.
    clip: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: TextParams;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;
@group(0) @binding(3) var<storage, read> glyphs: array<GlyphInstance>;

struct TextVertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) clip: vec4<f32>,
};

fn screen_to_clip(px: vec2<f32>) -> vec4<f32> {
    let ndc = vec2<f32>(
        px.x / params.viewport.x * 2.0 - 1.0,
        1.0 - px.y / params.viewport.y * 2.0,
    );
    return vec4<f32>(ndc, 0.0, 1.0);
}

@vertex
fn vs_text(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> TextVertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let glyph = glyphs[ii];
    let corner = corners[vi];
    var out: TextVertexOut;
    out.position = screen_to_clip(glyph.pos + corner * glyph.size);
    out.uv = mix(glyph.uv_min, glyph.uv_max, corner);
    out.color = glyph.color;
    out.clip = glyph.clip;
    return out;
}

@fragment
fn fs_text(in: TextVertexOut) -> @location(0) vec4<f32> {
    if in.position.x < in.clip.x || in.position.y < in.clip.y
        || in.position.x >= in.clip.z || in.position.y >= in.clip.w {
        discard;
    }
    let coverage = textureSample(atlas, atlas_sampler, in.uv).r;
    let alpha = coverage * in.color.a;
    if alpha <= 0.004 {
        discard;
    }
    return vec4<f32>(in.color.rgb, alpha);
}

@vertex
fn vs_panel(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(positions[vi], 0.0, 1.0);
}

@fragment
fn fs_panel(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let origin = params.panel_origin;
    let size = params.panel_size;
    if pos.x < origin.x || pos.y < origin.y
        || pos.x >= origin.x + size.x || pos.y >= origin.y + size.y {
        discard;
    }
    let edge = pos.x < origin.x + 1.0 || pos.x >= origin.x + size.x - 1.0
        || pos.y < origin.y + 1.0 || pos.y >= origin.y + size.y - 1.0;
    if edge {
        return vec4<f32>(0.20, 0.24, 0.32, 0.90);
    }
    return params.panel_color;
}
