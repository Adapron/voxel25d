// Frame-time graph overlay.
//
// One stacked vertical bar per frame in the history buffer. The first eight
// segments are CPU stages measured inside `render`, followed by unattributed
// render time and time spent outside `render`; together they stack to
// `max(dt, render)`. A 16.67 ms reference line and a legend of coloured squares
// are drawn here; all labels are emitted by the shared text renderer so this
// shader carries no bitmap font or packed character tables. The panel is placed
// from the real viewport uniform, never a hardcoded resolution.

struct GraphParams {
    viewport: vec2<f32>,
    panel_origin: vec2<f32>,
    panel_size: vec2<f32>,
    count: u32,
    scale_us: f32,
    reference_us: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

struct GraphSample {
    sync_us: f32,
    upload_us: f32,
    surface_us: f32,
    encode_us: f32,
    submit_us: f32,
    present_us: f32,
    shadow_cpu_us: f32,
    other_render_us: f32,
    outside_render_us: f32,
    total_us: f32,
    // Negative when `--shadow-sync` did not measure it; not stacked into bars.
    shadow_gpu_us: f32,
    // 1.0 when render_us > dt_us, used to mark the overflow.
    render_over_dt: f32,
};

@group(0) @binding(0) var<uniform> params: GraphParams;
@group(0) @binding(1) var<storage, read> samples: array<GraphSample>;

const SEGMENTS: u32 = 9u;
const LEGEND_COLS: u32 = 3u;
const LEGEND_ROWS: u32 = 4u;
const LEGEND_ITEMS: u32 = 12u;
const LEGEND_ROW_H: f32 = 15.0;
const LEGEND_SQUARE: f32 = 7.0;

@vertex
fn vs_graph(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(positions[vi], 0.0, 1.0);
}

fn segment_us(sample: GraphSample, index: u32) -> f32 {
    switch index {
        case 0u: { return sample.sync_us; }
        case 1u: { return sample.upload_us; }
        case 2u: { return sample.surface_us; }
        case 3u: { return sample.encode_us; }
        case 4u: { return sample.submit_us; }
        case 5u: { return sample.present_us; }
        case 6u: { return sample.shadow_cpu_us; }
        case 7u: { return sample.other_render_us; }
        case 8u: { return sample.outside_render_us; }
        default: { return 0.0; }
    }
}

fn segment_color(index: u32) -> vec3<f32> {
    switch index {
        case 0u: { return vec3<f32>(0.231, 0.510, 0.965); } // sync - blue
        case 1u: { return vec3<f32>(0.024, 0.714, 0.831); } // upload - cyan
        case 2u: { return vec3<f32>(0.961, 0.620, 0.043); } // surface - orange
        case 3u: { return vec3<f32>(0.133, 0.773, 0.369); } // encode - green
        case 4u: { return vec3<f32>(0.925, 0.282, 0.600); } // submit - pink
        case 5u: { return vec3<f32>(0.918, 0.702, 0.031); } // present - yellow
        case 6u: { return vec3<f32>(0.659, 0.333, 0.969); } // shadow cpu - purple
        case 7u: { return vec3<f32>(0.580, 0.639, 0.722); } // other render - grey
        case 8u: { return vec3<f32>(0.118, 0.227, 0.373); } // outside render - navy
        default: { return vec3<f32>(0.0, 0.0, 0.0); }
    }
}

fn legend_color(item: u32) -> vec3<f32> {
    switch item {
        case 9u: { return vec3<f32>(0.90, 0.90, 0.90); } // 16.67 ms line
        case 10u: { return vec3<f32>(1.0, 0.2, 0.2); } // overflow cap
        case 11u: { return vec3<f32>(0.639, 0.902, 0.208); } // shadow GPU marker
        default: { return segment_color(item); }
    }
}

@fragment
fn fs_graph(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let origin = params.panel_origin;
    let size = params.panel_size;
    if pos.x < origin.x || pos.y < origin.y
        || pos.x >= origin.x + size.x || pos.y >= origin.y + size.y {
        return vec4<f32>(0.0);
    }

    var color = vec4<f32>(0.02, 0.03, 0.06, 0.82);

    // Border.
    if pos.x < origin.x + 1.0 || pos.x >= origin.x + size.x - 1.0
        || pos.y < origin.y + 1.0 || pos.y >= origin.y + size.y - 1.0 {
        color = vec4<f32>(0.20, 0.24, 0.32, 0.9);
    }

    let plot_left = origin.x + 8.0;
    let plot_right = origin.x + size.x - 8.0;
    let plot_top = origin.y + 24.0;
    let legend_h = f32(LEGEND_ROWS) * LEGEND_ROW_H + 4.0;
    let plot_bottom = origin.y + size.y - legend_h - 4.0;
    let plot_w = max(plot_right - plot_left, 1.0);
    let plot_h = max(plot_bottom - plot_top, 1.0);
    let in_plot = pos.x >= plot_left && pos.x <= plot_right && pos.y >= plot_top && pos.y <= plot_bottom;

    // Mid-plot grid.
    if in_plot && abs(pos.y - (plot_bottom - plot_h * 0.5)) < 0.5 {
        color = vec4<f32>(0.12, 0.15, 0.22, 1.0);
    }

    if params.count > 0u && params.scale_us > 0.0 {
        let count_f = f32(params.count);
        let slot = (pos.x - plot_left) / plot_w * count_f;
        if slot >= 0.0 && slot < count_f {
            let idx = u32(floor(slot));
            let sample = samples[idx];
            let slot_w = plot_w / count_f;
            let inset = max(slot_w * 0.12, 0.5);
            let bx0 = plot_left + f32(idx) * slot_w + inset;
            let bx1 = plot_left + f32(idx + 1u) * slot_w - inset;
            if pos.x >= bx0 && pos.x < bx1 && in_plot {
                var y0 = plot_bottom;
                for (var i = 0u; i < SEGMENTS; i = i + 1u) {
                    let h = (segment_us(sample, i) / params.scale_us) * plot_h;
                    let top = y0 - h;
                    if h > 0.0 && pos.y >= top && pos.y < y0 {
                        color = vec4<f32>(segment_color(i), 1.0);
                    }
                    y0 = top;
                }
                // `render_us > dt_us`: mark the overflowed bar top in red.
                if sample.render_over_dt > 0.5 {
                    let top = plot_bottom - (sample.total_us / params.scale_us) * plot_h;
                    if abs(pos.y - top) < 1.0 {
                        color = vec4<f32>(1.0, 0.2, 0.2, 1.0);
                    }
                }
                // Measured shadow GPU duration is a marker, not a stacked segment.
                if sample.shadow_gpu_us >= 0.0 {
                    let marker_y = plot_bottom - (sample.shadow_gpu_us / params.scale_us) * plot_h;
                    if abs(pos.y - marker_y) < 0.8 {
                        color = vec4<f32>(0.639, 0.902, 0.208, 1.0);
                    }
                }
            }
        }
    }

    // 16.67 ms reference line, drawn over the bars so it stays visible.
    if params.scale_us > 0.0 {
        let ref_y = plot_bottom - (params.reference_us / params.scale_us) * plot_h;
        if ref_y >= plot_top && ref_y <= plot_bottom && abs(pos.y - ref_y) < 0.8
            && pos.x >= plot_left && pos.x <= plot_right {
            color = vec4<f32>(0.90, 0.90, 0.90, 0.65);
        }
    }

    // Legend squares under the plot; the labels come from the text renderer.
    let legend_top = plot_bottom + 4.0;
    if pos.y >= legend_top && pos.y < origin.y + size.y - 2.0 && pos.x >= plot_left {
        let col_w = plot_w / f32(LEGEND_COLS);
        for (var i = 0u; i < LEGEND_ITEMS; i = i + 1u) {
            let item_x = plot_left + f32(i % LEGEND_COLS) * col_w;
            let item_y = legend_top + f32(i / LEGEND_COLS) * LEGEND_ROW_H;
            if pos.x >= item_x && pos.x < item_x + LEGEND_SQUARE
                && pos.y >= item_y + 1.0 && pos.y < item_y + 1.0 + LEGEND_SQUARE {
                color = vec4<f32>(legend_color(i), 1.0);
            }
        }
    }

    return color;
}
