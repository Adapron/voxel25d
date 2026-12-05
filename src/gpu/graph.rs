//! In-app frame-time graph resources and layout.
//!
//! A small uniform places the panel from the real viewport and a storage buffer
//! holds one stacked sample per frame; `graph.wgsl` rasterizes the bars, the
//! 16.67 ms reference line and the legend squares. The scale label and legend
//! names are emitted through the shared text renderer, so this module also
//! describes their pixel positions and returns them as [`TextLine`]s.

use glam::Vec2;

use voxel25d::profile::{
    FRAME_BUDGET_60_US, FRAME_HISTORY, FrameHistory, FrameSample, nice_scale_us,
};

use super::pipelines::Pipelines;
use super::text::TextLine;
use super::types::{GraphParams, GraphSampleGpu};

const PANEL_LEFT: f32 = 6.0;
const PANEL_MAX_WIDTH: f32 = 384.0;
const PANEL_MAX_HEIGHT: f32 = 232.0;
const PANEL_MIN_WIDTH: f32 = 280.0;
const PANEL_MIN_HEIGHT: f32 = 168.0;
/// Space between the graph panel and whatever is above it.
pub const PANEL_GAP: f32 = 6.0;

pub const LEGEND_COLS: usize = 3;
pub const LEGEND_ROWS: usize = 4;
pub const LEGEND_ITEMS: usize = 12;
/// Must match `LEGEND_ROW_H` in `graph.wgsl`.
pub const LEGEND_ROW_H: f32 = 15.0;

const LABEL_SCALE: f32 = 0.42;
const LEGEND_SCALE: f32 = 0.40;
const LABEL_COLOR: [f32; 4] = [0.92, 0.95, 1.0, 1.0];

pub struct LegendItem {
    pub name: &'static str,
    pub color: [f32; 3],
}

/// Legend order matches the shader's item indices.
pub const LEGEND: [LegendItem; LEGEND_ITEMS] = [
    LegendItem {
        name: "SYNC",
        color: [0.231, 0.510, 0.965],
    },
    LegendItem {
        name: "UPLOAD",
        color: [0.024, 0.714, 0.831],
    },
    LegendItem {
        name: "SURFACE",
        color: [0.961, 0.620, 0.043],
    },
    LegendItem {
        name: "ENCODE",
        color: [0.133, 0.773, 0.369],
    },
    LegendItem {
        name: "SUBMIT",
        color: [0.925, 0.282, 0.600],
    },
    LegendItem {
        name: "PRESENT",
        color: [0.918, 0.702, 0.031],
    },
    LegendItem {
        name: "SHADOW",
        color: [0.659, 0.333, 0.969],
    },
    LegendItem {
        name: "OTHER",
        color: [0.580, 0.639, 0.722],
    },
    LegendItem {
        name: "OUTSIDE",
        color: [0.118, 0.227, 0.373],
    },
    LegendItem {
        name: "BUDGET",
        color: [0.90, 0.90, 0.90],
    },
    LegendItem {
        name: "OVER",
        color: [1.0, 0.2, 0.2],
    },
    LegendItem {
        name: "GPU",
        color: [0.639, 0.902, 0.208],
    },
];

/// Where the graph panel and its contents were placed this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphLayout {
    pub origin: [f32; 2],
    pub size: [f32; 2],
    /// Plot rectangle `(left, top, right, bottom)` in pixels.
    pub plot: [f32; 4],
    pub legend_top: f32,
    pub label: String,
}

impl GraphLayout {
    pub fn clip(&self) -> [f32; 4] {
        [
            self.origin[0],
            self.origin[1],
            self.origin[0] + self.size[0],
            self.origin[1] + self.size[1],
        ]
    }

    /// Scale label plus one name per legend item, ready for the text renderer.
    pub fn text_lines(&self) -> Vec<TextLine> {
        let clip = self.clip();
        let mut lines = Vec::with_capacity(1 + LEGEND_ITEMS);
        lines.push(
            TextLine::new(
                Vec2::new(self.plot[0], self.origin[1] + 5.0),
                LABEL_SCALE,
                LABEL_COLOR,
                self.label.clone(),
            )
            .with_clip(clip),
        );
        let col_w = (self.plot[2] - self.plot[0]) / LEGEND_COLS as f32;
        for (index, item) in LEGEND.iter().enumerate() {
            let x = self.plot[0] + (index % LEGEND_COLS) as f32 * col_w + 10.0;
            let y = self.legend_top + (index / LEGEND_COLS) as f32 * LEGEND_ROW_H - 1.0;
            lines.push(
                TextLine::new(
                    Vec2::new(x, y),
                    LEGEND_SCALE,
                    [item.color[0], item.color[1], item.color[2], 1.0],
                    format!(": {}", item.name),
                )
                .with_clip(clip),
            );
        }
        lines
    }
}

/// The graph's uniform, storage buffer, bind group and pipeline.
pub(super) struct GraphOverlay {
    pub pipeline: wgpu::RenderPipeline,
    pub bind_group: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    samples: wgpu::Buffer,
}

impl GraphOverlay {
    pub fn new(device: &wgpu::Device, pipelines: &Pipelines) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph params"),
            size: std::mem::size_of::<GraphParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let samples = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph samples"),
            size: (FRAME_HISTORY * std::mem::size_of::<GraphSampleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph bind group"),
            layout: &pipelines.graph_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: samples.as_entire_binding(),
                },
            ],
        });
        Self {
            pipeline: pipelines.graph.clone(),
            bind_group,
            uniform,
            samples,
        }
    }

    /// Uploads the history and returns the panel layout, or `None` when hidden
    /// or when the space below `panel_top` is too small for a readable panel.
    pub fn sync(
        &mut self,
        queue: &wgpu::Queue,
        history: &FrameHistory,
        viewport: Vec2,
        panel_top: f32,
        visible: bool,
    ) -> Option<GraphLayout> {
        let (params, layout) = graph_params(history, viewport, panel_top, visible)?;

        let gpu_samples: Vec<GraphSampleGpu> = history.iter().map(sample_to_gpu).collect();
        if !gpu_samples.is_empty() {
            queue.write_buffer(&self.samples, 0, bytemuck::cast_slice(&gpu_samples));
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        Some(layout)
    }
}

/// Builds the panel uniform and layout, or `None` when the graph is hidden or
/// the window is too small to show a readable panel below `panel_top`.
fn graph_params(
    history: &FrameHistory,
    viewport: Vec2,
    panel_top: f32,
    visible: bool,
) -> Option<(GraphParams, GraphLayout)> {
    if !visible || !panel_top.is_finite() {
        return None;
    }
    let width = (viewport.x - PANEL_LEFT * 2.0).min(PANEL_MAX_WIDTH);
    let height = (viewport.y - panel_top - 8.0).min(PANEL_MAX_HEIGHT);
    if width < PANEL_MIN_WIDTH || height < PANEL_MIN_HEIGHT {
        return None;
    }

    let max_total_us = history.iter().map(|s| s.bar_total_us()).max().unwrap_or(0);
    let scale_us = nice_scale_us(max_total_us, FRAME_BUDGET_60_US);
    let label = format!("{:.1} ms", scale_us as f64 / 1000.0);

    let plot_left = PANEL_LEFT + 8.0;
    let plot_right = PANEL_LEFT + width - 8.0;
    let plot_top = panel_top + 24.0;
    let legend_h = LEGEND_ROWS as f32 * LEGEND_ROW_H + 4.0;
    let plot_bottom = panel_top + height - legend_h - 4.0;

    let params = GraphParams {
        viewport: viewport.to_array(),
        panel_origin: [PANEL_LEFT, panel_top],
        panel_size: [width, height],
        count: history.len() as u32,
        scale_us: scale_us as f32,
        reference_us: FRAME_BUDGET_60_US as f32,
        _pad0: 0.0,
        _pad1: 0.0,
        _pad2: 0.0,
    };
    let layout = GraphLayout {
        origin: [PANEL_LEFT, panel_top],
        size: [width, height],
        plot: [plot_left, plot_top, plot_right, plot_bottom],
        legend_top: plot_bottom + 4.0,
        label,
    };
    Some((params, layout))
}

/// Converts a sample into the shader's stacked-bar layout. `shadow_gpu_us` is
/// negative when unmeasured so the shader can skip the marker.
fn sample_to_gpu(sample: &FrameSample) -> GraphSampleGpu {
    GraphSampleGpu {
        sync_us: sample.sync_us as f32,
        upload_us: sample.upload_us as f32,
        surface_us: sample.surface_us as f32,
        encode_us: sample.encode_us as f32,
        submit_us: sample.submit_us as f32,
        present_us: sample.present_us as f32,
        shadow_cpu_us: sample.shadow_cpu_us as f32,
        other_render_us: sample.other_render_us() as f32,
        outside_render_us: sample.outside_render_us() as f32,
        total_us: sample.bar_total_us() as f32,
        shadow_gpu_us: sample.shadow_gpu_us.map_or(-1.0, |us| us as f32),
        render_over_dt: if sample.render_over_dt() { 1.0 } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(dt_us: u64, render_us: u64) -> FrameSample {
        FrameSample {
            dt_us,
            render_us,
            sync_us: 1,
            upload_us: 2,
            surface_us: 3,
            encode_us: 4,
            submit_us: 5,
            present_us: 6,
            shadow_cpu_us: 7,
            ..FrameSample::default()
        }
    }

    #[test]
    fn samples_stack_to_the_bar_total() {
        let gpu = sample_to_gpu(&sample(16_800, 6_900));
        let stacked = gpu.sync_us
            + gpu.upload_us
            + gpu.surface_us
            + gpu.encode_us
            + gpu.submit_us
            + gpu.present_us
            + gpu.shadow_cpu_us
            + gpu.other_render_us
            + gpu.outside_render_us;
        assert_eq!(stacked, gpu.total_us);
        assert_eq!(gpu.total_us, 16_800.0);
        assert_eq!(gpu.shadow_gpu_us, -1.0);
        assert_eq!(gpu.render_over_dt, 0.0);
    }

    #[test]
    fn overflow_and_shadow_marker_are_represented() {
        let mut s = sample(10_000, 20_000);
        s.shadow_gpu_us = Some(321);
        let gpu = sample_to_gpu(&s);
        assert_eq!(gpu.total_us, 20_000.0);
        assert_eq!(gpu.render_over_dt, 1.0);
        assert_eq!(gpu.shadow_gpu_us, 321.0);
    }

    #[test]
    fn panel_is_hidden_when_toggled_off_or_too_small() {
        let mut history = FrameHistory::new();
        history.push(sample(16_800, 6_900));
        assert!(graph_params(&history, Vec2::new(1280.0, 720.0), 220.0, false).is_none());
        assert!(graph_params(&history, Vec2::new(100.0, 100.0), 6.0, true).is_none());
        let (params, layout) =
            graph_params(&history, Vec2::new(1280.0, 720.0), 220.0, true).expect("visible");
        assert_eq!(params.count, 1);
        assert_eq!(layout.origin, [PANEL_LEFT, 220.0]);
        assert!(params.scale_us >= FRAME_BUDGET_60_US as f32);
        assert!(layout.plot[3] < 220.0 + layout.size[1]);
    }

    #[test]
    fn text_lines_cover_the_scale_and_every_legend_item() {
        let mut history = FrameHistory::new();
        history.push(sample(16_800, 6_900));
        let (_, layout) =
            graph_params(&history, Vec2::new(1280.0, 720.0), 220.0, true).expect("visible");
        let lines = layout.text_lines();
        assert_eq!(lines.len(), 1 + LEGEND_ITEMS);
        assert!(lines[0].text.ends_with(" ms"));
        assert_eq!(lines[1].text, ": SYNC");
        assert_eq!(lines[LEGEND_ITEMS].text, ": GPU");
        for line in &lines {
            assert_eq!(line.clip, layout.clip());
        }
    }

    #[test]
    fn legend_names_match_the_shader_item_order() {
        let names: Vec<&str> = LEGEND.iter().map(|item| item.name).collect();
        assert_eq!(
            names,
            [
                "SYNC", "UPLOAD", "SURFACE", "ENCODE", "SUBMIT", "PRESENT", "SHADOW", "OTHER",
                "OUTSIDE", "BUDGET", "OVER", "GPU"
            ]
        );
    }
}
