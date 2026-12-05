//! In-app frame-time graph resources.
//!
//! A small uniform places the panel from the real viewport and a storage buffer
//! holds one stacked sample per frame; `graph.wgsl` rasterizes the bars, the
//! 16.67 ms reference line and a numeric scale. No full-resolution CPU texture
//! is uploaded per frame.

use glam::Vec2;

use voxel25d::profile::{
    FRAME_BUDGET_60_US, FRAME_HISTORY, FrameHistory, FrameSample, nice_scale_us,
};

use super::pipelines::Pipelines;
use super::types::{GraphParams, GraphSampleGpu};

/// Distance from the top of the window to the panel, leaving room for the FPS
/// text panel above it.
const PANEL_TOP: f32 = 44.0;
const PANEL_LEFT: f32 = 6.0;
const PANEL_MAX_WIDTH: f32 = 384.0;
const PANEL_MAX_HEIGHT: f32 = 232.0;
const PANEL_MIN_WIDTH: f32 = 280.0;
const PANEL_MIN_HEIGHT: f32 = 168.0;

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

    /// Uploads the history and returns whether the graph pass should run. The
    /// panel is placed from `viewport`, so it follows any window size.
    pub fn sync(
        &mut self,
        queue: &wgpu::Queue,
        history: &FrameHistory,
        viewport: Vec2,
        visible: bool,
    ) -> bool {
        let Some(params) = graph_params(history, viewport, visible) else {
            return false;
        };

        let gpu_samples: Vec<GraphSampleGpu> = history.iter().map(sample_to_gpu).collect();
        if !gpu_samples.is_empty() {
            queue.write_buffer(&self.samples, 0, bytemuck::cast_slice(&gpu_samples));
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        true
    }
}

/// Builds the panel uniform, or `None` when the graph is hidden or the window is
/// too small to show a readable panel.
fn graph_params(history: &FrameHistory, viewport: Vec2, visible: bool) -> Option<GraphParams> {
    if !visible {
        return None;
    }
    let width = (viewport.x - PANEL_LEFT * 2.0).min(PANEL_MAX_WIDTH);
    let height = (viewport.y - PANEL_TOP - 8.0).min(PANEL_MAX_HEIGHT);
    if width < PANEL_MIN_WIDTH || height < PANEL_MIN_HEIGHT {
        return None;
    }

    let max_total_us = history.iter().map(|s| s.bar_total_us()).max().unwrap_or(0);
    let scale_us = nice_scale_us(max_total_us, FRAME_BUDGET_60_US);
    let (label_lo, label_len) = pack_label(&format!("{:.1}ms", scale_us as f64 / 1000.0));

    Some(GraphParams {
        viewport: viewport.to_array(),
        panel_origin: [PANEL_LEFT, PANEL_TOP],
        panel_size: [width, height],
        count: history.len() as u32,
        scale_us: scale_us as f32,
        reference_us: FRAME_BUDGET_60_US as f32,
        max_ms: scale_us as f32 / 1000.0,
        label_len,
        label_lo,
        _padding: [0.0; 4],
    })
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

/// Packs up to eight label characters into four-bit nibbles. Digits map to
/// `0..=9`, `.` to `10`, `m` to `11` and `s` to `12`, matching `graph.wgsl`.
fn pack_label(text: &str) -> (u32, u32) {
    let mut packed = 0u32;
    let mut len = 0u32;
    for (index, ch) in text.chars().take(8).enumerate() {
        let Some(nibble) = label_nibble(ch) else {
            continue;
        };
        packed |= nibble << (index as u32 * 4);
        len = index as u32 + 1;
    }
    (packed, len)
}

fn label_nibble(ch: char) -> Option<u32> {
    match ch {
        '0'..='9' => Some(ch as u32 - '0' as u32),
        '.' => Some(10),
        'm' => Some(11),
        's' => Some(12),
        _ => None,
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
    fn labels_pack_into_nibbles() {
        // "16.7ms" -> 1 6 . 7 m s
        let (packed, len) = pack_label("16.7ms");
        assert_eq!(len, 6);
        assert_eq!(packed & 0xF, 1);
        assert_eq!((packed >> 4) & 0xF, 6);
        assert_eq!((packed >> 8) & 0xF, 10);
        assert_eq!((packed >> 12) & 0xF, 7);
        assert_eq!((packed >> 16) & 0xF, 11);
        assert_eq!((packed >> 20) & 0xF, 12);
    }

    #[test]
    fn labels_are_capped_at_eight_characters() {
        let (_, len) = pack_label("1234567890");
        assert_eq!(len, 8);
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
        assert!(graph_params(&history, Vec2::new(1280.0, 720.0), false).is_none());
        assert!(graph_params(&history, Vec2::new(100.0, 100.0), true).is_none());
        let params = graph_params(&history, Vec2::new(1280.0, 720.0), true).expect("visible");
        assert_eq!(params.count, 1);
        assert_eq!(params.panel_origin, [PANEL_LEFT, PANEL_TOP]);
        assert!(params.scale_us >= FRAME_BUDGET_60_US as f32);
    }
}
