//! Debug panel content.
//!
//! Builds the retained text lines for the in-app debug panel from data the
//! renderer already has: the smoothed FPS, the [`FrameStats`] of the recent
//! frame ring, the current [`RenderProfile`], chunk counts and the camera. The
//! panel is drawn by the shared text renderer; nothing here touches the GPU.

use glam::Vec2;

use voxel25d::camera::Camera;
use voxel25d::profile::FrameStats;

use super::RenderProfile;
use super::text::{TextLine, TextPanel};

pub const PANEL_LEFT: f32 = 6.0;
pub const PANEL_TOP: f32 = 6.0;
/// Font scale for panel text; line height comes from the text renderer.
pub const TEXT_SCALE: f32 = 0.55;

const PADDING_X: f32 = 8.0;
const PADDING_Y: f32 = 6.0;
const LINE_COLOR: [f32; 4] = [0.92, 0.95, 1.0, 1.0];
const FPS_COLOR: [f32; 4] = [0.70, 0.95, 0.75, 1.0];
const PANEL_COLOR: [f32; 4] = [0.02, 0.03, 0.06, 0.78];

pub struct DebugPanel {
    pub panel: TextPanel,
    pub lines: Vec<TextLine>,
}

impl DebugPanel {
    /// Bottom edge of the panel in pixels; the graph is placed below this.
    pub fn bottom(&self) -> f32 {
        self.panel.origin[1] + self.panel.size[1]
    }
}

fn ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    viewport: Vec2,
    fps: u32,
    stats: &FrameStats,
    profile: &RenderProfile,
    loaded: usize,
    visible: usize,
    camera: &Camera,
    layer: u32,
    line_height: f32,
    advance: f32,
) -> DebugPanel {
    let shadow_gpu = if profile.shadow_gpu_us > 0 {
        format!(
            "{:.2}",
            ms(profile.shadow_gpu_us.min(u64::MAX as u128) as u64)
        )
    } else {
        "--".to_string()
    };
    let camera_x = camera.position.x;
    let camera_y = camera.position.y;
    let chunk_x = (camera_x / voxel25d::world::CHUNK_SIZE as f32).floor() as i32;
    let chunk_y = (camera_y / voxel25d::world::CHUNK_SIZE as f32).floor() as i32;

    let mut texts = vec![
        format!(
            "FPS {}   render {:.1} ms   dt {:.1} ms",
            fps,
            ms(stats.render_us.avg),
            ms(stats.dt_us.avg)
        ),
        format!(
            "dt      avg {:>6.1}   p95 {:>6.1}   max {:>6.1} ms",
            ms(stats.dt_us.avg),
            ms(stats.dt_us.p95),
            ms(stats.dt_us.max)
        ),
        format!(
            "render  avg {:>6.1}   p95 {:>6.1}   max {:>6.1} ms",
            ms(stats.render_us.avg),
            ms(stats.render_us.p95),
            ms(stats.render_us.max)
        ),
        format!("chunks  {loaded} loaded   {visible} visible"),
        format!(
            "draws   {} opaque   {} transparent   {} curve",
            profile.opaque_draw_calls, profile.transparent_draw_calls, profile.curve_draw_calls
        ),
        format!(
            "inst    {} opaque   {} transparent   {} curve budget",
            profile.opaque_instances, profile.transparent_instances, profile.curve_instances
        ),
        format!(
            "cam     x {camera_x:.1}   y {camera_y:.1}   zoom {:.2}   layer {layer}",
            camera.zoom()
        ),
        format!(
            "chunk   ({chunk_x}, {chunk_y})   voxel ({}, {}, {layer})",
            camera_x.floor() as i32,
            camera_y.floor() as i32
        ),
        format!(
            "shadow  {}   cols {}   left {}   batches {}",
            profile.shadow_stage,
            profile.shadow_columns,
            profile.shadow_remaining_columns,
            profile.shadow_batches
        ),
        format!(
            "        gpu {shadow_gpu} ms   jobs {}   total {} ms",
            profile.shadow_completed_jobs,
            ms(profile.shadow_gpu_total_us.min(u64::MAX as u128) as u64)
        ),
        format!(
            "present {}   latency {}   viewport {}x{}",
            profile.present_mode, profile.frame_latency, viewport.x as u32, viewport.y as u32
        ),
    ];

    // A monospace face makes the character count an accurate width estimate.
    let characters = texts
        .iter()
        .map(|text| text.chars().count())
        .max()
        .unwrap_or(0);
    let max_width = (viewport.x - PANEL_LEFT * 2.0).max(80.0);
    let width = (characters as f32 * advance + PADDING_X * 2.0).clamp(80.0, max_width);
    let height = texts.len() as f32 * line_height + PADDING_Y * 2.0;
    let panel = TextPanel {
        origin: [PANEL_LEFT, PANEL_TOP],
        size: [width, height],
        color: PANEL_COLOR,
    };
    let clip = panel.clip();

    let mut lines = Vec::with_capacity(texts.len());
    for (index, text) in texts.drain(..).enumerate() {
        let color = if index == 0 { FPS_COLOR } else { LINE_COLOR };
        lines.push(
            TextLine::new(
                Vec2::new(
                    PANEL_LEFT + PADDING_X,
                    PANEL_TOP + PADDING_Y + index as f32 * line_height,
                ),
                TEXT_SCALE,
                color,
                text,
            )
            .with_clip(clip),
        );
    }

    DebugPanel { panel, lines }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel25d::profile::FrameSample;

    fn profile() -> RenderProfile {
        RenderProfile {
            render_us: 1234,
            sync_us: 1,
            upload_us: 2,
            surface_us: 3,
            encoding_us: 4,
            submit_us: 5,
            present_us: 6,
            graph_us: 0,
            opaque_draw_calls: 4,
            transparent_draw_calls: 3,
            opaque_instances: 40,
            transparent_instances: 30,
            curve_draw_calls: 1,
            curve_instances: 200,
            shadow_batch_us: 0,
            shadow_gpu_us: 0,
            shadow_gpu_total_us: 0,
            shadow_batches: 2,
            shadow_columns: 100,
            shadow_remaining_columns: 900,
            shadow_stage: "rays",
            shadow_completed_jobs: 1,
            present_mode: "Mailbox",
            frame_latency: 1,
        }
    }

    fn stats() -> FrameStats {
        FrameStats::from_samples(&[FrameSample {
            dt_us: 7_000,
            render_us: 3_000,
            ..FrameSample::default()
        }])
    }

    #[test]
    fn panel_reports_the_requested_fields() {
        let camera = Camera::new(Vec2::new(40.0, 70.0), 1.5, 0.4, 4.0);
        let panel = build(
            Vec2::new(1280.0, 720.0),
            144,
            &stats(),
            &profile(),
            49,
            28,
            &camera,
            64,
            16.0,
            8.0,
        );
        let text: Vec<&str> = panel.lines.iter().map(|line| line.text.as_str()).collect();
        assert!(text[0].starts_with("FPS 144"));
        assert!(
            text.iter()
                .any(|line| line.contains("chunks  49 loaded   28 visible"))
        );
        assert!(text.iter().any(|line| line.contains("layer 64")));
        assert!(text.iter().any(|line| line.contains("chunk   (1, 2)")));
        assert!(text.iter().any(|line| line.contains("shadow  rays")));
        assert!(text.iter().any(|line| line.contains("present Mailbox")));
        assert!(panel.panel.size[0] > 80.0);
        assert!(panel.bottom() > PANEL_TOP);
        for line in &panel.lines {
            assert_eq!(line.clip, panel.panel.clip());
        }
    }

    #[test]
    fn panel_width_is_clamped_to_the_viewport() {
        let camera = Camera::new(Vec2::ZERO, 1.0, 0.4, 4.0);
        let panel = build(
            Vec2::new(200.0, 200.0),
            60,
            &stats(),
            &profile(),
            0,
            0,
            &camera,
            0,
            16.0,
            8.0,
        );
        assert_eq!(panel.panel.size[0], 188.0);
    }
}
