//! Per-frame timing samples shared by the in-app frame graph and the CLI
//! `--frame-log` output.
//!
//! The renderer reports a [`RenderProfile`] for each frame; `main` turns it into
//! a [`FrameSample`] alongside the wall-clock delta and feeds it to both a
//! bounded [`FrameHistory`] (drawn by the graph pass) and the CSV logger.
//! Everything here is plain arithmetic, so it is unit-tested without a GPU.

use std::collections::VecDeque;

/// Frames retained by the in-app graph (~2 s at 60 FPS).
pub const FRAME_HISTORY: usize = 120;

/// One 60 FPS frame budget in microseconds, used for the reference line and the
/// "over budget" counts.
pub const FRAME_BUDGET_60_US: u64 = 16_667;

/// A 30 FPS frame budget in microseconds, used for the "over budget" counts.
pub const FRAME_BUDGET_30_US: u64 = 33_333;

/// Stable column order for `--frame-log`. `shadow_gpu_us` is empty when it was
/// not measured (i.e. without `--shadow-sync`).
pub const CSV_HEADER: &str = "frame,dt_us,render_us,sync_us,upload_us,surface_us,encode_us,submit_us,present_us,shadow_cpu_us,shadow_gpu_us,other_render_us,outside_render_us";

/// One rendered frame's timing breakdown.
///
/// `render_us` is the whole `Renderer::render` call; the four `*_us` stage
/// fields are nested inside it and must not be added to `dt_us` again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameSample {
    /// Wall-clock interval between redraws, including waits outside `render`.
    pub dt_us: u64,
    /// Whole `Renderer::render` call.
    pub render_us: u64,
    /// Command-encoder creation and chunk sync.
    pub sync_us: u64,
    /// Uniform/scene uploads.
    pub upload_us: u64,
    /// `get_current_texture()`; may include swapchain waits.
    pub surface_us: u64,
    /// Render-pass recording, blit and overlay.
    pub encode_us: u64,
    /// `queue.submit`.
    pub submit_us: u64,
    /// `queue.present`.
    pub present_us: u64,
    /// Shadow batch scheduling after present.
    pub shadow_cpu_us: u64,
    /// GPU duration of the shadow batch; `None` unless `--shadow-sync` measured
    /// it. This is GPU time, not CPU wall time, so it is not stacked into bars.
    pub shadow_gpu_us: Option<u64>,
    pub opaque_draw_calls: u32,
    pub transparent_draw_calls: u32,
    pub curve_draw_calls: u32,
    pub opaque_instances: u32,
    pub transparent_instances: u32,
    pub curve_instances: u32,
    pub chunks_loaded: usize,
    pub chunks_visible: usize,
}

impl FrameSample {
    /// Sum of the CPU stages measured inside `render_us`.
    pub fn stage_sum_us(&self) -> u64 {
        self.sync_us
            .saturating_add(self.upload_us)
            .saturating_add(self.surface_us)
            .saturating_add(self.encode_us)
            .saturating_add(self.submit_us)
            .saturating_add(self.present_us)
            .saturating_add(self.shadow_cpu_us)
    }

    /// Render time not attributed to a measured stage, clamped to zero.
    pub fn other_render_us(&self) -> u64 {
        self.render_us.saturating_sub(self.stage_sum_us())
    }

    /// Frame time spent outside `render`, clamped to zero.
    pub fn outside_render_us(&self) -> u64 {
        self.dt_us.saturating_sub(self.render_us)
    }

    /// Robust bar total: the real frame period in the common case, or `render_us`
    /// when a stage blocks enough that it exceeds the redraw interval.
    pub fn bar_total_us(&self) -> u64 {
        self.dt_us.max(self.render_us)
    }

    /// True when `render_us` exceeds `dt_us`; the graph marks this overflow.
    pub fn render_over_dt(&self) -> bool {
        self.render_us > self.dt_us
    }

    /// The stacked bar height in microseconds. Equals [`Self::bar_total_us`]
    /// whenever the measured stages fit inside `render_us`.
    pub fn stacked_total_us(&self) -> u64 {
        self.stage_sum_us()
            .saturating_add(self.other_render_us())
            .saturating_add(self.outside_render_us())
    }

    /// Formats one CSV row. `shadow_gpu_us` is left empty when unmeasured so the
    /// column count stays stable.
    pub fn csv_row(&self, frame: u64) -> String {
        let shadow_gpu = match self.shadow_gpu_us {
            Some(us) => us.to_string(),
            None => String::new(),
        };
        format!(
            "{frame},{},{},{},{},{},{},{},{},{},{shadow_gpu},{},{}",
            self.dt_us,
            self.render_us,
            self.sync_us,
            self.upload_us,
            self.surface_us,
            self.encode_us,
            self.submit_us,
            self.present_us,
            self.shadow_cpu_us,
            self.other_render_us(),
            self.outside_render_us(),
        )
    }
}

/// A fixed-capacity ring of the most recent frames, oldest first.
#[derive(Debug, Default)]
pub struct FrameHistory {
    samples: VecDeque<FrameSample>,
}

impl FrameHistory {
    pub fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(FRAME_HISTORY),
        }
    }

    /// Appends a sample, dropping the oldest once `FRAME_HISTORY` is reached.
    pub fn push(&mut self, sample: FrameSample) {
        if self.samples.len() == FRAME_HISTORY {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &FrameSample> {
        self.samples.iter()
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }

    /// Aggregate statistics for the retained frames. Used by the debug panel.
    pub fn stats(&self) -> FrameStats {
        let samples: Vec<FrameSample> = self.samples.iter().copied().collect();
        FrameStats::from_samples(&samples)
    }
}

/// Summary statistics for one series of microsecond values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeriesStats {
    pub avg: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
}

impl SeriesStats {
    fn from_unsorted(values: &mut [u64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        values.sort_unstable();
        let sum: u128 = values.iter().map(|&v| v as u128).sum();
        Self {
            avg: (sum / values.len() as u128) as u64,
            p50: percentile(values, 50.0),
            p95: percentile(values, 95.0),
            p99: percentile(values, 99.0),
            max: *values.last().expect("non-empty"),
        }
    }
}

/// Aggregate statistics for a whole profiling run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub frames: usize,
    pub dt_us: SeriesStats,
    pub render_us: SeriesStats,
    pub over_16_67: usize,
    pub over_33_33: usize,
}

impl FrameStats {
    pub fn from_samples(samples: &[FrameSample]) -> Self {
        let mut dt: Vec<u64> = samples.iter().map(|s| s.dt_us).collect();
        let mut render: Vec<u64> = samples.iter().map(|s| s.render_us).collect();
        Self {
            frames: samples.len(),
            dt_us: SeriesStats::from_unsorted(&mut dt),
            render_us: SeriesStats::from_unsorted(&mut render),
            over_16_67: samples
                .iter()
                .filter(|s| s.dt_us > FRAME_BUDGET_60_US)
                .count(),
            over_33_33: samples
                .iter()
                .filter(|s| s.dt_us > FRAME_BUDGET_30_US)
                .count(),
        }
    }
}

/// Linearly interpolated percentile of an ascending-sorted slice. Returns `0`
/// for an empty slice and clamps `percentile` to `[0, 100]`.
pub fn percentile(sorted: &[u64], percentile: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let p = percentile.clamp(0.0, 100.0) / 100.0;
    let rank = p * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    if lower == upper {
        return sorted[lower];
    }
    let fraction = rank - lower as f64;
    let interpolated = sorted[lower] as f64 + (sorted[upper] - sorted[lower]) as f64 * fraction;
    interpolated.round() as u64
}

/// Returns the `n` slowest frames as `(original_index, sample)`, ordered by
/// `dt_us` then `render_us`, both descending.
pub fn slowest(samples: &[FrameSample], n: usize) -> Vec<(usize, FrameSample)> {
    let mut indices: Vec<usize> = (0..samples.len()).collect();
    indices.sort_by(|&a, &b| {
        samples[b]
            .dt_us
            .cmp(&samples[a].dt_us)
            .then_with(|| samples[b].render_us.cmp(&samples[a].render_us))
            .then_with(|| a.cmp(&b))
    });
    indices
        .into_iter()
        .take(n)
        .map(|i| (i, samples[i]))
        .collect()
}

/// Rounds a maximum value up to a readable 1/2/5×10^k scale that is at least
/// `reference_us` and 15% above `max_us`.
pub fn nice_scale_us(max_us: u64, reference_us: u64) -> u64 {
    let target = (max_us.max(reference_us).max(1) as f64) * 1.15;
    let exponent = target.log10().floor();
    let base = 10f64.powf(exponent);
    let normalized = target / base;
    let nice = if normalized <= 1.0 {
        1.0
    } else if normalized <= 2.0 {
        2.0
    } else if normalized <= 5.0 {
        5.0
    } else {
        10.0
    };
    ((nice * base).round() as u64).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(dt_us: u64, render_us: u64) -> FrameSample {
        FrameSample {
            dt_us,
            render_us,
            sync_us: 45,
            upload_us: 248,
            surface_us: 1201,
            encode_us: 618,
            submit_us: 4027,
            present_us: 339,
            shadow_cpu_us: 180,
            shadow_gpu_us: None,
            ..FrameSample::default()
        }
    }

    #[test]
    fn derived_accounting_splits_render_and_outside_time() {
        let s = sample(16_800, 6_900);
        assert_eq!(s.stage_sum_us(), 6_658);
        assert_eq!(s.other_render_us(), 242);
        assert_eq!(s.outside_render_us(), 9_900);
        assert_eq!(s.bar_total_us(), 16_800);
        assert_eq!(s.stacked_total_us(), 16_800);
        assert!(!s.render_over_dt());
    }

    #[test]
    fn render_over_dt_clamps_outside_to_zero() {
        let s = sample(15_000, 20_000);
        assert_eq!(s.outside_render_us(), 0);
        assert_eq!(s.other_render_us(), 13_342);
        assert_eq!(s.bar_total_us(), 20_000);
        assert_eq!(s.stacked_total_us(), 20_000);
        assert!(s.render_over_dt());
    }

    #[test]
    fn over_attributed_stages_clamp_other_to_zero() {
        let mut s = sample(10_000, 100);
        s.sync_us = 200;
        assert_eq!(s.other_render_us(), 0);
    }

    #[test]
    fn ring_buffer_keeps_the_most_recent_frames() {
        let mut history = FrameHistory::new();
        for i in 0..(FRAME_HISTORY + 10) {
            history.push(sample(i as u64, 0));
        }
        assert_eq!(history.len(), FRAME_HISTORY);
        assert_eq!(history.iter().next().unwrap().dt_us, 10);
        assert_eq!(
            history.iter().last().unwrap().dt_us,
            (FRAME_HISTORY + 9) as u64
        );
    }

    #[test]
    fn percentile_interpolates_and_handles_bounds() {
        let values = [10, 20, 30, 40, 50];
        assert_eq!(percentile(&values, 0.0), 10);
        assert_eq!(percentile(&values, 100.0), 50);
        assert_eq!(percentile(&values, 50.0), 30);
        assert_eq!(percentile(&values, 95.0), 48);
        assert_eq!(percentile(&[], 50.0), 0);
        assert_eq!(percentile(&[7], 99.0), 7);
        assert_eq!(percentile(&values, 250.0), 50);
    }

    #[test]
    fn stats_report_average_percentiles_and_threshold_counts() {
        let samples = [
            sample(10_000, 4_000),
            sample(20_000, 8_000),
            sample(40_000, 12_000),
        ];
        let stats = FrameStats::from_samples(&samples);
        assert_eq!(stats.frames, 3);
        assert_eq!(stats.dt_us.avg, 23_333);
        assert_eq!(stats.dt_us.p50, 20_000);
        assert_eq!(stats.dt_us.max, 40_000);
        assert_eq!(stats.render_us.avg, 8_000);
        assert_eq!(stats.over_16_67, 2);
        assert_eq!(stats.over_33_33, 1);
    }

    #[test]
    fn slowest_ranks_by_dt_then_render_and_keeps_indices() {
        let samples = [
            sample(5_000, 1_000),
            sample(30_000, 2_000),
            sample(30_000, 9_000),
            sample(1_000, 500),
        ];
        let ranked = slowest(&samples, 2);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0, 2);
        assert_eq!(ranked[1].0, 1);
        assert!(slowest(&samples, 0).is_empty());
        assert_eq!(slowest(&samples, 99).len(), 4);
    }

    #[test]
    fn csv_row_matches_the_documented_schema() {
        assert_eq!(
            CSV_HEADER.split(',').count(),
            sample(16_800, 6_900).csv_row(0).split(',').count()
        );
        let measured = FrameSample {
            shadow_gpu_us: Some(321),
            ..sample(16_800, 6_900)
        };
        assert_eq!(
            measured.csv_row(7),
            "7,16800,6900,45,248,1201,618,4027,339,180,321,242,9900"
        );
        let unmeasured = sample(16_800, 6_900);
        assert_eq!(
            unmeasured.csv_row(7),
            "7,16800,6900,45,248,1201,618,4027,339,180,,242,9900"
        );
        assert_eq!(
            CSV_HEADER,
            "frame,dt_us,render_us,sync_us,upload_us,surface_us,encode_us,submit_us,present_us,shadow_cpu_us,shadow_gpu_us,other_render_us,outside_render_us"
        );
    }

    #[test]
    fn nice_scale_rounds_up_to_readable_values() {
        assert_eq!(nice_scale_us(2_000, FRAME_BUDGET_60_US), 20_000);
        assert_eq!(
            nice_scale_us(FRAME_BUDGET_60_US, FRAME_BUDGET_60_US),
            20_000
        );
        // 40 ms * 1.15 = 46 ms -> next 1/2/5 step is 50 ms.
        assert_eq!(nice_scale_us(40_000, FRAME_BUDGET_60_US), 50_000);
        assert_eq!(nice_scale_us(0, 0), 2);
    }
}
