//! Incremental shadow rebuild state: column queue, stage machine, target
//! tracking, and submission. Separated from renderer orchestration so the
//! pacing policy can be tested and reasoned about on its own.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use glam::Vec3;

use voxel25d::objects::ObjectWorld;
use voxel25d::shadows::ShadowGrid;
use voxel25d::world::CHUNK_SIZE;

use super::types::{ShadowBatch, ShadowParams};
use super::{Renderer, passes, unit_or_up};

/// Default shadow columns processed per frame. A 160x160 grid (25,600 columns)
/// rebuilds in four batches per column stage, and the worst-case 384x384 grid
/// (147,456 columns) in nineteen. Override with `--shadow-budget=<columns>`;
/// `0` disables batching.
pub const DEFAULT_SHADOW_COLUMNS_PER_FRAME: u32 = 8_000;

/// Accumulates the world-space AABB of everything the shadow grid must cover.
#[derive(Default)]
struct SceneBounds {
    min: [i32; 2],
    max: [i32; 2],
    any: bool,
}

impl SceneBounds {
    fn include(&mut self, min_x: i32, min_y: i32, max_x: i32, max_y: i32) {
        if !self.any {
            self.min = [min_x, min_y];
            self.max = [max_x, max_y];
            self.any = true;
            return;
        }
        self.min[0] = self.min[0].min(min_x);
        self.min[1] = self.min[1].min(min_y);
        self.max[0] = self.max[0].max(max_x);
        self.max[1] = self.max[1].max(max_y);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ShadowTarget {
    grid: Option<ShadowGrid>,
    scene_revision: (u64, u64),
    sun: [f32; 3],
    params: ShadowParams,
}

/// One phase of an incremental shadow rebuild.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShadowStage {
    /// Clear both bitmask sections before a full rebuild.
    Clear,
    /// Build analytic terrain caster bits for queued columns.
    BuildCaster,
    /// Scatter curve and object casters once the terrain is complete.
    Scatter,
    /// Copy the active set's caster section for a sun-only update.
    CopyCaster,
    /// Clear only the result section before re-tracing rays.
    ClearResult,
    /// Trace sun rays for queued columns.
    Rays,
}

impl ShadowStage {
    fn label(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::BuildCaster => "build-caster",
            Self::Scatter => "scatter",
            Self::CopyCaster => "copy-caster",
            Self::ClearResult => "clear-result",
            Self::Rays => "rays",
        }
    }

    fn is_columns(self) -> bool {
        matches!(self, Self::BuildCaster | Self::Rays)
    }
}

/// FIFO of linear column ranges awaiting shadow work. A full rebuild queues
/// `[0, columns)`. Partial ranges can be appended (adjacent ones merge) for
/// targeted invalidation; the current rebuild path always queues the full grid.
#[derive(Debug, Default)]
struct ShadowQueue {
    ranges: VecDeque<(u32, u32)>,
}

impl ShadowQueue {
    /// Appends `[start, end)`, extending the last range when the new work
    /// overlaps or abuts it so one batch can cover both.
    fn push(&mut self, start: u32, end: u32) {
        if start >= end {
            return;
        }
        if let Some(last) = self.ranges.back_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            return;
        }
        self.ranges.push_back((start, end));
    }

    /// Removes and returns `(start, count)` for up to `budget` columns from the
    /// front range.
    fn take(&mut self, budget: u32) -> Option<(u32, u32)> {
        let (start, end) = *self.ranges.front()?;
        let count = budget.max(1).min(end - start);
        let next = start + count;
        if next == end {
            self.ranges.pop_front();
        } else {
            self.ranges.front_mut().expect("range exists").0 = next;
        }
        Some((start, count))
    }

    fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    fn remaining(&self) -> u32 {
        self.ranges.iter().map(|(start, end)| end - start).sum()
    }

    fn reset(&mut self, end: u32) {
        self.ranges.clear();
        self.push(0, end);
    }
}

/// A shadow rebuild spread across frames. It owns the target so a newer target
/// can queue behind it without disturbing the set the renderer is sampling.
pub(super) struct ShadowJob {
    target: ShadowTarget,
    /// Inactive set this job writes; swapped in only when every stage is done.
    set_index: usize,
    /// Remaining phases, front first.
    stages: VecDeque<ShadowStage>,
    /// Columns remaining in the current column stage.
    queue: ShadowQueue,
    total_columns: u32,
}

impl ShadowJob {
    /// Prepares the queue when the front stage is a per-column stage.
    fn enter_stage(&mut self) {
        if self.stages.front().is_some_and(|stage| stage.is_columns()) {
            self.queue.reset(self.total_columns);
        }
    }
}

/// Ordered phases for a rebuild. A sun-only update skips the caster build and
/// copies the active caster section instead.
fn shadow_stages(reuse_casters: bool) -> VecDeque<ShadowStage> {
    let mut stages = VecDeque::new();
    if reuse_casters {
        stages.push_back(ShadowStage::CopyCaster);
        stages.push_back(ShadowStage::ClearResult);
    } else {
        stages.push_back(ShadowStage::Clear);
        stages.push_back(ShadowStage::BuildCaster);
        stages.push_back(ShadowStage::Scatter);
    }
    stages.push_back(ShadowStage::Rays);
    stages
}

impl Renderer {
    /// World-aligned grid covering every loaded terrain chunk, placed object and
    /// rasterised curve voxel. Terrain casters are analytic, but the grid still
    /// has to contain every rendered column so the shadow result can be looked
    /// up from the fragment shaders.
    fn shadow_grid_geometry(&self, objects: &ObjectWorld) -> Option<ShadowGrid> {
        let mut required_chunks = SceneBounds::default();
        let mut preferred_scene = SceneBounds::default();
        let chunk = CHUNK_SIZE as i32;
        for pos in &self.chunk_order {
            let offset = pos.world_offset();
            required_chunks.include(offset[0], offset[1], offset[0] + chunk, offset[1] + chunk);
            preferred_scene.include(offset[0], offset[1], offset[0] + chunk, offset[1] + chunk);
        }
        for object in objects.objects() {
            let [width, height, _] = object.kind.dimensions();
            let x = object.position.x.round() as i32;
            let y = object.position.y.round() as i32;
            preferred_scene.include(x, y, x + width as i32, y + height as i32);
        }
        if let Some([min_x, min_y, max_x, max_y]) = self.curve_bounds {
            preferred_scene.include(min_x, min_y, max_x, max_y);
        }
        if !preferred_scene.any {
            return None;
        }
        if required_chunks.any {
            ShadowGrid::covering_required(
                required_chunks.min,
                required_chunks.max,
                preferred_scene.min,
                preferred_scene.max,
            )
        } else {
            ShadowGrid::covering(preferred_scene.min, preferred_scene.max)
        }
    }

    pub(super) fn desired_shadow_target(
        &self,
        objects: &ObjectWorld,
        sun_direction: Vec3,
    ) -> ShadowTarget {
        let grid = self.shadow_grid_geometry(objects);
        let sun = unit_or_up(sun_direction);
        let scene_revision = (objects.revision(), self.curve_revision);

        let params = match grid {
            Some(grid) => {
                let origin = grid.origin();
                let size = grid.size();
                ShadowParams {
                    origin,
                    size,
                    sun_direction: sun,
                    _padding: 0.0,
                }
            }
            None => ShadowParams {
                origin: [0, 0],
                size: [0, 0],
                sun_direction: sun,
                _padding: 0.0,
            },
        };

        ShadowTarget {
            grid,
            scene_revision,
            sun,
            params,
        }
    }

    /// Blocks until `submission` (or all queued work when `None`) finishes.
    /// Only used by the `--shadow-sync` profiling path.
    fn wait_for_gpu(&self, submission: Option<wgpu::SubmissionIndex>) {
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: Some(Duration::from_secs(10)),
        });
    }

    /// The target the render passes are currently sampling.
    fn active_shadow_target(&self) -> ShadowTarget {
        ShadowTarget {
            grid: self.shadow_grid,
            scene_revision: self.shadow_scene_revision.unwrap_or((u64::MAX, u64::MAX)),
            sun: self.shadow_sun,
            params: self.shadow_params,
        }
    }

    /// Per-frame column budget. `0` means "no limit": the whole grid is rebuilt
    /// in one batch, which is the pre-incremental behaviour and a useful control
    /// when profiling.
    fn shadow_budget(&self) -> u32 {
        if self.shadow_columns_per_frame == 0 {
            u32::MAX
        } else {
            self.shadow_columns_per_frame
        }
    }

    fn shadow_pass_context(
        &self,
        set_index: usize,
        words_per_section: u32,
    ) -> passes::ShadowPassContext<'_> {
        passes::ShadowPassContext {
            bind_group: &self.shadow_sets[set_index].compute_bind_group,
            words_per_section,
            curve_voxel_count: self.curve_voxel_count,
            object_types: &self.object_types,
            instances_bind_group: &self.shadow_instances_bind_group,
        }
    }

    /// Publishes a target with no grid: every voxel renders lit. A rebuild in
    /// flight is dropped because there is nothing left to compute.
    fn apply_empty_shadow_target(&mut self, target: ShadowTarget) {
        self.shadow_job = None;
        self.shadow_grid = None;
        self.shadow_scene_revision = Some(target.scene_revision);
        self.shadow_sun = target.sun;
        self.shadow_params = target.params;
        let set = &self.shadow_sets[self.active_shadow_set];
        self.queue
            .write_buffer(&set.params_buffer, 0, bytemuck::bytes_of(&target.params));
    }

    /// Starts a rebuild of `target` into the inactive set. A sun-only change
    /// (same grid and scene revision) copies the active caster section instead
    /// of rebuilding it, so only the rays have to be recomputed.
    fn start_shadow_job(&mut self, target: &ShadowTarget) {
        let Some(grid) = target.grid else {
            return;
        };
        let set_index = 1 - self.active_shadow_set;
        let reuse_casters = self.shadow_grid == target.grid
            && self.shadow_scene_revision == Some(target.scene_revision);
        self.queue.write_buffer(
            &self.shadow_sets[set_index].params_buffer,
            0,
            bytemuck::bytes_of(&target.params),
        );

        let total_columns = grid.size()[0] * grid.size()[1];
        let mut job = ShadowJob {
            target: target.clone(),
            set_index,
            stages: shadow_stages(reuse_casters),
            queue: ShadowQueue::default(),
            total_columns,
        };
        job.enter_stage();
        self.shadow_job = Some(job);
    }

    /// Advances the in-flight rebuild by at most one column batch and submits
    /// it. Cheap stages (clear, caster copy, scatter) may share a frame with a
    /// column batch to keep dispatch overhead down; the column budget itself is
    /// never exceeded, so a frame's shadow cost is bounded.
    fn advance_shadow_job(&mut self) {
        let Some(mut job) = self.shadow_job.take() else {
            return;
        };
        let words = job
            .target
            .grid
            .map(|grid| grid.words_per_section())
            .unwrap_or(0);
        let budget = self.shadow_budget();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shadow batch"),
            });
        let mut recorded = false;
        let mut batch_columns = 0u32;

        while let Some(stage) = job.stages.front().copied() {
            match stage {
                ShadowStage::Clear => {
                    let ctx = self.shadow_pass_context(job.set_index, words);
                    passes::shadow_clear(&mut encoder, &self.shadow_clear_pipeline, &ctx);
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::CopyCaster => {
                    let bytes = u64::from(words) * 4;
                    encoder.copy_buffer_to_buffer(
                        &self.shadow_sets[self.active_shadow_set].scene_buffer,
                        0,
                        &self.shadow_sets[job.set_index].scene_buffer,
                        0,
                        bytes,
                    );
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::ClearResult => {
                    passes::shadow_clear_result(
                        &mut encoder,
                        &self.shadow_clear_result_pipeline,
                        &self.shadow_sets[job.set_index].compute_bind_group,
                        words,
                    );
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::Scatter => {
                    let ctx = self.shadow_pass_context(job.set_index, words);
                    passes::shadow_scatter_scene(
                        &mut encoder,
                        &self.shadow_scatter_curves_pipeline,
                        &self.shadow_scatter_objects_pipeline,
                        &ctx,
                    );
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::BuildCaster | ShadowStage::Rays => {
                    let Some((start, count)) = job.queue.take(budget) else {
                        job.stages.pop_front();
                        job.enter_stage();
                        continue;
                    };
                    self.queue.write_buffer(
                        &self.shadow_batch_buffer,
                        0,
                        bytemuck::bytes_of(&ShadowBatch {
                            start,
                            count,
                            _padding: [0; 2],
                        }),
                    );
                    match stage {
                        ShadowStage::BuildCaster => passes::shadow_build_terrain_batch(
                            &mut encoder,
                            &self.shadow_build_terrain_pipeline,
                            &self.shadow_pass_context(job.set_index, words),
                            count,
                        ),
                        ShadowStage::Rays => passes::shadow_rays_batch(
                            &mut encoder,
                            &self.shadow_rays_pipeline,
                            &self.shadow_sets[job.set_index].compute_bind_group,
                            count,
                        ),
                        _ => unreachable!(),
                    }
                    recorded = true;
                    batch_columns += count;
                    if job.queue.is_empty() {
                        job.stages.pop_front();
                        job.enter_stage();
                    }
                    // The per-frame column budget is spent; any remaining stage
                    // starts on the next frame.
                    break;
                }
            }
        }

        let mut shadow_gpu_us = 0u128;
        if recorded {
            // Drain first so the measured interval only covers this batch, not
            // the frame submitted just before it.
            if self.shadow_sync {
                self.wait_for_gpu(None);
            }
            let gpu_start = Instant::now();
            let submission = self.queue.submit(Some(encoder.finish()));
            if self.shadow_sync {
                self.wait_for_gpu(Some(submission));
                shadow_gpu_us = gpu_start.elapsed().as_micros();
            }
        }

        if recorded {
            self.shadow_batches += 1;
            self.shadow_gpu_total_us += shadow_gpu_us;
        }
        self.profile.shadow_gpu_us = shadow_gpu_us;
        self.profile.shadow_columns = batch_columns;
        self.profile.shadow_remaining_columns = job.queue.remaining();
        if job.stages.is_empty() {
            self.active_shadow_set = job.set_index;
            self.shadow_params = job.target.params;
            self.shadow_sun = job.target.sun;
            self.shadow_scene_revision = Some(job.target.scene_revision);
            self.shadow_grid = job.target.grid;
            self.shadow_completed_jobs += 1;
            self.profile.shadow_stage = "done";
            self.profile.shadow_remaining_columns = 0;
        } else {
            self.profile.shadow_stage = job
                .stages
                .front()
                .map(|stage| stage.label())
                .unwrap_or("idle");
            self.shadow_job = Some(job);
        }
    }

    /// Called after the frame is submitted. Starts a rebuild when the sampled
    /// shadow target is stale, otherwise advances the one in flight. A newer
    /// target queues behind the in-flight rebuild instead of aborting it: this
    /// bounds per-frame work and guarantees forward progress under continuous
    /// changes, while the renderer keeps sampling the last complete set.
    pub(super) fn schedule_shadow_update(&mut self, desired: ShadowTarget) {
        if desired.grid.is_none() {
            self.shadow_job = None;
            if self.active_shadow_target() != desired {
                self.apply_empty_shadow_target(desired);
            }
            self.profile.shadow_columns = 0;
            self.profile.shadow_remaining_columns = 0;
            self.profile.shadow_stage = "idle";
            return;
        }
        if self.shadow_job.is_some() {
            self.advance_shadow_job();
            return;
        }
        if self.active_shadow_target() == desired {
            self.profile.shadow_columns = 0;
            self.profile.shadow_remaining_columns = 0;
            self.profile.shadow_stage = "idle";
            return;
        }
        self.start_shadow_job(&desired);
        self.advance_shadow_job();
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::ShadowParams;
    use super::*;

    #[test]
    fn shadow_queue_hands_out_budgeted_batches() {
        let mut queue = ShadowQueue::default();
        queue.reset(25_600);

        assert_eq!(queue.take(8_000), Some((0, 8_000)));
        assert_eq!(queue.take(8_000), Some((8_000, 8_000)));
        assert_eq!(queue.take(8_000), Some((16_000, 8_000)));
        assert_eq!(queue.remaining(), 1_600);
        assert_eq!(queue.take(8_000), Some((24_000, 1_600)));
        assert!(queue.is_empty());
        assert_eq!(queue.take(8_000), None);
    }

    #[test]
    fn shadow_queue_merges_adjacent_invalidation_ranges() {
        let mut queue = ShadowQueue::default();
        queue.push(10, 20);
        queue.push(20, 30);
        assert_eq!(queue.remaining(), 20);
        assert_eq!(queue.take(15), Some((10, 15)));
        queue.push(25, 40);
        assert_eq!(queue.take(u32::MAX), Some((25, 15)));
        assert!(queue.is_empty());
    }

    #[test]
    fn shadow_queue_batches_partition_the_grid() {
        for total in [1u32, 63, 64, 65, 25_600, 82_944] {
            for budget in [1u32, 3_000, 8_000, 100_000] {
                let mut queue = ShadowQueue::default();
                queue.reset(total);
                let mut next = 0;
                while let Some((start, count)) = queue.take(budget) {
                    assert_eq!(start, next, "batches must be contiguous");
                    assert!(count > 0 && count <= budget);
                    next += count;
                }
                assert_eq!(next, total, "every column must be covered exactly once");
            }
        }
    }

    #[test]
    fn shadow_queue_reset_drops_pending_and_requeues_everything() {
        let mut queue = ShadowQueue::default();
        queue.push(0, 100);
        assert_eq!(queue.take(40), Some((0, 40)));
        queue.reset(100);
        assert_eq!(queue.take(u32::MAX), Some((0, 100)));
        assert!(queue.is_empty());
    }

    #[test]
    fn shadow_stage_order_reuses_casters_for_sun_only_updates() {
        let full: Vec<_> = shadow_stages(false).into_iter().collect();
        assert_eq!(
            full,
            vec![
                ShadowStage::Clear,
                ShadowStage::BuildCaster,
                ShadowStage::Scatter,
                ShadowStage::Rays,
            ]
        );

        let sun_only: Vec<_> = shadow_stages(true).into_iter().collect();
        assert_eq!(
            sun_only,
            vec![
                ShadowStage::CopyCaster,
                ShadowStage::ClearResult,
                ShadowStage::Rays,
            ]
        );
    }

    #[test]
    fn shadow_job_queues_columns_only_for_column_stages() {
        let target = ShadowTarget {
            grid: None,
            scene_revision: (0, 0),
            sun: [0.0, 0.0, 1.0],
            params: ShadowParams {
                origin: [0, 0],
                size: [0, 0],
                sun_direction: [0.0, 0.0, 1.0],
                _padding: 0.0,
            },
        };
        let mut job = ShadowJob {
            target,
            set_index: 1,
            stages: shadow_stages(false),
            queue: ShadowQueue::default(),
            total_columns: 64,
        };
        job.enter_stage();
        assert!(job.queue.is_empty(), "clear must not queue columns");

        // Clear -> BuildCaster queues every column.
        job.stages.pop_front();
        job.enter_stage();
        assert_eq!(job.queue.remaining(), 64);

        // BuildCaster -> Scatter keeps no column work.
        assert_eq!(job.queue.take(64), Some((0, 64)));
        job.stages.pop_front();
        job.enter_stage();
        assert!(job.queue.is_empty());

        // Scatter -> Rays queues every column again.
        job.stages.pop_front();
        job.enter_stage();
        assert_eq!(job.queue.remaining(), 64);
    }
}
