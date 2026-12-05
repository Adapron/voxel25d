//! Incremental shadow rebuild state: column queue, stage machine, target
//! tracking, submission, and the GPU resources those passes own. Separated from
//! renderer orchestration so the pacing policy and the shadow resource cluster
//! can be tested and reasoned about on their own.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use glam::Vec3;

use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::shadows::ShadowGrid;
use voxel25d::world::{CHUNK_SIZE, ChunkPos};

use super::types::{
    CurveHarvestParams, HarvestParams, ObjectVolumeGpu, RotateParams, ShadowBatch, ShadowParams,
};
use super::{passes, resources, unit_or_up};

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
    /// Copy the completed world-space result into every object's local shadow
    /// volume, so objects sample shadows in their own template space.
    Harvest,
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
            Self::Harvest => "harvest",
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
    /// Object kinds the mask's object casters were built from. The harvest
    /// pass only runs while the placed volumes still match this sequence,
    /// because the per-object harvest uniforms were written for these volumes.
    object_kinds: Vec<ObjectType>,
}

impl ShadowJob {
    /// Prepares the queue when the front stage is a per-column stage.
    fn enter_stage(&mut self) {
        if self.stages.front().is_some_and(|stage| stage.is_columns()) {
            self.queue.reset(self.total_columns);
        }
    }
}

/// Records the pose each object's harvest will reconstruct. Kept in step with
/// the destination volumes the scatter pass reads, so the harvested bits land in
/// the same world cells the mask was built from.
fn write_harvest_uniforms(
    queue: &wgpu::Queue,
    objects: &ObjectWorld,
    object_volumes: &[ObjectVolumeGpu],
) {
    for (volume, object) in object_volumes.iter().zip(objects.objects()) {
        let params = HarvestParams {
            rotate: RotateParams::new(object.rotation, volume.kind.dimensions(), volume.extent()),
            origin: object.rotated_origin().to_array(),
            base_layer: object.rotated_base_layer(),
            _padding: 0,
        };
        queue.write_buffer(&volume.harvest_uniform, 0, bytemuck::bytes_of(&params));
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
    stages.push_back(ShadowStage::Harvest);
    stages
}

/// Resources the shadow bind groups borrow from the rest of the renderer. The
/// renderer owns them; this bundle is passed on construction and whenever the
/// instance or curve buffers are reallocated.
pub(super) struct ShadowShared<'a> {
    pub voxel_layout: &'a wgpu::BindGroupLayout,
    pub curve_layout: &'a wgpu::BindGroupLayout,
    pub globals: &'a wgpu::Buffer,
    pub palette: &'a wgpu::Buffer,
    pub layer_origins: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub curve_voxels: &'a wgpu::Buffer,
    pub curve_shadows: &'a wgpu::Buffer,
    pub material_textures: &'a wgpu::TextureView,
}

pub(super) struct ShadowConfig {
    pub columns_per_frame: u32,
    pub sync: bool,
    pub initial_params: ShadowParams,
}

/// Cumulative shadow counters, mirrored into `RenderProfile` each frame.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ShadowStats {
    pub completed_jobs: u64,
    pub gpu_total_us: u128,
    pub batches: u64,
}

/// This frame's shadow work, mirrored into `RenderProfile`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ShadowStep {
    pub gpu_us: u128,
    pub columns: u32,
    pub remaining_columns: u32,
    pub stage: &'static str,
}

impl ShadowStep {
    const fn idle() -> Self {
        Self {
            gpu_us: 0,
            columns: 0,
            remaining_columns: 0,
            stage: "idle",
        }
    }
}

struct ShadowPipelines {
    clear: wgpu::ComputePipeline,
    clear_result: wgpu::ComputePipeline,
    build_terrain: wgpu::ComputePipeline,
    scatter_curves: wgpu::ComputePipeline,
    scatter_objects: wgpu::ComputePipeline,
    harvest_objects: wgpu::ComputePipeline,
    harvest_curves: wgpu::ComputePipeline,
    rays: wgpu::ComputePipeline,
}

impl ShadowPipelines {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        shadow_shader: &wgpu::ShaderModule,
        shadow_objects_shader: &wgpu::ShaderModule,
        bind_layout: &wgpu::BindGroupLayout,
        instances_layout: &wgpu::BindGroupLayout,
        object_layout: &wgpu::BindGroupLayout,
        harvest_shader: &wgpu::ShaderModule,
        harvest_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shadow_only_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow only pipeline layout"),
            bind_group_layouts: &[Some(bind_layout)],
            immediate_size: 0,
        });
        let compute = |label, module, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_only_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let shadow_objects_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow objects pipeline layout"),
                bind_group_layouts: &[
                    Some(bind_layout),
                    Some(instances_layout),
                    Some(object_layout),
                ],
                immediate_size: 0,
            });
        let scatter_objects = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shadow scatter objects pipeline"),
            layout: Some(&shadow_objects_layout),
            module: shadow_objects_shader,
            entry_point: Some("cs_scatter_objects"),
            compilation_options: Default::default(),
            cache: None,
        });
        let harvest_objects_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow harvest pipeline layout"),
                bind_group_layouts: &[Some(bind_layout), Some(harvest_layout)],
                immediate_size: 0,
            });
        let harvest_objects = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shadow harvest objects pipeline"),
            layout: Some(&harvest_objects_layout),
            module: harvest_shader,
            entry_point: Some("cs_harvest_objects"),
            compilation_options: Default::default(),
            cache: None,
        });
        let harvest_curves = compute(
            "shadow harvest curves pipeline",
            harvest_shader,
            "cs_harvest_curves",
        );
        Self {
            clear: compute("shadow clear pipeline", shadow_shader, "cs_clear_scene"),
            clear_result: compute(
                "shadow clear result pipeline",
                shadow_shader,
                "cs_clear_shadow",
            ),
            build_terrain: compute(
                "shadow build terrain pipeline",
                shadow_shader,
                "cs_build_terrain",
            ),
            scatter_curves: compute(
                "shadow scatter curves pipeline",
                shadow_shader,
                "cs_scatter_curves",
            ),
            rays: compute("shadow rays pipeline", shadow_shader, "cs_shadow"),
            scatter_objects,
            harvest_objects,
            harvest_curves,
        }
    }
}

/// One of the two shadow sets the renderer double-buffers between.
struct ShadowSet {
    scene_buffer: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    voxel_globals_bind_group: wgpu::BindGroup,
    curve_globals_bind_group: wgpu::BindGroup,
    compute_bind_group: wgpu::BindGroup,
}

impl ShadowSet {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shared: &ShadowShared<'_>,
        layout: &wgpu::BindGroupLayout,
        batch_buffer: &wgpu::Buffer,
        curve_harvest: &wgpu::Buffer,
        params: ShadowParams,
    ) -> Self {
        let scene_buffer = resources::shadow_scene_buffer(device);
        let params_buffer = resources::shadow_params_buffer(device, queue, params);
        let voxel_globals_bind_group = resources::voxel_globals_bind_group(
            device,
            shared.voxel_layout,
            shared.globals,
            shared.palette,
            shared.layer_origins,
            shared.instances,
            shared.material_textures,
            &scene_buffer,
            &params_buffer,
        );
        let curve_globals_bind_group = resources::curve_globals_bind_group(
            device,
            shared.curve_layout,
            shared.globals,
            shared.palette,
            shared.layer_origins,
            shared.curve_voxels,
            shared.material_textures,
            shared.curve_shadows,
        );
        let compute_bind_group = resources::shadow_compute_bind_group(
            device,
            layout,
            &scene_buffer,
            &params_buffer,
            shared.curve_voxels,
            batch_buffer,
            shared.curve_shadows,
            curve_harvest,
        );
        Self {
            scene_buffer,
            params_buffer,
            voxel_globals_bind_group,
            curve_globals_bind_group,
            compute_bind_group,
        }
    }
}

/// Owns every shadow GPU resource and all incremental-rebuild state, including
/// the cumulative counters the renderer mirrors into `RenderProfile`.
pub(super) struct ShadowRenderer {
    bind_layout: wgpu::BindGroupLayout,
    instances_layout: wgpu::BindGroupLayout,
    // Group 2 of the object scatter entry point: one object type's volume.
    object_layout: wgpu::BindGroupLayout,
    pipelines: ShadowPipelines,
    sets: [ShadowSet; 2],
    instances_bind_group: wgpu::BindGroup,
    batch_buffer: wgpu::Buffer,
    /// Live voxel count for the curve-harvest dispatch.
    curve_harvest_buffer: wgpu::Buffer,
    active_set: usize,
    job: Option<ShadowJob>,
    grid: Option<ShadowGrid>,
    params: ShadowParams,
    sun: [f32; 3],
    scene_revision: Option<(u64, u64)>,
    /// Columns of shadow work allowed per frame. `0` means unlimited.
    columns_per_frame: u32,
    /// Synchronises around each shadow batch so `ShadowStep::gpu_us` is
    /// meaningful. Off by default; it is a profiling aid, not the normal path.
    sync: bool,
    stats: ShadowStats,
}

impl ShadowRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow_shader: &wgpu::ShaderModule,
        shadow_objects_shader: &wgpu::ShaderModule,
        shadow_harvest_shader: &wgpu::ShaderModule,
        harvest_layout: &wgpu::BindGroupLayout,
        shared: &ShadowShared<'_>,
        config: ShadowConfig,
    ) -> Self {
        // Group 0 of every shadow compute entry point: the scene bitmask, its
        // grid parameters and the rasterised curve voxels.
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        // Group 1 of the object scatter entry point: the shared instance array.
        let instances_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow instances layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        // Group 2 of the object scatter entry point: one object type's volume.
        let object_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow object layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipelines = ShadowPipelines::new(
            device,
            shadow_shader,
            shadow_objects_shader,
            &bind_layout,
            &instances_layout,
            &object_layout,
            shadow_harvest_shader,
            harvest_layout,
        );
        let batch_buffer = resources::shadow_batch_buffer(device);
        let curve_harvest_buffer = resources::curve_harvest_params_buffer(device, queue);
        let sets = [
            ShadowSet::new(
                device,
                queue,
                shared,
                &bind_layout,
                &batch_buffer,
                &curve_harvest_buffer,
                config.initial_params,
            ),
            ShadowSet::new(
                device,
                queue,
                shared,
                &bind_layout,
                &batch_buffer,
                &curve_harvest_buffer,
                config.initial_params,
            ),
        ];
        let instances_bind_group =
            resources::shadow_instances_bind_group(device, &instances_layout, shared.instances);
        Self {
            bind_layout,
            instances_layout,
            object_layout,
            pipelines,
            sets,
            instances_bind_group,
            batch_buffer,
            curve_harvest_buffer,
            active_set: 0,
            job: None,
            grid: None,
            params: config.initial_params,
            sun: [0.0, 0.0, 1.0],
            scene_revision: None,
            columns_per_frame: config.columns_per_frame,
            sync: config.sync,
            stats: ShadowStats::default(),
        }
    }

    /// Group 2 layout for the object scatter pass, used while building object
    /// volumes.
    pub(super) fn object_layout(&self) -> &wgpu::BindGroupLayout {
        &self.object_layout
    }

    /// Rebuilds the shadow bind groups that reference the shared instance
    /// buffer. Called after the renderer grows that buffer.
    pub(super) fn on_instances_changed(
        &mut self,
        device: &wgpu::Device,
        shared: &ShadowShared<'_>,
    ) {
        for set in &mut self.sets {
            set.voxel_globals_bind_group = resources::voxel_globals_bind_group(
                device,
                shared.voxel_layout,
                shared.globals,
                shared.palette,
                shared.layer_origins,
                shared.instances,
                shared.material_textures,
                &set.scene_buffer,
                &set.params_buffer,
            );
        }
        self.instances_bind_group = resources::shadow_instances_bind_group(
            device,
            &self.instances_layout,
            shared.instances,
        );
    }

    /// Rebuilds the shadow bind groups that reference the curve voxel buffer or
    /// the compute batch buffer. Called after the renderer grows that buffer.
    pub(super) fn on_curves_changed(&mut self, device: &wgpu::Device, shared: &ShadowShared<'_>) {
        for set in &mut self.sets {
            set.curve_globals_bind_group = resources::curve_globals_bind_group(
                device,
                shared.curve_layout,
                shared.globals,
                shared.palette,
                shared.layer_origins,
                shared.curve_voxels,
                shared.material_textures,
                shared.curve_shadows,
            );
            set.compute_bind_group = resources::shadow_compute_bind_group(
                device,
                &self.bind_layout,
                &set.scene_buffer,
                &set.params_buffer,
                shared.curve_voxels,
                &self.batch_buffer,
                shared.curve_shadows,
                &self.curve_harvest_buffer,
            );
        }
    }

    /// The bind groups the render passes sample: the active set's voxel and
    /// curve globals.
    pub(super) fn active_render_bindings(&self) -> (&wgpu::BindGroup, &wgpu::BindGroup) {
        let set = &self.sets[self.active_set];
        (&set.voxel_globals_bind_group, &set.curve_globals_bind_group)
    }

    pub(super) fn stats(&self) -> ShadowStats {
        self.stats
    }

    /// World-aligned grid covering every loaded terrain chunk, placed object and
    /// rasterised curve voxel. Terrain casters are analytic, but the grid still
    /// has to contain every rendered column so the shadow result can be looked
    /// up from the fragment shaders.
    fn grid_geometry(
        &self,
        objects: &ObjectWorld,
        chunk_order: &[ChunkPos],
        curve_bounds: Option<[i32; 4]>,
    ) -> Option<ShadowGrid> {
        let mut required_chunks = SceneBounds::default();
        let mut preferred_scene = SceneBounds::default();
        let chunk = CHUNK_SIZE as i32;
        for pos in chunk_order {
            let offset = pos.world_offset();
            required_chunks.include(offset[0], offset[1], offset[0] + chunk, offset[1] + chunk);
            preferred_scene.include(offset[0], offset[1], offset[0] + chunk, offset[1] + chunk);
        }
        for object in objects.objects() {
            // The rotated cube is what the shadow scatter pass reads, so the
            // grid must cover its footprint, not the unrotated template.
            let origin = object.rotated_origin();
            let extent = object.rotated_extent() as i32;
            let x = origin.x.round() as i32;
            let y = origin.y.round() as i32;
            preferred_scene.include(x, y, x + extent, y + extent);
        }
        if let Some([min_x, min_y, max_x, max_y]) = curve_bounds {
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

    pub(super) fn desired_target(
        &self,
        objects: &ObjectWorld,
        sun_direction: Vec3,
        chunk_order: &[ChunkPos],
        curve_bounds: Option<[i32; 4]>,
        curve_revision: u64,
    ) -> ShadowTarget {
        let grid = self.grid_geometry(objects, chunk_order, curve_bounds);
        let sun = unit_or_up(sun_direction);
        let scene_revision = (objects.revision(), curve_revision);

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
    fn wait_for_gpu(&self, device: &wgpu::Device, submission: Option<wgpu::SubmissionIndex>) {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: Some(Duration::from_secs(10)),
        });
    }

    /// The target the render passes are currently sampling.
    fn active_target(&self) -> ShadowTarget {
        ShadowTarget {
            grid: self.grid,
            scene_revision: self.scene_revision.unwrap_or((u64::MAX, u64::MAX)),
            sun: self.sun,
            params: self.params,
        }
    }

    /// Per-frame column budget. `0` means "no limit": the whole grid is rebuilt
    /// in one batch, which is the pre-incremental behaviour and a useful control
    /// when profiling.
    fn column_budget(&self) -> u32 {
        if self.columns_per_frame == 0 {
            u32::MAX
        } else {
            self.columns_per_frame
        }
    }

    fn pass_context<'a>(
        &'a self,
        set_index: usize,
        curve_voxel_count: usize,
        object_volumes: &'a [ObjectVolumeGpu],
        words_per_section: u32,
    ) -> passes::ShadowPassContext<'a> {
        passes::ShadowPassContext {
            bind_group: &self.sets[set_index].compute_bind_group,
            words_per_section,
            curve_voxel_count,
            object_volumes,
            instances_bind_group: &self.instances_bind_group,
        }
    }

    /// Publishes a target with no grid: every voxel renders lit. A rebuild in
    /// flight is dropped because there is nothing left to compute.
    fn apply_empty_target(&mut self, queue: &wgpu::Queue, target: ShadowTarget) {
        self.job = None;
        self.grid = None;
        self.scene_revision = Some(target.scene_revision);
        self.sun = target.sun;
        self.params = target.params;
        let set = &self.sets[self.active_set];
        queue.write_buffer(&set.params_buffer, 0, bytemuck::bytes_of(&target.params));
    }

    /// Starts a rebuild of `target` into the inactive set. A sun-only change
    /// (same grid and scene revision) copies the active caster section instead
    /// of rebuilding it, so only the rays have to be recomputed.
    fn start_job(
        &mut self,
        queue: &wgpu::Queue,
        target: &ShadowTarget,
        objects: &ObjectWorld,
        object_volumes: &[ObjectVolumeGpu],
    ) {
        let Some(grid) = target.grid else {
            return;
        };
        let set_index = 1 - self.active_set;
        let reuse_casters =
            self.grid == target.grid && self.scene_revision == Some(target.scene_revision);
        queue.write_buffer(
            &self.sets[set_index].params_buffer,
            0,
            bytemuck::bytes_of(&target.params),
        );

        // Capture the pose this rebuild starts from. The mask's casters are
        // built from the destination volumes, so a full rebuild refreshes these
        // again when it actually scatters; a sun-only rebuild keeps this
        // snapshot, which matches the copied active caster section.
        let object_kinds: Vec<ObjectType> =
            object_volumes.iter().map(|volume| volume.kind).collect();
        write_harvest_uniforms(queue, objects, object_volumes);

        let total_columns = grid.size()[0] * grid.size()[1];
        let mut job = ShadowJob {
            target: target.clone(),
            set_index,
            stages: shadow_stages(reuse_casters),
            queue: ShadowQueue::default(),
            total_columns,
            object_kinds,
        };
        job.enter_stage();
        self.job = Some(job);
    }

    /// Advances the in-flight rebuild by at most one column batch and submits
    /// it. Cheap stages (clear, caster copy, scatter) may share a frame with a
    /// column batch to keep dispatch overhead down; the column budget itself is
    /// never exceeded, so a frame's shadow cost is bounded.
    fn advance(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        objects: &ObjectWorld,
        curve_voxel_count: usize,
        object_volumes: &[ObjectVolumeGpu],
    ) -> ShadowStep {
        let Some(mut job) = self.job.take() else {
            return ShadowStep::idle();
        };
        let words = job
            .target
            .grid
            .map(|grid| grid.words_per_section())
            .unwrap_or(0);
        let budget = self.column_budget();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("shadow batch"),
        });
        let mut recorded = false;
        let mut batch_columns = 0u32;

        while let Some(stage) = job.stages.front().copied() {
            match stage {
                ShadowStage::Clear => {
                    let ctx =
                        self.pass_context(job.set_index, curve_voxel_count, object_volumes, words);
                    passes::shadow_clear(&mut encoder, &self.pipelines.clear, &ctx);
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::CopyCaster => {
                    let bytes = u64::from(words) * 4;
                    encoder.copy_buffer_to_buffer(
                        &self.sets[self.active_set].scene_buffer,
                        0,
                        &self.sets[job.set_index].scene_buffer,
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
                        &self.pipelines.clear_result,
                        &self.sets[job.set_index].compute_bind_group,
                        words,
                    );
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::Scatter => {
                    // Scatter reads the destination volumes as they are now, so
                    // refresh the harvest pose to match exactly that geometry.
                    // It also re-records the type sequence for the same reason.
                    write_harvest_uniforms(queue, objects, object_volumes);
                    job.object_kinds = object_volumes.iter().map(|volume| volume.kind).collect();
                    let ctx =
                        self.pass_context(job.set_index, curve_voxel_count, object_volumes, words);
                    passes::shadow_scatter_scene(
                        &mut encoder,
                        &self.pipelines.scatter_curves,
                        &self.pipelines.scatter_objects,
                        &ctx,
                    );
                    job.stages.pop_front();
                    job.enter_stage();
                    recorded = true;
                }
                ShadowStage::Harvest => {
                    job.stages.pop_front();
                    job.enter_stage();
                    // The harvest pose was captured to match the caster section
                    // this rebuild used: the scatter pose for a full rebuild,
                    // the copied active pose for a sun-only one. Object harvest
                    // only runs while the placed volumes still match that
                    // rebuild; a changed type sequence recreates the volumes and
                    // is handled by the next job. Curve shadows are a flat
                    // per-voxel buffer, so they harvest with the current list.
                    let same_layout = job.object_kinds.len() == object_volumes.len()
                        && job
                            .object_kinds
                            .iter()
                            .zip(object_volumes)
                            .all(|(kind, volume)| *kind == volume.kind);
                    let ctx =
                        self.pass_context(job.set_index, curve_voxel_count, object_volumes, words);
                    if same_layout {
                        passes::shadow_harvest_objects(
                            &mut encoder,
                            &self.pipelines.harvest_objects,
                            &ctx,
                        );
                    }
                    queue.write_buffer(
                        &self.curve_harvest_buffer,
                        0,
                        bytemuck::bytes_of(&CurveHarvestParams {
                            count: curve_voxel_count as u32,
                            _padding: [0; 3],
                        }),
                    );
                    passes::shadow_harvest_curves(
                        &mut encoder,
                        &self.pipelines.harvest_curves,
                        &ctx,
                    );
                    recorded = true;
                }
                ShadowStage::BuildCaster | ShadowStage::Rays => {
                    let Some((start, count)) = job.queue.take(budget) else {
                        job.stages.pop_front();
                        job.enter_stage();
                        continue;
                    };
                    queue.write_buffer(
                        &self.batch_buffer,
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
                            &self.pipelines.build_terrain,
                            &self.pass_context(
                                job.set_index,
                                curve_voxel_count,
                                object_volumes,
                                words,
                            ),
                            count,
                        ),
                        ShadowStage::Rays => passes::shadow_rays_batch(
                            &mut encoder,
                            &self.pipelines.rays,
                            &self.sets[job.set_index].compute_bind_group,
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
            if self.sync {
                self.wait_for_gpu(device, None);
            }
            let gpu_start = Instant::now();
            let submission = queue.submit(Some(encoder.finish()));
            if self.sync {
                self.wait_for_gpu(device, Some(submission));
                shadow_gpu_us = gpu_start.elapsed().as_micros();
            }
        }

        if recorded {
            self.stats.batches += 1;
            self.stats.gpu_total_us += shadow_gpu_us;
        }

        let step = ShadowStep {
            gpu_us: shadow_gpu_us,
            columns: batch_columns,
            remaining_columns: job.queue.remaining(),
            stage: job
                .stages
                .front()
                .map(|stage| stage.label())
                .unwrap_or("done"),
        };
        if job.stages.is_empty() {
            self.active_set = job.set_index;
            self.params = job.target.params;
            self.sun = job.target.sun;
            self.scene_revision = Some(job.target.scene_revision);
            self.grid = job.target.grid;
            self.stats.completed_jobs += 1;
            ShadowStep {
                remaining_columns: 0,
                ..step
            }
        } else {
            self.job = Some(job);
            step
        }
    }

    /// Called after the frame is submitted. Starts a rebuild when the sampled
    /// shadow target is stale, otherwise advances the one in flight. A newer
    /// target queues behind the in-flight rebuild instead of aborting it: this
    /// bounds per-frame work and guarantees forward progress under continuous
    /// changes, while the renderer keeps sampling the last complete set.
    pub(super) fn schedule(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desired: ShadowTarget,
        objects: &ObjectWorld,
        curve_voxel_count: usize,
        object_volumes: &[ObjectVolumeGpu],
    ) -> ShadowStep {
        if desired.grid.is_none() {
            self.job = None;
            if self.active_target() != desired {
                self.apply_empty_target(queue, desired);
            }
            return ShadowStep::idle();
        }
        if self.job.is_some() {
            return self.advance(device, queue, objects, curve_voxel_count, object_volumes);
        }
        if self.active_target() == desired {
            return ShadowStep::idle();
        }
        self.start_job(queue, &desired, objects, object_volumes);
        self.advance(device, queue, objects, curve_voxel_count, object_volumes)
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
                ShadowStage::Harvest,
            ]
        );

        let sun_only: Vec<_> = shadow_stages(true).into_iter().collect();
        assert_eq!(
            sun_only,
            vec![
                ShadowStage::CopyCaster,
                ShadowStage::ClearResult,
                ShadowStage::Rays,
                ShadowStage::Harvest,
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
            object_kinds: Vec::new(),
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

        // Rays -> Harvest keeps no column work; harvest is a single dispatch
        // over the placed object voxels.
        assert_eq!(job.queue.take(64), Some((0, 64)));
        job.stages.pop_front();
        job.enter_stage();
        assert!(job.queue.is_empty());
        assert_eq!(job.stages.front(), Some(&ShadowStage::Harvest));
    }
}
