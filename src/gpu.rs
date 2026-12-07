//! GPU renderer composition root, window frame synchronization, and public API.
//!
//! This module owns the renderer's resource-owning groups and orchestrates one
//! frame: `gpu` (device/surface/pipelines), `frame` (render targets and shared
//! uniforms), `scene` (volumes and their sync), `shadows` and `text`. It knows
//! about the camera and projection only through the plain numbers it uploads.

use std::sync::Arc;
use std::time::Instant;

use glam::{Vec2, Vec3};
use winit::window::Window;

use voxel25d::camera::Camera;
use voxel25d::curves::CurveTree;
use voxel25d::grass::GrassConfig;
use voxel25d::objects::ObjectWorld;
use voxel25d::profile::{FrameHistory, FrameSample};
use voxel25d::projection::{LAYER_ORIGIN_SLOTS, Projection, gpu_layer_origins};
use voxel25d::world::TERRAIN_LAYERS;

mod debug;
mod frame;
mod graph;
mod passes;
mod pipelines;
mod resources;
mod scene;
mod shadows;
mod text;
mod types;

use debug::DebugPanel;
use frame::{Frame, Gpu};
use graph::{GraphOverlay, PANEL_GAP};
use scene::Scene;
use shadows::{ShadowConfig, ShadowRenderer, ShadowShared};
use text::{TextFrameInfo, TextLine, TextRenderer};
use types::*;

pub use shadows::DEFAULT_SHADOW_COLUMNS_PER_FRAME;

#[derive(Clone, Copy, Debug)]
pub struct RenderProfile {
    pub render_us: u128,
    pub sync_us: u128,
    pub upload_us: u128,
    pub surface_us: u128,
    pub encoding_us: u128,
    pub submit_us: u128,
    pub present_us: u128,
    /// CPU time spent building the debug panel, uploading the graph/text data
    /// and recording the graph overlay. This is also included in
    /// `upload_us`/`encoding_us`, which is documented.
    pub graph_us: u128,
    pub opaque_draw_calls: usize,
    pub transparent_draw_calls: usize,
    pub opaque_instances: u32,
    pub transparent_instances: u32,
    pub curve_draw_calls: usize,
    pub curve_instances: u32,
    /// CPU time spent recording and submitting this frame's shadow batch.
    pub shadow_batch_us: u128,
    /// GPU duration of this frame's shadow batch. Only measured with
    /// `--shadow-sync`, which drains the queue before and after the batch.
    pub shadow_gpu_us: u128,
    /// Cumulative GPU time of measured shadow batches.
    pub shadow_gpu_total_us: u128,
    /// Batches submitted since startup.
    pub shadow_batches: u64,
    /// Columns covered by this frame's shadow batch (`0` when no work was due).
    pub shadow_columns: u32,
    /// Columns still queued in the current shadow stage after this frame.
    pub shadow_remaining_columns: u32,
    /// Stage the incremental shadow rebuild is in, or `idle`/`done`.
    pub shadow_stage: &'static str,
    /// Completed shadow rebuilds since startup.
    pub shadow_completed_jobs: u64,
    pub present_mode: &'static str,
    pub frame_latency: u32,
}

impl RenderProfile {
    /// Converts this frame's profile into the shared [`FrameSample`] used by the
    /// graph and the CSV logger. Stage times are nested in `render_us`.
    pub fn frame_sample(
        &self,
        dt_us: u64,
        chunks_loaded: usize,
        chunks_visible: usize,
    ) -> FrameSample {
        FrameSample {
            dt_us,
            render_us: micros(self.render_us),
            sync_us: micros(self.sync_us),
            upload_us: micros(self.upload_us),
            surface_us: micros(self.surface_us),
            encode_us: micros(self.encoding_us),
            submit_us: micros(self.submit_us),
            present_us: micros(self.present_us),
            shadow_cpu_us: micros(self.shadow_batch_us),
            shadow_gpu_us: (self.shadow_gpu_us > 0).then(|| micros(self.shadow_gpu_us)),
            opaque_draw_calls: self.opaque_draw_calls as u32,
            transparent_draw_calls: self.transparent_draw_calls as u32,
            curve_draw_calls: self.curve_draw_calls as u32,
            opaque_instances: self.opaque_instances,
            transparent_instances: self.transparent_instances,
            curve_instances: self.curve_instances,
            chunks_loaded,
            chunks_visible,
        }
    }
}

fn micros(value: u128) -> u64 {
    value.min(u64::MAX as u128) as u64
}

/// Unit sun direction for the shader, falling back to straight up when the
/// input is zero or non-finite.
fn unit_or_up(direction: Vec3) -> [f32; 3] {
    if direction.is_finite() && direction.length_squared() > 1e-12 {
        return direction.normalize().to_array();
    }
    [0.0, 0.0, 1.0]
}

/// The resources shadow bind groups borrow from the other groups. Rebuild hooks
/// consume it after the scene reallocates its instance or curve buffers.
fn shadow_shared<'a>(
    layouts: &'a pipelines::BindLayouts,
    frame: &'a Frame,
    scene: &'a Scene,
) -> ShadowShared<'a> {
    ShadowShared {
        voxel_layout: &layouts.voxel,
        curve_layout: &layouts.curve,
        globals: &frame.globals_buffer,
        palette: &frame.palette_buffer,
        layer_origins: &frame.layer_origins_buffer,
        instances: &scene.voxel_instances_buffer,
        curve_voxels: &scene.curve_voxels_buffer,
        curve_count: &scene.curve_count_buffer,
        curve_indirect: &scene.curve_indirect_buffer,
        material_textures: &frame.material_texture_view,
        grass_layout: &layouts.grass,
        grass_params: &frame.grass_params_buffer,
    }
}

pub struct Renderer {
    gpu: Gpu,
    frame: Frame,
    scene: Scene,
    shadows: ShadowRenderer,
    text: TextRenderer,
    graph: GraphOverlay,
    profile: RenderProfile,
    /// Seconds of simulated time, advanced by frame delta and fed to the grass
    /// wind. Kept separate from wall-clock startup so pausing still works.
    grass_time: f32,
    last_frame: Instant,
    last_camera_position: Vec2,
}

impl Renderer {
    pub async fn new(
        window: Arc<Window>,
        shadow_columns_per_frame: u32,
        shadow_sync: bool,
        vsync: bool,
        grass_config: GrassConfig,
    ) -> Result<Self, String> {
        let gpu = Gpu::new(window, vsync, grass_config).await?;
        let frame = Frame::new(&gpu)?;
        let mut scene = Scene::new(
            &gpu.device,
            &gpu.queue,
            &gpu.layouts,
            &gpu.pipelines,
            gpu.grass_config,
        );

        let initial_shadow_params = ShadowParams {
            origin: [0, 0],
            size: [0, 0],
            sun_direction: [0.0, 0.0, 1.0],
            _padding: 0.0,
        };
        let shadows = ShadowRenderer::new(
            &gpu.device,
            &gpu.queue,
            &gpu.shaders.shadow,
            &gpu.shaders.shadow_objects,
            &gpu.shaders.shadow_harvest,
            &gpu.layouts.harvest,
            &shadow_shared(&gpu.layouts, &frame, &scene),
            ShadowConfig {
                columns_per_frame: shadow_columns_per_frame,
                sync: shadow_sync,
                initial_params: initial_shadow_params,
            },
        );
        // Object volumes need the shadow scatter pass's group 2 layout.
        scene.create_object_sources(
            &gpu.device,
            &gpu.queue,
            shadows.object_layout(),
            &gpu.layouts.harvest,
        );
        let text = TextRenderer::new(&gpu.device, &gpu.queue, &gpu.pipelines);
        let graph = GraphOverlay::new(&gpu.device, &gpu.pipelines);
        let present_mode_name = gpu.present_mode_name;

        Ok(Self {
            gpu,
            frame,
            scene,
            shadows,
            text,
            graph,
            profile: RenderProfile {
                render_us: 0,
                sync_us: 0,
                upload_us: 0,
                surface_us: 0,
                encoding_us: 0,
                submit_us: 0,
                present_us: 0,
                graph_us: 0,
                opaque_draw_calls: 0,
                transparent_draw_calls: 0,
                opaque_instances: 0,
                transparent_instances: 0,
                curve_draw_calls: 0,
                curve_instances: 0,
                shadow_batch_us: 0,
                shadow_gpu_us: 0,
                shadow_gpu_total_us: 0,
                shadow_batches: 0,
                shadow_columns: 0,
                shadow_remaining_columns: 0,
                shadow_stage: "idle",
                shadow_completed_jobs: 0,
                present_mode: present_mode_name,
                frame_latency: 1,
            },
            grass_time: 0.0,
            last_frame: Instant::now(),
            last_camera_position: Vec2::ZERO,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return; // minimised
        }
        self.gpu.resize(width, height);
        self.frame.resize(&self.gpu, width, height);
    }

    pub fn viewport(&self) -> Vec2 {
        self.gpu.viewport()
    }

    pub fn profile_stats(&self) -> (usize, usize, RenderProfile) {
        (
            self.scene.chunks.len(),
            self.scene.visible_chunks,
            self.profile,
        )
    }

    /// Renders one frame. Recoverable surface problems are handled internally.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        camera: &Camera,
        projection: &Projection,
        snap: bool,
        fps: u32,
        show_normals: bool,
        sun_direction: Vec3,
        objects: &ObjectWorld,
        curves: &mut CurveTree,
        frame_history: &FrameHistory,
        show_debug: bool,
        show_graph: bool,
        layer: u32,
    ) -> bool {
        let render_start = Instant::now();
        let sync_start = Instant::now();
        let viewport = self.gpu.viewport();
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        self.scene.sync_chunks(
            &self.gpu.device,
            &self.gpu.queue,
            viewport,
            camera,
            projection,
            &mut encoder,
        );
        // Regenerate every placed object's rotated layers from its original
        // template, on the GPU, into this frame's encoder.
        self.scene
            .sync_objects(&self.gpu.device, &self.gpu.queue, objects, &mut encoder);
        let sync_us = sync_start.elapsed().as_micros();

        let upload_start = Instant::now();
        let scene_viewport = Vec2::new(
            ((viewport.x * SCENE_RESOLUTION_SCALE).round() as u32).max(1) as f32,
            ((viewport.y * SCENE_RESOLUTION_SCALE).round() as u32).max(1) as f32,
        );
        // Terrain only exists through `TERRAIN_LAYERS`; the empty upper layers
        // belong to objects and splines and are drawn from their own volumes.
        let active_layer_count = TERRAIN_LAYERS;
        let globals = Globals {
            viewport: scene_viewport.to_array(),
            zoom: camera.zoom(),
            focal: projection.focal,
            camera_height: projection.camera_height,
            near: projection.near.max(1e-6),
            far: projection.far(),
            layer_count: active_layer_count,
            layer_height: projection.layer_height,
            fps,
            show_normals: u32::from(show_normals),
            _pad0: 0.0,
            sun_direction: unit_or_up(sun_direction),
            _pad1: 0.0,
        };
        self.gpu
            .queue
            .write_buffer(&self.frame.globals_buffer, 0, bytemuck::bytes_of(&globals));

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0, 0.1);
        self.last_frame = now;
        self.grass_time += dt;
        let player_velocity = if dt > 1e-5 {
            (camera.position - self.last_camera_position) / dt
        } else {
            Vec2::ZERO
        };
        self.last_camera_position = camera.position;
        let grass_params = GrassParams {
            time: self.grass_time,
            wind_strength: 0.35,
            wind_frequency: 0.45,
            wind_speed: 1.4,
            wind_direction: [0.8, 0.6],
            player_position: camera.position.to_array(),
            player_velocity: player_velocity.to_array(),
            player_radius: 3.5,
            player_strength: 0.9,
            _padding: [0.0; 4],
        };
        self.gpu.queue.write_buffer(
            &self.frame.grass_params_buffer,
            0,
            bytemuck::bytes_of(&grass_params),
        );

        let origins = gpu_layer_origins(camera, projection, scene_viewport, snap);
        let mut packed = [[0.0f32; 4]; LAYER_ORIGIN_SLOTS];
        for (layer, origin) in origins.iter().enumerate() {
            let slot = &mut packed[layer / 2];
            let component = (layer % 2) * 2;
            slot[component] = origin.x;
            slot[component + 1] = origin.y;
        }
        self.gpu.queue.write_buffer(
            &self.frame.layer_origins_buffer,
            0,
            bytemuck::bytes_of(&packed),
        );

        // The panel and graph both show data collected before this frame, so
        // their own cost never contaminates the values they display.
        let graph_start = Instant::now();
        let debug_panel: Option<DebugPanel> = show_debug.then(|| {
            debug::build(
                viewport,
                fps,
                &frame_history.stats(),
                &self.profile,
                self.scene.chunks.len(),
                self.scene.visible_chunks,
                camera,
                layer,
                self.text.line_height(debug::TEXT_SCALE),
                self.text.advance(debug::TEXT_SCALE),
            )
        });
        let debug_bottom = debug_panel
            .as_ref()
            .map_or(debug::PANEL_TOP, |panel| panel.bottom());
        let graph_layout = self.graph.sync(
            &self.gpu.queue,
            frame_history,
            viewport,
            debug_bottom + PANEL_GAP,
            show_graph,
        );
        let mut text_lines: Vec<TextLine> = debug_panel
            .as_ref()
            .map(|panel| panel.lines.clone())
            .unwrap_or_default();
        if let Some(layout) = &graph_layout {
            text_lines.extend(layout.text_lines());
        }
        let text_info: TextFrameInfo = self.text.sync(
            &self.gpu.device,
            &self.gpu.queue,
            viewport,
            debug_panel.as_ref().map(|panel| panel.panel),
            &text_lines,
        );
        let mut graph_us = graph_start.elapsed().as_micros();
        let instances_changed = self
            .scene
            .sync_volumes(&self.gpu.device, &self.gpu.queue, objects);
        let (shadow_scene, shadow_params) = self.shadows.active_shadow_buffers();
        let curves_changed = self.scene.sync_curves(
            &self.gpu.device,
            &self.gpu.queue,
            curves,
            &mut encoder,
            shadow_scene,
            shadow_params,
            &self.frame.palette_buffer,
        );
        if instances_changed {
            self.shadows.on_instances_changed(
                &self.gpu.device,
                &shadow_shared(&self.gpu.layouts, &self.frame, &self.scene),
            );
        }
        if curves_changed {
            self.shadows.on_curves_changed(
                &self.gpu.device,
                &shadow_shared(&self.gpu.layouts, &self.frame, &self.scene),
            );
        }
        let desired_shadow = self.shadows.desired_target(
            objects,
            sun_direction,
            &self.scene.chunk_order,
            self.scene.curve_bounds,
            self.scene.curve_revision,
        );
        let upload_us = upload_start.elapsed().as_micros();

        let surface_start = Instant::now();
        let frame = match self.gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.gpu
                    .surface
                    .configure(&self.gpu.device, &self.gpu.config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return false,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let surface_us = surface_start.elapsed().as_micros();

        let encoding_start = Instant::now();
        self.profile.opaque_draw_calls = 0;
        self.profile.transparent_draw_calls = 0;
        self.profile.opaque_instances = 0;
        self.profile.transparent_instances = 0;
        self.profile.curve_draw_calls = 0;
        self.profile.curve_instances = 0;

        let curve_bound = self.scene.curve_voxel_bound;
        let (transparent_draw_calls, transparent_instances);
        {
            let (voxel_globals, curve_globals) = self.shadows.active_render_bindings();
            let grass_globals = self.shadows.active_grass_bind_group();
            let ctx = passes::VoxelPassContext {
                scene_view: &self.frame.scene_view,
                depth_view: &self.frame.depth_view,
                chunks: &self.scene.chunks,
                chunk_order: &self.scene.chunk_order,
                object_volumes: &self.scene.object_volumes,
                globals_bind_group: voxel_globals,
                camera,
                projection,
                viewport: scene_viewport,
                origins: &origins,
                active_layer_count,
            };
            let opaque = passes::opaque_voxels(
                &mut encoder,
                &ctx,
                &self.gpu.pipelines.opaque,
                passes::CurveDraw {
                    pipeline: &self.gpu.pipelines.curve,
                    globals_bind_group: curve_globals,
                    indirect: &self.scene.curve_indirect_buffer,
                },
                Some(passes::GrassDraw {
                    pipeline: &self.gpu.pipelines.grass,
                    globals_bind_group: grass_globals,
                    templates: &self.scene.grass_templates,
                }),
            );
            self.scene.visible_chunks = opaque.visible_chunks;
            self.profile.opaque_draw_calls = opaque.draw_calls;
            self.profile.opaque_instances = opaque.instances;
            if curve_bound > 0 {
                self.profile.curve_draw_calls = 1;
                // The exact count stays on the GPU (indirect draw); report the
                // CPU's conservative budget instead of reading voxels back.
                self.profile.curve_instances = curve_bound as u32;
            }

            (transparent_draw_calls, transparent_instances) =
                passes::transparent_voxels(&mut encoder, &ctx, &self.gpu.pipelines.transparent);
        }
        self.profile.transparent_draw_calls = transparent_draw_calls;
        self.profile.transparent_instances = transparent_instances;

        passes::blit(
            &mut encoder,
            &view,
            &self.frame.scene_view,
            &self.gpu.pipelines.blit,
            &self.frame.blit_bind_group,
        );
        let graph_draw = graph_layout
            .is_some()
            .then_some((&self.graph.pipeline, &self.graph.bind_group));
        let text_draw = text_info.visible.then_some(passes::TextDraw {
            panel_pipeline: &self.text.panel_pipeline,
            text_pipeline: &self.text.pipeline,
            bind_group: &self.text.bind_group,
            has_panel: text_info.has_panel,
            instances: text_info.instances,
        });
        let overlay_start = Instant::now();
        passes::overlays(&mut encoder, &view, graph_draw, text_draw);
        if graph_draw.is_some() {
            graph_us += overlay_start.elapsed().as_micros();
        }
        let encoding_us = encoding_start.elapsed().as_micros();

        let submit_start = Instant::now();
        self.gpu.queue.submit(Some(encoder.finish()));
        let submit_us = submit_start.elapsed().as_micros();
        let present_start = Instant::now();
        self.gpu.queue.present(frame);
        let present_us = present_start.elapsed().as_micros();

        // Shadow work is queued after present so it can never delay this
        // frame's swap. Submissions are ordered, so a set swapped in here is
        // safe for the next frame's render without polling or waiting.
        let shadow_start = Instant::now();
        let shadow_step = self.shadows.schedule(
            &self.gpu.device,
            &self.gpu.queue,
            desired_shadow,
            objects,
            &self.scene.object_volumes,
        );
        let shadow_batch_us = shadow_start.elapsed().as_micros();

        self.profile.render_us = render_start.elapsed().as_micros();
        self.profile.sync_us = sync_us;
        self.profile.upload_us = upload_us;
        self.profile.surface_us = surface_us;
        self.profile.encoding_us = encoding_us;
        self.profile.submit_us = submit_us;
        self.profile.present_us = present_us;
        self.profile.graph_us = graph_us;
        self.profile.shadow_batch_us = shadow_batch_us;
        self.profile.shadow_gpu_us = shadow_step.gpu_us;
        self.profile.shadow_columns = shadow_step.columns;
        self.profile.shadow_remaining_columns = shadow_step.remaining_columns;
        self.profile.shadow_stage = shadow_step.stage;
        let shadow_stats = self.shadows.stats();
        self.profile.shadow_completed_jobs = shadow_stats.completed_jobs;
        self.profile.shadow_gpu_total_us = shadow_stats.gpu_total_us;
        self.profile.shadow_batches = shadow_stats.batches;
        self.profile.present_mode = self.gpu.present_mode_name;
        true
    }
}
