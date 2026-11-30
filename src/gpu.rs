//! GPU renderer orchestration, window frame synchronization, and public API.
//!
//! This module owns every GPU object. It knows about the camera and projection
//! only through the plain numbers it uploads each frame.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Vec2, Vec3};
use winit::window::Window;

use voxel25d::camera::Camera;
use voxel25d::curves::CurveWorld;
use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::projection::{Projection, gpu_layer_origins};
use voxel25d::shadows::ShadowGrid;
use voxel25d::textures;
use voxel25d::world::{self, CHUNK_SIZE, ChunkPos, MAX_TERRAIN_HEIGHT, WORLD_LAYERS};

mod passes;
mod resources;
mod text;
mod types;

use types::*;

#[derive(Clone, Copy, Debug)]
pub struct RenderProfile {
    pub render_us: u128,
    pub sync_us: u128,
    pub upload_us: u128,
    pub surface_us: u128,
    pub encoding_us: u128,
    pub submit_us: u128,
    pub present_us: u128,
    pub opaque_draw_calls: usize,
    pub transparent_draw_calls: usize,
    pub opaque_instances: u32,
    pub transparent_instances: u32,
    pub curve_draw_calls: usize,
    pub curve_instances: u32,
    pub present_mode: &'static str,
    pub frame_latency: u32,
}

/// Unit sun direction for the shader, falling back to straight up when the
/// input is zero or non-finite.
fn unit_or_up(direction: Vec3) -> [f32; 3] {
    if direction.is_finite() && direction.length_squared() > 1e-12 {
        return direction.normalize().to_array();
    }
    [0.0, 0.0, 1.0]
}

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

/// Hull of the rasterised curve voxels, `[min_x, min_y, max_x + 1, max_y + 1]`.
fn curve_voxel_bounds(voxels: &[voxel25d::curves::CurveVoxel]) -> Option<[i32; 4]> {
    let first = voxels.first()?;
    let mut bounds = [first.x, first.y, first.x + 1, first.y + 1];
    for voxel in &voxels[1..] {
        bounds[0] = bounds[0].min(voxel.x);
        bounds[1] = bounds[1].min(voxel.y);
        bounds[2] = bounds[2].max(voxel.x + 1);
        bounds[3] = bounds[3].max(voxel.y + 1);
    }
    Some(bounds)
}

#[derive(Clone, Debug, PartialEq)]
struct ShadowTarget {
    grid: Option<ShadowGrid>,
    scene_revision: (u64, u64),
    sun: [f32; 3],
    params: ShadowParams,
}

struct ShadowResources {
    scene_buffer: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    voxel_globals_bind_group: wgpu::BindGroup,
    curve_globals_bind_group: wgpu::BindGroup,
    compute_bind_group: wgpu::BindGroup,
}

struct ShadowJob {
    submission: wgpu::SubmissionIndex,
    target: ShadowTarget,
    set_index: usize,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    // One opaque pipeline draws every opaque voxel volume (chunks and objects).
    opaque_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    text_pipeline: wgpu::RenderPipeline,
    text_bind_group: wgpu::BindGroup,
    // Group 0: per-frame data shared by every volume.
    voxel_bind_layout: wgpu::BindGroupLayout,
    compute_bind_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    voxel_instances_buffer: wgpu::Buffer,
    voxel_instance_capacity: usize,
    // Group 1: one per volume (chunk or object type).
    volume_bind_layout: wgpu::BindGroupLayout,
    object_types: HashMap<ObjectType, VolumeGpu>,
    curve_pipeline: wgpu::RenderPipeline,
    curve_bind_layout: wgpu::BindGroupLayout,
    curve_voxels_buffer: wgpu::Buffer,
    curve_voxel_capacity: usize,
    curve_voxel_count: usize,
    curve_revision: u64,
    // World-space AABB of the rasterised curve voxels, or `None` when empty.
    curve_bounds: Option<[i32; 4]>,
    // Per-voxel hard shadows: one DDA ray per vertical opaque run, cached until
    // the scene, grid bounds or sun direction change.
    shadow_bind_layout: wgpu::BindGroupLayout,
    shadow_instances_layout: wgpu::BindGroupLayout,
    shadow_clear_pipeline: wgpu::ComputePipeline,
    shadow_build_terrain_pipeline: wgpu::ComputePipeline,
    shadow_clear_result_pipeline: wgpu::ComputePipeline,
    shadow_scatter_curves_pipeline: wgpu::ComputePipeline,
    shadow_scatter_objects_pipeline: wgpu::ComputePipeline,
    shadow_rays_pipeline: wgpu::ComputePipeline,
    shadow_sets: [ShadowResources; 2],
    active_shadow_set: usize,
    shadow_job: Option<ShadowJob>,
    next_shadow_update_at: Instant,
    pending_shadow_target: Option<ShadowTarget>,
    shadow_instances_bind_group: wgpu::BindGroup,
    shadow_grid: Option<ShadowGrid>,
    shadow_scene_revision: Option<(u64, u64)>,
    shadow_sun: [f32; 3],
    shadow_params: ShadowParams,
    palette_buffer: wgpu::Buffer,
    // Owns the texture that `material_texture_view` views.
    _material_texture: wgpu::Texture,
    material_texture_view: wgpu::TextureView,
    globals_buffer: wgpu::Buffer,
    layer_origins_buffer: wgpu::Buffer,
    depth_view: wgpu::TextureView,
    text_texture: wgpu::Texture,
    last_text_fps: Option<u32>,
    visible_chunks: usize,
    profile: RenderProfile,
    present_mode_name: &'static str,
    chunks: HashMap<ChunkPos, VolumeGpu>,
    // Deterministic chunk order; matches their layout in the instance buffer.
    chunk_order: Vec<ChunkPos>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_layout: wgpu::BindGroupLayout,
    blit_bind_group: wgpu::BindGroup,
    scene_view: wgpu::TextureView,
}

impl Renderer {
    pub async fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("create_surface: {e}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no suitable GPU adapter: {e}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device: {e}"))?;

        // Prefer a non-sRGB surface so palette values are shown as written.
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or("surface reports no supported formats")?;
        let (present_mode, present_mode_name) =
            if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
                (wgpu::PresentMode::Mailbox, "Mailbox")
            } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
                (wgpu::PresentMode::Immediate, "Immediate")
            } else {
                (wgpu::PresentMode::Fifo, "Fifo")
            };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            desired_maximum_frame_latency: 1,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: Default::default(),
        };
        surface.configure(&device, &config);

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let palette = world::palette();
        let palette_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette"),
            size: std::mem::size_of_val(&palette) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&palette_buffer, 0, bytemuck::bytes_of(&palette));

        let material_textures = textures::load_bundled()?;
        let material_texture = resources::material_texture(&device, &queue, &material_textures);
        let material_texture_view = material_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

        let layer_origins_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layer origins"),
            size: (60 * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let compute_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("compute bind layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Uint,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Snorm,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });
        // Voxel pass group 0: the per-frame data shared by every volume.
        let voxel_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        // Voxel pass group 1: one entry per volume (chunk or object type).
        let volume_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volume bind layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        // Curve pass: the per-frame data shared by every curve voxel. Materials
        // come from the voxel record, so no per-type resources are needed.
        let curve_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("curve bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        // One shader module per render pass, plus the compute module for chunk
        // generation. WGSL has no `#include`, so each module is self-contained.
        let opaque_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("opaque shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/opaque.wgsl").into()),
        });
        let transparent_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("transparent shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/transparent.wgsl").into()),
        });
        let text_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("text shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/text.wgsl").into()),
        });
        let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/terrain.wgsl").into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let curve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("curve shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/curves.wgsl").into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadows.wgsl").into()),
        });
        let shadow_objects_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow objects shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadows_objects.wgsl").into()),
        });

        // Group 0 of every shadow compute entry point: the scene bitmask, its
        // grid parameters and the rasterised curve voxels.
        let shadow_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
                ],
            });
        // Group 1 of the object scatter entry point: the shared instance array.
        let shadow_instances_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let shadow_object_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let shadow_only_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow only pipeline layout"),
            bind_group_layouts: &[Some(&shadow_bind_layout)],
            immediate_size: 0,
        });
        let shadow_clear_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow clear pipeline"),
                layout: Some(&shadow_only_layout),
                module: &shadow_shader,
                entry_point: Some("cs_clear_scene"),
                compilation_options: Default::default(),
                cache: None,
            });
        let shadow_clear_result_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow clear result pipeline"),
                layout: Some(&shadow_only_layout),
                module: &shadow_shader,
                entry_point: Some("cs_clear_shadow"),
                compilation_options: Default::default(),
                cache: None,
            });
        let shadow_build_terrain_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow build terrain pipeline"),
                layout: Some(&shadow_only_layout),
                module: &shadow_shader,
                entry_point: Some("cs_build_terrain"),
                compilation_options: Default::default(),
                cache: None,
            });
        let shadow_scatter_curves_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow scatter curves pipeline"),
                layout: Some(&shadow_only_layout),
                module: &shadow_shader,
                entry_point: Some("cs_scatter_curves"),
                compilation_options: Default::default(),
                cache: None,
            });
        let shadow_rays_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow rays pipeline"),
                layout: Some(&shadow_only_layout),
                module: &shadow_shader,
                entry_point: Some("cs_shadow"),
                compilation_options: Default::default(),
                cache: None,
            });
        let shadow_objects_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow objects pipeline layout"),
                bind_group_layouts: &[
                    Some(&shadow_bind_layout),
                    Some(&shadow_instances_layout),
                    Some(&shadow_object_layout),
                ],
                immediate_size: 0,
            });
        let shadow_scatter_objects_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow scatter objects pipeline"),
                layout: Some(&shadow_objects_layout),
                module: &shadow_objects_shader,
                entry_point: Some("cs_scatter_objects"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Both the opaque and transparent voxel pipelines share one layout:
        // group 0 is per-frame data, group 1 is the volume being drawn.
        let voxel_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel pipeline layout"),
                bind_group_layouts: &[Some(&voxel_bind_layout), Some(&volume_bind_layout)],
                immediate_size: 0,
            });
        // The opaque pipeline draws terrain chunks and objects in one pass.
        // `LessEqual` plus the shader's tiny depth bias lets a later-drawn object
        // win a same-layer tie against terrain while still being occluded by any
        // nearer layer.
        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("opaque voxels pipeline"),
            layout: Some(&voxel_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &opaque_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &opaque_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None, // every drawn pixel is fully opaque
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let transparent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("transparent voxel pipeline"),
            layout: Some(&voxel_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &transparent_shader,
                entry_point: Some("vs_transparent"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &transparent_shader,
                entry_point: Some("fs_transparent"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            // Transparent fragments never write depth; they only test against the
            // opaque surface already stored in the depth buffer.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("compute pipeline layout"),
                bind_group_layouts: &[Some(&compute_bind_layout)],
                immediate_size: 0,
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fill chunk pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &terrain_shader,
            entry_point: Some("cs_fill"),
            compilation_options: Default::default(),
            cache: None,
        });

        let voxel_instances_buffer =
            resources::voxel_instance_buffer(&device, INITIAL_INSTANCE_CAPACITY);
        let initial_shadow_params = ShadowParams {
            origin: [0, 0],
            size: [0, 0],
            sun_direction: [0.0, 0.0, 1.0],
            _padding: 0.0,
        };
        let shadow_instances_bind_group = resources::shadow_instances_bind_group(
            &device,
            &shadow_instances_layout,
            &voxel_instances_buffer,
        );
        let mut object_types = HashMap::new();
        for kind in ObjectType::all() {
            let resources = resources::object_volume(
                &device,
                &queue,
                &volume_bind_layout,
                &shadow_object_layout,
                kind,
            );
            object_types.insert(kind, resources);
        }

        let curve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("curve pipeline layout"),
                bind_group_layouts: &[Some(&curve_bind_layout)],
                immediate_size: 0,
            });
        let curve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("curve pipeline"),
            layout: Some(&curve_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &curve_shader,
                entry_point: Some("vs_curves"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &curve_shader,
                entry_point: Some("fs_curves"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None, // opaque curves only; translucent voxels are discarded
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            // Drawn after terrain and objects with the same tie-breaking as
            // objects: a curve wins a same-layer tie but is still occluded by any
            // nearer layer. It writes depth for the transparent pass.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let curve_voxels_buffer =
            resources::curve_voxel_buffer(&device, INITIAL_CURVE_VOXEL_CAPACITY);
        let shadow_set0_scene = resources::shadow_scene_buffer(&device);
        let shadow_set0_params =
            resources::shadow_params_buffer(&device, &queue, initial_shadow_params);
        let shadow_set1_scene = resources::shadow_scene_buffer(&device);
        let shadow_set1_params =
            resources::shadow_params_buffer(&device, &queue, initial_shadow_params);
        let shadow_sets = [
            ShadowResources {
                voxel_globals_bind_group: resources::voxel_globals_bind_group(
                    &device,
                    &voxel_bind_layout,
                    &globals_buffer,
                    &palette_buffer,
                    &layer_origins_buffer,
                    &voxel_instances_buffer,
                    &material_texture_view,
                    &shadow_set0_scene,
                    &shadow_set0_params,
                ),
                curve_globals_bind_group: resources::curve_globals_bind_group(
                    &device,
                    &curve_bind_layout,
                    &globals_buffer,
                    &palette_buffer,
                    &layer_origins_buffer,
                    &curve_voxels_buffer,
                    &material_texture_view,
                    &shadow_set0_scene,
                    &shadow_set0_params,
                ),
                compute_bind_group: resources::shadow_compute_bind_group(
                    &device,
                    &shadow_bind_layout,
                    &shadow_set0_scene,
                    &shadow_set0_params,
                    &curve_voxels_buffer,
                ),
                scene_buffer: shadow_set0_scene,
                params_buffer: shadow_set0_params,
            },
            ShadowResources {
                voxel_globals_bind_group: resources::voxel_globals_bind_group(
                    &device,
                    &voxel_bind_layout,
                    &globals_buffer,
                    &palette_buffer,
                    &layer_origins_buffer,
                    &voxel_instances_buffer,
                    &material_texture_view,
                    &shadow_set1_scene,
                    &shadow_set1_params,
                ),
                curve_globals_bind_group: resources::curve_globals_bind_group(
                    &device,
                    &curve_bind_layout,
                    &globals_buffer,
                    &palette_buffer,
                    &layer_origins_buffer,
                    &curve_voxels_buffer,
                    &material_texture_view,
                    &shadow_set1_scene,
                    &shadow_set1_params,
                ),
                compute_bind_group: resources::shadow_compute_bind_group(
                    &device,
                    &shadow_bind_layout,
                    &shadow_set1_scene,
                    &shadow_set1_params,
                    &curve_voxels_buffer,
                ),
                scene_buffer: shadow_set1_scene,
                params_buffer: shadow_set1_params,
            },
        ];

        let text_texture = text::create_texture(&device);
        let text_view = text_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let text_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("text sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let text_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("text bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let text_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("text bind group"),
            layout: &text_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&text_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&text_sampler),
                },
            ],
        });

        let text_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("text pipeline layout"),
            bind_group_layouts: &[Some(&text_bind_layout)],
            immediate_size: 0,
        });
        let text_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("text pipeline"),
            layout: Some(&text_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &text_shader,
                entry_point: Some("vs_text"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &text_shader,
                entry_point: Some("fs_text"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let scene_width = ((config.width as f32 * SCENE_RESOLUTION_SCALE).round() as u32).max(1);
        let scene_height = ((config.height as f32 * SCENE_RESOLUTION_SCALE).round() as u32).max(1);
        let scene_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("half-resolution scene"),
            size: wgpu::Extent3d {
                width: scene_width,
                height: scene_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scene_view = scene_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let blit_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest scene sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: &blit_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&blit_sampler),
                },
            ],
        });

        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit pipeline layout"),
            bind_group_layouts: &[Some(&blit_bind_layout)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene blit pipeline"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_blit"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_blit"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let depth_view = resources::depth_view(&device, scene_width, scene_height);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            opaque_pipeline,
            transparent_pipeline,
            text_pipeline,
            text_bind_group,
            voxel_bind_layout,
            compute_bind_layout,
            compute_pipeline,
            voxel_instances_buffer,
            voxel_instance_capacity: INITIAL_INSTANCE_CAPACITY,
            volume_bind_layout,
            object_types,
            curve_pipeline,
            curve_bind_layout,
            curve_voxels_buffer,
            curve_voxel_capacity: INITIAL_CURVE_VOXEL_CAPACITY,
            curve_voxel_count: 0,
            curve_revision: u64::MAX,
            curve_bounds: None,
            shadow_bind_layout,
            shadow_instances_layout,
            shadow_clear_pipeline,
            shadow_build_terrain_pipeline,
            shadow_clear_result_pipeline,
            shadow_scatter_curves_pipeline,
            shadow_scatter_objects_pipeline,
            shadow_rays_pipeline,
            shadow_sets,
            active_shadow_set: 0,
            shadow_job: None,
            next_shadow_update_at: Instant::now(),
            pending_shadow_target: None,
            shadow_instances_bind_group,
            shadow_grid: None,
            shadow_scene_revision: None,
            shadow_sun: [0.0, 0.0, 1.0],
            shadow_params: initial_shadow_params,
            palette_buffer,
            _material_texture: material_texture,
            material_texture_view,
            globals_buffer,
            layer_origins_buffer,
            depth_view,
            text_texture,
            last_text_fps: None,
            visible_chunks: 0,
            profile: RenderProfile {
                render_us: 0,
                sync_us: 0,
                upload_us: 0,
                surface_us: 0,
                encoding_us: 0,
                submit_us: 0,
                present_us: 0,
                opaque_draw_calls: 0,
                transparent_draw_calls: 0,
                opaque_instances: 0,
                transparent_instances: 0,
                curve_draw_calls: 0,
                curve_instances: 0,
                present_mode: present_mode_name,
                frame_latency: 1,
            },
            present_mode_name,
            chunks: HashMap::new(),
            chunk_order: Vec::new(),
            blit_pipeline,
            blit_bind_layout,
            blit_bind_group,
            scene_view,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return; // minimised
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);

        let scene_width = ((width as f32 * SCENE_RESOLUTION_SCALE).round() as u32).max(1);
        let scene_height = ((height as f32 * SCENE_RESOLUTION_SCALE).round() as u32).max(1);
        let scene_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("half-resolution scene"),
            size: wgpu::Extent3d {
                width: scene_width,
                height: scene_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        self.scene_view = scene_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let blit_sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest scene sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        self.blit_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: &self.blit_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&blit_sampler),
                },
            ],
        });
        self.depth_view = resources::depth_view(&self.device, scene_width, scene_height);
    }

    pub fn viewport(&self) -> Vec2 {
        Vec2::new(self.config.width as f32, self.config.height as f32)
    }

    pub fn profile_stats(&self) -> (usize, usize, RenderProfile) {
        (self.chunks.len(), self.visible_chunks, self.profile)
    }

    fn shared(&self) -> VolumeShared<'_> {
        VolumeShared {
            device: &self.device,
            queue: &self.queue,
            volume_layout: &self.volume_bind_layout,
            compute_bind_layout: &self.compute_bind_layout,
            compute_pipeline: &self.compute_pipeline,
        }
    }

    /// Loads the chunk square around the camera and frees chunks that left it.
    /// Freed chunks are simply dropped; the generator can regenerate them later.
    fn sync_chunks(&mut self, camera: &Camera, projection: &Projection, encoder: &mut wgpu::CommandEncoder) {
        let viewport = self.viewport();
        let scale = projection
            .layer_scale(MAX_TERRAIN_HEIGHT as f32, camera.zoom())
            .unwrap_or(camera.zoom() * projection.focal);
        let coverage_x = viewport.x / (CHUNK_SIZE as f32 * scale);
        let coverage_y = (viewport.y) / (CHUNK_SIZE as f32 * scale);
        let radius = (coverage_x.max(coverage_y) * 0.5).ceil().clamp(1.0, 4.0) as i32;

        let camera_pos = camera.position;
        let centre = ChunkPos::new(
            (camera_pos.x / CHUNK_SIZE as f32).floor() as i32,
            (camera_pos.y / CHUNK_SIZE as f32).floor() as i32 - 1,
        );
        let x0 = centre.x.saturating_sub(radius);
        let x1 = centre.x.saturating_add(radius);
        let y0 = centre.y.saturating_sub(radius);
        let y1 = centre.y.saturating_add(radius);

        self.chunks
            .retain(|pos, _| pos.x >= x0 && pos.x <= x1 && pos.y >= y0 && pos.y <= y1);

        let missing = missing_chunk_positions(&self.chunks, centre, x0, x1, y0, y1);
        for pos in missing
            .into_iter()
            .take(CHUNK_GENERATIONS_PER_FRAME)
        {
            let chunk = resources::chunk_volume(&self.shared(), pos, encoder);
            self.chunks.insert(pos, chunk);
        }

        // Keep a deterministic order so chunk instance indices (and therefore
        // their volume uniforms) are stable while the chunk set is unchanged.
        self.chunk_order = self.chunks.keys().copied().collect();
        self.chunk_order.sort_unstable_by_key(|pos| (pos.y, pos.x));

        self.visible_chunks = 0;
    }
    /// Grows the shared instance buffer (chunks + objects) and rebuilds the
    /// group 0 bind group that references it. Volume resources are untouched.
    fn ensure_instance_capacity(&mut self, needed: usize) {
        if needed <= self.voxel_instance_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_INSTANCE_CAPACITY);
        self.voxel_instances_buffer = resources::voxel_instance_buffer(&self.device, capacity);
        self.voxel_instance_capacity = capacity;
        for set in &mut self.shadow_sets {
            set.voxel_globals_bind_group = resources::voxel_globals_bind_group(
                &self.device,
                &self.voxel_bind_layout,
                &self.globals_buffer,
                &self.palette_buffer,
                &self.layer_origins_buffer,
                &self.voxel_instances_buffer,
                &self.material_texture_view,
                &set.scene_buffer,
                &set.params_buffer,
            );
        }
        self.shadow_instances_bind_group = resources::shadow_instances_bind_group(
            &self.device,
            &self.shadow_instances_layout,
            &self.voxel_instances_buffer,
        );
    }

    /// Lays out one instance record per chunk (snapped to its world offset) and
    /// per placed object, then points each volume's uniform at its start index.
    /// Uniforms are only rewritten when the start actually moves, so a steady
    /// scene uploads just the object instances. Each volume's resident textures
    /// are never re-sent.
    fn sync_volumes(&mut self, objects: &ObjectWorld) {
        let chunk_count = self.chunk_order.len();
        self.ensure_instance_capacity(chunk_count + objects.len());

        let mut instances = Vec::with_capacity(chunk_count + objects.len());
        let queue = &self.queue;
        let chunks = &mut self.chunks;
        for (index, pos) in self.chunk_order.iter().enumerate() {
            let offset = pos.world_offset();
            instances.push(VoxelInstanceGpu {
                origin: [offset[0] as f32, offset[1] as f32],
                base_layer: 0,
                _padding: 0,
            });
            if let Some(volume) = chunks.get_mut(pos)
                && volume.info.instance_start != index as u32
            {
                volume.info.instance_start = index as u32;
                queue.write_buffer(&volume.uniform, 0, bytemuck::bytes_of(&volume.info));
            }
        }

        let mut cursor = chunk_count as u32;
        for kind in ObjectType::all() {
            let start = cursor;
            let mut count = 0;
            for object in objects.objects().iter().filter(|o| o.kind == kind) {
                instances.push(VoxelInstanceGpu {
                    origin: [object.position.x, object.position.y],
                    base_layer: object.base_layer(),
                    _padding: 0,
                });
                count += 1;
            }
            cursor += count;
            if let Some(volume) = self.object_types.get_mut(&kind) {
                volume.instances = count;
                if volume.info.instance_start != start {
                    volume.info.instance_start = start;
                    queue.write_buffer(&volume.uniform, 0, bytemuck::bytes_of(&volume.info));
                }
            }
        }

        if !instances.is_empty() {
            self.queue.write_buffer(
                &self.voxel_instances_buffer,
                0,
                bytemuck::cast_slice(&instances),
            );
        }
    }

    /// Grows the curve voxel buffer and rebuilds the bind group that references
    /// it. Nothing else is re-sent.
    fn ensure_curve_capacity(&mut self, needed: usize) {
        if needed <= self.curve_voxel_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_CURVE_VOXEL_CAPACITY);
        self.curve_voxels_buffer = resources::curve_voxel_buffer(&self.device, capacity);
        self.curve_voxel_capacity = capacity;
        for set in &mut self.shadow_sets {
            set.curve_globals_bind_group = resources::curve_globals_bind_group(
                &self.device,
                &self.curve_bind_layout,
                &self.globals_buffer,
                &self.palette_buffer,
                &self.layer_origins_buffer,
                &self.curve_voxels_buffer,
                &self.material_texture_view,
                &set.scene_buffer,
                &set.params_buffer,
            );
            set.compute_bind_group = resources::shadow_compute_bind_group(
                &self.device,
                &self.shadow_bind_layout,
                &set.scene_buffer,
                &set.params_buffer,
                &self.curve_voxels_buffer,
            );
        }
    }

    /// Uploads the rasterised curve voxels. The CPU only re-rasterises curves
    /// that changed, so an unchanged frame uploads nothing.
    fn sync_curves(&mut self, curves: &mut CurveWorld) {
        let revision = curves.revision();
        if revision == self.curve_revision {
            return;
        }
        self.curve_revision = revision;
        let voxels = curves.voxels();
        self.curve_voxel_count = voxels.len();
        self.curve_bounds = curve_voxel_bounds(voxels);
        if voxels.is_empty() {
            return;
        }
        self.ensure_curve_capacity(voxels.len());
        let gpu: Vec<CurveVoxelGpu> = voxels
            .iter()
            .map(|voxel| CurveVoxelGpu {
                x: voxel.x,
                y: voxel.y,
                layer: voxel.layer,
                material: voxel.material.id() as u32,
                normal: voxel.normal,
                _padding: 0.0,
            })
            .collect();
        self.queue
            .write_buffer(&self.curve_voxels_buffer, 0, bytemuck::cast_slice(&gpu));
    }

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

    fn desired_shadow_target(&self, objects: &ObjectWorld, sun_direction: Vec3) -> ShadowTarget {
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

    /// Polls GPU progress and swaps in a completed shadow set atomically so the
    /// renderer never samples a half-updated bitmask/parameter pair.
    fn finalize_shadow_job_if_ready(&mut self) {
        let Some(job) = &self.shadow_job else {
            return;
        };
        let poll_result = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(job.submission.clone()),
            timeout: Some(Duration::ZERO),
        });
        let ready = matches!(poll_result, Ok(status) if status.wait_finished());
        if !ready {
            return;
        }
        let job = self.shadow_job.take().expect("job exists");
        self.active_shadow_set = job.set_index;
        self.shadow_params = job.target.params;
        self.shadow_sun = job.target.sun;
        self.shadow_scene_revision = Some(job.target.scene_revision);
        self.shadow_grid = job.target.grid;
    }

    /// Schedules one throttled shadow rebuild into the inactive set. Rendering
    /// continues from the currently active set until this submission completes.
    fn schedule_shadow_update(
        &mut self,
        objects: &ObjectWorld,
        target: ShadowTarget,
        now: Instant,
    ) {
        if self.shadow_job.is_some() || now < self.next_shadow_update_at {
            self.pending_shadow_target = Some(target);
            return;
        }

        let Some(grid) = target.grid else {
            self.pending_shadow_target = None;
            self.shadow_grid = None;
            self.shadow_scene_revision = Some(target.scene_revision);
            self.shadow_sun = target.sun;
            self.shadow_params = target.params;
            let set = &self.shadow_sets[self.active_shadow_set];
            self.queue
                .write_buffer(&set.params_buffer, 0, bytemuck::bytes_of(&target.params));
            return;
        };

        let set_index = 1usize.saturating_sub(self.active_shadow_set);
        let set = &self.shadow_sets[set_index];
        self.queue
            .write_buffer(&set.params_buffer, 0, bytemuck::bytes_of(&target.params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shadow update"),
            });
        {
            let ctx = passes::ShadowPassContext {
                bind_group: &set.compute_bind_group,
                words_per_section: grid.words_per_section(),
                curve_voxel_count: self.curve_voxel_count,
                object_types: &self.object_types,
                instances_bind_group: &self.shadow_instances_bind_group,
                size: grid.size(),
            };
            passes::shadow_clear(&mut encoder, &self.shadow_clear_pipeline, &ctx);
            passes::shadow_build_scene(
                &mut encoder,
                &self.shadow_build_terrain_pipeline,
                &self.shadow_scatter_curves_pipeline,
                &self.shadow_scatter_objects_pipeline,
                &ctx,
            );
        }
        passes::shadow_rays(
            &mut encoder,
            &self.shadow_rays_pipeline,
            &set.compute_bind_group,
            grid.size(),
        );

        let submission = self.queue.submit(Some(encoder.finish()));
        self.shadow_job = Some(ShadowJob {
            submission,
            target,
            set_index,
        });
        self.pending_shadow_target = None;
        self.next_shadow_update_at = now + SHADOW_UPDATE_INTERVAL;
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
        curves: &mut CurveWorld,
    ) {
        let render_start = Instant::now();
        let sync_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        self.sync_chunks(camera, projection, &mut encoder);
        let sync_us = sync_start.elapsed().as_micros();

        let upload_start = Instant::now();
        let viewport = self.viewport();
        let scene_viewport = Vec2::new(
            ((viewport.x * SCENE_RESOLUTION_SCALE).round() as u32).max(1) as f32,
            ((viewport.y * SCENE_RESOLUTION_SCALE).round() as u32).max(1) as f32,
        );
        // Terrain only exists through MAX_TERRAIN_HEIGHT. Empty upper layers add
        // no drawing and can be excluded entirely.
        let active_layer_count = (MAX_TERRAIN_HEIGHT + 1).min(WORLD_LAYERS);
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
        self.queue
            .write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&globals));

        let origins = gpu_layer_origins(camera, projection, scene_viewport, snap);
        let mut packed = [[0.0f32; 4]; 60];
        for (layer, origin) in origins.iter().enumerate() {
            let slot = &mut packed[layer / 2];
            let component = (layer % 2) * 2;
            slot[component] = origin.x;
            slot[component + 1] = origin.y;
        }
        self.queue
            .write_buffer(&self.layer_origins_buffer, 0, bytemuck::bytes_of(&packed));

        if self.last_text_fps != Some(fps) {
            text::update(&self.queue, &self.text_texture, fps);
            self.last_text_fps = Some(fps);
        }
        self.sync_volumes(objects);
        self.sync_curves(curves);
        self.finalize_shadow_job_if_ready();
        let desired_shadow = self.desired_shadow_target(objects, sun_direction);
        let active_target = ShadowTarget {
            grid: self.shadow_grid,
            scene_revision: self.shadow_scene_revision.unwrap_or((u64::MAX, u64::MAX)),
            sun: self.shadow_sun,
            params: self.shadow_params,
        };
        if desired_shadow != active_target {
            self.pending_shadow_target = Some(desired_shadow.clone());
        }
        let upload_us = upload_start.elapsed().as_micros();

        let surface_start = Instant::now();
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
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
        
        let curve_count = self.curve_voxel_count;
        let (visible_chunks, opaque_draw_calls, opaque_instances);
        let (transparent_draw_calls, transparent_instances);
        {
            let ctx = passes::VoxelPassContext {
                scene_view: &self.scene_view,
                depth_view: &self.depth_view,
                chunks: &self.chunks,
                chunk_order: &self.chunk_order,
                object_types: &self.object_types,
                globals_bind_group: &self.shadow_sets[self.active_shadow_set].voxel_globals_bind_group,
                camera,
                projection,
                viewport: scene_viewport,
                origins: &origins,
                active_layer_count,
            };
            (visible_chunks, opaque_draw_calls, opaque_instances) =
                passes::opaque_voxels(&mut encoder, &ctx, &self.opaque_pipeline);

            passes::opaque_curves(
                &mut encoder,
                &self.scene_view,
                &self.depth_view,
                &self.curve_pipeline,
                &self.shadow_sets[self.active_shadow_set].curve_globals_bind_group,
                curve_count,
            );

            (transparent_draw_calls, transparent_instances) =
                passes::transparent_voxels(&mut encoder, &ctx, &self.transparent_pipeline);
        }
        self.visible_chunks = visible_chunks;
        self.profile.opaque_draw_calls = opaque_draw_calls;
        self.profile.opaque_instances = opaque_instances;
        if curve_count > 0 {
            self.profile.curve_draw_calls = 1;
            self.profile.curve_instances = curve_count as u32;
        }
        self.profile.transparent_draw_calls = transparent_draw_calls;
        self.profile.transparent_instances = transparent_instances;

        passes::blit(
            &mut encoder,
            &view,
            &self.scene_view,
            &self.blit_pipeline,
            &self.blit_bind_group,
        );
        passes::text_overlay(
            &mut encoder,
            &view,
            &self.text_pipeline,
            &self.text_bind_group,
        );
        let encoding_us = encoding_start.elapsed().as_micros();

        let submit_start = Instant::now();
        self.queue.submit(Some(encoder.finish()));
        let submit_us = submit_start.elapsed().as_micros();

        if let Some(target) = self.pending_shadow_target.clone() {
            self.schedule_shadow_update(objects, target, render_start);
        }

        let present_start = Instant::now();
        self.queue.present(frame);
        let present_us = present_start.elapsed().as_micros();

        self.profile.render_us = render_start.elapsed().as_micros();
        self.profile.sync_us = sync_us;
        self.profile.upload_us = upload_us;
        self.profile.surface_us = surface_us;
        self.profile.encoding_us = encoding_us;
        self.profile.submit_us = submit_us;
        self.profile.present_us = present_us;
        self.profile.present_mode = self.present_mode_name;
    }
}

const CHUNK_GENERATIONS_PER_FRAME: usize = 1;
const SHADOW_UPDATE_INTERVAL: Duration = Duration::from_millis(80);

fn missing_chunk_positions(
    chunks: &HashMap<ChunkPos, VolumeGpu>,
    centre: ChunkPos,
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
) -> Vec<ChunkPos> {
    let mut missing = Vec::new();
    for cy in y0..=y1 {
        for cx in x0..=x1 {
            let pos = ChunkPos::new(cx, cy);
            if !chunks.contains_key(&pos) {
                missing.push(pos);
            }
        }
    }
    missing.sort_unstable_by_key(|pos| {
        let dx = i64::from(pos.x - centre.x);
        let dy = i64::from(pos.y - centre.y);
        (dx * dx + dy * dy, pos.y, pos.x)
    });
    missing
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_chunks_are_nearest_first_and_deterministic() {
        let centre = ChunkPos::new(0, 0);
        let chunks = HashMap::<ChunkPos, VolumeGpu>::new();

        let missing = missing_chunk_positions(&chunks, centre, -1, 1, -1, 1);

        assert_eq!(missing[0], ChunkPos::new(0, 0));
        assert_eq!(missing[1].x.abs().max(missing[1].y.abs()), 1);
        assert_eq!(missing.len(), 9);
    }
}
