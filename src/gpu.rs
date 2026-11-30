//! GPU renderer orchestration, window frame synchronization, and public API.
//!
//! This module owns every GPU object. It knows about the camera and projection
//! only through the plain numbers it uploads each frame.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use winit::window::Window;

use voxel25d::camera::Camera;
use voxel25d::curves::CurveWorld;
use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::projection::{Projection, SNAP_SHEAR_PX_PER_DEPTH, gpu_layer_origins};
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

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    text_pipeline: wgpu::RenderPipeline,
    text_bind_group: wgpu::BindGroup,
    bind_layout: wgpu::BindGroupLayout,
    compute_bind_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    object_pipeline: wgpu::RenderPipeline,
    object_bind_layout: wgpu::BindGroupLayout,
    object_globals_bind_group: wgpu::BindGroup,
    object_instances_buffer: wgpu::Buffer,
    object_instance_capacity: usize,
    object_types: HashMap<ObjectType, ObjectTypeGpu>,
    curve_pipeline: wgpu::RenderPipeline,
    curve_bind_layout: wgpu::BindGroupLayout,
    curve_globals_bind_group: wgpu::BindGroup,
    curve_voxels_buffer: wgpu::Buffer,
    curve_voxel_capacity: usize,
    curve_voxel_count: usize,
    curve_revision: u64,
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
    chunks: HashMap<ChunkPos, ChunkRender>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_layout: wgpu::BindGroupLayout,
    blit_bind_group: wgpu::BindGroup,
    blit_ao_bind_group: wgpu::BindGroup,
    scene_view: wgpu::TextureView,
    // SSAO ping-pong: raw occlusion -> horizontal blur -> vertical blur, so the
    // final smoothed term ends up back in `ao_a_view`. `ao_view` holds the
    // composited scene the blit reads.
    ao_a_view: wgpu::TextureView,
    ao_b_view: wgpu::TextureView,
    ao_view: wgpu::TextureView,
    ssao_bind_layout: wgpu::BindGroupLayout,
    ssao_bind_group: wgpu::BindGroup,
    ssao_pipeline: wgpu::RenderPipeline,
    ssao_uniform: wgpu::Buffer,
    ssao_blur_bind_layout: wgpu::BindGroupLayout,
    ssao_blur_pipeline: wgpu::RenderPipeline,
    ssao_blur_uniform_horizontal: wgpu::Buffer,
    ssao_blur_uniform_vertical: wgpu::Buffer,
    ssao_blur_horizontal_bind_group: wgpu::BindGroup,
    ssao_blur_vertical_bind_group: wgpu::BindGroup,
    ssao_composite_bind_layout: wgpu::BindGroupLayout,
    ssao_composite_pipeline: wgpu::RenderPipeline,
    ssao_composite_bind_group: wgpu::BindGroup,
    ssao_enabled: bool,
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

        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bind layout"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform_entry(4),
                uniform_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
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
                ],
            });
        // Object pass group 0: the per-frame data shared by every object.
        let object_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("object bind layout"),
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
                ],
            });
        // Object pass group 1: one entry per object type, shared by instances.
        let object_type_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("object type bind layout"),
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
        let object_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("object shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/objects.wgsl").into()),
        });
        let curve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("curve shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/curves.wgsl").into()),
        });
        let ssao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ssao.wgsl").into()),
        });
        let ssao_blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao blur shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ssao_blur.wgsl").into()),
        });
        let ssao_composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao composite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ssao_composite.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("layer pipeline"),
            layout: Some(&pipeline_layout),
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
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let transparent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("transparent layer pipeline"),
            layout: Some(&pipeline_layout),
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

        let object_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("object pipeline layout"),
                bind_group_layouts: &[Some(&object_bind_layout), Some(&object_type_bind_layout)],
                immediate_size: 0,
            });
        let object_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("object pipeline"),
            layout: Some(&object_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &object_shader,
                entry_point: Some("vs_objects"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &object_shader,
                entry_point: Some("fs_objects"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None, // opaque objects only; translucent ones are discarded
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            // Objects are drawn after terrain. `LessEqual` plus the shader's tiny
            // depth bias lets an object win a same-layer tie against terrain while
            // still being occluded by any nearer layer.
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

        let object_instances_buffer =
            resources::object_instance_buffer(&device, INITIAL_OBJECT_CAPACITY);
        let object_globals_bind_group = resources::object_globals_bind_group(
            &device,
            &object_bind_layout,
            &globals_buffer,
            &palette_buffer,
            &layer_origins_buffer,
            &object_instances_buffer,
            &material_texture_view,
        );
        let mut object_types = HashMap::new();
        for kind in ObjectType::all() {
            let resources =
                resources::object_type_gpu(&device, &queue, &object_type_bind_layout, kind);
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
        let curve_globals_bind_group = resources::curve_globals_bind_group(
            &device,
            &curve_bind_layout,
            &globals_buffer,
            &palette_buffer,
            &layer_origins_buffer,
            &curve_voxels_buffer,
            &material_texture_view,
        );

        // SSAO stage 1: reconstruct world positions from depth and measure the
        // raw per-pixel occlusion term.
        let ssao_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1),
            ],
        });
        let ssao_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssao params"),
            size: std::mem::size_of::<SsaoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ssao_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao pipeline layout"),
            bind_group_layouts: &[Some(&ssao_bind_layout)],
            immediate_size: 0,
        });
        let ssao_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssao pipeline"),
            layout: Some(&ssao_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ssao_shader,
                entry_point: Some("vs_ssao"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ssao_shader,
                entry_point: Some("fs_ssao"),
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

        // SSAO stage 2: separable bilateral blur that removes the kernel noise
        // without smoothing across depth steps.
        let ssao_blur_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ssao blur bind layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    uniform_entry(2),
                ],
            });
        // One uniform per axis: both are written once, so the two passes cannot
        // clobber each other's direction before the frame is submitted.
        let blur_uniform = |label: &str, texel_step: [f32; 2]| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<SsaoBlurUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(
                &buffer,
                0,
                bytemuck::bytes_of(&SsaoBlurUniform {
                    texel_step,
                    radius: SSAO_BLUR_RADIUS as f32,
                    depth_threshold: SSAO_BLUR_DEPTH_THRESHOLD,
                }),
            );
            buffer
        };
        let ssao_blur_uniform_horizontal =
            blur_uniform("ssao blur params (horizontal)", [1.0, 0.0]);
        let ssao_blur_uniform_vertical = blur_uniform("ssao blur params (vertical)", [0.0, 1.0]);
        let ssao_blur_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ssao blur pipeline layout"),
                bind_group_layouts: &[Some(&ssao_blur_bind_layout)],
                immediate_size: 0,
            });
        let ssao_blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssao blur pipeline"),
            layout: Some(&ssao_blur_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ssao_blur_shader,
                entry_point: Some("vs_blur"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ssao_blur_shader,
                entry_point: Some("fs_blur"),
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

        // SSAO stage 3: multiply the smoothed term into the scene colour.
        let ssao_composite_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ssao composite bind layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let ssao_composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ssao composite pipeline layout"),
                bind_group_layouts: &[Some(&ssao_composite_bind_layout)],
                immediate_size: 0,
            });
        let ssao_composite_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ssao composite pipeline"),
                layout: Some(&ssao_composite_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &ssao_composite_shader,
                    entry_point: Some("vs_composite"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &ssao_composite_shader,
                    entry_point: Some("fs_composite"),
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
        let scene_view = resources::color_target(
            &device,
            "half-resolution scene",
            scene_width,
            scene_height,
            format,
        );
        let ao_a_view = resources::color_target(
            &device,
            "ssao occlusion a",
            scene_width,
            scene_height,
            format,
        );
        let ao_b_view = resources::color_target(
            &device,
            "ssao occlusion b",
            scene_width,
            scene_height,
            format,
        );
        let ao_view =
            resources::color_target(&device, "ssao scene", scene_width, scene_height, format);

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
        let blit_bind_group =
            resources::scene_bind_group(&device, &blit_bind_layout, &scene_view, &blit_sampler);
        let blit_ao_bind_group =
            resources::scene_bind_group(&device, &blit_bind_layout, &ao_view, &blit_sampler);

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
        let ssao_bind_group =
            resources::ssao_bind_group(&device, &ssao_bind_layout, &depth_view, &ssao_uniform);
        let ssao_blur_horizontal_bind_group = resources::ssao_blur_bind_group(
            &device,
            &ssao_blur_bind_layout,
            &ao_a_view,
            &depth_view,
            &ssao_blur_uniform_horizontal,
        );
        let ssao_blur_vertical_bind_group = resources::ssao_blur_bind_group(
            &device,
            &ssao_blur_bind_layout,
            &ao_b_view,
            &depth_view,
            &ssao_blur_uniform_vertical,
        );
        let ssao_composite_bind_group = resources::ssao_composite_bind_group(
            &device,
            &ssao_composite_bind_layout,
            &scene_view,
            &ao_a_view,
        );

        Ok(Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            transparent_pipeline,
            text_pipeline,
            text_bind_group,
            bind_layout,
            compute_bind_layout,
            compute_pipeline,
            object_pipeline,
            object_bind_layout,
            object_globals_bind_group,
            object_instances_buffer,
            object_instance_capacity: INITIAL_OBJECT_CAPACITY,
            object_types,
            curve_pipeline,
            curve_bind_layout,
            curve_globals_bind_group,
            curve_voxels_buffer,
            curve_voxel_capacity: INITIAL_CURVE_VOXEL_CAPACITY,
            curve_voxel_count: 0,
            curve_revision: u64::MAX,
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
            blit_pipeline,
            blit_bind_layout,
            blit_bind_group,
            blit_ao_bind_group,
            scene_view,
            ao_a_view,
            ao_b_view,
            ao_view,
            ssao_bind_layout,
            ssao_bind_group,
            ssao_pipeline,
            ssao_uniform,
            ssao_blur_bind_layout,
            ssao_blur_pipeline,
            ssao_blur_uniform_horizontal,
            ssao_blur_uniform_vertical,
            ssao_blur_horizontal_bind_group,
            ssao_blur_vertical_bind_group,
            ssao_composite_bind_layout,
            ssao_composite_pipeline,
            ssao_composite_bind_group,
            ssao_enabled: true,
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
        self.scene_view = resources::color_target(
            &self.device,
            "half-resolution scene",
            scene_width,
            scene_height,
            self.config.format,
        );
        self.ao_a_view = resources::color_target(
            &self.device,
            "ssao occlusion a",
            scene_width,
            scene_height,
            self.config.format,
        );
        self.ao_b_view = resources::color_target(
            &self.device,
            "ssao occlusion b",
            scene_width,
            scene_height,
            self.config.format,
        );
        self.ao_view = resources::color_target(
            &self.device,
            "ssao scene",
            scene_width,
            scene_height,
            self.config.format,
        );
        let blit_sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest scene sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        self.blit_bind_group = resources::scene_bind_group(
            &self.device,
            &self.blit_bind_layout,
            &self.scene_view,
            &blit_sampler,
        );
        self.blit_ao_bind_group = resources::scene_bind_group(
            &self.device,
            &self.blit_bind_layout,
            &self.ao_view,
            &blit_sampler,
        );
        self.depth_view = resources::depth_view(&self.device, scene_width, scene_height);
        self.ssao_bind_group = resources::ssao_bind_group(
            &self.device,
            &self.ssao_bind_layout,
            &self.depth_view,
            &self.ssao_uniform,
        );
        self.ssao_blur_horizontal_bind_group = resources::ssao_blur_bind_group(
            &self.device,
            &self.ssao_blur_bind_layout,
            &self.ao_a_view,
            &self.depth_view,
            &self.ssao_blur_uniform_horizontal,
        );
        self.ssao_blur_vertical_bind_group = resources::ssao_blur_bind_group(
            &self.device,
            &self.ssao_blur_bind_layout,
            &self.ao_b_view,
            &self.depth_view,
            &self.ssao_blur_uniform_vertical,
        );
        self.ssao_composite_bind_group = resources::ssao_composite_bind_group(
            &self.device,
            &self.ssao_composite_bind_layout,
            &self.scene_view,
            &self.ao_a_view,
        );
    }

    /// Enables or disables the SSAO composite pass.
    pub fn set_ssao(&mut self, enabled: bool) {
        self.ssao_enabled = enabled;
    }

    pub fn viewport(&self) -> Vec2 {
        Vec2::new(self.config.width as f32, self.config.height as f32)
    }

    pub fn profile_stats(&self) -> (usize, usize, RenderProfile) {
        (self.chunks.len(), self.visible_chunks, self.profile)
    }

    fn shared(&self) -> ChunkShared<'_> {
        ChunkShared {
            device: &self.device,
            queue: &self.queue,
            bind_layout: &self.bind_layout,
            compute_bind_layout: &self.compute_bind_layout,
            compute_pipeline: &self.compute_pipeline,
            globals_buffer: &self.globals_buffer,
            palette_buffer: &self.palette_buffer,
            layer_origins_buffer: &self.layer_origins_buffer,
            material_texture_view: &self.material_texture_view,
        }
    }

    /// Loads the chunk square around the camera and frees chunks that left it.
    /// Freed chunks are simply dropped; the generator can regenerate them later.
    fn sync_chunks(&mut self, camera: &Camera, projection: &Projection) {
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

        for cy in y0..=y1 {
            for cx in x0..=x1 {
                let pos = ChunkPos::new(cx, cy);
                if !self.chunks.contains_key(&pos) {
                    let chunk = resources::chunk(&self.shared(), pos);
                    self.chunks.insert(pos, chunk);
                }
            }
        }

        self.visible_chunks = 0;
    }
    /// Grows the per-frame object instance buffer and rebuilds the bind group
    /// that references it. Type textures and bounds are untouched.
    fn ensure_object_capacity(&mut self, needed: usize) {
        if needed <= self.object_instance_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_OBJECT_CAPACITY);
        self.object_instances_buffer = resources::object_instance_buffer(&self.device, capacity);
        self.object_instance_capacity = capacity;
        self.object_globals_bind_group = resources::object_globals_bind_group(
            &self.device,
            &self.object_bind_layout,
            &self.globals_buffer,
            &self.palette_buffer,
            &self.layer_origins_buffer,
            &self.object_instances_buffer,
            &self.material_texture_view,
        );
    }

    /// Uploads one small record per placed object plus each type's starting
    /// index. The type's voxel texture is already resident and is not re-sent.
    fn sync_objects(&mut self, objects: &ObjectWorld) {
        self.ensure_object_capacity(objects.len());

        let mut instances = Vec::with_capacity(objects.len());
        for kind in ObjectType::all() {
            let start = instances.len() as u32;
            for object in objects.objects().iter().filter(|o| o.kind == kind) {
                instances.push(ObjectInstanceGpu {
                    origin: [object.position.x, object.position.y],
                    base_layer: object.base_layer(),
                    _padding: 0,
                });
            }
            let dims = kind.dimensions();
            let uniform = ObjectTypeUniform {
                object_start: start,
                layer_count: kind.layer_count(),
                size: [dims[0], dims[1]],
            };
            if let Some(gpu) = self.object_types.get(&kind) {
                self.queue
                    .write_buffer(&gpu.uniform, 0, bytemuck::bytes_of(&uniform));
            }
        }

        if !instances.is_empty() {
            self.queue.write_buffer(
                &self.object_instances_buffer,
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
        self.curve_globals_bind_group = resources::curve_globals_bind_group(
            &self.device,
            &self.curve_bind_layout,
            &self.globals_buffer,
            &self.palette_buffer,
            &self.layer_origins_buffer,
            &self.curve_voxels_buffer,
            &self.material_texture_view,
        );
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
            })
            .collect();
        self.queue
            .write_buffer(&self.curve_voxels_buffer, 0, bytemuck::cast_slice(&gpu));
    }

    /// Renders one frame. Recoverable surface problems are handled internally.
    pub fn render(
        &mut self,
        camera: &Camera,
        projection: &Projection,
        snap: bool,
        fps: u32,
        objects: &ObjectWorld,
        curves: &mut CurveWorld,
    ) {
        let render_start = Instant::now();
        let sync_start = Instant::now();
        self.sync_chunks(camera, projection);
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
            _padding: [0; 2],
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

        // The shear zero point only exists when at least one layer is valid.
        let top_depth = projection.top_depth();
        let ssao = SsaoUniform {
            viewport: scene_viewport.to_array(),
            near: projection.near.max(1e-6),
            far: projection.far(),
            zoom: camera.zoom(),
            focal: projection.focal,
            camera_height: projection.camera_height,
            layer_height: projection.layer_height,
            camera_xy: camera.position.to_array(),
            top_depth: top_depth.unwrap_or(projection.camera_height),
            shear_px_per_depth: match (snap, top_depth) {
                (true, Some(_)) => SNAP_SHEAR_PX_PER_DEPTH,
                _ => 0.0,
            },
            radius: SSAO_RADIUS,
            strength: SSAO_STRENGTH,
            bias: SSAO_BIAS,
            _padding: 0.0,
        };
        self.queue
            .write_buffer(&self.ssao_uniform, 0, bytemuck::bytes_of(&ssao));

        if self.last_text_fps != Some(fps) {
            text::update(&self.queue, &self.text_texture, fps);
            self.last_text_fps = Some(fps);
        }
        self.sync_objects(objects);
        self.sync_curves(curves);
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
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        let terrain_ctx = passes::TerrainPassContext {
            scene_view: &self.scene_view,
            depth_view: &self.depth_view,
            chunks: &self.chunks,
            camera,
            projection,
            viewport: scene_viewport,
            origins: &origins,
            active_layer_count,
        };
        let (visible_chunks, opaque_draw_calls, opaque_instances) =
            passes::opaque_terrain(&mut encoder, &terrain_ctx, &self.pipeline);
        self.visible_chunks = visible_chunks;
        self.profile.opaque_draw_calls = opaque_draw_calls;
        self.profile.opaque_instances = opaque_instances;

        self.profile.opaque_instances += passes::opaque_objects(
            &mut encoder,
            &self.scene_view,
            &self.depth_view,
            &self.object_pipeline,
            &self.object_globals_bind_group,
            &self.object_types,
            objects,
        );

        passes::opaque_curves(
            &mut encoder,
            &self.scene_view,
            &self.depth_view,
            &self.curve_pipeline,
            &self.curve_globals_bind_group,
            self.curve_voxel_count,
        );
        if self.curve_voxel_count > 0 {
            self.profile.curve_draw_calls = 1;
            self.profile.curve_instances = self.curve_voxel_count as u32;
        }

        let (transparent_draw_calls, transparent_instances) =
            passes::transparent_terrain(&mut encoder, &terrain_ctx, &self.transparent_pipeline);
        self.profile.transparent_draw_calls = transparent_draw_calls;
        self.profile.transparent_instances = transparent_instances;

        if self.ssao_enabled {
            // Raw occlusion into A, blur A -> B, blur B -> A, then composite A.
            passes::ssao_stage(
                &mut encoder,
                "ssao",
                &self.ao_a_view,
                &self.ssao_pipeline,
                &self.ssao_bind_group,
            );
            passes::ssao_stage(
                &mut encoder,
                "ssao blur horizontal",
                &self.ao_b_view,
                &self.ssao_blur_pipeline,
                &self.ssao_blur_horizontal_bind_group,
            );
            passes::ssao_stage(
                &mut encoder,
                "ssao blur vertical",
                &self.ao_a_view,
                &self.ssao_blur_pipeline,
                &self.ssao_blur_vertical_bind_group,
            );
            passes::ssao_stage(
                &mut encoder,
                "ssao composite",
                &self.ao_view,
                &self.ssao_composite_pipeline,
                &self.ssao_composite_bind_group,
            );
        }
        let blit_bind_group = if self.ssao_enabled {
            &self.blit_ao_bind_group
        } else {
            &self.blit_bind_group
        };
        passes::blit(
            &mut encoder,
            &view,
            &self.scene_view,
            &self.blit_pipeline,
            blit_bind_group,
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
