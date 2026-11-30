//! GPU resource management: device, surface, layer texture, pipeline.
//!
//! This module owns every GPU object. It knows about the camera and projection
//! only through the plain numbers it uploads each frame.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use winit::window::Window;

use voxel25d::camera::Camera;
use voxel25d::curves::CurveWorld;
use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::projection::{Projection, gpu_layer_origins};
use voxel25d::world::{self, CHUNK_SIZE, ChunkPos, MAX_TERRAIN_HEIGHT, WORLD_LAYERS};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const FILL_WORKGROUP_SIZE: u32 = 8;
const SCENE_RESOLUTION_SCALE: f32 = 0.5;
const INITIAL_OBJECT_CAPACITY: usize = 16;
const INITIAL_CURVE_VOXEL_CAPACITY: usize = 1024;

/// Uniform block. Layout mirrors `Globals` in `shaders/opaque.wgsl`,
/// `shaders/transparent.wgsl`, `shaders/objects.wgsl` and
/// `shaders/curves.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    viewport: [f32; 2],
    zoom: f32,
    focal: f32,
    camera_height: f32,
    near: f32,
    far: f32,
    layer_count: u32,
    layer_height: f32,
    fps: u32,
    _padding: [u32; 2],
}

/// Per-chunk uniform: the chunk's world-space voxel offset. Layout mirrors
/// `ChunkUniform` in `shaders/opaque.wgsl` and `shaders/transparent.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChunkUniform {
    offset: [f32; 2],
    _padding: [f32; 2],
}

/// One placed object as uploaded each frame. Layout mirrors `ObjectInstance` in
/// `shaders/objects.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectInstanceGpu {
    origin: [f32; 2],
    base_layer: u32,
    _padding: u32,
}

/// Per-object-type constants. Layout mirrors `ObjectType` in
/// `shaders/objects.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectTypeUniform {
    object_start: u32,
    layer_count: u32,
    size: [u32; 2],
}

/// One rasterised curve voxel as uploaded each time a curve changes. Layout
/// mirrors `CurveVoxel` in `shaders/curves.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CurveVoxelGpu {
    x: i32,
    y: i32,
    layer: u32,
    material: u32,
}

/// One object type's shared GPU data: voxel layers, per-layer bounds and the
/// bind group that references them. Every instance of the type reuses these.
struct ObjectTypeGpu {
    bind_group: wgpu::BindGroup,
    uniform: wgpu::Buffer,
}

/// One chunk's GPU resources. The bind group keeps the chunk's texture and
/// uniform buffers alive.
struct ChunkRender {
    bind_group: wgpu::BindGroup,
}

/// Shared GPU resources referenced by every chunk's bind group.
struct ChunkShared<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    bind_layout: &'a wgpu::BindGroupLayout,
    compute_bind_layout: &'a wgpu::BindGroupLayout,
    compute_pipeline: &'a wgpu::ComputePipeline,
    globals_buffer: &'a wgpu::Buffer,
    palette_buffer: &'a wgpu::Buffer,
    layer_origins_buffer: &'a wgpu::Buffer,
}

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
            create_object_instance_buffer(&device, INITIAL_OBJECT_CAPACITY);
        let object_globals_bind_group = create_object_globals_bind_group(
            &device,
            &object_bind_layout,
            &globals_buffer,
            &palette_buffer,
            &layer_origins_buffer,
            &object_instances_buffer,
        );
        let mut object_types = HashMap::new();
        for kind in ObjectType::all() {
            let resources = create_object_type_gpu(&device, &queue, &object_type_bind_layout, kind);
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
        let curve_voxels_buffer = create_curve_voxel_buffer(&device, INITIAL_CURVE_VOXEL_CAPACITY);
        let curve_globals_bind_group = create_curve_globals_bind_group(
            &device,
            &curve_bind_layout,
            &globals_buffer,
            &palette_buffer,
            &layer_origins_buffer,
            &curve_voxels_buffer,
        );

        let text_texture = create_text_texture(&device);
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

        let depth_view = create_depth_view(&device, scene_width, scene_height);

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
        self.depth_view = create_depth_view(&self.device, scene_width, scene_height);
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
        let coverage_y = viewport.y / (CHUNK_SIZE as f32 * scale);
        let radius = (coverage_x.max(coverage_y) * 0.5).ceil().clamp(1.0, 3.0) as i32;

        let camera_pos = camera.position;
        let centre = ChunkPos::new(
            (camera_pos.x / CHUNK_SIZE as f32).floor() as i32,
            (camera_pos.y / CHUNK_SIZE as f32).floor() as i32,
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
                    let chunk = create_chunk(&self.shared(), pos);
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
        self.object_instances_buffer = create_object_instance_buffer(&self.device, capacity);
        self.object_instance_capacity = capacity;
        self.object_globals_bind_group = create_object_globals_bind_group(
            &self.device,
            &self.object_bind_layout,
            &self.globals_buffer,
            &self.palette_buffer,
            &self.layer_origins_buffer,
            &self.object_instances_buffer,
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
        self.curve_voxels_buffer = create_curve_voxel_buffer(&self.device, capacity);
        self.curve_voxel_capacity = capacity;
        self.curve_globals_bind_group = create_curve_globals_bind_group(
            &self.device,
            &self.curve_bind_layout,
            &self.globals_buffer,
            &self.palette_buffer,
            &self.layer_origins_buffer,
            &self.curve_voxels_buffer,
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

        if self.last_text_fps != Some(fps) {
            update_text_texture(&self.queue, &self.text_texture, fps);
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
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque layers"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        // Keep the opaque depth so the transparent pass can test it.
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            // One quad (6 vertices) per layer, per chunk; no voxel geometry.
            for (pos, chunk) in &self.chunks {
                if chunk_intersects_viewport(
                    *pos,
                    camera,
                    projection,
                    scene_viewport,
                    &origins,
                    active_layer_count,
                ) {
                    self.visible_chunks += 1;
                    self.profile.opaque_draw_calls += 1;
                    self.profile.opaque_instances += active_layer_count;
                    pass.set_bind_group(0, &chunk.bind_group, &[]);
                    pass.draw(0..6, 0..active_layer_count);
                }
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque objects"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.object_pipeline);
            pass.set_bind_group(0, &self.object_globals_bind_group, &[]);
            // One draw per object type; each instance contributes one quad per
            // local layer, and all instances share the type's texture.
            for kind in ObjectType::all() {
                let count = objects.count_of(kind);
                if count == 0 {
                    continue;
                }
                let Some(gpu) = self.object_types.get(&kind) else {
                    continue;
                };
                pass.set_bind_group(1, &gpu.bind_group, &[]);
                let instances = (count as u32) * kind.layer_count();
                pass.draw(0..6, 0..instances);
            }
        }
        if self.curve_voxel_count > 0 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque curves"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.curve_pipeline);
            pass.set_bind_group(0, &self.curve_globals_bind_group, &[]);
            // One quad per rasterised curve voxel; the voxel record carries its
            // own material, so a single draw covers every curve.
            pass.draw(0..6, 0..self.curve_voxel_count as u32);
            self.profile.curve_draw_calls = 1;
            self.profile.curve_instances = self.curve_voxel_count as u32;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transparent layers"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.transparent_pipeline);
            for (pos, chunk) in &self.chunks {
                if chunk_intersects_viewport(
                    *pos,
                    camera,
                    projection,
                    scene_viewport,
                    &origins,
                    active_layer_count,
                ) {
                    self.profile.transparent_draw_calls += 1;
                    self.profile.transparent_instances += active_layer_count;
                    pass.set_bind_group(0, &chunk.bind_group, &[]);
                    pass.draw(0..6, 0..active_layer_count);
                }
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &self.blit_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("text overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.text_pipeline);
            pass.set_bind_group(0, &self.text_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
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

fn chunk_intersects_viewport(
    pos: ChunkPos,
    camera: &Camera,
    projection: &Projection,
    viewport: Vec2,
    origins: &[Vec2; WORLD_LAYERS as usize],
    active_layer_count: u32,
) -> bool {
    let offset = pos.world_offset();
    let offset = Vec2::new(offset[0] as f32, offset[1] as f32);
    let chunk_size = CHUNK_SIZE as f32;

    for (z, &origin) in origins.iter().enumerate().take(active_layer_count as usize) {
        let Some(scale) = projection.layer_scale(z as f32, camera.zoom()) else {
            continue;
        };
        let origin = origin + offset * scale;
        let min_x = origin.x;
        let min_y = origin.y;
        let max_x = origin.x + chunk_size * scale;
        let max_y = origin.y + chunk_size * scale;
        if max_x >= 0.0 && max_y >= 0.0 && min_x <= viewport.x && min_y <= viewport.y {
            return true;
        }
    }
    false
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_object_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object instances"),
        size: (capacity * std::mem::size_of::<ObjectInstanceGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_curve_voxel_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve voxels"),
        size: (capacity * std::mem::size_of::<CurveVoxelGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_curve_globals_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    layer_origins: &wgpu::Buffer,
    voxels: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("curve globals bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: palette.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: layer_origins.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: voxels.as_entire_binding(),
            },
        ],
    })
}

fn create_object_globals_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    layer_origins: &wgpu::Buffer,
    instances: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("object globals bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: palette.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: layer_origins.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: instances.as_entire_binding(),
            },
        ],
    })
}

/// Builds one object type's GPU resources. The voxel template and per-layer
/// bounds are computed once on the CPU and uploaded once; every instance of
/// this type reuses them.
fn create_object_type_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    kind: ObjectType,
) -> ObjectTypeGpu {
    let template = kind.template();
    let [width, height, layers] = template.size;

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("object type layers"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    // Copy rows into 256-byte-aligned staging memory before uploading.
    const ROW_ALIGN: u32 = 256;
    let row_bytes = width * 4;
    let padded_row_bytes = row_bytes.div_ceil(ROW_ALIGN) * ROW_ALIGN;
    let mut data = vec![0u8; (padded_row_bytes * height * layers) as usize];
    for layer in 0..layers {
        for y in 0..height {
            let src_start = ((layer * height + y) * width) as usize;
            let src = &template.voxels[src_start..src_start + width as usize];
            let dst_start = ((layer * height + y) * padded_row_bytes) as usize;
            data[dst_start..dst_start + row_bytes as usize]
                .copy_from_slice(bytemuck::cast_slice(src));
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_row_bytes),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
    );

    let bounds_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object layer bounds"),
        size: (layers as u64) * std::mem::size_of::<[u32; 4]>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&bounds_buffer, 0, bytemuck::cast_slice(&template.bounds));

    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object type uniform"),
        size: std::mem::size_of::<ObjectTypeUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let initial = ObjectTypeUniform {
        object_start: 0,
        layer_count: layers,
        size: [width, height],
    };
    queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&initial));

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("object type bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bounds_buffer.as_entire_binding(),
            },
        ],
    });

    ObjectTypeGpu {
        bind_group,
        uniform,
    }
}

/// Creates one chunk's storage texture, fills it on the GPU with the Perlin
/// generator, and builds the render bind group.
fn create_chunk(shared: &ChunkShared<'_>, chunk: ChunkPos) -> ChunkRender {
    let layer_view = create_chunk_texture(shared.device);

    let offset = chunk.world_offset();
    let chunk_offset = ChunkUniform {
        offset: [offset[0] as f32, offset[1] as f32],
        _padding: [0.0; 2],
    };
    let chunk_offset_buffer = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk offset"),
        size: std::mem::size_of::<ChunkUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    shared
        .queue
        .write_buffer(&chunk_offset_buffer, 0, bytemuck::bytes_of(&chunk_offset));

    let layer_bounds_buffer = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk layer bounds"),
        size: (WORLD_LAYERS as u64) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut initial_bounds = [[0u32; 4]; WORLD_LAYERS as usize];
    initial_bounds.fill([CHUNK_SIZE, CHUNK_SIZE, 0, 0]);
    shared
        .queue
        .write_buffer(&layer_bounds_buffer, 0, bytemuck::bytes_of(&initial_bounds));

    let fill_bind_group = shared.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("chunk fill bind group"),
        layout: shared.compute_bind_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&layer_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: chunk_offset_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: layer_bounds_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = shared
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fill chunk"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fill chunk pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(shared.compute_pipeline);
        pass.set_bind_group(0, &fill_bind_group, &[]);
        pass.dispatch_workgroups(
            CHUNK_SIZE.div_ceil(FILL_WORKGROUP_SIZE),
            CHUNK_SIZE.div_ceil(FILL_WORKGROUP_SIZE),
            MAX_TERRAIN_HEIGHT + 1,
        );
    }
    shared.queue.submit(Some(encoder.finish()));

    let bind_group = shared.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("chunk bind group"),
        layout: shared.bind_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: shared.globals_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: shared.palette_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&layer_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: layer_bounds_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: shared.layer_origins_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: chunk_offset_buffer.as_entire_binding(),
            },
        ],
    });

    ChunkRender { bind_group }
}

fn create_chunk_texture(device: &wgpu::Device) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel chunk layers"),
        size: wgpu::Extent3d {
            width: CHUNK_SIZE,
            height: CHUNK_SIZE,
            depth_or_array_layers: WORLD_LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn create_text_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("text atlas"),
        size: wgpu::Extent3d {
            width: 192,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn update_text_texture(queue: &wgpu::Queue, texture: &wgpu::Texture, fps: u32) {
    const WIDTH: u32 = 192;
    const HEIGHT: u32 = 32;

    let mut pixels = vec![0u8; (WIDTH * HEIGHT) as usize];
    let font = FontRef::try_from_slice(include_bytes!("../assets/DejaVuSansMono.ttf"))
        .expect("bundled font should be valid");
    let scale = PxScale::from(26.0);
    let scaled = font.as_scaled(scale);
    let text = format!("FPS {}", fps.min(999));
    let mut caret = 8.0;

    for ch in text.chars() {
        let id = font.glyph_id(ch);
        let glyph = id.with_scale_and_position(scale, point(caret, 28.0));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|x, y, coverage| {
                let px = bounds.min.x as i32 + x as i32;
                let py = bounds.min.y as i32 + y as i32;
                if px >= 0 && py >= 0 && px < WIDTH as i32 && py < HEIGHT as i32 {
                    let index = (py as u32 * WIDTH + px as u32) as usize;
                    pixels[index] = pixels[index].max((coverage * 255.0) as u8);
                }
            });
        }
        caret += scaled.h_advance(id);
    }

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(WIDTH),
            rows_per_image: Some(HEIGHT),
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
}
