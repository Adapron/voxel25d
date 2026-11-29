//! GPU resource management: device, surface, layer texture, pipeline.
//!
//! This module owns every GPU object. It knows about the camera and projection
//! only through the plain numbers it uploads each frame.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use winit::window::Window;

use voxel25d::camera::Camera;
use voxel25d::projection::{Projection, gpu_layer_origins};
use voxel25d::world::{self, CHUNK_SIZE, ChunkGenerator, ChunkPos, WORLD_LAYERS};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Number of chunks kept loaded in each direction around the camera. The world
/// is infinite; chunks outside this square are dropped and regenerated if the
/// camera returns.
const CHUNK_VIEW_RADIUS: i32 = 3;

/// Uniform block. Layout mirrors `Globals` in `shader.wgsl`.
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
/// `ChunkUniform` in `shader.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChunkUniform {
    offset: [f32; 2],
    _padding: [f32; 2],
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
    globals_buffer: &'a wgpu::Buffer,
    palette_buffer: &'a wgpu::Buffer,
    layer_origins_buffer: &'a wgpu::Buffer,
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
    palette_buffer: wgpu::Buffer,
    globals_buffer: wgpu::Buffer,
    layer_origins_buffer: wgpu::Buffer,
    generator: ChunkGenerator,
    depth_view: wgpu::TextureView,
    text_texture: wgpu::Texture,
    chunks: HashMap<ChunkPos, ChunkRender>,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, generator: ChunkGenerator) -> Result<Self, String> {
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
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
                wgpu::PresentMode::Mailbox
            } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
                wgpu::PresentMode::Immediate
            } else {
                wgpu::PresentMode::Fifo
            },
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
                uniform_entry(3),
                uniform_entry(4),
                uniform_entry(5),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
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
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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
                module: &shader,
                entry_point: Some("vs_transparent"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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
                module: &shader,
                entry_point: Some("vs_text"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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

        let depth_view = create_depth_view(&device, config.width, config.height);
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
            palette_buffer,
            globals_buffer,
            layer_origins_buffer,
            generator,
            depth_view,
            text_texture,
            chunks: HashMap::new(),
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return; // minimised
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, width, height);
    }

    pub fn viewport(&self) -> Vec2 {
        Vec2::new(self.config.width as f32, self.config.height as f32)
    }

    fn shared(&self) -> ChunkShared<'_> {
        ChunkShared {
            device: &self.device,
            queue: &self.queue,
            bind_layout: &self.bind_layout,
            globals_buffer: &self.globals_buffer,
            palette_buffer: &self.palette_buffer,
            layer_origins_buffer: &self.layer_origins_buffer,
        }
    }

    /// Loads the chunk square around the camera and frees chunks that left it.
    /// Freed chunks are simply dropped; the generator can regenerate them later.
    fn sync_chunks(&mut self, camera_pos: Vec2) {
        let centre = ChunkPos::new(
            (camera_pos.x / CHUNK_SIZE as f32).floor() as i32,
            (camera_pos.y / CHUNK_SIZE as f32).floor() as i32,
        );
        let x0 = centre.x.saturating_sub(CHUNK_VIEW_RADIUS);
        let x1 = centre.x.saturating_add(CHUNK_VIEW_RADIUS);
        let y0 = centre.y.saturating_sub(CHUNK_VIEW_RADIUS);
        let y1 = centre.y.saturating_add(CHUNK_VIEW_RADIUS);

        self.chunks
            .retain(|pos, _| pos.x >= x0 && pos.x <= x1 && pos.y >= y0 && pos.y <= y1);

        for cy in y0..=y1 {
            for cx in x0..=x1 {
                let pos = ChunkPos::new(cx, cy);
                if !self.chunks.contains_key(&pos) {
                    let chunk = create_chunk(&self.shared(), pos, self.generator);
                    self.chunks.insert(pos, chunk);
                }
            }
        }
    }

    /// Renders one frame. Recoverable surface problems are handled internally.
    pub fn render(&mut self, camera: &Camera, projection: &Projection, snap: bool, fps: u32) {
        self.sync_chunks(camera.position);
        let viewport = self.viewport();
        let active_layer_count = (0..WORLD_LAYERS)
            .rev()
            .find(|&z| projection.depth(z as f32).is_some())
            .map_or(0, |z| z + 1);
        let globals = Globals {
            viewport: viewport.to_array(),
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

        let origins = gpu_layer_origins(camera, projection, viewport, snap);
        let mut packed = [[0.0f32; 4]; 60];
        for (layer, origin) in origins.iter().enumerate() {
            let slot = &mut packed[layer / 2];
            let component = (layer % 2) * 2;
            slot[component] = origin.x;
            slot[component + 1] = origin.y;
        }
        self.queue
            .write_buffer(&self.layer_origins_buffer, 0, bytemuck::bytes_of(&packed));

        update_text_texture(&self.queue, &self.text_texture, fps);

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

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque layers"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            for chunk in self.chunks.values() {
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.draw(0..6, 0..active_layer_count);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transparent layers"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            for chunk in self.chunks.values() {
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.draw(0..6, 0..active_layer_count);
            }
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
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
    }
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

/// Creates one chunk's texture, bounds and offset uniforms, and bind group.
fn create_chunk(
    shared: &ChunkShared<'_>,
    chunk: ChunkPos,
    generator: ChunkGenerator,
) -> ChunkRender {
    let layer_view = create_chunk_texture(shared.device, shared.queue, chunk, generator);

    let layer_bounds = create_chunk_bounds(chunk, generator);
    let layer_bounds_buffer = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk layer bounds"),
        size: std::mem::size_of_val(&layer_bounds) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    shared
        .queue
        .write_buffer(&layer_bounds_buffer, 0, bytemuck::bytes_of(&layer_bounds));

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

/// Creates one chunk's layer texture array (R8Uint material ids) and fills it
/// from the generator one layer at a time. Only a single-layer scratch buffer
/// exists on the CPU, and it is dropped before this function returns.
fn create_chunk_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    chunk: ChunkPos,
    generator: ChunkGenerator,
) -> wgpu::TextureView {
    let extent = wgpu::Extent3d {
        width: CHUNK_SIZE,
        height: CHUNK_SIZE,
        depth_or_array_layers: WORLD_LAYERS,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel chunk layers"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut scratch = vec![0u8; (CHUNK_SIZE * CHUNK_SIZE) as usize];
    for z in 0..WORLD_LAYERS {
        for y in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                scratch[(y * CHUNK_SIZE + x) as usize] = generator(chunk, x, y, z).id();
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z },
                aspect: wgpu::TextureAspect::All,
            },
            &scratch,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(CHUNK_SIZE),
                rows_per_image: Some(CHUNK_SIZE),
            },
            wgpu::Extent3d {
                width: CHUNK_SIZE,
                height: CHUNK_SIZE,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// Per-layer bounding box of a chunk's non-Air region, in chunk-local voxels.
fn create_chunk_bounds(
    chunk: ChunkPos,
    generator: ChunkGenerator,
) -> [[u32; 4]; WORLD_LAYERS as usize] {
    let mut bounds = [[0u32; 4]; WORLD_LAYERS as usize];
    for z in 0..WORLD_LAYERS {
        let mut min_x = CHUNK_SIZE;
        let mut min_y = CHUNK_SIZE;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for y in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                if generator(chunk, x, y, z) != world::Material::Air {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                }
            }
        }
        if max_x > min_x && max_y > min_y {
            bounds[z as usize] = [min_x, min_y, max_x - min_x, max_y - min_y];
        }
    }
    bounds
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
