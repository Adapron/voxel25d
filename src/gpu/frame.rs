//! Device/surface ownership and per-window frame resources.

use std::sync::Arc;

use glam::Vec2;
use winit::window::Window;

use voxel25d::projection::LAYER_ORIGIN_SLOTS;
use voxel25d::textures;
use voxel25d::world;

use super::pipelines::{BindLayouts, Pipelines, Shaders};
use super::resources;
use super::types::{Globals, GrassParams, SCENE_RESOLUTION_SCALE};
use voxel25d::grass::GrassConfig;

/// Device, surface, compiled shaders and pipelines. Everything here is created
/// once per window and outlives a resize.
pub(super) struct Gpu {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    pub present_mode_name: &'static str,
    pub shaders: Shaders,
    pub layouts: BindLayouts,
    pub pipelines: Pipelines,
    pub grass_config: GrassConfig,
}

impl Gpu {
    pub async fn new(
        window: Arc<Window>,
        vsync: bool,
        grass_config: GrassConfig,
    ) -> Result<Self, String> {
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
        // `--vsync` locks presentation to the vertical blank (Fifo). Otherwise
        // prefer Mailbox/Immediate so profiling measures uncapped frame times.
        // Fifo is supported on every platform.
        let (present_mode, present_mode_name) = if vsync {
            (wgpu::PresentMode::Fifo, "Fifo")
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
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

        let shaders = Shaders::new(&device);
        let layouts = BindLayouts::new(&device);
        let pipelines = Pipelines::new(&device, format, &layouts, &shaders);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            present_mode_name,
            shaders,
            layouts,
            pipelines,
            grass_config: grass_config.sanitised(),
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return; // minimised
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    pub fn viewport(&self) -> Vec2 {
        Vec2::new(self.config.width as f32, self.config.height as f32)
    }
}

/// Window-sized render targets and the per-frame uniform buffers shared by every
/// pass. Rebuilt on resize; the device and pipelines are untouched.
pub(super) struct Frame {
    pub scene_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub globals_buffer: wgpu::Buffer,
    pub grass_params_buffer: wgpu::Buffer,
    pub layer_origins_buffer: wgpu::Buffer,
    pub palette_buffer: wgpu::Buffer,
    // Owns the texture that `material_texture_view` views.
    _material_texture: wgpu::Texture,
    pub material_texture_view: wgpu::TextureView,
    pub blit_bind_group: wgpu::BindGroup,
}

impl Frame {
    pub fn new(gpu: &Gpu) -> Result<Self, String> {
        let device = &gpu.device;
        let queue = &gpu.queue;

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grass_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grass params"),
            size: std::mem::size_of::<GrassParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &grass_params_buffer,
            0,
            bytemuck::bytes_of(&GrassParams::default()),
        );
        let palette = world::palette();
        let palette_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette"),
            size: std::mem::size_of_val(&palette) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&palette_buffer, 0, bytemuck::bytes_of(&palette));

        let material_textures = textures::load_bundled()?;
        let material_texture = resources::material_texture(device, queue, &material_textures);
        let material_texture_view = material_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

        let layer_origins_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layer origins"),
            size: (LAYER_ORIGIN_SLOTS * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (scene_width, scene_height) = scene_extent(gpu.config.width, gpu.config.height);
        let scene_view = scene_view(device, gpu.config.format, scene_width, scene_height);
        let blit_bind_group = blit_bind_group(device, &gpu.pipelines.blit_layout, &scene_view);
        let depth_view = resources::depth_view(device, scene_width, scene_height);

        Ok(Self {
            scene_view,
            depth_view,
            globals_buffer,
            grass_params_buffer,
            layer_origins_buffer,
            palette_buffer,
            _material_texture: material_texture,
            material_texture_view,
            blit_bind_group,
        })
    }

    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        let (scene_width, scene_height) = scene_extent(width, height);
        self.scene_view = scene_view(&gpu.device, gpu.config.format, scene_width, scene_height);
        self.blit_bind_group =
            blit_bind_group(&gpu.device, &gpu.pipelines.blit_layout, &self.scene_view);
        self.depth_view = resources::depth_view(&gpu.device, scene_width, scene_height);
    }
}

fn scene_extent(width: u32, height: u32) -> (u32, u32) {
    let scene_width = ((width as f32 * SCENE_RESOLUTION_SCALE).round() as u32).max(1);
    let scene_height = ((height as f32 * SCENE_RESOLUTION_SCALE).round() as u32).max(1);
    (scene_width, scene_height)
}

fn scene_view(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("half-resolution scene"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn blit_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("nearest scene sampler"),
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("blit bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    })
}
