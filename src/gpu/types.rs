use bytemuck::{Pod, Zeroable};

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const FILL_WORKGROUP_SIZE: u32 = 8;
pub const SCENE_RESOLUTION_SCALE: f32 = 0.5;
pub const INITIAL_OBJECT_CAPACITY: usize = 16;
pub const INITIAL_CURVE_VOXEL_CAPACITY: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Globals {
    pub viewport: [f32; 2],
    pub zoom: f32,
    pub focal: f32,
    pub camera_height: f32,
    pub near: f32,
    pub far: f32,
    pub layer_count: u32,
    pub layer_height: f32,
    pub fps: u32,
    pub _padding: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ChunkUniform {
    pub offset: [f32; 2],
    pub _padding: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ObjectInstanceGpu {
    pub origin: [f32; 2],
    pub base_layer: u32,
    pub _padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ObjectTypeUniform {
    pub object_start: u32,
    pub layer_count: u32,
    pub size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CurveVoxelGpu {
    pub x: i32,
    pub y: i32,
    pub layer: u32,
    pub material: u32,
}

pub struct ObjectTypeGpu {
    pub bind_group: wgpu::BindGroup,
    pub uniform: wgpu::Buffer,
}

pub struct ChunkRender {
    pub bind_group: wgpu::BindGroup,
}

pub struct ChunkShared<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub bind_layout: &'a wgpu::BindGroupLayout,
    pub compute_bind_layout: &'a wgpu::BindGroupLayout,
    pub compute_pipeline: &'a wgpu::ComputePipeline,
    pub globals_buffer: &'a wgpu::Buffer,
    pub palette_buffer: &'a wgpu::Buffer,
    pub layer_origins_buffer: &'a wgpu::Buffer,
    pub material_texture_view: &'a wgpu::TextureView,
}
