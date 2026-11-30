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
    /// Non-zero enables the normal overlay instead of lit albedo.
    pub show_normals: u32,
    /// Keeps `sun_direction` on its `vec3` (16-byte) uniform alignment.
    pub _pad0: f32,
    /// Unit world-space direction toward the sun.
    pub sun_direction: [f32; 3],
    pub _pad1: f32,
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
    pub normal: [f32; 3],
    pub _padding: f32,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_layouts_match_their_wgsl_structs() {
        // `sun_direction` is a WGSL `vec3<f32>`, which requires 16-byte
        // alignment. The explicit padding keeps the Rust and WGSL layouts equal.
        assert_eq!(std::mem::size_of::<Globals>(), 64);
        assert_eq!(std::mem::offset_of!(Globals, show_normals), 40);
        assert_eq!(std::mem::offset_of!(Globals, sun_direction), 48);

        assert_eq!(std::mem::size_of::<CurveVoxelGpu>(), 32);
        assert_eq!(std::mem::offset_of!(CurveVoxelGpu, normal), 16);
    }
}
