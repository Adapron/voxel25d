use bytemuck::{Pod, Zeroable};

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const FILL_WORKGROUP_SIZE: u32 = 8;
pub const SCENE_RESOLUTION_SCALE: f32 = 0.5;
pub const INITIAL_OBJECT_CAPACITY: usize = 16;
pub const INITIAL_CURVE_VOXEL_CAPACITY: usize = 1024;

/// SSAO sampling radius in world voxels.
pub const SSAO_RADIUS: f32 = 2.5;
/// Multiplier applied to the raw occlusion fraction.
pub const SSAO_STRENGTH: f32 = 2.0;
/// View-depth offset below which an occluder is ignored (self-occlusion).
pub const SSAO_BIAS: f32 = 0.08;
/// Gaussian taps on each side of the centre pixel in the AO blur.
pub const SSAO_BLUR_RADIUS: u32 = 4;
/// View-depth difference at which a blur tap's weight falls to zero.
pub const SSAO_BLUR_DEPTH_THRESHOLD: f32 = 0.2;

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

/// Parameters for the SSAO composite pass. Mirrors `SsaoParams` in
/// `src/shaders/ssao.wgsl` (64 bytes, all fields 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SsaoUniform {
    pub viewport: [f32; 2],
    pub near: f32,
    pub far: f32,
    pub zoom: f32,
    pub focal: f32,
    pub camera_height: f32,
    pub layer_height: f32,
    pub camera_xy: [f32; 2],
    pub top_depth: f32,
    pub shear_px_per_depth: f32,
    pub radius: f32,
    pub strength: f32,
    pub bias: f32,
    pub _padding: f32,
}

/// Parameters for one axis of the separable AO blur. Mirrors `BlurParams` in
/// `src/shaders/ssao_blur.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SsaoBlurUniform {
    pub texel_step: [f32; 2],
    pub radius: f32,
    pub depth_threshold: f32,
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
    fn ssao_uniform_layout_matches_wgsl() {
        // `SsaoParams` in src/shaders/ssao.wgsl packs to the same 64 bytes.
        assert_eq!(std::mem::size_of::<SsaoUniform>(), 64);
        assert_eq!(std::mem::align_of::<SsaoUniform>(), 4);
        // `BlurParams` in src/shaders/ssao_blur.wgsl packs to 16 bytes.
        assert_eq!(std::mem::size_of::<SsaoBlurUniform>(), 16);
        assert_eq!(std::mem::align_of::<SsaoBlurUniform>(), 4);
    }
}
