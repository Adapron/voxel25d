use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat};

use voxel25d::grass::GrassConfig;
use voxel25d::objects::ObjectType;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const FILL_WORKGROUP_SIZE: u32 = 8;
pub const SCENE_RESOLUTION_SCALE: f32 = 0.5;
pub const INITIAL_INSTANCE_CAPACITY: usize = 16;
pub const INITIAL_CURVE_VOXEL_CAPACITY: usize = 1024;
/// Worst-case number of grass bunches one chunk can hold. Slot grids are
/// `ceil(CHUNK_SIZE / patch_size)` per axis; the smallest allowed patch size is
/// 2, so the maximum is 16 x 16 = 256. Each bunch contributes two instances
/// (one per grass group) to a shared per-chunk instance buffer.
pub const GRASS_MAX_BUNCHES_PER_CHUNK: u32 = 256;
/// Number of grass instances per template region in the shared per-chunk
/// buffer. Mirrors `GRASS_MAX_BUNCHES_PER_CHUNK` in the grass scatter shader.
pub const GRASS_INSTANCE_CAPACITY: u32 = GRASS_MAX_BUNCHES_PER_CHUNK;
/// Hard cap on the GPU curve voxel buffer. The CPU only derives a conservative
/// budget from control points; a pathological curve larger than this is
/// truncated rather than allowed to allocate without bound.
pub const MAX_CURVE_VOXELS: usize = 1 << 21;
/// Invocations per workgroup in the curve rasteriser. Mirrors
/// `@workgroup_size(64)` in `curves_raster.wgsl`.
pub const CURVE_RASTER_WORKGROUP_SIZE: u32 = 64;

/// Shadow source selectors stored in `VolumeUniform::local_shadow`. Chunks use
/// the shared world-space mask; objects use their own template-space volume,
/// unless shadow reception is disabled and every voxel is lit.
pub const SHADOW_SOURCE_WORLD: u32 = 0;
pub const SHADOW_SOURCE_LOCAL: u32 = 1;
pub const SHADOW_SOURCE_NONE: u32 = 2;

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

/// Maps a world voxel coordinate to a bit in the per-voxel shadow mask. Mirrors
/// `ShadowParams` in `opaque.wgsl`, `curves.wgsl` and `shadows.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ShadowParams {
    /// World coordinate of the grid's minimum corner.
    pub origin: [i32; 2],
    /// Grid extent in columns.
    pub size: [u32; 2],
    /// Unit world-space direction toward the sun. The shadow compute pass traces
    /// with it; the render passes shade with `Globals::sun_direction`.
    pub sun_direction: [f32; 3],
    /// Keeps the struct a multiple of the `vec3` 16-byte alignment.
    pub _padding: f32,
}

/// Selects the contiguous range of linear column indices one batched shadow
/// dispatch owns. Mirrors `ShadowBatch` in `shadows.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ShadowBatch {
    /// First linear column index in this batch.
    pub start: u32,
    /// Number of columns in this batch.
    pub count: u32,
    /// Keeps the struct at the 16-byte uniform alignment WGSL expects.
    pub _padding: [u32; 2],
}

/// One drawn instance of a voxel volume: a terrain chunk (a single instance
/// snapped to its world offset) or a placed object (`origin` + `base_layer`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VoxelInstanceGpu {
    /// World-space minimum corner (x, y) of the volume's footprint.
    pub origin: [f32; 2],
    /// World layer occupied by local layer 0.
    pub base_layer: u32,
    pub _padding: u32,
}

/// Per-volume uniform: where the volume's instances start in the shared
/// instance array, how many local layers each instance has, its local footprint
/// size, and the transform that maps a destination voxel into the volume's
/// texture space. Chunks and rotated objects are both volumes.
///
/// Albedo is sampled through this transform, so a rigid object keeps its
/// texture glued to its body instead of sampling the world position. A terrain
/// chunk is the identity transform plus a world offset, which reproduces the old
/// world-space lookup exactly.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VolumeUniform {
    /// Index of this volume's first instance in the shared instance array.
    pub instance_start: u32,
    /// Local layers per instance.
    pub layer_count: u32,
    /// Local footprint size `(x, y)`, for texture bounds checks.
    pub size: [u32; 2],
    /// Rows of the inverse rotation applied to a destination voxel centre
    /// (relative to the destination cube centre). Identity for chunks.
    pub inverse: [[f32; 4]; 3],
    /// Half the source extent, re-centring the rotated coordinate in template
    /// space.
    pub source_half: [f32; 4],
    /// Half the destination extent, subtracted from the destination voxel
    /// centre.
    pub dest_half: [f32; 4],
    /// World voxel offset added to the sampled coordinate. Chunks use their
    /// world offset; objects use zero because template space is already local.
    pub texture_origin: [f32; 4],
    /// Shadow source selector: [`SHADOW_SOURCE_WORLD`] for a terrain chunk's
    /// shared world-space mask, [`SHADOW_SOURCE_LOCAL`] for an object's own
    /// template-space shadow volume, or [`SHADOW_SOURCE_NONE`] when the object
    /// does not receive shadows and every voxel is lit.
    pub local_shadow: u32,
    /// Keeps the struct a multiple of the `vec4` 16-byte alignment.
    pub _shadow_padding: [u32; 3],
}

/// Inputs of the rotation compute pass. Mirrors `RotateParams` in
/// `rotate.wgsl`. The rows of both rotations are stored explicitly so the
/// shader needs no matrix-convention assumption.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RotateParams {
    /// Rows of the inverse rotation, applied to destination voxel centres.
    pub inverse: [[f32; 4]; 3],
    /// Rows of the forward rotation, applied to surface normals.
    pub forward: [[f32; 4]; 3],
    /// Original template extent `(width, height, layers, 0)`.
    pub source_size: [f32; 4],
    /// Destination cube extent `(side, side, side, 0)`.
    pub dest_size: [f32; 4],
}

impl RotateParams {
    /// Builds the parameters that resample a `source`-sized template into a
    /// `dest`-sided cube with `rotation` applied.
    pub fn new(rotation: Quat, source: [u32; 3], dest: u32) -> Self {
        let matrix = Mat3::from_quat(rotation);
        let [width, height, layers] = source;
        Self {
            inverse: matrix_rows(matrix.transpose()),
            forward: matrix_rows(matrix),
            source_size: [width as f32, height as f32, layers as f32, 0.0],
            dest_size: [dest as f32, dest as f32, dest as f32, 0.0],
        }
    }
}

/// Rows of a matrix as `vec4`s, matching the shader's `array<vec4<f32>, 3>`.
fn matrix_rows(matrix: Mat3) -> [[f32; 4]; 3] {
    [
        [matrix.x_axis.x, matrix.y_axis.x, matrix.z_axis.x, 0.0],
        [matrix.x_axis.y, matrix.y_axis.y, matrix.z_axis.y, 0.0],
        [matrix.x_axis.z, matrix.y_axis.z, matrix.z_axis.z, 0.0],
    ]
}

impl VolumeUniform {
    /// A world-space volume (terrain chunk): the texture transform is the
    /// identity, so `source_half` and `dest_half` cancel and the sampled
    /// coordinate is the local voxel plus the chunk's world offset.
    pub fn world_space(size: [u32; 2], layer_count: u32, offset: [f32; 2]) -> Self {
        let half = [
            size[0] as f32 * 0.5,
            size[1] as f32 * 0.5,
            layer_count as f32 * 0.5,
            0.0,
        ];
        Self {
            instance_start: 0,
            layer_count,
            size,
            inverse: matrix_rows(Mat3::IDENTITY),
            source_half: half,
            dest_half: half,
            texture_origin: [offset[0], offset[1], 0.0, 0.0],
            local_shadow: SHADOW_SOURCE_WORLD,
            _shadow_padding: [0; 3],
        }
    }

    /// A local-space volume (rotated object): albedo is sampled in the object's
    /// own template space. The rotation is filled in per frame with
    /// [`Self::set_rotation`].
    pub fn object_space(extent: u32, source: [u32; 3]) -> Self {
        let half = extent as f32 * 0.5;
        Self {
            instance_start: 0,
            layer_count: extent,
            size: [extent, extent],
            inverse: matrix_rows(Mat3::IDENTITY),
            source_half: [
                source[0] as f32 * 0.5,
                source[1] as f32 * 0.5,
                source[2] as f32 * 0.5,
                0.0,
            ],
            dest_half: [half, half, half, 0.0],
            texture_origin: [0.0; 4],
            local_shadow: SHADOW_SOURCE_LOCAL,
            _shadow_padding: [0; 3],
        }
    }

    /// Updates the texture-space transform for this frame's object rotation.
    /// `params` already holds the inverse rotation, template extent and
    /// destination extent used by the rotation compute pass, so the draw pass
    /// maps a destination voxel to exactly the source voxel the rotate pass read.
    pub fn set_rotation(&mut self, params: &RotateParams) {
        self.inverse = params.inverse;
        self.source_half = [
            params.source_size[0] * 0.5,
            params.source_size[1] * 0.5,
            params.source_size[2] * 0.5,
            0.0,
        ];
        self.dest_half = [
            params.dest_size[0] * 0.5,
            params.dest_size[1] * 0.5,
            params.dest_size[2] * 0.5,
            0.0,
        ];
    }

    /// World-space offset of a chunk volume, used when it is regenerated at a
    /// new position.
    pub fn set_world_origin(&mut self, offset: [f32; 2]) {
        self.texture_origin = [offset[0], offset[1], 0.0, 0.0];
    }
}

/// One control point handed to the GPU curve rasteriser. Mirrors `CurvePoint`
/// in src/shaders/curves_raster.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CurvePointGpu {
    pub position: [f32; 3],
    /// Disc radius in voxels.
    pub width: f32,
    pub material: u32,
    pub _padding: [u32; 3],
}

/// Per-node slice of the flattened control-point and sample lists. Mirrors
/// `CurveNode` in src/shaders/curves_raster.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct CurveNodeGpu {
    pub point_start: u32,
    pub point_count: u32,
    pub sample_start: u32,
    pub sample_count: u32,
}

/// Uniform selecting the rasteriser's sample range and output capacity. Mirrors
/// `RasterParams` in src/shaders/curves_raster.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct CurveRasterParams {
    /// Total spline samples across every node; one invocation each.
    pub total_samples: u32,
    pub node_count: u32,
    /// Voxel buffer capacity, so the append counter cannot write out of bounds.
    pub capacity: u32,
    /// `key_capacity - 1`, the dedup table's linear-probe mask.
    pub key_mask: u32,
}

/// One GPU-generated curve voxel: whole world voxel coordinates, its layer, a
/// material id, its generated normal, its local albedo coordinate and the
/// current hard-shadow bit. Mirrors `CurveVoxel` in curves.wgsl, shadows.wgsl
/// and curves_raster.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CurveVoxelGpu {
    pub x: i32,
    pub y: i32,
    pub layer: u32,
    pub material: u32,
    pub normal: [f32; 3],
    pub _padding: f32,
    /// Albedo coordinate in the curve's local (control-point-relative) space.
    pub texture: [i32; 3],
    /// Non-zero when the voxel currently sees the sun.
    pub lit: u32,
}

/// Per-frame grass animation parameters. Mirrors `GrassParams` in
/// `grass.wgsl`; kept separate from `Globals` so the existing pass layouts stay
/// byte-identical.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GrassParams {
    pub time: f32,
    pub wind_strength: f32,
    pub wind_frequency: f32,
    pub wind_speed: f32,
    pub wind_direction: [f32; 2],
    pub player_position: [f32; 2],
    pub player_velocity: [f32; 2],
    pub player_radius: f32,
    pub player_strength: f32,
    /// Rounds the uniform up to 64 bytes.
    pub _padding: [f32; 4],
}

impl Default for GrassParams {
    fn default() -> Self {
        Self {
            time: 0.0,
            wind_strength: 0.0,
            wind_frequency: 0.3,
            wind_speed: 1.4,
            wind_direction: [0.8, 0.6],
            player_position: [0.0; 2],
            player_velocity: [0.0; 2],
            player_radius: 3.5,
            player_strength: 0.0,
            _padding: [0.0; 4],
        }
    }
}

/// Per-chunk inputs of the grass scatter pass. Mirrors `GrassScatterParams` in
/// `grass_scatter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GrassScatterParams {
    /// World-space minimum corner of the chunk.
    pub chunk_offset: [f32; 2],
    pub patch_size: f32,
    pub density: f32,
    pub seed: u32,
    pub capacity: u32,
    /// Patch slots per axis for this chunk.
    pub slots: u32,
    pub _padding: u32,
}

/// Group 1 uniform for one baked grass template volume. Mirrors
/// `GrassVolumeInfo` in `grass.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GrassVolumeUniform {
    pub layer_count: u32,
    /// Index of this template in the shared per-chunk instance buffer.
    pub template_index: u32,
    /// Instances per template region.
    pub capacity: u32,
    pub _padding: u32,
    pub size: [u32; 2],
    pub patch_size: f32,
    pub _padding2: f32,
}

/// Placement and scale for the frame-time graph overlay. Mirrors `GraphParams`
/// in `graph.wgsl`; the panel is positioned from the real viewport rather than
/// a hardcoded window size. The graph only draws geometry now; its labels are
/// emitted through the shared text renderer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GraphParams {
    pub viewport: [f32; 2],
    pub panel_origin: [f32; 2],
    pub panel_size: [f32; 2],
    pub count: u32,
    pub scale_us: f32,
    pub reference_us: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

/// Placement and colours shared by the debug panel background and the text
/// pass. Mirrors `TextParams` in `text.wgsl`; placement and clipping use the
/// real viewport, never a fixed resolution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TextParams {
    pub viewport: [f32; 2],
    pub panel_origin: [f32; 2],
    pub panel_size: [f32; 2],
    pub _pad0: [f32; 2],
    pub panel_color: [f32; 4],
}

/// One textured glyph quad. Mirrors `GlyphInstance` in `text.wgsl`. `clip` is
/// `(x0, y0, x1, y1)` in pixels; a glyph is discarded outside it so text from
/// one panel cannot spill into another.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GlyphInstance {
    /// Top-left corner in screen pixels.
    pub pos: [f32; 2],
    /// Quad size in pixels.
    pub size: [f32; 2],
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub color: [f32; 4],
    pub clip: [f32; 4],
}

/// One frame's stacked-bar values for the graph storage buffer. Mirrors
/// `GraphSample` in `graph.wgsl`; `shadow_gpu_us` is negative when unmeasured.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GraphSampleGpu {
    pub sync_us: f32,
    pub upload_us: f32,
    pub surface_us: f32,
    pub encode_us: f32,
    pub submit_us: f32,
    pub present_us: f32,
    pub shadow_cpu_us: f32,
    pub other_render_us: f32,
    pub outside_render_us: f32,
    pub total_us: f32,
    /// Negative when `--shadow-sync` did not measure it; not stacked into bars.
    pub shadow_gpu_us: f32,
    /// `1.0` when `render_us > dt_us`, so the graph can mark the overflow.
    pub render_over_dt: f32,
}

/// GPU resources for one voxel volume: the material and normal layer textures,
/// the per-layer bounds table and the uniform that locates its instances. Group
/// 1 is bound from here. A terrain chunk owns its textures (generated on the
/// GPU); a rotated object volume owns its textures (generated by the rotation
/// pass) and has exactly one instance.
pub struct VolumeGpu {
    pub bind_group: wgpu::BindGroup,
    /// Group 2 of the shadow object scatter pass (object volumes only).
    pub shadow_bind_group: Option<wgpu::BindGroup>,
    pub uniform: wgpu::Buffer,
    /// Mirrors the uploaded uniform so a start change can be written lazily.
    pub info: VolumeUniform,
    /// Instances drawn for this volume (1 for a chunk, placed count for a type).
    pub instances: u32,
    /// `Some` for terrain chunks only: the buffers and compute bind group a
    /// pooled chunk needs to be regenerated in place at a new position.
    pub chunk: Option<ChunkVolumeGpu>,
}

/// Per-chunk GPU state that survives a chunk leaving and re-entering the loaded
/// ring. Keeping it lets the scene regenerate a chunk volume in place instead
/// of allocating (and later destroying) two half-megabyte textures, three
/// buffers and a bind group every time the camera crosses a chunk border.
pub struct ChunkVolumeGpu {
    /// World-space offset uniform read by the generation pass.
    pub offset: wgpu::Buffer,
    /// Per-layer bounds storage; reset to the empty bounds before each fill.
    pub bounds: wgpu::Buffer,
    /// Group 0 bind group for the chunk fill compute entry point.
    pub fill_bind_group: wgpu::BindGroup,
    /// The chunk's per-column surface layer + grassable flag.
    pub(super) _surface: wgpu::Texture,
    /// Per-chunk grass instances and the compute/draw resources that use them.
    pub grass: GrassChunkGpu,
}

/// One baked grass template volume and the group 1 bind group the grass draw
/// pass uses. Templates are immutable after startup; instances place them.
pub struct GrassTemplateGpu {
    pub bind_group: wgpu::BindGroup,
    // Own the resources the bind group views/borrows.
    pub(super) _layers: wgpu::Texture,
    pub(super) _normals: wgpu::TextureView,
    pub(super) _mask: wgpu::Texture,
    pub(super) _bounds: wgpu::Buffer,
    pub(super) _uniform: wgpu::Buffer,
}

/// Per-chunk grass state. Instances live in one buffer split into
/// `GRASS_TEMPLATES` fixed-capacity regions; the scatter pass appends to a
/// region per template and writes indirect draw arguments for each region.
pub struct GrassChunkGpu {
    pub counters: wgpu::Buffer,
    pub indirect: wgpu::Buffer,
    pub params: wgpu::Buffer,
    pub scatter_bind_group: wgpu::BindGroup,
    /// Group 2 bind group the grass pipeline uses to read this chunk's
    /// instance regions.
    pub instance_bind_group: wgpu::BindGroup,
}

/// Inputs of the object shadow harvest pass. Mirrors `HarvestParams` in
/// `shadows_harvest.wgsl`.
///
/// The harvest reconstructs the pose the completed mask was built with, so a
/// mask that finishes after the object has moved or turned is still harvested
/// into the correct template texels instead of being sampled at the object's
/// new world position.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HarvestParams {
    /// Template -> rotated cube mapping the mask's casters were scattered with.
    pub rotate: RotateParams,
    /// World-space minimum corner `(x, y)` of the rotated cube then.
    pub origin: [f32; 2],
    /// World layer of local layer 0 then.
    pub base_layer: u32,
    /// Keeps the struct a multiple of the `vec4` 16-byte alignment.
    pub _padding: u32,
}

/// One object type's original template on the GPU: the immutable source the
/// rotation compute pass resamples from. Group 0 of that pass is built from it.
pub struct ObjectSourceGpu {
    pub bind_group: wgpu::BindGroup,
    /// Template extent `[width, height, layers]`.
    pub size: [u32; 3],
    /// The immutable material volume, also read by the harvest pass.
    pub layers_view: wgpu::TextureView,
}

/// One placed object's GPU volume: the per-frame rotated cube generated from its
/// type's original template.
///
/// `draw` holds the usual group 1 (layers/uniform/bounds/normals) and group 2
/// (shadow scatter) bind groups, so the existing opaque and shadow passes treat
/// it exactly like any other volume with one instance. The rotation compute pass
/// writes the same textures through `rotate_bind_group`.
pub struct ObjectVolumeGpu {
    pub kind: ObjectType,
    pub draw: VolumeGpu,
    /// Bounds buffer shared by the rotation compute pass (atomics) and the draw
    /// pass. Reset to [`Self::empty_bounds`] before every dispatch.
    pub bounds: wgpu::Buffer,
    /// Per-frame reset value: every destination layer empty.
    pub empty_bounds: Vec<[u32; 4]>,
    /// Inputs of the rotation compute pass.
    pub rotate_uniform: wgpu::Buffer,
    /// Group 1 of the rotation compute pass: params and destination textures.
    pub rotate_bind_group: wgpu::BindGroup,
    /// Pose the in-flight shadow mask was built with: captured when a rebuild
    /// starts (matching a copied caster section) or refreshed right before a
    /// full rebuild scatters. The harvest pass uses it to find the world cell of
    /// each template voxel even if the object has moved since.
    pub harvest_uniform: wgpu::Buffer,
    /// Group 1 of the harvest pass: source template, harvest pose and local
    /// shadow volume.
    pub harvest_bind_group: wgpu::BindGroup,
}

impl ObjectVolumeGpu {
    /// Side of the rotated cube, i.e. its layer count and footprint.
    pub fn extent(&self) -> u32 {
        self.draw.info.layer_count
    }
}

impl VolumeGpu {
    /// Quads drawn for this volume: one per instance and local layer.
    pub fn quad_instances(&self) -> u32 {
        self.instances * self.info.layer_count
    }
}

pub struct VolumeShared<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    /// Group 1 layout: layers, uniform, bounds, normals and local shadow.
    pub volume_layout: &'a wgpu::BindGroupLayout,
    pub compute_bind_layout: &'a wgpu::BindGroupLayout,
    pub compute_pipeline: &'a wgpu::ComputePipeline,
    /// All-lit texture bound as a chunk's local shadow slot; chunks never sample
    /// it because their `VolumeUniform::local_shadow` is zero.
    pub shadow_placeholder: &'a wgpu::TextureView,
    /// Group 0 layout and pipelines for the per-chunk grass scatter.
    pub grass_scatter_layout: &'a wgpu::BindGroupLayout,
    pub grass_instances_layout: &'a wgpu::BindGroupLayout,
    pub grass_scatter_pipeline: &'a wgpu::ComputePipeline,
    pub grass_indirect_pipeline: &'a wgpu::ComputePipeline,
    pub grass_config: GrassConfig,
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

        assert_eq!(std::mem::size_of::<CurveVoxelGpu>(), 48);
        assert_eq!(std::mem::offset_of!(CurveVoxelGpu, normal), 16);
        assert_eq!(std::mem::offset_of!(CurveVoxelGpu, texture), 32);
        assert_eq!(std::mem::offset_of!(CurveVoxelGpu, lit), 44);

        // Rasteriser input layouts are tightly packed and aligned.
        assert_eq!(std::mem::size_of::<CurvePointGpu>(), 32);
        assert_eq!(std::mem::offset_of!(CurvePointGpu, width), 12);
        assert_eq!(std::mem::offset_of!(CurvePointGpu, material), 16);
        assert_eq!(std::mem::size_of::<CurveNodeGpu>(), 16);
        assert_eq!(std::mem::size_of::<CurveRasterParams>(), 16);

        // Shared by chunks and objects; the WGSL `VoxelInstance`/`VolumeInfo`
        // structs must match these layouts.
        assert_eq!(std::mem::size_of::<VoxelInstanceGpu>(), 16);
        assert_eq!(std::mem::offset_of!(VoxelInstanceGpu, base_layer), 8);
        assert_eq!(std::mem::size_of::<VolumeUniform>(), 128);
        assert_eq!(std::mem::offset_of!(VolumeUniform, size), 8);
        assert_eq!(std::mem::offset_of!(VolumeUniform, inverse), 16);
        assert_eq!(std::mem::offset_of!(VolumeUniform, source_half), 64);
        assert_eq!(std::mem::offset_of!(VolumeUniform, dest_half), 80);
        assert_eq!(std::mem::offset_of!(VolumeUniform, texture_origin), 96);
        assert_eq!(std::mem::offset_of!(VolumeUniform, local_shadow), 112);

        // The WGSL `ShadowParams` struct must match this layout exactly.
        assert_eq!(std::mem::size_of::<ShadowParams>(), 32);
        assert_eq!(std::mem::offset_of!(ShadowParams, size), 8);
        assert_eq!(std::mem::offset_of!(ShadowParams, sun_direction), 16);

        // Uniform buffers need 16-byte alignment; the WGSL struct matches.
        assert_eq!(std::mem::size_of::<ShadowBatch>(), 16);
        assert_eq!(std::mem::offset_of!(ShadowBatch, count), 4);

        // `graph.wgsl` mirrors these exactly. The params struct is padded to a
        // 16-byte multiple so the uniform binding size has no hidden tail.
        assert_eq!(std::mem::size_of::<GraphParams>(), 48);
        assert_eq!(std::mem::offset_of!(GraphParams, count), 24);
        assert_eq!(std::mem::offset_of!(GraphParams, scale_us), 28);
        assert_eq!(std::mem::offset_of!(GraphParams, reference_us), 32);

        // `text.wgsl` mirrors these exactly. The glyph stride is what the
        // vertex shader indexes by `instance_index`.
        assert_eq!(std::mem::size_of::<TextParams>(), 48);
        assert_eq!(std::mem::offset_of!(TextParams, panel_color), 32);
        assert_eq!(std::mem::size_of::<GlyphInstance>(), 64);
        assert_eq!(std::mem::offset_of!(GlyphInstance, color), 32);
        assert_eq!(std::mem::offset_of!(GlyphInstance, clip), 48);

        assert_eq!(std::mem::size_of::<GraphSampleGpu>(), 48);
        assert_eq!(std::mem::offset_of!(GraphSampleGpu, encode_us), 12);
        assert_eq!(std::mem::offset_of!(GraphSampleGpu, total_us), 36);
        assert_eq!(std::mem::offset_of!(GraphSampleGpu, shadow_gpu_us), 40);
        assert_eq!(std::mem::offset_of!(GraphSampleGpu, render_over_dt), 44);

        // `rotate.wgsl` mirrors this exactly: two row arrays then two vec4s,
        // all 16-byte aligned.
        assert_eq!(std::mem::size_of::<RotateParams>(), 128);
        assert_eq!(std::mem::offset_of!(RotateParams, forward), 48);
        assert_eq!(std::mem::offset_of!(RotateParams, source_size), 96);
        assert_eq!(std::mem::offset_of!(RotateParams, dest_size), 112);

        // `shadows_harvest.wgsl` mirrors this exactly.
        assert_eq!(std::mem::size_of::<HarvestParams>(), 144);
        assert_eq!(std::mem::offset_of!(HarvestParams, origin), 128);
        assert_eq!(std::mem::offset_of!(HarvestParams, base_layer), 136);
    }

    /// Applies the rows of a rotation matrix to a vector, mirroring the shader's
    /// `transform`.
    fn apply_rows(rows: [[f32; 4]; 3], v: glam::Vec3) -> glam::Vec3 {
        glam::Vec3::new(
            rows[0][0] * v.x + rows[0][1] * v.y + rows[0][2] * v.z,
            rows[1][0] * v.x + rows[1][1] * v.y + rows[1][2] * v.z,
            rows[2][0] * v.x + rows[2][1] * v.y + rows[2][2] * v.z,
        )
    }

    /// Mirrors `template_cell` in `shadows_harvest.wgsl` and the sampling in
    /// `rotate.wgsl`: destination texel -> template voxel.
    fn rotate_template_cell(params: &RotateParams, dest: [i32; 3]) -> [i32; 3] {
        let dest_size = glam::Vec3::new(
            params.dest_size[0],
            params.dest_size[1],
            params.dest_size[2],
        );
        let source_size = glam::Vec3::new(
            params.source_size[0],
            params.source_size[1],
            params.source_size[2],
        );
        let centre = glam::Vec3::new(
            dest[0] as f32 + 0.5,
            dest[1] as f32 + 0.5,
            dest[2] as f32 + 0.5,
        ) - dest_size * 0.5;
        let src = apply_rows(params.inverse, centre) + source_size * 0.5;
        [
            src.x.floor() as i32,
            src.y.floor() as i32,
            src.z.floor() as i32,
        ]
    }

    /// Mirrors `dest_cell` in `shadows_harvest.wgsl`: template voxel -> the
    /// destination texel the rotate pass sampled it from.
    fn harvest_dest_cell(params: &RotateParams, source: [i32; 3]) -> Option<[i32; 3]> {
        let dest_size = glam::Vec3::new(
            params.dest_size[0],
            params.dest_size[1],
            params.dest_size[2],
        );
        let source_size = glam::Vec3::new(
            params.source_size[0],
            params.source_size[1],
            params.source_size[2],
        );
        let centre = glam::Vec3::new(
            source[0] as f32 + 0.5,
            source[1] as f32 + 0.5,
            source[2] as f32 + 0.5,
        ) - source_size * 0.5;
        let dest_centre = apply_rows(params.forward, centre) + dest_size * 0.5;
        let base = [
            (dest_centre.x - 0.5).floor() as i32,
            (dest_centre.y - 0.5).floor() as i32,
            (dest_centre.z - 0.5).floor() as i32,
        ];
        let in_dest = |cell: [i32; 3]| {
            (0..params.dest_size[0] as i32).contains(&cell[0])
                && (0..params.dest_size[1] as i32).contains(&cell[1])
                && (0..params.dest_size[2] as i32).contains(&cell[2])
        };
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let candidate = [base[0] + dx, base[1] + dy, base[2] + dz];
                    if in_dest(candidate) && rotate_template_cell(params, candidate) == source {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }

    #[test]
    fn harvest_mapping_matches_the_rotation_pass() {
        let rotations = [
            Quat::IDENTITY,
            Quat::from_axis_angle(glam::Vec3::X, 0.7),
            Quat::from_axis_angle(glam::Vec3::new(0.3, 0.5, 0.8).normalize(), 1.1),
            Quat::from_euler(glam::EulerRot::XYZ, 0.4, 1.2, -0.6),
        ];
        for kind in ObjectType::all() {
            let [w, h, l] = kind.dimensions();
            let extent = kind.rotation_extent();
            for rotation in rotations {
                let params = RotateParams::new(rotation, [w, h, l], extent);

                // Every template voxel the rotation pass samples must resolve to
                // a destination texel that samples that same voxel back.
                let mut sampled = vec![false; (w * h * l) as usize];
                for z in 0..extent as i32 {
                    for y in 0..extent as i32 {
                        for x in 0..extent as i32 {
                            let cell = rotate_template_cell(&params, [x, y, z]);
                            if (0..w as i32).contains(&cell[0])
                                && (0..h as i32).contains(&cell[1])
                                && (0..l as i32).contains(&cell[2])
                            {
                                let index = ((cell[2] as u32 * h + cell[1] as u32) * w
                                    + cell[0] as u32)
                                    as usize;
                                sampled[index] = true;
                            }
                        }
                    }
                }
                for z in 0..l as i32 {
                    for y in 0..h as i32 {
                        for x in 0..w as i32 {
                            let index = ((z as u32 * h + y as u32) * w + x as u32) as usize;
                            if !sampled[index] {
                                continue;
                            }
                            let source = [x, y, z];
                            let dest = harvest_dest_cell(&params, source).unwrap_or_else(|| {
                                panic!("{}: no destination for {source:?}", kind.name())
                            });
                            assert_eq!(
                                rotate_template_cell(&params, dest),
                                source,
                                "{}: harvest dest {dest:?} does not sample {source:?}",
                                kind.name()
                            );
                        }
                    }
                }

                // Identity is the regression case: the old forward-round mapping
                // landed one texel past the cell the rotate pass sampled.
                if rotation == Quat::IDENTITY {
                    for z in 0..l as i32 {
                        for y in 0..h as i32 {
                            for x in 0..w as i32 {
                                let expected = [
                                    x + (extent as i32 - w as i32) / 2,
                                    y + (extent as i32 - h as i32) / 2,
                                    z + (extent as i32 - l as i32) / 2,
                                ];
                                assert_eq!(
                                    harvest_dest_cell(&params, [x, y, z]),
                                    Some(expected),
                                    "{}: identity pose for ({x}, {y}, {z})",
                                    kind.name()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rotate_params_hold_inverse_and_forward_rotations() {
        let rotation = Quat::from_axis_angle(glam::Vec3::new(0.3, 0.5, 0.8).normalize(), 0.7);
        let params = RotateParams::new(rotation, [11, 11, 44], 47);
        assert_eq!(params.source_size, [11.0, 11.0, 44.0, 0.0]);
        assert_eq!(params.dest_size, [47.0, 47.0, 47.0, 0.0]);

        // Rows round-trip a unit vector: forward then inverse is the identity,
        // and the two matrices are transposes of each other.
        let apply = |rows: [[f32; 4]; 3], v: glam::Vec3| {
            glam::Vec3::new(
                rows[0][0] * v.x + rows[0][1] * v.y + rows[0][2] * v.z,
                rows[1][0] * v.x + rows[1][1] * v.y + rows[1][2] * v.z,
                rows[2][0] * v.x + rows[2][1] * v.y + rows[2][2] * v.z,
            )
        };
        for v in [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z] {
            let forward = apply(params.forward, v);
            let back = apply(params.inverse, forward);
            assert!((back - v).length() < 1e-5);
        }
    }

    /// Mirrors the shader's `texture_coord`: destination voxel -> template space.
    fn texture_coord(info: &VolumeUniform, local: [i32; 3]) -> [i32; 3] {
        let centre = glam::Vec3::new(
            local[0] as f32 + 0.5 - info.dest_half[0],
            local[1] as f32 + 0.5 - info.dest_half[1],
            local[2] as f32 + 0.5 - info.dest_half[2],
        );
        let rows = info.inverse;
        let rotated = glam::Vec3::new(
            rows[0][0] * centre.x + rows[0][1] * centre.y + rows[0][2] * centre.z,
            rows[1][0] * centre.x + rows[1][1] * centre.y + rows[1][2] * centre.z,
            rows[2][0] * centre.x + rows[2][1] * centre.y + rows[2][2] * centre.z,
        );
        let sampled = rotated
            + glam::Vec3::from_slice(&info.source_half[..3])
            + glam::Vec3::from_slice(&info.texture_origin[..3]);
        [
            sampled.x.floor() as i32,
            sampled.y.floor() as i32,
            sampled.z.floor() as i32,
        ]
    }

    #[test]
    fn chunk_texture_space_matches_world_coordinates() {
        let info = VolumeUniform::world_space([32, 32], 61, [-64.0, 96.0]);
        assert_eq!(info.local_shadow, SHADOW_SOURCE_WORLD);
        for local in [[0, 0, 0], [7, 19, 3], [31, 31, 60]] {
            assert_eq!(
                texture_coord(&info, local),
                [local[0] - 64, local[1] + 96, local[2]]
            );
        }
    }

    #[test]
    fn object_texture_space_is_relative_to_the_template() {
        let source: [i32; 3] = [11, 9, 40];
        let extent: i32 = 47;
        let mut info = VolumeUniform::object_space(
            extent as u32,
            [source[0] as u32, source[1] as u32, source[2] as u32],
        );
        assert_eq!(info.local_shadow, SHADOW_SOURCE_LOCAL);
        info.set_rotation(&RotateParams::new(
            Quat::IDENTITY,
            [source[0] as u32, source[1] as u32, source[2] as u32],
            extent as u32,
        ));

        // An unrotated object samples exactly the template voxel that the
        // rotation pass copied into a destination voxel.
        for source_cell in [[5, 6, 7], [0, 0, 0], [10, 8, 39]] {
            let dest = [
                source_cell[0] + (extent - source[0]) / 2,
                source_cell[1] + (extent - source[1]) / 2,
                source_cell[2] + (extent - source[2]) / 2,
            ];
            assert_eq!(texture_coord(&info, dest), source_cell);
        }

        // A rotated cube maps its centre back onto the template centre, so the
        // sampled texel stays inside the template. The object's world position
        // never enters the transform, so translating it cannot change the
        // sampled texel.
        let rotation = Quat::from_axis_angle(glam::Vec3::new(0.3, 0.5, 0.8).normalize(), 0.7);
        info.set_rotation(&RotateParams::new(
            rotation,
            [source[0] as u32, source[1] as u32, source[2] as u32],
            extent as u32,
        ));
        let coord = texture_coord(&info, [23, 23, 23]);
        assert!((0..source[0]).contains(&coord[0]), "{coord:?}");
        assert!((0..source[1]).contains(&coord[1]), "{coord:?}");
        assert!((0..source[2]).contains(&coord[2]), "{coord:?}");
    }
}
