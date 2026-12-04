//! Scene-owned GPU volumes: terrain chunks, placed object types, the shared
//! instance array, the rasterised curve buffer and their per-frame sync.

use std::collections::HashMap;

use glam::Vec2;

use voxel25d::camera::Camera;
use voxel25d::curves::{CurveVoxel, CurveWorld};
use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::projection::Projection;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, MAX_TERRAIN_HEIGHT};

use super::pipelines::{BindLayouts, Pipelines};
use super::resources;
use super::types::{
    CurveVoxelGpu, INITIAL_CURVE_VOXEL_CAPACITY, INITIAL_INSTANCE_CAPACITY, VolumeGpu,
    VolumeShared, VoxelInstanceGpu,
};

pub(super) struct Scene {
    pub chunks: HashMap<ChunkPos, VolumeGpu>,
    /// Deterministic chunk order; matches their layout in the instance buffer.
    pub chunk_order: Vec<ChunkPos>,
    pub object_types: HashMap<ObjectType, VolumeGpu>,
    pub voxel_instances_buffer: wgpu::Buffer,
    voxel_instance_capacity: usize,
    pub curve_voxels_buffer: wgpu::Buffer,
    curve_voxel_capacity: usize,
    pub curve_voxel_count: usize,
    pub curve_revision: u64,
    /// World-space AABB of the rasterised curve voxels, or `None` when empty.
    pub curve_bounds: Option<[i32; 4]>,
    pub visible_chunks: usize,
    volume_layout: wgpu::BindGroupLayout,
    compute_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
}

impl Scene {
    pub fn new(device: &wgpu::Device, layouts: &BindLayouts, pipelines: &Pipelines) -> Self {
        Self {
            chunks: HashMap::new(),
            chunk_order: Vec::new(),
            object_types: HashMap::new(),
            voxel_instances_buffer: resources::voxel_instance_buffer(
                device,
                INITIAL_INSTANCE_CAPACITY,
            ),
            voxel_instance_capacity: INITIAL_INSTANCE_CAPACITY,
            curve_voxels_buffer: resources::curve_voxel_buffer(
                device,
                INITIAL_CURVE_VOXEL_CAPACITY,
            ),
            curve_voxel_capacity: INITIAL_CURVE_VOXEL_CAPACITY,
            curve_voxel_count: 0,
            curve_revision: u64::MAX,
            curve_bounds: None,
            visible_chunks: 0,
            volume_layout: layouts.volume.clone(),
            compute_layout: layouts.compute.clone(),
            compute_pipeline: pipelines.compute.clone(),
        }
    }

    /// Builds the resident object-type volumes. Called after the shadow renderer
    /// exists because the object scatter pass owns their group 2 layout.
    pub fn create_object_types(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow_object_layout: &wgpu::BindGroupLayout,
    ) {
        for kind in ObjectType::all() {
            let volume = resources::object_volume(
                device,
                queue,
                &self.volume_layout,
                shadow_object_layout,
                kind,
            );
            self.object_types.insert(kind, volume);
        }
    }

    fn shared<'a>(&'a self, device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> VolumeShared<'a> {
        VolumeShared {
            device,
            queue,
            volume_layout: &self.volume_layout,
            compute_bind_layout: &self.compute_layout,
            compute_pipeline: &self.compute_pipeline,
        }
    }

    /// Loads the chunk square around the camera and frees chunks that left it.
    /// Freed chunks are simply dropped; the generator can regenerate them later.
    pub fn sync_chunks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: Vec2,
        camera: &Camera,
        projection: &Projection,
        encoder: &mut wgpu::CommandEncoder,
    ) {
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
        for pos in missing.into_iter().take(CHUNK_GENERATIONS_PER_FRAME) {
            let chunk = resources::chunk_volume(&self.shared(device, queue), pos, encoder);
            self.chunks.insert(pos, chunk);
        }

        // Keep a deterministic order so chunk instance indices (and therefore
        // their volume uniforms) are stable while the chunk set is unchanged.
        self.chunk_order = self.chunks.keys().copied().collect();
        self.chunk_order.sort_unstable_by_key(|pos| (pos.y, pos.x));

        self.visible_chunks = 0;
    }

    /// Lays out one instance record per chunk (snapped to its world offset) and
    /// per placed object, then points each volume's uniform at its start index.
    /// Uniforms are only rewritten when the start actually moves, so a steady
    /// scene uploads just the object instances. Each volume's resident textures
    /// are never re-sent.
    ///
    /// Returns `true` when the shared instance buffer was reallocated.
    pub fn sync_volumes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        objects: &ObjectWorld,
    ) -> bool {
        let chunk_count = self.chunk_order.len();
        let grew = self.ensure_instance_capacity(device, chunk_count + objects.len());

        let mut instances = Vec::with_capacity(chunk_count + objects.len());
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
            queue.write_buffer(
                &self.voxel_instances_buffer,
                0,
                bytemuck::cast_slice(&instances),
            );
        }
        grew
    }

    /// Uploads the rasterised curve voxels. The CPU only re-rasterises curves
    /// that changed, so an unchanged frame uploads nothing.
    ///
    /// Returns `true` when the curve voxel buffer was reallocated.
    pub fn sync_curves(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        curves: &mut CurveWorld,
    ) -> bool {
        let revision = curves.revision();
        if revision == self.curve_revision {
            return false;
        }
        self.curve_revision = revision;
        let voxels = curves.voxels();
        self.curve_voxel_count = voxels.len();
        self.curve_bounds = curve_voxel_bounds(voxels);
        if voxels.is_empty() {
            return false;
        }
        let grew = self.ensure_curve_capacity(device, voxels.len());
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
        queue.write_buffer(&self.curve_voxels_buffer, 0, bytemuck::cast_slice(&gpu));
        grew
    }

    /// Grows the shared instance buffer (chunks + objects). The caller rebuilds
    /// the bind groups that reference it. Volume resources are untouched.
    fn ensure_instance_capacity(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        if needed <= self.voxel_instance_capacity {
            return false;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_INSTANCE_CAPACITY);
        self.voxel_instances_buffer = resources::voxel_instance_buffer(device, capacity);
        self.voxel_instance_capacity = capacity;
        true
    }

    /// Grows the curve voxel buffer. The caller rebuilds the bind groups that
    /// reference it. Nothing else is re-sent.
    fn ensure_curve_capacity(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        if needed <= self.curve_voxel_capacity {
            return false;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_CURVE_VOXEL_CAPACITY);
        self.curve_voxels_buffer = resources::curve_voxel_buffer(device, capacity);
        self.curve_voxel_capacity = capacity;
        true
    }
}

const CHUNK_GENERATIONS_PER_FRAME: usize = 1;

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

/// Hull of the rasterised curve voxels, `[min_x, min_y, max_x + 1, max_y + 1]`.
fn curve_voxel_bounds(voxels: &[CurveVoxel]) -> Option<[i32; 4]> {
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
