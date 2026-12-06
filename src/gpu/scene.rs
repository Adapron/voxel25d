//! Scene-owned GPU volumes: terrain chunks, immutable object-type sources, the
//! per-object rotated volumes generated from them, the shared instance array,
//! the rasterised curve buffer and their per-frame sync.

use std::collections::HashMap;

use glam::Vec2;

use voxel25d::camera::Camera;
use voxel25d::curves::CurveTree;
use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::projection::Projection;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, MAX_TERRAIN_HEIGHT};

use super::pipelines::{BindLayouts, Pipelines};
use super::resources;
use super::types::{
    CURVE_RASTER_WORKGROUP_SIZE, CurveNodeGpu, CurvePointGpu, CurveRasterParams,
    INITIAL_CURVE_VOXEL_CAPACITY, INITIAL_INSTANCE_CAPACITY, INITIAL_LEAF_CAPACITY,
    LEAF_WORKGROUP_SIZE, LeafNodeGpu, LeafParams, LeafRenderParams, MAX_CURVE_VOXELS, MAX_LEAVES,
    ObjectSourceGpu, ObjectVolumeGpu, RotateParams, SHADOW_SOURCE_LOCAL, SHADOW_SOURCE_NONE,
    VolumeGpu, VolumeShared, VoxelInstanceGpu,
};

pub(super) struct Scene {
    pub chunks: HashMap<ChunkPos, VolumeGpu>,
    /// Deterministic chunk draw order (sorted by position). Each chunk's
    /// instance lives at its own reserved slot, not at its index here.
    pub chunk_order: Vec<ChunkPos>,
    /// Idle chunk volumes kept for reuse. Chunks leaving the ring return here
    /// instead of being destroyed, so crossing a chunk border does not allocate
    /// and free two textures, three buffers and a bind group per new chunk.
    chunk_pool: Vec<VolumeGpu>,
    /// Instance slots reserved for terrain chunks (the high-water mark of
    /// simultaneously resident chunks). Each chunk keeps its slot for its whole
    /// residency, so inserting or removing one rewrites only that chunk's volume
    /// uniform instead of shifting every later chunk's instance start.
    chunk_region: u32,
    /// Slots freed by chunks that left the ring, ready for the next chunk.
    free_chunk_slots: Vec<u32>,
    /// Bumped whenever `chunks` or `chunk_order` changes, so the per-frame
    /// instance upload can be skipped while the chunk set is steady.
    chunks_generation: u64,
    /// `(chunks_generation, object revision)` of the last uploaded instance
    /// array. `None` forces an upload after construction or a buffer growth.
    instances_uploaded: Option<(u64, u64)>,
    /// Immutable original template volumes, one per object type. The rotation
    /// compute pass samples these; they are never modified.
    object_sources: HashMap<ObjectType, ObjectSourceGpu>,
    /// One generated rotated cube per placed object, in placement order.
    pub object_volumes: Vec<ObjectVolumeGpu>,
    pub voxel_instances_buffer: wgpu::Buffer,
    voxel_instance_capacity: usize,
    /// GPU-generated curve voxels, written by the rasteriser and read by the
    /// draw and shadow-scatter passes. The CPU never sees a voxel.
    pub curve_voxels_buffer: wgpu::Buffer,
    curve_voxel_capacity: usize,
    /// Flattened world-space control points and their per-node slices.
    curve_points_buffer: wgpu::Buffer,
    curve_points_capacity: usize,
    curve_nodes_buffer: wgpu::Buffer,
    curve_nodes_capacity: usize,
    /// Dedup hash set for the rasteriser, cleared on the GPU each run.
    curve_keys_buffer: wgpu::Buffer,
    curve_key_capacity: usize,
    /// Append counter and indirect draw/dispatch arguments, both GPU-written.
    pub curve_count_buffer: wgpu::Buffer,
    pub curve_indirect_buffer: wgpu::Buffer,
    curve_params_buffer: wgpu::Buffer,
    curve_raster_layout: wgpu::BindGroupLayout,
    curve_raster_clear: wgpu::ComputePipeline,
    curve_raster: wgpu::ComputePipeline,
    curve_indirect: wgpu::ComputePipeline,
    /// Conservative CPU-side voxel budget, used for display only.
    pub curve_voxel_bound: usize,
    pub curve_revision: u64,
    /// World-space hull the GPU rasteriser can touch, or `None` when empty.
    pub curve_bounds: Option<[i32; 4]>,
    /// GPU-generated leaf cards. Written by the leaf generator and read by the
    /// draw pass; the CPU never sees a particle position.
    pub leaf_instances_buffer: wgpu::Buffer,
    leaf_instance_capacity: usize,
    leaf_nodes_buffer: wgpu::Buffer,
    leaf_nodes_capacity: usize,
    leaf_params_buffer: wgpu::Buffer,
    /// Tiny per-frame wind uniform. Rewritten each frame; regeneration of the
    /// particle array itself only happens when the curve revision changes.
    pub leaf_render_params_buffer: wgpu::Buffer,
    /// Indirect draw arguments for the leaf cards, written on the GPU.
    pub leaf_indirect_buffer: wgpu::Buffer,
    leaf_generate_layout: wgpu::BindGroupLayout,
    leaf_generate: wgpu::ComputePipeline,
    leaf_indirect: wgpu::ComputePipeline,
    pub visible_chunks: usize,
    /// All-lit texture bound as the local shadow slot of every terrain chunk.
    shadow_placeholder: wgpu::TextureView,
    volume_layout: wgpu::BindGroupLayout,
    compute_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    rotate_source_layout: wgpu::BindGroupLayout,
    rotate_dest_layout: wgpu::BindGroupLayout,
    rotate_pipeline: wgpu::ComputePipeline,
    /// Group 2 layout of the shadow object scatter pass. Set once the shadow
    /// renderer exists; rotated object volumes build their shadow bind group
    /// from it.
    shadow_object_layout: Option<wgpu::BindGroupLayout>,
    /// Group 1 layout of the shadow harvest pass, also set once the shadow
    /// renderer exists.
    harvest_layout: Option<wgpu::BindGroupLayout>,
}

/// Chunk volumes retained for reuse. New chunks are generated at most one per
/// frame, so a small pool absorbs normal scrolling; the cap keeps the cached
/// chunk textures (about 1 MB each) bounded during fast camera moves when many
/// chunks leave the ring at once.
const CHUNK_POOL_LIMIT: usize = 32;

impl Scene {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layouts: &BindLayouts,
        pipelines: &Pipelines,
    ) -> Self {
        Self {
            chunks: HashMap::new(),
            chunk_order: Vec::new(),
            chunk_pool: Vec::new(),
            chunk_region: 0,
            free_chunk_slots: Vec::new(),
            chunks_generation: 0,
            instances_uploaded: None,
            object_sources: HashMap::new(),
            object_volumes: Vec::new(),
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
            curve_points_buffer: resources::curve_point_buffer(
                device,
                INITIAL_CURVE_VOXEL_CAPACITY,
            ),
            curve_points_capacity: INITIAL_CURVE_VOXEL_CAPACITY,
            curve_nodes_buffer: resources::curve_node_buffer(device, INITIAL_CURVE_VOXEL_CAPACITY),
            curve_nodes_capacity: INITIAL_CURVE_VOXEL_CAPACITY,
            curve_keys_buffer: resources::curve_key_buffer(
                device,
                INITIAL_CURVE_VOXEL_CAPACITY * 2,
            ),
            curve_key_capacity: INITIAL_CURVE_VOXEL_CAPACITY * 2,
            curve_count_buffer: resources::curve_count_buffer(device),
            curve_indirect_buffer: resources::curve_indirect_buffer(device, queue),
            curve_params_buffer: resources::curve_raster_params_buffer(device, queue),
            curve_raster_layout: layouts.curve_raster.clone(),
            curve_raster_clear: pipelines.curve_raster_clear.clone(),
            curve_raster: pipelines.curve_raster.clone(),
            curve_indirect: pipelines.curve_indirect.clone(),
            curve_voxel_bound: 0,
            curve_revision: u64::MAX,
            curve_bounds: None,
            leaf_instances_buffer: resources::leaf_instance_buffer(device, INITIAL_LEAF_CAPACITY),
            leaf_instance_capacity: INITIAL_LEAF_CAPACITY,
            leaf_nodes_buffer: resources::leaf_node_buffer(device, INITIAL_LEAF_CAPACITY),
            leaf_nodes_capacity: INITIAL_LEAF_CAPACITY,
            leaf_params_buffer: resources::leaf_params_buffer(device, queue),
            leaf_render_params_buffer: resources::leaf_render_params_buffer(device, queue),
            leaf_indirect_buffer: resources::leaf_indirect_buffer(device, queue),
            leaf_generate_layout: layouts.leaf_generate.clone(),
            leaf_generate: pipelines.leaf_generate.clone(),
            leaf_indirect: pipelines.leaf_indirect.clone(),
            visible_chunks: 0,
            shadow_placeholder: resources::shadow_placeholder(device, queue),
            volume_layout: layouts.volume.clone(),
            compute_layout: layouts.compute.clone(),
            compute_pipeline: pipelines.compute.clone(),
            rotate_source_layout: layouts.rotate_source.clone(),
            rotate_dest_layout: layouts.rotate_dest.clone(),
            rotate_pipeline: pipelines.rotate.clone(),
            shadow_object_layout: None,
            harvest_layout: None,
        }
    }

    /// Builds the immutable source volumes, one per object type. Called after
    /// the shadow renderer exists because rotated volumes need the object
    /// scatter pass's group 2 layout.
    pub fn create_object_sources(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow_object_layout: &wgpu::BindGroupLayout,
        harvest_layout: &wgpu::BindGroupLayout,
    ) {
        self.shadow_object_layout = Some(shadow_object_layout.clone());
        self.harvest_layout = Some(harvest_layout.clone());
        for kind in ObjectType::all() {
            let source = resources::object_source(device, queue, &self.rotate_source_layout, kind);
            self.object_sources.insert(kind, source);
        }
    }

    /// Regenerates every placed object's rotated cube for this frame.
    ///
    /// The original type volumes never change; this is the only place object
    /// voxels are derived. Bounds are reset before each dispatch because the
    /// shader accumulates them with atomics, and every destination texel is
    /// rewritten so a rotation leaves no stale voxels.
    pub fn sync_objects(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        objects: &ObjectWorld,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.reconcile_object_volumes(device, queue, objects) {
            // New volumes start with an unwritten instance slot, so force the
            // next instance/volume-uniform upload even if the revisions match.
            self.instances_uploaded = None;
        }
        if self.object_volumes.is_empty() {
            return;
        }
        let sources = &self.object_sources;
        for (volume, object) in self.object_volumes.iter_mut().zip(objects.objects()) {
            let source = &sources[&volume.kind];
            let params = RotateParams::new(object.rotation, source.size, volume.extent());
            queue.write_buffer(&volume.rotate_uniform, 0, bytemuck::bytes_of(&params));
            // The draw pass samples albedo in template space, so it needs the
            // same inverse rotation the rotate pass just used. An object that
            // does not receive shadows selects the always-lit path instead of
            // its local shadow volume; it still casts into the world mask.
            volume.draw.info.set_rotation(&params);
            volume.draw.info.local_shadow = if object.receives_shadows {
                SHADOW_SOURCE_LOCAL
            } else {
                SHADOW_SOURCE_NONE
            };
            queue.write_buffer(
                &volume.draw.uniform,
                0,
                bytemuck::bytes_of(&volume.draw.info),
            );
            queue.write_buffer(
                &volume.bounds,
                0,
                bytemuck::cast_slice(&volume.empty_bounds),
            );
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rotate objects"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.rotate_pipeline);
        for volume in &self.object_volumes {
            let source = &sources[&volume.kind];
            let extent = u64::from(volume.extent());
            let groups = (extent * extent * extent).div_ceil(ROTATE_WORKGROUP_SIZE) as u32;
            pass.set_bind_group(0, &source.bind_group, &[]);
            pass.set_bind_group(1, &volume.rotate_bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }

    /// Creates a rotated cube volume for each placed object, rebuilding the list
    /// only when the placement structure changes. Rotation and position changes
    /// reuse the existing volumes. Returns whether the volumes were rebuilt.
    fn reconcile_object_volumes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        objects: &ObjectWorld,
    ) -> bool {
        let Some(shadow_layout) = self.shadow_object_layout.clone() else {
            return false;
        };
        let Some(harvest_layout) = self.harvest_layout.clone() else {
            return false;
        };
        let kinds: Vec<ObjectType> = objects.objects().iter().map(|object| object.kind).collect();
        if self.object_volumes.len() == kinds.len()
            && self
                .object_volumes
                .iter()
                .zip(&kinds)
                .all(|(volume, kind)| volume.kind == *kind)
        {
            return false;
        }
        self.object_volumes.clear();
        for kind in kinds {
            let source = &self.object_sources[&kind];
            self.object_volumes.push(resources::rotated_object_volume(
                device,
                queue,
                &self.volume_layout,
                &shadow_layout,
                &self.rotate_dest_layout,
                &harvest_layout,
                source,
                kind,
            ));
        }
        true
    }

    /// Loads the chunk square around the camera and frees chunks that left it.
    /// Freed chunks return to the pool and are regenerated in place when a new
    /// position needs one, so leaving the ring never destroys GPU resources.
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

        let mut removed: Vec<ChunkPos> = self
            .chunks
            .keys()
            .copied()
            .filter(|pos| pos.x < x0 || pos.x > x1 || pos.y < y0 || pos.y > y1)
            .collect();
        removed.sort_unstable_by_key(|pos| (pos.y, pos.x));
        let mut chunk_set_changed = !removed.is_empty();
        for pos in removed {
            if let Some(volume) = self.chunks.remove(&pos) {
                self.free_chunk_slots.push(volume.info.instance_start);
                recycle_chunk(&mut self.chunk_pool, volume);
            }
        }

        let shared = VolumeShared {
            device,
            queue,
            volume_layout: &self.volume_layout,
            compute_bind_layout: &self.compute_layout,
            compute_pipeline: &self.compute_pipeline,
            shadow_placeholder: &self.shadow_placeholder,
        };
        let missing = missing_chunk_positions(&self.chunks, centre, x0, x1, y0, y1);
        for pos in missing.into_iter().take(CHUNK_GENERATIONS_PER_FRAME) {
            let mut volume = match self.chunk_pool.pop() {
                Some(mut volume) => {
                    resources::regenerate_chunk(&shared, &mut volume, pos, encoder);
                    volume
                }
                None => resources::chunk_volume(&shared, pos, encoder),
            };
            // The chunk keeps this slot until it leaves the ring, so no other
            // chunk's instance start has to move.
            let slot = take_chunk_slot(&mut self.chunk_region, &mut self.free_chunk_slots);
            if volume.info.instance_start != slot {
                volume.info.instance_start = slot;
                queue.write_buffer(&volume.uniform, 0, bytemuck::bytes_of(&volume.info));
            }
            self.chunks.insert(pos, volume);
            chunk_set_changed = true;
        }

        // Keep a deterministic order so chunk draws are stable frame to frame.
        if chunk_set_changed {
            self.chunks_generation = self.chunks_generation.wrapping_add(1);
            self.chunk_order = self.chunks.keys().copied().collect();
            self.chunk_order.sort_unstable_by_key(|pos| (pos.y, pos.x));
        }

        self.visible_chunks = 0;
    }

    /// Lays out one instance record per chunk and per placed object. A chunk
    /// writes into its reserved slot (assigned once in [`Self::sync_chunks`]),
    /// so the chunk set can change without moving any other chunk's uniform;
    /// each placed object owns one slot for its rotated cube after the chunk
    /// region.
    ///
    /// The upload is skipped while the chunk set and the object world are
    /// unchanged: nothing in the array or the volume uniforms can have moved, so
    /// a static frame costs no staging buffer and no copy.
    ///
    /// Returns `true` when the shared instance buffer was reallocated.
    pub fn sync_volumes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        objects: &ObjectWorld,
    ) -> bool {
        let live_instances = self.chunk_region as usize + objects.len();
        let grew = self.ensure_instance_capacity(device, live_instances);
        let state = (self.chunks_generation, objects.revision());
        if !instances_need_upload(grew, self.instances_uploaded, state) {
            return false;
        }
        self.instances_uploaded = Some(state);

        let mut instances = vec![VoxelInstanceGpu::default(); live_instances];
        for (pos, volume) in &self.chunks {
            let offset = pos.world_offset();
            instances[volume.info.instance_start as usize] = VoxelInstanceGpu {
                origin: [offset[0] as f32, offset[1] as f32],
                base_layer: 0,
                _padding: 0,
            };
        }

        // Each placed object owns one rotated cube and one instance slot after
        // the chunk region, in placement order.
        let chunk_region = self.chunk_region;
        for (offset, (volume, object)) in self
            .object_volumes
            .iter_mut()
            .zip(objects.objects())
            .enumerate()
        {
            let slot = chunk_region + offset as u32;
            let origin = object.rotated_origin();
            instances[slot as usize] = VoxelInstanceGpu {
                origin: [origin.x, origin.y],
                base_layer: object.rotated_base_layer(),
                _padding: 0,
            };
            volume.draw.instances = 1;
            if volume.draw.info.instance_start != slot {
                volume.draw.info.instance_start = slot;
                queue.write_buffer(
                    &volume.draw.uniform,
                    0,
                    bytemuck::bytes_of(&volume.draw.info),
                );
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

    /// Uploads the resolved control points and records the GPU rasterisation
    /// into `encoder`. Re-runs only when the curve tree revision changed, so an
    /// unchanged frame uploads and dispatches nothing; a moved control point
    /// uploads a few dozen bytes of control points and lets the GPU rebuild the
    /// voxel buffer in place.
    ///
    /// Returns `true` when the voxel buffer was reallocated, so the caller can
    /// rebuild the bind groups that reference it.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_curves(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        curves: &mut CurveTree,
        encoder: &mut wgpu::CommandEncoder,
        shadow_scene: &wgpu::Buffer,
        shadow_params: &wgpu::Buffer,
        palette: &wgpu::Buffer,
    ) -> bool {
        let revision = curves.revision();
        if revision == self.curve_revision {
            return false;
        }
        self.curve_revision = revision;
        let geometry = curves.geometry();
        self.curve_bounds = geometry.bounds;
        self.curve_voxel_bound = geometry.voxel_bound as usize;

        let mut points = Vec::new();
        let mut nodes = Vec::new();
        let mut leaf_nodes = Vec::new();
        let mut leaf_total = 0u32;
        for node in &geometry.nodes {
            if node.sample_count == 0 {
                continue;
            }
            let point_start = points.len() as u32;
            points.extend(node.curve.points().iter().map(|point| CurvePointGpu {
                position: point.position.to_array(),
                width: point.width,
                material: point.material.id() as u32,
                _padding: [0; 3],
            }));
            nodes.push(CurveNodeGpu {
                point_start,
                point_count: node.curve.len() as u32,
                sample_start: node.sample_start,
                sample_count: node.sample_count,
            });
            if node.leaf_count > 0 {
                leaf_nodes.push(LeafNodeGpu {
                    point_start,
                    point_count: node.curve.len() as u32,
                    leaf_start: leaf_total,
                    leaf_count: node.leaf_count,
                    is_root: u32::from(node.is_root),
                    _padding: [0; 3],
                });
                leaf_total = leaf_total.saturating_add(node.leaf_count);
            }
        }
        self.ensure_curve_point_capacity(device, points.len().max(1));
        self.ensure_curve_node_capacity(device, nodes.len().max(1));
        self.ensure_leaf_node_capacity(device, leaf_nodes.len().max(1));

        // Size the output from the CPU's control-point budget, never from voxels.
        let desired = curve_voxel_capacity_for(geometry.voxel_bound as usize);
        let mut grew = false;
        if desired > self.curve_voxel_capacity {
            self.curve_voxels_buffer = resources::curve_voxel_buffer(device, desired);
            self.curve_voxel_capacity = desired;
            grew = true;
        }
        let key_capacity = curve_key_capacity_for(self.curve_voxel_capacity);
        if key_capacity != self.curve_key_capacity {
            self.curve_keys_buffer = resources::curve_key_buffer(device, key_capacity);
            self.curve_key_capacity = key_capacity;
        }

        // Leaves are capped by the instance buffer, and the generator's
        // published count must never exceed its capacity.
        let leaf_capacity = leaf_capacity_for(leaf_total as usize);
        if leaf_capacity > self.leaf_instance_capacity {
            self.leaf_instances_buffer = resources::leaf_instance_buffer(device, leaf_capacity);
            self.leaf_instance_capacity = leaf_capacity;
            grew = true;
        }
        let leaf_total = leaf_total.min(self.leaf_instance_capacity as u32);

        if !points.is_empty() {
            queue.write_buffer(&self.curve_points_buffer, 0, bytemuck::cast_slice(&points));
        }
        if !nodes.is_empty() {
            queue.write_buffer(&self.curve_nodes_buffer, 0, bytemuck::cast_slice(&nodes));
        }
        if !leaf_nodes.is_empty() {
            queue.write_buffer(
                &self.leaf_nodes_buffer,
                0,
                bytemuck::cast_slice(&leaf_nodes),
            );
        }
        queue.write_buffer(
            &self.leaf_params_buffer,
            0,
            bytemuck::bytes_of(&LeafParams {
                total_leaves: leaf_total,
                node_count: leaf_nodes.len() as u32,
                capacity: self.leaf_instance_capacity as u32,
                seed: LEAF_SEED,
            }),
        );
        queue.write_buffer(
            &self.curve_params_buffer,
            0,
            bytemuck::bytes_of(&CurveRasterParams {
                total_samples: geometry.samples,
                node_count: nodes.len() as u32,
                capacity: self.curve_voxel_capacity as u32,
                key_mask: self.curve_key_capacity as u32 - 1,
            }),
        );
        queue.write_buffer(&self.curve_count_buffer, 0, bytemuck::bytes_of(&0u32));

        let bind_group = resources::curve_raster_bind_group(
            device,
            &self.curve_raster_layout,
            &self.curve_params_buffer,
            &self.curve_points_buffer,
            &self.curve_nodes_buffer,
            &self.curve_keys_buffer,
            &self.curve_voxels_buffer,
            &self.curve_count_buffer,
            shadow_scene,
            shadow_params,
            palette,
            &self.curve_indirect_buffer,
        );
        let key_groups = (self.curve_key_capacity as u32).div_ceil(CURVE_RASTER_WORKGROUP_SIZE);
        let sample_groups = geometry.samples.div_ceil(CURVE_RASTER_WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("curve raster"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_pipeline(&self.curve_raster_clear);
        pass.dispatch_workgroups(key_groups, 1, 1);
        if geometry.samples > 0 && !points.is_empty() {
            pass.set_pipeline(&self.curve_raster);
            pass.dispatch_workgroups(sample_groups, 1, 1);
        }
        pass.set_pipeline(&self.curve_indirect);
        pass.dispatch_workgroups(1, 1, 1);

        // Generate the leaf cards from the same control points. This runs only
        // when the curve revision changed; wind is a vertex-shader effect.
        let leaf_bind_group = resources::leaf_generate_bind_group(
            device,
            &self.leaf_generate_layout,
            &self.leaf_params_buffer,
            &self.curve_points_buffer,
            &self.leaf_nodes_buffer,
            &self.leaf_instances_buffer,
            &self.leaf_indirect_buffer,
        );
        pass.set_bind_group(0, &leaf_bind_group, &[]);
        if leaf_total > 0 && !points.is_empty() {
            pass.set_pipeline(&self.leaf_generate);
            pass.dispatch_workgroups(leaf_total.div_ceil(LEAF_WORKGROUP_SIZE), 1, 1);
        }
        pass.set_pipeline(&self.leaf_indirect);
        pass.dispatch_workgroups(1, 1, 1);
        grew
    }

    /// Uploads the tiny per-frame leaf wind uniform. The particle array itself
    /// is untouched, so a static canopy costs one 16-byte write per frame.
    pub fn sync_leaf_time(&self, queue: &wgpu::Queue, time: f32) {
        queue.write_buffer(
            &self.leaf_render_params_buffer,
            0,
            bytemuck::bytes_of(&LeafRenderParams {
                time,
                wind: 1.0,
                _padding: [0.0; 2],
            }),
        );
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

    fn ensure_curve_point_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.curve_points_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_CURVE_VOXEL_CAPACITY);
        self.curve_points_buffer = resources::curve_point_buffer(device, capacity);
        self.curve_points_capacity = capacity;
    }

    fn ensure_curve_node_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.curve_nodes_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_CURVE_VOXEL_CAPACITY);
        self.curve_nodes_buffer = resources::curve_node_buffer(device, capacity);
        self.curve_nodes_capacity = capacity;
    }

    fn ensure_leaf_node_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.leaf_nodes_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(INITIAL_LEAF_CAPACITY);
        self.leaf_nodes_buffer = resources::leaf_node_buffer(device, capacity);
        self.leaf_nodes_capacity = capacity;
    }
}

const CHUNK_GENERATIONS_PER_FRAME: usize = 1;

/// Invocations per workgroup in the rotation compute pass. Mirrors
/// `@workgroup_size(64)` in `rotate.wgsl`.
const ROTATE_WORKGROUP_SIZE: u64 = 64;

/// Whether the shared instance array and the volume uniforms have to be
/// rewritten. A grown buffer always needs the data re-uploaded; otherwise the
/// chunk and object revisions decide.
fn instances_need_upload(grew: bool, uploaded: Option<(u64, u64)>, state: (u64, u64)) -> bool {
    grew || uploaded != Some(state)
}

/// Power-of-two voxel buffer capacity for a control-point-derived budget. Never
/// shrinks below the initial capacity and never exceeds [`MAX_CURVE_VOXELS`].
fn curve_voxel_capacity_for(bound: usize) -> usize {
    bound
        .clamp(INITIAL_CURVE_VOXEL_CAPACITY, MAX_CURVE_VOXELS)
        .next_power_of_two()
        .min(MAX_CURVE_VOXELS)
}

/// Dedup table capacity: twice the voxel capacity keeps the linear-probe load
/// factor at or below one half.
fn curve_key_capacity_for(voxels: usize) -> usize {
    voxels.saturating_mul(2).next_power_of_two()
}

/// Power-of-two leaf instance capacity for a control-point-derived budget.
/// Never shrinks below the initial capacity and never exceeds [`MAX_LEAVES`].
fn leaf_capacity_for(bound: usize) -> usize {
    bound
        .clamp(INITIAL_LEAF_CAPACITY, MAX_LEAVES)
        .next_power_of_two()
        .min(MAX_LEAVES)
}

/// Fixed deterministic leaf seed. Combined with the node and leaf index, it
/// makes a moved branch regenerate the same leaves at its new place.
const LEAF_SEED: u32 = 0x5EED_1EA5;

/// Takes a free chunk instance slot, extending the reserved chunk region when
/// none is free. Slots are reused so a moving camera does not grow the region.
fn take_chunk_slot(region: &mut u32, free: &mut Vec<u32>) -> u32 {
    match free.pop() {
        Some(slot) => slot,
        None => {
            let slot = *region;
            *region += 1;
            slot
        }
    }
}

/// Returns a chunk volume to the reuse pool, dropping it once the pool is full
/// so the cached chunk resources stay bounded.
fn recycle_chunk(pool: &mut Vec<VolumeGpu>, volume: VolumeGpu) {
    push_bounded(pool, volume, CHUNK_POOL_LIMIT);
}

/// Pushes `item` unless `pool` already holds `limit` entries. Returns whether
/// the item was kept.
fn push_bounded<T>(pool: &mut Vec<T>, item: T, limit: usize) -> bool {
    if pool.len() >= limit {
        return false;
    }
    pool.push(item);
    true
}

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

    #[test]
    fn chunk_pool_drops_entries_past_its_limit() {
        let mut pool = Vec::new();
        for item in 0..5 {
            push_bounded(&mut pool, item, 3);
        }
        assert_eq!(pool, vec![0, 1, 2]);
    }

    #[test]
    fn instance_upload_is_skipped_only_while_the_scene_is_steady() {
        assert!(instances_need_upload(false, None, (0, 0)));
        assert!(!instances_need_upload(false, Some((1, 7)), (1, 7)));
        assert!(instances_need_upload(false, Some((1, 7)), (2, 7)));
        assert!(instances_need_upload(false, Some((1, 7)), (1, 8)));
        assert!(instances_need_upload(true, Some((1, 7)), (1, 7)));
    }

    #[test]
    fn chunk_slots_are_reused_before_the_region_grows() {
        let mut region = 0;
        let mut free = Vec::new();
        assert_eq!(take_chunk_slot(&mut region, &mut free), 0);
        assert_eq!(take_chunk_slot(&mut region, &mut free), 1);
        free.push(0);
        assert_eq!(take_chunk_slot(&mut region, &mut free), 0);
        assert_eq!(region, 2);
        assert_eq!(take_chunk_slot(&mut region, &mut free), 2);
    }

    #[test]
    fn leaf_buffers_grow_from_the_control_point_budget() {
        assert_eq!(leaf_capacity_for(0), INITIAL_LEAF_CAPACITY);
        assert_eq!(leaf_capacity_for(3000), 4096);
        // A pathological tree is clamped instead of allocating without bound.
        assert_eq!(leaf_capacity_for(usize::MAX), MAX_LEAVES);
    }

    #[test]
    fn curve_buffers_grow_from_the_control_point_budget() {
        assert_eq!(curve_voxel_capacity_for(0), INITIAL_CURVE_VOXEL_CAPACITY);
        assert_eq!(curve_voxel_capacity_for(3000), 4096);
        assert_eq!(curve_key_capacity_for(4096), 8192);
        // A pathological tree is clamped instead of allocating without bound.
        assert_eq!(curve_voxel_capacity_for(usize::MAX), MAX_CURVE_VOXELS);
    }
}
