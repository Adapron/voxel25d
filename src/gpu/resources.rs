use voxel25d::normals;
use voxel25d::objects::ObjectType;
use voxel25d::shadows::{SHADOW_GRID_MAX_DIM, SHADOW_GRID_SECTIONS};
use voxel25d::textures::TextureSet;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, TERRAIN_LAYERS, WORLD_LAYERS};

use super::types::{
    ChunkUniform, ChunkVolumeGpu, CurveNodeGpu, CurvePointGpu, CurveRasterParams, CurveVoxelGpu,
    HarvestParams, LeafInstanceGpu, LeafNodeGpu, LeafParams, LeafRenderParams, ObjectSourceGpu,
    ObjectVolumeGpu, RotateParams, ShadowBatch, ShadowParams, VolumeGpu, VolumeShared,
    VolumeUniform, VoxelInstanceGpu,
};

/// Storage for the dense shadow bitmask: two sections (casters and shadow
/// result) of one maximum-sized grid. The shader only reads the live sub-grid,
/// so the allocation never has to be resized when the camera moves.
pub fn shadow_scene_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    let max_bits = SHADOW_GRID_MAX_DIM * SHADOW_GRID_MAX_DIM * WORLD_LAYERS;
    let words = max_bits.div_ceil(voxel25d::shadows::SHADOW_BITS_PER_WORD);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow scene"),
        size: (u64::from(words) * u64::from(SHADOW_GRID_SECTIONS) * 4),
        // Sun-only updates copy the caster section from the active set into the
        // inactive one instead of rebuilding it.
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The column range of the shadow batch currently being submitted. Shared by
/// both shadow sets: `Queue::write_buffer` is ordered with the submissions, so
/// each batch observes the value written immediately before it.
pub fn shadow_batch_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow batch"),
        size: std::mem::size_of::<ShadowBatch>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn shadow_params_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    params: ShadowParams,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow params"),
        size: std::mem::size_of::<ShadowParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&params));
    buffer
}

/// Uploads the per-material 3D albedo blocks as one stacked `texture_3d`.
pub fn material_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    set: &TextureSet,
) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("material textures"),
        size: wgpu::Extent3d {
            width: set.size,
            height: set.size,
            depth_or_array_layers: set.depth(),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &set.rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(set.bytes_per_slice()),
            rows_per_image: Some(set.size),
        },
        wgpu::Extent3d {
            width: set.size,
            height: set.size,
            depth_or_array_layers: set.depth(),
        },
    );
    texture
}

pub fn depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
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
            format: super::types::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

pub fn voxel_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("voxel instances"),
        size: (capacity * std::mem::size_of::<VoxelInstanceGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn curve_voxel_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve voxels"),
        size: (capacity * std::mem::size_of::<CurveVoxelGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn curve_point_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve control points"),
        size: (capacity * std::mem::size_of::<CurvePointGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn curve_node_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve nodes"),
        size: (capacity * std::mem::size_of::<CurveNodeGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Linear-probe hash set the rasteriser uses to emit each voxel once. Cleared on
/// the GPU before every rasterisation, so it is never uploaded.
pub fn curve_key_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve dedup keys"),
        size: (capacity * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

/// Single atomic append counter, reset before each rasterisation.
pub fn curve_count_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve voxel count"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Indirect draw (4 words) and dispatch (3 words) arguments written by the GPU.
pub fn curve_indirect_buffer(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve indirect args"),
        size: 7 * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // No curve is drawn until the rasteriser publishes a count.
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&[0u32; 7]));
    buffer
}

pub fn curve_raster_params_buffer(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("curve raster params"),
        size: std::mem::size_of::<CurveRasterParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &buffer,
        0,
        bytemuck::bytes_of(&CurveRasterParams {
            total_samples: 0,
            node_count: 0,
            capacity: 0,
            key_mask: 0,
        }),
    );
    buffer
}

/// GPU-generated leaf cards, written by the generator and read by the draw
/// pass. Never uploaded from the CPU.
pub fn leaf_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("leaf instances"),
        size: (capacity * std::mem::size_of::<LeafInstanceGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn leaf_node_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("leaf nodes"),
        size: (capacity * std::mem::size_of::<LeafNodeGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn leaf_params_buffer(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("leaf params"),
        size: std::mem::size_of::<LeafParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&LeafParams::default()));
    buffer
}

pub fn leaf_render_params_buffer(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("leaf render params"),
        size: std::mem::size_of::<LeafRenderParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &buffer,
        0,
        bytemuck::bytes_of(&LeafRenderParams {
            time: 0.0,
            wind: 1.0,
            _padding: [0.0; 2],
        }),
    );
    buffer
}

/// Indirect draw arguments (6 vertices, live leaf count, 0, 0), written by the
/// leaf generator so the CPU never publishes an instance count.
pub fn leaf_indirect_buffer(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("leaf indirect args"),
        size: 4 * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&[0u32; 4]));
    buffer
}

/// Group 0 of the leaf render pass: the shared globals/origins, the generated
/// leaf cards, the active shadow mask and the per-frame wind uniform.
#[allow(clippy::too_many_arguments)]
pub fn leaf_render_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    origins: &wgpu::Buffer,
    leaves: &wgpu::Buffer,
    shadow_scene: &wgpu::Buffer,
    shadow_params: &wgpu::Buffer,
    leaf_params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("leaf render bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: origins.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: leaves.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: shadow_scene.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: shadow_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: leaf_params.as_entire_binding(),
            },
        ],
    })
}

/// Group 0 of the leaf generator: control points, per-node leaf slices, the
/// output instance buffer and its indirect arguments.
pub fn leaf_generate_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    points: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    leaves: &wgpu::Buffer,
    indirect: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("leaf generate bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: points.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: leaves.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: indirect.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub fn curve_globals_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    origins: &wgpu::Buffer,
    voxels: &wgpu::Buffer,
    material_textures: &wgpu::TextureView,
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
                resource: origins.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: voxels.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(material_textures),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub fn voxel_globals_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    origins: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    material_textures: &wgpu::TextureView,
    shadow_scene: &wgpu::Buffer,
    shadow_params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("voxel globals bind group"),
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
                resource: origins.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: instances.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(material_textures),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: shadow_scene.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: shadow_params.as_entire_binding(),
            },
        ],
    })
}

/// Group 0 of the curve rasteriser: control points, node slices, dedup keys, the
/// output voxel buffer, the append counter, the active shadow mask and the
/// indirect arguments.
#[allow(clippy::too_many_arguments)]
pub fn curve_raster_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    points: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    keys: &wgpu::Buffer,
    voxels: &wgpu::Buffer,
    count: &wgpu::Buffer,
    shadow_scene: &wgpu::Buffer,
    shadow_params: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    indirect: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("curve raster bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: points.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: keys.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: voxels.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: count.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: shadow_scene.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: shadow_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: palette.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: indirect.as_entire_binding(),
            },
        ],
    })
}

/// Group 0 of the shadow scatter entry point.
#[allow(clippy::too_many_arguments)]
pub fn shadow_compute_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene: &wgpu::Buffer,
    params: &wgpu::Buffer,
    curve_voxels: &wgpu::Buffer,
    batch: &wgpu::Buffer,
    curve_count: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow compute bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: scene.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: curve_voxels.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: batch.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: curve_count.as_entire_binding(),
            },
        ],
    })
}

/// Group 1 of the object scatter entry point: the shared instance array.
pub fn shadow_instances_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    instances: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow instances bind group"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: instances.as_entire_binding(),
        }],
    })
}

/// Group 2 of the object scatter entry point: one volume's rotated voxel
/// texture and uniform.
pub fn shadow_object_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    layers: &wgpu::TextureView,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow object bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(layers),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

/// Group 1 of the shadow harvest pass: the type's immutable template, the pose
/// captured when the rebuild started, and the object's local shadow volume.
fn harvest_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    source: &wgpu::TextureView,
    params: &wgpu::Buffer,
    local_shadow: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow harvest bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(local_shadow),
            },
        ],
    })
}

/// Builds the group 1 bind group shared by every volume (chunk or rotated object).
fn volume_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    layers: &wgpu::TextureView,
    uniform: &wgpu::Buffer,
    bounds: &wgpu::Buffer,
    normals: &wgpu::TextureView,
    shadow: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("volume bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(layers),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bounds.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(normals),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(shadow),
            },
        ],
    })
}

pub fn object_source(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    kind: ObjectType,
) -> ObjectSourceGpu {
    let template = kind.template();
    let [width, height, layers] = template.size;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("object source layers"),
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
    let normal_view = object_normal_texture(device, queue, template, padded_row_bytes);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rotate source bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&normal_view),
            },
        ],
    });
    ObjectSourceGpu {
        bind_group,
        size: template.size,
        layers_view: view,
    }
}

/// One all-lit texel bound as the local shadow slot of a terrain chunk. Chunks
/// have `VolumeUniform::local_shadow == 0` and never sample it, but the shared
/// volume layout requires a texture there.
pub fn shadow_placeholder(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow placeholder"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &1u32.to_ne_bytes(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// Allocates one placed object's local shadow volume in its type's template
/// space. Every texel starts lit so a freshly placed object is never black
/// before the first harvest fills in real shadow bits.
fn local_shadow_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 3],
) -> (wgpu::Texture, wgpu::TextureView) {
    let [width, height, layers] = size;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("object local shadow"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    const ROW_ALIGN: u32 = 256;
    let row_bytes = width * 4;
    let padded_row_bytes = row_bytes.div_ceil(ROW_ALIGN) * ROW_ALIGN;
    let words = vec![1u32; (padded_row_bytes / 4 * height * layers) as usize];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&words),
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
    (texture, view)
}

/// Builds the destination volume for one placed object. It is a cube sized to
/// hold any rotation of the type, plus the bounds/rotation buffers the compute
/// pass writes and the draw and shadow passes read.
#[allow(clippy::too_many_arguments)]
pub fn rotated_object_volume(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    volume_layout: &wgpu::BindGroupLayout,
    shadow_layout: &wgpu::BindGroupLayout,
    rotate_layout: &wgpu::BindGroupLayout,
    harvest_layout: &wgpu::BindGroupLayout,
    source: &ObjectSourceGpu,
    kind: ObjectType,
) -> ObjectVolumeGpu {
    let extent = kind.rotation_extent();
    let size = wgpu::Extent3d {
        width: extent,
        height: extent,
        depth_or_array_layers: extent,
    };
    let layers = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rotated object layers"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let layers_view = layers.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let normals = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rotated object normals"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Snorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let normals_view = normals.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let bounds = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rotated object bounds"),
        size: (extent as u64) * std::mem::size_of::<[u32; 4]>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let empty_bounds = vec![[extent, extent, 0, 0]; extent as usize];
    queue.write_buffer(&bounds, 0, bytemuck::cast_slice(&empty_bounds));

    let info = VolumeUniform::object_space(extent, kind.dimensions());
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rotated object uniform"),
        size: std::mem::size_of::<VolumeUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&info));
    let (_local_shadow, local_shadow_view) = local_shadow_texture(device, queue, kind.dimensions());
    let harvest_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object harvest params"),
        size: std::mem::size_of::<HarvestParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Placeholder pose; `ShadowRenderer::start_job` rewrites it with the object's
    // real pose before the first rebuild that can harvest this volume.
    let placeholder = HarvestParams {
        rotate: RotateParams::new(glam::Quat::IDENTITY, kind.dimensions(), extent),
        origin: [0.0, 0.0],
        base_layer: 0,
        _padding: 0,
    };
    queue.write_buffer(&harvest_uniform, 0, bytemuck::bytes_of(&placeholder));
    let rotate_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object rotate params"),
        size: std::mem::size_of::<RotateParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let draw_bind_group = volume_bind_group(
        device,
        volume_layout,
        &layers_view,
        &uniform,
        &bounds,
        &normals_view,
        &local_shadow_view,
    );
    let shadow_bind_group = Some(shadow_object_bind_group(
        device,
        shadow_layout,
        &layers_view,
        &uniform,
    ));
    let harvest_bind_group = harvest_bind_group(
        device,
        harvest_layout,
        &source.layers_view,
        &harvest_uniform,
        &local_shadow_view,
    );
    let rotate_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rotate dest bind group"),
        layout: rotate_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: rotate_uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&layers_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&normals_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bounds.as_entire_binding(),
            },
        ],
    });
    ObjectVolumeGpu {
        kind,
        draw: VolumeGpu {
            bind_group: draw_bind_group,
            shadow_bind_group,
            uniform,
            info,
            instances: 1,
            chunk: None,
        },
        bounds,
        empty_bounds,
        rotate_uniform,
        rotate_bind_group,
        harvest_uniform,
        harvest_bind_group,
    }
}

/// Builds a terrain chunk volume. Chunk generation is a compute pass that fills
/// the layer and normal textures and accumulates the per-layer bounds; the
/// resulting volume has a single instance snapped to the chunk's world offset.
pub fn chunk_volume(
    shared: &VolumeShared<'_>,
    chunk: ChunkPos,
    encoder: &mut wgpu::CommandEncoder,
) -> VolumeGpu {
    let layer_view = chunk_texture(shared.device);
    let normal_view = chunk_normal_texture(shared.device);
    let chunk_offset_buffer = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk offset"),
        size: std::mem::size_of::<ChunkUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let layer_bounds = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk layer bounds"),
        size: (TERRAIN_LAYERS as u64) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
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
                resource: layer_bounds.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&normal_view),
            },
        ],
    });
    let info = VolumeUniform::world_space(
        [CHUNK_SIZE, CHUNK_SIZE],
        TERRAIN_LAYERS,
        chunk.world_offset().map(|v| v as f32),
    );
    let uniform = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk volume uniform"),
        size: std::mem::size_of::<VolumeUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    shared
        .queue
        .write_buffer(&uniform, 0, bytemuck::bytes_of(&info));
    let bind_group = volume_bind_group(
        shared.device,
        shared.volume_layout,
        &layer_view,
        &uniform,
        &layer_bounds,
        &normal_view,
        shared.shadow_placeholder,
    );
    let mut volume = VolumeGpu {
        bind_group,
        shadow_bind_group: None,
        uniform,
        info,
        instances: 1,
        chunk: Some(ChunkVolumeGpu {
            offset: chunk_offset_buffer,
            bounds: layer_bounds,
            fill_bind_group,
        }),
    };
    regenerate_chunk(shared, &mut volume, chunk, encoder);
    volume
}

/// Points an existing chunk volume at a new world position and refills its
/// textures. The layer bounds are reset first because the generation pass only
/// grows them with atomics; the textures themselves are fully rewritten for
/// every generated layer, so no clear is needed.
pub fn regenerate_chunk(
    shared: &VolumeShared<'_>,
    volume: &mut VolumeGpu,
    chunk: ChunkPos,
    encoder: &mut wgpu::CommandEncoder,
) {
    let state = volume
        .chunk
        .as_ref()
        .expect("regenerate_chunk requires a terrain chunk volume");
    let offset = chunk.world_offset();
    let chunk_offset = ChunkUniform {
        offset: [offset[0] as f32, offset[1] as f32],
        _padding: [0.0; 2],
    };
    shared
        .queue
        .write_buffer(&state.offset, 0, bytemuck::bytes_of(&chunk_offset));
    // Keep the world-space albedo lookup aligned with the chunk's new position.
    volume
        .info
        .set_world_origin([offset[0] as f32, offset[1] as f32]);
    shared
        .queue
        .write_buffer(&volume.uniform, 0, bytemuck::bytes_of(&volume.info));
    let mut initial_bounds = [[0u32; 4]; TERRAIN_LAYERS as usize];
    initial_bounds.fill([CHUNK_SIZE, CHUNK_SIZE, 0, 0]);
    shared
        .queue
        .write_buffer(&state.bounds, 0, bytemuck::bytes_of(&initial_bounds));
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("fill chunk pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(shared.compute_pipeline);
    pass.set_bind_group(0, &state.fill_bind_group, &[]);
    // One invocation per column; the shader walks every generated layer.
    pass.dispatch_workgroups(
        CHUNK_SIZE.div_ceil(super::types::FILL_WORKGROUP_SIZE),
        CHUNK_SIZE.div_ceil(super::types::FILL_WORKGROUP_SIZE),
        1,
    );
}

fn chunk_texture(device: &wgpu::Device) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel chunk layers"),
        size: wgpu::Extent3d {
            width: CHUNK_SIZE,
            height: CHUNK_SIZE,
            depth_or_array_layers: TERRAIN_LAYERS,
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

/// Uploads an object type's generated per-voxel normals as an `Rgba8Snorm`
/// `texture_2d_array`, one texel per local voxel.
fn object_normal_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    template: &voxel25d::objects::ObjectTemplate,
    padded_row_bytes: u32,
) -> wgpu::TextureView {
    let [width, height, layers] = template.size;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("object type normals"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Snorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut data = vec![0u8; (padded_row_bytes * height * layers) as usize];
    for layer in 0..layers {
        for y in 0..height {
            for x in 0..width {
                let index = ((layer * height + y) * width + x) as usize;
                let normal = template.normals[index];
                let dst = ((layer * height + y) * padded_row_bytes + x * 4) as usize;
                data[dst] = normals::snorm8(normal[0]);
                data[dst + 1] = normals::snorm8(normal[1]);
                data[dst + 2] = normals::snorm8(normal[2]);
                data[dst + 3] = 0;
            }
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
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The chunk's per-voxel surface normals, written by the generation compute
/// pass and sampled by the terrain render passes.
fn chunk_normal_texture(device: &wgpu::Device) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel chunk normals"),
        size: wgpu::Extent3d {
            width: CHUNK_SIZE,
            height: CHUNK_SIZE,
            depth_or_array_layers: TERRAIN_LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Snorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}
