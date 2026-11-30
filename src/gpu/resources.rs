use voxel25d::objects::ObjectType;
use voxel25d::textures::TextureSet;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, WORLD_LAYERS};

use super::types::{
    ChunkRender, ChunkShared, ChunkUniform, CurveVoxelGpu, ObjectInstanceGpu, ObjectTypeGpu,
    ObjectTypeUniform,
};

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
            // Sampled by the SSAO pass after the scene passes finish.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// A half-resolution colour target that can be rendered to and sampled from.
pub fn color_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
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

pub fn scene_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene blit bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub fn ssao_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    depth: &wgpu::TextureView,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssao bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

pub fn ssao_blur_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ao: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssao blur bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(ao),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

pub fn ssao_composite_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene: &wgpu::TextureView,
    ao: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssao composite bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(ao),
            },
        ],
    })
}

pub fn object_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object instances"),
        size: (capacity * std::mem::size_of::<ObjectInstanceGpu>()) as u64,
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

pub fn object_globals_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    origins: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    material_textures: &wgpu::TextureView,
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
        ],
    })
}

pub fn object_type_gpu(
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
    let bounds = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object layer bounds"),
        size: (layers as u64) * std::mem::size_of::<[u32; 4]>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&bounds, 0, bytemuck::cast_slice(&template.bounds));
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object type uniform"),
        size: std::mem::size_of::<ObjectTypeUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &uniform,
        0,
        bytemuck::bytes_of(&ObjectTypeUniform {
            object_start: 0,
            layer_count: layers,
            size: [width, height],
        }),
    );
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
                resource: bounds.as_entire_binding(),
            },
        ],
    });
    ObjectTypeGpu {
        bind_group,
        uniform,
    }
}

pub fn chunk(shared: &ChunkShared<'_>, chunk: ChunkPos) -> ChunkRender {
    let layer_view = chunk_texture(shared.device);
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
    let layer_bounds = shared.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk layer bounds"),
        size: (WORLD_LAYERS as u64) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut initial_bounds = [[0u32; 4]; WORLD_LAYERS as usize];
    initial_bounds.fill([CHUNK_SIZE, CHUNK_SIZE, 0, 0]);
    shared
        .queue
        .write_buffer(&layer_bounds, 0, bytemuck::bytes_of(&initial_bounds));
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
            CHUNK_SIZE.div_ceil(super::types::FILL_WORKGROUP_SIZE),
            CHUNK_SIZE.div_ceil(super::types::FILL_WORKGROUP_SIZE),
            voxel25d::world::MAX_TERRAIN_HEIGHT + 1,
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
                resource: layer_bounds.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: shared.layer_origins_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: chunk_offset_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(shared.material_texture_view),
            },
        ],
    });
    ChunkRender { bind_group }
}

fn chunk_texture(device: &wgpu::Device) -> wgpu::TextureView {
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
