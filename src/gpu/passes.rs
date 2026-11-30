use std::collections::HashMap;

use glam::Vec2;
use voxel25d::camera::Camera;
use voxel25d::objects::{ObjectType, ObjectWorld};
use voxel25d::projection::Projection;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, WORLD_LAYERS};

use super::types::{ChunkRender, ObjectTypeGpu};

pub struct TerrainPassContext<'a> {
    pub scene_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub chunks: &'a HashMap<ChunkPos, ChunkRender>,
    pub camera: &'a Camera,
    pub projection: &'a Projection,
    pub viewport: Vec2,
    pub origins: &'a [Vec2; WORLD_LAYERS as usize],
    pub active_layer_count: u32,
}

pub fn opaque_terrain(
    encoder: &mut wgpu::CommandEncoder,
    ctx: &TerrainPassContext,
    pipeline: &wgpu::RenderPipeline,
) -> (usize, usize, u32) {
    let chunks = ctx.chunks;
    let camera = ctx.camera;
    let projection = ctx.projection;
    let viewport = ctx.viewport;
    let origins = ctx.origins;
    let active_layer_count = ctx.active_layer_count;
    let scene_view = ctx.scene_view;
    let depth_view = ctx.depth_view;

    let mut visible_chunks = 0;
    let mut draw_calls = 0;
    let mut instances = 0;
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque layers"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        for (pos, chunk) in chunks {
            if chunk_intersects_viewport(
                *pos,
                camera,
                projection,
                viewport,
                origins,
                active_layer_count,
            ) {
                visible_chunks += 1;
                draw_calls += 1;
                instances += active_layer_count;
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.draw(0..6, 0..active_layer_count);
            }
        }
    }
    (visible_chunks, draw_calls, instances)
}

pub fn opaque_objects(
    encoder: &mut wgpu::CommandEncoder,
    scene_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    globals_bind_group: &wgpu::BindGroup,
    object_types: &std::collections::HashMap<ObjectType, ObjectTypeGpu>,
    objects: &ObjectWorld,
) -> u32 {
    let mut instances = 0;
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque objects"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, globals_bind_group, &[]);
        for kind in ObjectType::all() {
            let count = objects.count_of(kind);
            if count == 0 {
                continue;
            }
            let Some(gpu) = object_types.get(&kind) else {
                continue;
            };
            pass.set_bind_group(1, &gpu.bind_group, &[]);
            let type_instances = (count as u32) * kind.layer_count();
            instances += type_instances;
            pass.draw(0..6, 0..type_instances);
        }
    }
    instances
}

pub fn opaque_curves(
    encoder: &mut wgpu::CommandEncoder,
    scene_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    globals_bind_group: &wgpu::BindGroup,
    voxel_count: usize,
) {
    if voxel_count == 0 {
        return;
    }
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("opaque curves"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: scene_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, globals_bind_group, &[]);
    pass.draw(0..6, 0..voxel_count as u32);
}

pub fn transparent_terrain(
    encoder: &mut wgpu::CommandEncoder,
    ctx: &TerrainPassContext,
    pipeline: &wgpu::RenderPipeline,
) -> (usize, u32) {
    let chunks = ctx.chunks;
    let camera = ctx.camera;
    let projection = ctx.projection;
    let viewport = ctx.viewport;
    let origins = ctx.origins;
    let active_layer_count = ctx.active_layer_count;
    let scene_view = ctx.scene_view;
    let depth_view = ctx.depth_view;

    let mut draw_calls = 0;
    let mut instances = 0;
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("transparent layers"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                // Keep the depth buffer alive for the SSAO pass.
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        for (pos, chunk) in chunks {
            if chunk_intersects_viewport(
                *pos,
                camera,
                projection,
                viewport,
                origins,
                active_layer_count,
            ) {
                draw_calls += 1;
                instances += active_layer_count;
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.draw(0..6, 0..active_layer_count);
            }
        }
    }
    (draw_calls, instances)
}

/// Records one full-screen SSAO stage (raw occlusion, blur axis or composite)
/// into `view`. All stages run after the transparent pass, which preserves the
/// depth buffer they read, and before the blit that reads the final result.
pub fn ssao_stage(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

pub fn blit(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    scene_view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("scene blit"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let _ = scene_view;
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

pub fn text_overlay(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("text overlay"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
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
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn chunk_intersects_viewport(
    pos: ChunkPos,
    camera: &Camera,
    projection: &Projection,
    viewport: Vec2,
    origins: &[Vec2; WORLD_LAYERS as usize],
    active_layer_count: u32,
) -> bool {
    let offset = pos.world_offset();
    let offset = Vec2::new(offset[0] as f32, offset[1] as f32);
    let chunk_size = CHUNK_SIZE as f32;
    for (z, &origin) in origins.iter().enumerate().take(active_layer_count as usize) {
        let Some(scale) = projection.layer_scale(z as f32, camera.zoom()) else {
            continue;
        };
        let origin = origin + offset * scale;
        if origin.x + chunk_size * scale >= 0.0
            && origin.y + chunk_size * scale >= 0.0
            && origin.x <= viewport.x
            && origin.y <= viewport.y
        {
            return true;
        }
    }
    false
}
