use std::collections::HashMap;

use glam::Vec2;
use voxel25d::camera::Camera;
use voxel25d::objects::ObjectType;
use voxel25d::projection::Projection;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, WORLD_LAYERS};

use super::types::VolumeGpu;

/// Everything the opaque and transparent voxel passes need. Chunks and object
/// types are both [`VolumeGpu`]s: the opaque pass draws both into one render
/// pass; the transparent pass draws only the chunks (objects are opaque-only).
pub struct VoxelPassContext<'a> {
    pub scene_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub chunks: &'a HashMap<ChunkPos, VolumeGpu>,
    /// Deterministic chunk draw order; also the order chunks are laid out in the
    /// shared instance array, so draws and volumes stay in sync.
    pub chunk_order: &'a [ChunkPos],
    pub object_types: &'a HashMap<ObjectType, VolumeGpu>,
    /// Group 0: globals, palette, layer origins, instances, material textures.
    pub globals_bind_group: &'a wgpu::BindGroup,
    pub camera: &'a Camera,
    pub projection: &'a Projection,
    pub viewport: Vec2,
    pub origins: &'a [Vec2; WORLD_LAYERS as usize],
    pub active_layer_count: u32,
}

/// Draws every opaque voxel volume (terrain chunks then object types) into a
/// single render pass, clearing colour and depth first. Returns the visible
/// chunk count, draw-call count and total instance count.
pub fn opaque_voxels(
    encoder: &mut wgpu::CommandEncoder,
    ctx: &VoxelPassContext,
    pipeline: &wgpu::RenderPipeline,
) -> (usize, usize, u32) {
    let mut visible_chunks = 0;
    let mut draw_calls = 0;
    let mut instances = 0;
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque voxels"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.depth_view,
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
        pass.set_bind_group(0, ctx.globals_bind_group, &[]);

        // Terrain chunks first, front-to-back within each volume. Object types
        // are drawn afterwards, so the depth bias lets an object win a same-layer
        // tie against terrain while still losing to any nearer layer.
        for &pos in ctx.chunk_order {
            let Some(volume) = ctx.chunks.get(&pos) else {
                continue;
            };
            if !chunk_intersects_viewport(
                pos,
                ctx.camera,
                ctx.projection,
                ctx.viewport,
                ctx.origins,
                ctx.active_layer_count,
            ) {
                continue;
            }
            visible_chunks += 1;
            draw_calls += 1;
            instances += volume.quad_instances();
            pass.set_bind_group(1, &volume.bind_group, &[]);
            pass.draw(0..6, 0..volume.quad_instances());
        }

        for kind in ObjectType::all() {
            let Some(volume) = ctx.object_types.get(&kind) else {
                continue;
            };
            if volume.instances == 0 {
                continue;
            }
            draw_calls += 1;
            instances += volume.quad_instances();
            pass.set_bind_group(1, &volume.bind_group, &[]);
            pass.draw(0..6, 0..volume.quad_instances());
        }
    }
    (visible_chunks, draw_calls, instances)
}

/// Draws the translucent materials of every visible chunk, back-to-front, into
/// the depth buffer left by [`opaque_voxels`]. Objects are opaque-only, so only
/// chunk volumes are drawn here.
pub fn transparent_voxels(
    encoder: &mut wgpu::CommandEncoder,
    ctx: &VoxelPassContext,
    pipeline: &wgpu::RenderPipeline,
) -> (usize, u32) {
    let mut draw_calls = 0;
    let mut instances = 0;
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("transparent voxels"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, ctx.globals_bind_group, &[]);
        for &pos in ctx.chunk_order {
            let Some(volume) = ctx.chunks.get(&pos) else {
                continue;
            };
            if !chunk_intersects_viewport(
                pos,
                ctx.camera,
                ctx.projection,
                ctx.viewport,
                ctx.origins,
                ctx.active_layer_count,
            ) {
                continue;
            }
            draw_calls += 1;
            instances += volume.quad_instances();
            pass.set_bind_group(1, &volume.bind_group, &[]);
            pass.draw(0..6, 0..volume.quad_instances());
        }
    }
    (draw_calls, instances)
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

/// Draws the debug panel background and every retained text line in one pass.
/// The panel triangle is skipped when `has_panel` is false, and the glyph draw
/// when `instances` is 0.
pub fn ui_overlay(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    panel_pipeline: &wgpu::RenderPipeline,
    text_pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    has_panel: bool,
    instances: u32,
) {
    if !has_panel && instances == 0 {
        return;
    }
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
    pass.set_bind_group(0, bind_group, &[]);
    if has_panel {
        pass.set_pipeline(panel_pipeline);
        pass.draw(0..3, 0..1);
    }
    if instances > 0 {
        pass.set_pipeline(text_pipeline);
        pass.draw(0..6, 0..instances);
    }
}

/// Draws the frame-time graph over the already-composited frame. The shader
/// discards everything outside its viewport-placed panel.
pub fn graph_overlay(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("frame graph overlay"),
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

/// Compute state for the per-voxel shadow passes. `bind_group` is group 0
/// (scene bitmask, grid parameters, curve voxels) shared by every entry point.
pub struct ShadowPassContext<'a> {
    pub bind_group: &'a wgpu::BindGroup,
    /// Words per bitmask section (casters or shadow result).
    pub words_per_section: u32,
    pub curve_voxel_count: usize,
    pub object_types: &'a HashMap<ObjectType, VolumeGpu>,
    /// Group 1 of the object scatter entry point.
    pub instances_bind_group: &'a wgpu::BindGroup,
}

/// Invocations per workgroup in every shadow compute entry point. Mirrors
/// `@workgroup_size(64)` in `shadows.wgsl`.
const SHADOW_WORKGROUP_SIZE: u32 = 64;

/// Clears the caster and shadow bitmask sections. Runs before any scattering so
/// a scatter cannot race the clear.
pub fn shadow_clear(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    ctx: &ShadowPassContext,
) {
    let words = ctx.words_per_section * 2;
    let groups = words.div_ceil(SHADOW_WORKGROUP_SIZE);
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("shadow clear"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, ctx.bind_group, &[]);
    pass.dispatch_workgroups(groups, 1, 1);
}

/// Clears only the shadow-result section before re-tracing rays for a new sun
/// direction. The caster bitmask is left intact.
pub fn shadow_clear_result(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    words_per_section: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("shadow clear result"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(words_per_section.div_ceil(SHADOW_WORKGROUP_SIZE), 1, 1);
}

/// Builds the analytic terrain caster bits for `[start, start + count)` linear
/// columns. The range is uploaded once per batch through `ShadowBatch`, so the
/// dispatch only covers the columns this frame can afford.
pub fn shadow_build_terrain_batch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    ctx: &ShadowPassContext,
    count: u32,
) {
    if count == 0 {
        return;
    }
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("shadow terrain batch"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, ctx.bind_group, &[]);
    pass.dispatch_workgroups(count.div_ceil(SHADOW_WORKGROUP_SIZE), 1, 1);
}

/// Scatters opaque curve and object voxels into the caster section. These are
/// independent atomic-OR writes, so they share one pass; the following ray pass
/// sees the complete scene. This is a single small pass per rebuild rather than
/// a batched one because its cost is proportional to placed voxels, not to the
/// grid area the per-frame budget controls.
pub fn shadow_scatter_scene(
    encoder: &mut wgpu::CommandEncoder,
    curve_pipeline: &wgpu::ComputePipeline,
    object_pipeline: &wgpu::ComputePipeline,
    ctx: &ShadowPassContext,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("shadow scatter scene"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, ctx.bind_group, &[]);
    if ctx.curve_voxel_count > 0 {
        pass.set_pipeline(curve_pipeline);
        let groups = (ctx.curve_voxel_count as u32).div_ceil(SHADOW_WORKGROUP_SIZE);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    pass.set_pipeline(object_pipeline);
    pass.set_bind_group(1, ctx.instances_bind_group, &[]);
    for volume in ctx.object_types.values() {
        let Some(bind_group) = &volume.shadow_bind_group else {
            continue;
        };
        if volume.instances == 0 {
            continue;
        }
        let columns = volume.info.size[0] * volume.info.size[1];
        let voxels = columns * volume.info.layer_count;
        let groups = voxels.div_ceil(SHADOW_WORKGROUP_SIZE);
        pass.set_bind_group(2, bind_group, &[]);
        pass.dispatch_workgroups(groups, volume.instances, 1);
    }
}

/// Casts one sun ray per grid column in `[start, start + count)` after the
/// caster section is complete. A batch is independent because each invocation
/// writes only its own column's result bits.
pub fn shadow_rays_batch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    count: u32,
) {
    if count == 0 {
        return;
    }
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("shadow rays batch"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(count.div_ceil(SHADOW_WORKGROUP_SIZE), 1, 1);
}
