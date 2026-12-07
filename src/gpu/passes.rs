use std::collections::HashMap;

use glam::Vec2;
use voxel25d::camera::Camera;
use voxel25d::projection::Projection;
use voxel25d::world::{CHUNK_SIZE, ChunkPos, WORLD_LAYERS};

use super::types::{GrassTemplateGpu, ObjectVolumeGpu, VolumeGpu};

/// Everything the opaque and transparent voxel passes need. Chunks and rotated
/// object volumes are both [`VolumeGpu`]s: the opaque pass draws both into one
/// render pass; the transparent pass draws only the chunks (objects are
/// opaque-only).
pub struct VoxelPassContext<'a> {
    pub scene_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub chunks: &'a HashMap<ChunkPos, VolumeGpu>,
    /// Deterministic chunk draw order (sorted by position). Each chunk's
    /// instance is read from its own reserved slot, not from this index.
    pub chunk_order: &'a [ChunkPos],
    /// One generated rotated cube per placed object, in placement order.
    pub object_volumes: &'a [ObjectVolumeGpu],
    /// Group 0: globals, palette, layer origins, instances, material textures.
    pub globals_bind_group: &'a wgpu::BindGroup,
    pub camera: &'a Camera,
    pub projection: &'a Projection,
    pub viewport: Vec2,
    pub origins: &'a [Vec2; WORLD_LAYERS as usize],
    pub active_layer_count: u32,
}

/// The curve voxel draw folded into the opaque pass. Curves are opaque and use
/// the same colour and depth targets, so drawing them before the pass ends
/// avoids a second render pass and its full-target load/store.
pub struct CurveDraw<'a> {
    pub pipeline: &'a wgpu::RenderPipeline,
    /// Group 0 for the curve pipeline (globals, palette, origins, curve voxels).
    pub globals_bind_group: &'a wgpu::BindGroup,
    /// GPU-written indirect draw arguments. Its instance count is the live voxel
    /// count, so the CPU never has to know how many voxels exist.
    pub indirect: &'a wgpu::Buffer,
}

/// The instanced grass volume draws folded into the opaque pass. Every visible
/// chunk contributes one indirect draw per template; a template's indirect
/// instance count is the number of bunches assigned to it times its layer
/// count, written entirely on the GPU.
pub struct GrassDraw<'a> {
    pub pipeline: &'a wgpu::RenderPipeline,
    /// Group 0 for the grass pipeline (globals, palette, origins, shadow mask,
    /// per-frame grass params).
    pub globals_bind_group: &'a wgpu::BindGroup,
    /// The baked patch templates, in group 1 binding order.
    pub templates: &'a [GrassTemplateGpu],
}

/// What [`opaque_voxels`] drew, mirrored into `RenderProfile`.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpaqueStats {
    pub visible_chunks: usize,
    /// Chunk and object-volume draw calls (the curve draw is reported separately).
    pub draw_calls: usize,
    pub instances: u32,
    /// Grass template draws issued for visible chunks.
    pub grass_draw_calls: usize,
}

/// Draws every opaque voxel volume (terrain chunks then rotated objects) and then
/// the opaque curve voxels into a single render pass, clearing colour and depth
/// first. Curves keep their front-to-back position after terrain and objects,
/// so depth occlusion and tie-breaking are unchanged.
pub fn opaque_voxels(
    encoder: &mut wgpu::CommandEncoder,
    ctx: &VoxelPassContext,
    pipeline: &wgpu::RenderPipeline,
    curve: CurveDraw<'_>,
    grass: Option<GrassDraw<'_>>,
) -> OpaqueStats {
    let mut stats = OpaqueStats::default();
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
            stats.visible_chunks += 1;
            stats.draw_calls += 1;
            stats.instances += volume.quad_instances();
            pass.set_bind_group(1, &volume.bind_group, &[]);
            pass.draw(0..6, 0..volume.quad_instances());
        }

        if let Some(grass) = grass {
            pass.set_pipeline(grass.pipeline);
            pass.set_bind_group(0, grass.globals_bind_group, &[]);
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
                let Some(chunk) = &volume.chunk else {
                    continue;
                };
                pass.set_bind_group(2, &chunk.grass.instance_bind_group, &[]);
                for (index, template) in grass.templates.iter().enumerate() {
                    pass.set_bind_group(1, &template.bind_group, &[]);
                    pass.draw_indirect(&chunk.grass.indirect, (index * 16) as u64);
                    stats.grass_draw_calls += 1;
                }
            }
            // Restore the voxel pipeline and its group 0 before objects/curves.
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, ctx.globals_bind_group, &[]);
        }

        for volume in ctx.object_volumes {
            if volume.draw.instances == 0 {
                continue;
            }
            stats.draw_calls += 1;
            stats.instances += volume.draw.quad_instances();
            pass.set_bind_group(1, &volume.draw.bind_group, &[]);
            pass.draw(0..6, 0..volume.draw.quad_instances());
        }

        pass.set_pipeline(curve.pipeline);
        pass.set_bind_group(0, curve.globals_bind_group, &[]);
        pass.draw_indirect(curve.indirect, 0);
    }
    stats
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

/// The retained text draw: the debug panel background plus every glyph quad.
pub struct TextDraw<'a> {
    pub panel_pipeline: &'a wgpu::RenderPipeline,
    pub text_pipeline: &'a wgpu::RenderPipeline,
    pub bind_group: &'a wgpu::BindGroup,
    pub has_panel: bool,
    pub instances: u32,
}

/// Draws the optional frame graph and the retained text overlay over the
/// already-composited frame in one pass. Both are colour-only, blend-enabled
/// draws into the same surface view, so combining them avoids a second
/// full-surface load/store. The graph shader discards outside its panel and the
/// text shader clips each glyph, so ordering between them is only visual.
pub fn overlays(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    graph: Option<(&wgpu::RenderPipeline, &wgpu::BindGroup)>,
    text: Option<TextDraw<'_>>,
) {
    if graph.is_none() && text.is_none() {
        return;
    }
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("overlays"),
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
    if let Some((pipeline, bind_group)) = graph {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    if let Some(text) = text {
        pass.set_pipeline(text.panel_pipeline);
        pass.set_bind_group(0, text.bind_group, &[]);
        if text.has_panel {
            pass.draw(0..3, 0..1);
        }
        if text.instances > 0 {
            pass.set_pipeline(text.text_pipeline);
            pass.draw(0..6, 0..text.instances);
        }
    }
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
    /// Indirect dispatch arguments for the curve scatter.
    pub curve_indirect: &'a wgpu::Buffer,
    /// One generated rotated cube per placed object, in placement order.
    pub object_volumes: &'a [ObjectVolumeGpu],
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
    pass.set_pipeline(curve_pipeline);
    // The curve rasteriser published ceil(voxel_count / 64) here.
    pass.dispatch_workgroups_indirect(ctx.curve_indirect, 16);
    pass.set_pipeline(object_pipeline);
    pass.set_bind_group(1, ctx.instances_bind_group, &[]);
    for volume in ctx.object_volumes {
        let Some(bind_group) = &volume.draw.shadow_bind_group else {
            continue;
        };
        if volume.draw.instances == 0 {
            continue;
        }
        let columns = volume.draw.info.size[0] * volume.draw.info.size[1];
        let voxels = columns * volume.draw.info.layer_count;
        let groups = voxels.div_ceil(SHADOW_WORKGROUP_SIZE);
        pass.set_bind_group(2, bind_group, &[]);
        pass.dispatch_workgroups(groups, volume.draw.instances, 1);
    }
}

/// Copies the finished world-space shadow result into every object's local
/// shadow volume. Runs after the last ray batch. Each solid template voxel is
/// resolved to the destination texel the rotation pass sampled it from at the
/// pose the rebuild scattered its casters with, and that world result bit is
/// stored in the template texel the draw pass samples.
pub fn shadow_harvest_objects(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    ctx: &ShadowPassContext,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("shadow harvest objects"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, ctx.bind_group, &[]);
    for volume in ctx.object_volumes {
        let [width, height, layers] = volume.kind.dimensions();
        let voxels = width * height * layers;
        if voxels == 0 {
            continue;
        }
        let groups = voxels.div_ceil(SHADOW_WORKGROUP_SIZE);
        pass.set_bind_group(1, &volume.harvest_bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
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
