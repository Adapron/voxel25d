//! Validates the WGSL without needing a GPU, so shader mistakes are caught by `cargo test`.
//!
//! Each render pass lives in its own WGSL module (WGSL has no `#include`), so every
//! module is parsed and naga-validated independently.

use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Parses and naga-validates one WGSL module, returning its entry-point names.
fn validate(source: &str) -> Vec<String> {
    let module = naga::front::wgsl::parse_str(source).expect("WGSL parse error");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .expect("WGSL validation error");
    module.entry_points.iter().map(|e| e.name.clone()).collect()
}

#[test]
fn opaque_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/opaque.wgsl"));
    assert!(entry_points.contains(&"vs_main".to_string()));
    assert!(entry_points.contains(&"fs_main".to_string()));
}

#[test]
fn transparent_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/transparent.wgsl"));
    assert!(entry_points.contains(&"vs_transparent".to_string()));
    assert!(entry_points.contains(&"fs_transparent".to_string()));
}

#[test]
fn curve_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/curves.wgsl"));
    assert!(entry_points.contains(&"vs_curves".to_string()));
    assert!(entry_points.contains(&"fs_curves".to_string()));
}

#[test]
fn curve_raster_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/curves_raster.wgsl"));
    for entry in [
        "cs_clear_curve_keys",
        "cs_rasterize_curves",
        "cs_curve_indirect",
    ] {
        assert!(entry_points.contains(&entry.to_string()), "missing {entry}");
    }
    let source = include_str!("../src/shaders/curves_raster.wgsl");
    // The CPU only supplies control points; the spline, disc stamping and
    // dedup all live in the shader.
    assert!(source.contains("fn bspline_point("));
    assert!(source.contains("fn sample_at("));
    assert!(source.contains("fn emit_disc("));
    assert!(source.contains("var<storage, read_write> keys: array<atomic<u32>>;"));
    assert!(source.contains("let previous = atomicCompareExchangeWeak("));
    assert!(source.contains("var<storage, read_write> voxels: array<CurveVoxel>;"));
    assert!(source.contains(&format!(
        "const SAMPLES_PER_SEGMENT: u32 = {}u;",
        voxel25d::curves::SAMPLES_PER_SEGMENT
    )));
    assert!(source.contains("shadow_lit("));
    assert!(source.contains("record.lit = shadow_lit("));
    // The live voxel count never reaches the CPU: it is published as indirect
    // draw and dispatch arguments.
    assert!(source.contains("indirect[1] = count;"));
    assert!(source.contains("indirect[4] = (count + 63u) / 64u;"));
}

#[test]
fn leaf_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/leaves.wgsl"));
    assert!(entry_points.contains(&"vs_leaves".to_string()));
    assert!(entry_points.contains(&"fs_leaves".to_string()));
    let source = include_str!("../src/shaders/leaves.wgsl");
    // Leaves are instanced pixel-art cards generated on the GPU, drawn
    // indirectly on the same integer layer grid as the voxel passes.
    assert!(source.contains("var<storage, read> leaves: array<LeafInstance>;"));
    assert!(source.contains("let voxel = vec3<i32>(round(leaf.position));"));
    assert!(source.contains(&format!(
        "const LEAF_WIDTH: i32 = {};",
        voxel25d::curves::LEAF_CARD_WIDTH
    )));
    assert!(source.contains(&format!(
        "const LEAF_HEIGHT: i32 = {};",
        voxel25d::curves::LEAF_CARD_HEIGHT
    )));
    assert!(source.contains("let half = vec2<i32>(width / 2, height / 2);"));
    assert!(source.contains("out.uv = corner;"));
    assert!(source.contains("const LEAF_MASK_UPRIGHT: u32 = 0x2FFAu;"));
    assert!(source.contains("const LEAF_MASK_SIDEWAYS: u32 = 0x3BEEu;"));
    assert!(source.contains("discard;"));
    assert!(source.contains("fn shadow_lit("));
}

#[test]
fn leaf_generator_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/leaves_generate.wgsl"));
    for entry in ["cs_generate_leaves", "cs_leaf_indirect"] {
        assert!(entry_points.contains(&entry.to_string()), "missing {entry}");
    }
    let source = include_str!("../src/shaders/leaves_generate.wgsl");
    // The CPU supplies control points and budgets; the GPU evaluates the
    // spline, scatters leaves deterministically and publishes the draw count.
    assert!(source.contains("fn bspline_point("));
    assert!(source.contains("fn random01("));
    assert!(source.contains("var<storage, read_write> leaves: array<LeafInstance>;"));
    assert!(source.contains("indirect[1] = count;"));
    assert!(
        source.contains(
            "let snapped = vec3<f32>(round(centre.x), round(centre.y), round(centre.z));"
        )
    );
    assert!(source.contains("record.position = snapped;"));
    assert!(source.contains("record.variant = min(u32(random01(index, 67u, seed) * 4.0), 3u);"));
    assert!(source.contains("record.normal = vec3<f32>(0.0, 0.0, 1.0);"));
}

#[test]
fn text_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/text.wgsl"));
    for entry in ["vs_text", "fs_text", "vs_panel", "fs_panel"] {
        assert!(entry_points.contains(&entry.to_string()), "missing {entry}");
    }
    let source = include_str!("../src/shaders/text.wgsl");
    // Placement and clipping come from the viewport and per-glyph clip rect.
    assert!(source.contains("var<uniform> params: TextParams;"));
    assert!(source.contains("viewport: vec2<f32>"));
    assert!(source.contains("var<storage, read> glyphs: array<GlyphInstance>;"));
    assert!(source.contains("clip: vec4<f32>"));
    assert!(!source.contains("1279"));
    assert!(!source.contains("719"));
}

#[test]
fn graph_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/graph.wgsl"));
    assert!(entry_points.contains(&"vs_graph".to_string()));
    assert!(entry_points.contains(&"fs_graph".to_string()));
    // The panel must be placed from the viewport uniform, not a hardcoded size.
    let source = include_str!("../src/shaders/graph.wgsl");
    assert!(source.contains("var<uniform> params: GraphParams;"));
    assert!(source.contains("viewport: vec2<f32>"));
    assert!(source.contains("var<storage, read> samples: array<GraphSample>;"));
    // All labels are drawn by the shared text renderer now; no bitmap font or
    // packed character tables may remain in this shader.
    for removed in [
        "glyph_bits",
        "glyph_hit",
        "text_hit",
        "label_hit",
        "legend_lo",
        "legend_char",
        "TEXT_SCALE",
    ] {
        assert!(!source.contains(removed), "{removed} must be removed");
    }
    // The Rust layout must agree with the shader's legend geometry.
    assert!(source.contains("const LEGEND_ROW_H: f32 = 15.0;"));
}

#[test]
fn terrain_compute_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/terrain.wgsl"));
    assert!(entry_points.contains(&"cs_fill".to_string()));
}

#[test]
fn rust_and_wgsl_agree_on_palette_size() {
    let slots = voxel25d::world::MATERIAL_SLOTS;
    let expected = format!("array<vec4<f32>, {slots}>");
    for source in [
        include_str!("../src/shaders/opaque.wgsl"),
        include_str!("../src/shaders/transparent.wgsl"),
        include_str!("../src/shaders/curves.wgsl"),
    ] {
        assert!(source.contains(&expected));
    }
}

#[test]
fn rust_and_wgsl_agree_on_material_texture_size() {
    let expected = format!(
        "const TEXTURE_SIZE: u32 = {}u;",
        voxel25d::textures::MATERIAL_TEXTURE_SIZE
    );
    for source in [
        include_str!("../src/shaders/opaque.wgsl"),
        include_str!("../src/shaders/transparent.wgsl"),
        include_str!("../src/shaders/curves.wgsl"),
    ] {
        assert!(source.contains(&expected));
        assert!(source.contains("texture_3d<f32>"));
    }
}

#[test]
fn albedo_is_sampled_in_local_space() {
    // A rigid volume maps the drawn voxel back into its own texture space, so
    // translating or rotating a placed object cannot slide its texture.
    for source in [
        include_str!("../src/shaders/opaque.wgsl"),
        include_str!("../src/shaders/transparent.wgsl"),
    ] {
        assert!(source.contains("fn texture_coord("));
        assert!(source.contains("inverse: array<vec4<f32>, 3>"));
        assert!(source.contains("volume.inverse"));
        assert!(source.contains("volume.source_half"));
        assert!(source.contains("volume.dest_half"));
        assert!(source.contains("volume.texture_origin"));
    }

    // Curves carry their own control-point-relative coordinate instead of
    // sampling the world position.
    let curves = include_str!("../src/shaders/curves.wgsl");
    assert!(curves.contains("texture: vec3<i32>"));
    assert!(curves.contains("out.texture = voxel.texture;"));
    assert!(curves.contains("positive_mod(in.texture.x, size)"));

    // The shadow caster pass reads the same buffer, so its record must keep the
    // same stride.
    assert!(include_str!("../src/shaders/shadows.wgsl").contains("texture: vec3<i32>"));
}

#[test]
fn every_layer_shader_agrees_on_the_stack_height() {
    let expected = format!(
        "const WORLD_LAYERS: u32 = {}u;",
        voxel25d::world::WORLD_LAYERS
    );
    for (name, source) in [
        ("opaque", include_str!("../src/shaders/opaque.wgsl")),
        (
            "transparent",
            include_str!("../src/shaders/transparent.wgsl"),
        ),
        ("curves", include_str!("../src/shaders/curves.wgsl")),
        (
            "curves_raster",
            include_str!("../src/shaders/curves_raster.wgsl"),
        ),
        ("leaves", include_str!("../src/shaders/leaves.wgsl")),
        (
            "leaves_generate",
            include_str!("../src/shaders/leaves_generate.wgsl"),
        ),
        ("shadows", include_str!("../src/shaders/shadows.wgsl")),
        (
            "shadows_harvest",
            include_str!("../src/shaders/shadows_harvest.wgsl"),
        ),
        (
            "shadows_objects",
            include_str!("../src/shaders/shadows_objects.wgsl"),
        ),
    ] {
        assert!(
            source.contains(&expected),
            "{name} disagrees on WORLD_LAYERS"
        );
    }
}

#[test]
fn voxel_shaders_pack_the_layer_origin_table() {
    // Each uniform slot holds two layer origins, so the array length follows
    // the layer stack instead of a hardcoded count.
    let expected = format!(
        "layer_origins: array<vec4<f32>, {}>",
        voxel25d::projection::LAYER_ORIGIN_SLOTS
    );
    for (name, source) in [
        ("opaque", include_str!("../src/shaders/opaque.wgsl")),
        (
            "transparent",
            include_str!("../src/shaders/transparent.wgsl"),
        ),
        ("curves", include_str!("../src/shaders/curves.wgsl")),
        ("leaves", include_str!("../src/shaders/leaves.wgsl")),
    ] {
        assert!(source.contains(&expected), "{name} origin table mismatch");
    }
}

#[test]
fn terrain_generates_only_the_terrain_layers() {
    // Chunks stay as tall as the terrain even when the renderable stack grows.
    let layers = voxel25d::world::TERRAIN_LAYERS;
    assert_eq!(layers, voxel25d::world::MAX_TERRAIN_HEIGHT + 1);
    assert!(layers < voxel25d::world::WORLD_LAYERS);

    let terrain = include_str!("../src/shaders/terrain.wgsl");
    assert!(terrain.contains(&format!("const GENERATED_LAYERS: u32 = {layers}u;")));
    // The chunk bounds table is runtime-sized, so its length comes from the
    // allocated buffer rather than a hardcoded layer count.
    assert!(terrain.contains("var<storage, read_write> bounds: array<atomic<u32>>;"));
}

#[test]
fn blit_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/blit.wgsl"));
    assert!(entry_points.contains(&"vs_blit".to_string()));
    assert!(entry_points.contains(&"fs_blit".to_string()));
}

#[test]
fn voxel_passes_share_the_volume_bindings() {
    // The opaque and transparent passes declare the same group 0 / group 1
    // bindings, so a single set of chunk and object-type bind groups drives both
    // pipelines. A chunk is just a volume with one instance.
    for source in [
        include_str!("../src/shaders/opaque.wgsl"),
        include_str!("../src/shaders/transparent.wgsl"),
    ] {
        assert!(source.contains("var<storage, read> instances: array<VoxelInstance>;"));
        assert!(source.contains("var volume_layers: texture_2d_array<u32>;"));
        assert!(source.contains("var<uniform> volume: VolumeInfo;"));
        assert!(source.contains("var<storage, read> volume_bounds: array<vec4<u32>>;"));
        assert!(source.contains("var volume_normals: texture_2d_array<f32>;"));
    }
}

#[test]
fn render_passes_share_the_lighting_uniforms() {
    // Globals is duplicated per pass (WGSL has no `#include`), so every render
    // pass must agree on the normal-overlay flag and the sun direction.
    for source in [
        include_str!("../src/shaders/opaque.wgsl"),
        include_str!("../src/shaders/transparent.wgsl"),
        include_str!("../src/shaders/curves.wgsl"),
        include_str!("../src/shaders/leaves.wgsl"),
    ] {
        assert!(source.contains("show_normals: u32"));
        assert!(source.contains("sun_direction: vec3<f32>"));
        assert!(source.contains("fn shade("));
    }
}

#[test]
fn terrain_generator_writes_normals() {
    let source = include_str!("../src/shaders/terrain.wgsl");
    assert!(source.contains("texture_storage_2d_array<rgba8snorm, write>"));
    assert!(source.contains("chunk_normals"));
    // The generated layer count must match the CPU cull height.
    let expected = format!(
        "const GENERATED_LAYERS: u32 = {}u;",
        voxel25d::world::MAX_TERRAIN_HEIGHT + 1
    );
    assert!(source.contains(&expected));
}

#[test]
fn shadow_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/shadows.wgsl"));
    assert!(entry_points.contains(&"cs_clear_scene".to_string()));
    assert!(entry_points.contains(&"cs_clear_shadow".to_string()));
    assert!(entry_points.contains(&"cs_build_terrain".to_string()));
    assert!(entry_points.contains(&"cs_scatter_curves".to_string()));
    assert!(entry_points.contains(&"cs_shadow".to_string()));
}

#[test]
fn shadow_column_passes_read_the_batch_uniform() {
    // The CPU splits a rebuild into column batches; both per-column entry points
    // must honour the uploaded range and use a 1D workgroup so a partial final
    // batch has no padding.
    let source = include_str!("../src/shaders/shadows.wgsl");
    assert!(source.contains("var<uniform> batch: ShadowBatch;"));
    assert!(source.contains("batch.start"));
    assert!(source.contains("batch.count"));
    for entry in ["cs_build_terrain", "cs_shadow"] {
        let marker = format!("fn {entry}(");
        let start = source.find(&marker).expect("entry point exists");
        let signature = &source[start - 64..start];
        assert!(
            signature.contains("@workgroup_size(64)"),
            "{entry} must use a 64-wide 1D workgroup"
        );
    }
}

#[test]
fn shadow_object_scatter_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/shadows_objects.wgsl"));
    assert!(entry_points.contains(&"cs_scatter_objects".to_string()));
}

#[test]
fn objects_store_shadows_in_local_space() {
    // Objects receive shadows through a per-object volume in their template
    // space, so a moved object keeps its previous shadows until the next
    // harvest instead of sampling uninitialised world bits.
    let opaque = include_str!("../src/shaders/opaque.wgsl");
    assert!(opaque.contains("var volume_shadow: texture_2d_array<u32>;"));
    assert!(opaque.contains("fn local_shadowed("));
    assert!(opaque.contains("volume.local_shadow"));
    assert!(opaque.contains("shade_lit(normal, albedo, !local_shadowed(local, in.local_layer))"));
    // A per-object flag can disable shadow reception: the tri-state selector
    // falls back to fully lit shading while keeping the normal-based sun term.
    assert!(opaque.contains("const SHADOW_SOURCE_NONE: u32 = 2u;"));
    assert!(opaque.contains("volume.local_shadow == SHADOW_SOURCE_NONE"));
    assert!(opaque.contains("shade_lit(normal, albedo, true)"));

    // The harvest resolves the exact destination texel the rotate pass sampled
    // each solid template voxel from, then copies the world result bit into that
    // template voxel.
    let entry_points = validate(include_str!("../src/shaders/shadows_harvest.wgsl"));
    assert!(entry_points.contains(&"cs_harvest_objects".to_string()));
    let harvest = include_str!("../src/shaders/shadows_harvest.wgsl");
    assert!(harvest.contains("fn dest_cell("));
    assert!(harvest.contains("fn template_cell("));
    assert!(harvest.contains("rotate.forward"));
    assert!(harvest.contains("rotate.inverse"));
    assert!(harvest.contains("var local_shadow: texture_storage_2d_array<r32uint, write>;"));
    assert!(harvest.contains("words_per_section()"));
    assert!(harvest.contains("let caster = atomicLoad"));
}

#[test]
fn object_rotation_compute_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/rotate.wgsl"));
    assert!(entry_points.contains(&"cs_rotate".to_string()));
    let source = include_str!("../src/shaders/rotate.wgsl");
    // The destination volume must be written, read back by the draw path, and
    // its per-layer bounds accumulated with atomics.
    assert!(source.contains("texture_storage_2d_array<r32uint, write>"));
    assert!(source.contains("texture_storage_2d_array<rgba8snorm, write>"));
    assert!(source.contains("var<storage, read_write> bounds: array<atomic<u32>>;"));
    assert!(source.contains("var source_layers: texture_2d_array<u32>;"));
    assert!(source.contains("var source_normals: texture_2d_array<f32>;"));
    // One invocation per destination voxel, with the same 64-wide workgroup the
    // CPU uses to compute the dispatch size.
    assert!(source.contains("@workgroup_size(64)"));
}

#[test]
fn shadow_shaders_agree_with_rust_constants() {
    let expected_layers = format!(
        "const WORLD_LAYERS: u32 = {}u;",
        voxel25d::world::WORLD_LAYERS
    );
    assert!(include_str!("../src/shaders/shadows.wgsl").contains(&expected_layers));
    assert!(include_str!("../src/shaders/shadows_objects.wgsl").contains(&expected_layers));

    let source = include_str!("../src/shaders/shadows.wgsl");
    assert!(source.contains(&format!(
        "const MAX_HEIGHT: f32 = {:.1};",
        voxel25d::world::MAX_TERRAIN_HEIGHT as f32
    )));
    assert!(source.contains(&format!(
        "const GENERATED_LAYERS: u32 = {}u;",
        voxel25d::world::MAX_TERRAIN_HEIGHT + 1
    )));
    assert!(source.contains(&format!(
        "const BITS_PER_WORD: u32 = {}u;",
        voxel25d::shadows::SHADOW_BITS_PER_WORD
    )));
    // Both terrain shaders define the water level as `MAX_HEIGHT / 3`.
    assert!(source.contains("const WATER_LEVEL: f32 = MAX_HEIGHT / 3.0;"));
    assert!(source.contains(&format!(
        "const MAX_DISTANCE: f32 = {:.1};",
        voxel25d::shadows::SHADOW_MAX_DISTANCE
    )));
}

#[test]
fn render_passes_sample_the_per_voxel_shadow_mask() {
    // Terrain still samples the shared world-space mask once per voxel.
    let opaque = include_str!("../src/shaders/opaque.wgsl");
    assert!(opaque.contains("var<storage, read> shadow_scene: array<u32>;"));
    assert!(opaque.contains("var<uniform> shadow_params: ShadowParams;"));
    assert!(opaque.contains("fn shadowed(world: vec3<i32>) -> bool"));
    assert!(opaque.contains("fn shade(normal: vec3<f32>, albedo: vec3<f32>, world: vec3<i32>)"));
}

#[test]
fn curves_carry_a_gpu_computed_shadow_bit() {
    // Voxels are generated and shaded on the GPU: the draw pass reads the
    // rasteriser's per-voxel bit and never indexes a CPU-managed slot buffer.
    let curves = include_str!("../src/shaders/curves.wgsl");
    assert!(curves.contains("lit: u32"));
    assert!(curves.contains("out.lit = voxel.lit;"));
    assert!(curves.contains("let lit = in.lit != 0u;"));
    assert!(!curves.contains("curve_shadows"));
    assert!(!curves.contains("shadow_slot"));
    assert!(!curves.contains("shadow_scene"));

    let raster = include_str!("../src/shaders/curves_raster.wgsl");
    assert!(raster.contains("fn shadow_lit("));
    assert!(raster.contains("shadow_scene[words_per_section()"));

    // The shadow caster scatter reads the same GPU voxel buffer and stops at the
    // published live count.
    let shadows = include_str!("../src/shaders/shadows.wgsl");
    assert!(shadows.contains("var<storage, read> curve_count: array<u32>;"));
    assert!(shadows.contains("gid.x >= curve_count[0]"));
    assert!(!shadows.contains("shadow_slot"));

    // Curves are no longer harvested through a per-voxel CPU slot map.
    let harvest = include_str!("../src/shaders/shadows_harvest.wgsl");
    assert!(!harvest.contains("cs_harvest_curves"));
    assert!(!harvest.contains("curve_shadows"));
}

#[test]
fn shadow_rays_are_traced_against_terrain_and_object_bits() {
    let source = include_str!("../src/shaders/shadows.wgsl");
    // DDA step and both caster sources must be present.
    assert!(source.contains("fn sun_blocked(start: vec3<f32>) -> bool"));
    assert!(source.contains("fn terrain_occludes("));
    assert!(source.contains("caster_bit("));
    // Terrain constants must match the generator.
    let terrain = include_str!("../src/shaders/terrain.wgsl");
    assert!(terrain.contains("const MAX_HEIGHT: f32 = 60.0;"));
    assert!(source.contains("const MAX_HEIGHT: f32 = 60.0;"));
    assert!(terrain.contains("const NOISE_FREQUENCY: f32 = 0.025;"));
    assert!(source.contains("const NOISE_FREQUENCY: f32 = 0.025;"));
}
