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
fn text_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/text.wgsl"));
    assert!(entry_points.contains(&"vs_text".to_string()));
    assert!(entry_points.contains(&"fs_text".to_string()));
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
fn opaque_shader_layer_stack_matches_rust() {
    let expected = format!(
        "const WORLD_LAYERS: u32 = {}u;",
        voxel25d::world::WORLD_LAYERS
    );
    assert!(include_str!("../src/shaders/opaque.wgsl").contains(&expected));
}

#[test]
fn curve_shader_layer_stack_matches_rust() {
    let expected = format!(
        "const WORLD_LAYERS: u32 = {}u;",
        voxel25d::world::WORLD_LAYERS
    );
    assert!(include_str!("../src/shaders/curves.wgsl").contains(&expected));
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
