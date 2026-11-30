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
fn object_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/objects.wgsl"));
    assert!(entry_points.contains(&"vs_objects".to_string()));
    assert!(entry_points.contains(&"fs_objects".to_string()));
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
        include_str!("../src/shaders/objects.wgsl"),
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
        include_str!("../src/shaders/objects.wgsl"),
        include_str!("../src/shaders/curves.wgsl"),
    ] {
        assert!(source.contains(&expected));
        assert!(source.contains("texture_3d<f32>"));
    }
}

#[test]
fn object_shader_layer_stack_matches_rust() {
    let expected = format!(
        "const WORLD_LAYERS: u32 = {}u;",
        voxel25d::world::WORLD_LAYERS
    );
    assert!(include_str!("../src/shaders/objects.wgsl").contains(&expected));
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
fn ssao_pass_parses_and_validates() {
    let source = include_str!("../src/shaders/ssao.wgsl");
    let entry_points = validate(source);
    assert!(entry_points.contains(&"vs_ssao".to_string()));
    assert!(entry_points.contains(&"fs_ssao".to_string()));
    // The occlusion pass reads the stored depth buffer directly, without a sampler.
    assert!(source.contains("texture_depth_2d"));
    assert!(source.contains("struct SsaoParams"));
}

#[test]
fn ssao_blur_pass_parses_and_validates() {
    let source = include_str!("../src/shaders/ssao_blur.wgsl");
    let entry_points = validate(source);
    assert!(entry_points.contains(&"vs_blur".to_string()));
    assert!(entry_points.contains(&"fs_blur".to_string()));
    assert!(source.contains("struct BlurParams"));
}

#[test]
fn ssao_composite_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/ssao_composite.wgsl"));
    assert!(entry_points.contains(&"vs_composite".to_string()));
    assert!(entry_points.contains(&"fs_composite".to_string()));
}

#[test]
fn blit_pass_parses_and_validates() {
    let entry_points = validate(include_str!("../src/shaders/blit.wgsl"));
    assert!(entry_points.contains(&"vs_blit".to_string()));
    assert!(entry_points.contains(&"fs_blit".to_string()));
}
