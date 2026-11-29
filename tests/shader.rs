//! Validates the WGSL without needing a GPU, so shader mistakes are caught by `cargo test`.

use naga::valid::{Capabilities, ValidationFlags, Validator};

#[test]
fn shader_parses_and_validates() {
    let source = include_str!("../src/shader.wgsl");
    let module = naga::front::wgsl::parse_str(source).expect("WGSL parse error");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .expect("WGSL validation error");

    let entry_points: Vec<_> = module
        .entry_points
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert!(entry_points.contains(&"vs_main"));
    assert!(entry_points.contains(&"fs_main"));
    assert!(entry_points.contains(&"vs_transparent"));
    assert!(entry_points.contains(&"fs_transparent"));
}

#[test]
fn rust_and_wgsl_agree_on_palette_size() {
    let source = include_str!("../src/shader.wgsl");
    let slots = voxel25d::world::MATERIAL_SLOTS * 2;
    assert!(source.contains(&format!("array<vec4<f32>, {slots}>")));
}
