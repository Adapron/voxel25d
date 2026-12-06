# Repository Ownership Map

This is a small single-maintainer prototype unless maintainers are later added to repository settings.

| Area | Primary responsibility |
|---|---|
| Architecture and release policy | Repository maintainers |
| Camera and projection | Owners of `src/camera.rs` and `src/projection.rs` |
| Demo world and materials | Owners of `src/world.rs` and `src/textures.rs` |
| Material 3D texture assets | Owners of `assets/textures/` and `tools/generate_textures.py` |
| Placed objects and object templates | Owners of `src/objects.rs`, `src/object_defs.rs` and `src/shaders/opaque.wgsl` |
| Curves, spline hierarchy and GPU rasterisation | Owners of `src/curves.rs`, `src/shaders/curves.wgsl` and `src/shaders/curves_raster.wgsl` |
| Procedural tree generation | Owners of `src/trees.rs` |
| GPU window lifecycle, synchronization, and public renderer API | Owners of `src/gpu.rs` and `src/main.rs` |
| GPU render-pass encoding | Owners of `src/gpu/passes.rs` |
| GPU buffers, textures, bind groups, and chunk/object resources | Owners of `src/gpu/resources.rs` |
| Shared GPU layouts and constants | Owners of `src/gpu/types.rs` |
| Text atlas and overlay rasterization | Owners of `src/gpu/text.rs` |
| WGSL and shader contracts | Shared owners of `src/shaders/*.wgsl`, `src/projection.rs`, and `tests/shader.rs` |
| Documentation and repository automation | Repository maintainers |

Cross-cutting rendering changes should be reviewed together because Rust projection, WGSL projection, GPU resources, and tests form a contract. Replace the placeholder CODEOWNERS entry when named team ownership is available.
