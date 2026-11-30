# Repository Ownership Map

This is a small single-maintainer prototype unless maintainers are later added to repository settings.

| Area | Primary responsibility |
|---|---|
| Architecture and release policy | Repository maintainers |
| Camera and projection | Owners of `src/camera.rs` and `src/projection.rs` |
| Demo world and materials | Owners of `src/world.rs` |
| Placed objects and object templates | Owners of `src/objects.rs`, `src/object_defs.rs` and `src/shaders/objects.wgsl` |
| Curves and spline rasterisation | Owners of `src/curves.rs` and `src/shaders/curves.wgsl` |
| GPU, winit integration, and pipelines | Owners of `src/gpu.rs` and `src/main.rs` |
| WGSL and shader contracts | Shared owners of `src/shaders/*.wgsl`, `src/projection.rs`, and `tests/shader.rs` |
| Documentation and repository automation | Repository maintainers |

Cross-cutting rendering changes should be reviewed together because Rust projection, WGSL projection, GPU resources, and tests form a contract. Replace the placeholder CODEOWNERS entry when named team ownership is available.
