# Agent Guidelines

## Mission

Keep this GPU-first 2.5D voxel prototype small, deterministic, and testable. Prefer focused changes over architectural rewrites.

## Source ownership

- `src/camera.rs`: CPU camera state and zoom/translation behavior.
- `src/projection.rs`: authoritative CPU projection, pixel snapping, fixed-point helpers, and projection tests.
- `src/world.rs`: deterministic material and chunk-layout data.
- `src/textures.rs`: per-material repeating 3D albedo assets (`assets/textures/*.vtex`) and their packed GPU layout.
- `src/objects.rs`: CPU object model (`Object { kind, position }`, `ObjectWorld`) and the object-type registry handle.
- `src/object_defs.rs`: object type definitions — one template builder per shape plus the `DEFINITIONS` registry map. Add new object types here only.
- `src/curves.rs`: CPU curve model (`Curve`, `CurveWorld`), clamped uniform cubic B-spline evaluation, and snapping onto the voxel lattice.
- `src/gpu.rs`: wgpu resources, uploads, pipelines, window rendering, and text overlay.
- `src/shaders/*.wgsl`: per-pass WGSL modules. `opaque.wgsl` and `transparent.wgsl` mirror the projection and layer rendering, `objects.wgsl` draws placed objects, `curves.wgsl` draws rasterised curve voxels, `ssao.wgsl`, `ssao_blur.wgsl` and `ssao_composite.wgsl` compute, smooth and composite screen-space ambient occlusion from the half-resolution depth buffer, `text.wgsl` draws the overlay, and `terrain.wgsl` generates chunks on the GPU.
- `src/main.rs`: winit application loop and input integration.
- `tests/shader.rs`: host-side WGSL parsing and cross-language invariant checks.
- `README.md`: user-facing controls and rendering model.

## Invariants

- CPU projection in `src/projection.rs` and GPU projection in `src/shaders/opaque.wgsl`, `src/shaders/transparent.wgsl`, `src/shaders/objects.wgsl` and `src/shaders/curves.wgsl` must remain identical. Update all and add or update tests for projection, snapping, or depth changes.
- The palette, material IDs, texture dimensions, layer count, and uniform layouts must agree across Rust and WGSL. Material albedo is a repeating `texture_3d` packed as one `MATERIAL_TEXTURE_SIZE` cube per slot; keep `TEXTURE_SIZE` in the WGSL passes and `MATERIAL_TEXTURE_SIZE` in Rust in sync.
- Air is material ID 0 and must remain the only non-drawing material (alpha 0). A material with `0 < alpha < 1` is transparent and is rendered by the transparent pass; a material with `alpha == 1` is opaque.
- Never add a CPU copy of the full voxel grid or GPU readback. Voxel material ids are generated on the GPU by `src/shaders/terrain.wgsl` and never pass through the CPU.
- Object instances are only a type plus a position on the CPU. Upload one shared texture and bounds table per object type; never upload a texture per instance, and keep the per-frame instance upload O(number of objects). Object projection must use the same layer origins and linear depth as terrain.
- Object types are data, not code paths: add a builder and a `DEFINITIONS` entry in `src/object_defs.rs`. The renderer must keep deriving names, sizes, layer counts, textures and draws from the registry rather than matching on specific types.
- Curves are rasterised on the CPU onto the existing voxel lattice: samples snap to whole voxels, materials come from the nearest control point, widths are lerped between the two bracketing control points and stamped as a voxel disc, and translucent/Air materials are never emitted. The GPU only draws the opaque voxel list; curve projection must use the same layer origins, scale and depth as terrain and objects. Keep the per-frame curve upload proportional to the rasterised voxels and skip it when nothing changed.
- Preserve front-to-back opaque drawing and hardware depth occlusion, and back-to-front transparent blending, unless the rendering model is deliberately redesigned.
- The half-resolution depth buffer must stay available (`StoreOp::Store`) after the last scene pass so the SSAO stages can read it. The blur is bilateral: it must smooth within a surface without bleeding occlusion across depth steps. SSAO world reconstruction in `src/shaders/ssao.wgsl` must mirror `Projection::unproject_depth` / `project_depth` in `src/projection.rs`, including the snapped-mode depth shear; update both together.

## Rules

- Work from the current source; do not edit generated or build output under `target/`.
- Make the smallest coherent change. Keep public APIs and existing module boundaries stable unless a change requires otherwise.
- Add tests with behavior changes. Pure Rust unit tests belong beside the implementation; cross-language and WGSL checks belong in `tests/`.
- Do not hide invalid state with broad fallbacks. Preserve finite-value checks and `Option`/`Result` boundaries.
- Use `cargo fmt`, `cargo test`, and `cargo clippy --all-targets -- -D warnings` before completion.
- Avoid unsafe code and API or dependency upgrades that are unrelated to the task.
- Never commit credentials, local editor data, screenshots, or build artifacts.
- If you find a bug or an inconsistency you were not instructed to fix DO NOT TOUCH IT, rather open an issue with exact description and anything that could be useful to fix it

## Build environment

The Rust toolchain and build caches live under `/projects` in the agent sandbox. Source the environment before running any `cargo` command:

```sh
source /projects/rust-env.sh
```

This points `cargo` at a persistent toolchain, registry, `sccache`, and target directory so builds stay warm across sessions.

## Final verification

Run:

```sh
cargo fmt --check
cargo test
cargo clippy --all-targets -- -D warnings
```
