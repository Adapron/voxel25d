# Agent Guidelines

## Mission

Keep this GPU-first 2.5D voxel prototype small, deterministic, and testable. Prefer focused changes over architectural rewrites.

## Source ownership

- `src/camera.rs`: CPU camera state and zoom/translation behavior.
- `src/projection.rs`: authoritative CPU projection, pixel snapping, fixed-point helpers, and projection tests.
- `src/world.rs`: deterministic material and chunk-layout data.
- `src/gpu.rs`: wgpu resources, uploads, pipelines, window rendering, and text overlay.
- `src/shader.wgsl`: GPU mirror of the projection, layer rendering, and terrain generation.
- `src/main.rs`: winit application loop and input integration.
- `tests/shader.rs`: host-side WGSL parsing and cross-language invariant checks.
- `README.md`: user-facing controls and rendering model.

## Invariants

- CPU projection in `src/projection.rs` and GPU projection in `src/shader.wgsl` must remain identical. Update both and add or update tests for projection, snapping, or depth changes.
- The palette, material IDs, texture dimensions, layer count, and uniform layouts must agree across Rust and WGSL.
- Air is material ID 0 and must remain the only transparent/non-drawing material.
- Never add a CPU copy of the full voxel grid or GPU readback. Voxel material ids are generated on the GPU by `shader.wgsl` and never pass through the CPU.
- Preserve front-to-back drawing and hardware depth occlusion unless the rendering model is deliberately redesigned.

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
