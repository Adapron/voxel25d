---
description: "Use when modifying WGSL shaders, GPU layouts, projection math, texture formats, or shader validation tests."
applyTo: "**/*.wgsl,tests/shader.rs"
---

# WGSL and Shader Layout Guidelines

- `src/projection.rs` is the CPU source of truth for origins and projection math; mirror formulas exactly in `src/shader.wgsl`.
- Keep Rust `repr(C)` uniform layouts aligned with WGSL declaration sizes and binding indices.
- Preserve nearest-neighbour texel lookup and pixel-centre semantics unless sampling behavior is intentionally changed.
- Preserve the `Less` depth test and fully opaque non-Air materials. Do not introduce blending into voxel rendering.
- Update `tests/shader.rs` when entry points, binding layouts, palette sizes, or cross-language constants change.
- Naga validation is GPU-independent and must pass in `cargo test`; actual rendering still requires a compatible GPU for smoke testing.
