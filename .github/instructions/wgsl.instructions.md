---
description: "Use when modifying WGSL shaders, GPU layouts, projection math, texture formats, or shader validation tests."
applyTo: "**/*.wgsl,tests/shader.rs"
---

# WGSL and Shader Layout Guidelines

- `src/projection.rs` is the CPU source of truth for origins and projection math; mirror formulas exactly in `src/shaders/opaque.wgsl`, `src/shaders/transparent.wgsl`, `src/shaders/objects.wgsl` and `src/shaders/curves.wgsl`.
- Keep Rust `repr(C)` uniform layouts aligned with WGSL declaration sizes and binding indices.
- Preserve nearest-neighbour texel lookup and pixel-centre semantics unless sampling behavior is intentionally changed.
- Preserve the `Less` depth test for occlusion. Opaque non-Air materials write depth; transparent materials (`0 < alpha < 1`) are drawn in a separate back-to-front pass that tests depth without writing it and alpha-blends over the opaque surface.
- Update `tests/shader.rs` when entry points, binding layouts, palette sizes, or cross-language constants change.
- Naga validation is GPU-independent and must pass in `cargo test`; actual rendering still requires a compatible GPU for smoke testing.
