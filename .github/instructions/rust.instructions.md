---
description: "Use when modifying Rust source, unit tests, or Cargo configuration. Covers formatting, validation, GPU boundaries, and repository conventions."
applyTo:
  "**/*.rs",
  "Cargo.toml",
  "Cargo.lock"
---

# Rust Guidelines

- Follow rustfmt output and edition 2024 conventions already used in this repository.
- Keep GPU and window platform code in `src/gpu.rs` and `src/main.rs`; keep pure camera, projection, and world logic in library modules.
- When projection, scaling, snapping, depth, or texel lookup changes, update Rust and WGSL together and test the invariant.
- Use `Option` or `Result` for invalid operations. Validate finite and range-bounded numeric input.
- Keep render resources owned by `Renderer`; avoid adding hidden global state.
- Do not allocate or upload the complete world as a CPU grid. Preserve layer-at-a-time upload and scratch-buffer cleanup.
- Keep tests deterministic and avoid GPU/display dependencies in unit tests.
- Run `cargo fmt --check`, `cargo test`, and `cargo clippy --all-targets -- -D warnings`.
