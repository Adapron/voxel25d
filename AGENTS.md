# Agent Guidelines

## Mission

Keep this GPU-first 2.5D voxel prototype small, deterministic, and testable. Prefer focused changes over architectural rewrites.

## Source ownership

- `src/camera.rs`: CPU camera state and zoom/translation behavior.
- `src/projection.rs`: authoritative CPU projection, pixel snapping, fixed-point helpers, and projection tests.
- `src/world.rs`: deterministic material and chunk-layout data.
- `src/textures.rs`: per-material repeating 3D albedo assets (`assets/textures/*.vtex`) and their packed GPU layout.
- `src/sun.rs`: directional-light state (azimuth/elevation, default direction, rotation step) that the renderer consumes as a plain unit vector.
- `src/normals.rs`: shared per-voxel surface-normal helpers (26-neighbourhood occupancy average, normalisation/fallback, snorm packing) used by objects and curves.
- `src/objects.rs`: CPU object model (`Object { kind, position, rotation, receives_shadows }`, `ObjectWorld`), the object-type registry handle, `ObjectTemplate::new` (per-layer bounds and per-voxel normals) and `ObjectTemplate::rotation_extent` (the cube every orientation fits in). Rotation and shadow-reception state are tiny; rotated voxels are never on the CPU.
- `src/object_defs.rs`: object type definitions — one template builder per shape plus the `DEFINITIONS` registry map. Add new object types here only.
- `src/curves.rs`: CPU curve model (`Curve`, `CurveTree`, `CurveNode`, `Attachment`, `CurveFrame`), clamped uniform cubic B-spline evaluation, the parent/child spline hierarchy, and snapping onto the voxel lattice.
- `src/trees.rs`: deterministic procedural tree skeletons (currently the branch-only oak) built on `CurveTree`; seeded, ordered, no external RNG and no leaves.
- `src/shadows.rs`: pure shadow-grid bounds and world-voxel bit indexing. It does not hold voxels; the dense caster and shadow bitmasks live on the GPU.
- `src/gpu.rs`: composition root (`Renderer { gpu, frame, scene, shadows, text, profile }`), one-frame orchestration, and profiling.
- `src/gpu/frame.rs`: device/surface/config, scene+depth targets, shared globals/palette/layer-origin buffers, material textures, blit resources, resize and viewport.
- `src/gpu/pipelines.rs`: shader modules, bind-group layouts, and non-shadow render/compute pipeline factories.
- `src/gpu/scene.rs`: terrain chunks, immutable object-type source volumes, per-object rotated volumes generated each frame, the shared instance array, the curve voxel buffer with its stable shadow slots, and the per-frame scene/capacity sync.
- `src/gpu/text.rs`: the reusable text renderer: glyph-atlas baking, retained `TextLine`/`TextPanel` layout, the shared instance/uniform buffers and the panel/text pipelines.
- `src/gpu/debug.rs`: builds the debug panel's retained text lines from the frame history, `RenderProfile`, chunk counts and camera; it owns no GPU state.
- `src/gpu/graph.rs`: the frame-time graph overlay's uniform, per-frame storage buffer, bind group, uploads, panel layout and text lines.
- `src/profile.rs`: the pure `FrameSample`/`FrameHistory` timing model, percentiles, slowest-frame selection, and CSV formatting shared by the graph and the CLI.
- `src/gpu/shadows.rs`: shadow GPU resources (pipelines, bind groups, double-buffered sets), incremental target tracking, column queue/stage machine, budget, harvest of object-local and curve-local shadows, and batch submission.
- `src/shaders/*.wgsl`: per-pass WGSL modules. `opaque.wgsl` is the single opaque voxel pass: it draws every volume (terrain chunks and rotated object volumes) together, mirroring the projection and layer rendering. `rotate.wgsl` is the per-frame compute pass that resamples an object type's original material/normal volume into one placed object's rotated cube and rebuilds its per-layer bounds. `transparent.wgsl` draws translucent terrain layers, `curves.wgsl` draws rasterised curve voxels, `text.wgsl` draws the debug panel and every retained text line, `graph.wgsl` draws only the frame-time graph geometry (bars, grid, reference line and legend squares), and `terrain.wgsl` generates chunks (materials and normals) on the GPU. `shadows.wgsl` builds the per-column caster bitmask and traces sun rays; `shadows_objects.wgsl` scatters the rotated object voxels into that bitmask, and `shadows_harvest.wgsl` copies the finished result into each object's local shadow volume and each curve voxel's stable local shadow slot.
- `src/main.rs`: winit application loop and input integration.
- `tests/shader.rs`: host-side WGSL parsing and cross-language invariant checks.
- `README.md`: user-facing controls and rendering model.

## Invariants

- CPU projection in `src/projection.rs` and GPU projection in `src/shaders/opaque.wgsl`, `src/shaders/transparent.wgsl` and `src/shaders/curves.wgsl` must remain identical. Update all and add or update tests for projection, snapping, or depth changes.
- The palette, material IDs, texture dimensions, layer count, and uniform layouts must agree across Rust and WGSL. Material albedo is a repeating `texture_3d` packed as one `MATERIAL_TEXTURE_SIZE` cube per slot; keep `TEXTURE_SIZE` in the WGSL passes and `MATERIAL_TEXTURE_SIZE` in Rust in sync. Albedo is sampled in the volume's own texture space, never in world space: `VolumeUniform` carries the inverse-rotation transform (`inverse`, `source_half`, `dest_half`) that maps a rotated object's destination voxel back to its template, and a chunk uses the identity plus its world offset (`texture_origin`). `VolumeUniform` must stay byte-identical across `src/gpu/types.rs`, `opaque.wgsl`, `transparent.wgsl` and `shadows_objects.wgsl`.
- Air is material ID 0 and must remain the only non-drawing material (alpha 0). A material with `0 < alpha < 1` is transparent and is rendered by the transparent pass; a material with `alpha == 1` is opaque.
- Never add a CPU copy of the full voxel grid or GPU readback. Voxel material ids are generated on the GPU by `src/shaders/terrain.wgsl` and never pass through the CPU.
- Every voxel carries one surface normal. Terrain normals are generated alongside materials by `src/shaders/terrain.wgsl` into the chunk's `Rgba8Snorm` texture; object normals are derived in `ObjectTemplate::new` and uploaded per type; curve normals are computed during rasterisation. The 26-neighbourhood (not just face neighbours) must stay covered so subsurface voxels only diagonally adjacent to open space get a real normal. Fully enclosed object voxels inherit the nearest exposed voxel's normal (they are visible through the layer-by-layer projection and must shade like the surface they sit under); Air voxels and voxels with a fully symmetric neighbourhood keep the `+z` fallback. `opaque.wgsl`, `transparent.wgsl` and `curves.wgsl` must apply the same directional shading and normal-overlay rule, and their duplicated `Globals` structs must stay byte-identical to `Globals` in `src/gpu/types.rs`. The renderer receives the sun only as a normalised vector from `src/sun.rs`; keep the angle bookkeeping (rotation, wrapping, sanitising) in that module.
- Voxel volumes are drawn by a single opaque pass. A terrain chunk and a rotated object volume share the same GPU volume layout (material/normal `texture_2d_array`, a per-layer bounds table, and a `VolumeUniform` that locates its instances in the shared instance array). A chunk is a volume with exactly one instance snapped to its world offset. Every object type keeps one immutable source volume (materials + normals) that the CPU uploads once and never modifies; the rotation compute pass (`rotate.wgsl`) reads that source and writes one destination cube per placed object every frame, including the per-layer bounds. Each rotated cube owns exactly one instance slot after the chunk region, in placement order. Keep the per-frame instance rebuild O(chunks + objects) and skipped entirely while the chunk set and object revision are unchanged. Chunk draw order stays deterministic (sorted by position), but each chunk holds a reserved instance slot (reused from a free list) for its whole residency, so adding or removing one chunk writes only that chunk's volume uniform instead of shifting every later chunk's instance start. Rewrite a chunk's volume uniform only when its instance start moves; object volume uniforms are refreshed each frame with the current rotation. Never upload per-instance voxel data from the CPU and never read voxels back.
- Object rotation is GPU-only. The destination cube side is `ObjectTemplate::rotation_extent` (the space diagonal rounded up) so every orientation fits one allocation; the cube is centred on the unrotated object's centre and its base layer is the rounded layer. `RotateParams` must stay byte-identical across `src/gpu/types.rs` and `rotate.wgsl`; the inverse rotation maps destination texel centres into template space, the forward rotation maps normals. Every destination texel must be written each frame (Air included), and the bounds buffer must be reset to the empty box before each dispatch because the shader accumulates it with atomics. The shadow scatter pass must read the same rotated volume the opaque pass draws.
- Object types are data, not code paths: add a builder and a `DEFINITIONS` entry in `src/object_defs.rs`. The renderer must keep deriving names, sizes, layer counts, textures, rotation extents and draws from the registry rather than matching on specific types.
- Curves are rasterised on the CPU onto the existing voxel lattice: samples snap to whole voxels, materials come from the nearest control point, widths are lerped between the two bracketing control points and stamped as a voxel disc, and translucent/Air materials are never emitted. Every emitted voxel also carries an albedo coordinate in the frame of its bracketing control-point pair (distance along the segment plus two perpendicular components), so the texture is glued to the spline rather than the world; a two-point spline must behave like a rigid, translatable stick. `CurveVoxelGpu` must stay byte-identical across `src/gpu/types.rs`, `curves.wgsl` and `shadows.wgsl`. The GPU only draws the opaque voxel list; curve projection must use the same layer origins, scale and depth as the voxel volumes. Keep the per-frame curve upload proportional to the rasterised voxels and skip it when nothing changed.
- A `CurveTree` node's control points are expressed in its parent's attachment frame (`Attachment` parameter plus roll; `CurveFrame` has local `+z` along the parent tangent). World curves must be resolved parents-before-children: node index order is topological because `add_child` can only attach to an existing node. Moving or reshaping a parent therefore carries its subtree; root nodes are independent and identical to plain curves. Keep the same voxel record, shadow-slot identity, per-frame upload and `revision` rules.
- Procedural generation in `src/trees.rs` must stay deterministic across sessions: a seeded PRNG and ordered iteration only, no OS randomness, time or hash-map iteration order. Generation must not emit leaves (branches only) and must scale positions and widths together.
- Shadows are hard, sun-only, and resolved once per opaque voxel into a GPU bitmask, never per screen pixel. The caster bitmask must contain terrain, object and curve voxels so they occlude each other. Keep terrain's `height`/`material_at` and their constants (`MAX_HEIGHT`, `NOISE_FREQUENCY`, `OCTAVES`, `GENERATED_LAYERS`) identical to `terrain.wgsl`; `tests/shader.rs` guards them. `opaque.wgsl` samples the mask with its own world voxel coordinate; `curves.wgsl` samples a stable per-voxel local shadow slot; `transparent.wgsl` intentionally does not. `ShadowParams` must stay byte-identical across `src/gpu/types.rs`, `opaque.wgsl`, `curves.wgsl` and `shadows.wgsl`. `ShadowBatch` must stay byte-identical between `src/gpu/types.rs` and `shadows.wgsl`.
- Objects receive shadows through a per-object local shadow volume in their type's template space, not directly from the world mask. `VolumeUniform::local_shadow` is a tri-state selector (`SHADOW_SOURCE_WORLD` for chunks, `SHADOW_SOURCE_LOCAL` for objects, `SHADOW_SOURCE_NONE` for an object whose `receives_shadows` is false); the texture layout is declared in `opaque.wgsl`, chunks bind an all-lit placeholder, and `VolumeUniform` must stay byte-identical across `src/gpu/types.rs`, `opaque.wgsl`, `transparent.wgsl` and `shadows_objects.wgsl`. An object with shadow reception off must still cast shadows; only its own sampling is disabled, and normal-based directional shading still applies. The `Harvest` shadow stage must, for every solid template voxel, resolve the destination texel `rotate.wgsl` actually sampled it from at the pose the rebuild scattered its casters with (a round-trip search, not a forward round, because forward rounding and `floor(inverse(...))` are not inverses), copy that world result bit into the template texel `texture_coord` samples, and run after `Rays`. A template voxel the pose culls must be written lit, never left stale. It may be skipped only when the placed volume type sequence changed (the next job recreates the volumes), so the object keeps its previous local shadows meanwhile. Never let a moved or rotated object sample the world mask at its new position with uninitialised bits; that is the bug local storage fixes.
- Curves receive shadows through a per-voxel slot buffer, not the world mask. `Scene` assigns each rasterised voxel a slot from its local identity (curve index, control-point span and local texture coordinate) and `curves.wgsl` samples `curve_shadows[shadow_slot]`. The `Harvest` stage writes the finished world result into that same slot and must run after `Rays`; a slot that has not been harvested yet stays lit. Never index the slot buffer by rasterised list position: `Curve::rasterize` sorts by world position, so a moved spline would inherit unrelated bits and turn black. `CurveHarvestParams` must stay byte-identical between `src/gpu/types.rs` and `shadows_harvest.wgsl`.
- Shadow rebuilds are incremental and double-buffered (`src/gpu/shadows.rs`). Only `BuildCaster` and `Rays` consume the per-frame column budget from `ShadowQueue`; every batch must be a contiguous linear column range that covers each column exactly once per stage. Never sample the set being written: swap `active_shadow_set` only after every stage is submitted. A changed target queues behind the in-flight job and is recomputed from scratch; do not apply partial invalidations mid-job. Preserve the `ShadowStage` order (`Clear`/`BuildCaster`/`Scatter`/`Rays`/`Harvest`, or `CopyCaster`/`ClearResult`/`Rays`/`Harvest` for sun-only). Keep the normal path polling-free; `--shadow-sync` is the only allowed drain and is profiling-only.
- Preserve front-to-back opaque drawing and hardware depth occlusion, and back-to-front transparent blending, unless the rendering model is deliberately redesigned.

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
