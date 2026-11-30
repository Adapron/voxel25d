# GPU-first 2.5D voxel renderer (prototype)

A stack of 2D voxel layers, drawn with perspective scaling, with per-pixel
occlusion resolved by the GPU depth buffer. Rust + `wgpu` 30 + `winit` 0.30 +
`glam`, WGSL shaders. No voxel meshes, no CPU copy of the world.

## Build and run

```sh
cargo run --release        # opens the demo window
cargo test                 # projection, camera, world and shader-validation tests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

### Frame profiling

Run a timed profile with a 1920×1080 client area, then print the average result
and exit:

```sh
cargo run -- --profile=10 --width=1920 --height=1080
```

The width and height are optional and can be used independently. For example:

```sh
cargo run -- --profile=5 --width=1280 --height=720
```

The profile line reports:

- observed FPS and the window client size;
- selected present mode and frame latency;
- CPU-side timing for chunk sync, uploads, surface acquisition, command encoding,
  queue submission and presentation;
- loaded and viewport-visible chunk counts;
- opaque and transparent draw-call counts and instance counts, plus the single
  curve draw call and its voxel count.

Example:

```text
PROFILE 1920x1004 | 47.0 fps | mode=Mailbox latency=1 | render=24207us sync=45us upload=248us surface=18925us encode=618us submit=4027us present=339us | chunks=49 loaded/28 visible | draws=28 opaque/28 transparent/1 curve | instances=1708 opaque/1708 transparent/2300 curve voxels
```

On Wayland or other desktop environments, the requested outer window height can
differ from the client viewport height. Use the reported client size for
comparisons. Without `--profile=<seconds>`, the application keeps running until
`Esc` or the window is closed.

Needs a recent stable Rust (developed on 1.100) and a Vulkan / Metal / DX12 GPU.

## Source layout

The GPU implementation is split into focused modules under `src/gpu/`:

- `src/gpu.rs` owns the `Renderer`, window/surface state, resize handling, frame
  synchronization, uploads, and profiling. It coordinates the other modules;
  it does not contain individual render-pass definitions.
- `src/gpu/passes.rs` records terrain, object, curve, transparent, SSAO,
  scene-blit, and text render passes. This is the place to add or change a frame
  pass.
- `src/gpu/resources.rs` creates and rebuilds GPU buffers, textures, bind groups,
  object resources, and chunk resources.
- `src/gpu/text.rs` owns text-atlas creation and FPS text rasterization.
- `src/gpu/types.rs` holds shared constants and CPU-layout mirror structs used
  across GPU resource and pass code.

Keep window initialization and public renderer lifecycle logic separate from
render-pass encoding, and keep shared GPU layout definitions in `types.rs`.

## Controls

| Input             | Action                                              |
|-------------------|-----------------------------------------------------|
| `W A S D`/arrows  | Move camera (constant on-screen speed at any zoom)  |
| Mouse wheel       | Zoom (limits 0.4x to 4x)                            |
| `E` / `Q`         | Raise / lower the demo sphere by one layer          |
| `Z` / `X`         | Raise / lower a demo curve control point (runtime mutation) |
| `P`               | Toggle pixel snapping (on by default), for comparing shimmer |
| `O`               | Toggle screen-space ambient occlusion (on by default) |
| `Esc`             | Quit                                                |

## Rendering concept

The camera hovers above a stack of horizontal layers looking straight down.
Layer `z` is a plane at depth `d = camera_height - z`. It is drawn as one
screen-parallel quad whose scale is `zoom * focal / d` pixels per voxel, so
higher (closer) layers are larger and slide faster when the camera moves
(parallax). A column of voxels piled up through several layers therefore shows
its sides as stepped bands.

Per frame the CPU issues one instanced draw **per chunk**: one quad per layer
(6 vertices each). The quad only bounds the layer on screen; it is not voxel
geometry. All per-voxel work happens in the fragment shader.

To reduce fragment workload at 1080p and above, the world and depth are rendered
at 50% resolution, then upsampled with nearest-neighbour sampling before the full-
resolution text overlay is drawn. This is most effective because each projected
voxel is already much larger than a pixel in the common zoom range.

### Screen-space ambient occlusion

After the transparent pass, the half-resolution depth buffer is retained
(`StoreOp::Store`) and drives a three-stage SSAO pipeline that runs before the
upsample. `O` toggles it at runtime.

1. **Occlusion** (`src/shaders/ssao.wgsl`) reconstructs each pixel's world
   position from its linear depth with the same per-layer projection used by the
   scene passes (including the depth-dependent shear of pixel-snapped mode),
   samples a small hemisphere kernel around it, projects the samples back to the
   screen, and writes how much nearer geometry the neighbourhood holds. The
   kernel is rotated per pixel to hide the low sample count, so this output is
   noisy on its own.
2. **Blur** (`src/shaders/ssao_blur.wgsl`) runs the smoothing twice, horizontal
   then vertical, over two half-resolution occlusion targets. Weights are
   bilateral — a Gaussian along the blur axis times a depth-similarity term from
   the same depth buffer — so noise averages out within a surface while depth
   steps keep their edges, avoiding dark halos around silhouettes.
3. **Composite** (`src/shaders/ssao_composite.wgsl`) multiplies the smoothed
   term into the scene colour at the same texel grid, producing the target the
   blit reads instead of the raw scene when SSAO is enabled.

The reconstruction mirrors `Projection::unproject_depth` / `project_depth` in
`src/projection.rs`; keep both in sync if the projection changes. Blur support
(`SSAO_BLUR_RADIUS`) and depth tolerance (`SSAO_BLUR_DEPTH_THRESHOLD`) live in
`src/gpu/types.rs`.

## GPU-side data

- **Chunk textures**: the world is an infinite plane of chunks. Each chunk is a
  `texture_2d_array<u32>`, format `R32Uint`, `CHUNK_SIZE x CHUNK_SIZE
  x WORLD_LAYERS`, usable both as a storage texture (for generation) and as a
  sampled texture (for rendering). Each texel is a material id; the array slice
  is the layer.
- **Chunk offset**: a per-chunk uniform holding the chunk's world-space voxel
  offset, used by both the generator and the renderer to tile chunks and keep
  the repeating texture lookup continuous across chunk borders.
- **Layer bounds**: a per-chunk, per-layer bounding box of the non-Air region,
  so empty layers collapse to a degenerate quad. Terrain is generated on the
  GPU, so these are conservative full-chunk bounds up to `MAX_TERRAIN_HEIGHT`.
- **Material textures**: one repeating `16 x 16 x 16` RGBA8 albedo block per
  material, stacked along a single GPU `texture_3d` depth axis. A voxel of
  material `m` at world `(x, y, z)` samples
  `(x mod 16, y mod 16, m * 16 + z mod 16)`, so every material tiles seamlessly
  through world space. The blocks come from `assets/textures/<material>.vtex`,
  a small raw container read by `src/textures.rs`; regenerate the dummy assets
  with `python3 tools/generate_textures.py`.
- **Palette**: a uniform array of `vec4` per material id, with opacity in `.a`.
  Ids are indices only, never colours. Air has alpha 0 and draws nothing; Water
  has alpha `< 1` and is drawn translucently; every other material is fully
  opaque.
- **Globals**: a uniform (viewport, camera, zoom, projection parameters).

Terrain is generated **on the GPU** by a Perlin-noise compute shader (`cs_fill`
in `shaders/terrain.wgsl`): for each column it computes a height `h = noise(x, y)`
and then writes `Stone` (`z < h - 3`), `Dirt` (`z < h`), `Grass` (`z < h + 1`),
`Water` (`z < MAX_HEIGHT / 3`) or `Air` per voxel. Voxel material ids never pass
through the CPU. Chunks are generated at runtime as the camera moves: a
`CHUNK_VIEW_RADIUS`-chunk square around the camera stays loaded, and chunks that
leave it are dropped (regenerated if the camera returns). Swap `height` and/or
`material_at` in `shaders/terrain.wgsl` to change the world.

## Objects

A placed object is only its type and a world position: `Object { kind, position }`
in `src/objects.rs`. `position.xy` is the object's minimum corner in world voxel
coordinates and `position.z` is its base layer. The CPU keeps no per-instance
voxels.

Object types live in `src/object_defs.rs`: one `fn() -> ObjectTemplate` builder
per shape, plus an entry in `DEFINITIONS`. The registry builds each template
once on first use and caches it, and everything else — names, sizes, layer
counts, GPU textures, per-layer bounds and draws — is derived from that map.
Adding a new object is a builder function and one `DEFINITIONS` entry.

Each template holds:

- voxel material ids for every local layer (`R32Uint` `texture_2d_array`),
- a tight per-layer `[min_x, min_y, max_x, max_y]` box so each layer's quad
  only covers the occupied region,
- the local footprint and layer count.

Every instance of a type shares that one texture and bounds table. Per frame the
renderer uploads only one small record per placed object (origin + base layer)
and draws **one instanced call per type**; `instance_index / layer_count` picks
the object and `% layer_count` picks its local layer. `src/shaders/objects.wgsl`
projects each local layer exactly like a terrain layer, samples the shared
object texture, `discard`s Air, and writes the same linear depth. The sphere
demo (`object_defs::SPHERE`, radius 5, `Orb` material) is one such type; `E`/`Q`
move its base layer up/down, letting the depth buffer occlude it against the
terrain as it is lowered into the ground.

## Curves

A curve is a sequence of control points, each carrying a material and a width:
`CurvePoint { position, material, width }` in `src/curves.rs`. Positions and
widths are mutable at runtime (`CurveWorld::set_position` / `translate_point` /
`set_width`), so a curve can be reshaped without rebuilding any GPU resource by
hand.

`Curve::rasterize` evaluates the points as a **clamped uniform cubic B-spline**:
the first and last control points are repeated so the curve starts and ends
exactly on them, and interior points attract (shape) the smooth curve. The
result is snapped onto the existing voxel lattice:

- the spline is sampled densely and walked across whole layers, so a steep
  segment still fills every layer it crosses,
- every sample snaps to the nearest whole voxel (`round`), and the voxel takes
  the material of the **control point nearest to that snapped voxel**,
- each sample carries a **width** that is linearly interpolated between the two
  control points bracketing it along the curve; the snapped sample is stamped as
  a voxel disc of that radius (`width < 1` covers just the snapped voxel, so
  default widths give a one-voxel line),
- duplicates are removed and the result is sorted for determinism.

Only opaque materials are emitted (`Air` and translucent materials such as
`Water` are dropped), so curves never need the transparent pass.

`CurveWorld` caches the rasterised voxels and only rebuilds them when a control
point changes; a revision counter lets the renderer skip re-uploading an
unchanged frame. The renderer uploads one 16-byte record per curve voxel
(`x, y, layer, material`) and draws **one instanced call** for all curves. Every
voxel is drawn as a quad covering exactly that voxel's footprint on its layer, so
it shares the per-layer origin, scale and pixel snapping of the terrain and
object passes. `src/shaders/curves.wgsl` `discard`s translucent and Air
materials, matching the "curves are opaque only" rule. The demo helix varies
both material and width along the curve and `Z`/`X` move its middle point
up/down, showing the re-rasterisation.

## Projection

Defined in `src/projection.rs` (CPU reference, unit-tested) and mirrored
line for line in `src/shaders/opaque.wgsl`, `src/shaders/transparent.wgsl`,
`src/shaders/objects.wgsl` and `src/shaders/curves.wgsl`:

```
d        = camera_height - layer_z               (valid only if d > near)
scale    = zoom * focal / d                      (pixels per voxel, ~ 1/d)
origin   = viewport/2 - camera.position * scale
screen   = origin + (x, y) * scale               (+x right, +y down)
```

Invalid depths (zero, negative, `<= near`, NaN, infinite) return `None` on the
CPU. In the shader the layer's quad is collapsed to a degenerate off-screen
triangle. `focal`, `camera_height`, `near` and the zoom limits are plain
fields/constants. All layers share one vanishing point at the screen centre
(the camera axis).

## Occlusion and transparency

Rendering shares one depth buffer (`Depth32Float`):

1. **Opaque pass** draws fully opaque terrain materials front to back (highest
   layer first) so early-Z can reject hidden fragments cheaply. The fragment
   shader looks up the texel and `discard`s Air and any translucent material,
   then writes the colour and the layer's linear depth. This stores the nearest
   opaque surface per pixel in the depth buffer.
2. **Object pass** draws opaque objects with `LessEqual` and a tiny shader depth
   bias, so an object wins a same-layer tie against terrain but is still
   occluded by any nearer layer. Objects write depth for the transparent pass.
3. **Curve pass** draws opaque curve voxels the same way as objects: `LessEqual`
   and a tiny shader depth bias, writing depth so water composites over them.
   Translucent and Air curve voxels are `discard`ed.
4. **Transparent pass** draws translucent materials (`0 < alpha < 1`) back to
   front (lowest layer first), which is the correct order for alpha "over"
   compositing. It tests against the stored opaque depth (`Less`) but never
   writes depth, so a translucent voxel is only blended where it is in front of
   the opaque surface and can never hide it. Air and opaque materials are
   `discard`ed here.

The depth value is each layer's linear depth, so occlusion and translucency are
resolved per pixel and per texel, not per layer plane. Water is the only
translucent material today, but the pass keys off palette alpha, so any future
material with `0 < alpha < 1` is drawn translucently with no extra plumbing.

The world is Perlin-noise terrain generated on the GPU. Valleys below the water
level fill with translucent water, so the transparent pass blends it over the
opaque grass, dirt and stone bands below it.

## Pixel stability

Each layer has its own scale, so layer pixel grids do not line up with each
other or with the screen. Strategy:

- Texels are located by sampling at the exact pixel centre with
  `floor((pixel - origin) / scale)`, nearest-neighbour, no filtering, so edges stay crisp.
- **The layer origin is rounded to a whole screen pixel.** A layer's texel
  boundaries are therefore a fixed pattern relative to its origin, and moving the
  camera translates that pattern in whole-pixel steps only. Without snapping,
  the origin moves by fractions of a pixel and the texel boundaries swim
  (1px vs 2px wide texels flicker). Press `P` to compare.
- The scale depends only on zoom and layer depth, never on the camera
  position, so it cannot oscillate while panning.
- Rounding is monotonic: a unit test pans the camera in small steps and asserts
  each layer's origin only moves in one direction, in integer steps.

## Known limitations

- Nearest sampling with no mipmaps: strong zoom-out would alias. Zoom limits
  keep layers at 3+ px per voxel.
- Chunks are regenerated on the GPU when they enter the camera's view; there is
  no persistent chunk cache and no runtime editing.
- One draw per chunk covers all its layers; fully hidden layers are still
  rasterised (early-Z rejects most of the work, but there is no culling).
- Objects are opaque only: `objects.wgsl` discards translucent materials, and
  object layers cannot be edited at runtime. Object hit-testing and collision
  are out of scope.
- Curves are opaque only and one voxel thick: translucent control-point regions
  are dropped by `Curve::rasterize`, and there is no radius/tube thickness or
  per-curve hit-testing.
