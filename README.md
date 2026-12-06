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

Add `--normals` to start with the normal overlay enabled (it can be toggled
at runtime with `N`). `--tree-scale=<factor>` scales the procedural demo oak
(default `3.0`, e.g. `--tree-scale=1.0`). `--leaf-density=<factor>` scales the
per-node leaf budget (default `1.5`, the tuned foliage amount; `0` disables
leaves, and values are clamped to `[0, 8]`).

Present mode is chosen automatically: `Mailbox` or `Immediate` when available
(uncapped, which is best for profiling), otherwise `Fifo`. Pass `--vsync` to
force `Fifo` (vsync on). The active mode is reported as `mode=` in the `PROFILE`
line.

Shadow recalculation is incremental and budgeted. These flags help profile it:

```sh
cargo run --release -- --profile=10 --shadow-budget=8000 --spin-sun --shadow-sync
```

- `--shadow-budget=<columns>` sets the per-frame column budget (default 8000,
  `0` disables batching and restores the single-shot rebuild for comparison).
- `--spin-sun` rotates the sun continuously, keeping shadow rebuilds in flight.
- `--shadow-sync` drains the queue before and after each shadow batch so its
  GPU duration can be measured. It is a profiling aid, not a normal-run flag.

The profile line reports:

- observed FPS and the window client size;
- selected present mode and frame latency;
- CPU-side timing for chunk sync, uploads, surface acquisition, command encoding,
  queue submission and presentation, plus the frame graph's own CPU cost;
- loaded and viewport-visible chunk counts;
- opaque and transparent draw-call counts and instance counts, plus the single
  curve draw call and its voxel count;
- incremental shadow state: CPU time spent scheduling the batch, GPU duration of
  the last batch (only measured with `--shadow-sync`), cumulative measured GPU
  time and batch count, columns covered this frame, columns still queued, the
  current stage, and completed rebuilds.

Example:

```text
PROFILE 1920x1004 | 47.0 fps | mode=Mailbox latency=1 | render=24207us sync=45us upload=248us surface=18925us encode=618us submit=4027us present=339us graph=0us | chunks=49 loaded/28 visible | draws=28 opaque/28 transparent/1 curve | instances=1708 opaque/1708 transparent/2300 curve budget | shadow cpu=180us gpu=0us gpu_total=0us batches=412 cols=8000 left=17600 stage=rays jobs=53
```

### Debug panel

The debug panel is shown by default in the top-left corner; press `F4` to toggle
it. It is a retained list of text lines drawn by the shared glyph-atlas renderer
(`src/gpu/text.rs`, `src/shaders/text.wgsl`), so it supports arbitrary ASCII,
multiple lines, per-line scale and colour, and real-viewport placement and
clipping. It shows:

- smoothed FPS plus average `dt_us` and `render_us` in milliseconds;
- `dt_us` and `render_us` average, p95 and max over the last 120 frames;
- loaded and viewport-visible chunk counts;
- opaque, transparent and curve draw calls and instance/voxel counts;
- camera `x`, `y`, zoom and the debug focus layer (`F4` toggles the panel,
  `,` / `.` move the focus layer);
- the containing chunk coordinate and the camera's voxel coordinate;
- incremental shadow state: stage, columns covered this frame, columns still
  queued, batch count, completed jobs and cumulative measured GPU time;
- present mode, frame latency and the current surface size.

The panel only uploads when its text or the viewport changes, and hidden panels
do no layout, upload or draw work. It moves the FPS readout that used to be a
separate hardcoded blitter.

### Frame-time graph

Press `F3` (or start with `--frame-graph`) to show a compact graph below the
debug panel (or directly below the top edge when the panel is hidden). It keeps
the last 120 frames (`FRAME_HISTORY`, about 2 s at 60 FPS) and draws one stacked
bar per frame, oldest on the left. Bar segments are the CPU stages measured
inside `Renderer::render` (`sync`, `upload`, `surface`, `encode`, `submit`,
`present`, shadow-CPU scheduling), plus unattributed render time
(`other_render_us`) and time spent outside `render` (`outside_render_us`), so a
bar's total is `max(dt_us, render_us)`. A light horizontal line marks the
16.67 ms (60 FPS) budget, a red cap marks frames where `render_us > dt_us`, and a
lime marker marks the measured shadow-GPU duration when `--shadow-sync` is on.
The numeric label at the top is the Y-scale in milliseconds. A legend under the
plot shows a coloured square plus the source name for every segment and marker.
The scale label and legend names are drawn by the same shared text renderer as
the debug panel; `graph.wgsl` only draws the panel, bars, grid, reference line
and legend squares. The panel is positioned from the real viewport, so it
follows window resizes. It is drawn from a small per-frame storage buffer; no
full-resolution texture is uploaded per frame. Its CPU cost is reported
separately as `graph_us` in the `PROFILE` line and is also included in
`upload_us`/`encode_us`. Because the graph draws the samples collected before the
current frame, its own cost never inflates the bars it displays.

Colour map (segments stack bottom → top in this order):

| Graph element | Colour | Represents |
| --- | --- | --- |
| `sync` | Blue | `sync_us` — command-encoder creation and chunk sync |
| `upload` | Cyan | `upload_us` — uniform, scene/text and graph uploads |
| `surface` | Orange | `surface_us` — `get_current_texture()`, may include swapchain waits |
| `encode` | Green | `encode_us` — render-pass recording, blit, text and graph passes |
| `submit` | Pink | `submit_us` — `queue.submit` |
| `present` | Yellow | `present_us` — `queue.present` |
| `shadow_cpu` | Purple | `shadow_cpu_us` — shadow batch scheduling after present |
| `other_render` | Grey | `other_render_us` — render time not attributed to a stage |
| `outside_render` | Navy | `outside_render_us` — `dt_us - render_us`, waits outside `render` |
| 16.67 ms line | White | 60 FPS frame-budget reference line |
| overflow cap | Red | marker on a bar where `render_us > dt_us` |
| shadow GPU marker | Lime | measured `shadow_gpu_us` (only with `--shadow-sync`) |

The nine stacked segments together total `max(dt_us, render_us)`.

### Per-frame CSV log

`--frame-log` writes one row per rendered frame to stdout; `--frame-log=<path>`
writes to a file. It composes with `--profile=<seconds>`:

```sh
cargo run --release -- --profile=10 --frame-log=frames.csv
cargo run --release -- --profile=10 --frame-log
```

When the CSV goes to stdout, the aggregate `PROFILE` line and the end-of-run
summary go to stderr so stdout stays parseable. Rows are flushed individually so
a killed process still leaves usable data.

The header is stable:

```text
frame,dt_us,render_us,sync_us,upload_us,surface_us,encode_us,submit_us,present_us,shadow_cpu_us,shadow_gpu_us,other_render_us,outside_render_us
```

All times are microseconds. `dt_us` is the wall-clock interval between redraws;
`render_us` is the whole `Renderer::render` call, and the stage columns are
nested inside it (do not add them to `dt_us` again). `other_render_us` is
`render_us - (sync+upload+surface+encode+submit+present+shadow_cpu)` clamped to
zero; `outside_render_us` is `dt_us - render_us` clamped to zero.
`shadow_gpu_us` is a GPU duration, not CPU wall time, and is only measured with
`--shadow-sync`; it is left empty otherwise and is never stacked into the graph
bars.

On exit the logger prints a `FRAME-LOG` summary with frame count,
avg/p50/p95/p99/max of `dt_us` and `render_us`, the number of frames over
16.67 ms and 33.33 ms, and the slowest frames (default 5, set with
`--frame-top=N`), each with its full breakdown, draw/instance counts and chunk
counts. `--profile` still prints its single `PROFILE` line; the CSV log is
additive.

On Wayland or other desktop environments, the requested outer window height can
differ from the client viewport height. Use the reported client size for
comparisons. Without `--profile=<seconds>`, the application keeps running until
`Esc` or the window is closed. Add `--frame-graph` to start with the graph
visible.

Needs a recent stable Rust (developed on 1.100) and a Vulkan / Metal / DX12 GPU.

## Source layout

The GPU implementation is split into focused modules under `src/gpu/`:

- `src/gpu.rs` owns the `Renderer`, window/surface state, resize handling, frame
  synchronization, uploads, and profiling. It coordinates the other modules; it
  does not contain individual render-pass definitions or shadow-pacing policy.
- `src/gpu/shadows.rs` owns the incremental shadow rebuild: target tracking,
  `ShadowQueue`/`ShadowStage`, the per-frame column budget, and batch
  submission. `gpu.rs` only computes the desired target and schedules it.
- `src/gpu/passes.rs` records the opaque (terrain, objects and curves),
  transparent, scene-blit and overlay (frame graph plus text) render passes.
  This is the place to add or change a frame pass.
- `src/gpu/resources.rs` creates and rebuilds GPU buffers, textures, bind groups,
  object resources, and chunk resources.
- `src/gpu/text.rs` owns the reusable text renderer: it bakes the bundled
  monospace face into one glyph atlas, lays retained `TextLine`s out into glyph
  quads, and owns the shared instance/uniform buffers and the panel/text
  pipelines. `src/shaders/text.wgsl` draws the panel and the glyphs.
- `src/gpu/debug.rs` builds the debug panel's text lines from the frame history,
  the current `RenderProfile`, chunk counts and the camera. `src/gpu/graph.rs`
  owns the frame-time graph's uniform, per-frame storage buffer, bind group,
  panel layout and text lines; `src/shaders/graph.wgsl` draws the stacked bars,
  reference line and legend squares.
- `src/gpu/types.rs` holds shared constants and CPU-layout mirror structs used
  across GPU resource and pass code.
- `src/profile.rs` holds the pure `FrameSample`/`FrameHistory` model, percentiles,
  slowest-frame selection and CSV formatting shared by the graph and the CLI.
- `src/shadows.rs` owns the pure shadow-grid bounds and world-voxel indexing;
  `src/shaders/shadows.wgsl` builds the caster bitmask and traces the sun rays,
  and `src/shaders/shadows_objects.wgsl` scatters object voxels into it.

Keep window initialization and public renderer lifecycle logic separate from
render-pass encoding, keep shared GPU layout definitions in `types.rs`, and keep
shadow pacing/queue logic in `shadows.rs` rather than growing `gpu.rs`.

## Controls

| Input             | Action                                              |
|-------------------|-----------------------------------------------------|
| `W A S D`/arrows  | Move camera (constant on-screen speed at any zoom)  |
| Mouse wheel       | Zoom (limits 0.4x to 4x)                            |
| `E` / `Q`         | Raise / lower the demo sphere by one layer          |
| `Z` / `X`         | Sway the demo tree's trunk; its limbs follow the spline |
| `P`               | Toggle pixel snapping (on by default), for comparing shimmer |
| `N`               | Toggle the normal overlay                           |
| `F3`              | Toggle the frame-time graph                         |
| `F4`              | Toggle the debug panel                              |
| `,` / `.`         | Move the debug focus layer down / up                |
| `[` / `]`         | Rotate the sun direction (hold to sweep continuously) |
| `R`               | Toggle shadow reception on the tumbling cube (it still casts) |
| —                 | The demo cube tumbles on all three axes automatically |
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

## GPU-side data

- **Chunk textures**: the world is an infinite plane of chunks. Each chunk is a
  `texture_2d_array<u32>`, format `R32Uint`, `CHUNK_SIZE x CHUNK_SIZE
  x TERRAIN_LAYERS`, usable both as a storage texture (for generation) and as a
  sampled texture (for rendering). `TERRAIN_LAYERS` is `MAX_TERRAIN_HEIGHT + 1`,
  so chunks stay as tall as the terrain even though objects and splines may use
  the full `WORLD_LAYERS` stack above it. Each texel is a material id; the array
  slice is the layer.
- **Layer stack**: `WORLD_LAYERS` is the number of layers objects and splines may
  occupy. Terrain only fills the lower `TERRAIN_LAYERS`; the layers above the
  terrain are empty for chunks but available to placed content.
- **Chunk normals**: every chunk also owns a matching `texture_2d_array<f32>`
  with format `Rgba8Snorm` (same size and layer count). The generation pass
  writes one surface normal per voxel into it, and the terrain passes sample it
  for shading and for the normal overlay.
- **Chunk offset**: a per-chunk uniform holding the chunk's world-space voxel
  offset, used by both the generator and the renderer to tile chunks and keep
  the repeating texture lookup continuous across chunk borders.
- **Layer bounds**: a per-chunk, per-layer bounding box of the non-Air region,
  so empty layers collapse to a degenerate quad. Terrain is generated on the
  GPU, so these are conservative full-chunk bounds up to `MAX_TERRAIN_HEIGHT`.
- **Material textures**: one repeating `16 x 16 x 16` RGBA8 albedo block per
  material, stacked along a single GPU `texture_3d` depth axis. A voxel of
  material `m` samples `(x mod 16, y mod 16, m * 16 + z mod 16)` in the
  **texture space of its volume**: terrain chunks use their world voxel, so the
  field tiles seamlessly across chunk borders, while a placed object maps the
  drawn voxel back through its inverse rotation into its own template, so its
  texture is glued to the body and does not slide when the object moves or
  turns. The blocks come from `assets/textures/<material>.vtex`,
  a small raw container read by `src/textures.rs`; regenerate the dummy assets
  with `python3 tools/generate_textures.py`.
- **Palette**: a uniform array of `vec4` per material id, with opacity in `.a`.
  Ids are indices only, never colours. Air has alpha 0 and draws nothing; Water
  has alpha `< 1` and is drawn translucently; every other material is fully
  opaque.
- **Globals**: a uniform (viewport, camera, zoom, projection parameters, the
  sun direction and the normal-overlay flag).

Terrain is generated **on the GPU** by a Perlin-noise compute shader (`cs_fill`
in `shaders/terrain.wgsl`): for each column it computes a height `h = noise(x, y)`
and then writes `Stone` (`z < h - 3`), `Dirt` (`z < h`), `Grass` (`z < h + 1`),
`Water` (`z < MAX_HEIGHT / 3`) or `Air` per voxel. It also writes the per-voxel
surface normal (see [Surface normals and shading](#surface-normals-and-shading)).
Voxel material ids never pass through the CPU. Chunks are generated at runtime as the camera moves: a
`CHUNK_VIEW_RADIUS`-chunk square around the camera stays loaded, and chunks that
leave it are returned to a bounded reuse pool and regenerated in place if the
camera returns, so crossing a chunk border does not reallocate their textures
or bind groups. Missing chunks are filled nearest-first and at most one per
frame, so a burst of new chunks cannot stall a frame. Swap `height` and/or
`material_at` in `shaders/terrain.wgsl` to change the world.

## Objects

A placed object is its type, a world position and an orientation:
`Object { kind, position, rotation, receives_shadows }` in `src/objects.rs`.
`position.xy` is the object's minimum corner in world voxel coordinates,
`position.z` is its base layer, and `rotation` is a quaternion about the
object's centre. `receives_shadows` (default `true`) selects whether the object
samples shadows: with it off every voxel is lit but still shaded by its normal
and the sun, while the object keeps casting shadows onto everything else. The
CPU keeps no per-instance voxels; only this small record ever crosses to the
GPU.

Object types live in `src/object_defs.rs`: one `fn() -> ObjectTemplate` builder
per shape, plus an entry in `DEFINITIONS`. The registry builds each template
once on first use and caches it, and everything else — names, sizes, layer
counts, GPU textures, per-layer bounds and draws — is derived from that map.
Adding a new object is a builder function and one `DEFINITIONS` entry.

Each template holds:

- voxel material ids for every local layer (`R32Uint` `texture_2d_array`),
- a per-voxel surface normal for every local layer (`Rgba8Snorm`
  `texture_2d_array`),
- a tight per-layer `[min_x, min_y, max_x, max_y]` box so each layer's quad
  only covers the occupied region,
- the local footprint and layer count.

The type's texture is the **original** and never changes. Each type also has a
rotation extent (the template's space diagonal, rounded up), and every placed
object owns a destination cube of that side. Every frame the GPU rotation pass
(`src/shaders/rotate.wgsl`) resamples the original into that cube: each
destination texel centre is mapped back through the inverse rotation, the
original material is copied, the surface normal is rotated forward, and the
per-layer bounds are rebuilt with atomics. The renderer then uploads one small
instance record (rotated cube origin + base layer) and draws the generated
layers exactly like any other volume. Rotation is therefore GPU-only: no CPU
copy of the voxels and no readback.

Objects are voxel **volumes**, the same kind of thing as a terrain chunk: the
shared `src/shaders/opaque.wgsl` pass draws both, and a chunk is simply a volume
whose single instance is snapped to its world offset. Each placed object draws
one volume (the generated cube); the pass projects each local layer like a
terrain layer, samples the volume's texture, `discard`s Air, and writes the
same linear depth. The demo cube tumbles around all three axes at different
rates, so a rotation can be watched from any combination of pitch, yaw and roll.
The sphere demo (`object_defs::SPHERE`, radius 5, `Orb` material) keeps its
identity orientation; `E`/`Q` move it up/down, letting the depth buffer occlude
it against the terrain as it is lowered into the ground.

## Curves and trees

A curve is a sequence of control points, each carrying a material and a width:
`CurvePoint { position, material, width }` in `src/curves.rs`. Positions and
widths are mutable at runtime (`CurveTree::set_position` / `translate_point` /
`set_width`), so a curve can be reshaped without rebuilding any GPU resource by
hand.

`CurveTree` arranges curves into a parent/child hierarchy. Each node owns a
`Curve` whose control points are expressed in a `CurveFrame` attached at a
normalised parameter `t` (`Attachment`) on its parent's spline, with local `+z`
along the parent tangent. Reshaping or translating a parent therefore carries
its whole subtree; root nodes have no parent and behave exactly like
independent curves. World curves are resolved parents-first (node index order is
always topological), so a child never needs its own update step.

The CPU never rasterises splines: it resolves each node's control points into
world space and uploads them, and `src/shaders/curves_raster.wgsl` evaluates the
**clamped uniform cubic B-spline** on the GPU, exactly matching the old CPU
rules. The first and last control points are repeated so the curve starts and
ends exactly on them, and interior points attract (shape) the smooth curve:

- the spline is sampled densely and walked across whole layers, so a steep
  segment still fills every layer it crosses,
- every sample snaps to the nearest whole voxel (`round`), and the voxel takes
  the material of the **control point nearest to that snapped voxel**,
- each sample carries a **width** that is linearly interpolated between the two
  control points bracketing it along the curve; the snapped sample is stamped as
  a voxel disc of that radius (`width < 1` covers just the snapped voxel, so
  default widths give a one-voxel line),
- every emitted voxel also gets an **albedo coordinate** expressed in the frame
  of the control-point pair bracketing it: distance along that segment plus the
  two perpendicular components. The coordinate is relative to the segment, so a
  moved (or turned) curve carries its texture with it; a two-point spline is a
  straight line whose texture behaves exactly like a rigid stick,
- a linear-probe hash set deduplicates voxels covered by several samples, and
  the record is derived from the voxel (first covering sample) so the result is
  independent of dispatch order.

Only opaque materials are emitted (`Air` and translucent materials such as
`Water` are dropped), so curves never need the transparent pass.

`CurveTree::geometry` caches the resolved control points and their sample layout
and only rebuilds when a control point changes. The renderer then uploads a few
kilobytes of control points (never voxels) and records one GPU compute pass; the
rasteriser writes the voxel buffer in place. The live voxel count stays on the
GPU: it is published as indirect draw and dispatch arguments, so the CPU never
learns how many voxels exist. Every voxel is drawn as a quad covering exactly
that voxel's footprint on its layer, so it shares the per-layer origin, scale
and pixel snapping of the opaque voxel pass; `src/shaders/curves.wgsl`
`discard`s translucent and Air materials, matching the "curves are opaque only"
rule. Moving one control point therefore uploads control points and rebuilds
voxels on the GPU instead of re-uploading the whole spline.

Leaves follow the same GPU-first rule and the same voxel grid. The CPU derives a
deterministic per-node leaf budget from the control polygon's length, scaled by
the tree's leaf density (`OakConfig::leaf_density`, exposed as
`--leaf-density=<factor>`), and uploads only the control points, point slices and
that budget.
`src/shaders/leaves_generate.wgsl` evaluates the B-spline, scatters one leaf per
budget slot from `(seed, node, leaf index)`, snaps its centre to a whole world
voxel and layer, assigns a pixel-art variant, and writes the instance array plus
indirect draw arguments; the leaf array is never uploaded or read back.
Generation reruns only when the `CurveTree` revision changes, so reshaping a
branch regenerates its canopy with identical leaf identities at the new
positions. `src/shaders/leaves.wgsl` draws each leaf as a 3x5 (or transposed
5x3) block of whole voxels on one integer layer in the opaque pass after the
curve voxels (same per-layer origins and depth ordering), hard-masks a
pixel-art leaf out of that block and draws everything with a single indirect
instanced draw. Leaves sample the active hard-shadow mask; they do not cast into
it.

The demo scene is a procedural oak from `src/trees.rs`: a deterministic branch
skeleton (the skeleton carries no leaf cards; leaf cards are derived on the GPU)
grown from a fixed seed, with `OakConfig::scale` exposed as
`--tree-scale=<factor>`. The generator uses a small seeded PRNG and ordered
iteration, so the same config always produces the same tree across sessions;
`Z`/`X` sway the trunk's middle control point and every attached limb follows.

## Surface normals and shading

Each voxel carries one normal that describes the **overall local surface
orientation**, not the face of a cube: a voxel is only ever a single pixel.

- **Terrain** normals are generated by the chunk compute pass. The height-field
  gradient (central differences over the 3x3 neighbouring columns) gives the
  smooth slope, and the shader adds the average direction toward every open
  voxel in the 26-neighbourhood. Face, edge and corner neighbours all count, so
  a near-surface subsurface voxel that is only diagonally adjacent to open
  space still gets a diagonal normal instead of a flat one. Still water has a
  flat `+z` normal; fully enclosed and isolated voxels fall back to `+z`.
- **Objects** compute their normals while the template is generated
  (`ObjectTemplate::new`), using the same 26-neighbourhood average over the
  object's voxel mask. A sphere gets smooth outward-facing normals and a cube
  gets axis-aligned face normals. Fully enclosed voxels inherit the normal of
  the nearest exposed voxel instead of a flat `+z`: the layer-at-a-time
  projection lets interior voxels peek out around the silhouette, so a
  subsurface voxel must shade like the surface it sits under. The normals are
  uploaded once per object type alongside its material texture, and the rotation
  pass rotates every one of them with the object.
- **Curves** have no occupancy field, so their normals come from the spline
  geometry: the radial direction from the curve's voxelised axis to the voxel,
  made perpendicular to the local tangent and biased toward `+z` so the visible
  top of the thin ribbon faces the viewer. Voxels on the axis use pure `+z`.
- **Leaves** are flat cards: every leaf stores a constant `+z` normal and shades
  as if its face points straight up, independent of the branch direction or the
  card's radial offset. This keeps the canopy's lighting even and avoids normal
  shimmer as leaves snap between layers.

An isolated voxel (every neighbour open) points straight up in all three cases.

Normals are stored as `Rgba8Snorm` (`Rgba8Snorm` texel arrays for terrain and
objects, a `vec3` in each curve voxel record) and drive **directional shading**
in every render pass. The sun direction is a uniform; each fragment multiplies
its albedo by `ambient + (1 - ambient) * max(dot(normal, sun), 0)`, so slopes
facing the sun brighten and those facing away darken. The sun is an
azimuth/elevation light (`src/sun.rs`): `[` and `]` rotate its azimuth in
`ROTATE_STEP` (~8.6°) increments, and holding either key keeps sweeping it.

Press `N` (or pass `--normals`) to toggle the **normal overlay**, which replaces
the lit albedo of every visible voxel - terrain, water, objects and curves -
with the standard RGB encoding `normal * 0.5 + 0.5`.

## Projection

Defined in `src/projection.rs` (CPU reference, unit-tested) and mirrored
line for line in `src/shaders/opaque.wgsl`, `src/shaders/transparent.wgsl`
and `src/shaders/curves.wgsl`:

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

1. **Opaque voxel pass** draws every opaque voxel volume in one pass - terrain
   chunks first, then object types - front to back (highest layer first) so
   early-Z can reject hidden fragments cheaply. The fragment shader looks up the
   texel and `discard`s Air and any translucent material, then writes the colour
   and the layer's linear depth with `LessEqual` and a tiny shader depth bias.
   Because object types are drawn after terrain, an object wins a same-layer tie
   against terrain but is still occluded by any nearer layer. This stores the
   nearest opaque surface per pixel in the depth buffer.
2. **Curve pass** draws opaque curve voxels the same way: `LessEqual` and a tiny
   shader depth bias, writing depth so water composites over them. Translucent
   and Air curve voxels are `discard`ed.
3. **Transparent pass** draws translucent materials (`0 < alpha < 1`) back to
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

## Shadows

Hard shadows come from the sun only and are resolved **once per opaque voxel**,
not once per screen pixel. A screen pixel that covers a voxel samples that
voxel's single shadow bit, so the ray work does not scale with resolution.

When the scene, grid bounds or sun direction changes, one rebuild is spread
over several frames:

1. **Caster bitmask**. A dense world-aligned grid (`src/shadows.rs` owns its
   bounds and indexing) is filled on the GPU with every opaque caster: analytic
   terrain (one column run per Perlin evaluation), placed-object voxels read from
   the shared per-type volume textures, and rasterised curve voxels.
2. **Ray pass**. For every opaque caster voxel in a grid column, a DDA ray is
   traced toward the sun through the caster bitmask. A voxel with a caster
   directly above it is blocked almost immediately, so only run tops tend to
   survive. The result is a second bitmask with one bit per voxel, set only for
   voxels that can see the sun.
3. The opaque fragment shader looks up its world voxel's bit and drops the sun
   diffuse term in shadow, keeping the ambient term. The curve rasteriser stores
   the same bit in each generated voxel, so the curve draw pass reads it without
   any CPU-side slot buffer; a position the completed mask has not seen yet stays
   lit instead of turning black. Terrain and curves therefore all cast onto and
   receive from each other, and objects cast onto them.
4. **Harvest**. Placed objects do not sample the world-space mask directly.
   Once a rebuild's rays are complete, a final pass resolves, for every solid
   voxel of each object's original template, the destination texel the rotation
   pass actually sampled it from at the pose the rebuild scattered its casters
   with, and stores that world result bit in the object's own *local* shadow
   volume, in template space. The opaque pass samples it through the same inverse
   rotation it uses for albedo, so moving or rotating an object carries its
   previous shadows along instead of reading uninitialised world bits at the new
   position. The destination texel is found with a round-trip search, not a plain
   forward round: `floor(inverse(...))` and a forward round are not exact
   inverses, and the old mismatch harvested a neighbouring voxel's bit and could
   leave stale shadows behind while an object turned. Template voxels the pose
   culls are written lit, so no stale bit survives a rotation. The same pass
   copies each rasterised curve voxel's world result into a stable slot keyed by
   its control-point span and local texture coordinate, so moving or deforming a
   spline keeps its previous shadows.
   The harvest is skipped only when the placed volume set changed shape (the next
   rebuild recreates it), so the object simply keeps its last shadows until then.
   Translucent water is unchanged: it composites over the shadowed opaque layer
   below it.

### Incremental rebuild

There are two shadow sets; the render passes sample the active one. A rebuild
writes the inactive set and swaps `active_shadow_set` only after every stage has
been submitted. Until then the previous complete result stays visible, so a
partially written mask is never sampled and there is no flicker.

A rebuild is a small stage machine (`ShadowStage` in `src/gpu/shadows.rs`):

- full rebuild: `Clear` -> `BuildCaster` -> `Scatter` -> `Rays` -> `Harvest`;
- sun-only rebuild (same grid and scene revision): `CopyCaster` ->
  `ClearResult` -> `Rays` -> `Harvest`.

`BuildCaster` and `Rays` iterate a FIFO of linear column ranges
(`ShadowQueue`). Each frame takes at most `--shadow-budget` columns from the
front range, writes `(start, count)` into a `ShadowBatch` uniform, and issues
one contiguous 1D compute dispatch. The final batch is partial, so the
workgroup covers exactly `count` invocations; there is no padding and no
per-column dispatch. The queue covers every column exactly once per stage, and
a unit test asserts that batches partition the grid for several budgets.

Cheap stages share a frame with the first column batch to amortise encoder and
dispatch overhead; only the column budget is capped. `Clear`, `CopyCaster`,
`Scatter` and `Harvest` are not batched: they touch the grid words, the placed
voxels or the object-local shadow volumes once per rebuild and must complete
before or after rays. Their measured cost is well below one ray batch (scatter
0.4–0.9 ms), so they do not need a budget of their own.

Sun-only rebuilds copy the caster section from the active set with
`copy_buffer_to_buffer` and clear only the result section, so a rotating sun
does not rebuild terrain casters.

If the target changes while a rebuild is in flight, the new target queues
behind it: the current job still finishes and swaps, then the next job recomputes
the whole new target. No partial invalidation is applied mid-job, so every
column is written exactly once with a consistent target. Rapid changes therefore
cannot starve or corrupt the active set; they only make the displayed shadows
lag by up to one rebuild.

### Cost and trade-offs

Measured in this sandbox (Intel UHD 620 through Mesa llvmpipe) on the default
160x160 grid (25,600 columns) with the sun spinning continuously. GPU times are
the per-batch duration reported by `--shadow-sync`; wall-clock FPS is
present-bound here and is not a useful shadow metric.

| Budget | Batches per ray stage | Measured ray batch | Terrain batch |
|--------|----------------------|--------------------|---------------|
| `0` (old) | 1 | 18.7–19.0 ms | 2–5 ms (all columns) |
| `8,000` | 4 | 5.7 ms avg, 6.5–8.4 ms with scatter | 1.2–2.1 ms |
| `3,000` | 9 | ~2.3–2.9 ms | 0.7–1.1 ms |

Trade-offs:

- The spike shrinks roughly with the budget, but a rebuild takes
  `ceil(columns / budget)` frames per column stage. At 8,000 columns the rays
  take four frames (about 0.2 s at 20 fps) and a full rebuild about eight frames
  including terrain. Shadows lag scene or sun changes by that amount; the last
  complete set is shown meanwhile.
- Smaller batches cost proportionally more: 8,000 columns cost ~5.0–5.7 ms per
  batch, while 3,000 cost ~2.3–2.9 ms, i.e. per-column throughput is lower at
  small budgets because each batch pays dispatch and barrier overhead. The first
  batch after startup is a few milliseconds slower (pipeline warm-up). 8,000 is
  the default balance; lower it for latency spikes, raise it to reduce total
  rebuild time.
- A grid that grows while a rebuild is in flight finishes the old grid first.
  Columns outside the old grid sample as unshadowed (lit) until the swap, so
  newly loaded chunks can be briefly brighter. This is bounded by one rebuild.
- `--shadow-sync` itself adds a full pipeline drain per batch and is only for
  measurement. The normal path submits once per frame with no polling, no
  readback and no CPU copy of the mask.

The grid covers every loaded chunk plus placed objects and curves, capped at
`SHADOW_GRID_MAX_DIM` (384) columns per axis. Rays are capped at
`SHADOW_MAX_DISTANCE` (256 voxels), which also bounds a sun at the horizon.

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
- Objects are opaque only: the unified opaque pass discards translucent
  materials, and object layers cannot be edited at runtime. Object hit-testing
  and collision are out of scope.
- Curves are opaque only and one voxel thick: translucent control-point regions
  are dropped by the GPU rasteriser, and there is no radius/tube thickness or
  per-curve hit-testing.
- Shadows are hard, sun-only and cached: there are no soft shadows, no other
  light sources, and a caster/object outside the bounded shadow grid is treated
  as empty. The shadow pass re-runs when the chunk set, objects or curves change
  and whenever the sun is rotated. Rebuilds are incremental, so the displayed
  shadows lag those changes by up to one budgeted rebuild; the budget is fixed
  at startup (`--shadow-budget`).
