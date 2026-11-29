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

Needs a recent stable Rust (developed on 1.100) and a Vulkan / Metal / DX12 GPU.

## Controls

| Input             | Action                                              |
|-------------------|-----------------------------------------------------|
| `W A S D`/arrows  | Move camera (constant on-screen speed at any zoom)  |
| Mouse wheel       | Zoom (limits 0.4x to 4x)                            |
| `P`               | Toggle pixel snapping (on by default), for comparing shimmer |
| `Esc`             | Quit                                                |

## Rendering concept

The camera hovers above a stack of horizontal layers looking straight down.
Layer `z` is a plane at depth `d = camera_height - z`. It is drawn as one
screen-parallel quad whose scale is `zoom * focal / d` pixels per voxel, so
higher (closer) layers are larger and slide faster when the camera moves
(parallax). A column of voxels piled up through several layers therefore shows
its sides as stepped bands.

Per frame the CPU issues a single instanced draw: **one quad per layer** (12
instances, 6 vertices each). The quad only bounds the layer on screen; it is
not voxel geometry. All per-voxel work happens in the fragment shader.

## GPU-side data

- **Layer texture**: one `texture_2d_array<u32>`, format `R8Uint`, 96 x 96 x 12.
  Each texel is a material id; the array slice is the layer.
- **Palette**: a uniform array of `vec4`, `[primary, secondary]` per material id.
  Ids are indices only, never colours. Air has alpha 0 and is the only
  non-opaque material. `secondary` is used on a checkerboard of texels so
  individual voxels are visible.
- **Globals**: a 64-byte uniform (viewport, camera, zoom, projection parameters).

The world is defined by a pure function `world::demo_material(x, y, z)`. The
upload writes one layer at a time through a single 96 x 96 scratch buffer that
is dropped afterwards. The CPU never holds the full grid, and nothing reads
GPU data back.

## Projection

Defined in `src/projection.rs` (CPU reference, unit-tested) and mirrored
line for line in `src/shader.wgsl`:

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
(the camera axis), which is why the pyramid and tower lean away from it.

## Occlusion

Occlusion uses the hardware depth buffer, which is why every material except
Air (Water included) is fully opaque and no blending is used:

1. Layers are drawn front to back (highest layer first) so early-Z can reject
   hidden fragments cheaply.
2. The fragment shader looks up the texel. For Air it calls `discard`, which
   writes neither colour nor depth, so empty voxels never hide anything.
3. Otherwise it writes the colour, and the depth test (`Less`, `Depth32Float`)
   keeps the nearest opaque texel at each pixel. The depth value is the layer's
   linear depth, so occlusion is resolved per pixel and per texel, not per
   layer plane.

Occlusion test material in the demo world: a bridge slab at layer 8 over the
void, a striped tower rising to layer 10, a stepped pyramid up to layer 6, and a
floating slab at layer 4 above the lake. Because each height has its own scale
and parallax, these overlap on screen as the camera moves and should always
show the nearest solid texel. The void is a hole through every layer and shows
the background.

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
- The demo world is a pure function evaluated at start-up. There is no
  runtime editing and no GPU-side generation.
- One draw covers all layers; fully hidden layers are still rasterised (early-Z
  rejects most of the work, but there is no culling).
