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

Per frame the CPU issues one instanced draw **per chunk**: one quad per layer
(6 vertices each). The quad only bounds the layer on screen; it is not voxel
geometry. All per-voxel work happens in the fragment shader.

## GPU-side data

- **Chunk textures**: the world is an infinite plane of chunks. Each chunk is a
  `texture_2d_array<u32>`, format `R32Uint`, `CHUNK_SIZE x CHUNK_SIZE
  x WORLD_LAYERS`, usable both as a storage texture (for generation) and as a
  sampled texture (for rendering). Each texel is a material id; the array slice
  is the layer.
- **Chunk offset**: a per-chunk uniform holding the chunk's world-space voxel
  offset, used by both the generator and the renderer to tile chunks and keep
  the checkerboard continuous.
- **Layer bounds**: a per-chunk, per-layer bounding box of the non-Air region,
  so empty layers collapse to a degenerate quad. Terrain is generated on the
  GPU, so these are conservative full-chunk bounds up to `MAX_TERRAIN_HEIGHT`.
- **Palette**: a uniform array of `vec4`, `[primary, secondary]` per material id.
  Ids are indices only, never colours. Air has alpha 0 and is the only
  non-opaque material. `secondary` is used on a checkerboard of texels so
  individual voxels are visible.
- **Globals**: a uniform (viewport, camera, zoom, projection parameters).

Terrain is generated **on the GPU** by a Perlin-noise compute shader (`cs_fill`
in `shader.wgsl`): for each column it computes a height `h = noise(x, y)` and
then writes `Stone` (`z < h - 3`), `Dirt` (`z < h`), `Grass` (`z < h + 1`),
`Water` (`z < MAX_HEIGHT / 3`) or `Air` per voxel. Voxel material ids never pass
through the CPU. Chunks are generated at runtime as the camera moves: a
`CHUNK_VIEW_RADIUS`-chunk square around the camera stays loaded, and chunks that
leave it are dropped (regenerated if the camera returns). Swap `height` and/or
`material_at` in `shader.wgsl` to change the world.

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
(the camera axis).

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

The demo world is a flat grass-over-dirt-over-stone terrain. Within a column
the layers stack cleanly and the depth test keeps the nearest solid texel at
each pixel; the grass, dirt and stone bands show up as the stepped sides.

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
