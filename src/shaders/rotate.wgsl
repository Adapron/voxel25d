// Generates the voxel layers of one rotated object from its original template.
//
// The CPU uploads a rotation and the template is never modified. For each texel
// of the destination cube (the template's space diagonal, so every orientation
// fits) the shader maps the texel centre back into template space with the
// inverse rotation, samples the original material and normal volumes, rotates
// the normal forward, and writes both. It also accumulates the tight per-layer
// bounds the draw pass uses to cull empty layers.
//
// Every destination texel is written each frame (Air included), so a rotation
// never leaves stale voxels behind. The CPU resets the bounds buffer to the
// empty box before the dispatch and rewrites it through atomics here.
//
// WGSL has no `#include`: the layouts below mirror `RotateParams` and the volume
// textures in src/gpu/types.rs.

struct RotateParams {
    // Rows of the inverse rotation, applied to destination voxels.
    inverse: array<vec4<f32>, 3>,
    // Rows of the forward rotation, applied to surface normals.
    forward: array<vec4<f32>, 3>,
    // Original template extent `(width, height, layers)`.
    source_size: vec4<f32>,
    // Destination cube extent `(side, side, side)`.
    dest_size: vec4<f32>,
};

// Group 0: the original object type, shared by every placed instance of it.
@group(0) @binding(0) var source_layers: texture_2d_array<u32>;
@group(0) @binding(1) var source_normals: texture_2d_array<f32>;

// Group 1: the destination volume owned by one placed object.
@group(1) @binding(0) var<uniform> params: RotateParams;
@group(1) @binding(1) var dest_layers: texture_storage_2d_array<r32uint, write>;
@group(1) @binding(2) var dest_normals: texture_storage_2d_array<rgba8snorm, write>;
// `[min_x, min_y, max_x + 1, max_y + 1]` per destination layer.
@group(1) @binding(3) var<storage, read_write> bounds: array<atomic<u32>>;

fn transform(rows: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rows[0].xyz, v),
        dot(rows[1].xyz, v),
        dot(rows[2].xyz, v),
    );
}

@compute @workgroup_size(64)
fn cs_rotate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let side = u32(params.dest_size.x + 0.5);
    let index = gid.x;
    if index >= side * side * side {
        return;
    }
    let k = index / (side * side);
    let rem = index % (side * side);
    let j = rem / side;
    let i = rem % side;

    let dest = params.dest_size.xyz;
    let source = params.source_size.xyz;

    // Destination texel centre relative to the destination cube centre, mapped
    // back into template space and re-centred on the template. The containing
    // source voxel is `floor` of that continuous coordinate; voxel `n` spans
    // `[n, n + 1)`, so an identity rotation maps texel centres exactly.
    let dst_centre = vec3<f32>(f32(i), f32(j), f32(k)) + vec3<f32>(0.5) - dest * 0.5;
    let src_centre = transform(params.inverse, dst_centre);
    let src = src_centre + source * 0.5;
    let cell = vec3<i32>(floor(src));

    var material = 0u;
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    if cell.x >= 0 && cell.y >= 0 && cell.z >= 0
        && f32(cell.x) < source.x
        && f32(cell.y) < source.y
        && f32(cell.z) < source.z {
        material = textureLoad(source_layers, cell.xy, cell.z, 0).r;
        if material != 0u {
            let source_normal = textureLoad(source_normals, cell.xy, cell.z, 0).xyz;
            normal = normalize(transform(params.forward, source_normal));
        }
    }

    let coords = vec2<i32>(i32(i), i32(j));
    textureStore(dest_layers, coords, i32(k), vec4<u32>(material, 0u, 0u, 0u));
    textureStore(dest_normals, coords, i32(k), vec4<f32>(normal, 0.0));

    if material != 0u {
        let base = k * 4u;
        atomicMin(&bounds[base], i);
        atomicMin(&bounds[base + 1u], j);
        atomicMax(&bounds[base + 2u], i + 1u);
        atomicMax(&bounds[base + 3u], j + 1u);
    }
}
