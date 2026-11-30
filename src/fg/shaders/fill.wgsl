// WGSL port of Mob-FGSR resources/FrameGeneration/Fill.comp
// (https://github.com/Mob-FGSR/MobFGSR, CC BY-NC 4.0).
//
// Fill cracks in the reprojection using the nearest valid foreground
// neighbour. Keep the centre if a 2x2 square around it has no foreground
// candidates. Copying the packed offset moves the source along the same
// displacement as the chosen neighbour.

#include "fgCommon.wgsl"

@group(0) @binding(0) var<uniform> params : FGParams;
// raw reprojection written by Reproject_I
@group(0) @binding(1) var<storage, read> reprojection : array<u32>;
@group(0) @binding(2) var<storage, read_write> filled : array<u32>;

fn SETBIT(x : u32) -> u32 {
    return 1u << x;
}
const FILL_DEPTH_DIFF_THRESHOLD : f32 = 0.0005;

// idx = 3 * (dx + 1) + (dy + 1).
const offsets = array<vec2i, 9>(
    vec2i(-1, -1),
    vec2i(-1, 0),
    vec2i(-1, 1),
    vec2i(0, -1),
    vec2i(0, 0),
    vec2i(0, 1),
    vec2i(1, -1),
    vec2i(1, 0),
    vec2i(1, 1));

fn selectValidNeighbor(centerPos : vec2i, centerDepth : f32, idx : u32,
                       nearestDepth : ptr<function, f32>, selectedData : ptr<function, u32>, mask : ptr<function, u32>) {
    let size = vec2i(params.renderSize.xy);
    let neighborPos = centerPos + offsets[idx];
    if (any(neighborPos < vec2i(0)) || any(neighborPos >= size)) {
        return;
    }

    let neighborData = reprojection[neighborPos.y * size.x + neighborPos.x];
    let neighborValid = neighborData != INVALID;
    let neighborDepth = unpackDepthFromUint(neighborData);

    let diff = centerDepth - neighborDepth;
    if (neighborValid && diff > FILL_DEPTH_DIFF_THRESHOLD) {
        if (neighborDepth < *nearestDepth) {
            *nearestDepth = neighborDepth;
            *selectedData = neighborData;
        }
    } else {
        *mask |= SETBIT(idx);
    }
}

/*
    idx:
    0 1 2
    3 4 5
    6 7 8
    Rows index dx and columns index dy. Each mask includes the centre, idx 4.
*/
const rejectionMasks = array<u32, 4>(
    (1u << 0u) | (1u << 1u) | (1u << 3u) | (1u << 4u),
    (1u << 1u) | (1u << 2u) | (1u << 4u) | (1u << 5u),
    (1u << 3u) | (1u << 4u) | (1u << 6u) | (1u << 7u),
    (1u << 4u) | (1u << 5u) | (1u << 7u) | (1u << 8u));

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
    let size = vec2i(params.renderSize.xy);
    let pos = vec2i(id.xy);
    if (any(pos >= size)) {
        return;
    }

    let centerData = reprojection[pos.y * size.x + pos.x];
    let centerDepth = unpackDepthFromUint(centerData);
    var nearestDepth = 1.0;
    var selectedData = INVALID;
    var mask = SETBIT(4u);

    selectValidNeighbor(pos, centerDepth, 0u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 1u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 2u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 3u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 5u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 6u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 7u, &nearestDepth, &selectedData, &mask);
    selectValidNeighbor(pos, centerDepth, 8u, &nearestDepth, &selectedData, &mask);

    let reject =
        ((mask & rejectionMasks[0]) == rejectionMasks[0]) ||
        ((mask & rejectionMasks[1]) == rejectionMasks[1]) ||
        ((mask & rejectionMasks[2]) == rejectionMasks[2]) ||
        ((mask & rejectionMasks[3]) == rejectionMasks[3]);

    var result = 0u;
    if (reject) {
        if (centerData != INVALID) {
            result = centerData;
        } else {
            result = INVALID;
        }
    } else {
        result = selectedData;
    }
    filled[pos.y * size.x + pos.x] = result;
}
