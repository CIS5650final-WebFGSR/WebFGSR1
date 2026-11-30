// WGSL port of Mob-FGSR resources/FrameGeneration/Reproject_I.comp
// (https://github.com/Mob-FGSR/MobFGSR, CC BY-NC 4.0).
//
// Splat each render-resolution pixel of t1 to interpolation time δ.
// The quadratic uses equally spaced positions p(1) = uv,
// p(0) = uv - mv_t1 and p(-1) = p(0) - mv_t0:
//   p(δ) = uv + (-1 + δ/2 + δ²/2) mv_t1 + (δ/2 - δ²/2) mv_t0.
// atomicMin on the packed depth and offset keeps the nearest surface.
// Reprojection uses a WGSL storage buffer. Off-screen t0 lookups use the
// nearest edge texel, and invalid previous motion falls back to linear.

#include "fgCommon.wgsl"

@group(0) @binding(0) var<uniform> params : FGParams;
// t1 (later rendered frame): rg = dilated MV (t0 -> t1), b = dilated depth
@group(0) @binding(1) var dilatedCur : texture_2d<f32>;
// t0 (earlier rendered frame): rg = dilated MV (t-1 -> t0), b = dilated depth
@group(0) @binding(2) var dilatedPrev : texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> reprojection : array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
    let size = vec2i(params.renderSize.xy);
    let pos_t1 = vec2i(id.xy);

    if (any(pos_t1 >= size)) {
        return;
    }

    let uv = (vec2f(pos_t1) + vec2f(0.5)) * params.renderSize.zw;
    let dilated_t1 = textureLoad(dilatedCur, pos_t1, 0);
    let mv_t1 = dilated_t1.xy * params.thresholds.w;

    var uvDelta : vec2f;
    if (params.thresholds.z < 0.5) {
        uvDelta = uv - mv_t1 * (1.0 - params.delta.x);
    } else {
        let pos_t0 = clampTexel(vec2i((uv - mv_t1) * params.renderSize.xy), size);
        let mv_t0 = textureLoad(dilatedPrev, pos_t0, 0).xy * params.thresholds.w;
        uvDelta = uv + (-1.0 + params.delta.y + params.delta.w) * mv_t1 + (params.delta.y - params.delta.w) * mv_t0;
    }

    if (all(uvDelta >= vec2f(0.0)) && all(uvDelta <= vec2f(1.0))) {
        // Map UV 1 to the last cell.
        let posDelta = min(vec2i(uvDelta * params.renderSize.xy), size - vec2i(1));
        let depth = dilated_t1.z;
        let data = packReprojectionDataToUint(depth, pos_t1, posDelta);
        atomicMin(&reprojection[posDelta.y * size.x + posDelta.x], data);
    }
}
