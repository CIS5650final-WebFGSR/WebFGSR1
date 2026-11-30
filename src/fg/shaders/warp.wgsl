// WGSL port of Mob-FGSR resources/FrameGeneration/Warp_I.comp
// (https://github.com/Mob-FGSR/MobFGSR, CC BY-NC 4.0).
//
// Read the render-resolution reprojection and solve the same parabola as
// reproject.wgsl for both sample positions given p(δ) = uv:
//   p(0) = uv - (δ/2 + δ²/2) mv_t1 - (δ/2 - δ²/2) mv_t0
//   p(1) = p(0) + mv_t1
// Holes use t0 motion and a linear path. The warp samples both colours with
// analytic Catmull-Rom weights and uses depth to resolve occlusions.
// Test the packed INVALID marker directly because Fill can move a valid
// source coordinate outside the image, including to (-1, -1).

#include "fgCommon.wgsl"

@group(0) @binding(0) var<uniform> params : FGParams;
// filled reprojection (or the raw one when Fill is disabled), render res
@group(0) @binding(1) var<storage, read> reprojection : array<u32>;
// SR outputs of t1 (later) and t0 (earlier), presentation res
@group(0) @binding(2) var colorCur : texture_2d<f32>;
@group(0) @binding(3) var colorPrev : texture_2d<f32>;
// rg = dilated MV, b = dilated depth of t1 (MV t0 -> t1) and t0 (MV t-1 -> t0), render res
@group(0) @binding(4) var dilatedCur : texture_2d<f32>;
@group(0) @binding(5) var dilatedPrev : texture_2d<f32>;
// rgb = generated colour, a = fusion case code / 15
@group(0) @binding(6) var fgOut : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
    let sizeHR = vec2i(params.presentationSize.xy);
    let sizeLR = vec2i(params.renderSize.xy);
    let pos = vec2i(id.xy);
    if (any(pos >= sizeHR)) {
        return;
    }
    let uv = (vec2f(pos) + vec2f(0.5)) * params.presentationSize.zw;
    let scaledPos = min(vec2i(uv * params.renderSize.xy), sizeLR - vec2i(1));

    let packedData = reprojection[scaledPos.y * sizeLR.x + scaledPos.x];
    let hole = packedData == INVALID;
    var mv_t1 : vec2f;
    var posBeforeReprojection = vec2i(-1, -1);
    if (hole) {
        mv_t1 = textureLoad(dilatedPrev, scaledPos, 0).xy * params.thresholds.w;
    } else {
        posBeforeReprojection = unpackSourcePosFromUint(packedData, scaledPos);
        mv_t1 = textureLoad(dilatedCur, clampTexel(posBeforeReprojection, sizeLR), 0).xy * params.thresholds.w;
    }

    var sampleUV_t1 : vec2f;
    var sampleUV_t0 : vec2f;
    if (hole || params.thresholds.z < 0.5) {
        sampleUV_t1 = uv + mv_t1 * (1.0 - params.delta.x);
        sampleUV_t0 = uv - mv_t1 * params.delta.x;
    } else {
        // Keep the decoded position for UV math and clamp only the lookup.
        let uv_t1 = (vec2f(posBeforeReprojection) + vec2f(0.5)) * params.renderSize.zw;
        let uv_t0 = uv_t1 - mv_t1;
        let pos_t0 = clampTexel(vec2i(floor(uv_t0 * params.renderSize.xy)), sizeLR);
        let mv_t0 = textureLoad(dilatedPrev, pos_t0, 0).xy * params.thresholds.w;
        sampleUV_t0 = uv + (-params.delta.y - params.delta.w) * mv_t1 + (-params.delta.y + params.delta.w) * mv_t0;
        sampleUV_t1 = mv_t1 + sampleUV_t0;
    }

    let samplePos_LR_t1 = clampTexel(vec2i(sampleUV_t1 * params.renderSize.xy), sizeLR);
    let samplePos_LR_t0 = clampTexel(vec2i(sampleUV_t0 * params.renderSize.xy), sizeLR);

    let color_t1 = sampleCatmullRom(colorCur, sampleUV_t1, params.presentationSize.xy);
    let color_t0 = sampleCatmullRom(colorPrev, sampleUV_t0, params.presentationSize.xy);
    let depth_t1 = textureLoad(dilatedCur, samplePos_LR_t1, 0).z;
    let depth_t0 = textureLoad(dilatedPrev, samplePos_LR_t0, 0).z;

    var color : vec3f;
    var code : u32;
    let depthDiff = abs(depth_t0 - depth_t1);
    if (any(sampleUV_t0 < vec2f(0.0)) || any(sampleUV_t0 > vec2f(1.0))) {
        color = color_t1;
        code = CASE_T0_OFFSCREEN;
    } else if (any(sampleUV_t1 < vec2f(0.0)) || any(sampleUV_t1 > vec2f(1.0))) {
        color = color_t0;
        code = CASE_T1_OFFSCREEN;
    } else if (depthDiff < params.thresholds.x) {
        // When colours agree, choose the endpoint closer in time.
        let colorDiff = abs(color_t1 - color_t0);
        let lumaDiff = colorDiff.r * 0.5 + (colorDiff.b * 0.5 + colorDiff.g);
        if (lumaDiff < params.thresholds.y) {
            color = select(color_t1, color_t0, params.delta.x < 0.5);
            code = CASE_SIMILAR;
        } else {
            color = mix(color_t0, color_t1, params.delta.x);
            code = CASE_MIX;
        }
    } else {
        // A depth mismatch favours the farther surface being revealed or hidden.
        if (depth_t1 > depth_t0) {
            color = color_t1;
            code = CASE_OCCLUSION_T1;
        } else {
            color = color_t0;
            code = CASE_OCCLUSION_T0;
        }
    }
    if (hole) {
        code |= CASE_HOLE;
    }

    textureStore(fgOut, pos, vec4f(color, f32(code) / 15.0));
}
