// Adapted from Mob-FGSR's resources/Uniforms.glsl, resources/Packing.glsl and
// resources/Sample.glsl (https://github.com/Mob-FGSR/MobFGSR, CC BY-NC 4.0).
// The WGSL sampler evaluates the reference's Catmull-Rom weights directly.
//
// Conventions (same as the SR passes, see src/sr/shaders/common.wgsl):
//   uv            = (texel + 0.5) / size, texel row 0 = bottom of the image
//   motion vector = uv_current - uv_previous (so prevUV = uv - mv)
//   depth         = linear view depth / DEPTH_RANGE, capped at 1 (sky)
//   time          = t0 earlier rendered frame ("prev"), t1 later rendered
//                   frame ("cur"); the generated frame sits at delta in (0, 1).
//                   The MVs of t1 describe t0 -> t1, those of t0 describe
//                   t-1 -> t0 (the reference's previous motion vectors).

struct FGParams {
    renderSize : vec4f,        // w, h, 1/w, 1/h  (grid of the depth / MV / reprojection data)
    presentationSize : vec4f,  // W, H, 1/W, 1/H  (colour inputs and output)
    delta : vec4f,             // δ, δ/2, 1.5δ, δ²/2  (reference cb.delta)
    // x: depth_diff_threshold_fg   y: color_diff_threshold_fg
    // z: 1 = quadratic motion (reference), 0 = linear
    // w: motion scale applied to every MV read (1 = normal; 0 = no motion compensation; -1 = flipped, validation only)
    thresholds : vec4f,
};

// "Nothing was reprojected here" (Clear.comp / Fill.comp / Warp_I.comp:
// #define INVALID uint(0xFFFFFFFF)). It is the largest u32, so atomicMin
// replaces it with any real entry.
const INVALID : u32 = 0xFFFFFFFFu;

// Fusion case codes written to the alpha channel of the FG output as
// f32(code) / 15 (decoded by debugViz.wgsl mode 5).
const CASE_SIMILAR : u32 = 0u;       // both endpoints valid, colours similar -> nearest endpoint in time
const CASE_MIX : u32 = 1u;           // both endpoints valid, colours differ -> mix(c0, c1, delta)
const CASE_OCCLUSION_T1 : u32 = 2u;  // depth mismatch (occlusion) -> t1 chosen (farther)
const CASE_OCCLUSION_T0 : u32 = 3u;  // depth mismatch (occlusion) -> t0 chosen (farther)
const CASE_T0_OFFSCREEN : u32 = 4u;  // t0 sample off-screen -> t1
const CASE_T1_OFFSCREEN : u32 = 5u;  // t1 sample off-screen -> t0
const CASE_HOLE : u32 = 8u;          // flag: the (filled) reprojection had no entry (linear fallback)

const depthBits : u32 = 11u;
const xBits : u32 = 11u;
const yBits : u32 = 10u;

// GLSL declares minX / minY as uint and reinterprets them through ivec2();
// they are plain i32 here: -1024 and -512.
const maxDepth : u32 = (1u << depthBits) - 1u;   // 2047
const minX : i32 = -(1i << (xBits - 1u));        // -1024
const maxX : i32 = (1i << (xBits - 1u)) - 1i;    // 1023
const minY : i32 = -(1i << (yBits - 1u));        // -512
const maxY : i32 = (1i << (yBits - 1u)) - 1i;    // 511

// Pack (depth, relativePos.xy) to 11/11/10 uint
// Depth precision: 0.0004882
// RelativePos.x range: [-1024, 1023]
// RelativePos.y range: [-512, 511]
// Bits 31..21 = depth (so atomicMin keeps the nearest surface), 20..10 =
// x offset + 1024, 9..0 = y offset + 512, offset = targetPos - sourcePos.
fn packReprojectionDataToUint(depth : f32, sourcePos : vec2i, targetPos : vec2i) -> u32 {
    let uDepth = u32(f32(maxDepth) * clamp(depth, 0.0, 1.0)); // truncation, as GLSL uint()
    let relativePos = clamp(targetPos - sourcePos, vec2i(minX, minY), vec2i(maxX, maxY));
    let uRelativePos = vec2u(relativePos - vec2i(minX, minY));

    let result = (uDepth << (32u - depthBits)) | (uRelativePos.x << yBits) | (uRelativePos.y);

    return result;
}

// INVALID decodes to depth 1 (Fill.comp relies on this for empty centres).
fn unpackDepthFromUint(reprojectionData : u32) -> f32 {
    let uDepth = reprojectionData >> (32u - depthBits);
    return f32(uDepth) / f32(maxDepth);
}

fn unpackSourcePosFromUint(reprojectionData : u32, targetPos : vec2i) -> vec2i {
    let uRelativeX = (reprojectionData >> yBits) & ((1u << xBits) - 1u);
    let uRelativeY = reprojectionData & ((1u << yBits) - 1u);
    let relativePos = vec2i(i32(uRelativeX), i32(uRelativeY)) + vec2i(minX, minY);
    let sourcePos = targetPos - relativePos;
    return sourcePos;
}

// Clamp loads to the nearest edge texel.
fn clampTexel(p : vec2i, size : vec2i) -> vec2i {
    return clamp(p, vec2i(0), size - vec2i(1));
}

fn catmullRomWeights(t : f32) -> vec4f {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4f(
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2);
}

// Equivalent of sampleWithLut(tex, uv, textureSize, lut): 4x4 taps around uv,
// separable Catmull-Rom weights (what lut.exr tabulates), normalised by the
// weight sum. Same math as sampleHistory() in src/sr/shaders/blendHistory.wgsl.
// The reference finds the footprint with center = round(uv * size) and
// samplePos11 = ivec2(center - 0.5); for center >= 1 that is exactly
// floor(uv * size - 0.5) used here (and its LUT coordinate d is our t). For
// center <= 0 (within half a texel of the left/bottom border, or off-screen)
// GLSL's truncation toward zero moves the reference's footprint one texel
// up/right; here it stays centred. Every tap is clamped to [0, size - 1]
// (the reference's clampCoord() leaves the column/row of the centre tap
// unclamped).
fn sampleCatmullRom(tex : texture_2d<f32>, uv : vec2f, size : vec2f) -> vec3f {
    let isize = vec2i(size);
    let fPos = uv * size - vec2f(0.5);
    let base = floor(fPos);
    let t = fPos - base;
    let ibase = vec2i(base);
    let wx = catmullRomWeights(t.x);
    let wy = catmullRomWeights(t.y);

    var result = vec3f(0.0);
    var weightSum = 0.0;
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let p = clampTexel(ibase + vec2i(i - 1, j - 1), isize);
            let w = wx[i] * wy[j];
            result += textureLoad(tex, p, 0).rgb * w;
            weightSum += w;
        }
    }
    return result / weightSum;
}
