// WebFGSR - frame generation step 1: clear the reprojection buffer.
//
// WGSL port of Mob-FGSR resources/FrameGeneration/Clear.comp
// (https://github.com/Mob-FGSR/MobFGSR, CC BY-NC 4.0).
//
// Every render-resolution cell of the reprojection buffer is set to INVALID
// ("nothing reprojected here"); Reproject_I then atomicMin()s real entries
// into it. Run as a compute pass rather than a buffer clear so it is recorded
// on the engine's render encoder in call order with the other passes.
//
// Differences from the reference:
//   - the reprojection is a storage buffer (index y * w + x) instead of an
//     r32ui image,
//   - out-of-range invocations of the rounded-up dispatch return early (the
//     reference relies on imageStore dropping out-of-range writes).

#include "fgCommon.wgsl"

@group(0) @binding(0) var<uniform> params : FGParams;
@group(0) @binding(1) var<storage, read_write> reprojection : array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
    let size = vec2i(params.renderSize.xy);
    let pos = vec2i(id.xy);                                    // Clear.comp:28
    if (any(pos >= size)) {
        return;
    }
    reprojection[pos.y * size.x + pos.x] = INVALID;            // Clear.comp:29
}
