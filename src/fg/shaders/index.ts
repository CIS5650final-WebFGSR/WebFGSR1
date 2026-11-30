// WGSL sources of the frame-generation compute passes, with the binding names
// the TypeScript side hands to ComputeShader's bindingsMapping (binding index
// = position in the list, group 0).
//
// WGSL has no preprocessor, so `#include "fgCommon.wgsl"` is resolved here at
// module-load time (one level, one shared file), like src/sr/shaders/index.ts
// does for common.wgsl. tools/validate-wgsl.mjs loads this module (through
// Vite) and checks every entry: compilation, an auto-layout pipeline, and that
// the WGSL declares exactly `bindings`, each one used by the entry point.

import fgCommonSource from "./fgCommon.wgsl?raw";
import clearRaw from "./clear.wgsl?raw";
import reprojectRaw from "./reproject.wgsl?raw";
import fillRaw from "./fill.wgsl?raw";
import warpRaw from "./warp.wgsl?raw";
import blendRaw from "./blend.wgsl?raw";

const INCLUDE_COMMON = '#include "fgCommon.wgsl"';

function resolveIncludes(source: string, name: string): string {
    if (!source.includes(INCLUDE_COMMON)) {
        throw new Error(`FG shader ${name} does not include fgCommon.wgsl`);
    }
    // function replacement: a string replacement would interpret `$` patterns
    return source.replace(INCLUDE_COMMON, () => fgCommonSource);
}

export interface FGShaderSource {
    readonly source: string;
    /** binding names in binding-index order (group 0) */
    readonly bindings: readonly string[];
}

export const FG_SHADERS = {
    /** Clear.comp: reprojection <- INVALID (render res). */
    clear: {
        source: resolveIncludes(clearRaw, "clear"),
        bindings: ["params", "reprojection"],
    },
    /** Reproject_I.comp: splat t1 pixels to the generated frame (render res). */
    reproject: {
        source: resolveIncludes(reprojectRaw, "reproject"),
        bindings: ["params", "dilatedCur", "dilatedPrev", "reprojection"],
    },
    /** Fill.comp: fill holes / cracks of the reprojection (render res). */
    fill: {
        source: resolveIncludes(fillRaw, "fill"),
        bindings: ["params", "reprojection", "filled"],
    },
    /** Warp_I.comp: fetch and fuse both endpoints (presentation res). */
    warp: {
        source: resolveIncludes(warpRaw, "warp"),
        bindings: ["params", "reprojection", "colorCur", "colorPrev", "dilatedCur", "dilatedPrev", "fgOut"],
    },
    /** Cross-fade baseline (not in the reference, no fgCommon). */
    blend: {
        source: blendRaw,
        bindings: ["params", "colorA", "colorB", "blendOut"],
    },
} as const satisfies Record<string, FGShaderSource>;
