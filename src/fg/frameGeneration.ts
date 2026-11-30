// Mob-FGSR interpolation (OffscreenRenderer::interpolate) and the cross-fade
// baseline. Reprojection and hole filling run at render resolution. The warp
// samples the two reconstructed colour frames at presentation resolution.
// Each dispatch records a separate compute pass, and its storage writes are
// visible to the next pass.

import "@babylonjs/core/Engines/WebGPU/Extensions/engine.computeShader";
import { StorageBuffer } from "@babylonjs/core/Buffers/storageBuffer";
import { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { ComputeShader } from "@babylonjs/core/Compute/computeShader";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { WebGPUEngine } from "@babylonjs/core/Engines/webgpuEngine";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";

import { createStorageTexture, groups, makeCS } from "../sr/computePasses";
import { FG_SHADERS } from "./shaders";

export interface FGSettings {
    /** Mob-FGSR depth threshold, measured after normalising linear depth. */
    fgDepthThreshold: number;
    /** color_diff_threshold_fg of the reference: luma (0.5r + 0.5b + g) of |c1 - c0| (reference default 0.01) */
    fgColorThreshold: number;
    /** "quadratic" = reference motion model (uses the t-1 -> t0 motion), "linear" = ablation */
    fgMotion: "quadratic" | "linear";
    /** run the Fill pass (reference) or warp straight from the raw reprojection (ablation) */
    fgFill: boolean;
    /** multiplies every motion vector FG reads: 1 = normal, 0 = no motion compensation, -1 = flipped (validation) */
    fgMotionScale: number;
}

/** Reference defaults (offscreen_renderer.h: colorDiffThresholdFG 0.01, depthDiffThresholdFG 0.004). */
export const DEFAULT_FG_SETTINGS: FGSettings = {
    fgDepthThreshold: 0.004,
    fgColorThreshold: 0.01,
    fgMotion: "quadratic",
    fgFill: true,
    fgMotionScale: 1,
};

export interface FGFrameInput {
    /** presentation-res colour of the earlier (t0) and later (t1) rendered frame */
    colorPrev: BaseTexture;
    colorCur: BaseTexture;
    /** render-res dilated MV/depth (rg = mv, b = depth) of t0 and t1 */
    dilatedPrev: BaseTexture;
    dilatedCur: BaseTexture;
    /** position of the generated frame, 0 = t0 .. 1 = t1 */
    delta: number;
    /** Whether the previous motion spans a comparable interval for quadratic interpolation. */
    prevMotionValid: boolean;
}

/** Mob-FGSR frame interpolation: Clear -> Reproject_I -> Fill -> Warp_I. */
export class FrameGeneration {
    /** rgba16float, presentation size: rgb = generated colour, a = fusion case code / 15 */
    readonly output: RawTexture;
    readonly clearCS: ComputeShader;
    readonly reprojectCS: ComputeShader;
    readonly fillCS: ComputeShader;
    readonly warpCS: ComputeShader;
    /** packed (depth, t1 source offset) per render-res cell, written by Reproject (index y * w + x) */
    private readonly reprojection: StorageBuffer;
    /** reprojection after Fill */
    private readonly filled: StorageBuffer;
    private readonly ubo: UniformBuffer;

    constructor(
        engine: WebGPUEngine,
        readonly renderWidth: number,
        readonly renderHeight: number,
        readonly outputWidth: number,
        readonly outputHeight: number,
        name = "fg",
    ) {
        this.output = createStorageTexture(engine, outputWidth, outputHeight, "rgba16f", `${name}Output`);
        const bytes = 4 * renderWidth * renderHeight; // one u32 per render-res cell
        this.reprojection = new StorageBuffer(engine, bytes, Constants.BUFFER_CREATIONFLAG_READWRITE, `${name}Reprojection`);
        this.filled = new StorageBuffer(engine, bytes, Constants.BUFFER_CREATIONFLAG_READWRITE, `${name}FilledReprojection`);

        // FGParams in fgCommon.wgsl
        this.ubo = new UniformBuffer(engine, undefined, true, `${name}Params`);
        this.ubo.addUniform("renderSize", 4);
        this.ubo.addUniform("presentationSize", 4);
        this.ubo.addUniform("delta", 4);
        this.ubo.addUniform("thresholds", 4);
        this.ubo.create();

        this.clearCS = makeCS(engine, `${name}Clear`, FG_SHADERS.clear.source, FG_SHADERS.clear.bindings);
        this.reprojectCS = makeCS(engine, `${name}Reproject`, FG_SHADERS.reproject.source, FG_SHADERS.reproject.bindings);
        this.fillCS = makeCS(engine, `${name}Fill`, FG_SHADERS.fill.source, FG_SHADERS.fill.bindings);
        this.warpCS = makeCS(engine, `${name}Warp`, FG_SHADERS.warp.source, FG_SHADERS.warp.bindings);
        for (const cs of [this.clearCS, this.reprojectCS, this.fillCS, this.warpCS]) {
            cs.setUniformBuffer("params", this.ubo);
        }
        // fixed bindings; the per-frame textures (and Warp's reprojection
        // source, which depends on fgFill) are set in execute()
        this.clearCS.setStorageBuffer("reprojection", this.reprojection);
        this.reprojectCS.setStorageBuffer("reprojection", this.reprojection);
        this.fillCS.setStorageBuffer("reprojection", this.reprojection);
        this.fillCS.setStorageBuffer("filled", this.filled);
        this.warpCS.setStorageBuffer("reprojection", this.filled);
        this.warpCS.setStorageTexture("fgOut", this.output);
    }

    isReady(): boolean {
        return this.clearCS.isReady() && this.reprojectCS.isReady() && this.fillCS.isReady() && this.warpCS.isReady();
    }

    /** Records the FG passes. At most once per engine frame (its uniform buffer is rewritten per call). Returns false if not ready. */
    execute(input: FGFrameInput, settings: FGSettings): boolean {
        if (!this.isReady()) {
            return false;
        }
        const w = this.renderWidth;
        const h = this.renderHeight;
        const W = this.outputWidth;
        const H = this.outputHeight;
        const d = input.delta;
        // the quadratic model needs t0's own motion (t-1 -> t0)
        const quadratic = settings.fgMotion === "quadratic" && input.prevMotionValid;

        this.ubo.updateFloat4("renderSize", w, h, 1 / w, 1 / h);
        this.ubo.updateFloat4("presentationSize", W, H, 1 / W, 1 / H);
        this.ubo.updateFloat4("delta", d, d * 0.5, d * 1.5, d * d * 0.5);
        this.ubo.updateFloat4("thresholds", settings.fgDepthThreshold, settings.fgColorThreshold, quadratic ? 1 : 0, settings.fgMotionScale);
        this.ubo.update();

        // The clear shader writes INVALID (0xffffffff). Zero would win every atomicMin.
        if (!this.clearCS.dispatch(groups(w), groups(h), 1)) {
            return false;
        }

        this.reprojectCS.setTexture("dilatedCur", input.dilatedCur, false);
        this.reprojectCS.setTexture("dilatedPrev", input.dilatedPrev, false);
        if (!this.reprojectCS.dispatch(groups(w), groups(h), 1)) {
            return false;
        }

        if (settings.fgFill && !this.fillCS.dispatch(groups(w), groups(h), 1)) {
            return false;
        }

        this.warpCS.setStorageBuffer("reprojection", settings.fgFill ? this.filled : this.reprojection);
        this.warpCS.setTexture("colorCur", input.colorCur, false);
        this.warpCS.setTexture("colorPrev", input.colorPrev, false);
        this.warpCS.setTexture("dilatedCur", input.dilatedCur, false);
        this.warpCS.setTexture("dilatedPrev", input.dilatedPrev, false);
        return this.warpCS.dispatch(groups(W), groups(H), 1);
    }

    dispose(): void {
        this.reprojection.dispose();
        this.filled.dispose();
        this.ubo.dispose();
        this.output.dispose();
    }
}

/** Cross-fade baseline (no motion): output = mix(colorA, colorB, t). */
export class FrameBlend {
    readonly output: RawTexture; // rgba16float
    readonly cs: ComputeShader;
    /** one constant uniform buffer per t value (t is expected to come from a small set, e.g. 0.5) */
    private readonly ubos = new Map<number, UniformBuffer>();

    constructor(
        private readonly engine: AbstractEngine,
        width: number,
        height: number,
    ) {
        this.output = createStorageTexture(engine, width, height, "rgba16f", "fgBlendOutput");
        this.cs = makeCS(engine, "fgBlend", FG_SHADERS.blend.source, FG_SHADERS.blend.bindings);
        this.cs.setUniformBuffer("params", this.uboFor(0.5));
        this.cs.setStorageTexture("blendOut", this.output);
    }

    private uboFor(t: number): UniformBuffer {
        let ubo = this.ubos.get(t);
        if (!ubo) {
            ubo = new UniformBuffer(this.engine, undefined, false, `fgBlendParams_${t}`);
            ubo.addUniform("t", 4);
            ubo.create();
            ubo.updateFloat4("t", t, 0, 0, 0);
            ubo.update();
            this.ubos.set(t, ubo);
        }
        return ubo;
    }

    isReady(): boolean {
        return this.cs.isReady();
    }

    /** Records output = mix(colorA, colorB, t). Returns false if not ready. */
    execute(colorA: BaseTexture, colorB: BaseTexture, t: number): boolean {
        this.cs.setUniformBuffer("params", this.uboFor(t));
        this.cs.setTexture("colorA", colorA, false);
        this.cs.setTexture("colorB", colorB, false);
        const { width, height } = this.output.getSize();
        return this.cs.dispatch(groups(width), groups(height), 1);
    }

    dispose(): void {
        for (const ubo of this.ubos.values()) {
            ubo.dispose();
        }
        this.ubos.clear();
        this.output.dispose();
    }
}
