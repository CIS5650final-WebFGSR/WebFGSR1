// Render ticks draw jittered color and motion/depth, then update SR. Generate
// ticks interpolate the two most recent SR frames. Baselines may render either
// tick. The live FG display alternates the previous SR frame and the midpoint,
// so the sequence has one rendered frame of latency.
//
// View-projection matrices, moving-object transforms, and timestamps advance
// only when SR consumes a G-buffer. Auxiliary renders and generated frames do
// not enter the temporal history.

import { FreeCamera } from "@babylonjs/core/Cameras/freeCamera";
import { TargetCamera } from "@babylonjs/core/Cameras/targetCamera";
import { RenderTargetTexture } from "@babylonjs/core/Materials/Textures/renderTargetTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { Color4 } from "@babylonjs/core/Maths/math.color";
import { Matrix, Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { WebGPUEngine } from "@babylonjs/core/Engines/webgpuEngine";
import type { Scene } from "@babylonjs/core/scene";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import type { Camera } from "@babylonjs/core/Cameras/camera";

import { GBufferMaterials } from "./gbuffer";
import { MipBiasPlugin, installMipBias } from "./mipBias";
import { Presenter } from "./presenter";
import { getJitter, supersampleOffset, type JitterSequenceName } from "./jitter";
import {
    BilinearUpscale,
    DebugViz,
    DEFAULT_SR_SETTINGS,
    Encoder,
    ReferenceAccumulator,
    SuperResolution,
    VizMode,
    createStorageTexture,
    type SRSettings,
} from "../sr/computePasses";
import { DEFAULT_FG_SETTINGS, FrameBlend, FrameGeneration, type FGSettings } from "../fg/frameGeneration";
import type { SceneContent } from "../scene/loadScene";
import { DEPTH_RANGE } from "../scene/sceneDefs";

export interface PipelineOptions {
    outputWidth: number;
    outputHeight: number;
    /** output / render size per axis (Mob-FGSR: 2) */
    renderScale: number;
    /** vertical field of view, radians */
    fov: number;
    near: number;
    far: number;
    /** reference uses referenceGrid x referenceGrid sub-pixel samples */
    referenceGrid: number;
    /**
     * Experiment only (?gbufferGlass=1): alpha-blended surfaces also write their
     * motion and depth into the G-buffer, as opaque ones do. Off by default: see
     * the G-buffer set-up in the constructor.
     */
    gbufferBlended?: boolean;
}

export const DEFAULT_PIPELINE_OPTIONS: PipelineOptions = {
    outputWidth: 1920,
    outputHeight: 1080,
    renderScale: 2,
    fov: 1.0,
    near: 0.05,
    far: 100,
    referenceGrid: 4,
};

export interface PipelineSettings extends SRSettings, FGSettings {
    jitterSequence: JitterSequenceName;
    /** -1 deliberately flips the jitter handed to the SR shaders (validation experiment) */
    jitterSign: number;
    /** texture LOD bias of the jittered low-res pass (log2(1/renderScale) = -1 at 2x; 0 = off) */
    mipBias: number;
}

export const DEFAULT_PIPELINE_SETTINGS: PipelineSettings = {
    ...DEFAULT_SR_SETTINGS,
    ...DEFAULT_FG_SETTINGS,
    jitterSequence: "mobfgsr",
    jitterSign: 1,
    mipBias: -1,
};

/** Images the pipeline can produce. */
export type SeriesKey =
    | "sr" // Mob-FGSR output (full res)
    | "bilinear" // un-jittered low res, bilinear upsample (full res)
    | "native" // full-res render, 1 sample per pixel
    | "reference" // full-res, referenceGrid^2 samples per pixel
    | "lr" // jittered low-res input (low res; nearest-upscaled when presented)
    | "motion" // motion-vector visualisation (full res)
    | "depth" // depth visualisation (full res)
    | "weight" // SR current-frame weight heat map (full res)
    | "mvraw" // low-res G-buffer as RGBA8: rg = 0.5 + 25 * motion, b = 2 * depth (validation)
    | "srprev" // previous SR output (full res): what a render tick shows with FG; the frame-repeat baseline
    | "fg" // generated frame (full res) if frame generation ran this tick, else the current SR output
    | "fgblend" // cross-fade baseline mix(srprev, sr, 0.5), no motion (full res)
    | "fgcases"; // fusion case of every pixel of the last generated frame (full res, see debugViz.wgsl)

export interface PresentRequest {
    /** main image (right side in split mode) */
    a: SeriesKey;
    /** comparison image (left side) */
    b?: SeriesKey;
    split?: number;
}

/** Kind of tick (see the header comment). */
export type Tick = "render" | "generate";

export interface FrameRequest {
    tick: Tick;
    /** render ticks: low-res colour + G-buffer + SR (false resets the temporal state) */
    sr: boolean;
    /** generate ticks: run frame generation (needs two SR frames since the last reset) */
    fg: boolean;
    bilinear: boolean;
    native: boolean;
    reference: boolean;
    present: PresentRequest | null;
    encode: SeriesKey[];
}

export function seriesNeeds(keys: readonly SeriesKey[]): Pick<FrameRequest, "sr" | "fg" | "bilinear" | "native" | "reference"> {
    const s = new Set(keys);
    const fg = s.has("fg") || s.has("fgcases");
    return {
        sr:
            s.has("sr") ||
            s.has("lr") ||
            s.has("motion") ||
            s.has("depth") ||
            s.has("weight") ||
            s.has("mvraw") ||
            s.has("srprev") ||
            s.has("fgblend") ||
            fg,
        fg,
        bilinear: s.has("bilinear"),
        native: s.has("native"),
        reference: s.has("reference"),
    };
}

type PerfCounterLike = { counter: { lastSecAverage: number; current: number; total: number; count: number } } | undefined;

export class Pipeline {
    readonly renderWidth: number;
    readonly renderHeight: number;
    readonly displayCamera: FreeCamera;
    settings: PipelineSettings = { ...DEFAULT_PIPELINE_SETTINGS };
    request: FrameRequest = {
        tick: "render",
        sr: true,
        fg: false,
        bilinear: false,
        native: false,
        reference: false,
        present: { a: "sr" },
        encode: [],
    };

    // cameras: identical pose, different frozen projections
    private readonly camLR: TargetCamera; // low res, jittered
    private readonly camPlain: TargetCamera; // un-jittered (low-res baseline and native)
    private readonly camRef: TargetCamera; // reference sub-pixel offsets

    // matrices (app-owned; cameras hold references to the frozen ones)
    private readonly proj = new Matrix();
    private readonly projLR = new Matrix();
    private readonly projPlain = new Matrix();
    private readonly projRef = new Matrix();
    private readonly vpCurrent = new Matrix();
    private readonly vpPrevious = new Matrix();
    private readonly tmp = new Matrix();
    private hasPrevious = false;
    private sampleTime = NaN;
    private readonly renderTimes = [NaN, NaN, NaN];

    // render targets
    readonly lrColor: RenderTargetTexture;
    readonly gbuffer: RenderTargetTexture;
    readonly lrPlain: RenderTargetTexture;
    readonly hrNative: RenderTargetTexture;
    readonly hrRef: RenderTargetTexture;

    // compute
    readonly sr: SuperResolution;
    readonly fg: FrameGeneration;
    readonly frameBlend: FrameBlend;
    readonly bilinear: BilinearUpscale;
    readonly reference: ReferenceAccumulator;
    readonly encoder: Encoder;
    readonly viz: DebugViz;
    private readonly vizTargets = new Map<SeriesKey, RawTexture>();
    readonly presenter: Presenter;
    readonly gbufferMaterials: GBufferMaterials;
    /** number of PBR materials patched with the LOD-bias plugin */
    readonly mipBiasedMaterials: number;

    /** jitter (low-res texels) used by the last rendered low-res frame */
    currentJitter: readonly [number, number] = [0, 0];
    /** frames rendered through the SR path since start (drives the jitter sequence) */
    private jitterFrame = 0;
    private lastComputeFrameId = -1;
    /** this tick renders the low-res colour + G-buffer for SR (set in beforeRender) */
    private gbufferTick = false;
    /** SR executed successfully on this tick */
    private srRanThisTick = false;
    /** frame generation wrote fg.output on this tick */
    private fgRanThisTick = false;
    private hasGeneratedFrame = false;
    /** derived FG images (cross-fade, case view) already recorded this tick */
    private readonly derivedThisTick = new Map<SeriesKey, BaseTexture | null>();
    /** rgba8 readback targets recorded this frame */
    private encoded = new Map<SeriesKey, RawTexture>();
    frameCounter = 0;
    /**
     * Inactive pipelines ignore scene renders. The live demo keeps a second,
     * low-resolution pipeline for its "FG only" mode next to this one; only
     * one is active at a time.
     */
    active = true;

    constructor(
        readonly engine: WebGPUEngine,
        readonly content: SceneContent,
        readonly options: PipelineOptions = DEFAULT_PIPELINE_OPTIONS,
    ) {
        const scene = content.scene;
        const { outputWidth: W, outputHeight: H, renderScale } = options;
        this.renderWidth = Math.round(W / renderScale);
        this.renderHeight = Math.round(H / renderScale);
        const w = this.renderWidth;
        const h = this.renderHeight;

        // Display camera: drives inputs/pose, draws nothing itself.
        this.displayCamera = new FreeCamera("display", new Vector3(0, 1.7, 0), scene);
        this.displayCamera.layerMask = 0;
        this.displayCamera.minZ = options.near;
        this.displayCamera.maxZ = options.far;
        this.displayCamera.fov = options.fov;
        this.displayCamera.speed = 0.08;
        this.displayCamera.angularSensibility = 3000;
        scene.activeCamera = this.displayCamera;

        const makeCam = (name: string, frozen: Matrix) => {
            const cam = new TargetCamera(name, new Vector3(0, 1.7, 0), scene, false);
            cam.minZ = options.near;
            cam.maxZ = options.far;
            cam.fov = options.fov;
            // ObjectRenderer asks for a fresh projection on each render target.
            cam.freezeProjectionMatrix(frozen);
            return cam;
        };
        this.buildProjection(this.proj);
        this.projLR.copyFrom(this.proj);
        this.projPlain.copyFrom(this.proj);
        this.projRef.copyFrom(this.proj);
        this.camLR = makeCam("camLR", this.projLR);
        this.camPlain = makeCam("camPlain", this.projPlain);
        this.camRef = makeCam("camRef", this.projRef);

        const meshes = content.meshes;
        const makeRTT = (name: string, width: number, height: number, type: number, camera: Camera, clear: Color4) => {
            const rtt = new RenderTargetTexture(name, { width, height }, scene, {
                generateMipMaps: false,
                type,
                format: Constants.TEXTUREFORMAT_RGBA,
                samplingMode: type === Constants.TEXTURETYPE_FLOAT ? Constants.TEXTURE_NEAREST_SAMPLINGMODE : Constants.TEXTURE_BILINEAR_SAMPLINGMODE,
                generateDepthBuffer: true,
                generateStencilBuffer: false,
                samples: 1,
                // colour targets only; the G-buffer material ignores lights
                enableClusteredLights: content.clusteredLights > 0 && type !== Constants.TEXTURETYPE_FLOAT,
            });
            rtt.activeCamera = camera;
            rtt.renderList = [...meshes];
            rtt.clearColor = clear;
            rtt.renderParticles = false;
            rtt.renderSprites = false;
            rtt.ignoreCameraViewport = true;
            rtt.wrapU = Constants.TEXTURE_CLAMP_ADDRESSMODE;
            rtt.wrapV = Constants.TEXTURE_CLAMP_ADDRESSMODE;
            return rtt;
        };
        const HALF = Constants.TEXTURETYPE_HALF_FLOAT;
        this.lrColor = makeRTT("lrColor", w, h, HALF, this.camLR, content.skyColor);
        this.gbuffer = makeRTT("lrGBuffer", w, h, Constants.TEXTURETYPE_FLOAT, this.camLR, new Color4(0, 0, 1, 1));
        this.lrPlain = makeRTT("lrPlain", w, h, HALF, this.camPlain, content.skyColor);
        this.hrNative = makeRTT("hrNative", W, H, HALF, this.camPlain, content.skyColor);
        this.hrRef = makeRTT("hrRef", W, H, HALF, this.camRef, content.skyColor);

        // Per-pass texture LOD bias: only the jittered low-res pass (SR input) is biased.
        this.mipBiasedMaterials = installMipBias(scene.materials);
        const setBias = (rtt: RenderTargetTexture, bias: () => number) =>
            rtt.onBeforeRenderObservable.add(() => {
                MipBiasPlugin.currentBias = bias();
                scene.resetCachedMaterial();
            });
        setBias(this.lrColor, () => this.settings.mipBias);
        setBias(this.lrPlain, () => 0);
        setBias(this.hrNative, () => 0);
        setBias(this.hrRef, () => 0);

        this.gbufferMaterials = new GBufferMaterials(scene, DEPTH_RANGE);
        // Alpha-blended surfaces (glass) write no depth / motion: like any
        // temporal upsampler, SR and FG reproject the opaque surface behind
        // them. The colour targets still draw them.
        this.gbuffer.renderList = options.gbufferBlended ? [...meshes] : meshes.filter((m) => !m.material?.needAlphaBlending());
        for (const mesh of this.gbuffer.renderList) {
            this.gbuffer.setMaterialForRendering(mesh, this.gbufferMaterials.forMesh(mesh, mesh === content.mover));
        }

        this.sr = new SuperResolution(engine, w, h, W, H);
        this.fg = new FrameGeneration(engine, w, h, W, H);
        this.frameBlend = new FrameBlend(engine, W, H);
        this.bilinear = new BilinearUpscale(engine, w, h, W, H);
        this.reference = new ReferenceAccumulator(engine, W, H, options.referenceGrid * options.referenceGrid);
        this.encoder = new Encoder(engine);
        this.viz = new DebugViz(engine, W, H);
        this.presenter = new Presenter(engine);

        // Start FG compilation together to avoid adding one warm-up tick per pass.
        for (const cs of [this.fg.clearCS, this.fg.reprojectCS, this.fg.fillCS, this.fg.warpCS, this.frameBlend.cs]) {
            cs.isReady();
        }

        scene.onBeforeRenderObservable.add(() => this.beforeRender());
        scene.onAfterRenderTargetsRenderObservable.add(() => this.afterRenderTargets());
        scene.onAfterRenderObservable.add(() => this.afterRender());
    }

    private buildProjection(out: Matrix): void {
        const o = this.options;
        Matrix.PerspectiveFovLHToRef(
            o.fov,
            o.outputWidth / o.outputHeight,
            o.near,
            o.far,
            out,
            true,
            this.engine.isNDCHalfZRange,
            0,
            this.engine.useReverseDepthBuffer,
        );
        out.markAsUpdated();
    }

    /** dst = proj shifted by (dx, dy) texels of a width x height target */
    private jitteredProjection(dst: Matrix, dxTexels: number, dyTexels: number, width: number, height: number): void {
        // Babylon uses row vectors. Render-target texel Y increases with NDC Y.
        Matrix.TranslationToRef((2 * dxTexels) / width, (2 * dyTexels) / height, 0, this.tmp);
        this.proj.multiplyToRef(this.tmp, dst);
        dst.markAsUpdated();
    }

    /** Places the display camera (and therefore every render camera). */
    setPose(eye: Vector3, target: Vector3): void {
        this.displayCamera.position.copyFrom(eye);
        this.displayCamera.setTarget(target);
    }

    /** Time in seconds of the scene pose supplied for the next render. */
    setSampleTime(time: number): void {
        this.sampleTime = time;
    }

    /** Forget temporal state (camera cut, settings change). */
    resetHistory(): void {
        this.sr.reset();
        this.hasPrevious = false;
        this.gbufferMaterials.resetPrevious();
        this.renderCadenceChanged();
    }

    /** Discard timing samples when switching between render cadences. */
    renderCadenceChanged(): void {
        this.renderTimes.fill(NaN);
        this.hasGeneratedFrame = false;
    }

    private get prevMotionValid(): boolean {
        const [oldest, previous, current] = this.renderTimes;
        const earlierInterval = previous - oldest;
        const laterInterval = current - previous;
        // The quadratic fit assumes uniform intervals. Allow small display jitter.
        return this.sr.framesSinceReset >= 3 && earlierInterval > 0 && laterInterval > 0 &&
            Math.abs(earlierInterval - laterInterval) / Math.max(earlierInterval, laterInterval) <= 0.1;
    }

    get effectiveFGMotion(): FGSettings["fgMotion"] {
        return this.prevMotionValid ? this.settings.fgMotion : "linear";
    }

    get srAvailable(): boolean {
        return this.sr.framesSinceReset > 0;
    }

    /** Both SR inputs are valid for interpolation. */
    get fgAvailable(): boolean {
        return this.sr.framesSinceReset >= 2;
    }

    private get currentSRTexture(): BaseTexture {
        return this.srAvailable ? this.sr.output : this.lrColor;
    }

    /** Frame generation produced fg.output in the last tick. */
    get fgRan(): boolean {
        return this.fgRanThisTick;
    }

    /** Index into the jitter sequence of the next SR frame (diagnostics: not reset by resetHistory). */
    get jitterIndex(): number {
        return this.jitterFrame;
    }

    isReady(): boolean {
        return (
            this.sr.isReady() &&
            this.bilinear.isReady() &&
            this.reference.isReady() &&
            this.encoder.isReady() &&
            this.viz.isReady() &&
            this.presenter.isReady() &&
            this.lrColor.isReadyForRendering() &&
            this.gbuffer.isReadyForRendering() &&
            this.lrPlain.isReadyForRendering() &&
            this.hrNative.isReadyForRendering() &&
            this.hrRef.isReadyForRendering() &&
            this.fg.isReady() &&
            this.frameBlend.isReady()
        );
    }

    private syncCameras(): void {
        const d = this.displayCamera;
        for (const cam of [this.camLR, this.camPlain, this.camRef]) {
            cam.position.copyFrom(d.position);
            if (d.rotationQuaternion) {
                cam.rotationQuaternion = d.rotationQuaternion.clone();
            } else {
                cam.rotation.copyFrom(d.rotation);
            }
            cam.getViewMatrix(true);
        }
    }

    private beforeRender(): void {
        if (!this.active) {
            return;
        }
        const req = this.request;
        const renderTick = req.tick === "render";
        this.gbufferTick = renderTick && req.sr;
        // every tick: auxiliary renders need the current pose
        this.syncCameras();

        // projections: un-jittered for motion vectors / baselines, jittered for SR input
        if (renderTick) {
            // generate ticks render no low-res colour: the jitter does not advance
            const jitter = req.sr ? getJitter(this.settings.jitterSequence, this.jitterFrame) : ([0, 0] as const);
            this.currentJitter = jitter;
            this.jitteredProjection(this.projLR, jitter[0], jitter[1], this.renderWidth, this.renderHeight);
        }
        this.projPlain.copyFrom(this.proj);
        this.projPlain.markAsUpdated();

        if (renderTick) {
            // G-buffer matrices; generate ticks leave vpCurrent / vpPrevious alone
            const view = this.camLR.getViewMatrix();
            view.multiplyToRef(this.proj, this.vpCurrent);
            this.vpCurrent.markAsUpdated();
            if (!this.hasPrevious) {
                this.vpPrevious.copyFrom(this.vpCurrent);
                this.vpPrevious.markAsUpdated();
            }
            this.gbufferMaterials.setViewProjections(this.vpCurrent, this.vpPrevious);
            this.gbufferMaterials.setMipBias(this.settings.mipBias);
        }

        const targets = this.content.scene.customRenderTargets;
        targets.length = 0;
        if (this.gbufferTick) {
            this.gbufferMaterials.bindPreviousWorlds();
            targets.push(this.lrColor, this.gbuffer);
        }
        if (req.bilinear) {
            targets.push(this.lrPlain);
        }
        if (req.native) {
            targets.push(this.hrNative);
        }
    }

    /** Renders `rtt` right now (mirrors Scene._renderRenderTarget). */
    private renderTargetNow(rtt: RenderTargetTexture, camera: Camera): void {
        const scene = this.content.scene as Scene & { _intermediateRendering: boolean };
        const previousCamera = scene.activeCamera;
        scene._intermediateRendering = true;
        scene.incrementRenderId();
        scene.activeCamera = camera;
        this.engine.setViewport(camera.viewport);
        scene.updateTransformMatrix();
        rtt.render(false, false);
        scene._intermediateRendering = false;
        scene.activeCamera = previousCamera;
    }

    private vizTarget(key: SeriesKey): RawTexture {
        let t = this.vizTargets.get(key);
        if (!t) {
            const lowRes = key === "mvraw";
            const w = lowRes ? this.renderWidth : this.options.outputWidth;
            const h = lowRes ? this.renderHeight : this.options.outputHeight;
            t = createStorageTexture(this.engine, w, h, "rgba16f", `viz_${key}`);
            this.vizTargets.set(key, t);
        }
        return t;
    }

    /** Records `record()` at most once per tick for the derived image `key`. */
    private derived(key: SeriesKey, record: () => BaseTexture | null): BaseTexture | null {
        let t = this.derivedThisTick.get(key);
        if (t === undefined) {
            t = record();
            this.derivedThisTick.set(key, t);
        }
        return t;
    }

    /** Texture holding `key` this frame (records a visualisation pass if needed). */
    private textureFor(key: SeriesKey, forPresent: boolean): BaseTexture | null {
        switch (key) {
            case "sr":
                return this.srAvailable ? this.sr.output : null;
            case "bilinear":
                return this.bilinear.output;
            case "native":
                return this.hrNative;
            case "reference":
                return this.reference.output;
            case "lr":
                if (!forPresent) {
                    return this.lrColor;
                }
                this.viz.execute(this.lrColor, VizMode.Copy, 8, 0.35, this.vizTarget("lr"));
                return this.vizTarget("lr");
            case "motion":
                this.viz.execute(this.gbuffer, VizMode.MotionVectors, 3, 0.35, this.vizTarget("motion"));
                return this.vizTarget("motion");
            case "depth":
                this.viz.execute(this.gbuffer, VizMode.Depth, 3, 0.3, this.vizTarget("depth"));
                return this.vizTarget("depth");
            case "weight": {
                if (!this.srAvailable) {
                    return null;
                }
                const target = this.vizTarget(key);
                return this.viz.execute(this.sr.output, VizMode.BlendWeight, 8, 0.35, target) ? target : null;
            }
            case "mvraw":
                this.viz.execute(this.gbuffer, VizMode.RawGBuffer, 8, 0.35, this.vizTarget("mvraw"));
                return this.vizTarget("mvraw");
            case "srprev":
                return this.fgAvailable ? this.sr.previousOutput : null;
            case "fg":
                return this.fgRanThisTick ? this.fg.output : null;
            case "fgblend":
                if (!this.fgAvailable) {
                    return null;
                }
                return this.derived(key, () =>
                    this.frameBlend.execute(this.sr.previousOutput, this.sr.output, 0.5)
                        ? this.frameBlend.output
                        : null,
                );
            case "fgcases":
                if (!this.hasGeneratedFrame) {
                    return null;
                }
                return this.derived(key, () => {
                    const target = this.vizTarget(key);
                    return this.viz.execute(this.fg.output, VizMode.FGCases, 8, 0.35, target) ? target : null;
                });
        }
    }

    private afterRenderTargets(): void {
        if (!this.active) {
            return;
        }
        // fires twice per frame (also inside the camera render): run once
        const frameId = this.content.scene.getFrameId();
        if (frameId === this.lastComputeFrameId) {
            return;
        }
        this.lastComputeFrameId = frameId;
        const req = this.request;
        this.srRanThisTick = false;
        this.fgRanThisTick = false;
        this.derivedThisTick.clear();

        if (req.tick === "render") {
            if (req.sr) {
                const sign = this.settings.jitterSign;
                const ok = this.sr.execute(
                    { lrColor: this.lrColor, gbuffer: this.gbuffer, jitter: [sign * this.currentJitter[0], sign * this.currentJitter[1]] },
                    this.settings,
                );
                if (ok) {
                    this.jitterFrame++;
                } else {
                    this.resetHistory();
                }
                this.srRanThisTick = ok;
            } else {
                this.resetHistory();
            }
        } else if (req.fg && this.fgAvailable) {
            this.fgRanThisTick = this.fg.execute(
                {
                    colorPrev: this.sr.previousOutput,
                    colorCur: this.sr.output,
                    dilatedPrev: this.sr.previousDilated,
                    dilatedCur: this.sr.currentDilated,
                    delta: 0.5,
                    prevMotionValid: this.prevMotionValid,
                },
                this.settings,
            );
            this.hasGeneratedFrame ||= this.fgRanThisTick;
        }
        if (req.bilinear) {
            this.bilinear.execute(this.lrPlain);
        }
        if (req.reference) {
            const grid = this.options.referenceGrid;
            const { outputWidth: W, outputHeight: H } = this.options;
            this.reference.begin();
            for (let s = 0; s < grid * grid; s++) {
                const [ox, oy] = supersampleOffset(s, grid);
                this.jitteredProjection(this.projRef, ox, oy, W, H);
                this.renderTargetNow(this.hrRef, this.camRef);
                this.reference.add(this.hrRef);
            }
        }

        this.encoded.clear();
        for (const key of req.encode) {
            const texture = this.textureFor(key, false);
            if (texture) {
                this.encoded.set(key, this.encoder.encode(key, texture));
            }
        }

        const p = req.present;
        if (p) {
            this.presenter.texA = this.textureFor(p.a, true) ?? this.currentSRTexture;
            this.presenter.texB = p.b ? this.textureFor(p.b, true) ?? this.currentSRTexture : null;
            this.presenter.splitEnabled = !!p.b;
            this.presenter.splitPosition = p.split ?? 0.5;
        }
    }

    private afterRender(): void {
        if (!this.active) {
            return;
        }
        if (this.request.present) {
            this.presenter.render();
        }
        // Temporal state advances only with a G-buffer frame that SR consumed:
        // the next G-buffer's motion is relative to this one.
        if (this.gbufferTick && this.srRanThisTick) {
            this.vpPrevious.copyFrom(this.vpCurrent);
            this.vpPrevious.markAsUpdated();
            this.hasPrevious = true;
            this.gbufferMaterials.commitWorlds();
            this.renderTimes[0] = this.renderTimes[1];
            this.renderTimes[1] = this.renderTimes[2];
            this.renderTimes[2] = this.sampleTime;
        }
        this.frameCounter++;
    }

    /** Reads back an image recorded via request.encode in the frame that just ended (top row first, RGBA8). */
    async readEncoded(key: SeriesKey): Promise<{ width: number; height: number; data: Uint8Array }> {
        const tex = this.encoded.get(key);
        if (!tex) {
            throw new Error(`series ${key} was not encoded this frame`);
        }
        const { width, height } = tex.getSize();
        const view = await tex.readPixels(0, 0, null, true, false, 0, 0, width, height);
        if (!view) {
            throw new Error(`readPixels failed for ${key}`);
        }
        const bytes = new Uint8Array(view.buffer, view.byteOffset, width * height * 4);
        return { width, height, data: new Uint8Array(bytes) };
    }

    /** GPU time per pass in ms (Babylon timestamp queries; last-second averages over the frames the pass ran in). */
    gpuTimesMs(): Record<string, number> {
        const ms = (c: PerfCounterLike) => (c ? c.counter.lastSecAverage / 1e6 : NaN);
        const rt = (t: RenderTargetTexture) => (t.renderTarget as unknown as { gpuTimeInFrame?: PerfCounterLike })?.gpuTimeInFrame;
        return {
            lrColor: ms(rt(this.lrColor)),
            gbuffer: ms(rt(this.gbuffer)),
            dilate: ms(this.sr.dilateCS.gpuTimeInFrame as PerfCounterLike),
            blend: ms(this.sr.blendCS.gpuTimeInFrame as PerfCounterLike),
            // first-frame upsample: after a reset, and every frame without SR history (FG-only mode)
            srFirstFrame: ms(this.sr.firstFrameCS.gpuTimeInFrame as PerfCounterLike),
            fgClear: ms(this.fg.clearCS.gpuTimeInFrame as PerfCounterLike),
            fgReproject: ms(this.fg.reprojectCS.gpuTimeInFrame as PerfCounterLike),
            fgFill: ms(this.fg.fillCS.gpuTimeInFrame as PerfCounterLike),
            fgWarp: ms(this.fg.warpCS.gpuTimeInFrame as PerfCounterLike),
            fgBlend: ms(this.frameBlend.cs.gpuTimeInFrame as PerfCounterLike),
            lrPlain: ms(rt(this.lrPlain)),
            bilinearUp: ms(this.bilinear.cs.gpuTimeInFrame as PerfCounterLike),
            native: ms(rt(this.hrNative)),
            mainPass: ms(this.engine.gpuTimeInFrameForMainPass as PerfCounterLike),
        };
    }

    /**
     * Raw counters (total ns, frame count) for windowed averages in benchmarks.
     * A counter only counts the frames its pass ran in (WebGPUPerfCounter), so
     * passes of alternating render / generate ticks have their own counts.
     */
    gpuCounters(): Record<string, { total: number; count: number }> {
        // Babylon adds the current sample to total when the next sample arrives.
        const raw = (c: PerfCounterLike) => (c ? { total: c.counter.total + c.counter.current, count: c.counter.count } : { total: 0, count: 0 });
        const rt = (t: RenderTargetTexture) => (t.renderTarget as unknown as { gpuTimeInFrame?: PerfCounterLike })?.gpuTimeInFrame;
        return {
            lrColor: raw(rt(this.lrColor)),
            gbuffer: raw(rt(this.gbuffer)),
            dilate: raw(this.sr.dilateCS.gpuTimeInFrame as PerfCounterLike),
            blend: raw(this.sr.blendCS.gpuTimeInFrame as PerfCounterLike),
            fgClear: raw(this.fg.clearCS.gpuTimeInFrame as PerfCounterLike),
            fgReproject: raw(this.fg.reprojectCS.gpuTimeInFrame as PerfCounterLike),
            fgFill: raw(this.fg.fillCS.gpuTimeInFrame as PerfCounterLike),
            fgWarp: raw(this.fg.warpCS.gpuTimeInFrame as PerfCounterLike),
            fgBlend: raw(this.frameBlend.cs.gpuTimeInFrame as PerfCounterLike),
            lrPlain: raw(rt(this.lrPlain)),
            bilinearUp: raw(this.bilinear.cs.gpuTimeInFrame as PerfCounterLike),
            native: raw(rt(this.hrNative)),
            mainPass: raw(this.engine.gpuTimeInFrameForMainPass as PerfCounterLike),
        };
    }
}
