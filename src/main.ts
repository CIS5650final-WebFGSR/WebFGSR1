import { WebGPUEngine } from "@babylonjs/core/Engines/webgpuEngine";
import GUI from "lil-gui";

import { loadScene } from "./scene/loadScene";
import { DEFAULT_SCENE, SCENES } from "./scene/sceneDefs";
import {
    DEFAULT_PIPELINE_OPTIONS,
    DEFAULT_PIPELINE_SETTINGS,
    Pipeline,
    type FrameRequest,
    type PipelineOptions,
    type PipelineSettings,
    type PresentRequest,
    type SeriesKey,
    type Tick,
} from "./render/pipeline";
import { FramePacer } from "./render/framePacer";
import { CaptureController } from "./capture";
import type { JitterSequenceName } from "./render/jitter";

const params = new URLSearchParams(location.search);
const includedSceneIds: readonly string[] = import.meta.env.WEBFGSR_AVAILABLE_SCENES;
const availableScenes = Object.fromEntries(includedSceneIds.map((id) => [SCENES[id].label, id]));
const captureMode = params.get("capture") === "1";
const debugUI = params.get("debug") === "1" || params.has("view");

const RENDER_FPS = 30;
const FG_DISPLAY_FPS = 2 * RENDER_FPS;
const MAX_OUTPUT_SIDE = 4096;
const MAX_OUTPUT_PIXELS = 3840 * 2160;
const MAX_EXTRA_LIGHTS = 1024;
const MAX_REFERENCE_GRID = 8;

function parseSize(value: string | null, fallback: [number, number]): [number, number] {
    if (value === null) {
        return fallback;
    }
    const match = value.match(/^(\d+)x(\d+)$/);
    const width = Number(match?.[1]);
    const height = Number(match?.[2]);
    if (
        !Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
        width < 4 || height < 4 || width > MAX_OUTPUT_SIDE || height > MAX_OUTPUT_SIDE ||
        width * height > MAX_OUTPUT_PIXELS
    ) {
        throw new Error("out must be WxH (e.g. 1920x1080), with sides from 4 to 4096 and at most 8,294,400 pixels.");
    }
    return [width, height];
}

function numberOption(name: string, fallback: number, min: number, max: number, integer = false): number {
    const value = params.get(name);
    if (value === null) {
        return fallback;
    }
    const number = Number(value);
    if (value.trim() === "" || !Number.isFinite(number) || number < min || number > max || (integer && !Number.isInteger(number))) {
        const kind = integer ? "an integer" : "a number";
        throw new Error(`${name} must be ${kind} from ${min} to ${max}.`);
    }
    return number;
}

interface ViewDef {
    label: string;
    /** what a render tick presents (every tick of an SR-only view) */
    present: PresentRequest;
    /** frame-generation views: what a generate tick presents; the view then alternates render / generate ticks */
    presentGenerated?: PresentRequest;
    needs: Partial<FrameRequest>;
}

const VIEWS: Record<string, ViewDef> = {
    fgsplit: {
        label: "Split: SR at half rate (frame repeat) | SR + FG",
        present: { a: "srprev", b: "srprev" },
        presentGenerated: { a: "fg", b: "srprev" },
        needs: {},
    },
    fg: { label: "SR + frame generation", present: { a: "srprev" }, presentGenerated: { a: "fg" }, needs: {} },
    fgblend: {
        label: "Split: cross-fade | SR + FG",
        present: { a: "srprev", b: "srprev" },
        presentGenerated: { a: "fg", b: "fgblend" },
        needs: {},
    },
    fgcases: { label: "FG: fusion cases", present: { a: "fgcases" }, presentGenerated: { a: "fgcases" }, needs: {} },
    split: { label: "Split: bilinear | Mob-FGSR", present: { a: "sr", b: "bilinear" }, needs: { bilinear: true } },
    sr: { label: "Mob-FGSR SR", present: { a: "sr" }, needs: {} },
    bilinear: { label: "Bilinear upscale", present: { a: "bilinear" }, needs: { bilinear: true } },
    native: { label: "Native full res", present: { a: "native" }, needs: { native: true } },
    splitNative: { label: "Split: native | Mob-FGSR", present: { a: "sr", b: "native" }, needs: { native: true } },
    lr: { label: "Input: jittered low-res colour", present: { a: "lr" }, needs: {} },
    motion: { label: "Input: motion vectors", present: { a: "motion" }, needs: {} },
    depth: { label: "Input: linear depth", present: { a: "depth" }, needs: {} },
    weight: { label: "SR: current-frame weight", present: { a: "weight" }, needs: {} },
};

/** Colour legend of the fgcases view (debugViz.wgsl, mode FGCases). */
const FG_CASES_LEGEND = [
    `fusion case per pixel`,
    `  grey     colours agree: nearer frame in time`,
    `  green    colours differ: blend of both`,
    `  orange   occlusion: later frame (t1)`,
    `  red      occlusion: earlier frame (t0)`,
    `  blue     off-screen in t0: later frame`,
    `  cyan     off-screen in t1: earlier frame`,
    `  magenta tint: hole, linear fallback`,
];

/**
 * Rendering modes of the demo UI. All but "ref" render at RENDER_FPS; FG modes
 * display twice as many frames.
 */
type ModeId = "fgsr" | "fg" | "sr" | "original" | "ref";

interface ModeDef {
    label: string;
    /** displayed frames per second */
    fps: number;
    /** frame generation: render every other displayed frame */
    fg: boolean;
    /** runs on the second pipeline, which renders and outputs the low resolution (render scale 1) */
    lowResPipeline: boolean;
    /** shows the low-resolution image, bilinearly upscaled to the screen */
    upscaled: boolean;
    /** pipeline settings on top of the defaults */
    settings: Partial<PipelineSettings>;
    /** FrameRequest.sr / .native / .bilinear */
    sr: boolean;
    native: boolean;
    bilinear: boolean;
    /** shown on render ticks / generate ticks */
    present: SeriesKey;
    presentGenerated?: SeriesKey;
    /** GPU passes of a render tick (for the frame-time readout) */
    renderPasses: string[];
}

const FG_PASSES = ["fgClear", "fgReproject", "fgFill", "fgWarp"];

const MODES: Record<ModeId, ModeDef> = {
    // render half resolution -> SR -> FG: Mob-FGSR's full pipeline
    fgsr: {
        label: "SR + FG",
        fps: FG_DISPLAY_FPS,
        fg: true,
        lowResPipeline: false,
        upscaled: false,
        settings: {},
        sr: true,
        native: false,
        bilinear: false,
        present: "srprev",
        presentGenerated: "fg",
        renderPasses: ["lrColor", "gbuffer", "dilate", "blend"],
    },
    // FG only uses the original low-resolution input without temporal upscaling.
    fg: {
        label: "FG only",
        fps: FG_DISPLAY_FPS,
        fg: true,
        lowResPipeline: true,
        upscaled: true,
        settings: { history: false, jitterSequence: "none", mipBias: 0 },
        sr: true,
        native: false,
        bilinear: false,
        present: "srprev",
        presentGenerated: "fg",
        renderPasses: ["lrColor", "gbuffer", "dilate", "srFirstFrame"],
    },
    sr: {
        label: "SR only",
        fps: RENDER_FPS,
        fg: false,
        lowResPipeline: false,
        upscaled: false,
        settings: {},
        sr: true,
        native: false,
        bilinear: false,
        present: "sr",
        renderPasses: ["lrColor", "gbuffer", "dilate", "blend"],
    },
    original: {
        label: "Original (low-res, 30 fps)",
        fps: RENDER_FPS,
        fg: false,
        lowResPipeline: false,
        upscaled: true,
        settings: {},
        sr: false,
        native: false,
        bilinear: true,
        present: "bilinear",
        renderPasses: ["lrPlain", "bilinearUp"],
    },
    // native rendering at the rate the FG modes display: what they approximate
    ref: {
        label: "Reference (native, 60 fps)",
        fps: FG_DISPLAY_FPS,
        fg: false,
        lowResPipeline: false,
        upscaled: false,
        settings: {},
        sr: false,
        native: true,
        bilinear: false,
        present: "native",
        renderPasses: ["native"],
    },
};

const isModeId = (v: string | null): v is ModeId => v !== null && Object.hasOwn(MODES, v);

function showFatal(message: string, link?: { href: string; text: string }): void {
    document.getElementById("loading")?.remove();
    const el = document.getElementById("fatal")!;
    const box = document.createElement("div");
    box.textContent = message;
    if (link) {
        const a = document.createElement("a");
        a.href = link.href;
        a.textContent = link.text;
        box.append("\n\n", a);
    }
    el.replaceChildren(box);
    el.style.display = "flex";
}

function selectScene(id: string): void {
    const query = new URLSearchParams(location.search);
    query.set("scene", id);
    query.delete("path");
    query.delete("asset");
    location.search = query.toString();
}

async function main(): Promise<void> {
    if (!navigator.gpu) {
        showFatal("WebGPU is unavailable. Open the demo in a recent desktop Chrome or Edge over HTTPS or localhost.");
        return;
    }
    const sceneId = params.get("scene") ?? DEFAULT_SCENE;
    if (!Object.hasOwn(SCENES, sceneId)) {
        showFatal(`Unknown scene "${sceneId}".\nAvailable: ${includedSceneIds.join(", ")}`);
        return;
    }
    const registered = SCENES[sceneId];
    const assetOverride = params.get("asset")?.trim();
    if (!includedSceneIds.includes(sceneId) && !assetOverride) {
        showFatal(`The assets for ${registered.label} are unavailable in this build.`, {
            href: `?scene=${DEFAULT_SCENE}`,
            text: `Open ${SCENES[DEFAULT_SCENE].label}`,
        });
        return;
    }
    const pathOption = params.get("path");
    const sceneDef = { ...registered, asset: assetOverride || registered.asset };
    if (pathOption !== null) {
        const fields = pathOption.split(",");
        const [from, to, duration] = fields.map(Number);
        if (!sceneDef.info || fields.length !== 3 || fields.some((part) => !part.trim()) ||
            ![from, to, duration].every(Number.isFinite) || from < 0 || to <= from || duration <= 0) {
            throw new Error("path selects an ORCA camera segment. Use from,to,duration in seconds, with 0 <= from < to and duration > 0.");
        }
        sceneDef.camera = { ...registered.camera, path: { from, to, duration } };
    }
    const [outW, outH] = parseSize(params.get("out"), [DEFAULT_PIPELINE_OPTIONS.outputWidth, DEFAULT_PIPELINE_OPTIONS.outputHeight]);
    const randomLights = numberOption("lights", 0, 0, MAX_EXTRA_LIGHTS, true);
    const options: PipelineOptions = {
        ...DEFAULT_PIPELINE_OPTIONS,
        fov: sceneDef.camera.fov,
        near: sceneDef.camera.near,
        far: sceneDef.camera.far,
        outputWidth: outW,
        outputHeight: outH,
        renderScale: numberOption("scale", DEFAULT_PIPELINE_OPTIONS.renderScale, 1, 4),
        referenceGrid: numberOption("refgrid", DEFAULT_PIPELINE_OPTIONS.referenceGrid, 1, MAX_REFERENCE_GRID, true),
        gbufferBlended: params.get("gbufferGlass") === "1",
    };

    const canvas = document.getElementById("renderCanvas") as HTMLCanvasElement;
    canvas.width = outW;
    canvas.height = outH;
    const engine = new WebGPUEngine(canvas, {
        antialias: false,
        adaptToDeviceRatio: false,
        stencil: false,
        powerPreference: "high-performance",
        deviceDescriptor: { requiredFeatures: ["timestamp-query", "float32-filterable"] as GPUFeatureName[] },
    });
    await engine.initAsync();
    if (!engine.enabledExtensions.includes("float32-filterable")) {
        engine.dispose();
        throw new Error("This WebGPU adapter does not support float32-filterable, which the reconstruction pipeline requires.");
    }
    const gpuTiming = engine.enabledExtensions.includes("timestamp-query");
    // Attach timing counters before creating render targets and compute passes.
    engine.enableGPUTimingMeasurements = gpuTiming;
    engine.setSize(outW, outH);

    const loading = document.getElementById("loading");
    const setLoading = (detail: string) => {
        if (loading) {
            loading.textContent = `Loading ${sceneDef.label}...\n${detail}`;
        }
    };
    setLoading("");
    const content = await loadScene(engine, sceneDef, {
        base: import.meta.env.BASE_URL,
        randomLights,
        shadowEveryFrame: params.get("shadowEveryFrame") === "1",
        moverSpin: params.get("moverSpin") !== "0",
        onStatus: setLoading,
    });
    loading?.remove();
    const credit = document.getElementById("credit");
    if (credit) {
        credit.textContent = `${sceneDef.credit} \u00b7 ${sceneDef.license}`;
    }
    if (params.get("mover") === "0") {
        content.setMoverEnabled(false);
    }
    const pipeline = new Pipeline(engine, content, options);
    let active = pipeline;
    const path = content.path;

    let pathMode = true;
    const pose = path.evaluate(0);
    // The pipeline commits motion history only after a successful SR tick.
    const setSimulationTime = (t: number, sampleTime = t) => {
        active.setSampleTime(sampleTime);
        content.setMoverTime(t);
        if (pathMode) {
            path.evaluate(t, pose);
            active.setPose(pose.eye, pose.target);
        }
    };
    setSimulationTime(0);

    const capture = new CaptureController(engine, pipeline, path, setSimulationTime);
    const api = {
        ready: false,
        scene: sceneDef.id,
        options,
        renderSize: [pipeline.renderWidth, pipeline.renderHeight],
        pathDuration: path.duration,
        settings: pipeline.settings,
        warmUp: (maxFrames?: number) => capture.warmUp(maxFrames),
        capture: (o: Parameters<CaptureController["capture"]>[0]) => capture.capture(o),
        benchmark: (o: Parameters<CaptureController["benchmark"]>[0]) => {
            if (!gpuTiming) {
                throw new Error("GPU benchmarking requires a WebGPU adapter with timestamp-query support.");
            }
            return capture.benchmark(o);
        },
        saveJson: (p: string, d: unknown) => capture.saveJson(p, d),
        setSettings: (s: Partial<typeof pipeline.settings>) => Object.assign(pipeline.settings, s),
        setMoverEnabled: (e: boolean) => content.setMoverEnabled(e),
        clusteredLights: content.clusteredLights,
        adapterInfo: () => {
            const info = (engine as unknown as { _adapterInfo?: GPUAdapterInfo })._adapterInfo;
            return { vendor: info?.vendor, architecture: info?.architecture, description: info?.description, ua: navigator.userAgent };
        },
    };
    (window as unknown as { webfgsr: typeof api }).webfgsr = api;

    if (captureMode) {
        document.body.classList.add("capture");
        api.ready = true;
        console.log("[webfgsr] capture mode ready");
        return;
    }

    const pacer = new FramePacer();
    if (!debugUI) {
        runDemo();
        api.ready = true;
        return;
    }

    /** Demo UI: one rendering mode at a time, resolution / fps / frame time only. */
    function runDemo(): void {
        document.getElementById("labels")!.style.display = "none";
        const pipelines = { main: pipeline, low: options.renderScale === 1 ? pipeline : (null as Pipeline | null) };
        const pipelineFor = (m: ModeDef): Pipeline => {
            if (!m.lowResPipeline) {
                return pipelines.main;
            }
            if (!pipelines.low) {
                // FG-only works at render resolution and scales only for display.
                pipelines.low = new Pipeline(engine, content, {
                    ...options,
                    outputWidth: pipeline.renderWidth,
                    outputHeight: pipeline.renderHeight,
                    renderScale: 1,
                });
                pipelines.low.active = false;
                content.scene.activeCamera = active.displayCamera;
            }
            return pipelines.low;
        };

        const requestedMode = params.get("mode");
        let modeId: ModeId = isModeId(requestedMode) ? requestedMode : "fgsr";
        let nextTick: Tick = "render";
        const applyMode = (id: ModeId) => {
            const m = MODES[id];
            const p = pipelineFor(m);
            if (p !== active) {
                active.active = false;
                p.active = true;
                content.scene.activeCamera = p.displayCamera;
                active = p;
            }
            Object.assign(p.settings, DEFAULT_PIPELINE_SETTINGS, m.settings);
            p.resetHistory();
            nextTick = "render";
            modeId = id;
            const q = new URLSearchParams(location.search);
            q.set("mode", id);
            history.replaceState(null, "", `?${q}`);
        };
        applyMode(modeId);

        const ui = { scene: sceneDef.id, mode: modeId };
        const gui = new GUI({ title: "WebFGSR" });
        gui.add(ui, "mode", Object.fromEntries((Object.keys(MODES) as ModeId[]).map((id) => [MODES[id].label, id])))
            .name("Rendering")
            .onChange((id: ModeId) => applyMode(id));
        gui.add(ui, "scene", availableScenes)
            .name("Scene")
            .onChange(selectScene);

        const hud = document.getElementById("hud")!;
        let time = 0;
        let last = performance.now();
        let displayed = 0;
        let rendered = 0;
        let windowStart = last;
        let fps = 0;
        let renderFps = 0;
        let lastHud = 0;
        engine.runRenderLoop(() => {
            const now = performance.now();
            const m = MODES[modeId];
            if (!pacer.shouldRender(now, m.fps)) {
                return;
            }
            time += Math.min((now - last) / 1000, 0.1);
            last = now;
            if (time > path.duration) {
                // The path jumps back to the first pose when it loops.
                time = 0;
                active.resetHistory();
            }
            const tick: Tick = m.fg && active.srAvailable ? nextTick : "render";
            nextTick = m.fg && tick === "render" ? "generate" : "render";
            if (tick === "render") {
                setSimulationTime(time);
            }
            active.request = {
                tick,
                sr: m.sr,
                fg: m.fg,
                bilinear: m.bilinear,
                native: m.native,
                reference: false,
                present: { a: tick === "generate" && m.presentGenerated ? m.presentGenerated : m.present },
                encode: [],
            };
            content.scene.render();

            displayed++;
            if (tick === "render") {
                rendered++;
            }
            if (now - windowStart > 1000) {
                fps = (displayed * 1000) / (now - windowStart);
                renderFps = (rendered * 1000) / (now - windowStart);
                displayed = 0;
                rendered = 0;
                windowStart = now;
            }
            if (now - lastHud > 250) {
                lastHud = now;
                // Alternate render and FG costs before adding presentation, which runs on both ticks.
                const g = active.gpuTimesMs();
                const ms = (k: string) => (Number.isFinite(g[k]) && g[k] > 0 ? g[k] : 0);
                const sum = (keys: string[]) => keys.reduce((a, k) => a + ms(k), 0);
                const frameMs = m.fg ? (sum(m.renderPasses) + sum(FG_PASSES)) / 2 + ms("mainPass") : sum(m.renderPasses) + ms("mainPass");
                const rw = `${active.renderWidth} x ${active.renderHeight}`;
                const resolution = m.upscaled
                    ? `${rw} (bilinear upscale to ${outW} x ${outH})`
                    : m.native || active.renderWidth === outW
                      ? `${outW} x ${outH}`
                      : `${outW} x ${outH} (renders ${rw})`;
                hud.textContent = [
                    `Resolution  ${resolution}`,
                    `FPS         ${fps.toFixed(0)}` + (m.fg ? ` (renders ${renderFps.toFixed(0)})` : ""),
                    `Frame time  ${frameMs > 0 ? `${frameMs.toFixed(2)} ms` : "-"} (GPU)`,
                ].join("\n");
            }
        });
    }

    const settings = pipeline.settings;
    const initialView = params.get("view") ?? "fgsplit";
    const state = {
        view: Object.hasOwn(VIEWS, initialView) ? initialView : "fgsplit",
        playing: true,
        speed: 1.0,
        time: 0,
        split: 0.5,
        camera: "path" as "path" | "free",
        jitterSequence: settings.jitterSequence as JitterSequenceName,
        clampHistory: settings.clampHistory,
        depthRejection: settings.depthRejection,
        depthThreshold: settings.depthThreshold,
        fgDepthThreshold: settings.fgDepthThreshold,
        fgColorThreshold: settings.fgColorThreshold,
        fgMotion: settings.fgMotion,
        fgFill: settings.fgFill,
        fgMotionCompensation: settings.fgMotionScale !== 0,
        mover: params.get("mover") !== "0" && content.mover !== null,
        scene: sceneDef.id,
        resetHistory: () => pipeline.resetHistory(),
    };

    const gui = new GUI({ title: "WebFGSR" });
    gui.add(state, "scene", availableScenes)
        .name("Scene")
        .onChange(selectScene);
    gui.add(state, "view", Object.fromEntries(Object.entries(VIEWS).map(([k, v]) => [v.label, k]))).name("View");
    gui.add(state, "split", 0.05, 0.95, 0.01).name("Split position");
    const camFolder = gui.addFolder("Camera");
    camFolder
        .add(state, "camera", { "Scripted walk": "path", "Free fly (WASD + drag)": "free" })
        .name("Mode")
        .onChange((v: string) => {
            pathMode = v === "path";
            if (pathMode) {
                pipeline.displayCamera.detachControl();
            } else {
                pipeline.displayCamera.attachControl(true);
                pipeline.displayCamera.keysUp.push(87);
                pipeline.displayCamera.keysDown.push(83);
                pipeline.displayCamera.keysLeft.push(65);
                pipeline.displayCamera.keysRight.push(68);
            }
            pipeline.resetHistory();
        });
    camFolder.add(state, "playing").name("Play");
    camFolder.add(state, "speed", 0.1, 2, 0.05).name("Speed");
    camFolder
        .add(state, "time", 0, path.duration, 0.01)
        .name("Time (s)")
        .listen()
        .onChange(() => pipeline.resetHistory());
    const srFolder = gui.addFolder("Super resolution");
    srFolder
        .add(state, "jitterSequence", ["mobfgsr", "quad", "halton", "none"])
        .name("Jitter")
        .onChange((v: JitterSequenceName) => (settings.jitterSequence = v));
    srFolder.add(state, "clampHistory").name("History clamp").onChange((v: boolean) => (settings.clampHistory = v));
    srFolder.add(state, "depthRejection").name("Depth rejection").onChange((v: boolean) => (settings.depthRejection = v));
    srFolder
        .add(state, "depthThreshold", 0.0005, 0.05, 0.0005)
        .name("Depth threshold")
        .onChange((v: number) => (settings.depthThreshold = v));
    srFolder.add(state, "resetHistory").name("Reset history");
    // Frame generation keeps no history of its own: its settings apply from the next generated frame.
    const fgFolder = gui.addFolder("Frame generation");
    fgFolder
        .add(state, "fgDepthThreshold", 0.0005, 0.05, 0.0005)
        .name("Depth threshold")
        .onChange((v: number) => (settings.fgDepthThreshold = v));
    fgFolder
        .add(state, "fgColorThreshold", 0, 0.1, 0.001)
        .name("Colour threshold")
        .onChange((v: number) => (settings.fgColorThreshold = v));
    fgFolder
        .add(state, "fgMotion", { "Quadratic (reference)": "quadratic", Linear: "linear" })
        .name("Motion model")
        .onChange((v: "quadratic" | "linear") => (settings.fgMotion = v));
    fgFolder.add(state, "fgFill").name("Hole filling").onChange((v: boolean) => (settings.fgFill = v));
    fgFolder
        .add(state, "fgMotionCompensation")
        .name("Motion compensation")
        .onChange((v: boolean) => (settings.fgMotionScale = v ? 1 : 0));
    if (content.mover) {
        gui.add(state, "mover").name("Moving object").onChange((v: boolean) => content.setMoverEnabled(v));
    }

    const hud = document.getElementById("hud")!;
    const labelLeft = document.getElementById("labelLeft")!;
    const labelRight = document.getElementById("labelRight")!;
    const names: Record<string, string> = {
        sr: "Mob-FGSR SR",
        bilinear: "Bilinear 2x",
        native: "Native",
        lr: "Low-res input",
        motion: "Motion vectors",
        depth: "Depth",
        weight: "Current-frame weight",
        reference: "Reference",
        srprev: "SR at half rate (frame repeat)",
        fg: "SR + frame generation",
        fgblend: "Cross-fade (no motion)",
        fgcases: "FG fusion cases",
    };
    let lastHud = 0;
    let displayed = 0;
    let rendered = 0;
    let fpsWindowStart = performance.now();
    let fps = 0;
    let renderFps = 0;
    let last = performance.now();
    let nextTick: Tick = "render";
    let lastFgView: boolean | null = null;

    engine.runRenderLoop(() => {
        const now = performance.now();
        if (!pacer.shouldRender(now, VIEWS[state.view].presentGenerated ? FG_DISPLAY_FPS : RENDER_FPS)) {
            return;
        }
        const dt = Math.min((now - last) / 1000, 0.1);
        last = now;
        if (state.playing && pathMode) {
            state.time += dt * state.speed;
            if (state.time > path.duration) {
                state.time = 0;
                pipeline.resetHistory();
            }
        }

        const view = VIEWS[state.view];
        const fgView = view.presentGenerated !== undefined;
        if (lastFgView !== null && fgView !== lastFgView) {
            // Switching views changes the interval between rendered poses.
            pipeline.renderCadenceChanged();
        }
        lastFgView = fgView;
        const tick: Tick = fgView && pipeline.srAvailable ? nextTick : "render";
        nextTick = fgView && tick === "render" ? "generate" : "render";
        if (tick === "render") {
            setSimulationTime(state.time, pathMode ? state.time : now / 1000);
        }
        const present = tick === "generate" && view.presentGenerated ? view.presentGenerated : view.present;
        pipeline.request = {
            tick,
            sr: true,
            fg: fgView,
            bilinear: !!view.needs.bilinear,
            native: !!view.needs.native,
            reference: false,
            present: { ...present, split: state.split },
            encode: [],
        };
        content.scene.render();

        displayed++;
        if (tick === "render") {
            rendered++;
        }
        if (now - fpsWindowStart > 1000) {
            fps = (displayed * 1000) / (now - fpsWindowStart);
            renderFps = (rendered * 1000) / (now - fpsWindowStart);
            displayed = 0;
            rendered = 0;
            fpsWindowStart = now;
        }
        if (now - lastHud > 250) {
            lastHud = now;
            const g = pipeline.gpuTimesMs();
            const f = (v: number) => (Number.isFinite(v) && v > 0 ? `${v.toFixed(3)} ms` : "  -");
            const srTotal = g.lrColor + g.gbuffer + g.dilate + (Number.isFinite(g.blend) ? g.blend : 0);
            const valid = (v: number) => (Number.isFinite(v) && v > 0 ? v : 0);
            const fgTotal = valid(g.fgClear) + valid(g.fgReproject) + (settings.fgFill ? valid(g.fgFill) : 0) + valid(g.fgWarp);
            const jitter = `jitter ${pipeline.currentJitter.map((v) => v.toFixed(2)).join(", ")}`;
            const shown = view.presentGenerated ?? view.present;
            const fgLines = fgView
                ? [
                      `  FG clear         ${f(g.fgClear)}`,
                      `  FG reproject     ${f(g.fgReproject)}`,
                      `  FG fill          ${settings.fgFill ? f(g.fgFill) : "  off"}`,
                      `  FG warp          ${f(g.fgWarp)}`,
                      `  = FG             ${f(fgTotal)}`,
                      shown.b === "fgblend" ? `  cross-fade       ${f(g.fgBlend)}` : "",
                      `  per displayed frame`,
                      `    (SR path + FG) / 2  ${f((srTotal + fgTotal) / 2)}`,
                  ]
                : [];
            const fgStatus = pipeline.fgAvailable
                ? `motion ${pipeline.effectiveFGMotion}${settings.fgMotionScale === 0 ? " (compensation off)" : ""}, fill ${settings.fgFill ? "on" : "off"}`
                : "waiting for two SR frames";
            hud.textContent = [
                `${sceneDef.label}`,
                `WebFGSR  ${pipeline.renderWidth}x${pipeline.renderHeight} -> ${outW}x${outH}` +
                    (content.clusteredLights ? `   ${content.clusteredLights} clustered lights` : ""),
                fgView ? `display ${fps.toFixed(0)} fps   rendered ${renderFps.toFixed(0)} fps   ${jitter}` : `frame ${fps.toFixed(0)} fps   ${jitter}`,
                fgView ? `frame generation: ${fgStatus}` : "",
                ``,
                fgView ? `GPU (timestamp queries, per pass run)` : `GPU (timestamp queries)`,
                `  low-res colour   ${f(g.lrColor)}`,
                `  low-res G-buffer ${f(g.gbuffer)}`,
                `  dilate           ${f(g.dilate)}`,
                `  blend history    ${f(g.blend)}`,
                `  = SR path        ${f(srTotal)}`,
                ...fgLines,
                view.needs.native ? `  native full res  ${f(g.native)}` : "",
                view.needs.bilinear ? `  low-res plain    ${f(g.lrPlain)}` : "",
                view.needs.bilinear ? `  bilinear up      ${f(g.bilinearUp)}` : "",
                `  present          ${f(g.mainPass)}`,
                ...(state.view === "fgcases" ? [" ", ...FG_CASES_LEGEND] : []),
            ]
                .filter((l) => l !== "")
                .join("\n");
            // Keep split labels stable as FG views alternate between render and generate ticks.
            const nameOf = (k: string) => (k === "srprev" && fgView && renderFps > 0 ? `SR at ${renderFps.toFixed(0)} fps (frame repeat)` : names[k]);
            labelRight.textContent = nameOf(shown.a);
            labelLeft.textContent = shown.b ? nameOf(shown.b) : "";
            labelLeft.style.visibility = shown.b ? "visible" : "hidden";
        }
    });
    api.ready = true;
}

main().catch((e) => {
    console.error(e);
    const fallback = location.search ? { href: location.pathname, text: "Reset demo options" } : undefined;
    showFatal(`WebFGSR failed to start:\n${e instanceof Error ? e.message : String(e)}`, fallback);
});
