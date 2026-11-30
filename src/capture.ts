// Offline captures step the scene at t0 + frame / fps. In FG mode, an odd frame
// is saved after rendering both its even neighbours. Only the auxiliary
// baselines use the scene pose at the odd frame's own time.

import type { WebGPUEngine } from "@babylonjs/core/Engines/webgpuEngine";
import type { Pipeline, SeriesKey } from "./render/pipeline";
import { seriesNeeds } from "./render/pipeline";
import type { CameraPath } from "./scene/cameraPath";

/**
 * Folders of a frame-generation capture: the series saved on even display
 * frames (render tick at t_f) and on odd ones (generate tick at t_f).
 */
export const FG_CAPTURE_SERIES = {
    /** SR + frame generation */
    fg: { even: "sr", odd: "fg" },
    /** 30 fps sample-and-hold baseline: odd frames repeat the previous SR frame */
    fgrepeat: { even: "sr", odd: "srprev" },
    /** cross-fade baseline: odd frames are mix(previous SR, next SR, 0.5) */
    fgblend: { even: "sr", odd: "fgblend" },
    /** debug: fusion case of every pixel of the generated frames */
    fgcases: { even: null, odd: "fgcases" },
    /** auxiliary renders of the scene at t_f */
    native: { even: "native", odd: "native" },
    reference: { even: "reference", odd: "reference" },
    bilinear: { even: "bilinear", odd: "bilinear" },
} as const satisfies Record<string, { even: SeriesKey | null; odd: SeriesKey }>;

export type FGCaptureSeries = keyof typeof FG_CAPTURE_SERIES;

export const DEFAULT_FG_CAPTURE_SERIES: readonly FGCaptureSeries[] = ["fg", "fgrepeat", "fgblend", "native", "reference"];

const SR_CAPTURE_SERIES: readonly SeriesKey[] = ["sr", "bilinear", "native", "reference", "lr", "motion", "depth", "weight", "mvraw"];

export interface CaptureOptions {
    /** results/<run>/... */
    run: string;
    /** SR captures: series keys; FG captures: FG_CAPTURE_SERIES folders (default DEFAULT_FG_CAPTURE_SERIES) */
    series: (SeriesKey | FGCaptureSeries)[];
    frames: number;
    fps: number;
    /** simulation time of captured frame 0 */
    t0: number;
    /** SR frames rendered before frame 0 so the history is converged (FG: 2/fps apart) */
    warmupFrames: number;
    /**
     * only save every n-th frame (SR: all frames are still rendered; FG: every n-th rendered
     * frame, together with the generated frame before it: display frames 2k-1 and 2k when k % n == 0)
     */
    saveEvery?: number;
    /** folder name prefix inside frames/ (default: none) */
    prefix?: string;
    /** frame generation: render the even display frames, generate the odd ones (see the header) */
    fg?: boolean;
}

export interface BenchmarkOptions {
    label: string;
    series: SeriesKey[];
    frames: number;
    warmupFrames: number;
    fps: number;
    t0: number;
    /** alternate render ticks (even display frames) and generate ticks (odd ones) */
    fg?: boolean;
    /** Frames submitted between waits for the GPU (default 1). */
    inflight?: number;
}

type GpuCounters = ReturnType<Pipeline["gpuCounters"]>;

async function postFile(path: string, body: Blob | string): Promise<void> {
    const res = await fetch(`/__save?path=${encodeURIComponent(path)}`, { method: "POST", body });
    if (!res.ok) {
        throw new Error(`save ${path} failed: ${res.status} ${await res.text()}`);
    }
}

async function encodePng(width: number, height: number, rgba: Uint8Array): Promise<Blob> {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) {
        throw new Error("2d context unavailable");
    }
    const pixels = new Uint8ClampedArray(rgba.buffer as ArrayBuffer, rgba.byteOffset, width * height * 4);
    ctx.putImageData(new ImageData(pixels, width, height), 0, 0);
    return canvas.convertToBlob({ type: "image/png" });
}

/** Checks the series of an SR-only capture. */
function srCaptureSeries(series: readonly string[]): SeriesKey[] {
    for (const s of series) {
        if (!(SR_CAPTURE_SERIES as readonly string[]).includes(s)) {
            throw new Error(
                Object.hasOwn(FG_CAPTURE_SERIES, s) || s === "srprev"
                    ? `series "${s}" needs a frame-generation capture (fg: true; tools/capture.mjs capture --fg)`
                    : `unknown series "${s}" (SR captures: ${SR_CAPTURE_SERIES.join(", ")})`,
            );
        }
    }
    return [...new Set(series)] as SeriesKey[];
}

/** Checks the folders of a frame-generation capture (deduplicated, defaults when empty). */
function fgCaptureSeries(series: readonly string[] | undefined): FGCaptureSeries[] {
    const list = series && series.length > 0 ? series : DEFAULT_FG_CAPTURE_SERIES;
    for (const s of list) {
        if (!Object.hasOwn(FG_CAPTURE_SERIES, s)) {
            const hint =
                s === "sr"
                    ? ': SR frames are the even frames of "fg", "fgrepeat" and "fgblend"'
                    : (SR_CAPTURE_SERIES as readonly string[]).includes(s)
                      ? ": this series exists in SR-only captures (without fg)"
                      : "";
            throw new Error(`series "${s}" is not available in frame-generation captures${hint} (use ${Object.keys(FG_CAPTURE_SERIES).join(", ")})`);
        }
    }
    return [...new Set(list)] as FGCaptureSeries[];
}

/** SeriesKeys to encode on one kind of FG tick, each with the folders it is written to. */
function fgTickPlan(folders: readonly FGCaptureSeries[], parity: "even" | "odd", prefix: string): Map<SeriesKey, string[]> {
    const plan = new Map<SeriesKey, string[]>();
    for (const folder of folders) {
        const key: SeriesKey | null = FG_CAPTURE_SERIES[folder][parity];
        if (key) {
            const list = plan.get(key) ?? [];
            list.push(`${prefix}${folder}`);
            plan.set(key, list);
        }
    }
    return plan;
}

export class CaptureController {
    constructor(
        private readonly engine: WebGPUEngine,
        private readonly pipeline: Pipeline,
        private readonly path: CameraPath,
        private readonly setSimulationTime: (t: number) => void,
    ) {}

    /** One deterministic frame at simulation time t. */
    stepFrame(t: number): void {
        this.setSimulationTime(t);
        this.renderFrame();
    }

    /** One frame of whatever the scene currently is (no simulation update). */
    private renderFrame(): void {
        this.engine.beginFrame();
        this.pipeline.content.scene.render();
        this.engine.endFrame();
    }

    private async gpuIdle(): Promise<void> {
        const device = (this.engine as unknown as { _device: GPUDevice })._device;
        await device.queue.onSubmittedWorkDone();
    }

    /** Renders frames until every shader/material/target is ready. */
    async warmUp(maxFrames = 600): Promise<number> {
        const p = this.pipeline;
        p.request = { tick: "render", sr: true, fg: false, bilinear: true, native: true, reference: false, present: null, encode: [] };
        for (let i = 0; i < maxFrames; i++) {
            this.stepFrame(0);
            await this.gpuIdle();
            if (i >= 3 && p.isReady()) {
                // a few extra frames so the RENDER_ONCE shadow map and async pipelines settle
                for (let k = 0; k < 4; k++) {
                    this.stepFrame(0);
                }
                await this.gpuIdle();
                p.resetHistory();
                return i;
            }
            await new Promise((r) => setTimeout(r, 15));
        }
        throw new Error("pipeline never became ready");
    }

    async capture(o: CaptureOptions): Promise<Record<string, unknown>> {
        const saveEvery = o.saveEvery ?? 1;
        if (
            !Number.isSafeInteger(o.frames) || o.frames < 1 ||
            !Number.isSafeInteger(o.warmupFrames) || o.warmupFrames < 0 ||
            !Number.isSafeInteger(saveEvery) || saveEvery < 1 ||
            !Number.isFinite(o.fps) || o.fps <= 0 || !Number.isFinite(o.t0)
        ) {
            throw new Error("Invalid capture frame counts, frame rate, or start time.");
        }
        if (!o.fg && o.series.length === 0) {
            throw new Error("An SR-only capture needs at least one series.");
        }
        if (o.fg) {
            return this.captureFG(o);
        }
        const series = srCaptureSeries(o.series);
        const p = this.pipeline;
        const needs = seriesNeeds(series);
        p.resetHistory();
        const jitterIndexAtStart = p.jitterIndex;
        p.request = { tick: "render", sr: true, fg: false, bilinear: false, native: false, reference: false, present: null, encode: [] };
        for (let i = o.warmupFrames; i > 0; i--) {
            this.stepFrame(o.t0 - i / o.fps);
        }
        await this.gpuIdle();

        const pending: Promise<void>[] = [];
        const started = performance.now();
        let saved = 0;
        for (let f = 0; f < o.frames; f++) {
            const t = o.t0 + f / o.fps;
            const save = f % saveEvery === 0;
            p.request = { ...needs, tick: "render", sr: true, fg: false, present: null, encode: save ? series : [] };
            this.stepFrame(t);
            if (!save) {
                continue;
            }
            const images = await Promise.all(series.map((k) => p.readEncoded(k)));
            const index = String(f).padStart(4, "0");
            images.forEach((img, i) => {
                const folder = `${o.prefix ?? ""}${series[i]}`;
                pending.push(encodePng(img.width, img.height, img.data).then((blob) => postFile(`${o.run}/frames/${folder}/${index}.png`, blob)));
            });
            saved++;
            if (pending.length > 24) {
                await Promise.all(pending.splice(0, pending.length));
            }
            if (f % 30 === 0) {
                console.log(`[capture ${o.run}] frame ${f + 1}/${o.frames}`);
            }
        }
        await Promise.all(pending);
        const meta = {
            run: o.run,
            series,
            frames: o.frames,
            savedFrames: saved,
            saveEvery,
            fps: o.fps,
            t0: o.t0,
            warmupFrames: o.warmupFrames,
            jitterIndexAtStart,
            outputSize: [p.options.outputWidth, p.options.outputHeight],
            renderSize: [p.renderWidth, p.renderHeight],
            referenceSamples: p.options.referenceGrid ** 2,
            settings: p.settings,
            pathDuration: this.path.duration,
            seconds: (performance.now() - started) / 1000,
        };
        await postFile(`${o.run}/capture_${o.prefix ?? ""}meta.json`, JSON.stringify(meta, null, 2));
        return meta;
    }

    /** Frame-generation capture (schedule in the header comment). */
    private async captureFG(o: CaptureOptions): Promise<Record<string, unknown>> {
        const folders = fgCaptureSeries(o.series);
        const prefix = o.prefix ?? "";
        const renderPlan = fgTickPlan(folders, "even", prefix);
        const generatePlan = fgTickPlan(folders, "odd", prefix);
        const renderKeys = [...renderPlan.keys()];
        const generateKeys = [...generatePlan.keys()];
        const renderNeeds = seriesNeeds(renderKeys);
        const generateNeeds = seriesNeeds(generateKeys);
        const p = this.pipeline;
        p.resetHistory();
        const jitterIndexAtStart = p.jitterIndex;

        // Match the interval between rendered frames during capture.
        p.request = { tick: "render", sr: true, fg: false, bilinear: false, native: false, reference: false, present: null, encode: [] };
        for (let i = o.warmupFrames; i > 0; i--) {
            this.stepFrame(o.t0 - (2 * i) / o.fps);
        }
        await this.gpuIdle();

        const saveEvery = o.saveEvery ?? 1;
        const timeOf = (f: number) => o.t0 + f / o.fps;
        // saveEvery counts rendered frames: display frames 2k - 1 and 2k (the generated frame and
        // the render tick that completes it) are saved together when k % saveEvery == 0, so an even
        // saveEvery still keeps generated frames
        const saves = (f: number) => f >= 0 && f < o.frames && Math.floor((f + 1) / 2) % saveEvery === 0;
        const pending: Promise<void>[] = [];
        const started = performance.now();
        let saved = 0;
        let renderTicks = 0;
        let generateTicks = 0;

        // Reads back every key of the tick once and writes it to each folder that holds it.
        const saveTick = async (f: number, plan: Map<SeriesKey, string[]>): Promise<void> => {
            const keys = [...plan.keys()];
            const images = await Promise.all(keys.map((k) => p.readEncoded(k)));
            const index = String(f).padStart(4, "0");
            images.forEach((img, i) => {
                const targets = plan.get(keys[i])!;
                pending.push(
                    encodePng(img.width, img.height, img.data)
                        .then((blob) => Promise.all(targets.map((folder) => postFile(`${o.run}/frames/${folder}/${index}.png`, blob))))
                        .then(() => undefined),
                );
            });
            saved++;
            if (pending.length > 24) {
                await Promise.all(pending.splice(0, pending.length));
            }
            if (f % 30 === 0) {
                console.log(`[capture ${o.run}] display frame ${f + 1}/${o.frames}`);
            }
        };

        for (let k = 0; 2 * k - 1 < o.frames; k++) {
            // render tick: display frame 2k (also needed, unsaved, after the last even frame)
            const even = 2 * k;
            const saveEven = saves(even) && renderKeys.length > 0;
            p.request = {
                tick: "render",
                sr: true,
                fg: true,
                bilinear: saveEven && renderNeeds.bilinear,
                native: saveEven && renderNeeds.native,
                reference: saveEven && renderNeeds.reference,
                present: null,
                encode: saveEven ? renderKeys : [],
            };
            this.stepFrame(timeOf(even));
            renderTicks++;
            if (saveEven) {
                await saveTick(even, renderPlan);
            }

            // generate tick: display frame 2k-1, between the SR frames of 2k-2 and 2k
            const odd = even - 1;
            if (saves(odd) && generateKeys.length > 0) {
                p.request = {
                    tick: "generate",
                    sr: true,
                    fg: generateNeeds.fg,
                    bilinear: generateNeeds.bilinear,
                    native: generateNeeds.native,
                    reference: generateNeeds.reference,
                    present: null,
                    encode: generateKeys,
                };
                // poses the scene at t_odd for the auxiliary renders only
                this.stepFrame(timeOf(odd));
                generateTicks++;
                if (generateNeeds.fg && !p.fgRan) {
                    throw new Error(`frame generation did not run for display frame ${odd} (pipeline not ready?)`);
                }
                await saveTick(odd, generatePlan);
            }
        }
        await Promise.all(pending);
        const meta = {
            run: o.run,
            fg: true,
            series: folders,
            seriesContents: Object.fromEntries(
                folders.map((folder) => [folder, { evenFrames: FG_CAPTURE_SERIES[folder].even, oddFrames: FG_CAPTURE_SERIES[folder].odd }]),
            ),
            schedule:
                "even display frame f: render tick at t_f (LR colour + G-buffer + SR); odd f: generate tick, frame generation " +
                "at delta 0.5 between the SR frames of f-1 and f+1, auxiliary renders (native, reference, bilinear) posed at t_f",
            frames: o.frames,
            savedFrames: saved,
            saveEvery,
            fps: o.fps,
            renderFps: o.fps / 2,
            t0: o.t0,
            warmupFrames: o.warmupFrames,
            renderTicks,
            generateTicks,
            jitterIndexAtStart,
            outputSize: [p.options.outputWidth, p.options.outputHeight],
            renderSize: [p.renderWidth, p.renderHeight],
            referenceSamples: p.options.referenceGrid ** 2,
            settings: p.settings,
            pathDuration: this.path.duration,
            seconds: (performance.now() - started) / 1000,
        };
        await postFile(`${o.run}/capture_${prefix}meta.json`, JSON.stringify(meta, null, 2));
        return meta;
    }

    async benchmark(o: BenchmarkOptions): Promise<Record<string, unknown>> {
        const inflight = o.inflight ?? 1;
        if (
            !Number.isSafeInteger(o.frames) || o.frames < 1 ||
            !Number.isSafeInteger(o.warmupFrames) || o.warmupFrames < 0 ||
            !Number.isSafeInteger(inflight) || inflight < 1 ||
            !Number.isFinite(o.fps) || o.fps <= 0 || !Number.isFinite(o.t0)
        ) {
            throw new Error("Invalid benchmark frame counts, frame rate, or start time.");
        }
        const p = this.pipeline;
        const needs = seriesNeeds(o.series);
        const fg = o.fg ?? false;
        const sr = fg || needs.sr;
        // Seed SR history before measuring. FG needs two reconstructed frames.
        const warmupFrames = Math.max(o.warmupFrames, fg ? 4 : sr ? 1 : 0);
        p.resetHistory();

        const drawFrames = async (start: number, count: number) => {
            for (let i = 0; i < count; i++) {
                const frame = start + i;
                const render = !fg || frame % 2 === 0;
                p.request = { ...needs, tick: render ? "render" : "generate", sr, fg, reference: false, present: null, encode: [] };
                if (render) {
                    this.setSimulationTime(o.t0 + frame / o.fps);
                }
                this.renderFrame();
                if ((i + 1) % inflight === 0 || i + 1 === count) {
                    await this.gpuIdle();
                }
            }
        };

        const expectedCounts = (start: number, count: number, warming: boolean) => {
            const renderTicks = fg ? Math.ceil((start + count) / 2) - Math.ceil(start / 2) : count;
            const srTicks = sr ? renderTicks : 0;
            const fgTicks = Math.max(0, count - renderTicks - Number(warming && fg));
            return {
                lrColor: srTicks,
                gbuffer: srTicks,
                dilate: srTicks,
                blend: Math.max(0, srTicks - Number(warming && sr)),
                fgClear: fgTicks,
                fgReproject: fgTicks,
                fgFill: p.settings.fgFill ? fgTicks : 0,
                fgWarp: fgTicks,
                fgBlend: 0,
                lrPlain: needs.bilinear ? count : 0,
                bilinearUp: needs.bilinear ? count : 0,
                native: needs.native ? count : 0,
                mainPass: count,
            };
        };

        await this.gpuIdle();
        const beforeWarmup = p.gpuCounters();
        await drawFrames(0, warmupFrames);
        const before = await this.waitForGpuCounts(beforeWarmup, expectedCounts(0, warmupFrames, true));
        const started = performance.now();
        await drawFrames(warmupFrames, o.frames);
        const wallMsPerFrame = (performance.now() - started) / o.frames;
        const after = await this.waitForGpuCounts(before, expectedCounts(warmupFrames, o.frames, false));
        return {
            label: o.label,
            series: o.series,
            fg,
            outputSize: [p.options.outputWidth, p.options.outputHeight],
            renderSize: [p.renderWidth, p.renderHeight],
            frames: o.frames,
            displayFrames: o.frames,
            warmupFrames,
            wallMsPerFrame,
            inflight,
            passes: this.passDeltas(before, after),
        };
    }

    private async waitForGpuCounts(before: GpuCounters, expected: Record<string, number>): Promise<GpuCounters> {
        const deadline = performance.now() + 2_000;
        for (;;) {
            const after = this.pipeline.gpuCounters();
            const counts = Object.entries(expected).map(([key, count]) => ({ key, count, actual: after[key].count - before[key].count }));
            const mismatches = counts.filter(({ count, actual }) => count !== actual);
            if (mismatches.length === 0) {
                return after;
            }
            if (performance.now() >= deadline || mismatches.some(({ count, actual }) => actual > count)) {
                const detail = mismatches.map(({ key, count, actual }) => `${key}: ${actual}/${count}`).join(", ");
                throw new Error(`GPU timestamp sample count mismatch (${detail})`);
            }
            // Query results are mapped asynchronously after the GPU work finishes.
            await new Promise((resolve) => setTimeout(resolve, 10));
        }
    }

    private passDeltas(before: GpuCounters, after: GpuCounters): Record<string, { ms: number; frames: number }> {
        const passes: Record<string, { ms: number; frames: number }> = {};
        for (const key of Object.keys(after)) {
            const dc = after[key].count - before[key].count;
            const dt = after[key].total - before[key].total;
            if (dc > 0) {
                passes[key] = { ms: dt / dc / 1e6, frames: dc };
            }
        }
        return passes;
    }

    async saveJson(path: string, data: unknown): Promise<void> {
        await postFile(path, JSON.stringify(data, null, 2));
    }
}
