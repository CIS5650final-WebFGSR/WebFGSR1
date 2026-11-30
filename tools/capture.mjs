#!/usr/bin/env node

import { chromium } from "playwright-core";
import { createServer } from "vite";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const resultsDir = path.join(root, "results");

function parseArgs(argv) {
    const [command, ...rest] = argv;
    const opts = {};
    for (let i = 0; i < rest.length; i++) {
        const a = rest[i];
        if (!a.startsWith("--")) {
            throw new Error(`unexpected argument ${a}`);
        }
        const key = a.slice(2);
        const next = rest[i + 1];
        if (next === undefined || next.startsWith("--")) {
            opts[key] = true;
        } else {
            opts[key] = next;
            i++;
        }
    }
    return { command, opts };
}

const SR_SERIES = "sr,bilinear,native,reference";
const FG_SERIES = "fg,fgrepeat,fgblend,native,reference";
const SMOKE_VIEWS = "fgsplit,fg,fgcases,split,sr,bilinear,native,lr,motion,depth,weight";

const HELP = `usage:
  node tools/capture.mjs smoke   [--views ${SMOKE_VIEWS} | --modes fgsr,fg,sr,original] [--wait 4] [--size WxH] [--query "k=v&k2=v2"]
  node tools/capture.mjs capture --run NAME [--series ${SR_SERIES}] [--frames 240] [--fps 60]
                                 [--t0 0] [--warmup 32] [--save-every 1] [--size WxH] [--settings JSON] [--prefix STR] [--query STR]
                                 [--fg]  frame generation: render + SR the even display frames (fps/2), generate the odd ones;
                                         series fg,fgrepeat,fgblend,fgcases,native,reference,bilinear (default ${FG_SERIES});
                                         --warmup counts render ticks (2/fps apart); --save-every N keeps every N-th rendered
                                         frame with the generated frame before it; --settings may set fgDepthThreshold,
                                         fgColorThreshold, fgMotion ("quadratic" | "linear"), fgFill, fgMotionScale
  node tools/capture.mjs bench   [--size WxH] [--frames 300] [--warmup 60] [--query STR] [--tag STR] [--inflight 1]
                                 configs sr, srfg (SR + frame generation), native, bilinear
                                 reports pass GPU time and wall-clock time per output frame
                                 --inflight N submits N frames at a time before waiting for the GPU
  --url URL  use this site (e.g. vite preview or the GitHub Pages URL) instead of starting the dev server
             (smoke only: capture and bench save results through the dev server)
  --headed  show the browser window`;

async function startServer() {
    const server = await createServer({ root, configFile: path.join(root, "vite.config.ts"), logLevel: "warn", server: { port: 0, host: "127.0.0.1" } });
    await server.listen();
    const url = server.resolvedUrls?.local?.[0];
    if (!url) {
        throw new Error("vite did not report a URL");
    }
    return { server, url };
}

async function launch(headed) {
    return chromium.launch({
        channel: "chrome",
        headless: !headed,
        args: [
            "--enable-unsafe-webgpu",
            "--enable-webgpu-developer-features", // full-precision timestamp queries
            "--ignore-gpu-blocklist",
            "--disable-gpu-vsync",
            "--disable-frame-rate-limit",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
        ],
    });
}

async function openPage(browser, url, query, size, log) {
    const [w, h] = size;
    const page = await browser.newPage({ viewport: { width: Math.min(w, 1920), height: Math.min(h, 1080) }, deviceScaleFactor: 1 });
    const external = new Set();
    const errors = [];
    const origin = new URL(url).origin;
    page.on("request", (req) => {
        const u = new URL(req.url());
        if (u.origin !== origin && u.protocol.startsWith("http")) {
            external.add(req.url());
        }
    });
    page.on("console", (msg) => {
        const text = msg.text();
        if (msg.type() === "error" || msg.type() === "warning") {
            errors.push(`${msg.type()}: ${text}`);
        }
        if (log) {
            console.log(`  [page:${msg.type()}] ${text}`);
        }
    });
    page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
    const target = new URL(url);
    for (const [key, value] of new URLSearchParams(query)) {
        target.searchParams.set(key, value);
    }
    await page.goto(target.href, { waitUntil: "load" });
    await page.waitForFunction(() => window.webfgsr?.ready === true || document.getElementById("fatal")?.textContent?.trim(), null, { timeout: 120_000 });
    const fatal = await page.locator("#fatal").textContent();
    if (fatal?.trim()) {
        throw new Error(fatal.trim());
    }
    return { page, external, errors };
}

function reportPageIssues(name, external, errors) {
    if (external.size) {
        console.log(`  ${name}: external requests: ${[...external].join(", ")}`);
    }
    const filtered = errors.filter((e) => !/DevTools|Download the React|lil-gui/.test(e));
    if (filtered.length) {
        console.log(`  ${name}: ${filtered.length} console errors/warnings:`);
        for (const e of filtered.slice(0, 20)) {
            console.log(`    ${e.slice(0, 400)}`);
        }
    }
}

async function smoke(browser, url, opts) {
    // FG views alternate render / generate ticks; the screenshot shows whichever the live loop drew last
    // --modes: the demo UI's rendering modes (?mode=); otherwise developer-UI views (?view=)
    const items = opts.modes
        ? String(opts.modes).split(",").map((m) => ({ name: `mode_${m}`, query: `mode=${m}` }))
        : String(opts.views ?? SMOKE_VIEWS).split(",").map((v) => ({ name: v, query: `view=${v}` }));
    const wait = Number(opts.wait ?? 4);
    const size = parseSize(opts.size);
    const outDir = path.join(resultsDir, "smoke");
    await mkdir(outDir, { recursive: true });
    for (const item of items) {
        const q = `${item.query}&out=${size[0]}x${size[1]}${opts.query ? `&${opts.query}` : ""}`;
        const { page, external, errors } = await openPage(browser, url, q, size, false);
        await page.waitForTimeout(wait * 1000);
        const hud = await page.evaluate(() => document.getElementById("hud")?.textContent ?? "");
        const file = path.join(outDir, `${item.name}.png`);
        await page.locator("#renderCanvas").screenshot({ path: file });
        console.log(`smoke ${item.name}: ${path.relative(root, file)}`);
        console.log(hud.split("\n").map((l) => `    ${l}`).join("\n"));
        reportPageIssues(item.name, external, errors);
        await page.close();
    }
}

/** A boolean CLI flag: `--fg` alone is true, `--fg 0` / `--fg false` false. */
function flag(v) {
    return v !== undefined && v !== false && v !== "0" && v !== "false";
}

// Divide the total durations of processing passes by the number of output frames.
function gpuMsPerDisplayedFrame(result, passes) {
    const weighted = passes.reduce((sum, k) => sum + (result.passes[k] ? result.passes[k].ms * result.passes[k].frames : 0), 0);
    return weighted / result.displayFrames;
}

function parseSize(v) {
    const m = String(v ?? "1920x1080").match(/^(\d+)x(\d+)$/);
    if (!m || Number(m[1]) < 1 || Number(m[2]) < 1) {
        throw new Error(`bad --size ${v}`);
    }
    return [Number(m[1]), Number(m[2])];
}

async function capture(browser, url, opts) {
    if (!opts.run) {
        throw new Error("--run is required");
    }
    const size = parseSize(opts.size);
    const q = `capture=1&out=${size[0]}x${size[1]}${opts.query ? `&${opts.query}` : ""}`;
    const { page, external, errors } = await openPage(browser, url, q, size, true);
    const info = await page.evaluate(() => window.webfgsr.adapterInfo());
    console.log(`adapter: ${JSON.stringify(info)}`);
    const settings = opts.settings ? JSON.parse(opts.settings) : null;
    const warmFrames = await page.evaluate(async (s) => {
        if (s) {
            window.webfgsr.setSettings(s);
        }
        return window.webfgsr.warmUp();
    }, settings);
    console.log(`ready after ${warmFrames} warm-up frames`);
    const fg = flag(opts.fg);
    const captureOpts = {
        run: String(opts.run),
        series: String(opts.series ?? (fg ? FG_SERIES : SR_SERIES)).split(","),
        frames: Number(opts.frames ?? 240),
        fps: Number(opts.fps ?? 60),
        t0: Number(opts.t0 ?? 0),
        warmupFrames: Number(opts.warmup ?? 32),
        saveEvery: Number(opts["save-every"] ?? 1),
        prefix: opts.prefix ? String(opts.prefix) : undefined,
        ...(fg ? { fg: true } : {}),
    };
    const t = Date.now();
    const meta = await page.evaluate((o) => window.webfgsr.capture(o), captureOpts);
    meta.adapter = info;
    meta.settingsOverride = settings;
    await writeFile(path.join(resultsDir, captureOpts.run, `capture_${captureOpts.prefix ?? ""}meta.json`), JSON.stringify(meta, null, 2));
    console.log(
        `captured ${meta.savedFrames} ${fg ? "display " : ""}frames x ${meta.series.length} series in ${((Date.now() - t) / 1000).toFixed(1)} s` +
            (fg ? ` (${meta.renderTicks} render ticks, ${meta.generateTicks} generate ticks)` : ""),
    );
    reportPageIssues("capture", external, errors);
    await page.close();
}

async function bench(browser, url, opts) {
    const size = parseSize(opts.size);
    const q = `capture=1&out=${size[0]}x${size[1]}${opts.query ? `&${opts.query}` : ""}`;
    const { page, external, errors } = await openPage(browser, url, q, size, false);
    const info = await page.evaluate(() => window.webfgsr.adapterInfo());
    await page.evaluate(() => window.webfgsr.warmUp());
    const frames = Number(opts.frames ?? 300);
    const warmupFrames = Number(opts.warmup ?? 60);
    const inflight = Number(opts.inflight ?? 1);
    const configs = [
        { label: "sr", series: ["sr"], total: ["lrColor", "gbuffer", "dilate", "blend"] },
        {
            label: "srfg",
            series: ["fg"],
            fg: true,
            total: ["lrColor", "gbuffer", "dilate", "blend", "fgClear", "fgReproject", "fgFill", "fgWarp"],
        },
        { label: "native", series: ["native"], total: ["native"] },
        { label: "bilinear", series: ["bilinear"], total: ["lrPlain", "bilinearUp"] },
    ];
    const results = [];
    const perDisplayed = {};
    for (const { total, ...c } of configs) {
        const r = await page.evaluate((o) => window.webfgsr.benchmark(o), { ...c, frames, warmupFrames, fps: 60, t0: 0, inflight });
        r.gpuMsPerDisplayedFrame = gpuMsPerDisplayedFrame(r, total);
        perDisplayed[c.label] = r.gpuMsPerDisplayedFrame;
        results.push(r);
        const passes = Object.entries(r.passes)
            .map(([k, v]) => `${k}=${v.ms.toFixed(3)}ms x${v.frames}`)
            .join("  ");
        console.log(`bench ${size[0]}x${size[1]} ${c.label}: ${passes}`);
        console.log(
            `bench ${size[0]}x${size[1]} ${c.label}: ${r.displayFrames} output frames, ` +
                `${r.gpuMsPerDisplayedFrame.toFixed(3)} GPU ms/frame, ${r.wallMsPerFrame.toFixed(3)} wall ms/frame`,
        );
    }
    const out = { adapter: info, size, frames, inflight, gpuMsPerDisplayedFrame: perDisplayed, results };
    const file = path.join(resultsDir, "bench", `bench_${size[0]}x${size[1]}${opts.tag ? `_${opts.tag}` : ""}.json`);
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(file, JSON.stringify(out, null, 2));
    console.log(`wrote ${path.relative(root, file)}`);
    reportPageIssues("bench", external, errors);
    await page.close();
}

async function main() {
    const { command, opts } = parseArgs(process.argv.slice(2));
    if (!command || command === "--help" || opts.help) {
        console.log(HELP);
        process.exit(command ? 0 : 1);
    }
    if (opts.url && command !== "smoke") {
        throw new Error("--url works with smoke only (capture and bench save through the dev server)");
    }
    const { server, url } = opts.url ? { server: null, url: String(opts.url) } : await startServer();
    const browser = await launch(!!opts.headed);
    try {
        if (command === "smoke") {
            await smoke(browser, url, opts);
        } else if (command === "capture") {
            await capture(browser, url, opts);
        } else if (command === "bench") {
            await bench(browser, url, opts);
        } else {
            throw new Error(`unknown command ${command}\n${HELP}`);
        }
    } finally {
        await browser.close();
        await server?.close();
    }
}

main().catch((e) => {
    console.error(e);
    process.exit(1);
});
