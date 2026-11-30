#!/usr/bin/env node
// Compile the compute shader modules assembled by Vite. Check their inferred
// bind group layouts too: WebGPU drops unused bindings, while Babylon binds
// every declared resource when it dispatches.

import { chromium } from "playwright-core";
import { createServer as createViteServer } from "vite";
import http from "node:http";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const HELP = `usage: node tools/validate-wgsl.mjs [--headed] [--verbose] [--self-test]
  Compiles every WGSL compute shader (src/sr/shaders, src/fg/shaders) in
  headless Chrome and exits 1 on any error.
  --headed     show the browser window
  --verbose    print the full resolved source of failing shaders
  --self-test  instead, check that the validator catches each kind of broken shader`;

function parseArgs(argv) {
    const opts = { headed: false, verbose: false, selfTest: false };
    for (const a of argv) {
        if (a === "--headed") {
            opts.headed = true;
        } else if (a === "--verbose") {
            opts.verbose = true;
        } else if (a === "--self-test") {
            opts.selfTest = true;
        } else if (a === "--help" || a === "-h") {
            console.log(HELP);
            process.exit(0);
        } else {
            console.error(`unexpected argument ${a}\n${HELP}`);
            process.exit(2);
        }
    }
    return opts;
}

// --self-test: each case must fail with a message containing `expect` (null = must pass).
const SELF_TEST_OK = `struct P { v : vec4f, };
@group(0) @binding(0) var<uniform> params : P;
@group(0) @binding(1) var<storage, read_write> dst : array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) { dst[id.x] = u32(params.v.x); }`;
const SELF_TEST = [
    { name: "selftest/ok", expect: null, bindings: ["params", "dst"], source: SELF_TEST_OK },
    { name: "selftest/syntax", expect: "error at", source: `@compute @workgroup_size(1) fn main( {` },
    { name: "selftest/noMain", expect: "createComputePipeline", source: `@compute @workgroup_size(1) fn notMain() {}` },
    {
        name: "selftest/unusedBinding",
        expect: "createBindGroup",
        source: `${SELF_TEST_OK}\n@group(0) @binding(2) var unused : texture_2d<f32>;`,
    },
    { name: "selftest/bindingNames", expect: "bindings:", bindings: ["params", "out"], source: SELF_TEST_OK },
];

/** Shader sources as the app builds them: [{ name, source, bindings? }]. */
async function loadShaders() {
    const vite = await createViteServer({
        root,
        configFile: path.join(root, "vite.config.ts"),
        logLevel: "warn",
        appType: "custom",
        server: { middlewareMode: true, hmr: false, ws: false },
    });
    try {
        const sr = await vite.ssrLoadModule("/src/sr/shaders/index.ts");
        const fg = await vite.ssrLoadModule("/src/fg/shaders/index.ts");
        const shaders = [];
        for (const [name, value] of Object.entries(sr)) {
            if (typeof value === "string") {
                shaders.push({ name: `sr/${name}`, source: value });
            } else if (name === "accumulateWGSL" && typeof value === "function") {
                // ReferenceAccumulator builds both variants
                for (const first of [true, false]) {
                    shaders.push({ name: `sr/${name}(${first})`, source: value(first) });
                }
            } else {
                throw new Error(`src/sr/shaders/index.ts exports '${name}' (${typeof value}); teach tools/validate-wgsl.mjs how to build it`);
            }
        }
        if (!fg.FG_SHADERS || typeof fg.FG_SHADERS !== "object") {
            throw new Error("src/fg/shaders/index.ts does not export FG_SHADERS");
        }
        for (const [name, entry] of Object.entries(fg.FG_SHADERS)) {
            if (typeof entry?.source !== "string" || !Array.isArray(entry?.bindings)) {
                throw new Error(`FG_SHADERS.${name} is not { source: string, bindings: string[] }`);
            }
            shaders.push({ name: `fg/${name}`, source: entry.source, bindings: [...entry.bindings] });
        }
        return shaders;
    } finally {
        await vite.close();
    }
}

/** Every .wgsl file under src/ must appear (piecewise, around its #include lines) in a validated source. */
async function uncoveredFiles(shaders) {
    const srcDir = path.join(root, "src");
    const entries = await readdir(srcDir, { recursive: true, withFileTypes: true });
    const files = entries.filter((e) => e.isFile() && e.name.endsWith(".wgsl")).map((e) => path.join(e.parentPath ?? e.path, e.name));
    const missing = [];
    for (const file of files.sort()) {
        const text = await readFile(file, "utf8");
        const pieces = text.split(/^[ \t]*#include "[^"]*"[ \t]*$/m).filter((p) => p.trim().length > 0);
        if (!pieces.every((piece) => shaders.some((s) => s.source.includes(piece)))) {
            missing.push(path.relative(root, file));
        }
    }
    return { count: files.length, missing };
}

function startBlankServer() {
    const server = http.createServer((_req, res) => {
        res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
        res.end("<!doctype html><meta charset=utf-8><title>validate-wgsl</title>");
    });
    return new Promise((resolve, reject) => {
        server.once("error", reject);
        server.listen(0, "127.0.0.1", () => resolve({ server, url: `http://127.0.0.1:${server.address().port}/` }));
    });
}

/** Runs in the page: validates every shader, returns plain data. */
async function validateInPage(shaders) {
    if (!navigator.gpu) {
        return { fatal: "navigator.gpu is missing (WebGPU unavailable in this browser)" };
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
        return { fatal: "requestAdapter() returned null" };
    }
    // the features src/main.ts asks Babylon for (Babylon drops unsupported ones); default limits
    const requiredFeatures = ["timestamp-query", "float32-filterable"].filter((f) => adapter.features.has(f));
    const device = await adapter.requestDevice({ requiredFeatures });
    const uncaptured = [];
    device.addEventListener("uncapturederror", (e) => uncaptured.push(e.error.message));
    const ai = adapter.info ?? {};
    const adapterName = [ai.vendor, ai.architecture, ai.description].filter(Boolean).join(" ");

    // `@group(g) @binding(b) var<space> name : type;` (either attribute order), comments stripped
    function parseDeclarations(source) {
        const code = source.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, "");
        const re = /((?:@(?:group|binding)\(\s*\d+\s*\)\s*){2})var(?:<([^>]*)>)?\s+([A-Za-z_]\w*)\s*:\s*([^;]+);/g;
        const decls = [];
        for (const m of code.matchAll(re)) {
            const group = Number(/@group\(\s*(\d+)\s*\)/.exec(m[1])[1]);
            const binding = Number(/@binding\(\s*(\d+)\s*\)/.exec(m[1])[1]);
            decls.push({ group, binding, space: (m[2] ?? "").replace(/\s+/g, ""), name: m[3], type: m[4].replace(/\s+/g, "") });
        }
        return decls;
    }

    function dummyResource(d) {
        if (d.space === "uniform") {
            return { buffer: device.createBuffer({ size: 4096, usage: GPUBufferUsage.UNIFORM }) };
        }
        if (d.space.startsWith("storage")) {
            return { buffer: device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE }) };
        }
        if (d.type === "sampler") {
            return device.createSampler(); // nearest: valid for "filtering" and "non-filtering" layouts
        }
        let m = /^texture_storage_2d<(\w+),(\w+)>$/.exec(d.type);
        if (m) {
            return device.createTexture({ size: [4, 4], format: m[1], usage: GPUTextureUsage.STORAGE_BINDING }).createView();
        }
        m = /^texture_2d<(f32|u32|i32)>$/.exec(d.type);
        if (m) {
            // rgba16float is filterable, so it fits both "float" and "unfilterable-float" layouts
            const format = { f32: "rgba16float", u32: "rgba32uint", i32: "rgba32sint" }[m[1]];
            return device.createTexture({ size: [4, 4], format, usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
        }
        throw new Error(`no dummy resource for '${d.name} : ${d.type}' (extend tools/validate-wgsl.mjs)`);
    }

    const results = [];
    for (const shader of shaders) {
        const r = { name: shader.name, errors: [], warnings: [], bindings: "" };
        results.push(r);
        try {
            device.pushErrorScope("validation");
            const module = device.createShaderModule({ label: shader.name, code: shader.source });
            const info = await module.getCompilationInfo();
            const moduleError = await device.popErrorScope();
            for (const msg of info.messages) {
                const entry = { type: msg.type, line: msg.lineNum, col: msg.linePos, message: msg.message };
                (msg.type === "error" ? r.errors : r.warnings).push(entry);
            }
            if (moduleError && r.errors.length === 0) {
                r.errors.push({ message: `createShaderModule: ${moduleError.message}` });
            }
            if (r.errors.length) {
                continue;
            }

            device.pushErrorScope("validation");
            const pipeline = device.createComputePipeline({ label: shader.name, layout: "auto", compute: { module, entryPoint: "main" } });
            const pipelineError = await device.popErrorScope();
            if (pipelineError) {
                r.errors.push({ message: `createComputePipeline: ${pipelineError.message}` });
                continue;
            }

            const decls = parseDeclarations(shader.source);
            r.bindings = decls
                .slice()
                .sort((a, b) => a.group - b.group || a.binding - b.binding)
                .map((d) => `${d.group === 0 ? "" : `${d.group}.`}${d.binding} ${d.name}`)
                .join(", ");
            if (shader.bindings) {
                const declared = decls
                    .slice()
                    .sort((a, b) => a.group - b.group || a.binding - b.binding)
                    .map((d) => `${d.group}/${d.binding}:${d.name}`)
                    .join(", ");
                const expected = shader.bindings.map((n, i) => `0/${i}:${n}`).join(", ");
                if (declared !== expected) {
                    r.errors.push({ message: `bindings: WGSL declares [${declared}] but the TypeScript side maps [${expected}]` });
                }
            }
            for (const group of [...new Set(decls.map((d) => d.group))].sort((a, b) => a - b)) {
                const entries = decls.filter((d) => d.group === group).map((d) => ({ binding: d.binding, resource: dummyResource(d) }));
                device.pushErrorScope("validation");
                device.createBindGroup({ label: `${shader.name} group ${group}`, layout: pipeline.getBindGroupLayout(group), entries });
                const bindGroupError = await device.popErrorScope();
                if (bindGroupError) {
                    r.errors.push({
                        message: `createBindGroup(group ${group}) with every declared binding failed (a binding the entry point does not use is missing from the auto layout): ${bindGroupError.message}`,
                    });
                }
            }
        } catch (e) {
            r.errors.push({ message: `exception: ${e?.message ?? e}` });
        }
    }
    await device.queue.onSubmittedWorkDone();
    device.destroy();
    return { adapterName, features: requiredFeatures, results, uncaptured };
}

function formatMessage(m, source) {
    if (m.line === undefined) {
        return m.message;
    }
    const text = source.split("\n")[m.line - 1] ?? "";
    return `${m.type} at ${m.line}:${m.col}: ${m.message}\n        | ${text.trim()}`;
}

async function main() {
    const opts = parseArgs(process.argv.slice(2));
    const shaders = opts.selfTest ? SELF_TEST : await loadShaders();
    const coverage = opts.selfTest ? { count: 0, missing: [] } : await uncoveredFiles(shaders);

    const { server, url } = await startBlankServer();
    const browser = await chromium.launch({
        channel: "chrome",
        headless: !opts.headed,
        args: ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--ignore-gpu-blocklist"],
    });
    let report;
    try {
        const page = await browser.newPage();
        await page.goto(url, { waitUntil: "load" });
        report = await page.evaluate(validateInPage, shaders);
        report.browser = browser.version();
    } finally {
        await browser.close();
        server.close();
    }

    let failed = false;
    if (report.fatal) {
        console.error(`FATAL: ${report.fatal}`);
        process.exit(1);
    }
    console.log(`Chrome ${report.browser}, adapter: ${report.adapterName || "(no info)"}, features: ${report.features.join(", ") || "none"}`);
    if (opts.selfTest) {
        for (const r of report.results) {
            const shader = shaders.find((s) => s.name === r.name);
            const messages = r.errors.map((e) => formatMessage(e, shader.source));
            const caught = shader.expect === null ? messages.length === 0 : messages.some((m) => m.includes(shader.expect));
            failed ||= !caught;
            console.log(`${caught ? "OK  " : "FAIL"} ${r.name.padEnd(24)} expected ${shader.expect === null ? "no error" : `'${shader.expect}'`}`);
            for (const m of messages) {
                console.log(`       ${m.split("\n")[0].slice(0, 200)}`);
            }
        }
        console.log(failed ? "self-test FAILED" : "self-test OK: every broken shader was caught");
        process.exit(failed ? 1 : 0);
    }
    for (const r of report.results) {
        const shader = shaders.find((s) => s.name === r.name);
        const ok = r.errors.length === 0;
        failed ||= !ok;
        console.log(`${ok ? "OK  " : "FAIL"} ${r.name.padEnd(30)} ${ok ? `[${r.bindings}]` : ""}`);
        for (const e of r.errors) {
            console.log(`       ${formatMessage(e, shader.source)}`);
        }
        for (const w of r.warnings) {
            console.log(`       ${formatMessage(w, shader.source)}`);
        }
        if (!ok && opts.verbose) {
            console.log(shader.source.split("\n").map((l, i) => `${String(i + 1).padStart(5)} | ${l}`).join("\n"));
        }
    }
    if (report.uncaptured.length) {
        failed = true;
        console.log(`uncaptured WebGPU errors:\n  ${report.uncaptured.join("\n  ")}`);
    }
    if (coverage.missing.length) {
        failed = true;
        console.log(`not validated (export them from src/sr/shaders/index.ts or FG_SHADERS in src/fg/shaders/index.ts): ${coverage.missing.join(", ")}`);
    }
    const passed = report.results.filter((r) => r.errors.length === 0).length;
    console.log(`${passed}/${report.results.length} shaders OK, ${coverage.count - coverage.missing.length}/${coverage.count} .wgsl files covered`);
    process.exit(failed ? 1 : 0);
}

main().catch((e) => {
    console.error(e);
    process.exit(1);
});
