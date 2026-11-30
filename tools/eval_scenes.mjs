import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { SCENES } from "../src/scene/sceneDefs.ts";

const root = fileURLToPath(new URL("../", import.meta.url));

function run(tool, ...args) {
    const result = spawnSync(process.execPath, [`tools/${tool}.mjs`, ...args], { cwd: root, stdio: "inherit" });
    if (result.error) {
        throw result.error;
    }
    if (result.status !== 0) {
        throw new Error(`${tool} ${args[0]} failed (${result.signal ?? `exit ${result.status}`}).`);
    }
}

function hasAssets(scene) {
    return [scene.asset, scene.info].every((file) => !file || existsSync(path.join(root, "public", file)));
}

function main() {
    const { values, positionals } = parseArgs({
        options: { quick: { type: "boolean" }, help: { type: "boolean", short: "h" } },
        allowPositionals: true,
    });
    if (values.help) {
        console.log(`usage: npm run eval:scenes -- [--quick] [${Object.keys(SCENES).join("|")} ...]
Evaluates all locally installed scenes by default. --quick uses smaller captures and benchmarks.`);
        return;
    }

    const installed = Object.keys(SCENES).filter((scene) => hasAssets(SCENES[scene]));
    const scenes = positionals.length ? [...new Set(positionals)] : installed;
    for (const scene of scenes) {
        if (!Object.hasOwn(SCENES, scene)) {
            throw new Error(`Unknown scene "${scene}". Use ${Object.keys(SCENES).join(", ")}.`);
        }
        if (!installed.includes(scene)) {
            throw new Error(`Assets for "${scene}" are missing from public/assets. See the optional ORCA setup in README.md.`);
        }
    }
    if (scenes.length === 0) {
        throw new Error("No scene assets found in public/assets.");
    }

    const stamp = new Date().toISOString().replaceAll(/[-:.]/g, "");
    const prefix = `eval_${values.quick ? "quick_" : ""}${stamp}`;
    const size = values.quick ? "640x360" : "1920x1080";
    const frames = values.quick ? "8" : "480";
    const refGrid = values.quick ? "2" : "8";
    const benchSizes = values.quick ? [size] : [size, "3840x2160"];
    const benchArgs = values.quick ? ["--frames", "12", "--warmup", "12"] : [];

    for (const scene of scenes) {
        const name = `${prefix}_${scene}`;
        const query = `scene=${scene}`;
        const captureArgs = ["--run", name, "--size", size, "--frames", frames];
        console.log(`${scene}: capturing SR, FG, and reference frames`);
        run("capture", "capture", "--fg", ...captureArgs, "--warmup", "16", "--query", `${query}&refgrid=${refGrid}`);
        run("capture", "capture", ...captureArgs, "--series", "sr", "--prefix", "sr60_", "--warmup", "32", "--query", query);
        run("metrics", "--run", `results/${name}`, "--out", `results/${name}/metrics_all.json`);

        console.log(`${scene}: benchmarking pipeline passes`);
        for (const benchSize of benchSizes) {
            const args = ["bench", "--size", benchSize, "--inflight", "4", ...benchArgs];
            run("capture", ...args, "--query", query, "--tag", name);
            if (!values.quick) {
                run("capture", ...args, "--query", `${query}&lights=1024`, "--tag", `${name}_lights1024`);
            }
        }
    }
}

try {
    main();
} catch (error) {
    console.error(error.message);
    process.exitCode = 1;
}
