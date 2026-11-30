#!/usr/bin/env node
// Pack optional ORCA assets from public/assets, or fetch a scene archive
// attached to a GitHub release for the checkout's origin.

import { execFileSync } from "node:child_process";
import { existsSync, statSync, writeFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const assets = path.join(root, "public", "assets");

const [command, ...rest] = process.argv.slice(2);
const opt = (name, fallback) => {
    const i = rest.indexOf(`--${name}`);
    return i >= 0 && rest[i + 1] ? rest[i + 1] : fallback;
};
const tag = opt("tag", "scenes-v1");
const file = path.resolve(root, opt("file", "webfgsr-scenes.tar.gz"));
const scenes = opt("scenes", "suntemple,bistro,bistro-interior").split(",");

// macOS tar would add AppleDouble "._*" entries (extended attributes) that a Linux tar unpacks as files
const tarEnv = { ...process.env, COPYFILE_DISABLE: "1" };
const mb = (bytes) => `${(bytes / 1048576).toFixed(1)} MB`;

function has(cmd) {
    try {
        execFileSync(cmd, ["--version"], { stdio: "ignore" });
        return true;
    } catch {
        return false;
    }
}

if (command === "pack") {
    const missing = scenes.filter((s) => !existsSync(path.join(assets, s, "scene.glb")));
    if (missing.length) {
        console.error(`not converted yet: ${missing.join(", ")} (see tools/scenes/convert_orca.py)`);
        process.exit(1);
    }
    execFileSync("tar", ["-czf", file, "-C", assets, ...scenes], { stdio: "inherit", env: tarEnv });
    console.log(`${path.relative(root, file)}: ${mb(statSync(file).size)} (${scenes.join(", ")})`);
    console.log(`upload it:  gh release create ${tag} ${path.relative(root, file)} --title "Converted test scenes" --notes "WebFGSR scene assets"`);
} else if (command === "fetch") {
    if (has("gh")) {
        execFileSync("gh", ["release", "download", tag, "--pattern", path.basename(file), "--dir", path.dirname(file), "--clobber"], {
            stdio: "inherit",
            cwd: root,
        });
    } else {
        const remote = execFileSync("git", ["remote", "get-url", "origin"], { cwd: root, encoding: "utf8" }).trim();
        const m = remote.match(/github\.com[:/]([^/]+)\/(.+?)(\.git)?$/);
        if (!m) {
            throw new Error(`origin is not a GitHub repository: ${remote}`);
        }
        const url = `https://github.com/${m[1]}/${m[2]}/releases/download/${tag}/${path.basename(file)}`;
        console.log(`downloading ${url}`);
        const res = await fetch(url);
        if (!res.ok) {
            throw new Error(`HTTP ${res.status} (private repository? install the gh CLI and run gh auth login)`);
        }
        writeFileSync(file, Buffer.from(await res.arrayBuffer()));
    }
    execFileSync("tar", ["-xzf", file, "-C", assets], { stdio: "inherit", env: tarEnv });
    rmSync(file);
    console.log(`unpacked into public/assets: ${scenes.filter((s) => existsSync(path.join(assets, s))).join(", ")}`);
} else {
    console.error("usage: node tools/scenes/archive.mjs pack|fetch [--tag scenes-v1] [--file webfgsr-scenes.tar.gz] [--scenes a,b]");
    process.exit(1);
}
