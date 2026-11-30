#!/usr/bin/env python3
"""Convert an NVIDIA ORCA / Falcor FBX scene into a web-ready glTF for WebFGSR.

    python3 tools/scenes/convert_orca.py --fbx <scene.fbx> --out public/assets/<id> [--scale 1]
           [--max-color 1024] [--max-normal 1024] [--max-attrib 512] [--jobs 8] [--keep-work]

Assimp exports geometry and animation to glTF. The ORCA helpers convert
textures and their material slots, and extract cameras and lights into
scene-info.json. gltfpack merges meshes and applies meshopt compression.

Outputs in --out: scene.glb, textures/*.jpg|png, scene-info.json, LICENSE.txt
(copied from the scene's archive when present).

Sources of the ORCA-specific rules (details in each module's header):
  - texture convention: README.txt of each ORCA archive;
  - texture slots and the ".DoubleSided" material flag: Falcor's FBX importer
    (github.com/NVIDIAGameWorks/Falcor,
    Source/plugins/importers/AssimpImporter/AssimpImporter.cpp:
    kTextureMappings, createMaterial);
  - camera +X / light -Y axes: assimp code/AssetLib/FBX/FBXConverter.cpp
    (ConvertCamera, ConvertLight);
  - target layout: the glTF 2.0 specification.
Tool versions used for the published assets: assimp 6.0.6, Pillow 12.1,
gltfpack 0.24.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from orca_camera_lights import scene_info
from orca_materials import rebuild_materials
from orca_textures import convert_images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fbx", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--scale", type=float, default=1.0, help="scene units -> metres (assimp already writes metres)")
    ap.add_argument("--max-color", type=int, default=1024)
    ap.add_argument("--max-normal", type=int, default=1024)
    ap.add_argument("--max-attrib", type=int, default=512)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--gltfpack", default="npx --yes gltfpack@0.24", help="gltfpack command")
    ap.add_argument("--keep-work", action="store_true", help="keep the intermediate glTF in <out>/.work")
    args = ap.parse_args()

    fbx = args.fbx.resolve()
    out = args.out.resolve()
    work = out / ".work"
    tex_dir = out / "textures"
    if tex_dir.exists():
        shutil.rmtree(tex_dir)
    tex_dir.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)

    # 1. assimp (open source): FBX -> glTF
    raw = work / "assimp.gltf"
    print(f"[1/5] assimp {fbx.name} -> glTF", flush=True)
    subprocess.run(["assimp", "export", str(fbx), str(raw), "-fgltf2"], check=True, stdout=subprocess.DEVNULL)
    g = json.loads(raw.read_text())
    bin_path = work / g["buffers"][0]["uri"]
    bin_data = bin_path.read_bytes()

    # Read the original camera and light metadata before rewriting the glTF.
    info = scene_info(g, bin_data, args.scale)

    src_dir = fbx.parent
    limits = {"color": args.max_color, "normal": args.max_normal, "attrib": args.max_attrib}
    image_map, converted, missing = convert_images(g, src_dir, tex_dir, limits, args.jobs)

    summary = rebuild_materials(g, image_map, converted)

    # glue for gltfpack: drop what the web scene does not use, convert units
    for key in ("animations", "cameras"):
        g.pop(key, None)
    g.pop("extensions", None)
    g["extensionsUsed"] = []
    g.pop("extensionsRequired", None)
    for mesh in g["meshes"]:
        for p in mesh["primitives"]:
            p.pop("extensions", None)
            # TEXCOORD_1 is the lightmap set: unused here
            p["attributes"].pop("TEXCOORD_1", None)
    # wrap the scene in a node that converts the scene units to metres
    roots = g["scenes"][g.get("scene", 0)]["nodes"]
    g["nodes"].append({"name": "units", "scale": [args.scale] * 3, "children": roots})
    g["scenes"][g.get("scene", 0)]["nodes"] = [len(g["nodes"]) - 1]
    g["buffers"][0]["uri"] = os.path.relpath(bin_path, out)
    fixed = out / "scene.fixed.gltf"
    fixed.write_text(json.dumps(g))
    print(f"[3/5] materials: {summary}", flush=True)

    (out / "scene-info.json").write_text(json.dumps({"source": fbx.name, "scale": args.scale, **info}, indent=1))
    print(f"[4/5] scene-info: bounds {info['bounds']}, camera keys {len(info['cameraPath']['keys']) if info['cameraPath'] else 0}, lights {len(info['lights'])}", flush=True)

    # 5. gltfpack (open source): merge per material, quantize, meshopt-compress; keep textures external
    glb = out / "scene.glb"
    # -vpf: float positions (still meshopt-compressed). Integer quantization uses one
    # grid for the whole scene, which distorts small props by >10% in 100 m+ scenes.
    cmd = args.gltfpack.split() + ["-i", str(fixed), "-o", str(glb), "-c", "-tr", "-vpf", "-vt", "16"]
    print("[5/5] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=out)
    fixed.unlink()

    lic = next((p for p in (src_dir / "LICENSE.txt", src_dir.parent / "LICENSE.txt") if p.exists()), None)
    readme = next((p for p in (src_dir / "README.txt",) if p.exists()), None)
    if lic:
        text = lic.read_text(errors="replace")
        if readme:
            text += "\n\n---- README of the source archive ----\n" + readme.read_text(errors="replace")
        (out / "LICENSE.txt").write_text(text)
    if not args.keep_work:
        shutil.rmtree(work)
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"done: {glb} ({glb.stat().st_size / 1e6:.1f} MB), textures {sum(f.stat().st_size for f in tex_dir.iterdir()) / 1e6:.1f} MB, total {total / 1e6:.1f} MB")
    if missing:
        print(f"unresolved texture URIs ({len(missing)}): {missing[:8]}", file=sys.stderr)


if __name__ == "__main__":
    main()
