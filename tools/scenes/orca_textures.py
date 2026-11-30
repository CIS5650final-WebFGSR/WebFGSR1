"""ORCA textures -> browser formats (written for WebFGSR; called by convert_orca.py).

Browsers cannot decode the ORCA scenes' DDS (BC1 / BC3 / BC5 / BC7) and TGA
textures, and their normal maps use the DirectX convention. Every image that the
converter's glTF references is converted by its file-name suffix, following the
convention in the README.txt of each ORCA archive:

  *_BaseColor  RGB base colour, A opacity  -> JPEG, or PNG when it has alpha; the
               alpha statistics are returned for orca_materials.py
  *_Specular   R occlusion, G roughness, B metalness -> JPEG, pixels unchanged:
               this is already glTF's occlusion / metallicRoughness channel layout
  *_Normal     DirectX tangent space; BC5 stores only X and Y -> JPEG with the
               green channel flipped (glTF normal textures are +Y up) and
               Z = sqrt(1 - x^2 - y^2) rebuilt (as in the Direct3D block
               compression documentation)
  *_Emissive   RGB -> JPEG

Each texture is resized to at most --max-color / --max-normal / --max-attrib
pixels. Decoding, resizing and encoding are Pillow's (DDS and TGA readers,
LANCZOS); the code here only routes channels.
"""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = ("basecolor", "normal", "specular", "emissive")


def texture_kind(path: str):
    stem = Path(path.replace("\\", "/")).stem.lower()
    for kind in KINDS:
        if stem.endswith("_" + kind):
            return kind
    return None


def find_file(base: Path, uri: str):
    """Case-insensitive lookup of a texture URI (Windows separators) below base."""
    rel = uri.replace("\\", "/")
    p = base / rel
    if p.exists():
        return p
    folder = (base / rel).parent
    name = Path(rel).name.lower()
    if folder.exists():
        for f in folder.iterdir():
            if f.name.lower() == name:
                return f
    for f in base.rglob("*"):
        if f.name.lower() == name:
            return f
    return None


def resize_max(im: Image.Image, max_size: int) -> Image.Image:
    w, h = im.size
    s = max(w, h)
    if s <= max_size:
        return im
    k = max_size / s
    return im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)


def convert_texture(job):
    """Worker: decode one source texture, write the web version, return alpha stats."""
    src, dst_stem, kind, limits = job
    im = Image.open(src)
    im.load()
    info = {"src": str(src), "kind": kind, "size": list(im.size)}
    if kind == "normal":
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
        x = a[..., 0] * 2.0 - 1.0
        y = -(a[..., 1] * 2.0 - 1.0)  # DirectX -> OpenGL (glTF): flip green
        z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))  # BC5 stores XY only
        n = np.stack([x, y, z], -1) * 0.5 + 0.5
        out = Image.fromarray(np.clip(n * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
        out = resize_max(out, limits["normal"])
        path = dst_stem.with_suffix(".jpg")
        out.save(path, quality=92, subsampling=0)
    elif kind == "basecolor":
        rgba = im.convert("RGBA")
        alpha = np.asarray(rgba)[..., 3].astype(np.float32) / 255.0
        frac_transparent = float((alpha < 0.5).mean())
        frac_partial = float(((alpha > 0.05) & (alpha < 0.95)).mean())
        info.update(alphaMin=float(alpha.min()), alphaMean=float(alpha.mean()), fracTransparent=frac_transparent, fracPartial=frac_partial)
        has_alpha = alpha.min() < 0.98
        out = resize_max(rgba if has_alpha else rgba.convert("RGB"), limits["color"])
        if has_alpha:
            path = dst_stem.with_suffix(".png")
            out.save(path, optimize=True)
        else:
            path = dst_stem.with_suffix(".jpg")
            out.save(path, quality=90)
    else:  # specular (ORM) / emissive
        out = resize_max(im.convert("RGB"), limits["attrib"])
        path = dst_stem.with_suffix(".jpg")
        out.save(path, quality=90)
    info["file"] = path.name
    info["outSize"] = list(out.size)
    return info


def convert_images(g, src_dir: Path, tex_dir: Path, limits: dict, jobs: int):
    """Convert every image of glTF `g` found below src_dir into tex_dir.

    Returns (image_map, converted, missing):
      image_map  glTF image index -> (source path, kind)
      converted  (lower-case source path, kind) -> convert_texture() result
      missing    image URIs that were not found or have no known suffix
    """
    work = {}
    image_map = {}
    missing = []
    for i, img in enumerate(g.get("images", [])):
        uri = img.get("uri", "")
        kind = texture_kind(uri)
        src = find_file(src_dir, uri)
        if src is None or kind is None:
            missing.append(uri)
            continue
        image_map[i] = (src, kind)
        key = (str(src).lower(), kind)
        if key not in work:
            work[key] = (src, tex_dir / re.sub(r"[^A-Za-z0-9_.-]", "_", src.stem), kind, limits)
    print(f"[2/5] converting {len(work)} textures ({len(missing)} unresolved) with {jobs} workers", flush=True)
    converted = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for key, res in zip(work.keys(), pool.map(convert_texture, work.values(), chunksize=4)):
            converted[key] = res
    return image_map, converted, missing
