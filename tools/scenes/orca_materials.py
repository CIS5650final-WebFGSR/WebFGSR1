"""ORCA materials -> glTF metallic-roughness (written for WebFGSR; called by convert_orca.py).

The converter's materials are wrong for ORCA scenes: assimp (and FBX2glTF) read
FBX Phong materials, so the packed Specular texture ends up as a Phong specular
map or is dropped. Each material is rebuilt from the textures it references
(found by their ORCA file-name suffix, see orca_textures.py):

  BaseColor  -> baseColorTexture (base colour factor kept only for its alpha)
  Specular   -> metallicRoughnessTexture AND occlusionTexture, factors 1: the ORCA
                layout R occlusion / G roughness / B metalness is the glTF one
                (glTF 2.0 specification: occlusion R, roughness G, metalness B)
  Normal     -> normalTexture
  Emissive   -> emissiveTexture, factor 1 (the scene sets the intensity)

alphaMode comes from the base colour's opacity statistics and the material
name: cut-outs (foliage, lace, string lights) become MASK with cutoff 0.5,
glass / water / ice BLEND. doubleSided follows Falcor's ".DoubleSided"
material-name flag (Falcor AssimpImporter.cpp, createMaterial), plus every
non-opaque material. The texture-slot roles are the ones Falcor's FBX importer
uses for these scenes (kTextureMappings). Alpha thresholds are defined below.
"""

import json
import re


def classify_alpha(stats, name: str):
    """OPAQUE / MASK / BLEND from the base-colour opacity channel and the material name."""
    lname = name.lower()
    glassy = any(k in lname for k in ("glass", "transparent", "water", "ice"))
    if stats is None or stats.get("alphaMin", 1.0) >= 0.98:
        return ("BLEND", 0.25) if glassy else ("OPAQUE", None)
    if glassy:
        return ("BLEND", None)
    # cut-outs (leaves, lace, string lights): mostly 0 or 1 alpha -> alpha test
    if stats["fracTransparent"] > 0.01 and stats["fracPartial"] < 0.5 * max(stats["fracTransparent"], 1e-6) + 0.15:
        return ("MASK", None)
    if stats["fracTransparent"] > 0.01:
        return ("MASK", None)
    return ("OPAQUE", None)


def rebuild_materials(g, image_map, converted):
    """Replace the materials, images, textures and samplers of glTF `g` in place.

    image_map / converted come from orca_textures.convert_images(). Returns the
    number of OPAQUE / MASK / BLEND materials.
    """
    new_images, new_textures, img_index = [], [], {}

    def tex_ref(old_image):
        src, kind = image_map[old_image]
        res = converted[(str(src).lower(), kind)]
        if res["file"] not in img_index:
            img_index[res["file"]] = len(new_images)
            new_images.append({"uri": "textures/" + res["file"], "mimeType": "image/png" if res["file"].endswith(".png") else "image/jpeg"})
            new_textures.append({"sampler": 0, "source": img_index[res["file"]]})
        return {"index": img_index[res["file"]]}, res

    old_tex_to_img = {i: t["source"] for i, t in enumerate(g.get("textures", []))}
    summary = {"OPAQUE": 0, "MASK": 0, "BLEND": 0}
    new_materials = []
    for m in g["materials"]:
        # every texture the converter attached to this material, whatever slot it chose
        refs = []
        for v in json.dumps(m).split('"index": ')[1:]:
            ti = int(re.match(r"\d+", v).group(0))
            ii = old_tex_to_img.get(ti)
            if ii in image_map:
                refs.append(ii)
        by_kind = {}
        for ii in refs:
            by_kind.setdefault(image_map[ii][1], ii)
        name = m.get("name", "material")
        pbr_old = m.get("pbrMetallicRoughness", {})
        nm = {"name": name, "pbrMetallicRoughness": {}}
        pbr = nm["pbrMetallicRoughness"]
        color_stats = None
        bcf = list(pbr_old.get("baseColorFactor", [1, 1, 1, 1]))
        if "basecolor" in by_kind:
            ref, color_stats = tex_ref(by_kind["basecolor"])
            pbr["baseColorTexture"] = ref
            bcf = [1, 1, 1, bcf[3]]
        if "specular" in by_kind:
            ref, _ = tex_ref(by_kind["specular"])
            pbr["metallicRoughnessTexture"] = ref
            nm["occlusionTexture"] = dict(ref)
            pbr["metallicFactor"] = 1.0
            pbr["roughnessFactor"] = 1.0
        else:
            pbr["metallicFactor"] = float(pbr_old.get("metallicFactor", 0.0))
            pbr["roughnessFactor"] = float(pbr_old.get("roughnessFactor", 0.6))
        if "normal" in by_kind:
            nm["normalTexture"], _ = tex_ref(by_kind["normal"])
        if "emissive" in by_kind:
            nm["emissiveTexture"], _ = tex_ref(by_kind["emissive"])
            nm["emissiveFactor"] = [1.0, 1.0, 1.0]
        mode, alpha = classify_alpha(color_stats, name)
        if alpha is not None:
            bcf[3] = alpha
        pbr["baseColorFactor"] = bcf
        if mode != "OPAQUE":
            nm["alphaMode"] = mode
        if mode == "MASK":
            nm["alphaCutoff"] = 0.5
        if name.lower().endswith(".doublesided") or mode != "OPAQUE":
            nm["doubleSided"] = True
        summary[mode] += 1
        new_materials.append(nm)

    g["materials"] = new_materials
    g["images"] = new_images
    g["textures"] = new_textures
    g["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    return summary
