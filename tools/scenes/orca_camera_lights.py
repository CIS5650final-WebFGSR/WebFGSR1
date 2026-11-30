"""ORCA camera path and lights -> scene-info.json (written for WebFGSR; called by convert_orca.py).

Why this exists: neither open-source converter delivers them usably for these
scenes. assimp's glTF export keeps the animated camera and light *nodes* but
drops the camera and light objects. FBX2glTF 0.13.1 (godotengine fork) exports
real glTF cameras and KHR_lights_punctual lights, but with the FBX axes
uncorrected (checked on Sun Temple): its camera looks along the FBX camera's
local -Z, 90 degrees left of the walking direction, and its sun shines upward.
So the assimp glTF's node animation is sampled here instead.

Conventions and their sources:
  - an FBX camera looks along its node's local +X, an FBX light shines along
    local -Y: assimp code/AssetLib/FBX/FBXConverter.cpp (ConvertCamera sets
    mLookAt = (1, 0, 0), ConvertLight mDirection = (0, -1, 0)); Falcor, the
    renderer the ORCA scenes were made for, uses the same values through
    assimp. All three local axes are written out; sceneDefs.ts / loadScene.ts
    pick +X (camera) and -Y (sun);
  - assimp 6 puts the camera animation on the Camera_$AssimpFbx$_Translation /
    _Rotation pivot nodes and leaves the Camera leaf at identity, so the whole
    parent chain is composed. (Falcor's fixFbxCameraAnimation resets those
    pivots to identity instead, because assimp 5.2.5 animated the leaf.);
  - sampling follows the glTF 2.0 animation rules: LINEAR / STEP samplers,
    rotations slerped;
  - Babylon.js's glTF loader turns the right-handed glTF into its left-handed
    world with x -> -x, so positions and directions are written in Babylon
    world space.
"""

import math
import re
import struct

import numpy as np

COMPONENTS = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_accessor(g, bin_data, idx):
    a = g["accessors"][idx]
    bv = g["bufferViews"][a["bufferView"]]
    fmt, size = COMPONENTS[a["componentType"]]
    n = NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", size * n)
    out = []
    for i in range(a["count"]):
        out.append(struct.unpack_from("<" + fmt * n, bin_data, off + i * stride))
    return np.array(out, dtype=np.float64)


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(a, b, t):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + t * (b - a)
        return r / np.linalg.norm(r)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def trs_matrix(t, r, s):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(r) * np.asarray(s)[None, :]
    m[:3, 3] = t
    return m


class Animator:
    """Evaluates node world matrices of a glTF at time t (LINEAR / STEP samplers)."""

    def __init__(self, g, bin_data):
        self.g = g
        self.parent = {}
        for i, n in enumerate(g["nodes"]):
            for c in n.get("children", []):
                self.parent[c] = i
        self.tracks = {}
        for anim in g.get("animations", [])[:1]:
            for ch in anim["channels"]:
                s = anim["samplers"][ch["sampler"]]
                times = read_accessor(g, bin_data, s["input"])[:, 0]
                values = read_accessor(g, bin_data, s["output"])
                self.tracks[(ch["target"]["node"], ch["target"]["path"])] = (times, values, s.get("interpolation", "LINEAR"))
        self.duration = max((t[0][-1] for t in self.tracks.values()), default=0.0)

    def sample(self, node, path, t, default):
        tr = self.tracks.get((node, path))
        if tr is None:
            return default
        times, values, interp = tr
        if len(times) == 1 or t <= times[0]:
            return values[0]
        if t >= times[-1]:
            return values[-1]
        k = int(np.searchsorted(times, t) - 1)
        u = (t - times[k]) / max(times[k + 1] - times[k], 1e-9)
        if interp == "STEP":
            return values[k]
        if path == "rotation":
            return slerp(values[k], values[k + 1], u)
        return values[k] * (1 - u) + values[k + 1] * u

    def local(self, i, t):
        n = self.g["nodes"][i]
        if "matrix" in n and not any((i, p) in self.tracks for p in ("translation", "rotation", "scale")):
            return np.array(n["matrix"], float).reshape(4, 4).T
        tt = self.sample(i, "translation", t, np.array(n.get("translation", [0, 0, 0]), float))
        rr = self.sample(i, "rotation", t, np.array(n.get("rotation", [0, 0, 0, 1]), float))
        ss = self.sample(i, "scale", t, np.array(n.get("scale", [1, 1, 1]), float))
        return trs_matrix(tt, rr, ss)

    def world(self, i, t):
        m = self.local(i, t)
        p = self.parent.get(i)
        while p is not None:
            m = self.local(p, t) @ m
            p = self.parent.get(p)
        return m


def to_babylon(v, scale):
    """glTF (right-handed) point -> Babylon world after the loader's __root__ flip (x -> -x)."""
    return [round(-v[0] * scale, 4), round(v[1] * scale, 4), round(v[2] * scale, 4)]


def to_babylon_dir(v):
    n = np.asarray(v, float)
    n = n / max(np.linalg.norm(n), 1e-12)
    return [round(-n[0], 5), round(n[1], 5), round(n[2], 5)]


def scene_info(g, bin_data, scale):
    """Camera path (2 samples per second of the first animation), lights and bounds of glTF `g`."""
    anim = Animator(g, bin_data)
    names = {i: n.get("name", "") for i, n in enumerate(g["nodes"])}
    info = {"cameraPath": None, "lights": [], "bounds": None}

    cam = next((i for i, n in names.items() if n == "Camera"), None)
    if cam is not None and anim.duration > 0:
        keys = []
        steps = max(8, int(math.ceil(anim.duration * 2)))
        for k in range(steps + 1):
            t = anim.duration * k / steps
            m = anim.world(cam, t)
            eye = m[:3, 3]
            keys.append({
                "t": round(t, 4),
                "eye": to_babylon(eye, scale),
                # view axes of the camera node (FBX cameras look along +X)
                "axisX": to_babylon_dir(m[:3, 0]),
                "axisY": to_babylon_dir(m[:3, 1]),
                "axisZ": to_babylon_dir(m[:3, 2]),
            })
        info["cameraPath"] = {"duration": anim.duration, "keys": keys}

    for i, n in names.items():
        nl = n.lower()
        if "$assimpfbx$" in nl:
            continue
        if re.match(r"(directional|point|spot)light\d*$", nl) or nl.startswith(("directionallight", "pointlight", "spotlight")):
            m = anim.world(i, 0.0)
            info["lights"].append({
                "name": n,
                "position": to_babylon(m[:3, 3], scale),
                "axisX": to_babylon_dir(m[:3, 0]),
                "axisY": to_babylon_dir(m[:3, 1]),
                "axisZ": to_babylon_dir(m[:3, 2]),
            })

    # world bounds from mesh bounds and node matrices at t = 0
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for i, n in enumerate(g["nodes"]):
        if "mesh" not in n:
            continue
        m = anim.world(i, 0.0)
        for p in g["meshes"][n["mesh"]]["primitives"]:
            a = g["accessors"][p["attributes"]["POSITION"]]
            mn, mx = np.array(a["min"]), np.array(a["max"])
            for c in range(8):
                corner = np.array([(mn, mx)[(c >> k) & 1][k] for k in range(3)] + [1.0])
                w = (m @ corner)[:3]
                lo = np.minimum(lo, w)
                hi = np.maximum(hi, w)
    b0 = to_babylon(lo, scale)
    b1 = to_babylon(hi, scale)
    info["bounds"] = {"min": [min(b0[k], b1[k]) for k in range(3)], "max": [max(b0[k], b1[k]) for k in range(3)]}
    return info
