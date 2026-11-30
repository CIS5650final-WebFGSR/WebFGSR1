# WebFGSR

WebFGSR adapts Mob-FGSR to WebGPU with Babylon.js and WGSL. The default demo targets 60 displayed
frames per second at 1920×1080. It renders the scene at 960×540 on alternate ticks, upscales each
rendered frame, and interpolates one midpoint frame between consecutive upscaled frames.
Actual cadence depends on the browser and GPU.

CIS 5650 GPU Programming and Architecture, Fall 2026: Hangyu Zhang, Weike Qian, Yikai Li.

## Run locally

Use Node.js 22.12 or newer and desktop Chrome or Edge with a WebGPU adapter that supports
`float32-filterable`. GPU benchmarks and per-pass timing also require `timestamp-query`.
The Sponza scene and its textures are bundled.

```sh
npm ci --ignore-scripts
npm run dev
```

Open the URL printed by Vite. The demo panel offers the low-resolution original, native rendering,
SR, FG, and combined SR + FG. Add `?debug=1` to inspect motion, depth, and reconstruction views.
Use `npm run build` and `npm run preview` to check the production build locally.

## Deploy to GitHub Pages

In the GitHub repository, set **Settings → Pages → Source** to **GitHub Actions**. The included
[Pages workflow](.github/workflows/deploy-pages.yml) builds and publishes `dist/` on pushes to `main`
or from **Actions → Deploy WebFGSR to GitHub Pages → Run workflow**. The production build uses
relative asset URLs so it works under the repository path and can be hosted under a different name.

## Reproduce and extend

- `node tools/validate-wgsl.mjs` checks the WGSL compute shaders in Chrome.
  `npm run capture -- smoke --modes fgsr,fg,sr,original,ref` exercises the live renderer.
- `npm run capture -- --help` lists capture and GPU benchmark options. Run `npm run metrics -- --help`
  for PSNR and SSIM comparisons. Capture output goes into `results/`.
- `npm run eval:scenes -- --quick` runs a small capture, quality comparison, and benchmark for every
  installed scene. Add a scene ID, such as `sponza`, to select a single scene.
- For video export, install the optional FFmpeg binary with `npm rebuild ffmpeg-static`, then see
  `npm run media -- --help`.
- The scene registry also supports Sun Temple, Bistro exterior, and Bistro interior. To enable
  them, use [the ORCA conversion tool](tools/scenes/convert_orca.py) or obtain the converted
  scene archive separately. Place each `scene.glb`, `scene-info.json`, and its accompanying assets
  under the corresponding `public/assets/suntemple`, `public/assets/bistro`, or
  `public/assets/bistro-interior` directory before starting Vite or rebuilding. The scene menu
  shows scenes with assets available when Vite starts. From a checkout whose own Release has `scenes-v1`,
  `npm run scenes:fetch` installs the archive.

Common URL options include `?out=1920x1080` for output size, `?scale=2` for the per-axis render
ratio, `?lights=1024` for clustered lighting stress tests, and `?mover=0` to hide the test object.

## References

- **Mob-FGSR**: Sipeng Yang, Qingchuan Zhu, Junhao Zhuge, Qiang Qiu, Chen Li, Yuzhong Yan,
  Huihui Xu, Ling-Qi Yan and Xiaogang Jin. *Mob-FGSR: Frame Generation and Super Resolution for
  Mobile Real-Time Rendering.* ACM SIGGRAPH 2024 Conference Papers.
  [Project page](https://mob-fgsr.github.io/), [reference code](https://github.com/Mob-FGSR/MobFGSR)
  (C++ / OpenGL, CC BY-NC 4.0). Our SR and FG passes are WGSL ports of its compute shaders.
- **[Babylon.js](https://www.babylonjs.com/)** (Apache-2.0) renders the scenes and runs the compute
  shaders.
- **Scenes**: Sponza (Crytek; glTF from Khronos glTF-Sample-Assets); Amazon Lumberyard Bistro
  (CC BY 4.0) and Sun Temple by Epic Games (CC BY-NC-SA 4.0), both from
  [NVIDIA ORCA](https://developer.nvidia.com/orca), converted for the web with
  [assimp](https://github.com/assimp/assimp) and [gltfpack](https://github.com/zeux/meshoptimizer).

## Pipeline

The combined SR + FG mode alternates between a render tick and a generate tick.
Babylon.js renders colour and the G-buffer. WGSL compute shaders handle SR and FG.

**Render tick**: render frame N and super-resolve it.

| | Pass | Size | What it does |
|---|---|---|---|
| 1 | Colour | 960×540 | Babylon.js renders the scene, offset by a sub-pixel jitter that changes every frame |
| 2 | G-buffer | 960×540 | motion vector and depth of every pixel |
| 3 | Dilate | 960×540 | each pixel takes the motion and depth of the nearest surface in its 3×3 neighbourhood, so edges move with the object in front |
| 4 | Blend history | 1920×1080 | Reproject and clamp the previous SR frame, then blend it with the current frame where the depth matches. Use bilinear upsampling to seed the history. |
| 5 | Present | 1920×1080 | Show SR frame N−1 once both inputs are available. |

**Generate tick**: interpolate frame N−½ from SR frames N−1 and N, with Dilate's motion and depth of
both.

| | Pass | Size | What it does |
|---|---|---|---|
| 6 | Clear | 960×540 | empties the reprojection buffer |
| 7 | Reproject (splat) | 960×540 | projects pixels to the midpoint and keeps the nearest surface at each destination. Uses quadratic motion for evenly spaced frames and linear motion when suitable history is unavailable |
| 8 | Fill | 960×540 | fills the cracks and holes that splatting leaves, from the neighbouring pixels |
| 9 | Warp (fuse) | 1920×1080 | Sample both SR frames along the motion path. Prefer the in-bounds sample at screen edges and the farther surface at depth discontinuities. At matching depths, blend the colours or use the nearer frame in time if the colours agree. |
| 10 | Present | 1920×1080 | shows generated frame N−½ |

Display order is SR N−1, generated N−½, SR N, generated N+½, and so on. The live pipeline buffers
one rendered frame for interpolation. Generated frames stay separate from the SR history.
The G-buffer tracks opaque geometry and cutout textures. Blended surfaces such as glass follow
the motion of the opaque surface behind them by default.
