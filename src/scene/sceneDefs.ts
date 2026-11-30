// Scene registry: everything that differs between test scenes.
//
// Positions and directions are Babylon.js world coordinates in metres, i.e.
// after the glTF loader's right- to left-handed flip (glTF x -> -x).
// scene-info.json (camera path, lights, bounds) is written next to each
// converted ORCA scene by tools/scenes/convert_orca.py.

import type { CameraKey } from "./cameraPath.ts";

export type Vec3 = [number, number, number];

/** Camera walk: explicit keys, or a segment of the artist camera path stored in scene-info.json. */
export type CameraPathSpec =
    | { keys: CameraKey[] }
    | {
          /** take the scene-info camera path between these artist times (seconds) ... */
          from: number;
          to: number;
          /** ... and play it over this many seconds */
          duration: number;
          /** look this far ahead along the camera's view axis (metres) */
          lookDistance?: number;
      };

export interface SceneDef {
    id: string;
    label: string;
    /** glTF / GLB path relative to the site base */
    asset: string;
    /** scene-info.json next to the asset (ORCA scenes) */
    info?: string;
    /** short attribution shown in the live demo and README */
    credit: string;
    license: string;
    camera: {
        /** vertical field of view, radians */
        fov: number;
        near: number;
        far: number;
        path: CameraPathSpec;
    };
    lighting: {
        exposure: number;
        contrast: number;
        /** display-referred clear colour of every render target */
        sky: Vec3;
        sun: {
            /** direction the light travels (pointing down) */
            direction: Vec3;
            intensity: number;
            color: Vec3;
        };
        fill: { intensity: number; sky: Vec3; ground: Vec3 };
        /** square ortho shadow frustum of this size (m) centred here, depth range along the sun */
        shadow: { center: Vec3; size: number; depth: number };
        /** multiplies every material's emissive colour */
        emissiveIntensity: number;
        /** point lights at the scene-info light positions (names starting "pointLight"), rendered clustered */
        pointLights?: { intensity: number; range: number; color: Vec3 };
    };
    /** rigid moving object (rigid-motion test), or null */
    mover: { center: Vec3; radius: [number, number]; bob: number; speed: number; size: number } | null;
    /** ?lights=N places N clustered point lights uniformly in this box */
    lightBox: { min: Vec3; max: Vec3 };
}

/** Khronos glTF Sponza (Crytek), bundled with the demo. */
const SPONZA: SceneDef = {
    id: "sponza",
    label: "Sponza (Crytek)",
    asset: "assets/sponza/Sponza.gltf",
    credit: "Sponza by Frank Meinl, Crytek; glTF from Khronos glTF-Sample-Assets",
    license: "Cryengine Limited License Agreement",
    camera: {
        fov: 1.0,
        near: 0.05,
        far: 100,
        path: {
            keys: [
                { t: 0.0, eye: [10.5, 1.7, -0.6], target: [0.0, 2.6, 0.6] },
                { t: 2.0, eye: [7.0, 1.75, -0.2], target: [-2.0, 3.4, 3.0] },
                { t: 4.0, eye: [3.5, 1.8, 0.4], target: [-6.0, 2.6, -1.5] },
                { t: 6.0, eye: [0.0, 1.9, 0.3], target: [-9.0, 3.6, 1.5] },
                { t: 8.0, eye: [-3.5, 2.0, -0.2], target: [-12.0, 2.4, -2.5] },
            ],
        },
    },
    lighting: {
        exposure: 1.3,
        contrast: 1.1,
        sky: [0.62, 0.74, 0.88],
        sun: { direction: [-0.2, -1, 0.12], intensity: 5.0, color: [1.0, 0.93, 0.82] },
        fill: { intensity: 1.1, sky: [0.75, 0.82, 0.95], ground: [0.32, 0.27, 0.22] },
        // A zero size fits the shadow frustum to the casters.
        shadow: { center: [8, 30, -6], size: 0, depth: 60 },
        emissiveIntensity: 1,
    },
    mover: { center: [0.0, 1.35, 0.0], radius: [3.2, 1.3], bob: 0.25, speed: 0.55, size: 1 },
    lightBox: { min: [-13.5, 0.3, -5.6], max: [13.5, 8.8, 5.6] },
};

/** Unreal Engine Sun Temple (Epic Games), NVIDIA ORCA. */
const SUN_TEMPLE: SceneDef = {
    id: "suntemple",
    label: "Sun Temple (Epic Games, ORCA)",
    asset: "assets/suntemple/scene.glb",
    info: "assets/suntemple/scene-info.json",
    credit: "Unreal Engine Sun Temple by Epic Games, NVIDIA Open Research Content Archive (ORCA)",
    license: "CC BY-NC-SA 4.0",
    // artist path 36..48 s at its own speed: corridor into the rotunda (arches, trees, statue)
    camera: { fov: 1.0, near: 0.05, far: 600, path: { from: 36, to: 48, duration: 12 } },
    lighting: {
        exposure: 1.2,
        contrast: 1.1,
        sky: [0.55, 0.68, 0.86],
        // the FBX directional light shines along its node's -Y axis (scene-info.json): low evening sun
        sun: { direction: [-0.578, -0.36, 0.733], intensity: 5.0, color: [1.0, 0.86, 0.68] },
        fill: { intensity: 0.8, sky: [0.7, 0.78, 0.92], ground: [0.3, 0.24, 0.18] },
        shadow: { center: [3, 6, 8], size: 70, depth: 220 },
        emissiveIntensity: 4,
        pointLights: { intensity: 6, range: 9, color: [1.0, 0.62, 0.32] },
    },
    // laps the statue in the middle of the rotunda (floor at y ~ 8)
    mover: { center: [0.0, 9.4, 0.0], radius: [3.6, 3.6], bob: 0.25, speed: 0.6, size: 1 },
    lightBox: { min: [-10, 8.2, -10], max: [10, 14, 22] },
};

/** Amazon Lumberyard Bistro, exterior (NVIDIA ORCA). */
const BISTRO_EXTERIOR: SceneDef = {
    id: "bistro",
    label: "Bistro exterior (Amazon Lumberyard, ORCA)",
    asset: "assets/bistro/scene.glb",
    info: "assets/bistro/scene-info.json",
    credit: "Amazon Lumberyard Bistro, NVIDIA Open Research Content Archive (ORCA)",
    license: "CC BY 4.0",
    camera: { fov: 1.0, near: 0.1, far: 800, path: { from: 16, to: 32, duration: 16 } },
    lighting: {
        exposure: 1.1,
        contrast: 1.1,
        sky: [0.6, 0.72, 0.86],
        // directionalLight1's -Y axis (scene-info.json)
        sun: { direction: [0.0, -0.876, -0.482], intensity: 5.0, color: [1.0, 0.92, 0.8] },
        fill: { intensity: 1.0, sky: [0.72, 0.8, 0.95], ground: [0.3, 0.27, 0.24] },
        shadow: { center: [5, 0, -2], size: 90, depth: 200 },
        emissiveIntensity: 2,
    },
    mover: null,
    lightBox: { min: [-10, 0.3, -30], max: [20, 8, 15] },
};

/** Amazon Lumberyard Bistro, interior (NVIDIA ORCA). */
const BISTRO_INTERIOR: SceneDef = {
    id: "bistro-interior",
    label: "Bistro interior (Amazon Lumberyard, ORCA)",
    asset: "assets/bistro-interior/scene.glb",
    info: "assets/bistro-interior/scene-info.json",
    credit: "Amazon Lumberyard Bistro, NVIDIA Open Research Content Archive (ORCA)",
    license: "CC BY 4.0",
    camera: { fov: 1.0, near: 0.03, far: 200, path: { from: 0, to: 16, duration: 16 } },
    lighting: {
        exposure: 1.3,
        contrast: 1.1,
        sky: [0.6, 0.72, 0.86],
        // the interior FBX has no sun: the exterior's, through the windows
        sun: { direction: [0.0, -0.876, -0.482], intensity: 3.0, color: [1.0, 0.92, 0.8] },
        fill: { intensity: 1.2, sky: [0.85, 0.82, 0.78], ground: [0.35, 0.28, 0.22] },
        shadow: { center: [-6, 2, -3], size: 30, depth: 80 },
        emissiveIntensity: 3,
        pointLights: { intensity: 4, range: 6, color: [1.0, 0.8, 0.6] },
    },
    mover: null,
    lightBox: { min: [-12, 0.3, -9], max: [1, 3.5, 4] },
};

export const SCENES: Record<string, SceneDef> = {
    [SPONZA.id]: SPONZA,
    [SUN_TEMPLE.id]: SUN_TEMPLE,
    [BISTRO_EXTERIOR.id]: BISTRO_EXTERIOR,
    [BISTRO_INTERIOR.id]: BISTRO_INTERIOR,
};

export const DEFAULT_SCENE = SPONZA.id;

/**
 * Depth stored in the G-buffer is linear view depth / DEPTH_RANGE, clamped to 1.
 * All SR / FG depth thresholds are in these units (SR 0.01 = 1 m, FG 0.004 =
 * 0.4 m), independent of each scene's far plane.
 */
export const DEPTH_RANGE = 100;
