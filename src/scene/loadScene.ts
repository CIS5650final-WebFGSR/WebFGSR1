import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import "@babylonjs/core/Lights/Clustered/clusteredLightingSceneComponent";
import "@babylonjs/loaders/glTF";
import { ClusteredLightContainer } from "@babylonjs/core/Lights/Clustered/clusteredLightContainer";
import { PointLight } from "@babylonjs/core/Lights/pointLight";
import { Scene } from "@babylonjs/core/scene";
import { ImportMeshAsync, type ISceneLoaderProgressEvent } from "@babylonjs/core/Loading/sceneLoader";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { HemisphericLight } from "@babylonjs/core/Lights/hemisphericLight";
import { ShadowGenerator } from "@babylonjs/core/Lights/Shadows/shadowGenerator";
import { RenderTargetTexture } from "@babylonjs/core/Materials/Textures/renderTargetTexture";
import { ImageProcessingConfiguration } from "@babylonjs/core/Materials/imageProcessingConfiguration";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { MeshoptCompression } from "@babylonjs/core/Meshes/Compression/meshoptCompression";
import { CreateTorusKnot } from "@babylonjs/core/Meshes/Builders/torusKnotBuilder";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Quaternion, Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Light } from "@babylonjs/core/Lights/light";

import { CameraPath, type CameraKey } from "./cameraPath";
import type { SceneDef, Vec3 } from "./sceneDefs";

export interface SceneContent {
    def: SceneDef;
    scene: Scene;
    /** every mesh with geometry that the render targets draw */
    meshes: AbstractMesh[];
    /** the moving object (also contained in `meshes`), if the scene has one */
    mover: Mesh | null;
    sun: DirectionalLight;
    shadowGenerator: ShadowGenerator;
    /** display-referred clear colour of the render targets */
    skyColor: Color4;
    /** deterministic camera walk */
    path: CameraPath;
    /** places the moving object for simulation time t (seconds) */
    setMoverTime(t: number): void;
    setMoverEnabled(enabled: boolean): void;
    /** point lights rendered through the clustered light container (0 = none) */
    clusteredLights: number;
}

/** scene-info.json written by tools/scenes/convert_orca.py */
interface SceneInfo {
    cameraPath: { duration: number; keys: { t: number; eye: Vec3; axisX: Vec3; axisY: Vec3; axisZ: Vec3 }[] } | null;
    lights: { name: string; position: Vec3 }[];
    bounds: { min: Vec3; max: Vec3 } | null;
}

export interface LoadOptions {
    /** site base URL (import.meta.env.BASE_URL), ends with "/" */
    base: string;
    /** ?lights=N: N random clustered point lights in def.lightBox (0 = none) */
    randomLights: number;
    /** ?shadowEveryFrame=1 */
    shadowEveryFrame: boolean;
    /** ?moverSpin=0 keeps the moving object's orientation fixed */
    moverSpin: boolean;
    /** loading progress for the page (download, then textures left) */
    onStatus?: (text: string) => void;
}

/** Small deterministic PRNG (mulberry32) so every run places the same lights. */
function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** ?lights=N: coloured point lights spread uniformly in the scene's light box (shading-heavy variant). */
function randomLights(scene: Scene, def: SceneDef, count: number): PointLight[] {
    const rand = mulberry32(5650);
    const { min, max } = def.lightBox;
    const lights: PointLight[] = [];
    for (let i = 0; i < count; i++) {
        const p = new Vector3(min[0] + (max[0] - min[0]) * rand(), min[1] + (max[1] - min[1]) * rand(), min[2] + (max[2] - min[2]) * rand());
        const light = new PointLight(`clustered${i}`, p, scene);
        const hue = rand();
        light.diffuse = Color3.FromHSV(hue * 360, 0.55 + 0.35 * rand(), 1.0);
        light.specular = light.diffuse.scale(0.5);
        light.intensity = 0.25 + 0.45 * rand();
        light.range = 2.0 + 1.5 * rand();
        light.shadowEnabled = false;
        lights.push(light);
    }
    return lights;
}

/** Camera walk from the def: explicit keys, or a resampled segment of the artist path. */
function buildPath(def: SceneDef, info: SceneInfo | null): CameraPath {
    const spec = def.camera.path;
    if ("keys" in spec) {
        return new CameraPath(spec.keys);
    }
    const src = info?.cameraPath?.keys;
    if (!src || src.length < 2) {
        throw new Error(`${def.id}: scene-info.json has no camera path`);
    }
    const look = spec.lookDistance ?? 10;
    const span = spec.to - spec.from;
    const keys: CameraKey[] = [];
    for (const k of src) {
        if (k.t < spec.from - 1e-6 || k.t > spec.to + 1e-6) {
            continue;
        }
        // FBX cameras look along their node's +X axis (checked against the walking direction)
        const f = k.axisX;
        keys.push({
            t: ((k.t - spec.from) / span) * spec.duration,
            eye: k.eye,
            target: [k.eye[0] + f[0] * look, k.eye[1] + f[1] * look, k.eye[2] + f[2] * look],
        });
    }
    if (keys.length < 2) {
        throw new Error(`${def.id}: camera path segment ${spec.from}..${spec.to} has fewer than two keys`);
    }
    return new CameraPath(keys);
}

const v3 = (v: Vec3) => new Vector3(v[0], v[1], v[2]);
const c3 = (v: Vec3) => new Color3(v[0], v[1], v[2]);

export async function loadScene(engine: AbstractEngine, def: SceneDef, opts: LoadOptions): Promise<SceneContent> {
    // Serve the meshopt decoder alongside gltfpack output.
    MeshoptCompression.Configuration = { decoder: { url: `${opts.base}vendor/meshopt_decoder.js` } };

    const scene = new Scene(engine);
    scene.clearColor = new Color4(0.06, 0.07, 0.08, 1);
    scene.skipPointerMovePicking = true;
    scene.skipFrustumClipping = false;

    // Tone-map in the material so the render targets match Mob-FGSR's display-referred inputs.
    const L = def.lighting;
    const ip = scene.imageProcessingConfiguration;
    ip.toneMappingEnabled = true;
    ip.toneMappingType = ImageProcessingConfiguration.TONEMAPPING_ACES;
    ip.exposure = L.exposure;
    ip.contrast = L.contrast;

    const infoPromise: Promise<SceneInfo | null> = def.info
        ? fetch(`${opts.base}${def.info}`).then((r) => {
              if (!r.ok) {
                  throw new Error(`${def.info}: HTTP ${r.status}`);
              }
              return r.json() as Promise<SceneInfo>;
          })
        : Promise.resolve(null);
    // Progress: the geometry file's download, then the textures (the glTF loader
    // resolves only once every texture has loaded).
    const status = opts.onStatus ?? (() => {});
    const mb = (bytes: number) => (bytes / 1048576).toFixed(1);
    let downloaded = false;
    const onProgress = (e: ISceneLoaderProgressEvent) => {
        if (e.lengthComputable && e.total > 0) {
            status(`downloading ${mb(e.loaded)} / ${mb(e.total)} MB`);
            downloaded ||= e.loaded >= e.total;
        } else {
            status(`downloading ${mb(e.loaded)} MB`);
        }
    };
    const poll = setInterval(() => {
        const pending = scene.getWaitingItemsCount();
        if (downloaded && pending > 0) {
            status(`loading textures (${pending} left)`);
        }
    }, 200);
    const [result, info] = await Promise.all([ImportMeshAsync(`${opts.base}${def.asset}`, scene, { onProgress }), infoPromise])
        .catch((e: unknown) => {
            const detail = e instanceof Error ? e.message : String(e);
            throw new Error(
                `Could not load ${def.label} (${def.asset}).` +
                    (def.info ? "\nCheck the optional ORCA scene setup in README.md." : "") +
                    `\n\n${detail.slice(0, 300)}`,
            );
        })
        .finally(() => clearInterval(poll));
    const sceneMeshes = result.meshes.filter((m) => m.getTotalVertices() > 0);

    if (L.emissiveIntensity !== 1) {
        for (const m of scene.materials) {
            if (m instanceof PBRMaterial) {
                m.emissiveIntensity = L.emissiveIntensity;
            }
        }
    }

    const sun = new DirectionalLight("sun", v3(L.sun.direction).normalize(), scene);
    sun.intensity = L.sun.intensity;
    sun.diffuse = c3(L.sun.color);

    const fill = new HemisphericLight("fill", new Vector3(0, 1, 0), scene);
    fill.intensity = L.fill.intensity;
    fill.diffuse = c3(L.fill.sky);
    fill.groundColor = c3(L.fill.ground);
    fill.specular = new Color3(0.05, 0.05, 0.05);

    const shadowGenerator = new ShadowGenerator(4096, sun);
    shadowGenerator.usePercentageCloserFiltering = true;
    shadowGenerator.filteringQuality = ShadowGenerator.QUALITY_HIGH;
    shadowGenerator.bias = 0.0008;
    shadowGenerator.normalBias = 0.015;
    if (L.shadow.size > 0) {
        // large scenes: a fixed square frustum around the walk instead of every caster's bounds
        const dir = v3(L.sun.direction).normalize();
        sun.position = v3(L.shadow.center).subtract(dir.scale(L.shadow.depth / 2));
        sun.shadowFrustumSize = L.shadow.size;
        sun.shadowMinZ = 0;
        sun.shadowMaxZ = L.shadow.depth;
        sun.autoUpdateExtends = false;
        sun.autoCalcShadowZBounds = false;
    } else {
        // Fit Sponza's shadow frustum to the casters.
        sun.position = v3(L.shadow.center);
        sun.shadowMinZ = 1;
        sun.shadowMaxZ = L.shadow.depth;
    }
    for (const m of sceneMeshes) {
        shadowGenerator.addShadowCaster(m, false);
        m.receiveShadows = true;
    }
    // Static scenes: render the shadow map once (it is rendered during the
    // first frame's main pass, so the first frame's custom targets see an
    // empty map - capture always starts after warm-up frames).
    const shadowMap = shadowGenerator.getShadowMap();
    if (shadowMap) {
        shadowMap.refreshRate = opts.shadowEveryFrame ? 1 : RenderTargetTexture.REFRESHRATE_RENDER_ONCE;
    }

    // Moving object: rigid motion (does not cast shadows, so the static shadow map stays valid).
    let mover: Mesh | null = null;
    let setMoverTime = (_t: number) => {};
    const mv = def.mover;
    if (mv) {
        const knot = CreateTorusKnot(
            "mover",
            { radius: 0.45 * mv.size, tube: 0.13 * mv.size, radialSegments: 192, tubularSegments: 24, p: 2, q: 3 },
            scene,
        );
        const moverMat = new PBRMaterial("moverMat", scene);
        moverMat.albedoColor = new Color3(0.95, 0.45, 0.12);
        moverMat.metallic = 0.0;
        moverMat.roughness = 0.35;
        knot.material = moverMat;
        knot.receiveShadows = true;
        knot.rotationQuaternion = Quaternion.Identity();
        const [cx, cy, cz] = mv.center;
        setMoverTime = (t: number) => {
            // lap around the centre, tumbling
            const w = mv.speed;
            knot.position.set(cx + mv.radius[0] * Math.cos(w * t), cy + mv.bob * Math.sin(1.7 * t), cz + mv.radius[1] * Math.sin(w * t));
            const spin = opts.moverSpin ? t : 0;
            Quaternion.FromEulerAnglesToRef(0.9 * spin, 1.3 * spin, 0.4 * spin, knot.rotationQuaternion!);
            knot.computeWorldMatrix(true);
        };
        setMoverTime(0);
        mover = knot;
    }
    const setMoverEnabled = (enabled: boolean) => mover?.setEnabled(enabled);

    // Authored lights and the stress-test lights share one clustered container.
    const pointLights: Light[] = [];
    if (L.pointLights && info) {
        for (const l of info.lights) {
            if (!/^pointlight/i.test(l.name)) {
                continue;
            }
            const light = new PointLight(l.name, v3(l.position), scene);
            light.diffuse = c3(L.pointLights.color);
            light.specular = light.diffuse.scale(0.5);
            light.intensity = L.pointLights.intensity;
            light.range = L.pointLights.range;
            light.shadowEnabled = false;
            pointLights.push(light);
        }
    }
    if (opts.randomLights > 0) {
        pointLights.push(...randomLights(scene, def, opts.randomLights));
    }
    let clusteredLights = 0;
    if (pointLights.length > 0) {
        const container = new ClusteredLightContainer("clusteredLights", pointLights, scene);
        container.maxRange = Math.max(3.5, L.pointLights?.range ?? 0);
        clusteredLights = container.lights.length;
    }

    const sky = L.sky;
    return {
        def,
        scene,
        meshes: mover ? [...sceneMeshes, mover] : sceneMeshes,
        mover,
        sun,
        shadowGenerator,
        skyColor: new Color4(sky[0], sky[1], sky[2], 1),
        path: buildPath(def, info),
        setMoverTime,
        setMoverEnabled,
        clusteredLights,
    };
}
