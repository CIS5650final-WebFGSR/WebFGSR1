// WebFGSR - debug visualisations of SR inputs/outputs, written to a
// presentation-size rgba16float texture (nearest upscale from the source).
//
// mode 0: motion vectors   (src.rg, uv units)  -> hue = direction, saturation = magnitude
// mode 1: depth            (src.b, normalised linear depth) -> grey ramp
// mode 2: SR blend weight  (src.a of the SR output) -> heat ramp
// mode 3: copy             (src.rgb), e.g. the jittered low-res input
// mode 4: raw G-buffer for validation: rg = 0.5 + 25 * motion (uv), b = 2 * depth
// mode 5: FG fusion cases  (src.a = code / 15 of the frame-generation output,
//         CASE_* in src/fg/shaders/fgCommon.wgsl) -> case colour modulated by
//         the image: 0 similar (grey), 1 mix (green), 2 occlusion -> t1
//         (orange), 3 occlusion -> t0 (red), 4 t0 off-screen (blue),
//         5 t1 off-screen (cyan); +8 hole (linear fallback) = 60% magenta

struct VizParams {
    // x: mode   y: motion-vector scale (pixels of src that saturate)   z: depth range   w: unused
    modeAndScale : vec4f,
};

@group(0) @binding(0) var<uniform> params : VizParams;
@group(0) @binding(1) var src : texture_2d<f32>;
@group(0) @binding(2) var dst : texture_storage_2d<rgba16float, write>;

fn heat(t : f32) -> vec3f {
    let x = clamp(t, 0.0, 1.0);
    return clamp(vec3f(1.5 - abs(4.0 * x - 3.0), 1.5 - abs(4.0 * x - 2.0), 1.5 - abs(4.0 * x - 1.0)), vec3f(0.0), vec3f(1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
    let dsize = textureDimensions(dst);
    if (id.x >= dsize.x || id.y >= dsize.y) {
        return;
    }
    let ssize = textureDimensions(src);
    let sp = min(vec2i((vec2f(id.xy) + vec2f(0.5)) * vec2f(ssize) / vec2f(dsize)), vec2i(ssize) - vec2i(1));
    let v = textureLoad(src, sp, 0);
    let mode = i32(params.modeAndScale.x + 0.5);

    var c = v.rgb;
    if (mode == 0) {
        // direction -> hue, magnitude (saturating at modeAndScale.y source pixels) -> saturation
        let mvPix = v.xy * vec2f(ssize);
        let mag = clamp(length(mvPix) / max(params.modeAndScale.y, 1e-6), 0.0, 1.0);
        let angle = atan2(mvPix.y, mvPix.x);
        let hue = vec3f(angle, angle + 2.0943951, angle + 4.1887902);
        let wheel = 0.5 + 0.5 * cos(hue);
        c = mix(vec3f(0.92), wheel, mag);
    } else if (mode == 1) {
        let d = clamp(v.z / max(params.modeAndScale.z, 1e-6), 0.0, 1.0);
        c = vec3f(pow(1.0 - d, 2.0));
    } else if (mode == 2) {
        // weight of the current frame: ~0.05..0.25 when history is kept, 1 when rejected
        c = heat(v.a);
    } else if (mode == 4) {
        c = vec3f(0.5 + 25.0 * v.x, 0.5 + 25.0 * v.y, 2.0 * v.z);
    } else if (mode == 5) {
        let code = i32(round(v.a * 15.0));
        let caseCode = code & 7;
        var palette = array<vec3f, 6>(
            vec3f(0.55, 0.55, 0.55), // 0 both valid, colours similar -> nearest endpoint
            vec3f(0.1, 0.8, 0.15),   // 1 both valid, colours differ -> mix
            vec3f(1.0, 0.55, 0.0),   // 2 occlusion -> t1
            vec3f(0.95, 0.1, 0.1),   // 3 occlusion -> t0
            vec3f(0.15, 0.35, 1.0),  // 4 t0 off-screen -> t1
            vec3f(0.0, 0.85, 0.9));  // 5 t1 off-screen -> t0
        var base = vec3f(1.0); // codes 6, 7 do not occur
        if (caseCode <= 5) {
            base = palette[caseCode];
        }
        if (code >= 8) {
            base = mix(base, vec3f(1.0, 0.0, 1.0), 0.6);
        }
        // Rec. 709 luma of the generated colour, so the image stays readable
        let luma = clamp(dot(v.rgb, vec3f(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        c = base * (0.35 + 0.65 * luma);
    }
    textureStore(dst, vec2i(id.xy), vec4f(c, 1.0));
}
