// WebFGSR - cross-fade baseline for frame interpolation (not part of
// Mob-FGSR): blendOut = mix(colorA, colorB, t), no motion compensation.
// With colorA = t0 and colorB = t1 at t = 0.5 this is the naive "average the
// two rendered frames" interpolator the FG output is compared against.

struct BlendParams {
    // x: t (0 = colorA, 1 = colorB)   yzw: unused
    t : vec4f,
};

@group(0) @binding(0) var<uniform> params : BlendParams;
@group(0) @binding(1) var colorA : texture_2d<f32>;
@group(0) @binding(2) var colorB : texture_2d<f32>;
@group(0) @binding(3) var blendOut : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
    let size = textureDimensions(blendOut);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let p = vec2i(id.xy);
    // inputs are expected at the output size; clamp so a mismatch cannot read out of range
    let a = textureLoad(colorA, min(p, vec2i(textureDimensions(colorA)) - vec2i(1)), 0).rgb;
    let b = textureLoad(colorB, min(p, vec2i(textureDimensions(colorB)) - vec2i(1)), 0).rgb;
    textureStore(blendOut, p, vec4f(mix(a, b, params.t.x), 1.0));
}
