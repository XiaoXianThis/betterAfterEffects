// 32x32 tile-binned kernel for Mask Path Audio Waveform and Audio Spectrum.
// Every thread in an 8x8 workgroup reads the same tile bin (uniform control flow).
struct TiledSettings {
    input_rect: vec4<i32>,
    output_rect: vec4<i32>,
    inner: vec4<f32>,
    outer: vec4<f32>,
    // (radius, softness, soft_w, reach)
    style: vec4<f32>,
    // (composite, blend, tile_cols, store)
    flags: vec4<u32>,
    // (uniform_stroke, seg_offset, bin_offset, 0)
    extra: vec4<u32>,
}

struct Segment {
    endpoints: vec4<f32>,
    // (phase, from_hw, 0, 0)
    extra: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: TiledSettings;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> segments: array<Segment>;
@group(0) @binding(3) var<storage, read> bins: array<u32>;
@group(0) @binding(4) var result: texture_storage_2d<WORKING_FORMAT, write>;

// AE turns the hue in HSV, keeping saturation and value.
fn hue(rgb: vec3<f32>, turns: f32) -> vec3<f32> {
    let v = max(rgb.r, max(rgb.g, rgb.b));
    let c = v - min(rgb.r, min(rgb.g, rgb.b));
    if turns == 0.0 || c <= 0.0 {
        return rgb;
    }
    var h: f32;
    if v == rgb.r {
        h = (rgb.g - rgb.b) / c;
    } else if v == rgb.g {
        h = 2.0 + (rgb.b - rgb.r) / c;
    } else {
        h = 4.0 + (rgb.r - rgb.g) / c;
    }
    h = fract(h / 6.0 + turns) * 6.0;
    let k = (vec3<f32>(5.0, 3.0, 1.0) + h) % 6.0;
    return v - c * clamp(min(k, 4.0 - k), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn coverage(d: f32, hw: f32) -> f32 {
    let w = max(1.0, u.style.y * 2.0 * hw + 1.0 - u.style.y);
    return clamp((min(d + 0.5 * w, hw) - max(d - 0.5 * w, -hw)) / w, 0.0, 1.0);
}

fn stroke_color(d: f32, hw: f32, turns: f32) -> vec3<f32> {
    let f = 0.5 + (min(d, hw) - 0.5 * hw) / max(hw, 2.0);
    return mix(hue(u.inner.rgb, turns), hue(u.outer.rgb, turns), f);
}

@compute @workgroup_size(8, 8)
fn draw_tiled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local = vec2<i32>(gid.xy);
    if any(local >= u.output_rect.zw - u.output_rect.xy) {
        return;
    }
    let pixel = local + u.output_rect.xy;
    let point = vec2<f32>(pixel) + 0.5;
    var base = vec4<f32>(0.0);
    if u.flags.x != 0u
        && all(pixel >= u.input_rect.xy)
        && all(pixel < u.input_rect.zw)
    {
        base = textureLoad(source, pixel - u.input_rect.xy, 0);
    }

    let seg_off = u.extra.y;
    let bin_off = u.extra.z;
    let tile = gid.xy >> vec2<u32>(5u, 5u);
    let bin = bin_off + (tile.y * u.flags.z + tile.x) * 2u;
    let offset = bin_off + bins[bin];
    let count = bins[bin + 1u];

    var ink = vec3<f32>(0.0);
    var alpha = 0.0;

    if count > 0u {
        if u.extra.x != 0u {
            // Constant half-width and zero hue rotation (all Audio Waveforms on paths):
            // maximum coverage + nearest tie-break is identical to minimum squared distance.
            let reach2 = u.style.w * u.style.w;
            var min_d2 = reach2;
            for (var k = 0u; k < count; k++) {
                let seg = segments[seg_off + bins[offset + k]].endpoints;
                let ab = seg.zw - seg.xy;
                let ap = point - seg.xy;
                let along = clamp(dot(ap, ab) / max(dot(ab, ab), 0.000001), 0.0, 1.0);
                let diff = ap - ab * along;
                min_d2 = min(min_d2, dot(diff, diff));
            }
            if min_d2 < reach2 {
                let d = sqrt(min_d2);
                let hw = u.style.x;
                let w = u.style.z;
                alpha = clamp((min(d + 0.5 * w, hw) - max(d - 0.5 * w, -hw)) / w, 0.0, 1.0);
                if alpha > 0.0 {
                    let f = 0.5 + (min(d, hw) - 0.5 * hw) / max(hw, 2.0);
                    ink = mix(u.inner.rgb, u.outer.rgb, f) * alpha;
                }
            }
        } else {
            var best = 0.0;
            var nearest = 0.0;
            for (var k = 0u; k < count; k++) {
                let s = segments[seg_off + bins[offset + k]];
                let ab = s.endpoints.zw - s.endpoints.xy;
                let ap = point - s.endpoints.xy;
                let along = clamp(dot(ap, ab) / max(dot(ab, ab), 0.000001), 0.0, 1.0);
                let d = length(ap - ab * along);
                let hw = mix(s.extra.y, u.style.x, along);
                let c = coverage(d, hw);
                if c <= 0.0 {
                    continue;
                }
                if u.flags.y != 0u {
                    let a = c * (1.0 - alpha);
                    ink += stroke_color(d, hw, s.extra.x) * a;
                    alpha += a;
                    if alpha >= 0.9999 {
                        break;
                    }
                } else if c > best + 0.001 || (c > best - 0.001 && d < nearest) {
                    best = max(best, c);
                    nearest = d;
                    ink = stroke_color(d, hw, s.extra.x);
                }
            }
            if u.flags.y == 0u {
                ink *= best;
                alpha = best;
            }
        }
    }

    textureStore(
        result,
        vec2<i32>(gid.xy),
        fx_stored(vec4<f32>(ink, alpha) + base * (1.0 - alpha), u.flags.w),
    );
}
