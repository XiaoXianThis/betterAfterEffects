// Straight-line Audio Waveform kernel: O(1) projection onto the Start->End axis
// with adaptive 32-sample coarse vertical-envelope skipping and deferred shading.
struct LineSettings {
    input_rect: vec4<i32>,
    output_rect: vec4<i32>,
    inner: vec4<f32>,
    outer: vec4<f32>,
    // (a.x, a.y, axis.x, axis.y); normal is (axis.y, -axis.x).
    origin_axis: vec4<f32>,
    // (length, step, inv_step, reach)
    geom: vec4<f32>,
    // (radius, softness, soft_w, global_v_min)
    style: vec4<f32>,
    // (global_v_max, pad_u, 0, 0)
    extra: vec4<f32>,
    // (composite, mode, count, store)
    flags: vec4<u32>,
    // (coarse_offset, data_offset, 0, 0) in vec2<f32> elements.
    coarse: vec4<u32>,
}

@group(0) @binding(0) var<uniform> u: LineSettings;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> data: array<vec2<f32>>;
@group(0) @binding(3) var result: texture_storage_2d<WORKING_FORMAT, write>;

@compute @workgroup_size(8, 8)
fn draw_line(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    let count = u.flags.z;
    let reach = u.geom.w;
    let reach2 = reach * reach;
    var min_d2 = reach2;

    if count > 0u {
        let rel = point - u.origin_axis.xy;
        let axis = u.origin_axis.zw;
        let u_coord = dot(rel, axis);
        let v_coord = rel.x * axis.y - rel.y * axis.x;

        if u_coord >= -reach
            && u_coord <= u.geom.x + reach
            && v_coord >= u.style.w - reach
            && v_coord <= u.extra.x + reach
        {
            let mode = u.flags.y;
            let step = u.geom.y;
            let inv_step = u.geom.z;
            let data_off = u.coarse.y;
            let coarse_off = u.coarse.x;

            if mode == 1u {
                // Digital bars: sample i sits at u_i = i * step with vertical span [v_lo, v_hi].
                if u.style.w == u.extra.x {
                    // Constant height (e.g. silence): nearest sample is strictly round(u / step).
                    let near_i = u32(clamp(i32(round(u_coord * inv_step)), 0, i32(count) - 1));
                    let dx = u_coord - f32(near_i) * step;
                    let dy = v_coord - u.style.w;
                    min_d2 = min(min_d2, dx * dx + dy * dy);
                } else {
                    let raw_lo = i32(floor((u_coord - reach) * inv_step)) - 1;
                    let raw_hi = i32(ceil((u_coord + reach) * inv_step)) + 1;
                    let max_i = i32(count) - 1;
                    if raw_lo <= max_i && raw_hi >= 0 {
                        let i_lo = u32(max(raw_lo, 0));
                        let i_hi = u32(min(raw_hi, max_i));
                        let i_center = u32(clamp(
                            i32(round(u_coord * inv_step)),
                            i32(i_lo),
                            i32(i_hi),
                        ));
                        let c_seg = data[data_off + i_center];
                        let c_dx = u_coord - f32(i_center) * step;
                        let c_dy = max(max(c_seg.x - v_coord, v_coord - c_seg.y), 0.0);
                        min_d2 = min(min_d2, c_dx * c_dx + c_dy * c_dy);

                        if min_d2 > 0.0 {
                            let use_coarse = (i_hi - i_lo) > 16u;
                            var right = i_center + 1u;
                            while right <= i_hi {
                                let dx = max(f32(right) * step - u_coord, 0.0);
                                let dx2 = dx * dx;
                                if dx2 >= min_d2 {
                                    break;
                                }
                                if use_coarse && ((right & 31u) == 0u || right == i_center + 1u) {
                                    let b = right >> 5u;
                                    let cb = data[coarse_off + b];
                                    let b_dy = max(max(cb.x - v_coord, v_coord - cb.y), 0.0);
                                    if dx2 + b_dy * b_dy >= min_d2 {
                                        right = (b + 1u) << 5u;
                                        continue;
                                    }
                                }
                                let seg = data[data_off + right];
                                let dy = max(max(seg.x - v_coord, v_coord - seg.y), 0.0);
                                min_d2 = min(min_d2, dx2 + dy * dy);
                                right += 1u;
                            }

                            var left = i_center;
                            while left > i_lo {
                                left -= 1u;
                                let dx = max(u_coord - f32(left) * step, 0.0);
                                let dx2 = dx * dx;
                                if dx2 >= min_d2 {
                                    break;
                                }
                                if use_coarse && ((left & 31u) == 31u || left == i_center - 1u) {
                                    let b = left >> 5u;
                                    let cb = data[coarse_off + b];
                                    let b_dy = max(max(cb.x - v_coord, v_coord - cb.y), 0.0);
                                    if dx2 + b_dy * b_dy >= min_d2 {
                                        left = b << 5u;
                                        continue;
                                    }
                                }
                                let seg = data[data_off + left];
                                let dy = max(max(seg.x - v_coord, v_coord - seg.y), 0.0);
                                min_d2 = min(min_d2, dx2 + dy * dy);
                            }
                        }
                    }
                }
            } else if mode == 2u {
                // Analog lines: connected polyline through data[data_off .. data_off + count].
                let p_uv = vec2<f32>(u_coord, v_coord);
                if count == 1u {
                    let dp = p_uv - data[data_off];
                    min_d2 = min(min_d2, dot(dp, dp));
                } else {
                    let pad = u.extra.y;
                    let raw_lo = i32(floor((u_coord - reach - pad) * inv_step)) - 1;
                    let raw_hi = i32(ceil((u_coord + reach + pad) * inv_step)) + 1;
                    let max_seg = i32(count) - 2;
                    if raw_lo <= max_seg && raw_hi >= 0 {
                        let i_lo = u32(max(raw_lo, 0));
                        let i_hi = u32(min(raw_hi, max_seg));
                        let use_coarse = (i_hi - i_lo) > 16u;
                        var i = i_lo;
                        while i <= i_hi {
                            if use_coarse && ((i & 31u) == 0u || i == i_lo) {
                                let b = i >> 5u;
                                let cb = data[coarse_off + b];
                                let b_dy = max(max(cb.x - v_coord, v_coord - cb.y), 0.0);
                                if b_dy * b_dy >= min_d2 {
                                    i = (b + 1u) << 5u;
                                    continue;
                                }
                            }
                            let p0 = data[data_off + i];
                            let p1 = data[data_off + i + 1u];
                            let ab = p1 - p0;
                            let ap = p_uv - p0;
                            let along = clamp(dot(ap, ab) / max(dot(ab, ab), 0.000001), 0.0, 1.0);
                            let diff = ap - ab * along;
                            min_d2 = min(min_d2, dot(diff, diff));
                            i += 1u;
                        }
                    }
                }
            } else {
                // Analog dots: points data[data_off .. data_off + count].
                let p_uv = vec2<f32>(u_coord, v_coord);
                let pad = u.extra.y;
                let raw_lo = i32(floor((u_coord - reach - pad) * inv_step)) - 1;
                let raw_hi = i32(ceil((u_coord + reach + pad) * inv_step)) + 1;
                let max_i = i32(count) - 1;
                if raw_lo <= max_i && raw_hi >= 0 {
                    let i_lo = u32(max(raw_lo, 0));
                    let i_hi = u32(min(raw_hi, max_i));
                    let use_coarse = (i_hi - i_lo) > 16u;
                    var i = i_lo;
                    while i <= i_hi {
                        if use_coarse && ((i & 31u) == 0u || i == i_lo) {
                            let b = i >> 5u;
                            let cb = data[coarse_off + b];
                            let b_dy = max(max(cb.x - v_coord, v_coord - cb.y), 0.0);
                            if b_dy * b_dy >= min_d2 {
                                i = (b + 1u) << 5u;
                                continue;
                            }
                        }
                        let dp = p_uv - data[data_off + i];
                        min_d2 = min(min_d2, dot(dp, dp));
                        i += 1u;
                    }
                }
            }
        }
    }

    var alpha = 0.0;
    var ink = vec3<f32>(0.0);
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
    textureStore(
        result,
        vec2<i32>(gid.xy),
        fx_stored(vec4<f32>(ink, alpha) + base * (1.0 - alpha), u.flags.w),
    );
}
