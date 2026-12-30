//! Geometry, tight bounds, straight-line 1D tables, 32x32 tile binning, and
//! stackless BVH fallback for Audio Spectrum and Audio Waveform.

use crate::{effects::image_grid, params::Params};
use bae_model::{BezierPath, Value};
use bae_render::IRect;

pub(super) const TILE_SIZE: u32 = 32;
/// Maximum total tile-bin index entries before falling back to the stackless BVH.
const MAX_BIN_ENTRIES: usize = 1_048_576;

type Point = [f32; 2];

#[inline]
fn plus(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn mul(a: Point, s: f32) -> Point {
    [a[0] * s, a[1] * s]
}

#[inline]
fn length(a: Point) -> f32 {
    a[0].hypot(a[1])
}

#[inline]
fn unit(p: Point) -> Point {
    mul(p, length(p).max(1e-8).recip())
}

#[inline]
fn lerp(a: Point, b: Point, t: f32) -> Point {
    plus(a, mul(minus(b, a), t))
}

#[inline]
fn wave_y(height: f32, v: f64) -> f32 {
    (-0.5 * height * v as f32).trunc()
}

fn render_point(p: Params<'_>, id: u32, layer: IRect, scale: f32) -> Point {
    let origin = [f64::from(layer.x0), f64::from(layer.y0)];
    p.def
        .param(id)
        .and_then(|d| p.render_point(d, origin, layer.size().map(f64::from)))
        .map_or([0.0; 2], |v| v.map(|c| c as f32 + 0.5 * scale))
}

fn flatten(mask: &BezierPath, scale: f32) -> Vec<Point> {
    if !mask.is_consistent() || mask.vertices.len() < 2 {
        return Vec::new();
    }
    // Like the points, AE puts a mask's vertices on pixel centres.
    let pt = |v: [f64; 2]| v.map(|c| (c as f32 + 0.5) * scale);
    let tangent = |v: [f64; 2]| v.map(|c| c as f32 * scale);
    let mut path = vec![pt(mask.vertices[0])];
    let n = mask.vertices.len();
    for i in 0..if mask.closed { n } else { n - 1 } {
        let j = (i + 1) % n;
        let a = pt(mask.vertices[i]);
        let d = pt(mask.vertices[j]);
        let b = plus(a, tangent(mask.out_tangents[i]));
        let c = plus(d, tangent(mask.in_tangents[j]));
        let steps = if a == b && c == d {
            1
        } else {
            ((length(minus(b, a)) + length(minus(c, b)) + length(minus(d, c))) / 4.0)
                .ceil()
                .clamp(4.0, 128.0) as usize
        };
        for k in 1..=steps {
            let t = k as f32 / steps as f32;
            let x = lerp(a, b, t);
            let y = lerp(b, c, t);
            let z = lerp(c, d, t);
            path.push(lerp(lerp(x, y, t), lerp(y, z, t), t));
        }
    }
    path
}

fn aabb_to_rect(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> IRect {
    if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite())
        || min_x > max_x
        || min_y > max_y
    {
        return IRect::EMPTY;
    }
    IRect::new(
        (min_x - 0.5).floor() as i32,
        (min_y - 0.5).floor() as i32,
        (max_x + 0.5).ceil() as i32,
        (max_y + 0.5).ceil() as i32,
    )
}

/// Tight render-grid bounding box of every pixel that can receive non-zero coverage.
pub(super) fn bounds(p: Params<'_>, spectrum: bool, radius: f32, reach: f32) -> IRect {
    if radius <= 0.0 || !reach.is_finite() {
        return IRect::EMPTY;
    }
    let scale = p.p.scale as f32;
    let layer = image_grid::layer_rect(p.p);
    let a = render_point(p, 2, layer, scale);
    let b = render_point(p, 3, layer, scale);
    let height = p.f(if spectrum { 9 } else { 6 }) as f32 * scale;

    let (v_min, v_max, max_abs_disp) = match p.value(bae_render::effect::AUDIO_VISUAL_VALUES) {
        // (Of a layer that is played backwards: AE 26.2.1 draws nothing.)
        Some(Value::FloatList(values)) if values.is_empty() => return IRect::EMPTY,
        Some(Value::FloatList(values)) => {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in values {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if spectrum {
                let disp = (lo.abs().max(hi.abs()) as f32) * height.abs();
                (-disp, disp, disp)
            } else {
                let y0 = wave_y(height, lo);
                let y1 = wave_y(height, hi);
                let vmin = y0.min(y1);
                let vmax = y0.max(y1);
                (vmin, vmax, vmin.abs().max(vmax.abs()))
            }
        }
        _ => (0.0, 0.0, 0.0),
    };

    let polar = spectrum && p.b(5);
    if polar {
        let center = match p.value(bae_render::effect::AUDIO_VISUAL_PATH) {
            Some(Value::Bezier(mask)) if mask.is_consistent() && mask.vertices.len() >= 2 => {
                mask.vertices[0].map(|c| (c as f32 + 0.5) * scale)
            }
            _ => a,
        };
        let r = max_abs_disp + reach;
        return aabb_to_rect(center[0] - r, center[1] - r, center[0] + r, center[1] + r);
    }

    if let Some(Value::Bezier(mask)) = p.value(bae_render::effect::AUDIO_VISUAL_PATH) {
        let path = flatten(mask, scale);
        if path.len() > 1 {
            let mut total = 0.0f32;
            let mut min_x = path[0][0];
            let mut max_x = path[0][0];
            let mut min_y = path[0][1];
            let mut max_y = path[0][1];
            for pair in path.windows(2) {
                total += length(minus(pair[1], pair[0]));
                min_x = min_x.min(pair[1][0]);
                max_x = max_x.max(pair[1][0]);
                min_y = min_y.min(pair[1][1]);
                max_y = max_y.max(pair[1][1]);
            }
            if total > 0.0 {
                let pad = max_abs_disp + reach;
                return aabb_to_rect(min_x - pad, min_y - pad, max_x + pad, max_y + pad);
            }
        }
    }

    let axis = unit(minus(b, a));
    let n = [axis[1], -axis[0]];
    let (d_lo, d_hi) = if spectrum {
        let side = p.popup(21);
        match side {
            1 => (0.0f32.min(v_min), 0.0f32.max(v_max)),
            2 => (0.0f32.min(-v_max), 0.0f32.max(-v_min)),
            _ => (-max_abs_disp, max_abs_disp),
        }
    } else {
        (v_min, v_max)
    };
    let corners = [
        plus(a, mul(n, d_lo)),
        plus(a, mul(n, d_hi)),
        plus(b, mul(n, d_lo)),
        plus(b, mul(n, d_hi)),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for c in corners {
        min_x = min_x.min(c[0]);
        min_y = min_y.min(c[1]);
        max_x = max_x.max(c[0]);
        max_y = max_y.max(c[1]);
    }
    aabb_to_rect(min_x - reach, min_y - reach, max_x + reach, max_y + reach)
}

/// Whether all audio sample pairs are equal (`min == max`), so Analog frame parity
/// produces no visual change.
pub(super) fn values_parity_invariant(p: Params<'_>) -> bool {
    match p.value(bae_render::effect::AUDIO_VISUAL_VALUES) {
        Some(Value::FloatList(values)) if !values.is_empty() => values
            .as_chunks::<2>()
            .0
            .iter()
            .all(|pair| pair[0] == pair[1]),
        _ => true,
    }
}

/// Frame parity (`0` or `1`) used by Analog waveform modes.
pub(super) fn frame_parity(p: &bae_render::EffectParams<'_>) -> u64 {
    p.frame_rate.time_to_frame(p.comp_time).rem_euclid(2) as u64
}

/// Compact 1D representation of a straight-line Audio Waveform (no Mask Path).
pub(super) struct StraightLine {
    pub origin: Point,
    pub axis: Point,
    pub length: f32,
    pub step: f32,
    pub inv_step: f32,
    pub mode: u32,
    pub count: u32,
    pub global_v_min: f32,
    pub global_v_max: f32,
    pub pad_u: f32,
    pub coarse_offset: u32,
    /// `data[0..count]` holds per-sample `(v_lo, v_hi)` for Digital or `(u_i, y_i)`
    /// for Analog; `data[coarse_offset..]` holds 32-sample `[v_min, v_max]` blocks.
    pub data: Vec<[f32; 2]>,
}

/// Builds the straight-line 1D fast-path table for Audio Waveform when there is no
/// active Mask Path and `Start Point != End Point`.
pub(super) fn straight_line(p: Params<'_>) -> Option<StraightLine> {
    let scale = p.p.scale as f32;
    if let Some(Value::Bezier(mask)) = p.value(bae_render::effect::AUDIO_VISUAL_PATH) {
        let path = flatten(mask, scale);
        if path.len() > 1 {
            let total: f32 = path.windows(2).map(|w| length(minus(w[1], w[0]))).sum();
            if total > 0.0 {
                return None;
            }
        }
    }
    let layer = image_grid::layer_rect(p.p);
    let a = render_point(p, 2, layer, scale);
    let b = render_point(p, 3, layer, scale);
    let delta = minus(b, a);
    let len = length(delta);
    if len <= 1e-6 || !len.is_finite() {
        return None;
    }
    let axis = mul(delta, len.recip());

    let values = match p.value(bae_render::effect::AUDIO_VISUAL_VALUES) {
        // (Of a layer that is played backwards: AE 26.2.1 draws nothing.)
        Some(Value::FloatList(v)) if v.is_empty() => return None,
        Some(Value::FloatList(v)) => Some(v.as_slice()),
        _ => None,
    };
    let count = match values {
        Some(v) => v.len() / 2,
        None => p.f(5).round().clamp(1.0, 44100.0) as usize,
    };
    if count == 0 {
        return Some(StraightLine {
            origin: a,
            axis,
            length: len,
            step: len,
            inv_step: len.recip(),
            mode: 1,
            count: 0,
            global_v_min: 0.0,
            global_v_max: 0.0,
            pad_u: 0.0,
            coarse_offset: 0,
            data: Vec::new(),
        });
    }

    let spans = count.saturating_sub(1).max(1) as f32;
    let step = len / spans;
    let inv_step = spans / len;
    let height = p.f(6) as f32 * scale;
    let mode = match p.popup(15) {
        1 => 1u32,
        2 => 2u32,
        _ => 3u32,
    };
    let seed = p.f(11) as u32;
    let pad_u = if seed > 0 && mode != 1 {
        0.5 * step
    } else {
        0.0
    };

    if mode == 1 {
        // Digital mode: check if silence (all 0) first to avoid uploading thousands of zeros.
        let Some(vals) = values else {
            return Some(StraightLine {
                origin: a,
                axis,
                length: len,
                step,
                inv_step,
                mode,
                count: count as u32,
                global_v_min: 0.0,
                global_v_max: 0.0,
                pad_u: 0.0,
                coarse_offset: 0,
                data: vec![[0.0, 0.0]],
            });
        };
        let coarse_count = count.div_ceil(32);
        let mut data = Vec::with_capacity(count + coarse_count);
        let mut coarse = Vec::with_capacity(coarse_count);
        let mut global_min = f32::INFINITY;
        let mut global_max = f32::NEG_INFINITY;
        let half_neg_h = -0.5 * height;
        let mut b_min = f32::INFINITY;
        let mut b_max = f32::NEG_INFINITY;
        let mut in_blk = 0usize;
        for pair in vals.as_chunks::<2>().0.iter().take(count) {
            let y0 = (half_neg_h * pair[0] as f32).trunc();
            let y1 = (half_neg_h * pair[1] as f32).trunc();
            let (lo, hi) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
            global_min = global_min.min(lo);
            global_max = global_max.max(hi);
            b_min = b_min.min(lo);
            b_max = b_max.max(hi);
            data.push([lo, hi]);
            in_blk += 1;
            if in_blk == 32 {
                coarse.push([b_min, b_max]);
                b_min = f32::INFINITY;
                b_max = f32::NEG_INFINITY;
                in_blk = 0;
            }
        }
        if in_blk > 0 {
            coarse.push([b_min, b_max]);
        }
        if global_min == global_max {
            // Constant height (e.g. silence): shader resolves nearest sample in O(1) without reading `data`.
            return Some(StraightLine {
                origin: a,
                axis,
                length: len,
                step,
                inv_step,
                mode,
                count: count as u32,
                global_v_min: global_min,
                global_v_max: global_max,
                pad_u: 0.0,
                coarse_offset: 0,
                data: vec![[global_min, global_max]],
            });
        }
        let coarse_offset = count as u32;
        data.extend_from_slice(&coarse);
        return Some(StraightLine {
            origin: a,
            axis,
            length: len,
            step,
            inv_step,
            mode,
            count: count as u32,
            global_v_min: global_min,
            global_v_max: global_max,
            pad_u: 0.0,
            coarse_offset,
            data,
        });
    }

    // Analog lines (mode 2) or Analog dots (mode 3).
    let frame = p.p.frame_rate.time_to_frame(p.p.comp_time);
    let coarse_count = if mode == 2 && count >= 2 {
        (count - 1).div_ceil(32)
    } else {
        count.div_ceil(32)
    };
    let mut data = Vec::with_capacity(count + coarse_count);
    let mut global_min = f32::INFINITY;
    let mut global_max = f32::NEG_INFINITY;
    for i in 0..count {
        let t = i as f32 / spans;
        let jitter = if seed > 0 {
            let hash = (i as u32 ^ seed).wrapping_mul(2_654_435_761);
            (hash as f32 / u32::MAX as f32 - 0.5) / count as f32
        } else {
            0.0
        };
        let u_i = (t + jitter).clamp(0.0, 1.0) * len;
        let y_i = match values {
            Some(vals) => {
                let raw = if ((count - 1 - i) as i64 + frame).rem_euclid(2) == 0 {
                    vals[2 * i + 1]
                } else {
                    vals[2 * i]
                };
                wave_y(height, raw)
            }
            None => 0.0,
        };
        global_min = global_min.min(y_i);
        global_max = global_max.max(y_i);
        data.push([u_i, y_i]);
    }
    let coarse_offset = count as u32;
    for b_idx in 0..coarse_count {
        let start = b_idx * 32;
        // Mode 2 segments connect vertex i to i+1, so block b spans vertices start..=end_seg.
        let end = if mode == 2 && count >= 2 {
            (start + 33).min(count)
        } else {
            (start + 32).min(count)
        };
        let mut b_min = f32::INFINITY;
        let mut b_max = f32::NEG_INFINITY;
        for &[_, y] in &data[start..end] {
            b_min = b_min.min(y);
            b_max = b_max.max(y);
        }
        data.push([b_min, b_max]);
    }
    Some(StraightLine {
        origin: a,
        axis,
        length: len,
        step,
        inv_step,
        mode,
        count: count as u32,
        global_v_min: global_min,
        global_v_max: global_max,
        pad_u,
        coarse_offset,
        data,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Line {
    pub a: Point,
    pub b: Point,
    pub phase: f32,
    /// The stroke's half width at `a`; it is the full radius at `b`.
    pub from: f32,
}

/// Builds all stroke segments for general rendering (Mask Path Waveform, Audio Spectrum,
/// or degenerate `Start == End` Waveform).
pub(super) fn lines(p: Params<'_>, spectrum: bool, radius: f32) -> Vec<Line> {
    let silence;
    let values = match p.value(bae_render::effect::AUDIO_VISUAL_VALUES) {
        // (Of a layer that is played backwards: AE 26.2.1 draws nothing.)
        Some(Value::FloatList(values)) if values.is_empty() => return Vec::new(),
        Some(Value::FloatList(values)) => values.as_slice(),
        _ => {
            let count = if spectrum {
                p.f(8).round().clamp(1.0, 4096.0)
            } else {
                2.0 * p.f(5).round().clamp(1.0, 44100.0)
            };
            silence = vec![0.0; count as usize];
            &silence
        }
    };
    let scale = p.p.scale as f32;
    let layer = image_grid::layer_rect(p.p);
    let a = render_point(p, 2, layer, scale);
    let b = render_point(p, 3, layer, scale);
    let polar = spectrum && p.b(5);
    let (path, closed) = match p.value(bae_render::effect::AUDIO_VISUAL_PATH) {
        Some(Value::Bezier(mask)) => (flatten(mask, scale), mask.closed),
        _ => (Vec::new(), false),
    };
    let mut distances = Vec::with_capacity(path.len().max(1));
    let mut seg_normals = Vec::with_capacity(path.len().saturating_sub(1));
    distances.push(0.0f32);
    for pair in path.windows(2) {
        let d = minus(pair[1], pair[0]);
        let seg_len = length(d);
        distances.push(distances.last().copied().unwrap() + seg_len);
        let ax = mul(d, seg_len.max(1e-8).recip());
        seg_normals.push([ax[1], -ax[0]]);
    }
    let total = *distances.last().unwrap();
    let use_path = !polar && path.len() > 1 && total > 0.0;
    let straight_axis = unit(minus(b, a));
    let straight_normal = [straight_axis[1], -straight_axis[0]];
    let polar_center = path.first().copied().unwrap_or(a);

    let height = p.f(if spectrum { 9 } else { 6 }) as f32 * scale;
    let mode = p.popup(if spectrum { 20 } else { 15 });
    let side = match (spectrum, polar) {
        (true, true) => 3,
        (true, false) => p.popup(21),
        (false, _) => 1,
    };
    let count = if spectrum {
        values.len()
    } else {
        values.len() / 2
    };

    // Hue parameters only exist on Audio Spectrum; skip scanning `values` for Waveform.
    let (sym_hue, first_hue, turns) = if spectrum {
        let sym = p.b(19);
        let along = |i: usize| {
            if sym {
                2.0 * i.min(count + 1 - i) as f32 / count as f32
            } else {
                i as f32 / count as f32
            }
        };
        let first = if p.b(18) {
            let loudest = values
                .iter()
                .enumerate()
                .fold(0, |best, (i, v)| if *v > values[best] { i } else { best });
            along(loudest)
        } else {
            0.0
        };
        (sym, first, p.f(17) as f32 / 360.0)
    } else {
        (false, 0.0, 0.0)
    };

    let seed = if spectrum { 0 } else { p.f(11) as u32 };
    let frame = if !spectrum && mode != 1 {
        p.p.frame_rate.time_to_frame(p.p.comp_time)
    } else {
        0
    };
    let spans = if closed && path.len() > 1 && !polar {
        count
    } else {
        count.saturating_sub(1).max(1)
    } as f32;

    let monotonic = seed == 0 || mode == 1;
    let mut cursor = 0usize;
    let mut out_lines = Vec::with_capacity(if mode == 2 { 0 } else { count * 2 });
    let mut chain = Vec::with_capacity(if mode == 2 { count } else { 0 });
    let mut back = Vec::new();

    for i in 0..count {
        let t_raw = i as f32 / spans;
        let jitter = if seed > 0 && mode != 1 {
            let hash = (i as u32 ^ seed).wrapping_mul(2_654_435_761);
            (hash as f32 / u32::MAX as f32 - 0.5) / count as f32
        } else {
            0.0
        };
        let t = (t_raw + jitter).clamp(0.0, 1.0);
        let (pos, n) = if polar {
            let angle = t * std::f32::consts::PI;
            (polar_center, [-angle.cos(), -angle.sin()])
        } else if use_path {
            let s = t * total;
            let seg = if monotonic {
                while cursor + 1 < path.len() - 1 && distances[cursor + 1] <= s {
                    cursor += 1;
                }
                cursor
            } else {
                distances
                    .partition_point(|&x| x <= s)
                    .saturating_sub(1)
                    .min(path.len() - 2)
            };
            let pos = lerp(
                path[seg],
                path[seg + 1],
                (s - distances[seg]) / (distances[seg + 1] - distances[seg]).max(1e-8),
            );
            (pos, seg_normals[seg])
        } else {
            (lerp(a, b, t), straight_normal)
        };

        let m = if spectrum {
            height * values[i] as f32
        } else if mode == 1 {
            0.0
        } else if ((count - 1 - i) as i64 + frame).rem_euclid(2) == 0 {
            wave_y(height, values[2 * i + 1])
        } else {
            wave_y(height, values[2 * i])
        };

        let phase = if spectrum && turns != 0.0 {
            let al = if sym_hue {
                2.0 * i.min(count + 1 - i) as f32 / count as f32
            } else {
                i as f32 / count as f32
            };
            (al - first_hue) * turns
        } else {
            0.0
        };

        let up = plus(pos, mul(n, m));
        let down = if polar {
            plus(pos, [n[0] * m, -n[1] * m])
        } else {
            plus(pos, mul(n, -m))
        };
        let line = |a, b| Line {
            a,
            b,
            phase,
            from: radius,
        };
        match mode {
            1 if !spectrum => out_lines.push(line(
                plus(pos, mul(n, wave_y(height, values[2 * i]))),
                plus(pos, mul(n, wave_y(height, values[2 * i + 1]))),
            )),
            1 if polar => {
                for tip in [up, down] {
                    out_lines.push(Line {
                        from: 0.25 * scale,
                        ..line(pos, tip)
                    });
                }
            }
            1 => out_lines.push(match side {
                1 => line(pos, up),
                2 => line(pos, down),
                _ => line(down, up),
            }),
            2 => {
                chain.push(match side {
                    1 => line(up, up),
                    2 => line(down, down),
                    _ if polar => {
                        back.push(line(down, down));
                        line(up, up)
                    }
                    _ if i % 2 == 0 => line(up, up),
                    _ => line(down, down),
                });
            }
            _ => {
                if side != 2 {
                    out_lines.push(line(up, up));
                }
                if side != 1 {
                    out_lines.push(line(down, down));
                }
            }
        }
    }
    if polar && !chain.is_empty() {
        let first = chain[0];
        chain.extend(back.into_iter().rev());
        chain.push(first);
    }
    if let [single] = chain[..] {
        out_lines.push(single);
    }
    if chain.len() >= 2 {
        out_lines.reserve(chain.len() - 1);
        for pair in chain.windows(2) {
            out_lines.push(Line {
                a: pair[0].a,
                b: pair[1].a,
                ..pair[1]
            });
        }
    }
    out_lines
}

/// 32x32 CSR tile-binned geometry for `tiled.wgsl`.
pub(super) struct TiledGeometry {
    pub tile_cols: u32,
    pub segments: Vec<[f32; 8]>,
    pub bins: Vec<u32>,
    /// True when all strokes share constant half-width `radius` and zero hue turn.
    pub uniform_stroke: bool,
}

/// Bins `lines` into 32x32 tiles covering `out` with a 2-pass flat CSR layout
/// (no per-tile heap allocations). Returns `None` if entries exceed `MAX_BIN_ENTRIES`.
pub(super) fn tile_bins(
    lines: &[Line],
    out: IRect,
    radius: f32,
    reach: f32,
    blend: bool,
) -> Option<TiledGeometry> {
    let tile_cols = out.width().div_ceil(TILE_SIZE).max(1);
    let tile_rows = out.height().div_ceil(TILE_SIZE).max(1);
    let tile_count = (tile_cols as usize).checked_mul(tile_rows as usize)?;
    let ox = out.x0 as f32;
    let oy = out.y0 as f32;
    let tile_f = TILE_SIZE as f32;
    let inv_tile = 1.0 / tile_f;
    // Distance from a 32x32 tile center to its farthest pixel center is sqrt(2) * 15.5 < 16*sqrt(2).
    let tile_reach = reach + 0.5 * tile_f * std::f32::consts::SQRT_2 + 0.5;
    let tile_reach2 = tile_reach * tile_reach;

    let mut segments: Vec<[f32; 8]> = Vec::with_capacity(lines.len());
    let mut counts = vec![0u32; tile_count];
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(lines.len() * 4);
    let mut uniform_stroke = !blend;

    for line in lines {
        let min_x = line.a[0].min(line.b[0]) - reach;
        let min_y = line.a[1].min(line.b[1]) - reach;
        let max_x = line.a[0].max(line.b[0]) + reach;
        let max_y = line.a[1].max(line.b[1]) + reach;
        if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
            continue;
        }
        let tx0 = ((min_x - ox) * inv_tile).floor() as i32;
        let ty0 = ((min_y - oy) * inv_tile).floor() as i32;
        let tx1 = ((max_x - ox) * inv_tile).floor() as i32;
        let ty1 = ((max_y - oy) * inv_tile).floor() as i32;
        let lo_x = tx0.max(0);
        let lo_y = ty0.max(0);
        let hi_x = tx1.min(tile_cols as i32 - 1);
        let hi_y = ty1.min(tile_rows as i32 - 1);
        if lo_x > hi_x || lo_y > hi_y {
            continue;
        }
        let seg_idx = segments.len() as u32;
        if line.phase != 0.0 || (line.from - radius).abs() > 1e-6 {
            uniform_stroke = false;
        }
        segments.push([
            line.a[0], line.a[1], line.b[0], line.b[1], line.phase, line.from, 0.0, 0.0,
        ]);

        let abx = line.b[0] - line.a[0];
        let aby = line.b[1] - line.a[1];
        let len2 = (abx * abx + aby * aby).max(1e-12);
        let inv_len2 = 1.0 / len2;

        for ty in lo_y..=hi_y {
            let cy = oy + (ty as f32 + 0.5) * tile_f;
            let row_base = ty as u32 * tile_cols;
            for tx in lo_x..=hi_x {
                let cx = ox + (tx as f32 + 0.5) * tile_f;
                let rx = cx - line.a[0];
                let ry = cy - line.a[1];
                let t = ((rx * abx + ry * aby) * inv_len2).clamp(0.0, 1.0);
                let dx = rx - t * abx;
                let dy = ry - t * aby;
                if dx * dx + dy * dy <= tile_reach2 {
                    let tile_id = row_base + tx as u32;
                    counts[tile_id as usize] += 1;
                    pairs.push((tile_id, seg_idx));
                    if pairs.len() > MAX_BIN_ENTRIES {
                        return None;
                    }
                }
            }
        }
    }

    let header_len = tile_count * 2;
    let mut bins = vec![0u32; header_len + pairs.len()];
    let mut cursor = vec![0u32; tile_count];
    let mut off = header_len as u32;
    for (t, &c) in counts.iter().enumerate() {
        bins[2 * t] = off;
        bins[2 * t + 1] = c;
        cursor[t] = off;
        off += c;
    }
    for (tile_id, seg_idx) in pairs {
        let dst = &mut cursor[tile_id as usize];
        bins[*dst as usize] = seg_idx;
        *dst += 1;
    }

    Some(TiledGeometry {
        tile_cols,
        segments,
        bins,
        uniform_stroke,
    })
}

/// Stackless BVH fallback for pathological giant-thickness Mask Paths.
fn tree(lines: &[Line], reach: f32, nodes: &mut Vec<[f32; 12]>) -> [f32; 4] {
    let index = nodes.len();
    nodes.push([0.0; 12]);
    let bounds = if let [line] = lines {
        let b = [
            line.a[0].min(line.b[0]) - reach,
            line.a[1].min(line.b[1]) - reach,
            line.a[0].max(line.b[0]) + reach,
            line.a[1].max(line.b[1]) + reach,
        ];
        nodes[index][4..8].copy_from_slice(&[line.a[0], line.a[1], line.b[0], line.b[1]]);
        nodes[index][9] = 1.0;
        nodes[index][10] = line.phase;
        nodes[index][11] = line.from;
        b
    } else {
        let (left, right) = lines.split_at(lines.len() / 2);
        let l = tree(left, reach, nodes);
        let r = tree(right, reach, nodes);
        [
            l[0].min(r[0]),
            l[1].min(r[1]),
            l[2].max(r[2]),
            l[3].max(r[3]),
        ]
    };
    nodes[index][..4].copy_from_slice(&bounds);
    nodes[index][8] = nodes.len() as f32;
    bounds
}

pub(super) fn bvh_nodes(lines: &[Line], reach: f32) -> Vec<[f32; 12]> {
    let mut nodes = Vec::with_capacity(lines.len() * 2);
    if !lines.is_empty() {
        tree(lines, reach, &mut nodes);
    }
    nodes
}
