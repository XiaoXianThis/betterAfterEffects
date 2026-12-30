//! Benchmarks and golden pixel verification for Audio Waveform (and shared Audio Spectrum).
//!
//! Run:
//!   `cargo bench -p bae-effects --bench waveform`
//! Options:
//!   `--project <path.bae>`     Also benchmark an external .bae project (or set `BAE_WAVEFORM_PROJECT`).
//!   `--save-golden <dir>`      Save RGBA16F/RGBA8 golden frames before optimization.
//!   `--check-golden <dir>`     Verify rendered pixels against saved golden frames.
//!   `--filter <substring>`     Run only cases matching substring.
//!   `--frames <N>`             Number of advancing frames for E2E benchmarks (default 60).
//!   `--skip-e2e`               Run only isolated effect cases.
//!   `--skip-iso`               Run only end-to-end cases.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bae_app::AppBuilder;
use bae_effects::Standalone;
use bae_gpu::{GpuContext, GpuContextDescriptor, transfer, wgpu};
use bae_media::wav::WavWriter;
use bae_model::{
    AuthorId, BezierPath, CommandRegistry, EffectDef, FrameRate, PrimPath, Project, Stage, Value,
};
use bae_render::effect::{AUDIO_VISUAL_PATH, AUDIO_VISUAL_VALUES};
use bae_render::{
    AnimEvaluator, CompEvaluator, Effect, EffectParams, GpuImage, IRect, ImageAlpha, OutputAlpha,
    RenderEffect, RenderRequest, Renderer, RendererConfig, Resolution,
};
use serde_json::{Value as Json, json};

const UHD: [u32; 2] = [3840, 2160];
const HD: [u32; 2] = [1920, 1080];
const ISO_ITER: u32 = 40;

struct Options {
    project: Option<PathBuf>,
    save_golden: Option<PathBuf>,
    check_golden: Option<PathBuf>,
    filter: Option<String>,
    frames: usize,
    skip_e2e: bool,
    skip_iso: bool,
}

impl Options {
    fn parse() -> Self {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut opts = Self {
            project: std::env::var_os("BAE_WAVEFORM_PROJECT").map(PathBuf::from),
            save_golden: None,
            check_golden: None,
            filter: None,
            frames: 60,
            skip_e2e: false,
            skip_iso: false,
        };
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--project" if i + 1 < args.len() => {
                    opts.project = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--save-golden" if i + 1 < args.len() => {
                    opts.save_golden = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--check-golden" if i + 1 < args.len() => {
                    opts.check_golden = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--filter" if i + 1 < args.len() => {
                    opts.filter = Some(args[i + 1].clone());
                    i += 2;
                }
                "--frames" if i + 1 < args.len() => {
                    opts.frames = args[i + 1].parse().unwrap_or(60).max(1);
                    i += 2;
                }
                "--skip-e2e" => {
                    opts.skip_e2e = true;
                    i += 1;
                }
                "--skip-iso" => {
                    opts.skip_iso = true;
                    i += 1;
                }
                _ => i += 1,
            }
        }
        opts
    }

    fn matches(&self, name: &str) -> bool {
        self.filter
            .as_ref()
            .is_none_or(|f| name.contains(f.as_str()))
    }
}

struct IsoCase {
    name: &'static str,
    match_name: &'static str,
    size: [u32; 2],
    alpha: ImageAlpha,
    params: Vec<(u32, Value)>,
    frame: i64,
}

fn synthetic_waveform_values(samples: usize, silent: bool) -> Vec<f64> {
    if silent {
        return vec![0.0; samples * 2];
    }
    let mut out = Vec::with_capacity(samples * 2);
    for i in 0..samples {
        let t = i as f64 / samples.max(1) as f64;
        let env = (t * std::f64::consts::PI).sin().powf(0.7);
        let a = (t * 37.0).sin() * 0.55 + (t * 113.0).cos() * 0.35;
        let b = (t * 53.0 + 1.1).sin() * 0.50 - (t * 97.0).cos() * 0.38;
        let lo = (a.min(b) * env).clamp(-1.0, 1.0);
        let hi = (a.max(b) * env).clamp(-1.0, 1.0);
        out.push(lo);
        out.push(hi);
    }
    out
}

fn synthetic_spectrum_values(bands: usize) -> Vec<f64> {
    (0..bands)
        .map(|i| {
            let t = i as f64 / bands.max(1) as f64;
            let peak = (-(t - 0.3).powi(2) * 20.0).exp() * 0.65
                + (-(t - 0.7).powi(2) * 35.0).exp() * 0.45
                + 0.08 * (t * 41.0).sin().abs();
            peak.clamp(0.0, 1.0)
        })
        .collect()
}

fn circle_mask(cx: f64, cy: f64, r: f64) -> BezierPath {
    // 4-point cubic Bezier circle approximation (kappa ≈ 0.55228475).
    let k = r * 0.552_284_749_8;
    BezierPath {
        vertices: vec![[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]],
        in_tangents: vec![[-k, 0.0], [0.0, -k], [k, 0.0], [0.0, k]],
        out_tangents: vec![[k, 0.0], [0.0, k], [-k, 0.0], [0.0, -k]],
        closed: true,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn wave_params(
    start: [f64; 2],
    end: [f64; 2],
    samples: i64,
    max_height: f64,
    thickness: f64,
    softness: f64,
    seed: i64,
    display_mode: i64,
    composite: bool,
    mask: Option<BezierPath>,
    silent: bool,
) -> Vec<(u32, Value)> {
    let mut params = vec![
        (2, Value::Vec2(start)),
        (3, Value::Vec2(end)),
        (5, Value::Int(samples)),
        (6, Value::Float(max_height)),
        (9, Value::Float(thickness)),
        (10, Value::Float(softness)),
        (11, Value::Int(seed)),
        (12, Value::Color([1.0, 0.2, 0.9, 1.0])),
        (13, Value::Color([0.1, 0.5, 1.0, 1.0])),
        (15, Value::Int(display_mode)),
        (16, Value::Bool(composite)),
        (
            AUDIO_VISUAL_VALUES,
            Value::FloatList(synthetic_waveform_values(samples as usize, silent)),
        ),
    ];
    if let Some(path) = mask {
        params.push((AUDIO_VISUAL_PATH, Value::Bezier(Arc::new(path))));
    }
    params
}

fn iso_cases() -> Vec<IsoCase> {
    vec![
        IsoCase {
            name: "4k_user_digital_302_t35",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                302,
                800.0,
                35.25,
                0.0,
                0,
                1,
                false,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_default_analog_120_t3",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                120,
                240.0,
                6.0,
                0.5,
                0,
                2,
                false,
                None,
                false,
            ),
            frame: 121,
        },
        IsoCase {
            name: "4k_dense_digital_4096_t12",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                4096,
                800.0,
                12.0,
                0.5,
                0,
                1,
                false,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_extreme_digital_44100_t6",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                44100,
                800.0,
                6.0,
                0.5,
                0,
                1,
                false,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_analog_lines_seed_302_t35",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                302,
                800.0,
                35.25,
                0.5,
                7,
                2,
                false,
                None,
                false,
            ),
            frame: 121,
        },
        IsoCase {
            name: "4k_analog_dots_1000_t20",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                1000,
                800.0,
                20.0,
                0.5,
                3,
                3,
                false,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_diagonal_digital_302_t20",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [400.0, 1750.0],
                [3440.0, 410.0],
                302,
                600.0,
                20.0,
                0.5,
                0,
                1,
                false,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_mask_circle_digital_302_t25",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                302,
                400.0,
                25.0,
                0.5,
                0,
                1,
                false,
                Some(circle_mask(1920.0, 1080.0, 600.0)),
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_mask_circle_analog_2000_t15",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                2000,
                400.0,
                15.0,
                0.5,
                0,
                2,
                false,
                Some(circle_mask(1920.0, 1080.0, 600.0)),
                false,
            ),
            frame: 121,
        },
        IsoCase {
            name: "4k_composite_straight_input",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Straight,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                302,
                800.0,
                35.25,
                0.5,
                0,
                1,
                true,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_nocomposite_opaque_input",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Opaque,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                302,
                800.0,
                35.25,
                0.0,
                0,
                1,
                false,
                None,
                false,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_silence_4096_t20",
            match_name: "ADBE AudWave",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [384.0, 1080.0],
                [3456.0, 1080.0],
                4096,
                800.0,
                20.0,
                0.5,
                0,
                1,
                false,
                None,
                true,
            ),
            frame: 120,
        },
        IsoCase {
            name: "4k_spectrum_polar_blend_128",
            match_name: "ADBE AudSpect",
            size: UHD,
            alpha: ImageAlpha::Premultiplied,
            params: vec![
                (2, Value::Vec2([1920.0, 1080.0])),
                (3, Value::Vec2([3000.0, 1080.0])),
                (5, Value::Bool(true)),
                (8, Value::Int(128)),
                (9, Value::Float(700.0)),
                (12, Value::Float(18.0)),
                (13, Value::Float(0.5)),
                (14, Value::Color([1.0, 0.2, 0.8, 1.0])),
                (15, Value::Color([0.2, 0.8, 1.0, 1.0])),
                (16, Value::Bool(true)),
                (17, Value::Float(180.0)),
                (18, Value::Bool(true)),
                (19, Value::Bool(true)),
                (20, Value::Int(1)),
                (21, Value::Int(3)),
                (23, Value::Bool(false)),
                (
                    AUDIO_VISUAL_VALUES,
                    Value::FloatList(synthetic_spectrum_values(128)),
                ),
            ],
            frame: 120,
        },
        IsoCase {
            name: "1080p_user_digital_302_t35",
            match_name: "ADBE AudWave",
            size: HD,
            alpha: ImageAlpha::Premultiplied,
            params: wave_params(
                [192.0, 540.0],
                [1728.0, 540.0],
                302,
                400.0,
                17.625,
                0.0,
                0,
                1,
                false,
                None,
                false,
            ),
            frame: 120,
        },
    ]
}

fn make_input(gpu: &GpuContext, size: [u32; 2], alpha: ImageAlpha) -> GpuImage {
    let [w, h] = size;
    let mut bytes = Vec::with_capacity((w * h * 8) as usize);
    let a = if alpha == ImageAlpha::Opaque {
        1.0
    } else {
        0.6
    };
    let c0 = if alpha == ImageAlpha::Premultiplied {
        [0.4 * a, 0.2 * a, 0.1 * a, a]
    } else {
        [0.4, 0.2, 0.1, a]
    };
    let c1 = if alpha == ImageAlpha::Premultiplied {
        [0.1 * a, 0.2 * a, 0.35 * a, a]
    } else {
        [0.1, 0.2, 0.35, a]
    };
    let p0: [u8; 8] = pack_f16_rgba(c0);
    let p1: [u8; 8] = pack_f16_rgba(c1);
    for y in 0..h {
        let by = (y / 64) & 1;
        for x in 0..w {
            let on = ((x / 64) & 1) == by;
            bytes.extend_from_slice(if on { &p0 } else { &p1 });
        }
    }
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("waveform bench input"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: bae_effects::IMAGE_USAGE,
        view_formats: &[],
    });
    transfer::upload_texture(
        gpu,
        &texture,
        transfer::TextureRegion::full(&texture),
        &bytes,
    )
    .unwrap();
    Standalone::image(texture, IRect::from_size(w, h), alpha)
}

fn pack_f16_rgba(c: [f32; 4]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (k, v) in c.into_iter().enumerate() {
        out[2 * k..2 * k + 2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    out
}

/// Download a rendered `GpuImage` into a full-layer `size` RGBA8 buffer (pixels outside
/// `image.rect` are transparent black), so tightened `output_bounds` still compares 1:1.
fn download_full_rgba8(gpu: &GpuContext, image: &GpuImage, size: [u32; 2]) -> Vec<u8> {
    let [w, h] = size;
    let mut out = vec![0u8; (w * h * 4) as usize];
    if image.rect.is_empty() {
        return out;
    }
    let data = transfer::read_texture(gpu, &image.texture).unwrap();
    let iw = image.rect.width() as i32;
    let ih = image.rect.height() as i32;
    for ly in 0..ih {
        let gy = image.rect.y0 + ly;
        if gy < 0 || gy >= h as i32 {
            continue;
        }
        for lx in 0..iw {
            let gx = image.rect.x0 + lx;
            if gx < 0 || gx >= w as i32 {
                continue;
            }
            let px = data.pixel(lx as u32, ly as u32);
            let dst = ((gy as u32 * w + gx as u32) * 4) as usize;
            for k in 0..4 {
                let v = half::f16::from_le_bytes([px[2 * k], px[2 * k + 1]]).to_f32();
                out[dst + k] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    out
}

fn golden_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.rgba8"))
}

fn handle_golden(opts: &Options, name: &str, pixels: &[u8]) -> Option<(u8, f64, usize)> {
    if let Some(dir) = &opts.save_golden {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(golden_path(dir, name), pixels).unwrap();
    }
    if let Some(dir) = &opts.check_golden {
        let path = golden_path(dir, name);
        let want = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("missing golden {}: {e}", path.display()));
        assert_eq!(
            pixels.len(),
            want.len(),
            "golden size mismatch for {name}: got {}, want {}",
            pixels.len(),
            want.len()
        );
        let mut max_diff = 0u8;
        let mut sum_diff = 0u64;
        let mut over1 = 0usize;
        let mut first_bad: Option<(usize, [u8; 4], [u8; 4])> = None;
        for (idx, (a, b)) in pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0)
            .enumerate()
        {
            let mut px_max = 0u8;
            for k in 0..4 {
                let d = a[k].abs_diff(b[k]);
                px_max = px_max.max(d);
                sum_diff += u64::from(d);
            }
            max_diff = max_diff.max(px_max);
            if px_max > 1 {
                over1 += 1;
                if first_bad.is_none() {
                    first_bad = Some((idx, [a[0], a[1], a[2], a[3]], [b[0], b[1], b[2], b[3]]));
                }
            }
        }
        if let Some((idx, got, exp)) = first_bad {
            eprintln!("  [diff detail {name}] px#{idx} got={got:?} want={exp:?}");
        }
        let mean = sum_diff as f64 / pixels.len().max(1) as f64;
        return Some((max_diff, mean, over1));
    }
    None
}

fn run_iso_case(gpu: &Arc<GpuContext>, case: &IsoCase, opts: &Options) {
    let fx = bae_effects::get(case.match_name).unwrap();
    let inst = RenderEffect {
        path: PrimPath::new("/comps/bench/layers/a/effects/fx").unwrap(),
        effect: case.match_name.to_owned(),
        enabled: true,
        params: case.params.clone(),
    };
    let rate = FrameRate::FPS_60;
    let t = rate.frame_to_time(case.frame);
    let image = make_input(gpu, case.size, case.alpha);
    let params = EffectParams {
        time: t,
        comp_time: t,
        frame_rate: rate,
        layer_bounds: image.rect,
        scale: 1.0,
        ..EffectParams::new(&inst)
    };
    let effect = fx.effect();
    let roi = effect.output_bounds(&params, image.rect);
    let mut target = Standalone::new(gpu.clone(), wgpu::TextureFormat::Rgba16Float);

    // Warm up and capture golden frame.
    let mut last_out = None;
    for _ in 0..3 {
        last_out = Some(fx.render(&mut target, &params, &image, roi).unwrap());
        target.finish().unwrap();
    }
    let diff = if opts.save_golden.is_some() || opts.check_golden.is_some() {
        let pixels = download_full_rgba8(gpu, last_out.as_ref().unwrap(), case.size);
        handle_golden(opts, case.name, &pixels)
    } else {
        None
    };

    // Single-frame sync latency (median of 5).
    let mut lats = Vec::with_capacity(5);
    for _ in 0..5 {
        let s = Instant::now();
        let _ = fx.render(&mut target, &params, &image, roi).unwrap();
        target.finish().unwrap();
        lats.push(ms(s.elapsed()));
    }
    lats.sort_by(f64::total_cmp);
    let latency = lats[lats.len() / 2];

    // Steady-state throughput (encode + submit back-to-back).
    let s = Instant::now();
    for _ in 0..ISO_ITER {
        let _ = fx.render(&mut target, &params, &image, roi).unwrap();
        target.submit();
    }
    target.finish().unwrap();
    let per_frame = ms(s.elapsed()) / f64::from(ISO_ITER);

    // Hardware GPU pass timestamp.
    let gpu_ms = if let Some(timer) = bae_gpu::timer::GpuTimer::new(gpu, 32) {
        bae_effects::profile::install(timer);
        let _ = fx.render(&mut target, &params, &image, roi).unwrap();
        let timer = bae_effects::profile::take().unwrap();
        timer.resolve(target.encoder_mut());
        target.finish().unwrap();
        timer
            .read(gpu)
            .ok()
            .map(|samples| samples.iter().map(|s| s.millis()).sum::<f64>())
    } else {
        None
    };

    let gpu_str = gpu_ms.map_or_else(|| "     n/a".into(), |v| format!("{v:8.3}"));
    let roi_pct = roi.area() as f64 / (f64::from(case.size[0]) * f64::from(case.size[1])) * 100.0;
    let diff_str = match diff {
        Some((max_d, mean, over1)) => format!(" | diff max={max_d} mean={mean:.4} >1px={over1}"),
        None => String::new(),
    };
    println!(
        "{:<34} {:>8.3} {:>8.3} {:>8} {:>6.1}%{diff_str}",
        case.name, per_frame, latency, gpu_str, roi_pct
    );
}

fn write_test_wav(path: &Path, sample_rate: u32, seconds: u32, silent: bool) {
    let mut writer =
        WavWriter::create_with(path, sample_rate, 2, bae_media::pcm::Pcm::Int16).unwrap();
    let total = (sample_rate * seconds) as usize;
    let mut chunk = Vec::with_capacity(4096);
    for i in 0..total {
        let s = if silent {
            [0.0f32, 0.0f32]
        } else {
            let t = i as f64 / f64::from(sample_rate);
            let beat = (t * 2.0 * std::f64::consts::PI * 2.0).sin().abs().powf(0.5);
            let l = ((t * 220.0 * std::f64::consts::TAU).sin() * 0.55
                + (t * 660.0 * std::f64::consts::TAU).sin() * 0.30
                + (t * 1760.0 * std::f64::consts::TAU).cos() * 0.15)
                * beat;
            let r = ((t * 330.0 * std::f64::consts::TAU).sin() * 0.50
                + (t * 880.0 * std::f64::consts::TAU).cos() * 0.35)
                * beat;
            [l as f32, r as f32]
        };
        chunk.push(s);
        if chunk.len() == 4096 {
            writer.write(&chunk).unwrap();
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        writer.write(&chunk).unwrap();
    }
    writer.finish().unwrap();
}

fn build_synthetic_stage(
    wav_path: &Path,
    duration_ms: f64,
    samples: i64,
    thickness: f64,
    circle_mask_radius: Option<f64>,
    layers_count: usize,
) -> (Stage, PrimPath) {
    let mut app = AppBuilder::new();
    app.add_module(bae_effects::EffectsModule);
    let app = app.build();
    let defs = app.get_registry::<EffectDef>().expect("defs");
    let mut reg = CommandRegistry::with_builtins();
    bae_motion::register_commands(&mut reg);
    bae_motion::effect::register_effect_commands(&mut reg, defs);
    let author = AuthorId::new("user:bench").unwrap();
    let mut stage = Stage::new();
    let run = |stage: &mut Stage, id: &str, params: Json| -> Json {
        reg.execute(stage, &author, id, params)
            .unwrap_or_else(|e| panic!("{id}: {e}"))
            .output
    };

    let comp = PrimPath::new(
        run(
            &mut stage,
            "comp.create",
            json!({"width": 3840, "height": 2160, "fps": 60, "duration": 20 * bae_model::Time::FLICKS_PER_SECOND}),
        )["path"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    run(
        &mut stage,
        "item.import",
        json!({"files": [{"path": wav_path, "name": "track.wav", "attrs": {"has_audio": {"type": "bool", "value": true}}}]}),
    );
    let asset = stage
        .children(&PrimPath::new("/assets").unwrap())
        .into_iter()
        .find(|p| bae_motion::query::display_name_of(&stage, p) == "track.wav")
        .unwrap();
    let audio_layer = run(
        &mut stage,
        "layer.create",
        json!({"kind": "audio", "comp": comp, "source": asset}),
    )["path"]
        .clone();

    for idx in 0..layers_count {
        let solid = PrimPath::new(
            run(
                &mut stage,
                "layer.create",
                json!({"comp": comp, "kind": "solid", "color": [0.18, 0.18, 0.18, 1.0], "size": [3840, 2160]}),
            )["path"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let mask_path = circle_mask_radius.map(|r| {
            let out = run(
                &mut stage,
                "mask.create",
                json!({
                    "layer": solid,
                    "kind": "ellipse",
                    "position": [1920.0, 1080.0],
                    "size": [r * 2.0, r * 2.0],
                }),
            );
            let mp = out["mask"].as_str().unwrap().to_owned();
            run(
                &mut stage,
                "attr.set",
                json!({"path": mp, "attr": "mode", "value": {"type": "enum", "value": "none"}}),
            );
            mp
        });
        let fx = PrimPath::new(
            run(
                &mut stage,
                "effect.apply",
                json!({"layers": [solid], "match_name": "ADBE AudWave"}),
            )["effects"][0]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let y = 1080.0 + idx as f64 * 250.0;
        let mut set = |id: u32, val: Json| {
            run(
                &mut stage,
                "attr.set",
                json!({"path": fx, "attr": format!("param:{id:04}"), "value": val}),
            );
        };
        set(1, json!({"type": "prim_ref", "value": audio_layer}));
        set(2, json!({"type": "vec2", "value": [384.0, y]}));
        set(3, json!({"type": "vec2", "value": [3456.0, y]}));
        if let Some(mp) = mask_path {
            set(4, json!({"type": "prim_ref", "value": mp}));
        }
        set(5, json!({"type": "int", "value": samples}));
        set(6, json!({"type": "float", "value": 800.0}));
        set(7, json!({"type": "float", "value": duration_ms}));
        set(8, json!({"type": "float", "value": -duration_ms * 0.5}));
        set(9, json!({"type": "float", "value": thickness}));
        set(10, json!({"type": "float", "value": 0.0}));
        set(15, json!({"type": "int", "value": 1}));
        set(16, json!({"type": "bool", "value": false}));
    }
    (stage, comp)
}

fn new_renderer(gpu: &Arc<GpuContext>, cache_bytes: u64) -> Renderer {
    let mut app = AppBuilder::new();
    app.add_module(bae_effects::EffectsModule);
    let app = app.build();
    let effects: Arc<bae_app::Registry<dyn Effect>> =
        app.get_registry::<dyn Effect>().expect("effects");
    let mut renderer = Renderer::with_config(
        gpu.clone(),
        RendererConfig {
            frame_cache_bytes: cache_bytes,
            ..RendererConfig::default()
        },
    );
    renderer.sync_effects(&effects);
    renderer
}

#[allow(clippy::too_many_arguments)]
fn run_e2e_stage(
    gpu: &Arc<GpuContext>,
    name: &str,
    stage: &Stage,
    comp: &PrimPath,
    base_dir: Option<PathBuf>,
    start_sec: f64,
    frames: usize,
    resolution: Resolution,
    cache_bytes: u64,
    opts: &Options,
) {
    let mut eval = AnimEvaluator::new(base_dir);
    let mut renderer = new_renderer(gpu, cache_bytes);
    let req = RenderRequest {
        resolution,
        ..RenderRequest::full()
    };
    let fps = FrameRate::FPS_60;
    let start_frame = (start_sec * 60.0).round() as i64;

    // Warm up 3 frames (pipelines, audio decoder open).
    for f in 0..3 {
        let rc = eval
            .evaluate(stage, comp, fps.frame_to_time(start_frame + f))
            .unwrap();
        let _ = renderer.render_frame(&rc, &req).unwrap();
    }
    renderer.wait_idle().unwrap();

    // Capture golden frame at start_frame + 10.
    let diff = if opts.save_golden.is_some() || opts.check_golden.is_some() {
        let rc = eval
            .evaluate(stage, comp, fps.frame_to_time(start_frame + 10))
            .unwrap();
        let frame = renderer.render_frame(&rc, &req).unwrap();
        let rgba = renderer.read_rgba8(&frame, OutputAlpha::Straight).unwrap();
        handle_golden(opts, name, &rgba.data)
    } else {
        None
    };

    // Advance sequentially frame-by-frame (real playback / scrubbing).
    let mut eval_ms = Vec::with_capacity(frames);
    let mut render_cpu_ms = Vec::with_capacity(frames);
    let mut total_ms = Vec::with_capacity(frames);
    for f in 0..frames {
        let t = fps.frame_to_time(start_frame + f as i64);
        let t0 = Instant::now();
        let rc = eval.evaluate(stage, comp, t).unwrap();
        let t1 = Instant::now();
        let _ = renderer.render_frame(&rc, &req).unwrap();
        let t2 = Instant::now();
        renderer.wait_idle().unwrap();
        let t3 = Instant::now();
        eval_ms.push(ms(t1 - t0));
        render_cpu_ms.push(ms(t2 - t1));
        total_ms.push(ms(t3 - t0));
    }

    // Back-to-back pipelined throughput (no per-frame wait_idle).
    let t_pipe = Instant::now();
    for f in 0..frames {
        let t = fps.frame_to_time(start_frame + f as i64);
        let rc = eval.evaluate(stage, comp, t).unwrap();
        let _ = renderer.render_frame(&rc, &req).unwrap();
    }
    renderer.wait_idle().unwrap();
    let pipe_ms = ms(t_pipe.elapsed()) / frames as f64;
    let pipe_fps = 1000.0 / pipe_ms;

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let mut sorted_tot = total_ms.clone();
    sorted_tot.sort_by(f64::total_cmp);
    let p95 = sorted_tot[((sorted_tot.len() - 1) as f64 * 0.95).round() as usize];
    let diff_str = match diff {
        Some((max_d, m, over1)) => format!(" | diff max={max_d} mean={m:.4} >1px={over1}"),
        None => String::new(),
    };
    println!(
        "{:<34} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.1}{diff_str}",
        name,
        mean(&eval_ms),
        mean(&render_cpu_ms),
        mean(&total_ms),
        p95,
        pipe_ms,
        pipe_fps,
    );
}

fn first_comp_path(stage: &Stage) -> PrimPath {
    let comps = PrimPath::new("/comps").unwrap();
    stage
        .children(&comps)
        .into_iter()
        .next()
        .expect("project has at least one comp")
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn main() {
    let opts = Options::parse();
    let gpu = match GpuContext::new_headless(GpuContextDescriptor {
        validation: false,
        panic_on_uncaptured_error: true,
        ..GpuContextDescriptor::default()
    }) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no GPU: {e}");
            return;
        }
    };
    bae_effects::prewarm(&gpu, wgpu::TextureFormat::Rgba16Float).unwrap();
    println!("adapter: {}", gpu.summary());

    if !opts.skip_iso {
        println!("\n=== PART A: Isolated Audio Waveform / Spectrum GPU Benchmark ===");
        println!(
            "{:<34} {:>8} {:>8} {:>8} {:>7}",
            "case", "ms/frm", "lat_ms", "gpu_ms", "roi%"
        );
        for case in iso_cases() {
            if opts.matches(case.name) {
                run_iso_case(&gpu, &case, &opts);
            }
        }
    }

    if !opts.skip_e2e {
        println!(
            "\n=== PART B: End-to-End Preview Benchmark ({} advancing 60fps frames) ===",
            opts.frames
        );
        println!(
            "{:<34} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
            "scenario", "eval", "enc_cpu", "sync", "p95", "pipe", "fps"
        );
        if let Some(proj_path) = &opts.project {
            let project = Project::open(proj_path).expect("open external .bae project");
            let comp = first_comp_path(&project.stage);
            let base = project.base_dir().map(Path::to_path_buf);
            if opts.matches("user_project_4k") {
                run_e2e_stage(
                    &gpu,
                    "user_project_4k_full",
                    &project.stage,
                    &comp,
                    base.clone(),
                    5.0,
                    opts.frames,
                    Resolution::Full,
                    0,
                    &opts,
                );
            }
            if opts.matches("user_project_half") {
                run_e2e_stage(
                    &gpu,
                    "user_project_half_1080p",
                    &project.stage,
                    &comp,
                    base,
                    5.0,
                    opts.frames,
                    Resolution::Half,
                    0,
                    &opts,
                );
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let wav48 = dir.path().join("tone48.wav");
        let wav44 = dir.path().join("tone44.wav");
        let wav_silent = dir.path().join("silent48.wav");
        write_test_wav(&wav48, 48_000, 15, false);
        write_test_wav(&wav44, 44_100, 15, false);
        write_test_wav(&wav_silent, 48_000, 15, true);

        struct E2eSpec<'a> {
            name: &'a str,
            wav: &'a Path,
            dur: f64,
            samples: i64,
            thick: f64,
            mask_r: Option<f64>,
            layers: usize,
            cache: u64,
        }
        let e2e_specs = [
            E2eSpec {
                name: "e2e_4k60_48k_1000ms_302",
                wav: &wav48,
                dur: 1000.0,
                samples: 302,
                thick: 35.25,
                mask_r: None,
                layers: 1,
                cache: 0,
            },
            E2eSpec {
                name: "e2e_4k60_44k_1000ms_302",
                wav: &wav44,
                dur: 1000.0,
                samples: 302,
                thick: 35.25,
                mask_r: None,
                layers: 1,
                cache: 0,
            },
            E2eSpec {
                name: "e2e_4k60_48k_5000ms_302",
                wav: &wav48,
                dur: 5000.0,
                samples: 302,
                thick: 35.25,
                mask_r: None,
                layers: 1,
                cache: 0,
            },
            E2eSpec {
                name: "e2e_4k60_48k_1000ms_4096",
                wav: &wav48,
                dur: 1000.0,
                samples: 4096,
                thick: 12.0,
                mask_r: None,
                layers: 1,
                cache: 0,
            },
            E2eSpec {
                name: "e2e_4k60_48k_mask_circle_302",
                wav: &wav48,
                dur: 1000.0,
                samples: 302,
                thick: 25.0,
                mask_r: Some(600.0),
                layers: 1,
                cache: 0,
            },
            E2eSpec {
                name: "e2e_4k60_48k_silence_cached",
                wav: &wav_silent,
                dur: 1000.0,
                samples: 302,
                thick: 35.25,
                mask_r: None,
                layers: 1,
                cache: 256 * 1024 * 1024,
            },
            E2eSpec {
                name: "e2e_4k60_48k_2x_waveforms",
                wav: &wav48,
                dur: 1000.0,
                samples: 302,
                thick: 35.25,
                mask_r: None,
                layers: 2,
                cache: 0,
            },
        ];

        for s in e2e_specs {
            if !opts.matches(s.name) {
                continue;
            }
            let (stage, comp) =
                build_synthetic_stage(s.wav, s.dur, s.samples, s.thick, s.mask_r, s.layers);
            run_e2e_stage(
                &gpu,
                s.name,
                &stage,
                &comp,
                None,
                6.0,
                opts.frames,
                Resolution::Full,
                s.cache,
                &opts,
            );
        }
    }
}
