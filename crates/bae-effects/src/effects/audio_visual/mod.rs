//! Shared drawing code for Audio Spectrum and Audio Waveform.
mod geometry;
use crate::{
    Builtin, EffectTarget, TargetEffect,
    catalog::DefBuilder,
    common, drawn,
    effects::image_grid,
    gpu::{self, Binding, KernelKey, KernelSource, Resource, UniformWriter},
    params::Params,
    rust_builtin,
};
use bae_gpu::{GpuContext, wgpu};
use bae_model::{EffectDef, Value};
use bae_render::{Effect, EffectParams, EncodeContext, GpuImage, IRect, RenderError};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

struct Display(EffectDef);

/// Per-device 8 MiB storage ring buffer written through `LaterWrites` before each
/// submission, avoiding per-draw buffer allocation, `queue.write_buffer` overhead,
/// and `on_submitted_work_done` callbacks (which would also close the shared compute pass).
const RING_SIZE: u64 = 8 << 20;
/// Slices up to 64 KiB go through the 8 MiB ring (at least 128 in-flight draws
/// before wrap); larger uploads (e.g. 44k-sample stress cases) use the fenced pool.
const RING_MAX_SLICE: u64 = 64 << 10;
const RING_ALIGN: u64 = 256;

struct StorageRing {
    buffer: wgpu::Buffer,
    cursor: AtomicU64,
}

impl StorageRing {
    fn new(gpu: &GpuContext) -> Self {
        let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("audio display ring"),
            size: RING_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            // Zero-initialized upfront so wgpu skips lazy initialization tracking.
            mapped_at_creation: true,
        });
        buffer.unmap();
        Self {
            buffer,
            cursor: AtomicU64::new(0),
        }
    }

    /// Allocates an aligned slice in the ring and queues its bytes into `LaterWrites`.
    /// Returns `(buffer, byte_offset)` or `None` if `bytes` exceeds `RING_MAX_SLICE`.
    fn push(&self, gpu: &GpuContext, bytes: &mut Vec<u8>) -> Option<(&wgpu::Buffer, u64)> {
        let len = (bytes.len().max(16) as u64).div_ceil(RING_ALIGN) * RING_ALIGN;
        if len > RING_MAX_SLICE {
            return None;
        }
        bytes.resize(len as usize, 0);
        loop {
            let at = self.cursor.fetch_add(len, Ordering::Relaxed) % RING_SIZE;
            if at + len <= RING_SIZE {
                gpu.later_writes().push(&self.buffer, at, bytes);
                return Some((&self.buffer, at));
            }
        }
    }
}

/// Fallback idle pool for oversized buffers (> 2 MiB, e.g. pathological giant BVH).
type Idle = Arc<Mutex<Vec<wgpu::Buffer>>>;
const KEPT: usize = 8;
const MAX_SCRATCH_CAP: usize = 4 * 1024 * 1024;

static RINGS: Mutex<Vec<(Weak<GpuContext>, Arc<StorageRing>)>> = Mutex::new(Vec::new());
static GEOMETRY: Mutex<Vec<(Weak<GpuContext>, Idle)>> = Mutex::new(Vec::new());
static STAGING: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn storage_ring(gpu: &Arc<GpuContext>) -> Arc<StorageRing> {
    let mut list = RINGS.lock();
    list.retain(|(ctx, _)| ctx.strong_count() > 0);
    if let Some((_, ring)) = list
        .iter()
        .find(|(ctx, _)| std::ptr::eq(ctx.as_ptr(), Arc::as_ptr(gpu)))
    {
        return ring.clone();
    }
    let ring = Arc::new(StorageRing::new(gpu));
    list.push((Arc::downgrade(gpu), ring.clone()));
    ring
}

fn idle_buffers(gpu: &Arc<GpuContext>) -> Idle {
    let mut pools = GEOMETRY.lock();
    pools.retain(|(ctx, _)| ctx.strong_count() > 0);
    if let Some((_, idle)) = pools
        .iter()
        .find(|(ctx, _)| std::ptr::eq(ctx.as_ptr(), Arc::as_ptr(gpu)))
    {
        return idle.clone();
    }
    let idle = Idle::default();
    pools.push((Arc::downgrade(gpu), idle.clone()));
    idle
}

fn take_fallback_buffer(
    gpu: &GpuContext,
    idle: &Idle,
    bytes: &[u8],
    label: &'static str,
) -> wgpu::Buffer {
    let size = bytes.len() as u64;
    let kept = {
        let mut idle = idle.lock();
        let best = idle
            .iter()
            .enumerate()
            .filter(|(_, b)| b.size() >= size)
            .min_by_key(|(_, b)| b.size())
            .map(|(i, _)| i);
        best.map(|i| idle.swap_remove(i))
    };
    let buffer = kept.unwrap_or_else(|| {
        gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16).next_power_of_two(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    gpu.queue().write_buffer(&buffer, 0, bytes);
    buffer
}

fn return_buffers(target: &mut dyn EffectTarget, idle: Idle, buffers: Vec<wgpu::Buffer>) {
    target.encoder().on_submitted_work_done(move || {
        let mut idle = idle.lock();
        for buf in buffers {
            if idle.len() == KEPT {
                idle.remove(0);
            }
            idle.push(buf);
        }
    });
}

fn pack_f32_arrays<const N: usize>(items: &[[f32; N]], min_bytes: usize, out: &mut Vec<u8>) {
    let byte_len = (items.len() * N * 4).max(min_bytes);
    out.resize(byte_len, 0);
    let chunks = out.as_chunks_mut::<4>().0;
    let mut idx = 0usize;
    for item in items {
        for &v in item {
            chunks[idx] = v.to_le_bytes();
            idx += 1;
        }
    }
    for slot in &mut chunks[idx..] {
        *slot = [0; 4];
    }
}

fn pack_u32_slice(items: &[u32], min_bytes: usize, out: &mut Vec<u8>) {
    let byte_len = (items.len() * 4).max(min_bytes);
    out.resize(byte_len, 0);
    let chunks = out.as_chunks_mut::<4>().0;
    for (dst, &v) in chunks.iter_mut().zip(items) {
        *dst = v.to_le_bytes();
    }
    for slot in &mut chunks[items.len()..] {
        *slot = [0; 4];
    }
}

fn line_kernel(
    rt: &gpu::Runtime,
    format: wgpu::TextureFormat,
) -> Result<Arc<gpu::Kernel>, RenderError> {
    let key = KernelKey {
        owner: "bae.effects/audio-visual.line".into(),
        entry: "draw_line".into(),
        variant: gpu::format_key(format),
    };
    rt.kernel(&key, || {
        Ok(KernelSource {
            label: "bae.effects.audio_visual.line",
            wgsl: [crate::common::STORED, crate::wgsl!("line.wgsl")]
                .concat()
                .replace("WORKING_FORMAT", crate::blur::format_name(format)?),
            entry: "draw_line",
            bindings: vec![
                (0, Binding::Uniform(160)),
                (1, Binding::Texture),
                (2, Binding::ReadBuffer),
                (3, Binding::Storage(format)),
            ],
            workgroup: [8, 8, 1],
        })
    })
}

fn tiled_kernel(
    rt: &gpu::Runtime,
    format: wgpu::TextureFormat,
) -> Result<Arc<gpu::Kernel>, RenderError> {
    let key = KernelKey {
        owner: "bae.effects/audio-visual.tiled".into(),
        entry: "draw_tiled".into(),
        variant: gpu::format_key(format),
    };
    rt.kernel(&key, || {
        Ok(KernelSource {
            label: "bae.effects.audio_visual.tiled",
            wgsl: [crate::common::STORED, crate::wgsl!("tiled.wgsl")]
                .concat()
                .replace("WORKING_FORMAT", crate::blur::format_name(format)?),
            entry: "draw_tiled",
            bindings: vec![
                (0, Binding::Uniform(112)),
                (1, Binding::Texture),
                (2, Binding::ReadBuffer),
                (3, Binding::ReadBuffer),
                (4, Binding::Storage(format)),
            ],
            workgroup: [8, 8, 1],
        })
    })
}

fn draw_kernel(
    rt: &gpu::Runtime,
    format: wgpu::TextureFormat,
) -> Result<Arc<gpu::Kernel>, RenderError> {
    let key = KernelKey {
        owner: "bae.effects/audio-visual".into(),
        entry: "draw".into(),
        variant: gpu::format_key(format),
    };
    rt.kernel(&key, || {
        Ok(KernelSource {
            label: "bae.effects.audio_visual",
            wgsl: [crate::common::STORED, crate::wgsl!("display.wgsl")]
                .concat()
                .replace("WORKING_FORMAT", crate::blur::format_name(format)?),
            entry: "draw",
            bindings: vec![
                (0, Binding::Uniform(96)),
                (1, Binding::Texture),
                (2, Binding::ReadBuffer),
                (3, Binding::Storage(format)),
            ],
            workgroup: [8, 8, 1],
        })
    })
}

impl Display {
    #[inline]
    fn is_spectrum(&self) -> bool {
        self.0.match_name == "ADBE AudSpect"
    }

    #[inline]
    fn composite(&self, p: Params<'_>) -> bool {
        p.b(if self.is_spectrum() { 23 } else { 16 })
    }

    #[inline]
    fn stroke_metrics(&self, p: Params<'_>) -> (f32, f32, f32, f32) {
        let spec = self.is_spectrum();
        let radius = (p.f(if spec { 12 } else { 9 }) * p.p.scale * 0.5) as f32;
        let softness = p.f(if spec { 13 } else { 10 }) as f32;
        let soft_w = (softness * 2.0 * radius + 1.0 - softness).max(1.0);
        let reach = radius + 0.5 * soft_w;
        (radius, softness, soft_w, reach)
    }
}

impl Effect for Display {
    /// It reads the time itself (Analog waveform flips min/max parity each frame).
    fn varies_with_time(&self, _params: &bae_render::EffectParams<'_>) -> bool {
        true
    }

    /// Cache key beyond evaluated params: Spectrum and Digital Waveform depend solely on
    /// `AUDIO_VISUAL_VALUES`; Analog Waveform additionally depends only on `frame % 2`
    /// when min and max differ.
    fn kept_by(&self, params: &EffectParams<'_>) -> (bool, u64) {
        let spec = self.is_spectrum();
        if spec {
            return (false, 0);
        }
        let p = Params::new(&self.0, params);
        if p.popup(15) == 1 || geometry::values_parity_invariant(p) {
            (false, 0)
        } else {
            (false, geometry::frame_parity(params))
        }
    }

    fn def(&self) -> &EffectDef {
        &self.0
    }

    /// AE draws on the layer past its masks; when not compositing on the original
    /// image, tighten bounds to the waveform/spectrum geometry within the layer.
    fn output_bounds(&self, p: &EffectParams<'_>, input: IRect) -> IRect {
        let full = input.union(&image_grid::layer_rect(p));
        let params = Params::new(&self.0, p);
        let (radius, _, _, reach) = self.stroke_metrics(params);
        let drawn = geometry::bounds(params, self.is_spectrum(), radius, reach).intersect(&full);
        if self.composite(params) {
            input.union(&drawn)
        } else {
            drawn
        }
    }

    /// When `Composite On Original` is off, the input layer pixels are never read.
    fn input_roi(&self, p: &EffectParams<'_>, output_roi: IRect) -> IRect {
        let params = Params::new(&self.0, p);
        if self.composite(params) {
            output_roi
        } else {
            IRect::EMPTY
        }
    }

    fn render(
        &self,
        ctx: &mut EncodeContext<'_>,
        p: &EffectParams<'_>,
        input: &GpuImage,
        roi: IRect,
    ) -> Result<GpuImage, RenderError> {
        self.encode(ctx, p, input, roi)
    }
}

impl TargetEffect for Display {
    fn encode(
        &self,
        target: &mut dyn EffectTarget,
        p: &EffectParams<'_>,
        input: &GpuImage,
        roi: IRect,
    ) -> Result<GpuImage, RenderError> {
        let params = Params::new(&self.0, p);
        if !self.composite(params) {
            // Skip resampling and premultiplying `input`: its pixels are never read.
            let grid = image_grid::grid_scale(p, input);
            if roi.is_empty() {
                let mut empty = target.allocate(IRect::EMPTY, grid)?;
                empty.rect = IRect::EMPTY;
                return Ok(empty);
            }
            let mut out = self.encode_texels(target, p, None, roi)?;
            out.rect = image_grid::pixel_rect(out.rect, grid);
            out.pixel_scale *= grid;
            return Ok(out);
        }
        // Written for full resolution: run on the input's texels.
        crate::target::in_texel_space(target, p, input, roi, |target, input, roi| {
            self.encode_texels(target, p, Some(input), roi)
        })
    }
}

impl Display {
    fn encode_texels(
        &self,
        target: &mut dyn EffectTarget,
        p: &EffectParams<'_>,
        input: Option<&GpuImage>,
        roi: IRect,
    ) -> Result<GpuImage, RenderError> {
        let out = match input {
            Some(img) => {
                let full = img.rect.union(&image_grid::layer_rect(p));
                full.intersect(&roi)
            }
            None => roi,
        };
        if out.is_empty() {
            return match input {
                Some(img) => Ok(img.clone()),
                None => target.allocate(IRect::EMPTY, 1.0),
            };
        }
        let spec = self.is_spectrum();
        let params = Params::new(&self.0, p);
        let composite = input.is_some();
        let (radius, softness, soft_w, reach) = self.stroke_metrics(params);

        let premul = match input {
            Some(img) => Some(common::premultiplied(target, img)?),
            None => None,
        };
        let input_rect = premul.as_ref().map_or(IRect::EMPTY, |i| i.rect);
        let pixel_scale = premul.as_ref().map_or(1.0, |i| i.pixel_scale);

        // Fast path: zero stroke radius with composite on original just passes input through.
        if radius <= 0.0
            && let Some(img) = &premul
            && img.rect == out
            && p.store() == bae_render::Store::All
        {
            return Ok(img.clone());
        }

        let format = target.format();
        let rt = gpu::runtime(target.gpu());
        let inner = match params.value(if spec { 14 } else { 12 }) {
            Some(Value::Color(rgb)) => rgb.map(|v| v as f32),
            _ => [0.0; 4],
        };
        let outer = match params.value(if spec { 15 } else { 13 }) {
            Some(Value::Color(rgb)) => rgb.map(|v| v as f32),
            _ => [0.0; 4],
        };
        let src_res = match &premul {
            Some(img) => Resource::View(&img.view),
            None => Resource::Uniform,
        };

        // Fast path 1: Straight-line Audio Waveform (no Mask Path).
        if !spec
            && radius > 0.0
            && let Some(sl) = geometry::straight_line(params)
        {
            let kernel = line_kernel(&rt, format)?;
            let output = drawn::output(target, &kernel, out, pixel_scale)?;
            let ring = storage_ring(target.gpu());
            let mut scratch = STAGING.lock();
            pack_f32_arrays(&sl.data, 8, &mut scratch);
            let ring_hit = ring.push(target.gpu(), &mut scratch);
            let mut fallback = None;
            let (buf_ref, data_off) = if let Some((buf, byte_off)) = ring_hit {
                (buf, (byte_off / 8) as u32)
            } else {
                let idle = idle_buffers(target.gpu());
                let buf =
                    take_fallback_buffer(target.gpu(), &idle, &scratch, "audio waveform line data");
                fallback = Some((idle, buf));
                (&fallback.as_ref().unwrap().1, 0u32)
            };
            if scratch.capacity() > MAX_SCRATCH_CAP {
                *scratch = Vec::new();
            }
            drop(scratch);

            let mut w = UniformWriter::with_size(160);
            for (i, r) in [input_rect, out].iter().enumerate() {
                w.i32s(i * 16, &[r.x0, r.y0, r.x1, r.y1]);
            }
            w.f32s(32, &inner)
                .f32s(48, &outer)
                .f32s(64, &[sl.origin[0], sl.origin[1], sl.axis[0], sl.axis[1]])
                .f32s(80, &[sl.length, sl.step, sl.inv_step, reach])
                .f32s(96, &[radius, softness, soft_w, sl.global_v_min])
                .f32s(112, &[sl.global_v_max, sl.pad_u, 0.0, 0.0])
                .u32(128, u32::from(composite))
                .u32(132, sl.mode)
                .u32(136, sl.count)
                .u32(140, p.store() as u32)
                .u32(144, data_off + sl.coarse_offset)
                .u32(148, data_off);
            let offset = gpu::push_uniform(&rt, &w);
            let resources = [
                Resource::Uniform,
                src_res,
                Resource::Buffer(buf_ref),
                Resource::View(&output.view),
            ];
            drawn::run(target, &kernel, &resources, offset, &output, out.size());
            if let Some((idle, buf)) = fallback {
                return_buffers(target, idle, vec![buf]);
            }
            return Ok(output);
        }

        // General path: Mask Path Audio Waveform, Audio Spectrum, or zero radius.
        let lines = if radius > 0.0 {
            geometry::lines(params, spec, radius)
        } else {
            Vec::new()
        };
        let blend = spec && params.b(16);

        // Fast path 2: 32x32 tile-binned compute/fragment shader.
        if let Some(tiled) = geometry::tile_bins(&lines, out, radius, reach, blend) {
            let kernel = tiled_kernel(&rt, format)?;
            let output = drawn::output(target, &kernel, out, pixel_scale)?;
            let ring = storage_ring(target.gpu());
            let mut fallback_idle = None;
            let mut fallback_bufs = Vec::new();

            let mut scratch = STAGING.lock();
            pack_f32_arrays(&tiled.segments, 32, &mut scratch);
            let seg_ring = ring.push(target.gpu(), &mut scratch).map(|(_, off)| off);
            let seg_fallback = if seg_ring.is_none() {
                let idle = idle_buffers(target.gpu());
                let buf =
                    take_fallback_buffer(target.gpu(), &idle, &scratch, "audio display segments");
                fallback_idle = Some(idle);
                Some(buf)
            } else {
                None
            };

            pack_u32_slice(&tiled.bins, 8, &mut scratch);
            let bin_ring = ring.push(target.gpu(), &mut scratch).map(|(_, off)| off);
            let bin_fallback = if bin_ring.is_none() {
                let idle = fallback_idle
                    .clone()
                    .unwrap_or_else(|| idle_buffers(target.gpu()));
                let buf =
                    take_fallback_buffer(target.gpu(), &idle, &scratch, "audio display tile bins");
                fallback_idle = Some(idle);
                Some(buf)
            } else {
                None
            };
            if scratch.capacity() > MAX_SCRATCH_CAP {
                *scratch = Vec::new();
            }
            drop(scratch);

            let (seg_buf, seg_off) = match (&seg_fallback, seg_ring) {
                (None, Some(off)) => (&ring.buffer, (off / 32) as u32),
                (Some(buf), _) => (buf, 0u32),
                (None, None) => unreachable!(),
            };
            let (bin_buf, bin_off) = match (&bin_fallback, bin_ring) {
                (None, Some(off)) => (&ring.buffer, (off / 4) as u32),
                (Some(buf), _) => (buf, 0u32),
                (None, None) => unreachable!(),
            };

            let mut w = UniformWriter::with_size(112);
            for (i, r) in [input_rect, out].iter().enumerate() {
                w.i32s(i * 16, &[r.x0, r.y0, r.x1, r.y1]);
            }
            w.f32s(32, &inner)
                .f32s(48, &outer)
                .f32s(64, &[radius, softness, soft_w, reach])
                .u32(80, u32::from(composite))
                .u32(84, u32::from(blend))
                .u32(88, tiled.tile_cols)
                .u32(92, p.store() as u32)
                .u32(96, u32::from(tiled.uniform_stroke))
                .u32(100, seg_off)
                .u32(104, bin_off);
            let offset = gpu::push_uniform(&rt, &w);
            let resources = [
                Resource::Uniform,
                src_res,
                Resource::Buffer(seg_buf),
                Resource::Buffer(bin_buf),
                Resource::View(&output.view),
            ];
            drawn::run(target, &kernel, &resources, offset, &output, out.size());
            if let Some(buf) = seg_fallback {
                fallback_bufs.push(buf);
            }
            if let Some(buf) = bin_fallback {
                fallback_bufs.push(buf);
            }
            if let Some(idle) = fallback_idle {
                return_buffers(target, idle, fallback_bufs);
            }
            return Ok(output);
        }

        // Fallback: stackless BVH when tile-bin entries exceed budget (e.g. giant thickness).
        let nodes = geometry::bvh_nodes(&lines, reach);
        let kernel = draw_kernel(&rt, format)?;
        let output = drawn::output(target, &kernel, out, pixel_scale)?;
        let mut w = UniformWriter::with_size(96);
        for (i, r) in [input_rect, out].iter().enumerate() {
            w.i32s(i * 16, &[r.x0, r.y0, r.x1, r.y1]);
        }
        w.f32s(32, &inner)
            .f32s(48, &outer)
            .f32(64, radius)
            .f32(68, softness)
            .u32(72, u32::from(composite))
            .u32(76, u32::from(blend))
            .u32(80, nodes.len() as u32)
            .u32(84, p.store() as u32);
        let offset = gpu::push_uniform(&rt, &w);
        let idle = idle_buffers(target.gpu());
        let mut scratch = STAGING.lock();
        pack_f32_arrays(&nodes, 48, &mut scratch);
        let data = take_fallback_buffer(target.gpu(), &idle, &scratch, "audio display geometry");
        if scratch.capacity() > MAX_SCRATCH_CAP {
            *scratch = Vec::new();
        }
        drop(scratch);
        let resources = [
            Resource::Uniform,
            src_res,
            Resource::Buffer(&data),
            Resource::View(&output.view),
        ];
        drawn::run(target, &kernel, &resources, offset, &output, out.size());
        return_buffers(target, idle, vec![data]);
        Ok(output)
    }
}

fn builtin(slug: &str, zh: &str, builder: DefBuilder, fixed: &[u32]) -> Builtin {
    let (mut def, names) = builder.reference_points().build();
    for p in &mut def.params {
        if fixed.contains(&p.id) {
            p.flags.cannot_time_vary = true;
            p.flags.cannot_animate = true;
        }
    }
    rust_builtin((Arc::new(Display(def)), names), slug, zh, &["audio", zh])
}

mod spectrum;
mod waveform;
pub(crate) fn register(registry: &mut crate::Registry) {
    registry.native(
        |rt, format| {
            bae_render::anim::prewarm_audio_analysis();
            line_kernel(rt, format)?;
            tiled_kernel(rt, format)?;
            draw_kernel(rt, format).map(drop)
        },
        [waveform::effect(), spectrum::effect()],
    );
}
