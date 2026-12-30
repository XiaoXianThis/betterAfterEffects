//! GPU time per graph step through timestamp queries, for the timeline's
//! Render Time column only (`Renderer::set_layer_times`). Each drawn step with
//! an owning layer (or root composite distributing across its composited
//! layers) writes a begin/end timestamp pair; results are decoded inside the
//! async readback callback and wake the UI via `request_redraw`.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bae_gpu::wgpu;
use bae_model::PrimPath;

/// Most timestamps per frame (wgpu's query set limit).
const MAX_QUERIES: u32 = 4096;
/// Readback buffers in flight (sized above playback's pipeline depth so
/// pipelined preview frames never starve GPU timestamp slots).
const SLOTS: usize = 6;
/// Sanity cap on a single step's GPU duration (guards against driver/wraparound glitches).
const MAX_STEP_NANOS: f64 = 60.0e9;

const FREE: u8 = 0;
const PENDING: u8 = 1;

/// Per-layer CPU encoding/rasterization and GPU execution times for one frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRenderTime {
    pub layer: PrimPath,
    pub cpu: Duration,
    pub gpu: Duration,
}

impl LayerRenderTime {
    pub fn total(&self) -> Duration {
        self.cpu + self.gpu
    }
}

/// Callback invoked when GPU timestamps finish reading back for a frame, with
/// the composition path and per-layer CPU + GPU render breakdowns.
pub type LayerTimesCallback = Arc<dyn Fn(&PrimPath, &[LayerRenderTime]) + Send + Sync>;

/// Which top-level layer(s) a render-graph step's time belongs to.
#[derive(Clone, Debug)]
pub(crate) enum StepOwner {
    None,
    Layer(PrimPath),
    /// Layers composited together in one pass, weighted by drawn pixel area.
    Composite(Vec<(PrimPath, u64)>),
}

impl StepOwner {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }
}

/// Adds `time` to `out` according to `owner`.
pub(crate) fn add_step_time(
    out: &mut Vec<(PrimPath, Duration)>,
    owner: &StepOwner,
    time: Duration,
) {
    match owner {
        StepOwner::None => {}
        StepOwner::Layer(layer) => add_layer_time(out, layer, time),
        StepOwner::Composite(layers) => {
            let total: u64 = layers.iter().map(|(_, w)| *w).sum();
            if total == 0 {
                return;
            }
            let nanos = time.as_nanos() as f64;
            for (layer, weight) in layers {
                let share =
                    Duration::from_nanos((nanos * (*weight as f64 / total as f64)).round() as u64);
                add_layer_time(out, layer, share);
            }
        }
    }
}

fn add_layer_time(out: &mut Vec<(PrimPath, Duration)>, layer: &PrimPath, time: Duration) {
    match out.iter_mut().find(|(l, _)| l == layer) {
        Some((_, total)) => *total += time,
        None => out.push((layer.clone(), time)),
    }
}

/// Combines per-layer CPU work and GPU execution time into structured entries
/// without dropping layers that only appeared in one of the two lists.
pub(crate) fn merge_layer_breakdown(
    cpu: &[(PrimPath, Duration)],
    gpu: &[(PrimPath, Duration)],
) -> Vec<LayerRenderTime> {
    let mut out: Vec<LayerRenderTime> = cpu
        .iter()
        .map(|(layer, time)| LayerRenderTime {
            layer: layer.clone(),
            cpu: *time,
            gpu: Duration::ZERO,
        })
        .collect();
    for (layer, time) in gpu {
        match out.iter_mut().find(|entry| &entry.layer == layer) {
            Some(entry) => entry.gpu += *time,
            None => out.push(LayerRenderTime {
                layer: layer.clone(),
                cpu: Duration::ZERO,
                gpu: *time,
            }),
        }
    }
    out
}

/// Completed per-layer timings for one rendered frame.
#[derive(Clone, Debug)]
pub(crate) struct GpuLayerSample {
    pub comp: PrimPath,
    /// Pure GPU execution time per layer from hardware timestamp queries.
    pub gpu: Vec<(PrimPath, Duration)>,
    /// Per-layer CPU encoding/plugin + GPU execution breakdown.
    pub breakdown: Vec<LayerRenderTime>,
}

/// Resources for pass-boundary timestamping on devices without
/// `TIMESTAMP_QUERY_INSIDE_ENCODERS` (e.g. Apple Silicon Metal).
///
/// Metal schedules independent compute/render/blit encoders concurrently unless
/// they share a resource hazard. A tiny 1-texel texture→buffer copy from the
/// step's output texture into `guard`, read/written by the stamp compute pass,
/// followed by a 4-byte buffer copy before `resolve_query_set`, enforces strict
/// `step -> end_stamp -> resolve` GPU ordering without stalling the CPU.
struct PassStamper {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    guard: wgpu::Buffer,
}

impl PassStamper {
    fn new(device: &wgpu::Device) -> Self {
        let guard = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bae-render.timestamps.guard"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bae-render.timestamps.stamp"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bae-render.timestamps.stamp"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: guard.as_entire_binding(),
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bae-render.timestamps.stamp"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> guard: array<u32>;\n\
                 @compute @workgroup_size(1) fn stamp() { guard[0] = guard[0] + 1u; }"
                    .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bae-render.timestamps.stamp"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bae-render.timestamps.stamp"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("stamp"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            bind_group,
            guard,
        }
    }

    fn depend_on_texture(&self, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC)
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.sample_count() != 1
            || texture.format().block_dimensions() != (1, 1)
            || texture.width() == 0
            || texture.height() == 0
        {
            return;
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.guard,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    fn stamp(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        query: &wgpu::QuerySet,
        index: u32,
        end_of_pass: bool,
    ) {
        let writes = wgpu::ComputePassTimestampWrites {
            query_set: query,
            beginning_of_pass_write_index: (!end_of_pass).then_some(index),
            end_of_pass_write_index: end_of_pass.then_some(index),
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bae-render.timestamp"),
            timestamp_writes: Some(writes),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

struct Slot {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    comp: PrimPath,
    pairs: Vec<StepOwner>,
    cpu_times: Vec<(PrimPath, Duration)>,
    count: u32,
}

/// Timestamp queries and their readback ring.
pub(crate) struct GpuTimer {
    slots: Vec<Slot>,
    /// The slot of the frame being encoded.
    current: Option<usize>,
    /// True when `encoder.write_timestamp` is available (Vulkan / D3D12).
    inside_encoders: bool,
    stamper: Option<PassStamper>,
    /// Monotonic frame sequence number so older slow readbacks never overwrite newer ones.
    next_seq: u64,
    /// Last sequence number returned by [`Self::poll_latest`].
    consumed_seq: u64,
    /// Newest completed readback `(seq, sample)`.
    latest: Arc<Mutex<(u64, Option<GpuLayerSample>)>>,
    /// Optional push callback for background workers (e.g. playback).
    callback: Option<LayerTimesCallback>,
}

fn readback(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bae-render.timestamps.readback"),
        size: u64::from(MAX_QUERIES) * 8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn resolve_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bae-render.timestamps.resolve"),
        size: u64::from(MAX_QUERIES) * 8,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn query_set(device: &wgpu::Device) -> wgpu::QuerySet {
    device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bae-render.timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count: MAX_QUERIES,
    })
}

impl GpuTimer {
    /// A timer, when the device supports `TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let inside_encoders = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let stamper = (!inside_encoders).then(|| PassStamper::new(device));
        Some(Self {
            slots: (0..SLOTS)
                .map(|_| Slot {
                    query: query_set(device),
                    resolve: resolve_buffer(device),
                    buffer: readback(device),
                    state: Arc::new(AtomicU8::new(FREE)),
                    comp: PrimPath::root(),
                    pairs: Vec::new(),
                    cpu_times: Vec::new(),
                    count: 0,
                })
                .collect(),
            current: None,
            inside_encoders,
            stamper,
            next_seq: 1,
            consumed_seq: 0,
            latest: Arc::new(Mutex::new((0, None))),
            callback: None,
        })
    }

    /// Whether any timestamp slot is currently awaiting GPU completion or readback.
    pub fn has_pending(&self) -> bool {
        self.slots
            .iter()
            .any(|s| s.state.load(Ordering::Acquire) == PENDING)
    }

    /// Sets or clears the callback invoked whenever GPU timestamps arrive.
    pub fn set_callback(&mut self, callback: Option<LayerTimesCallback>) {
        self.callback = callback;
    }

    /// Starts timing a frame for `comp`; false when every readback slot is
    /// still in flight.
    pub fn begin(&mut self, comp: PrimPath) -> bool {
        self.current = None;
        let Some(slot) = self
            .slots
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == FREE)
        else {
            return false;
        };
        let s = &mut self.slots[slot];
        s.comp = comp;
        s.pairs.clear();
        s.cpu_times.clear();
        s.count = 0;
        self.current = Some(slot);
        true
    }

    fn write_stamp(
        &self,
        slot: usize,
        encoder: &mut wgpu::CommandEncoder,
        index: u32,
        end_of_pass: bool,
    ) {
        let query = &self.slots[slot].query;
        if self.inside_encoders {
            encoder.write_timestamp(query, index);
            return;
        }
        if let Some(stamper) = &self.stamper {
            stamper.stamp(encoder, query, index, end_of_pass);
        }
    }

    /// Reserves a timestamp pair for `owner` and returns native
    /// `RenderPassTimestampWrites` so `begin_render_pass` records start/end
    /// timestamps directly on the pass (zero extra compute passes, zero copies,
    /// and strict hardware ordering on Apple Silicon Metal).
    pub fn render_pass_writes(
        &mut self,
        owner: StepOwner,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if owner.is_none() {
            return None;
        }
        let slot = self.current?;
        let pair = self.slots[slot].pairs.len() as u32;
        if (pair + 1) * 2 > MAX_QUERIES {
            return None;
        }
        self.slots[slot].pairs.push(owner);
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.slots[slot].query,
            beginning_of_pass_write_index: Some(pair * 2),
            end_of_pass_write_index: Some(pair * 2 + 1),
        })
    }

    /// Reserves a timestamp pair for `owner` and writes its start stamp.
    pub fn begin_step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        owner: StepOwner,
    ) -> Option<u32> {
        if owner.is_none() {
            return None;
        }
        let slot = self.current?;
        let pair = self.slots[slot].pairs.len() as u32;
        if (pair + 1) * 2 > MAX_QUERIES {
            return None;
        }
        self.slots[slot].pairs.push(owner);
        self.write_stamp(slot, encoder, pair * 2, false);
        Some(pair)
    }

    /// Writes the end stamp for `pair` returned by [`Self::begin_step`],
    /// ordering it after `output_texture` on pass-boundary devices (Metal).
    pub fn end_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pair: u32,
        output_texture: Option<&wgpu::Texture>,
    ) {
        let Some(slot) = self.current else { return };
        if let (Some(stamper), Some(tex)) = (&self.stamper, output_texture) {
            stamper.depend_on_texture(encoder, tex);
        }
        self.write_stamp(slot, encoder, pair * 2 + 1, true);
    }

    /// Records the frame's CPU layer times ahead of submission.
    ///
    /// On devices with `TIMESTAMP_QUERY_INSIDE_ENCODERS` (Vulkan / D3D12) the
    /// resolve and copy are encoded directly into `encoder`; on pass-boundary
    /// devices (Apple Silicon Metal) they are submitted in a separate follow-up
    /// command buffer in [`Self::submitted`] so `resolveCounters` never races
    /// with the frame's own `MTLCounterSampleBuffer` writes.
    pub fn finish(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        output_texture: Option<&wgpu::Texture>,
        cpu_times: Vec<(PrimPath, Duration)>,
    ) {
        let Some(slot) = self.current else { return };
        let count = self.slots[slot].pairs.len() as u32 * 2;
        if count == 0 {
            self.current = None;
            return;
        }
        let s = &mut self.slots[slot];
        if self.inside_encoders {
            encoder.resolve_query_set(&s.query, 0..count, &s.resolve, 0);
            encoder.copy_buffer_to_buffer(&s.resolve, 0, &s.buffer, 0, u64::from(count) * 8);
        } else if let (Some(stamper), Some(tex)) = (&self.stamper, output_texture) {
            stamper.depend_on_texture(encoder, tex);
        }
        s.cpu_times = cpu_times;
        s.count = count;
    }

    /// After the frame's submission: on pass-boundary devices (Metal), defers
    /// `resolve_query_set` until `on_submitted_work_done` confirms every render
    /// and compute pass of the frame has retired its hardware counter writes,
    /// then maps the readback buffer asynchronously and wakes the UI.
    pub fn submitted(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, period_ns: f32) {
        let Some(slot) = self.current.take() else {
            return;
        };
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let s = &mut self.slots[slot];
        let count = s.count;
        if count == 0 {
            return;
        }
        let comp = s.comp.clone();
        let pairs = std::mem::take(&mut s.pairs);
        let cpu_times = std::mem::take(&mut s.cpu_times);
        s.state.store(PENDING, Ordering::Release);
        let state = s.state.clone();
        let buffer = s.buffer.clone();
        let latest = self.latest.clone();
        let callback = self.callback.clone();
        let byte_len = u64::from(count) * 8;
        let period = f64::from(period_ns);
        let start_readback = move || {
            let map_buf = buffer.clone();
            buffer
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let sample = if r.is_ok() {
                        let ticks: Option<Vec<u64>> = map_buf
                            .slice(..byte_len)
                            .get_mapped_range()
                            .ok()
                            .map(|data| {
                                data.as_chunks::<8>()
                                    .0
                                    .iter()
                                    .map(|b| u64::from_le_bytes(*b))
                                    .collect()
                            });
                        map_buf.unmap();
                        ticks.map(|ticks| {
                            let mut gpu = Vec::new();
                            for (owner, &[start, end]) in pairs.iter().zip(ticks.as_chunks::<2>().0)
                            {
                                let dur = if start == u64::MAX || end == u64::MAX || end <= start {
                                    Duration::ZERO
                                } else {
                                    let ns = (end - start) as f64 * period;
                                    if ns.is_finite() && ns <= MAX_STEP_NANOS {
                                        Duration::from_nanos(ns as u64)
                                    } else {
                                        Duration::ZERO
                                    }
                                };
                                add_step_time(&mut gpu, owner, dur);
                            }
                            let breakdown = merge_layer_breakdown(&cpu_times, &gpu);
                            GpuLayerSample {
                                comp,
                                gpu,
                                breakdown,
                            }
                        })
                    } else {
                        None
                    };
                    state.store(FREE, Ordering::Release);
                    if let Some(sample) = sample {
                        let stored = {
                            let mut guard = latest.lock().unwrap_or_else(|e| e.into_inner());
                            if seq > guard.0 {
                                *guard = (seq, Some(sample.clone()));
                                true
                            } else {
                                false
                            }
                        };
                        if let Some(cb) = callback {
                            cb(&sample.comp, &sample.breakdown);
                        }
                        if stored {
                            bae_gpu::warm_up::request_redraw();
                        }
                    }
                });
        };
        if self.inside_encoders {
            start_readback();
            queue.on_submitted_work_done(bae_gpu::warm_up::request_redraw);
        } else {
            // On Apple Silicon Metal, `MTLCounterSampleBuffer` writes from
            // `RenderPassTimestampWrites` are not hazard-tracked against a
            // subsequent blit `resolveCounters:` command buffer. Submitting the
            // resolve pass inside `on_submitted_work_done` guarantees every
            // render/compute pass in the frame has retired before resolving.
            let device = device.clone();
            let queue_cb = queue.clone();
            let query = s.query.clone();
            let resolve = s.resolve.clone();
            let dst = s.buffer.clone();
            queue.on_submitted_work_done(move || {
                let mut resolve_encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("bae-render.timestamps.resolve"),
                    });
                resolve_encoder.resolve_query_set(&query, 0..count, &resolve, 0);
                resolve_encoder.copy_buffer_to_buffer(&resolve, 0, &dst, 0, byte_len);
                queue_cb.submit([resolve_encoder.finish()]);
                start_readback();
                queue_cb.on_submitted_work_done(bae_gpu::warm_up::request_redraw);
            });
        }
    }

    /// Polls pending readbacks without blocking and returns the newest unread
    /// GPU timing sample, if one arrived since the last call.
    pub fn poll_latest(&mut self, device: &wgpu::Device) -> Option<GpuLayerSample> {
        if self
            .slots
            .iter()
            .any(|s| s.state.load(Ordering::Acquire) == PENDING)
        {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let guard = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0 > self.consumed_seq {
            self.consumed_seq = guard.0;
            guard.1.clone()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LayerContent, RenderComp, RenderLayer, RenderRequest, Renderer};
    use bae_model::{FrameRate, Time};

    #[test]
    fn gpu_timer_multi_frame_separate_resolve_measures_gpu_time() {
        let Some(gpu) = bae_gpu::testing::shared_context() else {
            return;
        };
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return;
        }
        let mut renderer = Renderer::new(gpu.clone());
        renderer.set_layer_times(true);

        let comp_path = PrimPath::new("/comp").unwrap();
        let layer_a = PrimPath::new("/comp/layers/solid_a").unwrap();
        let layer_b = PrimPath::new("/comp/layers/solid_b").unwrap();
        // In AE layer order index 0 is on top: keep solid_a semi-transparent so
        // solid_b beneath it is not occluded by opaque-layer culling.
        let mut a = RenderLayer::new(
            layer_a.clone(),
            LayerContent::Solid {
                color: [1.0, 0.2, 0.2, 0.5],
                width: 1920,
                height: 1080,
            },
        );
        a.transform = glam::DAffine2::IDENTITY;
        let mut b = RenderLayer::new(
            layer_b.clone(),
            LayerContent::Solid {
                color: [0.2, 0.4, 1.0, 1.0],
                width: 1920,
                height: 1080,
            },
        );
        b.transform = glam::DAffine2::IDENTITY;
        let mut comp = RenderComp::new(comp_path.clone(), 1920, 1080);
        comp.frame_rate = FrameRate::from_fps(30.0);
        comp.time = Time::ZERO;
        comp.layers = vec![a, b];

        // Warm up pipelines on frame 0, then measure 20 consecutive frames to
        // verify native RenderPassTimestampWrites never drops to 0ns on Metal.
        let _ = renderer
            .render_frame(&comp, &RenderRequest::full())
            .expect("warmup render");
        renderer.wait_idle().expect("warmup idle");
        let _ = renderer.poll_layer_times();

        for f in 1..=20 {
            comp.time = Time::from_seconds(f as f64 / 30.0);
            comp.layers[0].opacity = 0.2 + 0.03 * f as f32;
            let frame = renderer
                .render_frame(&comp, &RenderRequest::full())
                .expect("render");
            assert!(!frame.layer_times.is_empty(), "CPU layer times populated");

            renderer.wait_idle().expect("wait idle");
            let (measured_comp, combined) = renderer
                .poll_layer_times()
                .expect("GPU timestamp readback should land after wait_idle");
            eprintln!(
                "frame {f}: cpu={:?}, gpu={:?}, combined={combined:?}",
                frame.layer_times,
                renderer.gpu_times_for_test()
            );
            assert_eq!(measured_comp, comp_path);
            assert!(
                combined.iter().any(|(p, _)| *p == layer_a),
                "layer_a missing: {combined:?}"
            );
            assert!(
                combined.iter().any(|(p, _)| *p == layer_b),
                "layer_b missing: {combined:?}"
            );
            let gpu_sum: Duration = renderer.gpu_times_for_test().iter().map(|(_, d)| *d).sum();
            let sum: Duration = combined.iter().map(|(_, d)| *d).sum();
            assert!(
                gpu_sum > Duration::ZERO,
                "frame {f}: expected positive GPU hardware timestamp duration on Metal, got {:?}",
                renderer.gpu_times_for_test()
            );
            assert!(
                gpu_sum < Duration::from_secs(1),
                "unexpectedly large GPU duration: {gpu_sum:?}"
            );
            assert!(
                sum >= gpu_sum,
                "expected combined >= gpu, got combined={combined:?}, gpu={:?}",
                renderer.gpu_times_for_test()
            );
        }
    }
}
