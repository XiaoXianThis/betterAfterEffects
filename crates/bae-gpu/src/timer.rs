//! GPU timing with timestamp queries.
//!
//! ```no_run
//! # fn demo(ctx: &bae_gpu::GpuContext, texture_view: &bae_gpu::wgpu::TextureView) {
//! use bae_gpu::timer::GpuTimer;
//! let Some(mut timer) = GpuTimer::new(ctx, 16) else { return }; // unsupported
//! let mut encoder = ctx.device().create_command_encoder(&Default::default());
//! let scope = timer.scope("composite").unwrap();
//! {
//!     let _pass = encoder.begin_render_pass(&bae_gpu::wgpu::RenderPassDescriptor {
//!         timestamp_writes: Some(timer.render_pass_writes(scope)),
//!         ..Default::default()
//!     });
//! }
//! timer.resolve(&mut encoder);
//! ctx.queue().submit([encoder.finish()]);
//! for sample in timer.read(ctx).unwrap() {
//!     println!("{}: {:.3} ms", sample.label, sample.millis());
//! }
//! # }
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use crate::context::{GpuContext, GpuError};

/// A begin/end timestamp pair reserved with [`GpuTimer::scope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimerScope {
    index: u32,
}

impl TimerScope {
    fn begin(self) -> u32 {
        self.index * 2
    }

    fn end(self) -> u32 {
        self.index * 2 + 1
    }
}

/// A measured scope.
#[derive(Debug, Clone, PartialEq)]
pub struct TimerSample {
    /// Label given to [`GpuTimer::scope`].
    pub label: Arc<str>,
    /// GPU time between the begin and end timestamps.
    pub duration: Duration,
}

impl TimerSample {
    /// Duration in milliseconds.
    pub fn millis(&self) -> f64 {
        self.duration.as_secs_f64() * 1000.0
    }
}

/// Measures GPU time of passes (always, when `TIMESTAMP_QUERY` is enabled) or of
/// arbitrary encoder ranges (when `TIMESTAMP_QUERY_INSIDE_ENCODERS` is enabled).
/// One timer serves one frame at a time: reserve scopes, record, [`Self::resolve`],
/// submit, [`Self::read`], then [`Self::reset`] for the next frame.
pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    capacity: u32,
    labels: Vec<Arc<str>>,
    period_ns: f64,
    inside_encoders: bool,
}

impl std::fmt::Debug for GpuTimer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTimer")
            .field("capacity", &self.capacity)
            .field("used", &self.labels.len())
            .field("inside_encoders", &self.inside_encoders)
            .finish_non_exhaustive()
    }
}

impl GpuTimer {
    /// Creates a timer for up to `max_scopes` scopes per frame, or `None` when the
    /// device has no timestamp support.
    pub fn new(ctx: &GpuContext, max_scopes: u32) -> Option<Self> {
        if !ctx.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let capacity = max_scopes.clamp(1, wgpu::QUERY_SET_MAX_QUERIES / 2);
        let count = capacity * 2;
        let device = ctx.device();
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bae.timer.queries"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let size = u64::from(count) * wgpu::QUERY_SIZE as u64;
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bae.timer.resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bae.timer.readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some(Self {
            query_set,
            resolve_buffer,
            readback_buffer,
            capacity,
            labels: Vec::new(),
            period_ns: f64::from(ctx.queue().get_timestamp_period()),
            inside_encoders: ctx
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
        })
    }

    /// `true` if [`Self::write_begin`] / [`Self::write_end`] work (timestamps
    /// anywhere in an encoder, not only on pass boundaries).
    pub fn supports_encoder_timestamps(&self) -> bool {
        self.inside_encoders
    }

    /// Reserves a scope, or `None` when the timer is full.
    pub fn scope(&mut self, label: impl Into<Arc<str>>) -> Option<TimerScope> {
        let index = u32::try_from(self.labels.len()).ok()?;
        if index >= self.capacity {
            return None;
        }
        self.labels.push(label.into());
        Some(TimerScope { index })
    }

    /// Timestamp writes measuring a whole render pass.
    pub fn render_pass_writes(&self, scope: TimerScope) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(scope.begin()),
            end_of_pass_write_index: Some(scope.end()),
        }
    }

    /// Timestamp writes measuring a whole compute pass.
    pub fn compute_pass_writes(&self, scope: TimerScope) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(scope.begin()),
            end_of_pass_write_index: Some(scope.end()),
        }
    }

    /// Writes the begin timestamp of `scope` into `encoder` (outside passes).
    /// Returns `false` (and writes nothing) without encoder timestamp support.
    pub fn write_begin(&self, encoder: &mut wgpu::CommandEncoder, scope: TimerScope) -> bool {
        if self.inside_encoders {
            encoder.write_timestamp(&self.query_set, scope.begin());
        }
        self.inside_encoders
    }

    /// Writes the end timestamp of `scope`; see [`Self::write_begin`].
    pub fn write_end(&self, encoder: &mut wgpu::CommandEncoder, scope: TimerScope) -> bool {
        if self.inside_encoders {
            encoder.write_timestamp(&self.query_set, scope.end());
        }
        self.inside_encoders
    }

    /// Resolves the used queries into the readback buffer. Record after all
    /// measured work, in the last encoder submitted for the frame.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let used = self.used_queries();
        if used == 0 {
            return;
        }
        encoder.resolve_query_set(&self.query_set, 0..used, &self.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(
            &self.resolve_buffer,
            0,
            &self.readback_buffer,
            0,
            Some(u64::from(used) * wgpu::QUERY_SIZE as u64),
        );
    }

    /// Reads the results after the encoder with [`Self::resolve`] was submitted.
    /// Blocks until the GPU finished that work. Scopes whose timestamps were never
    /// written report zero.
    pub fn read(&self, ctx: &GpuContext) -> Result<Vec<TimerSample>, GpuError> {
        let used = self.used_queries();
        if used == 0 {
            return Ok(Vec::new());
        }
        let byte_len = u64::from(used) * wgpu::QUERY_SIZE as u64;
        let (tx, rx) = mpsc::channel();
        self.readback_buffer
            .map_async(wgpu::MapMode::Read, ..byte_len, move |result| {
                let _ = tx.send(result);
            });
        ctx.device().poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()
            .map_err(|_| GpuError::Map("map callback dropped".into()))?
            .map_err(|e| GpuError::Map(e.to_string()))?;
        let ticks: Vec<u64> = {
            let view = self
                .readback_buffer
                .get_mapped_range(..byte_len)
                .map_err(|e| GpuError::Map(e.to_string()))?;
            view.as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| u64::from_le_bytes(*chunk))
                .collect()
        };
        self.readback_buffer.unmap();
        Ok(self
            .labels
            .iter()
            .enumerate()
            .map(|(i, label)| {
                let begin = ticks[i * 2];
                let end = ticks[i * 2 + 1];
                let nanos = end.saturating_sub(begin) as f64 * self.period_ns;
                TimerSample {
                    label: label.clone(),
                    duration: Duration::from_nanos(nanos as u64),
                }
            })
            .collect())
    }

    /// Forgets all scopes so the timer can be reused for the next frame.
    pub fn reset(&mut self) {
        self.labels.clear();
    }

    fn used_queries(&self) -> u32 {
        // `labels.len() <= capacity <= QUERY_SET_MAX_QUERIES / 2`, so this fits.
        self.labels.len() as u32 * 2
    }
}

/// Sanity cap on a single frame's GPU timestamp duration (guards against driver/wraparound glitches).
const MAX_FRAME_NANOS: f64 = 60.0e9;

/// Reusable compute-stamp + hazard-guard resources cached once per [`GpuContext`]
/// for pass-boundary devices without `TIMESTAMP_QUERY_INSIDE_ENCODERS` (Metal).
pub(crate) struct FrameClockStamp {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    guard: wgpu::Buffer,
    guard_dst: wgpu::Buffer,
}

impl FrameClockStamp {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let guard = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bae.frame-clock.guard"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let guard_dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bae.frame-clock.guard_dst"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bae.frame-clock.stamp"),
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
            label: Some("bae.frame-clock.stamp"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: guard.as_entire_binding(),
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bae.frame-clock.stamp"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> guard: array<u32>;\n\
                 @compute @workgroup_size(1) fn stamp() { guard[0] = guard[0] + 1u; }"
                    .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bae.frame-clock.stamp"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bae.frame-clock.stamp"),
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
            guard_dst,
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

    fn stamp(&self, encoder: &mut wgpu::CommandEncoder, queries: &wgpu::QuerySet, index: u32) {
        let writes = wgpu::ComputePassTimestampWrites {
            query_set: queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(index),
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bae.frame-clock"),
            timestamp_writes: Some(writes),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    fn barrier_before_resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.guard, 0, &self.guard_dst, 0, 4);
    }
}

/// Number of pooled [`FrameClock`] slots kept on [`GpuContext`] so steady-state
/// playback performs zero per-frame GPU query/buffer allocations.
const CLOCK_POOL_SLOTS: usize = 6;
const SLOT_FREE: u8 = 0;
const SLOT_IN_USE: u8 = 1;

struct FrameClockSlot {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    state: AtomicU8,
}

/// Reusable ring of timestamp query sets and readback buffers for [`FrameClock`].
pub(crate) struct FrameClockPool {
    slots: Vec<Arc<FrameClockSlot>>,
    cursor: AtomicUsize,
}

impl FrameClockPool {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let size = 2 * wgpu::QUERY_SIZE as u64;
        let slots = (0..CLOCK_POOL_SLOTS)
            .map(|_| {
                Arc::new(FrameClockSlot {
                    queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("bae.frame-clock"),
                        ty: wgpu::QueryType::Timestamp,
                        count: 2,
                    }),
                    resolve: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("bae.frame-clock.resolve"),
                        size,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    read: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("bae.frame-clock.read"),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: AtomicU8::new(SLOT_FREE),
                })
            })
            .collect();
        Self {
            slots,
            cursor: AtomicUsize::new(0),
        }
    }

    fn acquire(&self) -> Option<Arc<FrameClockSlot>> {
        let len = self.slots.len();
        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % len;
        for offset in 0..len {
            let slot = &self.slots[(start + offset) % len];
            if slot
                .state
                .compare_exchange(SLOT_FREE, SLOT_IN_USE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(Arc::clone(slot));
            }
        }
        None
    }
}

/// The GPU time of a stretch of submissions on the queue, read without
/// waiting: [`Self::start`] submits a pass that stamps the time before them,
/// [`Self::stop`] (or [`Self::stop_after`]) one that stamps it after and hands
/// the difference to a callback once the GPU has finished. Unlike timing on the
/// CPU it does not count the time the work waited in the queue, nor how late
/// the completion was noticed.
pub struct FrameClock {
    slot: Option<Arc<FrameClockSlot>>,
    period_ns: f64,
    inside_encoders: bool,
}

impl Drop for FrameClock {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            slot.state.store(SLOT_FREE, Ordering::Release);
        }
    }
}

impl FrameClock {
    /// Stamps the start; `None` without timestamp support or when every pooled
    /// readback slot is still in flight.
    pub fn start(ctx: &GpuContext) -> Option<Self> {
        if !ctx.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let slot = ctx.frame_clock_pool().acquire()?;
        let inside_encoders = ctx
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let mut encoder = ctx.device().create_command_encoder(&Default::default());
        if inside_encoders {
            encoder.write_timestamp(&slot.queries, 0);
        } else {
            ctx.frame_clock_stamp()
                .stamp(&mut encoder, &slot.queries, 0);
        }
        ctx.queue().submit([encoder.finish()]);
        Some(Self {
            slot: Some(slot),
            period_ns: f64::from(ctx.queue().get_timestamp_period()),
            inside_encoders,
        })
    }

    /// Stamps the end and calls `done` with the GPU time in between when the
    /// stamps are read back (a later device poll).
    pub fn stop(self, ctx: &GpuContext, done: impl FnOnce(Duration) + Send + 'static) {
        self.stop_after(ctx, None, done);
    }

    /// Like [`Self::stop`], additionally ordering the end stamp after all GPU
    /// writes to `texture` so pass-boundary GPUs (Apple Silicon Metal) cannot
    /// schedule the end compute pass concurrently with the frame's render pass.
    pub fn stop_after(
        mut self,
        ctx: &GpuContext,
        texture: Option<&wgpu::Texture>,
        done: impl FnOnce(Duration) + Send + 'static,
    ) {
        let Some(slot) = self.slot.take() else {
            return;
        };
        let device = ctx.device();
        let size = 2 * wgpu::QUERY_SIZE as u64;
        if self.inside_encoders {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.write_timestamp(&slot.queries, 1);
            encoder.resolve_query_set(&slot.queries, 0..2, &slot.resolve, 0);
            encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.read, 0, size);
            ctx.queue().submit([encoder.finish()]);
        } else {
            let stamper = ctx.frame_clock_stamp();
            let mut stamp_encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bae.frame-clock.stop"),
                });
            if let Some(tex) = texture {
                stamper.depend_on_texture(&mut stamp_encoder, tex);
            }
            stamper.stamp(&mut stamp_encoder, &slot.queries, 1);
            // Submit `resolve_query_set` in a separate command buffer so Metal's
            // `resolveCounters` never races with the stamp pass's counter write.
            let mut resolve_encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bae.frame-clock.resolve"),
                });
            stamper.barrier_before_resolve(&mut resolve_encoder);
            resolve_encoder.resolve_query_set(&slot.queries, 0..2, &slot.resolve, 0);
            resolve_encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.read, 0, size);
            ctx.queue()
                .submit([stamp_encoder.finish(), resolve_encoder.finish()]);
        }
        let period = self.period_ns;
        let read_slot = Arc::clone(&slot);
        slot.read
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |mapped| {
                // Unreadable or invalid stamps (lost device / driver glitch) count as zero.
                let ns = mapped
                    .ok()
                    .and_then(|()| {
                        let stamps: [u64; 2] = {
                            let bytes = read_slot.read.slice(..).get_mapped_range().ok()?;
                            let word = |i: usize| {
                                u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
                            };
                            [word(0), word(1)]
                        };
                        read_slot.read.unmap();
                        let (start, end) = (stamps[0], stamps[1]);
                        if start == u64::MAX || end == u64::MAX || end <= start {
                            return Some(0.0);
                        }
                        let ns = (end - start) as f64 * period;
                        Some(if ns.is_finite() && ns <= MAX_FRAME_NANOS {
                            ns
                        } else {
                            0.0
                        })
                    })
                    .unwrap_or(0.0);
                read_slot.state.store(SLOT_FREE, Ordering::Release);
                done(Duration::from_nanos(ns as u64));
            });
    }
}
