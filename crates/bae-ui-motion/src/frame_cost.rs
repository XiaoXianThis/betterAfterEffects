//! How long the newest frame took to render, GPU included, reported by
//! whichever renderer drew it (live edits, playback and scrub frames, the
//! viewer's own frames). Fast Previews ▸ Adaptive Resolution picks the
//! viewer's resolution from the pixel-dependent render part (`took`), while
//! the Timeline footer's Frame Render Time reports the full end-to-end time
//! (`eval + took`).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bae_gpu::GpuContext;
use bae_model::PrimPath;

/// Per-layer evaluation-stage timings captured during comp evaluation and
/// conversion (main frame expressions, motion-blur shutter samples, and
/// layer conversion/audio prep).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LayerEvalTiming {
    pub layer: PrimPath,
    /// Main-frame expression & keyframe evaluation.
    pub eval: Duration,
    /// Motion-blur shutter sub-frame expression/keyframe evaluation.
    pub shutter_eval: Duration,
    /// Layer conversion & effect prep (Audio Waveform/Spectrum, vector/text prep).
    pub prep: Duration,
}

impl LayerEvalTiming {
    pub fn total(&self) -> Duration {
        self.eval + self.shutter_eval + self.prep
    }
}

/// Evaluation-stage totals for one frame (`eval + shutter_eval + prep`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EvalBreakdown {
    pub eval: Duration,
    pub shutter_eval: Duration,
    pub shutter_samples: u32,
    pub prep: Duration,
}

impl EvalBreakdown {
    pub fn total(&self) -> Duration {
        self.eval + self.shutter_eval + self.prep
    }
}

/// Complete additive breakdown of one frame's render time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameTimingBreakdown {
    /// Main-frame expression & animation evaluation.
    pub eval: Duration,
    /// Motion-blur shutter sub-frame evaluation across all shutter samples.
    pub shutter_eval: Duration,
    /// Number of motion-blur shutter samples evaluated for this frame.
    pub shutter_samples: u32,
    /// Layer conversion & effect prep (Audio Waveform/Spectrum, content prep).
    pub prep: Duration,
    /// Render graph planning.
    pub plan: Duration,
    /// CPU render encoding, vector rasterization, and plugin work.
    pub render_cpu: Duration,
    /// End-to-end GPU execution (`FrameClock`).
    pub render_gpu: Duration,
}

impl FrameTimingBreakdown {
    pub fn eval_total(&self) -> Duration {
        self.eval + self.shutter_eval + self.prep
    }

    pub fn render_total(&self) -> Duration {
        self.plan + self.render_cpu + self.render_gpu
    }

    pub fn total(&self) -> Duration {
        self.eval_total() + self.render_total()
    }
}

/// Complete additive breakdown of one layer's render time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerTimingBreakdown {
    /// Main-frame expression & keyframe evaluation.
    pub eval: Duration,
    /// Motion-blur shutter sub-frame evaluation attributed to this layer.
    pub shutter_eval: Duration,
    /// Layer conversion & effect prep (Audio Waveform/Spectrum, content prep).
    pub prep: Duration,
    /// CPU-side render encoding, vector rasterization, and plugin work.
    pub render_cpu: Duration,
    /// Hardware GPU execution time from timestamp queries.
    pub render_gpu: Duration,
}

impl LayerTimingBreakdown {
    pub fn total(&self) -> Duration {
        self.eval + self.shutter_eval + self.prep + self.render_cpu + self.render_gpu
    }

    /// Short i18n key naming the dominant cost stage for this layer.
    pub fn dominant_stage_key(&self) -> &'static str {
        let stages = [
            (self.eval, "Expressions"),
            (self.shutter_eval, "Motion Blur"),
            (self.prep, "Layer Prep"),
            (self.render_cpu, "CPU Raster"),
            (self.render_gpu, "GPU"),
        ];
        stages
            .into_iter()
            .max_by_key(|(d, _)| *d)
            .filter(|(d, _)| !d.is_zero())
            .map_or("GPU", |(_, label)| label)
    }
}

/// One rendered frame's cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cost {
    /// Its resolution factors multiplied: 1 at Full, 4 at Half.
    pub scale: u32,
    /// Render + GPU completion duration (scales with resolution).
    pub took: Duration,
    /// Expression / animation evaluation duration (resolution-independent).
    pub eval: Duration,
    /// Detailed stage breakdown (`breakdown.total() == self.total()`).
    pub breakdown: FrameTimingBreakdown,
    /// When it was reported.
    pub at: Instant,
}

impl Cost {
    /// The render cost at Full resolution, assuming it grows with the pixel count.
    /// Excludes resolution-independent expression evaluation time so Adaptive
    /// Resolution does not downscale needlessly when JS expressions are slow.
    pub fn full(&self) -> Duration {
        self.took * self.scale
    }

    /// Total frame production time (expression evaluation + CPU/GPU rendering).
    pub fn total(&self) -> Duration {
        self.eval + self.took
    }
}

/// The newest cost a renderer reported, until it is taken.
#[derive(Clone, Default)]
pub(crate) struct FrameCost(Arc<Mutex<Option<Cost>>>);

impl FrameCost {
    pub fn record_with_eval(&self, resolution: [u32; 2], took: Duration, eval: Duration) {
        self.record_breakdown(
            resolution,
            FrameTimingBreakdown {
                eval,
                render_gpu: took,
                ..FrameTimingBreakdown::default()
            },
        );
    }

    pub fn record_breakdown(&self, resolution: [u32; 2], breakdown: FrameTimingBreakdown) {
        *self.0.lock().unwrap() = Some(Cost {
            scale: resolution[0].max(1) * resolution[1].max(1),
            took: breakdown.render_total(),
            eval: breakdown.eval_total(),
            breakdown,
            at: Instant::now(),
        });
    }

    /// Records the time from `started` until the GPU finished everything
    /// submitted so far, plus resolution-independent `eval` time, and wakes
    /// the UI once complete so the Frame Render Time footer refreshes even on
    /// an idle single frame.
    pub fn record_when_done_with_eval(
        &self,
        gpu: &GpuContext,
        resolution: [u32; 2],
        started: Instant,
        eval: Duration,
    ) {
        let cost = self.clone();
        gpu.queue().on_submitted_work_done(move || {
            cost.record_with_eval(resolution, started.elapsed(), eval);
            bae_gpu::warm_up::request_redraw();
        });
    }

    pub fn take(&self) -> Option<Cost> {
        self.0.lock().unwrap().take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_total_includes_eval_while_full_scales_only_render_time() {
        let fc = FrameCost::default();
        fc.record_with_eval([2, 2], Duration::from_millis(5), Duration::from_millis(25));
        let cost = fc.take().expect("recorded");
        assert_eq!(cost.scale, 4);
        assert_eq!(cost.full(), Duration::from_millis(20));
        assert_eq!(cost.total(), Duration::from_millis(30));
    }
}
