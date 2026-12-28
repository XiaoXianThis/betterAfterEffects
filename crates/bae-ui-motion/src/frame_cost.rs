//! How long the newest frame took to render, GPU included, reported by
//! whichever renderer drew it (live edits, playback and scrub frames, the
//! viewer's own frames). Fast Previews ▸ Adaptive Resolution picks the
//! viewer's resolution from the pixel-dependent render part (`took`), while
//! the Timeline footer's Frame Render Time reports the full end-to-end time
//! (`eval + took`).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bae_gpu::GpuContext;

/// One rendered frame's cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cost {
    /// Its resolution factors multiplied: 1 at Full, 4 at Half.
    pub scale: u32,
    /// Render + GPU completion duration (scales with resolution).
    pub took: Duration,
    /// Expression / animation evaluation duration (resolution-independent).
    pub eval: Duration,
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
        *self.0.lock().unwrap() = Some(Cost {
            scale: resolution[0].max(1) * resolution[1].max(1),
            took,
            eval,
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
