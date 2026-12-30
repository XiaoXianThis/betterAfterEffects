//! Sample the chosen layer for the two audio-driven Generate effects.
use crate::audio::sample_to_time;
use crate::item_sound::ItemSound;
use crate::{AudioSource, FileAudio, MediaError};
use bae_anim::LayerTiming;
use bae_model::Time;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use symphonia::core::dsp::{complex::Complex, fft::Fft};

pub const RATE: u32 = 44_100;
/// Exact flicks per 44.1 kHz sample (`705_600_000 / 44_100 = 16_000`).
const FLICKS_PER_SAMPLE: i64 = Time::FLICKS_PER_SECOND / RATE as i64;
/// Samples per peak-pyramid summary block.
const PEAK_BLOCK: usize = 32;
/// Minimum sliding history kept in the resampled cache (2 seconds).
const RESAMPLE_HISTORY_SAMPLES: usize = RATE as usize * 2;
/// The largest FFT the spectrum uses (symphonia's own limit, 65536, breaks
/// its table-driven transform).
const LARGEST_FFT: usize = 1 << 15;

#[derive(Clone, Copy, PartialEq)]
struct ResampleKey {
    sound: ItemSound,
    start_time: i64,
    stretch_bits: u64,
    in_point: i64,
    out_point: i64,
    channel: i64,
    phase: i64,
}

impl ResampleKey {
    fn new(sound: ItemSound, timing: LayerTiming, channel: i64, phase: i64) -> Self {
        let ch = match channel {
            2 => 2,
            3 => 3,
            _ => 1,
        };
        Self {
            sound,
            start_time: timing.start_time.0,
            stretch_bits: timing.stretch_percent().to_bits(),
            in_point: timing.in_point.0,
            out_point: timing.out_point.0,
            channel: ch,
            phase,
        }
    }
}

#[derive(Default)]
struct ResampleSlot {
    key: Option<ResampleKey>,
    /// Global 44.1 kHz sample index of `samples[0]`.
    origin: i64,
    /// Resampled mono/channel f32 samples covering `[origin .. origin + samples.len())`.
    samples: Vec<f32>,
    /// Complete 64-sample `[min, max]` blocks starting at `origin`.
    peaks: Vec<[f32; 2]>,
    /// Reusable joined buffer for looped/trimmed `ItemSound::read`.
    joined: Vec<f32>,
}

impl ResampleSlot {
    fn ensure_range(
        &mut self,
        source: &mut FileAudio,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
    ) -> Result<usize, MediaError> {
        let phase = start.0.rem_euclid(FLICKS_PER_SAMPLE);
        let req_start = start.0.div_euclid(FLICKS_PER_SAMPLE);
        let req_end = req_start.saturating_add(count as i64);
        let key = ResampleKey::new(sound, timing, channel, phase);

        let cur_end = self.origin.saturating_add(self.samples.len() as i64);
        // Reuse when the requested window overlaps or lies within a short forward hop (~90 ms).
        let max_forward_gap = 4096_i64;
        let can_reuse = self.key == Some(key)
            && !self.samples.is_empty()
            && req_start >= self.origin
            && req_start <= cur_end.saturating_add(max_forward_gap);

        if !can_reuse {
            self.key = Some(key);
            self.origin = req_start;
            self.samples.clear();
            self.peaks.clear();
            fill_resampled_range(
                source,
                sound,
                timing,
                phase,
                channel,
                req_start,
                count,
                &mut self.samples,
                &mut self.joined,
            )?;
            self.update_peaks();
            return Ok(0);
        }

        if req_end > cur_end {
            let append_count = (req_end - cur_end) as usize;
            fill_resampled_range(
                source,
                sound,
                timing,
                phase,
                channel,
                cur_end,
                append_count,
                &mut self.samples,
                &mut self.joined,
            )?;
            self.update_peaks();
        }

        // Compact only past 2x the retained history budget so draining stays amortized O(1).
        let history = RESAMPLE_HISTORY_SAMPLES.max(count);
        if self.samples.len() > history.saturating_mul(2).saturating_add(4096) {
            let keep_from = req_start.min(req_end.saturating_sub(history as i64));
            let drop_blocks = (keep_from.saturating_sub(self.origin).max(0) as usize) / PEAK_BLOCK;
            if drop_blocks > 0 && drop_blocks <= self.peaks.len() {
                let drop_samples = drop_blocks * PEAK_BLOCK;
                self.samples.drain(..drop_samples);
                self.peaks.drain(..drop_blocks);
                self.origin += drop_samples as i64;
            }
        }

        Ok((req_start - self.origin) as usize)
    }

    fn update_peaks(&mut self) {
        let complete = self.samples.len() / PEAK_BLOCK;
        if complete <= self.peaks.len() {
            return;
        }
        self.peaks.reserve(complete - self.peaks.len());
        for b in self.peaks.len()..complete {
            let slice = &self.samples[b * PEAK_BLOCK..(b + 1) * PEAK_BLOCK];
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in slice {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            self.peaks.push([lo, hi]);
        }
    }

    fn waveform_at(&self, rel_start: usize, count: usize, points: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(points * 2);
        if count == 0 {
            out.resize(points * 2, 0.0);
            return out;
        }
        let last = count.saturating_sub(1);
        let samples = &self.samples;
        let peaks = &self.peaks;
        for j in 0..points {
            let a = rel_start + j * last / points;
            let b = rel_start + ((j + 1) * last / points).max(j * last / points);
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            let first_blk = a.div_ceil(PEAK_BLOCK);
            let last_blk = ((b + 1) / PEAK_BLOCK).min(peaks.len());
            if first_blk < last_blk {
                for &v in &samples[a..first_blk * PEAK_BLOCK] {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                for &[p_lo, p_hi] in &peaks[first_blk..last_blk] {
                    lo = lo.min(p_lo);
                    hi = hi.max(p_hi);
                }
                for &v in &samples[last_blk * PEAK_BLOCK..=b] {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            } else {
                for &v in &samples[a..=b] {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            out.push(f64::from(lo));
            out.push(f64::from(hi));
        }
        out
    }
}

/// Two-slot sliding resampled + peak-pyramid cache owned lazily by [`FileAudio`].
/// Two slots keep both alternating phases at 24/120 fps (or stereo L/R dual effects) hot.
#[derive(Default)]
pub(crate) struct ResampleCache {
    slots: [ResampleSlot; 2],
    last_used: usize,
}

impl ResampleCache {
    fn slot_for(
        &mut self,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        channel: i64,
    ) -> &mut ResampleSlot {
        let phase = start.0.rem_euclid(FLICKS_PER_SAMPLE);
        let key = ResampleKey::new(sound, timing, channel, phase);
        let idx = if self.slots[0].key == Some(key) {
            0
        } else if self.slots[1].key == Some(key) {
            1
        } else if self.slots[0].key.is_none() {
            0
        } else if self.slots[1].key.is_none() {
            1
        } else {
            1 - self.last_used
        };
        self.last_used = idx;
        &mut self.slots[idx]
    }
}

fn with_cache<T>(
    source: &mut FileAudio,
    f: impl FnOnce(&mut FileAudio, &mut ResampleCache) -> Result<T, MediaError>,
) -> Result<T, MediaError> {
    let mut cache = source.take_visual_cache();
    let res = f(source, &mut cache);
    source.put_visual_cache(cache);
    res
}

#[allow(clippy::too_many_arguments)]
fn fill_resampled_range(
    source: &mut FileAudio,
    sound: ItemSound,
    timing: LayerTiming,
    phase: i64,
    channel: i64,
    start_idx: i64,
    count: usize,
    out: &mut Vec<f32>,
    joined: &mut Vec<f32>,
) -> Result<(), MediaError> {
    let base_out = out.len();
    out.resize(base_out + count, 0.0);
    if count == 0 {
        return Ok(());
    }
    let own_sr = source.info().sample_rate;
    let ch = usize::from(source.info().channels);
    if own_sr == 0 || ch == 0 {
        return Ok(());
    }

    // Active range [a, b_excl) within 0..count computed in O(1).
    let (in_pt, out_pt) = if timing.in_point <= timing.out_point {
        (timing.in_point.0, timing.out_point.0)
    } else {
        (timing.out_point.0, timing.in_point.0)
    };
    let t0 = i128::from(start_idx) * i128::from(FLICKS_PER_SAMPLE) + i128::from(phase);
    let step_flicks = i128::from(FLICKS_PER_SAMPLE);
    let a_i = (i128::from(in_pt) - t0 + step_flicks - 1).div_euclid(step_flicks);
    let b_i = (i128::from(out_pt) - t0 - 1).div_euclid(step_flicks) + 1;
    let a = a_i.clamp(0, count as i128) as usize;
    let b_excl = b_i.clamp(a as i128, count as i128) as usize;
    if a >= b_excl {
        return Ok(());
    }

    let sr = f64::from(own_sr);
    let time_of = |j: usize| Time((t0 + j as i128 * step_flicks) as i64);
    let pos_of = |j: usize| timing.layer_time(time_of(j)).as_seconds() * sr;
    let x = pos_of(a);
    let y = pos_of(b_excl - 1);
    if x.max(y) < 0.0 {
        return Ok(());
    }
    let first = x.min(y).max(0.0).floor() as u64;
    let needed = x.max(y).floor() as u64 - first + 2;
    let pcm = sound.read(source, joined, first, needed)?;
    let frames = pcm.len() / ch;
    if frames == 0 {
        return Ok(());
    }

    let dst = &mut out[base_out..];
    let stretch = timing.stretch_percent();
    let ch_mode = match channel {
        2 => 2u8,
        3 => 3u8,
        _ => 1u8,
    };
    let right_off = 1.min(ch - 1);

    if stretch == 100.0 {
        let base_flicks = t0 - i128::from(timing.start_time.0);
        // Fast path 1: 44.1 kHz sample-aligned 1:1 copy (no linear interpolation).
        if own_sr == RATE && base_flicks.rem_euclid(step_flicks) == 0 {
            let src0 = base_flicks.div_euclid(step_flicks) - i128::from(first);
            let j_lo = (-src0).clamp(a as i128, b_excl as i128) as usize;
            let j_hi = (frames as i128 - src0).clamp(j_lo as i128, b_excl as i128) as usize;
            if j_lo < j_hi {
                let s0 = (src0 + j_lo as i128) as usize;
                let n = j_hi - j_lo;
                let slice = &mut dst[j_lo..j_hi];
                match (ch, ch_mode) {
                    (1, _) => slice.copy_from_slice(&pcm[s0..s0 + n]),
                    (2, 2) => {
                        for (d, pair) in slice
                            .iter_mut()
                            .zip(pcm[s0 * 2..(s0 + n) * 2].as_chunks::<2>().0)
                        {
                            *d = pair[0];
                        }
                    }
                    (2, 3) => {
                        for (d, pair) in slice
                            .iter_mut()
                            .zip(pcm[s0 * 2..(s0 + n) * 2].as_chunks::<2>().0)
                        {
                            *d = pair[1];
                        }
                    }
                    (2, _) => {
                        for (d, pair) in slice
                            .iter_mut()
                            .zip(pcm[s0 * 2..(s0 + n) * 2].as_chunks::<2>().0)
                        {
                            *d = (pair[0] + pair[1]) * 0.5;
                        }
                    }
                    (_, 2) => {
                        for (k, d) in slice.iter_mut().enumerate() {
                            *d = pcm[(s0 + k) * ch];
                        }
                    }
                    (_, 3) => {
                        for (k, d) in slice.iter_mut().enumerate() {
                            *d = pcm[(s0 + k) * ch + right_off];
                        }
                    }
                    _ => {
                        for (k, d) in slice.iter_mut().enumerate() {
                            let base = (s0 + k) * ch;
                            *d = (pcm[base] + pcm[base + right_off]) * 0.5;
                        }
                    }
                }
            }
            return Ok(());
        }

        // Fast path 2: stretch == 100% linear stepping with hoisted channel branch.
        let p_a = x - first as f64;
        let step = sr / f64::from(RATE);
        let frames_f = frames as f64;
        let last_row = frames - 1;
        macro_rules! resample_linear {
            ($read:expr) => {{
                let read = $read;
                for (k, d) in dst[a..b_excl].iter_mut().enumerate() {
                    let p = p_a + k as f64 * step;
                    if p >= 0.0 && p < frames_f {
                        let ix = p as usize;
                        let frac = (p - ix as f64) as f32;
                        let l = read(ix);
                        let r = read((ix + 1).min(last_row));
                        *d = l + (r - l) * frac;
                    }
                }
            }};
        }
        match (ch, ch_mode) {
            (1, _) => resample_linear!(|row: usize| pcm[row]),
            (2, 2) => resample_linear!(|row: usize| pcm[row * 2]),
            (2, 3) => resample_linear!(|row: usize| pcm[row * 2 + 1]),
            (2, _) => resample_linear!(|row: usize| (pcm[row * 2] + pcm[row * 2 + 1]) * 0.5),
            (_, 2) => resample_linear!(|row: usize| pcm[row * ch]),
            (_, 3) => resample_linear!(|row: usize| pcm[row * ch + right_off]),
            _ => resample_linear!(|row: usize| (pcm[row * ch] + pcm[row * ch + right_off]) * 0.5),
        }
        return Ok(());
    }

    // General path (stretched or reversed audio layers).
    let frames_f = frames as f64;
    let last_row = frames - 1;
    let first_f = first as f64;
    for (j, d) in dst[a..b_excl].iter_mut().enumerate() {
        let p = pos_of(a + j) - first_f;
        if !(0.0..frames_f).contains(&p) {
            continue;
        }
        let ix = p as usize;
        let read = |row: usize| {
            let left = pcm[row * ch];
            let right = pcm[row * ch + right_off];
            match ch_mode {
                2 => left,
                3 => right,
                _ => (left + right) * 0.5,
            }
        };
        let l = read(ix);
        *d = l + (read((ix + 1).min(last_row)) - l) * (p - ix as f64) as f32;
    }
    Ok(())
}

#[derive(Default)]
pub struct AudioWindows(HashMap<PathBuf, FileAudio>);
impl std::fmt::Debug for AudioWindows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioWindows")
            .field("sources", &self.0.len())
            .finish()
    }
}
impl AudioWindows {
    fn open_or_get(&mut self, path: &Path) -> Result<&mut FileAudio, MediaError> {
        match self.0.entry(path.to_owned()) {
            std::collections::hash_map::Entry::Occupied(e) => Ok(e.into_mut()),
            std::collections::hash_map::Entry::Vacant(e) => Ok(e.insert(FileAudio::open(path)?)),
        }
    }

    /// A window on the composition clock. Muting a layer's speakers leaves its source available,
    /// and so does what its in and out points leave of it (AE 26.2.1).
    pub fn read(
        &mut self,
        path: &Path,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
    ) -> Result<Vec<f32>, MediaError> {
        let source = self.open_or_get(path)?;
        Self::read_source(source, sound, timing, start, count, channel)
    }

    /// Audio Waveform `[min, max]` blocks for `path` using the sliding resampled peak cache.
    #[allow(clippy::too_many_arguments)]
    pub fn read_waveform(
        &mut self,
        path: &Path,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
        points: usize,
    ) -> Result<Vec<f64>, MediaError> {
        let source = self.open_or_get(path)?;
        Self::read_waveform_source(source, sound, timing, start, count, channel, points)
    }

    /// Audio Waveform `[min, max]` blocks for an already prepared source.
    pub fn read_waveform_source(
        source: &mut FileAudio,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
        points: usize,
    ) -> Result<Vec<f64>, MediaError> {
        with_cache(source, |source, cache| {
            let slot = cache.slot_for(sound, timing, start, channel);
            let rel = slot.ensure_range(source, sound, timing, start, count, channel)?;
            Ok(slot.waveform_at(rel, count, points))
        })
    }

    /// Audio Spectrum bands for `path`, borrowing the cached resampled slice without copying.
    #[allow(clippy::too_many_arguments)]
    pub fn read_spectrum(
        &mut self,
        path: &Path,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
        plans: &mut SpectrumPlans,
        bands: usize,
        start_freq: f64,
        end_freq: f64,
    ) -> Result<Vec<f64>, MediaError> {
        let source = self.open_or_get(path)?;
        Self::read_spectrum_source(
            source, sound, timing, start, count, channel, plans, bands, start_freq, end_freq,
        )
    }

    /// Audio Spectrum bands for an already prepared source without allocating a temporary PCM Vec.
    #[allow(clippy::too_many_arguments)]
    pub fn read_spectrum_source(
        source: &mut FileAudio,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
        plans: &mut SpectrumPlans,
        bands: usize,
        start_freq: f64,
        end_freq: f64,
    ) -> Result<Vec<f64>, MediaError> {
        with_cache(source, |source, cache| {
            let slot = cache.slot_for(sound, timing, start, channel);
            let rel = slot.ensure_range(source, sound, timing, start, count, channel)?;
            Ok(plans.spectrum(&slot.samples[rel..rel + count], bands, start_freq, end_freq))
        })
    }

    /// What footage `sound` of `path` sounds like from its second `from` on: `count`
    /// pairs (left, right), `rate` a second, whatever layers make of it. Between the
    /// file's samples it is a straight line, as AE gives it to plug-ins.
    pub fn stereo(
        &mut self,
        path: &Path,
        sound: ItemSound,
        from: f64,
        count: usize,
        rate: u32,
    ) -> Result<Vec<f32>, MediaError> {
        // Few files are open at a time.
        if self.0.len() >= 8 && !self.0.contains_key(path) {
            self.0.clear();
        }
        let source = self.open_or_get(path)?;
        let mut out = vec![0.0; count * 2];
        let (own, ch) = (
            source.info().sample_rate,
            usize::from(source.info().channels),
        );
        let (start, step) = (from * f64::from(own), f64::from(own) / f64::from(rate));
        // The first sample that is not before the file.
        let skip = (-start / step).ceil().max(0.0) as usize;
        if skip >= count || rate == 0 || ch == 0 {
            return Ok(out);
        }
        let at = |i: usize| start + i as f64 * step;
        let first = at(skip).max(0.0).floor() as u64;
        let needed = at(count - 1).floor() as u64 - first + 2;
        let mut joined = Vec::new();
        let pcm = sound.read(source, &mut joined, first, needed)?;
        let frames = pcm.len() / ch;
        for (i, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate().skip(skip) {
            let p = (at(i) - first as f64).max(0.0);
            let row = p as usize;
            if row >= frames {
                break;
            }
            for (side, v) in pair.iter_mut().enumerate() {
                let read = |row: usize| pcm[row.min(frames - 1) * ch + side.min(ch - 1)];
                let here = read(row);
                *v = here + (read(row + 1) - here) * p.fract() as f32;
            }
        }
        Ok(out)
    }

    /// Sample an already prepared source, including its decoder's PCM read-ahead.
    /// `sound`: what its footage item makes of it.
    pub fn read_source(
        source: &mut FileAudio,
        sound: ItemSound,
        timing: LayerTiming,
        start: Time,
        count: usize,
        channel: i64,
    ) -> Result<Vec<f32>, MediaError> {
        with_cache(source, |source, cache| {
            let slot = cache.slot_for(sound, timing, start, channel);
            let rel = slot.ensure_range(source, sound, timing, start, count, channel)?;
            Ok(slot.samples[rel..rel + count].to_vec())
        })
    }
}

/// A window on the composition clock of what a layer shows with the place `timing`: from
/// `start` on `count` samples of `channel`, before its in point and past its out point, too
/// (AE 26.2.1). `read` gives what is heard, `rate` rows of
/// `channels` a second, from a row on as many as asked for or less.
pub fn window<E>(
    rate: f64,
    channels: usize,
    (timing, start, count, channel): (LayerTiming, Time, usize, i64),
    mut read: impl FnMut(u64, u64, &mut dyn FnMut(&[f32])) -> Result<(), E>,
) -> Result<Vec<f32>, E> {
    let time = |i: usize| start + sample_to_time(i as i64, RATE);
    let pos = |i| timing.layer_time(time(i)).as_seconds() * rate;
    let mut out = vec![0.0; count];
    for (chunk, window) in out.chunks_mut(1024).enumerate() {
        let i = chunk * 1024;
        let (a, b) = (i, i + window.len() - 1);
        let x = pos(a);
        let y = pos(b);
        if x.max(y) < 0.0 {
            continue;
        }
        let first = x.min(y).max(0.0).floor() as u64;
        let count = x.max(y).floor() as u64 - first + 2;
        read(first, count, &mut |pcm| {
            let frames = pcm.len() / channels;
            for j in a..=b {
                let p = pos(j) - first as f64;
                if !(0.0..frames as f64).contains(&p) {
                    continue;
                }
                let ix = p.floor() as usize;
                let read = |row: usize| {
                    let left = pcm[row * channels];
                    let right = pcm[row * channels + 1.min(channels - 1)];
                    match channel {
                        2 => left,
                        3 => right,
                        _ => (left + right) * 0.5,
                    }
                };
                let l = read(ix);
                window[j - i] = l + (read((ix + 1).min(frames - 1)) - l) * p.fract() as f32;
            }
        })?;
    }
    Ok(out)
}

/// AE's Audio Waveform samples: the window's sample intervals cut into
/// `points` equal blocks, each block's lowest and highest value (`[min, max]`
/// per block, its last sample shared with the next block).
pub fn waveform(pcm: &[f32], points: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(points * 2);
    if pcm.is_empty() {
        out.resize(points * 2, 0.0);
        return out;
    }
    let last = pcm.len().saturating_sub(1);
    for j in 0..points {
        let a = j * last / points;
        let b = ((j + 1) * last / points).max(a);
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &pcm[a..=b] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        out.push(f64::from(lo));
        out.push(f64::from(hi));
    }
    out
}

/// FFT plans are private to the evaluator, so an export cannot hold up a preview.
#[derive(Default)]
pub struct SpectrumPlans {
    plans: HashMap<usize, Fft>,
    /// FFT work buffer, reused across calls.
    bins: Vec<Complex<f32>>,
    /// The chirp filter's spectrum for the last (FFT size, bands, band step).
    filter: (usize, usize, u64, Vec<Complex<f32>>),
}

impl SpectrumPlans {
    fn startup_plans() -> &'static parking_lot::Mutex<Option<Self>> {
        static PLANS: std::sync::OnceLock<parking_lot::Mutex<Option<SpectrumPlans>>> =
            std::sync::OnceLock::new();
        PLANS.get_or_init(|| parking_lot::Mutex::new(Some(Self::build(true))))
    }

    /// Called from the effects warm-up registry, once across devices and pixel formats.
    pub fn prewarm() {
        Self::startup_plans();
    }

    /// The first viewer takes the startup plans. Other viewers share the warm twiddle tables.
    pub fn for_preview() -> Self {
        let ready = Self::startup_plans().lock().take();
        ready.unwrap_or_else(|| Self::build(false))
    }

    fn build(warm_tables: bool) -> Self {
        let mut plans = Self::default();
        for size in (6..=14).map(|power| 1 << power) {
            let mut plan = Fft::new(size);
            if warm_tables {
                plan.fft_inplace(&mut vec![Complex::new(0.0, 0.0); size]);
            }
            plans.plans.insert(size, plan);
        }
        plans
    }

    /// AE's Audio Spectrum analysis of `pcm` at `RATE` (AE also resamples to
    /// 44.1 kHz linearly): band `k` is the Hamming-windowed spectrum at
    /// `start + k * (end - start) / bands` Hz, scaled so a sine of amplitude 1
    /// reads 0.54 (the window's mean). Evaluated exactly at those frequencies
    /// with a chirp-z transform, in blocks of at most `LARGEST_FFT`.
    pub fn spectrum(&mut self, pcm: &[f32], bands: usize, start: f64, end: f64) -> Vec<f64> {
        let n = pcm.len();
        if n == 0 || bands == 0 {
            return vec![0.0; bands];
        }
        let tau = std::f64::consts::TAU;
        let w0 = tau * start / f64::from(RATE);
        let dw = tau * (end - start) / bands as f64 / f64::from(RATE);
        let size = (n + bands - 1).next_power_of_two().clamp(64, LARGEST_FFT);
        let block = size - bands + 1;
        let chirp = |j: usize, sign: f64| {
            let phase = sign * dw * 0.5 * (j as f64) * (j as f64);
            Complex::new(phase.cos() as f32, phase.sin() as f32)
        };
        let fft = self.plans.entry(size).or_insert_with(|| Fft::new(size));
        let key = (size, bands, dw.to_bits());
        if (self.filter.0, self.filter.1, self.filter.2) != key {
            let mut h = vec![Complex::new(0.0, 0.0); size];
            for (j, v) in h.iter_mut().enumerate().take(bands) {
                *v = chirp(j, 1.0);
            }
            for j in 1..block {
                h[size - j] = chirp(j, 1.0);
            }
            fft.fft_inplace(&mut h);
            self.filter = (size, bands, dw.to_bits(), h);
        }
        let filter = &self.filter.3;
        let bins = &mut self.bins;
        bins.resize(size, Complex::new(0.0, 0.0));
        let last = (n - 1).max(1) as f64;
        let mut sums = vec![(0.0_f64, 0.0_f64); bands];
        for first in (0..n).step_by(block) {
            bins.fill(Complex::new(0.0, 0.0));
            for (j, (z, &x)) in bins.iter_mut().zip(&pcm[first..]).take(block).enumerate() {
                let i = first + j;
                let weight = 0.54 - 0.46 * (tau * i as f64 / last).cos();
                let phase = -(w0 * j as f64 + dw * 0.5 * (j as f64) * (j as f64));
                let a = weight * f64::from(x);
                *z = Complex::new((a * phase.cos()) as f32, (a * phase.sin()) as f32);
            }
            fft.fft_inplace(bins);
            // The inverse transform as the conjugate of a forward one.
            for (z, h) in bins.iter_mut().zip(filter) {
                *z = (*z * *h).conj();
            }
            fft.fft_inplace(bins);
            for (k, sum) in sums.iter_mut().enumerate() {
                let c = bins[k].conj() * chirp(k, -1.0);
                // This block starts `first` samples into the window.
                let shift = -(w0 + dw * k as f64) * first as f64;
                let (s, co) = shift.sin_cos();
                let (re, im) = (f64::from(c.re), f64::from(c.im));
                sum.0 += re * co - im * s;
                sum.1 += re * s + im * co;
            }
        }
        let scale = 2.0 / (n as f64 * size as f64);
        sums.iter().map(|(re, im)| re.hypot(*im) * scale).collect()
    }
}

impl std::fmt::Debug for SpectrumPlans {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpectrumPlans")
            .field("plans", &self.plans.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// AE 26.2 drew a 440 Hz sine of amplitude 0.5 over 90 ms, bands 1.875 Hz
    /// apart from 380 Hz, with Maximum Height 480 as these bar lengths.
    #[test]
    fn a_sine_reads_like_ae() {
        let n = (0.09 * f64::from(RATE)).round() as usize;
        let pcm: Vec<f32> = (0..n)
            .map(|i| (0.5 * (TAU * 440.0 * i as f64 / f64::from(RATE)).sin()) as f32)
            .collect();
        let bands = SpectrumPlans::default().spectrum(&pcm, 64, 380.0, 500.0);
        for (band, ae) in [
            (32, 129.57),
            (25, 37.81),
            (39, 37.78),
            (22, 6.43),
            (12, 0.72),
        ] {
            let height = bands[band] * 480.0;
            assert!((height - ae).abs() < 0.4, "band {band}: {height} (AE {ae})");
        }
    }

    /// What AE 26.2.1 gave a plug-in of three seconds whose left channel counts its
    /// samples and the right one their hundreds: two frames before the start on, and
    /// at a higher rate.
    #[test]
    fn a_layer_sounds_to_plug_ins_as_in_ae() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ramp.wav");
        let (create, int) = (crate::wav::WavWriter::create_with, crate::pcm::Pcm::Int16);
        let mut wav = create(&path, RATE, 2, int).unwrap();
        let v = |n: i32| n as f32 / 32768.0;
        let frames: Vec<_> = (0..3 * 44_100)
            .map(|i| [v(i % 30_000 - 15_000), v(i / 100)])
            .collect();
        wav.write(&frames).unwrap();
        wav.finish().unwrap();
        let mut open = AudioWindows::default();
        let mut hear = |from, count, rate| -> Vec<f32> {
            let heard = open.stereo(&path, ItemSound::default(), from, count, rate);
            heard.unwrap().iter().map(|v| v * 32768.0).collect()
        };
        let early = hear(-0.08, 8820, RATE);
        assert_eq!(early[..2 * 3528], vec![0.0; 2 * 3528]);
        assert_eq!(
            early[2 * 3528..2 * 3528 + 4],
            [-15000.0, 0.0, -14999.0, 0.0]
        );
        assert_eq!(
            early[2 * 8817..],
            [-9711.0, 52.0, -9710.0, 52.0, -9709.0, 52.0]
        );
        let faster = hear(0.0, 4800, 48_000);
        for (i, ae) in [(1, -14999.08), (2, -14998.16), (4797, -10592.76)] {
            assert!((faster[i * 2] - ae).abs() < 0.01, "sample {i}");
        }
        // The end, and long after it.
        let last = hear(2.9, 22_050, RATE);
        assert_eq!(last[..2], [-7110.0, 1278.0]);
        assert_eq!(last[2 * 4410..], vec![0.0; 2 * (22_050 - 4410)]);
        assert_eq!(hear(1000.0, 100, RATE), vec![0.0; 200]);
    }

    /// Waveform blocks split the sample intervals; neighbours share their
    /// boundary sample.
    #[test]
    fn waveform_blocks_keep_their_extremes() {
        let pcm = [0.0, 0.5, -0.5, 0.25, 1.0];
        assert_eq!(waveform(&pcm, 2), vec![-0.5, 0.5, -0.5, 1.0]);
    }

    /// Sliding peak cache matches direct waveform extraction across 48 kHz and 44.1 kHz,
    /// including overlapping 5-second windows, channel modes, and layer in/out boundaries.
    #[test]
    fn sliding_waveform_cache_matches_direct_extraction() {
        let dir = tempfile::tempdir().unwrap();
        for sr in [44_100u32, 48_000u32] {
            let path = dir.path().join(format!("slide_{sr}.wav"));
            let mut wav =
                crate::wav::WavWriter::create_with(&path, sr, 2, crate::pcm::Pcm::Int16).unwrap();
            let total = (sr * 8) as usize;
            let frames: Vec<[f32; 2]> = (0..total)
                .map(|i| {
                    let t = i as f64 / f64::from(sr);
                    [
                        ((t * 311.0 * TAU).sin() * 0.7) as f32,
                        ((t * 523.0 * TAU).cos() * 0.6) as f32,
                    ]
                })
                .collect();
            wav.write(&frames).unwrap();
            wav.finish().unwrap();

            let mut cached = FileAudio::open(&path).unwrap();
            let timing = LayerTiming {
                start_time: Time::from_seconds(0.2),
                stretch: 100.0,
                in_point: Time::from_seconds(0.5),
                out_point: Time::from_seconds(7.5),
            };
            let count = (5.0 * f64::from(RATE)) as usize;
            for step in 0..8 {
                let start = Time::from_seconds(0.1 + step as f64 / 60.0);
                for channel in [1, 2, 3] {
                    let got = AudioWindows::read_waveform_source(
                        &mut cached,
                        ItemSound::default(),
                        timing,
                        start,
                        count,
                        channel,
                        302,
                    )
                    .unwrap();
                    let mut fresh = FileAudio::open(&path).unwrap();
                    let pcm = AudioWindows::read_source(
                        &mut fresh,
                        ItemSound::default(),
                        timing,
                        start,
                        count,
                        channel,
                    )
                    .unwrap();
                    let want = waveform(&pcm, 302);
                    assert_eq!(got.len(), want.len());
                    for (idx, (&a, &b)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-6,
                            "sr={sr} step={step} ch={channel} idx={idx}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    /// Windows longer than one FFT are added up block by block.
    #[test]
    fn long_windows_match_the_direct_transform() {
        let n = 70_000;
        let pcm: Vec<f32> = (0..n)
            .map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * (i as f32 * 0.003).sin())
            .collect();
        let bands = SpectrumPlans::default().spectrum(&pcm, 16, 50.0, 4000.0);
        for (k, value) in bands.iter().enumerate() {
            let w = TAU * (50.0 + k as f64 * (4000.0 - 50.0) / 16.0) / f64::from(RATE);
            let (mut re, mut im) = (0.0, 0.0);
            for (i, x) in pcm.iter().enumerate() {
                let weight = 0.54 - 0.46 * (TAU * i as f64 / (n - 1) as f64).cos();
                re += weight * f64::from(*x) * (w * i as f64).cos();
                im -= weight * f64::from(*x) * (w * i as f64).sin();
            }
            let direct = 2.0 * re.hypot(im) / n as f64;
            assert!(
                (value - direct).abs() < 1e-4,
                "band {k}: {value} vs {direct}"
            );
        }
    }
}
