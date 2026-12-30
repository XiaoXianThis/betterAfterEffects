//! Non-blocking UI expression evaluation.
//!
//! UI panels (Composition Viewer overlays, Timeline property rows, Properties,
//! Effect Controls) need evaluated composition/attribute values on every redraw,
//! yet must never stall the UI thread on slow or looping expressions
//! (ARCHITECTURE §8).
//!
//! `AsyncEval` owns a single lazily spawned background worker with its own
//! `Stage` (incrementally synced via [`PreviewSnapshot`]) and [`Evaluator`]:
//!
//! - Every UI panel shares the same evaluated snapshot for `(comp, revision,
//!   time, overrides)`, avoiding redundant re-evaluation across panels.
//! - Fast compositions (normal projects, < 8 ms) wait up to a tiny inline
//!   budget (3 ms) so handles, values and playhead stay aligned on the very
//!   same frame.
//! - Slow or looping expressions exceed the budget: the UI thread immediately
//!   falls back to the last completed snapshot (or pre-expression keyed value)
//!   and stays 100% responsive while the worker finishes in the background and
//!   triggers a repaint when done.
//! - Moving the playhead or editing the project bumps an atomic `epoch` token
//!   wired into [`bae_anim::with_cancel`], cooperatively aborting any stale
//!   in-flight expression within microseconds.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use bae_anim::{AttrOverride, EvaluatedComp, Evaluator, ImageSamples};
use bae_model::{PrimPath, Stage, Time, Value};
use bae_motion::query;

use crate::preview_snapshot::PreviewSnapshot;

/// Maximum total time the UI thread waits inline per UI frame across all
/// panels for fast comp/attribute evaluations.
const FAST_WAIT: Duration = Duration::from_millis(2);
/// Once a comp evaluation takes longer than this, subsequent UI requests do not
/// block inline at all (0 ms wait) until evaluation becomes fast again.
const SLOW_THRESHOLD: Duration = Duration::from_millis(4);
/// Minimum interval between background UI overlay/value evaluations while the
/// user is actively dragging the CTI (avoids duplicating PlaybackWorker CPU
/// load on heavy expression comps; flushes immediately on pointer release).
const SCRUB_MIN_INTERVAL: Duration = Duration::from_millis(50);
/// Bound watched auxiliary attributes per comp so memory cannot grow unbounded.
const MAX_WATCHED_ATTRS: usize = 256;

#[derive(Clone, PartialEq)]
struct EvalKey {
    comp: PrimPath,
    revision: u64,
    time: Time,
    overrides: Vec<AttrOverride>,
    lookers: u64,
}

struct Request {
    epoch: u64,
    key: EvalKey,
    snapshot: PreviewSnapshot,
    samples: Option<Arc<ImageSamples>>,
    watched: Vec<(PrimPath, String)>,
    keep: Vec<PrimPath>,
    repaint: Option<egui::Context>,
}

type LayerEvalTimes = Arc<[(PrimPath, Duration)]>;

struct CachedResult {
    key: EvalKey,
    comp: Arc<EvaluatedComp>,
    attrs: HashMap<(PrimPath, String), Value>,
    eval_time: Duration,
    layer_times: Option<LayerEvalTimes>,
}

#[derive(Default)]
struct State {
    pending: Option<Request>,
    in_flight: Option<EvalKey>,
    current: Option<CachedResult>,
    last_by_comp: HashMap<PrimPath, Arc<EvaluatedComp>>,
    last_timings_by_comp: HashMap<PrimPath, (Duration, Option<LayerEvalTimes>)>,
    last_attrs: HashMap<(PrimPath, String), Value>,
    watched_attrs: HashMap<PrimPath, HashSet<(PrimPath, String)>>,
    selected_layers: HashMap<PrimPath, Vec<PrimPath>>,
    last_duration: Duration,
    scrubbing: bool,
    last_scrub_enqueue: Option<Instant>,
    wait_frame: Option<u64>,
    wait_spent: Duration,
    worker_started: bool,
    shutdown: bool,
}

struct Inner {
    epoch: Arc<AtomicU64>,
    state: Mutex<State>,
    work_cv: Condvar,
    done_cv: Condvar,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.shutdown = true;
        self.epoch.fetch_add(1, Ordering::Relaxed);
        self.work_cv.notify_all();
    }
}

/// Shared background UI expression evaluator registered as an app resource.
#[derive(Clone)]
pub(crate) struct AsyncEval {
    inner: Arc<Inner>,
}

impl Default for AsyncEval {
    fn default() -> Self {
        Self {
            inner: Arc::new(Inner {
                epoch: Arc::new(AtomicU64::new(0)),
                state: Mutex::new(State::default()),
                work_cv: Condvar::new(),
                done_cv: Condvar::new(),
            }),
        }
    }
}

impl AsyncEval {
    /// Keeps currently selected layers (which may be hidden or inactive) from
    /// being skipped during UI evaluation so viewer handles and inspectors stay
    /// accurate. Selecting an already-evaluated visible layer does not
    /// invalidate the cache.
    pub(crate) fn set_selected_layers(&self, comp: &PrimPath, layers: &[PrimPath]) {
        let mut sorted: Vec<PrimPath> = layers.to_vec();
        sorted.sort();
        sorted.dedup();
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state
            .selected_layers
            .get(comp)
            .is_some_and(|prev| *prev == sorted)
        {
            return;
        }
        let needs_reeval = state
            .current
            .as_ref()
            .filter(|cur| cur.key.comp == *comp)
            .is_some_and(|cur| {
                sorted.iter().any(|p| {
                    cur.comp.layer(p).is_some_and(|l| {
                        l.skipped
                            || matches!(
                                &l.source,
                                bae_anim::LayerSource::Comp {
                                    nested: Some(nested),
                                    ..
                                } if nested.unseen
                            )
                    })
                })
            });
        state.selected_layers.insert(comp.clone(), sorted);
        if needs_reeval {
            state.current = None;
        }
    }

    /// Marks whether the user is actively dragging the timeline playhead.
    /// While scrubbing, inline waiting is disabled and background overlay
    /// re-evaluation is throttled to avoid duplicating `PlaybackWorker` work;
    /// releasing the drag immediately clears the throttle.
    pub(crate) fn set_scrubbing(&self, scrubbing: bool) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.scrubbing != scrubbing {
            state.scrubbing = scrubbing;
            if !scrubbing {
                state.last_scrub_enqueue = None;
            }
        }
    }

    /// Whether `attr` on `path` currently has an active (enabled, non-empty)
    /// expression in `stage`.
    pub(crate) fn has_active_expression(stage: &Stage, path: &PrimPath, attr: &str) -> bool {
        query::attr_spec(stage, path, attr)
            .and_then(|spec| spec.expression.as_ref())
            .is_some_and(|expr| expr.enabled && !expr.source.trim().is_empty())
    }

    /// Returns the most recent composition evaluation duration and per-layer
    /// evaluation times recorded for `comp` without blocking.
    pub(crate) fn comp_eval_timings(
        &self,
        comp: &PrimPath,
    ) -> Option<(Duration, Option<LayerEvalTimes>)> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cur) = &state.current
            && cur.key.comp == *comp
        {
            return Some((cur.eval_time, cur.layer_times.clone()));
        }
        state.last_timings_by_comp.get(comp).cloned()
    }

    /// Non-blocking evaluation of `comp` at `time` for the UI thread.
    ///
    /// Returns the exact `EvaluatedComp` immediately if cached or completed
    /// within [`FAST_WAIT`]; otherwise returns the most recent completed
    /// snapshot for `comp` (or `None` before the very first completion) and
    /// schedules a repaint when the background worker finishes.
    pub(crate) fn evaluate_comp(
        &self,
        stage: &Stage,
        comp: &PrimPath,
        time: Time,
        overrides: Vec<AttrOverride>,
        samples: Option<Arc<ImageSamples>>,
        repaint: Option<&egui::Context>,
    ) -> Option<Arc<EvaluatedComp>> {
        let key = EvalKey {
            comp: comp.clone(),
            revision: stage.revision(),
            time,
            overrides,
            lookers: bae_render::effect::lookers_found(),
        };
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cur) = &state.current
            && cur.key == key
        {
            return Some(cur.comp.clone());
        }
        let already_queued = state.pending.as_ref().is_some_and(|r| r.key == key)
            || (state.pending.is_none() && state.in_flight.as_ref() == Some(&key));
        let wait_budget = inline_wait_budget(&mut state, repaint);
        if !already_queued {
            if !should_throttle_scrub(&state, comp, repaint) {
                self.enqueue_locked(&mut state, stage, key.clone(), samples, repaint.cloned());
            }
        } else if let (Some(req), Some(ctx)) = (state.pending.as_mut(), repaint) {
            req.repaint = Some(ctx.clone());
        }
        if !wait_budget.is_zero() {
            let wait_started = Instant::now();
            let deadline = wait_started + wait_budget;
            loop {
                if let Some(cur) = &state.current
                    && cur.key == key
                {
                    let out = cur.comp.clone();
                    if repaint.is_some() {
                        state.wait_spent += wait_started.elapsed();
                    }
                    return Some(out);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (next, timeout) = self
                    .inner
                    .done_cv
                    .wait_timeout(state, rem)
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
                if timeout.timed_out() {
                    break;
                }
            }
            if repaint.is_some() {
                state.wait_spent += wait_started.elapsed();
            }
        }
        if let Some(cur) = &state.current
            && cur.key == key
        {
            return Some(cur.comp.clone());
        }
        state.last_by_comp.get(comp).cloned()
    }

    /// Non-blocking value lookup for an attribute with an active expression.
    ///
    /// Reads from the shared [`EvaluatedComp`] / attribute cache for
    /// `(comp, revision, time)`, queues background evaluation if stale, and
    /// falls back to the last known expression value or pre-expression keyed
    /// value without blocking the UI thread.
    pub(crate) fn attr_value(
        &self,
        stage: &Stage,
        path: &PrimPath,
        attr: &str,
        time: Time,
        repaint: Option<&egui::Context>,
    ) -> Option<Value> {
        let comp = query::owning_comp(stage, path)?;
        let revision = stage.revision();
        let lookers = bae_render::effect::lookers_found();
        let attr_key = (path.clone(), attr.to_owned());
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());

        // Fast path: current snapshot matches comp/revision/time.
        if let Some(cur) = &state.current
            && cur.key.comp == comp
            && cur.key.revision == revision
            && cur.key.time == time
            && cur.key.lookers == lookers
        {
            if let Some(v) = value_from_comp(&cur.comp, path, attr) {
                state.last_attrs.insert(attr_key, v.clone());
                return Some(v);
            }
            if let Some(v) = cur.attrs.get(&attr_key) {
                return Some(v.clone());
            }
        }

        // Remember non-comp-extracted attributes so the worker computes them
        // alongside `evaluate_comp_shared`.
        let needs_extra_attr = state
            .current
            .as_ref()
            .filter(|c| c.key.comp == comp)
            .is_none_or(|c| value_from_comp(&c.comp, path, attr).is_none());
        let mut added_watch = false;
        if needs_extra_attr {
            let watched = state.watched_attrs.entry(comp.clone()).or_default();
            if watched.len() < MAX_WATCHED_ATTRS {
                added_watch = watched.insert(attr_key.clone());
            }
        }

        let key = EvalKey {
            comp: comp.clone(),
            revision,
            time,
            overrides: Vec::new(),
            lookers,
        };
        let same_pending = state.pending.as_ref().is_some_and(|r| {
            r.key.comp == comp
                && r.key.revision == revision
                && r.key.time == time
                && r.key.lookers == lookers
        });
        let same_in_flight = state.in_flight.as_ref().is_some_and(|k| {
            k.comp == comp && k.revision == revision && k.time == time && k.lookers == lookers
        });
        let same_current = state.current.as_ref().is_some_and(|c| {
            c.key.comp == comp
                && c.key.revision == revision
                && c.key.time == time
                && c.key.lookers == lookers
        });

        let wait_budget = inline_wait_budget(&mut state, repaint);

        if same_pending {
            // Batch newly watched attributes into the existing pending request
            // without taking another snapshot or cancelling via epoch bump.
            if let Some(req) = state.pending.as_mut() {
                if added_watch && !req.watched.contains(&attr_key) {
                    req.watched.push(attr_key.clone());
                }
                if let Some(ctx) = repaint {
                    req.repaint = Some(ctx.clone());
                }
            }
        } else if ((!same_current && !same_in_flight) || added_watch)
            && !should_throttle_scrub(&state, &comp, repaint)
        {
            self.enqueue_locked(&mut state, stage, key.clone(), None, repaint.cloned());
        }

        if !wait_budget.is_zero() {
            let wait_started = Instant::now();
            let deadline = wait_started + wait_budget;
            loop {
                if let Some(cur) = &state.current
                    && cur.key.comp == comp
                    && cur.key.revision == revision
                    && cur.key.time == time
                    && cur.key.lookers == lookers
                {
                    if let Some(v) = value_from_comp(&cur.comp, path, attr) {
                        state.last_attrs.insert(attr_key, v.clone());
                        if repaint.is_some() {
                            state.wait_spent += wait_started.elapsed();
                        }
                        return Some(v);
                    }
                    if let Some(v) = cur.attrs.get(&attr_key).cloned() {
                        if repaint.is_some() {
                            state.wait_spent += wait_started.elapsed();
                        }
                        return Some(v);
                    }
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (next, timeout) = self
                    .inner
                    .done_cv
                    .wait_timeout(state, rem)
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
                if timeout.timed_out() {
                    break;
                }
            }
            if repaint.is_some() {
                state.wait_spent += wait_started.elapsed();
            }
        }

        if let Some(cur) = &state.current
            && cur.key.comp == comp
            && cur.key.revision == revision
            && cur.key.time == time
            && cur.key.lookers == lookers
        {
            if let Some(v) = value_from_comp(&cur.comp, path, attr) {
                state.last_attrs.insert(attr_key, v.clone());
                return Some(v);
            }
            if let Some(v) = cur.attrs.get(&attr_key) {
                return Some(v.clone());
            }
        }

        if let Some(v) = state.last_attrs.get(&attr_key) {
            return Some(v.clone());
        }
        if let Some(last_comp) = state.last_by_comp.get(&comp)
            && let Some(v) = value_from_comp(last_comp, path, attr)
        {
            return Some(v);
        }
        drop(state);
        pre_expression_value(stage, path, attr, time)
    }

    fn enqueue_locked(
        &self,
        state: &mut State,
        stage: &Stage,
        key: EvalKey,
        samples: Option<Arc<ImageSamples>>,
        repaint: Option<egui::Context>,
    ) {
        if !state.worker_started {
            state.worker_started = true;
            let inner = Arc::clone(&self.inner);
            let _ = std::thread::Builder::new()
                .name("bae-ui-eval".into())
                .spawn(move || worker_loop(inner));
        }
        let epoch = self.inner.epoch.fetch_add(1, Ordering::Relaxed) + 1;
        let watched = state
            .watched_attrs
            .get(&key.comp)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default();
        let keep = state
            .selected_layers
            .get(&key.comp)
            .cloned()
            .unwrap_or_default();
        if state.scrubbing {
            state.last_scrub_enqueue = Some(Instant::now());
        }
        state.pending = Some(Request {
            epoch,
            key,
            snapshot: PreviewSnapshot::take(stage),
            samples,
            watched,
            keep,
            repaint,
        });
        self.inner.work_cv.notify_one();
    }
}

fn inline_wait_budget(state: &mut State, repaint: Option<&egui::Context>) -> Duration {
    if state.scrubbing || state.last_duration > SLOW_THRESHOLD {
        return Duration::ZERO;
    }
    if let Some(ctx) = repaint {
        let frame = ctx.cumulative_frame_nr();
        if state.wait_frame != Some(frame) {
            state.wait_frame = Some(frame);
            state.wait_spent = Duration::ZERO;
        }
        return FAST_WAIT.saturating_sub(state.wait_spent);
    }
    FAST_WAIT
}

fn should_throttle_scrub(state: &State, comp: &PrimPath, repaint: Option<&egui::Context>) -> bool {
    if !state.scrubbing || !state.last_by_comp.contains_key(comp) {
        return false;
    }
    let Some(last) = state.last_scrub_enqueue else {
        return false;
    };
    let elapsed = last.elapsed();
    if elapsed < SCRUB_MIN_INTERVAL {
        if let Some(ctx) = repaint {
            ctx.request_repaint_after(SCRUB_MIN_INTERVAL - elapsed);
        }
        return true;
    }
    false
}

fn worker_loop(inner: Arc<Inner>) {
    let mut evaluator = Evaluator::new();
    evaluator.set_only_seen(Some(bae_render::effect::only_seen(true)));
    evaluator.set_measure_layer_times(true);
    let mut stage_state: Option<(PreviewSnapshot, Stage)> = None;

    loop {
        let req = {
            let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(req) = state.pending.take() {
                    state.in_flight = Some(req.key.clone());
                    break req;
                }
                state = inner.work_cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        // Skip immediately if a newer request already superseded this one.
        if inner.epoch.load(Ordering::Relaxed) != req.epoch {
            continue;
        }

        // Sync worker's stage copy incrementally via sublayer mirrors.
        let stage_ok = match &mut stage_state {
            Some((base, stage)) => match req.snapshot.update(base, stage) {
                Ok(Some(events)) => {
                    for event in &events {
                        evaluator.invalidate(event);
                    }
                    *base = req.snapshot;
                    true
                }
                Ok(None) | Err(_) => match req.snapshot.restore() {
                    Ok(restored) => {
                        evaluator.clear();
                        *base = req.snapshot;
                        *stage = restored;
                        true
                    }
                    Err(_) => false,
                },
            },
            None => match req.snapshot.restore() {
                Ok(stage) => {
                    evaluator.clear();
                    stage_state = Some((req.snapshot, stage));
                    true
                }
                Err(_) => false,
            },
        };

        if !stage_ok {
            let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight = None;
            inner.done_cv.notify_all();
            continue;
        }

        let Some((_, stage)) = &stage_state else {
            continue;
        };

        let started = Instant::now();
        evaluator.set_overrides(req.key.overrides.clone());
        evaluator.set_image_samples(req.samples.clone());
        // Mirror the viewer's synchronous path (`viewer::framed_inside`): keep
        // selected collapsed pre-comps evaluated inside so bounds/snapping work.
        let seen_too: Vec<PrimPath> = req
            .keep
            .iter()
            .filter(|layer| {
                stage
                    .prim(layer)
                    .and_then(|l| l.value("collapse_transformation")?.as_bool())
                    == Some(true)
            })
            .cloned()
            .collect();
        evaluator.set_seen_too(seen_too);
        evaluator.set_eval_mask(bae_anim::EvalMask::RenderNeeded {
            ignore_solo: false,
            keep: req.keep.clone(),
        });

        let (result, cancelled) = bae_anim::with_cancel(&inner.epoch, req.epoch, || {
            let comp = evaluator.evaluate_comp_shared(stage, &req.key.comp, req.key.time)?;
            let comp_eval_time = evaluator.last_eval_time();
            let comp_layer_times = evaluator.last_layer_times_shared();
            let mut attrs = HashMap::new();
            for (path, attr) in &req.watched {
                if inner.epoch.load(Ordering::Relaxed) != req.epoch {
                    break;
                }
                if value_from_comp(&comp, path, attr).is_some() {
                    continue;
                }
                if let Ok(v) = evaluator.evaluate_attribute(stage, path, attr, req.key.time) {
                    attrs.insert((path.clone(), attr.clone()), v);
                }
            }
            Ok::<_, bae_anim::EvalError>((comp, attrs, comp_eval_time, comp_layer_times))
        });
        let elapsed = started.elapsed();

        let mut repaint = None;
        {
            let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight = None;
            if !cancelled {
                state.last_duration = elapsed;
                if let Ok((comp, attrs, eval_time, layer_times)) = result {
                    for (k, v) in &attrs {
                        state.last_attrs.insert(k.clone(), v.clone());
                    }
                    state
                        .last_by_comp
                        .insert(req.key.comp.clone(), comp.clone());
                    state
                        .last_timings_by_comp
                        .insert(req.key.comp.clone(), (eval_time, layer_times.clone()));
                    state.current = Some(CachedResult {
                        key: req.key,
                        comp,
                        attrs,
                        eval_time,
                        layer_times,
                    });
                    repaint = req.repaint;
                }
            }
            inner.done_cv.notify_all();
        }
        if let Some(ctx) = repaint {
            ctx.request_repaint();
        }
    }
}

/// Fast-path lookup of common evaluated properties directly from an
/// [`EvaluatedComp`], avoiding a second expression evaluation pass.
pub(crate) fn value_from_comp(comp: &EvaluatedComp, path: &PrimPath, attr: &str) -> Option<Value> {
    if let Some(layer) = comp.layer(path) {
        if layer.skipped {
            return None;
        }
        let t = &layer.transform;
        let name = attr.strip_prefix("transform:").unwrap_or(attr);
        let v = match name {
            "anchor_point" => Value::Vec3([t.anchor_point.x, t.anchor_point.y, t.anchor_point.z]),
            "position" => Value::Vec3([t.position.x, t.position.y, t.position.z]),
            "position_x" => Value::Float(t.position.x),
            "position_y" => Value::Float(t.position.y),
            "position_z" => Value::Float(t.position.z),
            "scale" => Value::Vec3([t.scale.x, t.scale.y, t.scale.z]),
            "rotation" | "rotation_z" => Value::Float(t.rotation.z),
            "rotation_x" => Value::Float(t.rotation.x),
            "rotation_y" => Value::Float(t.rotation.y),
            "orientation" => Value::Vec3([t.orientation.x, t.orientation.y, t.orientation.z]),
            "opacity" => Value::Float(t.opacity),
            _ => return None,
        };
        return Some(v);
    }
    for layer in &comp.layers {
        if layer.skipped {
            continue;
        }
        if let Some(effect) = layer.effects.iter().find(|e| e.path == *path)
            && let Some(v) = effect.params.get(attr)
        {
            return Some(v.clone());
        }
        if let Some(mask) = layer.masks.iter().find(|m| m.path == *path) {
            return match attr {
                "mask:opacity" | "opacity" => Some(Value::Float(mask.opacity * 100.0)),
                "mask:feather" | "feather" => Some(Value::Vec2(mask.feather)),
                "mask:expansion" | "expansion" => Some(Value::Float(mask.expansion)),
                _ => None,
            };
        }
    }
    None
}

/// Pre-expression fallback value (keyed curve or static opinion) computed
/// cheaply on the UI thread without executing any JavaScript/expression code.
pub(crate) fn pre_expression_value(
    stage: &Stage,
    path: &PrimPath,
    attr: &str,
    comp_time: Time,
) -> Option<Value> {
    let view = stage.prim(path)?;
    if let Some(spec) = query::attr_spec(stage, path, attr) {
        if !spec.keyframes.is_empty() {
            let local_t = query::to_key_time(stage, path, comp_time);
            if let Some(v) = bae_anim::keyed_value(&view, attr, spec, local_t) {
                return Some(v);
            }
        }
        if let Some(v) = &spec.value {
            return Some(v.clone());
        }
    }
    query::static_value(&view, attr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bae_model::{AuthorId, CommandRegistry, FrameRate};
    use serde_json::json;

    fn stage_with_expr(expr_source: &str) -> (Stage, PrimPath, PrimPath) {
        let mut stage = Stage::new();
        let mut reg = CommandRegistry::with_builtins();
        bae_motion::register_commands(&mut reg);
        let author = AuthorId::new("user:test").unwrap();
        let comp = PrimPath::new(
            reg.execute(&mut stage, &author, "comp.create", json!({"name": "Main"}))
                .unwrap()
                .output["path"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let layer = PrimPath::new(
            reg.execute(
                &mut stage,
                &author,
                "layer.create",
                json!({"comp": comp, "kind": "solid", "name": "Solid"}),
            )
            .unwrap()
            .output["path"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        reg.execute(
            &mut stage,
            &author,
            "attr.set_expression",
            json!({
                "path": layer,
                "attr": "transform:rotation",
                "source": expr_source,
            }),
        )
        .unwrap();
        (stage, comp, layer)
    }

    #[test]
    fn fast_expression_returns_exact_value_inline() {
        let (stage, comp, layer) = stage_with_expr("time * 90;");
        let async_eval = AsyncEval::default();
        let t = FrameRate::from_fps(30.0).frame_to_time(30); // 1.0 s
        let mut got = None;
        for _ in 0..20 {
            if let Some(c) = async_eval.evaluate_comp(&stage, &comp, t, Vec::new(), None, None)
                && c.time == t
            {
                got = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let c = got.expect("evaluated comp");
        assert!((c.layer(&layer).unwrap().transform.rotation.z - 90.0).abs() < 1e-3);
        let v = async_eval
            .attr_value(&stage, &layer, "transform:rotation", t, None)
            .expect("attr value");
        assert_eq!(v, Value::Float(90.0));
    }

    #[test]
    fn slow_expression_does_not_block_ui_and_cancels_stale_frames() {
        // Expensive time-varying loop (~millions of iterations).
        let expr = "let k = 0; for (let i = 0; i < 2000000; i++) { k = i % 3; } k + time * 10;";
        let (stage, comp, layer) = stage_with_expr(expr);
        let async_eval = AsyncEval::default();
        let fps = FrameRate::from_fps(30.0);

        // Rapidly scrub across 20 frames: every UI call must stay bounded and
        // never freeze the caller.
        let scrub_start = Instant::now();
        for f in 1..=20 {
            let t = fps.frame_to_time(f);
            let call_start = Instant::now();
            let _ = async_eval.evaluate_comp(&stage, &comp, t, Vec::new(), None, None);
            let _ = async_eval.attr_value(&stage, &layer, "transform:rotation", t, None);
            assert!(
                call_start.elapsed() < Duration::from_millis(50),
                "UI call blocked too long on frame {f}: {:?}",
                call_start.elapsed()
            );
        }
        assert!(
            scrub_start.elapsed() < Duration::from_millis(250),
            "20-frame scrub took too long: {:?}",
            scrub_start.elapsed()
        );

        // Once scrubbing stops on frame 20, the worker completes that frame
        // cleanly without reporting any bogus endless-loop error.
        let target = fps.frame_to_time(20);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut final_comp = None;
        while Instant::now() < deadline {
            if let Some(c) = async_eval.evaluate_comp(&stage, &comp, target, Vec::new(), None, None)
                && c.time == target
            {
                final_comp = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let c = final_comp.expect("worker should finish the final resting frame");
        assert!(
            c.errors.is_empty(),
            "stale cancellations must not record errors: {:?}",
            c.errors
        );
        let expected = 1.0 + target.as_seconds() * 10.0;
        assert!(
            (c.layer(&layer).unwrap().transform.rotation.z - expected).abs() < 1e-3,
            "got {}, expected {expected}",
            c.layer(&layer).unwrap().transform.rotation.z
        );
    }

    #[test]
    fn per_frame_wait_budget_caps_inline_wait_and_batches_watched_attrs() {
        // An expression slow enough to exceed FAST_WAIT (2 ms) while still
        // under SLOW_THRESHOLD or on cold start.
        let expr = "let k = 0; for (let i = 0; i < 400000; i++) { k = i % 3; } k + time * 10;";
        let (stage, comp, layer) = stage_with_expr(expr);
        let async_eval = AsyncEval::default();
        let ctx = egui::Context::default();
        let t = FrameRate::from_fps(30.0).frame_to_time(5);

        // Multiple attr_value calls on the same UI frame must share one
        // FAST_WAIT budget instead of stalling 2 ms * N, and newly watched
        // attributes must batch into the existing pending request without
        // bumping epoch once per widget.
        let started = Instant::now();
        let _ = async_eval.evaluate_comp(&stage, &comp, t, Vec::new(), None, Some(&ctx));
        let epoch_after_first = async_eval.inner.epoch.load(Ordering::Relaxed);
        for i in 0..8 {
            let attr = format!("effect:param_{i:04}");
            let _ = async_eval.attr_value(&stage, &layer, &attr, t, Some(&ctx));
        }
        let total = started.elapsed();
        assert!(
            total < Duration::from_millis(12),
            "9 UI calls on the same frame should share one 2 ms budget, took {total:?}"
        );
        // If the first request stayed pending while attrs were added, epoch
        // did not bump 8 extra times.
        let epoch_after_attrs = async_eval.inner.epoch.load(Ordering::Relaxed);
        assert!(
            epoch_after_attrs - epoch_after_first <= 2,
            "watched attrs should batch instead of bumping epoch per widget: {epoch_after_first} -> {epoch_after_attrs}"
        );

        // Wait for the initial snapshot, then verify CTI scrubbing throttles
        // rapid enqueues and immediately clears when scrubbing ends.
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if async_eval
                .evaluate_comp(&stage, &comp, t, Vec::new(), None, None)
                .is_some_and(|c| c.time == t)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        async_eval.set_scrubbing(true);
        let before_scrub = async_eval.inner.epoch.load(Ordering::Relaxed);
        for f in 6..16 {
            let tf = FrameRate::from_fps(30.0).frame_to_time(f);
            let _ = async_eval.evaluate_comp(&stage, &comp, tf, Vec::new(), None, Some(&ctx));
        }
        let during_scrub = async_eval.inner.epoch.load(Ordering::Relaxed);
        assert!(
            during_scrub - before_scrub <= 2,
            "rapid CTI scrub should throttle redundant AsyncEval enqueues: {before_scrub} -> {during_scrub}"
        );
        async_eval.set_scrubbing(false);
        let final_t = FrameRate::from_fps(30.0).frame_to_time(15);
        let _ = async_eval.evaluate_comp(&stage, &comp, final_t, Vec::new(), None, Some(&ctx));
        assert!(
            async_eval.inner.epoch.load(Ordering::Relaxed) > during_scrub,
            "releasing scrub should immediately enqueue the resting frame"
        );
    }

    #[test]
    fn hidden_layer_skipped_until_selected_or_watched() {
        let (mut stage, comp, layer) = stage_with_expr("time * 45 + 10;");
        let author = AuthorId::new("user:test").unwrap();
        stage
            .transact(&author, "hide", |tx| {
                tx.apply(bae_model::Op::SetAttr {
                    path: layer.clone(),
                    attr: "enabled".into(),
                    spec: Some(bae_model::AttrSpec::with_value(Value::Bool(false))),
                })
            })
            .unwrap();

        let async_eval = AsyncEval::default();
        let t = FrameRate::from_fps(30.0).frame_to_time(30); // 1.0 s

        // Unselected hidden layer is skipped by AsyncEval.
        let mut comp_out = None;
        for _ in 0..40 {
            if let Some(c) = async_eval.evaluate_comp(&stage, &comp, t, Vec::new(), None, None)
                && c.time == t
            {
                comp_out = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let c = comp_out.expect("evaluated comp");
        assert!(c.layer(&layer).unwrap().skipped);

        // Selecting the hidden layer evaluates it so viewer handles/inspector show its exact value.
        async_eval.set_selected_layers(&comp, std::slice::from_ref(&layer));
        let mut selected_out = None;
        for _ in 0..40 {
            if let Some(c) = async_eval.evaluate_comp(&stage, &comp, t, Vec::new(), None, None)
                && c.time == t
                && !c.layer(&layer).unwrap().skipped
            {
                selected_out = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let c = selected_out.expect("selected hidden layer should be evaluated");
        assert!((c.layer(&layer).unwrap().transform.rotation.z - 55.0).abs() < 1e-3);
    }

    #[test]
    fn hidden_collapsed_precomp_evaluated_when_selected() {
        let mut stage = Stage::new();
        let mut reg = CommandRegistry::with_builtins();
        bae_motion::register_commands(&mut reg);
        let author = AuthorId::new("user:test").unwrap();

        let inner = PrimPath::new(
            reg.execute(&mut stage, &author, "comp.create", json!({"name": "Inner"}))
                .unwrap()
                .output["path"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let _inner_layer = reg
            .execute(
                &mut stage,
                &author,
                "layer.create",
                json!({"comp": inner, "kind": "solid", "name": "InnerSolid"}),
            )
            .unwrap();
        let outer = PrimPath::new(
            reg.execute(&mut stage, &author, "comp.create", json!({"name": "Outer"}))
                .unwrap()
                .output["path"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let precomp = PrimPath::new(
            reg.execute(
                &mut stage,
                &author,
                "layer.create",
                json!({"comp": outer, "kind": "pre_comp", "source": inner, "name": "Pre"}),
            )
            .unwrap()
            .output["path"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        stage
            .transact(&author, "hide collapsed precomp", |tx| {
                tx.apply(bae_model::Op::SetAttr {
                    path: precomp.clone(),
                    attr: "enabled".into(),
                    spec: Some(bae_model::AttrSpec::with_value(Value::Bool(false))),
                })?;
                tx.apply(bae_model::Op::SetAttr {
                    path: precomp.clone(),
                    attr: "collapse_transformation".into(),
                    spec: Some(bae_model::AttrSpec::with_value(Value::Bool(true))),
                })
            })
            .unwrap();

        let async_eval = AsyncEval::default();
        let t = FrameRate::from_fps(30.0).frame_to_time(5);

        let mut hidden_out = None;
        for _ in 0..40 {
            if let Some(c) = async_eval.evaluate_comp(&stage, &outer, t, Vec::new(), None, None)
                && c.time == t
            {
                hidden_out = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            hidden_out
                .expect("hidden comp")
                .layer(&precomp)
                .unwrap()
                .skipped
        );

        // Selecting a hidden collapsed pre-comp must evaluate both the layer and
        // its nested composition so viewer bounds/snapping match the sync path.
        async_eval.set_selected_layers(&outer, std::slice::from_ref(&precomp));
        let mut selected_out = None;
        for _ in 0..40 {
            if let Some(c) = async_eval.evaluate_comp(&stage, &outer, t, Vec::new(), None, None)
                && c.time == t
                && !c.layer(&precomp).unwrap().skipped
            {
                selected_out = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let layer = selected_out
            .expect("selected collapsed precomp should be evaluated")
            .layer(&precomp)
            .unwrap()
            .clone();
        match &layer.source {
            bae_anim::LayerSource::Comp {
                nested: Some(nested),
                ..
            } => {
                assert!(
                    !nested.unseen,
                    "selected collapsed pre-comp must not be left unseen"
                );
                assert_eq!(nested.layers.len(), 1);
            }
            other => panic!("expected evaluated nested comp, got {other:?}"),
        }
    }
}
