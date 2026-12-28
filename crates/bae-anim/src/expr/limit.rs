//! How long an expression may run: one with an endless loop ends in an error,
//! as in AE, and does not hold up the app for good.
//!
//! Counted are the turns of loops and the calls, and the time they take. What
//! an expression reads (`valueAtTime` of a property with an expression of its
//! own) counts for the one that reads it, too. One that did not come to an end
//! gets little time from then on, on every thread, until it does come to one:
//! what it loops over may have been changed.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The error of an expression that was stopped.
pub(crate) const ENDLESS: &str = "The expression does not come to an end (an endless loop?)";

#[derive(Clone, Copy, Debug)]
struct Most {
    /// Turns and calls that are never too many: on a slow computer it is not
    /// the expression's fault that they take long.
    turns: u64,
    time: Duration,
    /// However few turns there were.
    in_all: Duration,
}

const FULL: Most = Most {
    turns: 20_000_000,
    time: Duration::from_secs(5),
    in_all: Duration::from_secs(20),
};

/// For one that did not come to an end before.
const AGAIN: Most = Most {
    turns: 1_000_000,
    time: Duration::from_millis(100),
    in_all: Duration::from_millis(400),
};

/// Between two looks at the clock nothing takes longer: the computer slept.
const LONGEST_STEP: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug)]
struct Spent {
    most: Most,
    turns: u64,
    time: Duration,
    looked: Option<Instant>,
    over: bool,
    cancelled: bool,
}

#[derive(Clone)]
struct CancelState {
    token: Arc<AtomicU64>,
    expected: u64,
    triggered: bool,
}

thread_local! {
    /// Of the innermost expression that is running.
    static SPENT: Cell<Option<Spent>> = const { Cell::new(None) };
    /// Optional cooperative cancellation token installed for the current evaluation.
    static CANCEL: RefCell<Option<CancelState>> = const { RefCell::new(None) };
}

/// Runs `f` with a cooperative cancellation token. When `token.load(Relaxed)`
/// diverges from `expected`, running expressions stop at the next `spend()`
/// check without recording endless-loop errors. Returns `(result, cancelled)`.
pub fn with_cancel<R>(token: &Arc<AtomicU64>, expected: u64, f: impl FnOnce() -> R) -> (R, bool) {
    struct Guard(Option<CancelState>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CANCEL.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = CANCEL.with(|c| {
        c.borrow_mut().replace(CancelState {
            token: Arc::clone(token),
            expected,
            triggered: false,
        })
    });
    let _guard = Guard(prev);
    let result = f();
    let cancelled = CANCEL.with(|c| {
        c.borrow()
            .as_ref()
            .is_some_and(|s| s.triggered || s.token.load(Ordering::Relaxed) != s.expected)
    });
    (result, cancelled)
}

/// Whether the active cancellation token (if any) has been invalidated.
pub(crate) fn is_cancelled() -> bool {
    CANCEL.with(|c| {
        let mut slot = c.borrow_mut();
        let Some(state) = slot.as_mut() else {
            return false;
        };
        if !state.triggered && state.token.load(Ordering::Relaxed) != state.expected {
            state.triggered = true;
        }
        state.triggered
    })
}

/// Sources that did not come to an end, and how many.
static ENDLESS_ONES: Mutex<BTreeSet<Arc<str>>> = Mutex::new(BTreeSet::new());
static HOW_MANY: AtomicUsize = AtomicUsize::new(0);

fn is_endless(source: &Arc<str>) -> bool {
    HOW_MANY.load(Ordering::Relaxed) > 0
        && ENDLESS_ONES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(source)
}

fn set_endless(source: &Arc<str>, endless: bool) {
    let mut all = ENDLESS_ONES.lock().unwrap_or_else(PoisonError::into_inner);
    if endless {
        all.insert(source.clone());
    } else {
        all.remove(source);
    }
    HOW_MANY.store(all.len(), Ordering::Relaxed);
}

/// `turns` more were made. `true`: that is it, the expression has to stop.
pub(crate) fn spend(turns: u64) -> bool {
    let Some(mut spent) = SPENT.get() else {
        // Never interrupt QuickJS runtime/prelude initialization outside a
        // running user expression.
        return false;
    };
    if is_cancelled() {
        spent.cancelled = true;
        SPENT.set(Some(spent));
        return true;
    }
    let now = Instant::now();
    let step = spent.looked.map_or(Duration::ZERO, |at| now - at);
    spent.looked = Some(now);
    spent.time += step.min(LONGEST_STEP);
    spent.turns += turns;
    let most = spent.most;
    spent.over |=
        spent.time >= most.in_all || (spent.time >= most.time && spent.turns >= most.turns);
    SPENT.set(Some(spent));
    spent.over
}

/// An expression is running, until this is dropped.
pub(crate) struct Running<'a> {
    source: &'a Arc<str>,
    outer: Option<Spent>,
    /// It did not come to an end before.
    again: bool,
}

impl<'a> Running<'a> {
    pub(crate) fn start(source: &'a Arc<str>) -> Self {
        let outer = SPENT.get();
        let again = is_endless(source);
        let anew = |most| Spent {
            most,
            turns: 0,
            time: Duration::ZERO,
            looked: None,
            over: false,
            cancelled: false,
        };
        SPENT.set(Some(match outer {
            _ if again => anew(AGAIN),
            Some(outer) => outer,
            None => anew(FULL),
        }));
        Running {
            source,
            outer,
            again,
        }
    }

    /// It was stopped by the endless-loop limit (not cooperative cancellation).
    pub(crate) fn is_over(&self) -> bool {
        SPENT.get().is_some_and(|s| s.over && !s.cancelled)
    }

    /// It was stopped by cooperative cancellation.
    pub(crate) fn is_cancelled(&self) -> bool {
        SPENT.get().is_some_and(|s| s.cancelled) || is_cancelled()
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        let Some(spent) = SPENT.replace(self.outer) else {
            return;
        };
        if spent.cancelled {
            if let Some(mut outer) = self.outer {
                outer.cancelled = true;
                SPENT.set(Some(outer));
            }
            return;
        }
        if spent.over != self.again {
            set_endless(self.source, spent.over);
        }
        let Some(mut outer) = self.outer else {
            return;
        };
        if spent.over && !self.again {
            // Not the fault of the one that read it. (Once: from now on this
            // one does not take long.)
            outer.time = Duration::ZERO;
            outer.looked = None;
        } else if self.again {
            outer.time += spent.time;
            outer.turns += spent.turns;
            outer.looked = None;
        } else {
            outer = spent;
        }
        SPENT.set(Some(outer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_stops_immediately_without_marking_endless() {
        let token = Arc::new(AtomicU64::new(1));
        let source: Arc<str> = Arc::from("for (let i = 0; i < 1e9; i++) {}");
        let (stopped, cancelled) = with_cancel(&token, 1, || {
            let running = Running::start(&source);
            assert!(!spend(4096));
            token.store(2, Ordering::Relaxed);
            let hit = spend(4096);
            assert!(running.is_cancelled());
            assert!(!running.is_over());
            hit
        });
        assert!(stopped);
        assert!(cancelled);
        assert!(!is_endless(&source));
    }
}
