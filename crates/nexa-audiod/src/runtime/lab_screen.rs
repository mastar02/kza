//! BA14. A single synthetic wave. Neither the callback nor the counters
//! provide a way to submit a recording, hold a permit or replay a verdict.
use super::lab_probe::LabPulseStages;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use uuid::Uuid;

/// A fixed predicate over the verifier's complete, unmodified reading.
pub struct LabProbeScreen {
    accepts: fn(&str) -> bool,
    enforce: bool,
    passage: Option<Arc<Passage>>,
    checked: AtomicU64,
    matched: AtomicU64,
    published: AtomicU64,
    matched_and_published: AtomicU64,
}

impl std::fmt::Debug for LabProbeScreen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabProbeScreen")
            .field("enforce", &self.enforce)
            .field("counts", &self.counts())
            .finish_non_exhaustive()
    }
}

impl LabProbeScreen {
    /// Observation alone never changes a decision. Enforcement can only veto.
    #[must_use]
    pub fn new(accepts: fn(&str) -> bool, enforce: bool) -> Self {
        Self {
            accepts,
            enforce,
            passage: None,
            checked: AtomicU64::new(0),
            matched: AtomicU64::new(0),
            published: AtomicU64::new(0),
            matched_and_published: AtomicU64::new(0),
        }
    }

    /// Read after joining the publisher. In order: checked, matched,
    /// successfully published, and both matched and successfully published.
    #[must_use]
    pub fn counts(&self) -> [u64; 4] {
        [
            self.checked.load(Relaxed),
            self.matched.load(Relaxed),
            self.published.load(Relaxed),
            self.matched_and_published.load(Relaxed),
        ]
    }

    pub(super) fn check(self: Arc<Self>, text: &str) -> Option<Checked> {
        let matched = (self.accepts)(text);
        self.checked.fetch_add(1, Relaxed);
        if matched {
            self.matched.fetch_add(1, Relaxed);
        } else if self.enforce {
            return None;
        }
        Some(Checked {
            screen: self,
            matched,
        })
    }
}

/// Local to the synchronous handoff. Dropped unused on any later failure.
pub(super) struct Checked {
    screen: Arc<LabProbeScreen>,
    matched: bool,
}

impl Checked {
    pub(super) fn published(self) {
        self.screen.published.fetch_add(1, Relaxed);
        if self.matched {
            self.screen.matched_and_published.fetch_add(1, Relaxed);
        }
    }
}

/// One synthetic opportunity. The receipt joins on the recording's existing
/// identifier in memory, never on a shared wake kind, text or confidence.
#[derive(Default)]
pub(super) struct Passage {
    pub(super) stages: Arc<LabPulseStages>,
    started: AtomicBool,
    invalid: AtomicBool,
    id: OnceLock<Uuid>,
    result: OnceLock<&'static str>,
    receipt: OnceLock<usize>,
}

impl Passage {
    pub(super) fn identify(&self, id: Uuid) {
        if self.id.set(id).is_err() {
            self.invalid.store(true, Relaxed);
        }
    }

    pub(super) fn finish(&self, reason: &'static str) {
        if self.result.set(reason).is_err() {
            self.invalid.store(true, Relaxed);
        }
    }
}

impl LabProbeScreen {
    /// HX894 observes one opportunity without enforcing the literal predicate.
    #[must_use]
    pub fn diagnostic(accepts: fn(&str) -> bool) -> Self {
        Self {
            passage: Some(Arc::default()),
            ..Self::new(accepts, false)
        }
    }

    /// One capture epoch and one opportunity, even when no recording arrives.
    /// An incompatible observer invalidates only the report, never the stream.
    pub(super) fn begin(&self, rearm: bool) -> Option<Arc<Passage>> {
        let log = self.passage.as_ref()?;
        if log.started.swap(true, Relaxed) || rearm {
            log.invalid.store(true, Relaxed);
            return None;
        }
        Some(log.clone())
    }

    pub(super) fn passage(&self) -> Option<Arc<Passage>> {
        self.passage.clone()
    }

    /// Called at the synthetic subscriber before the identifier is moved.
    /// An unrelated publication never counts, even if its payload is identical.
    pub fn received(&self, id: &str, ordinal: usize) {
        if let Some(log) = &self.passage
            && let Some(expected) = log.id.get()
            && Uuid::parse_str(id).ok().as_ref() == Some(expected)
            && (ordinal == 0 || log.receipt.set(ordinal).is_err())
        {
            log.invalid.store(true, Relaxed);
        }
    }

    /// Consume after both workers have joined and the subscriber has finished.
    /// None means absent, ambiguous or still shared diagnostics. A valid report
    /// keeps handoff or receipt null when that event was not observed.
    #[must_use]
    pub fn snapshot(self) -> Option<serde_json::Value> {
        let literal = self.counts();
        let log = Arc::try_unwrap(self.passage?).ok()?;
        if !log.started.into_inner() || log.invalid.into_inner() || literal[0] > 1 {
            return None;
        }
        let stages = Arc::try_unwrap(log.stages).ok()?;
        Some(serde_json::json!({
            "probe":stages.snapshot(),
            "handoff":log.result.get(),
            "literal":literal,
            "receipt":log.receipt.get(),
        }))
    }
}
