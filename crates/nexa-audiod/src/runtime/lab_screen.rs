//! BA14. A single synthetic wave. Neither the callback nor the counters
//! provide a way to submit a recording, hold a permit or replay a verdict.
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A fixed predicate over the verifier's complete, unmodified reading.
pub struct LabProbeScreen {
    accepts: fn(&str) -> bool,
    enforce: bool,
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
