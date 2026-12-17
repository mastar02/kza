//! RW12. Conservative preflight only. Leave reservation and quotas to next_work.
use super::*;
use crate::pipeline::review::COMPARISON_RPC;

impl Archive {
    pub(in crate::pipeline::review) fn rw12_transcript_due(&self, now: u64) -> bool {
        let running = self
            .rows
            .iter()
            .filter(|r| r.comparison.check == Check::Running);
        let finish_by = now.saturating_add(COMPARISON_RPC.as_millis() as u64);
        // If a signal could take precedence, abstain even when the view
        // might turn out to be unavailable. Never try to roll back a pick.
        running.count() == 1
            && self.rows.iter().any(|r| r.check == Check::Ready)
            && !self.prefer_comparison(finish_by, Instant::now() + COMPARISON_RPC)
            && (self.order.passes_since_signal < 2
                || !self.rows.iter().any(|r| {
                    matches!(r.comparison.check, Check::Done | Check::Failed(_))
                        && r.signals.as_ref().is_some_and(|s| !s.rw9_terminal())
                }))
    }
}
