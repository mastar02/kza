//! Count rows, never attempts. Capture the same state at retirement as in a
//! live snapshot, without opening the sealed results or inspecting their text.
use super::{Check, Segment};
use nexa_proto::v1::ArchiveWorkRows;

impl Check {
    fn pending(self) -> bool {
        matches!(self, Self::Ready | Self::Running)
    }

    fn failed(self) -> bool {
        matches!(self, Self::Failed(_))
    }
}

impl Segment {
    fn completed(&self, trials_done: bool) -> bool {
        self.check == Check::Done && self.comparison.check == Check::Done && trials_done
    }

    // Only fully measured conversations can retire during an unrelated
    // comparison. A failed measurement is not a completed one.
    pub(super) fn completed_conversation(&self) -> bool {
        self.session.is_some()
            && self.kind == super::Source::Published(super::UtteranceKind::Ambient)
            && self.completed(
                self.signals
                    .as_ref()
                    .is_none_or(|s| s.assigned_checks().all(|check| check == Check::Done)),
            )
    }
}

fn count(total: &mut u32, present: bool) {
    *total = total.saturating_add(u32::from(present));
}

pub(super) fn record(totals: &mut ArchiveWorkRows, row: &Segment) {
    let recheck = row.check;
    let comparison = row.comparison.check;
    let eligible = row.signals.is_some();
    let mut trials_pending = false;
    let mut trials_failed = false;
    let mut trials_done = true;
    if let Some(series) = &row.signals {
        for check in series.assigned_checks() {
            trials_pending |= check.pending();
            trials_failed |= check.failed();
            trials_done &= check == Check::Done;
        }
    }
    let pending = recheck.pending() || comparison.pending() || trials_pending;
    let failed = recheck.failed() || comparison.failed() || trials_failed;
    let completed = row.completed(trials_done);

    totals.rows = totals.rows.saturating_add(1);
    count(&mut totals.recheck_pending, recheck.pending());
    count(&mut totals.comparison_pending, comparison.pending());
    count(&mut totals.trials_eligible, eligible);
    count(&mut totals.trials_pending, trials_pending);
    count(&mut totals.any_pending, pending);
    count(&mut totals.recheck_failed, recheck.failed());
    count(&mut totals.comparison_failed, comparison.failed());
    count(&mut totals.trials_failed, trials_failed);
    count(&mut totals.any_failed, failed);
    count(&mut totals.trials_completed, eligible && trials_done);
    count(&mut totals.completed, completed);
    count(&mut totals.completed_with_trials, completed && eligible);
}
