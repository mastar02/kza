//! Count rows, never attempts. Capture the same state at retirement as in a
//! live snapshot, without opening the sealed results or inspecting their text.
use super::{Check, Failure, Segment};
use nexa_proto::v1::ArchiveWorkRows;

impl Check {
    fn pending(self) -> bool {
        matches!(self, Self::Ready | Self::Running)
    }

    fn failed(self) -> bool {
        matches!(self, Self::Failed(_))
    }

    // A valid response whose text was empty or outside the score limits
    // ends that read. Keep malformed replies (RC1 8) and operational failures
    // on the strict schedule. No rejected text is retained or counted as done.
    fn settled_text(self) -> bool {
        matches!(
            self,
            Self::Done
                | Self::Failed(
                    Failure::Empty
                        | Failure::NoSpeech
                        | Failure::Logprob
                        | Failure::NoSpeechLogprob
                        | Failure::Compression
                        | Failure::NoSpeechCompression
                        | Failure::LogprobCompression
                        | Failure::AllFilters
                )
        )
    }
}

impl Segment {
    fn completed(&self, trials_done: bool) -> bool {
        self.check == Check::Done && self.comparison.check == Check::Done && trials_done
    }

    // An unrelated comparison may start before this expiry and survive the
    // purge. Both clocks still retire the old row and record every failure.
    // An early wall-clock expiry observed outside the worker still interrupts.
    pub(super) fn settled_conversation(&self) -> bool {
        self.session.is_some()
            && self.kind == super::Source::Published(super::UtteranceKind::Ambient)
            && self.check.settled_text()
            && self.comparison.check.settled_text()
            && self
                .signals
                .as_ref()
                .is_none_or(|s| s.assigned_checks().all(|check| check == Check::Done))
    }
}

fn count(total: &mut u32, present: bool) {
    *total = total.saturating_add(u32::from(present));
}

#[cfg(test)]
#[test]
fn rw103_only_rejected_text_with_a_valid_response_can_settle_a_failed_read() {
    use Failure::*;
    for cause in [
        Empty,
        NoSpeech,
        Logprob,
        NoSpeechLogprob,
        Compression,
        NoSpeechCompression,
        LogprobCompression,
        AllFilters,
    ] {
        let check = Check::Failed(cause);
        assert!(check.failed() && check.settled_text());
    }
    for cause in [Quality, Timeout, Interrupted, Busy, Operation, Storage] {
        assert!(!Check::Failed(cause).settled_text());
    }
    assert!(!Check::Ready.settled_text() && !Check::Running.settled_text());
    assert!(Check::Done.settled_text());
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
