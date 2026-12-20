//! RW25. Aggregate diagnostics from the current private review window only.
//! Ignore a missing or inconsistent extension without blocking a pause.

use super::{ArchiveWorkRows, CommandReviewStatus, Value, json};

// Counts refer to sets of rows. Check bounds on their union without assuming
// independence or that a pending trial and a failed one are mutually exclusive.
fn union(n: u32, counts: &[u32]) -> bool {
    counts.iter().all(|&v| v <= n) && n <= counts.iter().copied().fold(0, u32::saturating_add)
}

fn rows(r: &ArchiveWorkRows) -> Option<Value> {
    let incomplete = r.rows.checked_sub(r.completed)?;
    let trial_gaps = r.trials_eligible.checked_sub(r.trials_completed)?;
    // A saturated exit count cannot support a reliable fraction.
    if r.rows == u32::MAX
        || r.trials_eligible > r.rows
        || r.completed_with_trials > r.completed.min(r.trials_completed)
        || r.completed - r.completed_with_trials > r.rows - r.trials_eligible
        || r.recheck_failed.checked_add(r.recheck_pending)? > incomplete
        || r.comparison_failed.checked_add(r.comparison_pending)? > incomplete
        || !union(trial_gaps, &[r.trials_pending, r.trials_failed])
        || !union(incomplete, &[r.any_pending, r.any_failed])
        || !union(
            r.any_pending,
            &[r.recheck_pending, r.comparison_pending, r.trials_pending],
        )
        || !union(
            r.any_failed,
            &[r.recheck_failed, r.comparison_failed, r.trials_failed],
        )
    {
        return None;
    }
    Some(json!({
        "rows": r.rows, "completed": r.completed, "completed_with_trials": r.completed_with_trials,
        "recheck_pending": r.recheck_pending, "comparison_pending": r.comparison_pending,
        "trials_eligible": r.trials_eligible, "trials_pending": r.trials_pending,
        "any_pending": r.any_pending, "recheck_failed": r.recheck_failed,
        "comparison_failed": r.comparison_failed, "trials_failed": r.trials_failed,
        "any_failed": r.any_failed, "trials_completed": r.trials_completed,
    }))
}

pub(super) fn summary(v: &CommandReviewStatus) -> Option<Value> {
    if !v.private_mode || !v.enabled || v.persistence_failed {
        return None;
    }
    let work = v.archive_work.as_ref()?;
    let held = work.retained.as_ref()?;
    let evicted = work.evicted.as_ref()?;
    if v.archive_evicted != evicted.rows
        || v.saved_requests.checked_add(v.saved_segments)? != held.rows
        || v.recheck_failed != held.recheck_failed
        || v.comparison_failed != held.comparison_failed
        || v.recheck_changed > v.rechecked
        || v.comparison_changed > v.comparison_completed
        || v.rechecked
            .checked_add(v.recheck_failed)?
            .checked_add(held.recheck_pending)?
            != held.rows
        || v.comparison_completed
            .checked_add(v.comparison_failed)?
            .checked_add(held.comparison_pending)?
            != held.rows
    {
        return None;
    }
    Some(json!({
        "retained": rows(held)?,
        "evicted": rows(evicted)?,
        "expired": rows(work.expired.as_ref()?)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_proto::v1::ArchiveWork;

    fn snapshot() -> CommandReviewStatus {
        // A succeeds, B lacks a series and fails the second read, C waits
        // for the third and a trial, D has both kinds of unfinished work.
        let mixed = ArchiveWorkRows {
            rows: 4,
            completed: 1,
            completed_with_trials: 1,
            recheck_pending: 1,
            comparison_pending: 1,
            trials_eligible: 3,
            trials_pending: 2,
            any_pending: 2,
            recheck_failed: 1,
            comparison_failed: 1,
            trials_failed: 1,
            any_failed: 2,
            trials_completed: 1,
        };
        CommandReviewStatus {
            enabled: true,
            private_mode: true,
            saved_requests: 3,
            saved_segments: 1,
            rechecked: 2,
            recheck_failed: 1,
            comparison_completed: 2,
            comparison_failed: 1,
            archive_evicted: 7,
            archive_work: Some(ArchiveWork {
                retained: Some(mixed),
                expired: Some(Default::default()),
                evicted: Some(ArchiveWorkRows {
                    rows: 7,
                    completed: 7,
                    ..Default::default()
                }),
            }),
            ..Default::default()
        }
    }

    #[test]
    fn groups_keep_real_zeroes_and_do_not_sum_overlapping_statuses() {
        let js = super::super::review(snapshot());
        let s = &js["archive_work"];
        assert_eq!(s.as_object().unwrap().len(), 3);
        assert_eq!(s["retained"].as_object().unwrap().len(), 13);
        assert_eq!(s["retained"]["any_pending"], 2);
        assert_eq!(s["retained"]["any_failed"], 2);
        assert_eq!(s["retained"]["completed_with_trials"], 1);
        assert_eq!(s["evicted"]["completed"], 7);
        assert_eq!(s["expired"]["rows"], 0);
    }

    #[test]
    fn private_live_window_and_complete_consistent_counters_required() {
        type Edit = fn(&mut CommandReviewStatus);
        for edit in [
            (|s: &mut CommandReviewStatus| s.enabled = false) as Edit,
            |s| s.persistence_failed = true,
            |s| s.private_mode = false,
            |s| s.archive_work = None,
            |s| s.archive_work.as_mut().unwrap().expired = None,
            |s| s.saved_requests = u32::MAX,
            |s| s.archive_evicted = 99,
            |s| s.rechecked = 3,
            |s| s.recheck_changed = 3,
            |s| s.recheck_failed = 0,
            |s| s.comparison_changed = 3,
            |s| s.comparison_completed = u32::MAX,
        ] {
            let mut s = snapshot();
            edit(&mut s);
            assert!(summary(&s).is_none());
            let flagged =
                s.enabled && !s.persistence_failed && s.private_mode && s.archive_work.is_some();
            let js = super::super::review(s);
            assert!(js.get("archive_work").is_none());
            assert_eq!(
                js.get("archive_work_unavailable"),
                flagged.then_some(&Value::Bool(true))
            );
            assert!(js.get("enabled").is_some());
        }
    }

    #[test]
    fn impossible_coverage_or_saturation_never_becomes_a_percentage() {
        type Edit = fn(&mut ArchiveWorkRows);
        for edit in [
            (|r: &mut ArchiveWorkRows| r.trials_failed = 3) as Edit,
            |r| r.any_pending = 1,
            |r| r.any_failed = 0,
            |r| r.completed_with_trials = 2,
            |r| r.completed = 5,
            |r| r.any_failed = 4,
            |r| r.trials_pending = 0,
            |r| r.trials_completed = 4,
            |r| r.trials_eligible = 5,
            |r| r.comparison_pending = u32::MAX,
            |r| r.recheck_pending = 3,
            |r| r.rows = u32::MAX,
        ] {
            let mut r = snapshot().archive_work.unwrap().retained.unwrap();
            edit(&mut r);
            assert!(rows(&r).is_none());
            let mut status = snapshot();
            status.archive_work.as_mut().unwrap().expired = Some(r);
            assert!(summary(&status).is_none());
            let rows = status.archive_work.as_mut().unwrap();
            std::mem::swap(&mut rows.expired, &mut rows.evicted);
            status.archive_evicted = rows.evicted.as_ref().unwrap().rows;
            assert!(summary(&status).is_none());
        }
    }
}
