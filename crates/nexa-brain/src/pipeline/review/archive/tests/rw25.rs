//! Work accounting across the private archive lifecycle. Synthetic inputs only.
#![allow(clippy::unwrap_used)]
use super::signal_trials::{insert, paired, result, take};
use super::*;
use prost::Message;

const NOW: u64 = 14_000;

// The shared insert fixture fails both earlier reads. Only these four
// counters may change when its last assigned trial finishes.
pub(super) fn expect_finished_trials(expected: &mut CommandReviewStatus, success: bool) {
    let live = expected
        .archive_work
        .as_mut()
        .unwrap()
        .retained
        .as_mut()
        .unwrap();
    assert_eq!(
        (live.rows, live.trials_eligible, live.any_failed),
        (1, 1, 1)
    );
    assert_eq!((live.any_pending, live.trials_pending), (1, 1));
    assert_eq!((live.trials_completed, live.trials_failed), (0, 0));
    live.any_pending = 0;
    live.trials_pending = 0;
    live.trials_completed = u32::from(success);
    live.trials_failed = u32::from(!success);
}

fn snapshot(a: &Archive) -> ArchiveWork {
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    let decoded = CommandReviewStatus::decode(status.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded, status);
    let work = decoded.archive_work.unwrap();
    assert_eq!(work.evicted.unwrap().rows, status.archive_evicted);
    assert!(work.expired.is_some());
    let live = work.retained.unwrap();
    assert_eq!(live.rows, status.saved_requests + status.saved_segments);
    assert_eq!(live.recheck_failed, status.recheck_failed);
    assert_eq!(live.comparison_failed, status.comparison_failed);
    assert_eq!(
        live.rows,
        status.rechecked + live.recheck_failed + live.recheck_pending
    );
    assert_eq!(
        live.rows,
        status.comparison_completed + live.comparison_failed + live.comparison_pending
    );
    work
}

fn done(a: &mut Archive) {
    let (id, mut ticket, mut request) = take(a);
    assert!(ticket.prepare(&mut request));
    a.finish_signal(id, ticket, Ok(&result("prueba")));
}

#[test]
fn all_assigned_jobs_must_succeed_and_only_an_attachment_adds_a_fourth_job() {
    for n in [0, 3, 4] {
        let mut a = Archive::new().unwrap();
        let u = if n == 0 {
            clip(1, 12_000, K::Command)
        } else {
            paired(1, K::Command)
        };
        assert!(a.insert(0, 1_000, &u, NOW, None));
        if n == 4 {
            let request = a.other_request(0, &u, NOW).unwrap();
            let other = 2048_i16.to_le_bytes().repeat(request.samples as usize);
            assert!(a.attach_other(0, request.index, &other, NOW + 1));
        }
        let (id, _) = a.next("es").unwrap();
        let eligible = u32::from(n > 0);
        assert_eq!(
            snapshot(&a).retained.unwrap(),
            ArchiveWorkRows {
                rows: 1,
                recheck_pending: 1,
                comparison_pending: 1,
                trials_eligible: eligible,
                trials_pending: eligible,
                any_pending: 1,
                ..Default::default()
            }
        );
        a.finish(id, Ok(&response("prueba")));
        assert_eq!(a.comparison(NOW + 18_000).unwrap().0, id);
        let partial = snapshot(&a).retained.unwrap();
        assert_eq!(
            (
                partial.recheck_pending,
                partial.comparison_pending,
                partial.completed
            ),
            (0, 1, 0)
        );
        let third = TranscribeResponse {
            model_id: comparison::MODEL.into(),
            ..response("prueba")
        };
        a.finish_comparison(id, Ok(&third));
        for _ in 0..n {
            let partial = snapshot(&a).retained.unwrap();
            assert_eq!((partial.trials_pending, partial.any_pending), (1, 1));
            assert_eq!((partial.trials_completed, partial.completed), (0, 0));
            done(&mut a);
        }
        assert_eq!(
            snapshot(&a).retained.unwrap(),
            ArchiveWorkRows {
                rows: 1,
                trials_eligible: eligible,
                trials_completed: eligible,
                completed: 1,
                completed_with_trials: eligible,
                ..Default::default()
            }
        );
    }
}

#[test]
fn capacity_snapshots_a_running_job_once_and_keeps_overlapping_failures() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::Command)); // Both initial passes failed.
    let (id, retry, _) = take(&mut a);
    a.finish_signal(id, retry, Err(Failure::Interrupted));
    let queued = snapshot(&a).retained.unwrap();
    assert_eq!((queued.trials_pending, queued.trials_failed), (1, 0));
    let (_, current, _) = take(&mut a);
    a.finish_signal(id, retry, Ok(&result("tardía")));
    assert_eq!(snapshot(&a).retained.unwrap(), queued);
    a.finish_signal(id, current, Err(Failure::Operation));
    let (_, running, _) = take(&mut a);
    let before = snapshot(&a).retained.unwrap();
    assert_eq!(
        before,
        ArchiveWorkRows {
            rows: 1,
            trials_eligible: 1,
            trials_pending: 1,
            any_pending: 1,
            recheck_failed: 1,
            comparison_failed: 1,
            trials_failed: 1,
            any_failed: 1,
            ..Default::default()
        }
    );
    a.max_bytes = a.used;
    assert!(a.insert(0, 1_000, &paired(2, K::Command), NOW, None));
    let after = snapshot(&a);
    assert_eq!(after.evicted, Some(before));
    assert_eq!(after.expired.unwrap().rows, 0);
    assert_eq!(after.retained.unwrap().recheck_pending, 1);
    a.finish_signal(id, running, Ok(&result("tardía")));
    assert_eq!(snapshot(&a), after);
}

#[tokio::test(start_paused = true)]
async fn either_clock_expires_once_before_capacity_and_forget_is_separate() {
    for (civil, monotonic) in [(true, false), (false, true), (true, true)] {
        let mut a = Archive::new().unwrap();
        insert(&mut a, &paired(1, K::Command));
        for _ in 0..3 {
            done(&mut a);
        }
        let row = snapshot(&a).retained.unwrap();
        assert_eq!(
            (row.trials_completed, row.any_failed, row.any_pending),
            (1, 1, 0)
        );
        assert_eq!((row.completed, row.completed_with_trials), (0, 0));
        let until = a.rows[0].until;
        let now = if civil { until } else { NOW };
        if monotonic {
            tokio::time::advance(a.rows[0].deadline - Instant::now()).await;
        }
        a.max_bytes = a.used;
        let u = clip(2, now, K::Command);
        assert!(a.insert(1, 1_000, &u, now, None));
        assert!(!a.purge(now));
        assert_eq!(snapshot(&a).expired, Some(row));
        a.forget(&u.utterance_id);
        assert!(!a.purge(u64::MAX));
        assert_eq!(
            snapshot(&a),
            ArchiveWork {
                retained: Some(Default::default()),
                evicted: Some(Default::default()),
                expired: Some(row)
            }
        );
    }
}

#[test]
fn counters_saturate_independently() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert(0, 1_000, &paired(1, K::Command), NOW, None));
    a.expired.rows = u32::MAX;
    a.expired.any_pending = u32::MAX;
    a.expired.recheck_pending = u32::MAX - 1;
    assert!(a.purge(u64::MAX));
    let totals = snapshot(&a).expired.unwrap();
    assert_eq!(totals.rows, u32::MAX);
    assert_eq!(totals.any_pending, u32::MAX);
    assert_eq!(totals.recheck_pending, u32::MAX);
    assert_eq!(totals.trials_pending, 1);
    assert_eq!(totals.any_failed, 0);
}

#[test]
fn an_older_status_preserves_evictions_but_cannot_claim_work_coverage() {
    #[derive(Clone, PartialEq, Message)]
    struct OlderStatus {
        #[prost(uint32, tag = "20")]
        archive_evicted: u32,
    }

    let mut a = Archive::new().unwrap();
    assert!(a.insert(0, 1_000, &clip(1, 12_000, K::Command), NOW, None));
    a.max_bytes = a.used;
    assert!(a.insert(0, 1_000, &clip(2, 12_000, K::Command), NOW, None));
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    assert_eq!(status.archive_work.unwrap().evicted.unwrap().rows, 1);
    let older = OlderStatus::decode(status.encode_to_vec().as_slice()).unwrap();
    assert_eq!(older.archive_evicted, 1);
    let partial = CommandReviewStatus::decode(older.encode_to_vec().as_slice()).unwrap();
    assert_eq!(partial.archive_evicted, 1);
    assert!(partial.archive_work.is_none());
}
