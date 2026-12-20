//! HF123-P. Synthetic callback and real peer-worker checks. Timings here
//! are not estimates of the cost of either native model.
use super::*;
use std::sync::{Barrier, mpsc};
use std::thread;
use worker::Readers;

// The successful synthetic VAD checks once. The native contract is
// declared at the Linux call site and uses the same gate.
fn scoped(readers: &[Wake]) -> Readers<'_> {
    Readers::Scoped {
        readers,
        vad_checks: 1,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_four_room_coverage_and_inverted_levels_as_serial() {
    let engines = engines();
    let study = Arc::new(data(4));
    let serial = stats::compare::<4>(&study, &engines, Condition::Identity, 4).await;
    let parallel = stats::compare_with::<4>(&study, scoped(&engines), Condition::Identity, 4).await;
    assert!(serial["with_wake"].get("scoped").is_none());
    assert!(parallel["baseline"].get("scoped").is_none());
    let measured = &parallel["with_wake"];
    for key in [
        "opportunities",
        "complete",
        "peer_assessed",
        "reset_pairs",
        "rounds",
        "voice_neither_peer_live_both",
        "wake_neither_peer_live_both",
        "mismatches",
        "wake_calls",
        "vad_calls",
    ] {
        assert_eq!(measured[key], serial["with_wake"][key], "{key}");
    }
    assert_eq!(measured["complete"], 16);
    assert_eq!(measured["mismatches"], 0);
    assert_eq!(measured["scoped"]["callbacks"], 32);
    assert_eq!(measured["scoped"]["both_returned"], 32);
    // Two handoffs, one VAD check, start/end and two per frame in cold.
    assert_eq!(measured["scoped"]["relayed_checks"], 32 * (5 + 2 * FRAMES));
    let levels =
        stats::compare_with::<1>(&Arc::new(data(6)), scoped(&engines), Condition::Levels, 6).await;
    let four =
        stats::compare_with::<4>(&Arc::new(data(6)), scoped(&engines), Condition::Levels, 6).await;
    for report in [&levels, &four, &parallel] {
        // Untimed VAD fixtures can finish before the sibling starts.
        // Check the handoffs directly, independent of incidental overlap.
        let scope = &report["with_wake"]["scoped"];
        let expected = report["rooms"].as_u64().unwrap() * report["windows"].as_u64().unwrap() * 2;
        assert_eq!(scope["callbacks"], expected);
        assert_eq!(scope["both_returned"], expected);
        assert_eq!(scope["vad_checks"], expected * 2);
        assert_eq!(scope["wake_checks"], expected * 53);
        assert_eq!(report["with_wake"]["mismatches"], 0);
        assert_eq!(report["with_wake"]["complete"], expected / 2);
        let overlaps = scope["overlapping"].as_u64().unwrap();
        assert!(overlaps <= expected);
        let timed = &report["with_wake"];
        assert_eq!(timed["vad_calls"], expected);
        assert_eq!(timed["wake_calls"], expected);
        let late = timed["elapsed_ge_500ms"].as_u64().unwrap();
        let peak = timed["peak_concurrency"].as_u64().unwrap();
        let worker_ok = timed["worker_p99_le_250ms"].as_bool().unwrap();
        let prep_ok = timed["prep_p99_le_1ms"].as_bool().unwrap();
        assert_eq!(
            timed["pass"],
            overlaps > 0
                && late == 0
                && peak == report["rooms"].as_u64().unwrap()
                && worker_ok
                && prep_ok
        );
        assert_eq!(report["lost_peer"], 0);
        assert_eq!(report["lost_reset"], 0);
        assert_eq!(report["gained_reset"], 0);
        assert_eq!(
            report["pass"],
            report["baseline"]["pass"] == true && report["with_wake"]["pass"] == true
        );
    }
    assert_eq!(four["with_wake"]["complete"], 24);
    for detector in ["voice", "wake"] {
        let field = format!("{detector}_neither_peer_live_both");
        assert_eq!(four["with_wake"][&field], serde_json::json!([0, 12, 12, 0]));
        assert_eq!(
            four["with_wake"][format!("lower_live_{field}")],
            serde_json::json!([0, 4, 8, 0])
        );
        assert_eq!(levels["with_wake"][&field], serde_json::json!([0, 3, 3, 0]));
        assert_eq!(
            levels["with_wake"][format!("lower_live_{field}")],
            serde_json::json!([0, 1, 2, 0])
        );
    }
}

#[tokio::test]
async fn real_room_revocation_absence_expiry_and_short_window() {
    let report = worker::controls_with(&Arc::new(data(4)), scoped(&engines())).await;
    assert_eq!(report["closed_during_wake"]["observed"], false);
    assert_eq!(report["closed_during_wake"]["stopped_in_callback"], true);
    assert!(report["closed_during_wake"]["reset_pair"].is_null());
    assert_eq!(report["expired_at_entry"]["elapsed_ge_500ms"], true);
    assert_eq!(report["expired_at_entry"]["wake_calls"], 0);
    assert_eq!(report["no_peer"]["vad_calls"], 0);
    assert_eq!(report["short"]["peer_assessed"], true);
    assert_eq!(report["short"]["reset_pair"], false);
}

#[tokio::test]
async fn failed_vad_cannot_earn_a_wake_or_count_as_withdrawal() {
    let mut study = data(2);
    study.vad = Arc::new(|_, valid| {
        assert!(valid());
        None
    });
    let row = worker::batch::<1>(
        &Arc::new(study),
        Some(scoped(&engines())),
        0,
        Condition::Identity,
        &Arc::default(),
    )
    .await
    .pop()
    .unwrap();
    assert!(row.worker && row.observed);
    assert!(!row.pair && !row.peer && !row.complete(true));
    assert_eq!(row.trace.scoped.len(), 1);
    assert!(!row.trace.stopped);
    assert_eq!(
        row.trace.oww.len(),
        usize::from(row.trace.scoped[0].wake.is_some())
    );
    assert!(!row.trace.scoped[0].voice_returned);
    assert_eq!(row.trace.wake, [None; 2]);
    assert_eq!(row.trace.voice, [None; 2]);
}

#[tokio::test]
async fn a_missing_or_one_bit_wrong_wake_preserves_vad_only() {
    let failure: Wake = Arc::new(Mutex::new(Box::new(FakeWake {
        frames: 0,
        fail_at: Some(24),
    })));
    let study = Arc::new(data(2));
    let failed = stats::compare_with::<1>(&study, scoped(&[failure]), Condition::Identity, 2).await;
    assert_eq!(failed["lost_peer"], 0);
    assert_eq!(failed["with_wake"]["reset_pairs"], 2);
    assert_eq!(failed["with_wake"]["scoped"]["wake_returned"], 0);
    assert_eq!(failed["with_wake"]["complete"], 0);
    assert_eq!(failed["pass"], false);
    let mut wrong = data(2);
    wrong.reference[1][FRAMES - 1] ^= 1;
    assert!(!crossed(&wrong.reference[1]));
    let drift =
        stats::compare_with::<1>(&Arc::new(wrong), scoped(&engines()), Condition::Identity, 2)
            .await;
    assert_eq!(drift["with_wake"]["reset_pairs"], 2);
    assert_eq!(drift["with_wake"]["complete"], 1);
    assert_eq!(drift["with_wake"]["mismatches"], 1);
    assert_eq!(drift["pass"], false);
}

// A test watchdog, independent of the production 500 ms cutoff. Keep
// blocked owners off the test executor, including in the unwind cases.
fn bounded(operation: impl FnOnce() + Send + 'static) {
    let (done, finished) = mpsc::channel();
    let job = thread::spawn(move || {
        operation();
        done.send(()).unwrap();
    });
    let result = finished.recv_timeout(Duration::from_secs(3));
    assert!(
        !matches!(result, Err(mpsc::RecvTimeoutError::Timeout)),
        "join timed out"
    );
    job.join().unwrap();
    result.unwrap();
}

struct Together(Option<Arc<Barrier>>);

impl WakeEngine for Together {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        if let Some(gate) = self.0.take() {
            gate.wait();
        }
        Ok(0.)
    }
}

#[test]
fn readers_really_overlap_and_checks_stay_on_the_borrowing_thread() {
    bounded(|| {
        let gate = Arc::new(Barrier::new(2));
        let wake: Wake = Arc::new(Mutex::new(Box::new(Together(Some(gate.clone())))));
        let owner = thread::current().id();
        let calls = Cell::new(0);
        let valid = || {
            assert_eq!(thread::current().id(), owner);
            calls.set(calls.get() + 1);
            true
        };
        let study = data(2);
        let pcm = study.raw(0);
        let address = pcm.as_ptr() as usize;
        let vad = move |slice: &[u8], current: &dyn Fn() -> bool| {
            assert_eq!(slice.as_ptr() as usize, address);
            assert!(current());
            gate.wait();
            current().then_some(true)
        };
        let read = parallel::measure(pcm, &valid, &vad, &wake).unwrap();
        assert_eq!(read.voice, Some(true));
        assert!(read.scores.is_some());
        assert!(!read.stopped);
        assert!(read.timing.overlap > Duration::ZERO);
        let (v, w) = (read.timing.vad.unwrap(), read.timing.wake.unwrap());
        assert!(read.timing.wall >= v.max(w));
        assert!(read.timing.overlap <= v.min(w));
        assert_eq!(calls.get(), read.timing.checks + 2);
        assert_eq!(read.timing.checks, 6 + 2 * FRAMES);
        assert_eq!(read.timing.checks_by_reader, [3, 3 + 2 * FRAMES]);
    });
}

#[test]
fn a_single_denial_is_terminal_including_the_post_join_check() {
    bounded(|| {
        let study = data(2);
        let last = 7 + 2 * FRAMES;
        for denied in [2, 15, last] {
            let calls = Cell::new(0);
            let read = parallel::measure(
                study.raw(0),
                &|| {
                    calls.set(calls.get() + 1);
                    calls.get() != denied
                },
                study.vad.as_ref(),
                &engines()[0],
            )
            .unwrap();
            assert!(read.stopped);
            assert!(read.scores.is_none() && read.voice.is_none());
            assert_eq!(calls.get(), read.timing.checks + 2);
            // At most one in-flight check from the other reader, then join.
            assert!((denied..=denied + 2).contains(&calls.get()));
            assert_eq!(read.timing.scores_returned, denied == last);
            if denied == 2 {
                assert!(read.timing.vad.is_none() && read.timing.wake.is_none());
            }
        }
    });
}

struct Panicking;
impl WakeEngine for Panicking {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        panic!("synthetic wake failure")
    }
}

#[test]
fn early_returns_and_panics_on_either_reader_or_owner_do_not_strand_checks() {
    bounded(|| {
        let study = data(2);
        for fault in 0..4 {
            let vad = move |_: &[u8], _: &dyn Fn() -> bool| {
                assert_ne!(fault, 1, "synthetic vad failure");
                (fault == 2).then_some(true)
            };
            let wake: Wake = if fault == 2 {
                Arc::new(Mutex::new(Box::new(Panicking)))
            } else {
                engines().remove(0)
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                parallel::measure(
                    study.raw(0),
                    &|| {
                        assert_ne!(fault, 3, "synthetic owner failure");
                        true
                    },
                    &vad,
                    &wake,
                )
            }));
            assert_eq!(result.is_err(), fault != 0);
            if let Ok(read) = result {
                let read = read.expect("fault zero reaches the readers");
                assert!(read.voice.is_none() && read.scores.is_none());
            }
            assert_eq!(Arc::strong_count(&wake), 1);
        }
    });
}

#[test]
fn owner_unwind_disconnects_both_rendezvous_before_join() {
    bounded(|| {
        let gate = Arc::new(Barrier::new(2));
        let wake: Wake = Arc::new(Mutex::new(Box::new(Together(Some(gate.clone())))));
        let denied = Arc::new(AtomicUsize::new(0));
        let seen = denied.clone();
        let vad = move |_: &[u8], current: &dyn Fn() -> bool| {
            gate.wait();
            if !current() {
                seen.fetch_add(1, SeqCst);
            }
            None
        };
        // Preflight, two handoffs and two wake checks reach the barrier.
        // The next request unwinds the owner, whichever reader sends first.
        let calls = Cell::new(0);
        let valid = || {
            calls.set(calls.get() + 1);
            assert!(calls.get() <= 5, "synthetic owner failure");
            true
        };
        let study = data(2);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            parallel::measure(study.raw(0), &valid, &vad, &wake)
        }));
        assert!(result.is_err());
        assert_eq!(calls.get(), 6);
        assert_eq!(denied.load(SeqCst), 1);
        assert!(wake.try_lock().is_ok());
    });
}

#[test]
fn preflight_and_both_handoffs_exclude_readers_that_ignore_their_own_check() {
    bounded(|| {
        let study = data(2);
        let pcm = study.raw(0);
        let unchecked = |_: &[u8], _: &dyn Fn() -> bool| panic!("unauthorized VAD handoff");
        let engine: Wake = Arc::new(Mutex::new(Box::new(Panicking)));
        assert!(parallel::measure(pcm, &|| false, &unchecked, &engine).is_none());
        let preflight = Cell::new(true);
        let read =
            parallel::measure(pcm, &|| preflight.replace(false), &unchecked, &engine).unwrap();
        assert!(read.stopped);
        assert!(read.timing.vad.is_none() && read.timing.wake.is_none());
        assert!((1..=2).contains(&read.timing.checks));
    });
}

#[test]
fn withdrawal_before_hashing_or_at_the_last_observer_check_cannot_escape() {
    bounded(|| {
        let mut study = data(2);
        study.peaks[0] = [0.; FRAMES];
        study.reference[0][24] ^= 1;
        let last = 9 + 2 * FRAMES;
        for denied in [1, 2, last] {
            let trace = Arc::new(Mutex::new(worker::Trace::default()));
            let observer = worker::observer(
                &study,
                [0, 0],
                Some(engines().remove(0)),
                true,
                trace.clone(),
                Arc::default(),
            );
            let calls = Cell::new(0);
            let valid = || {
                calls.set(calls.get() + 1);
                calls.get() != denied
            };
            let input = if denied == 1 { &[][..] } else { study.raw(0) };
            assert_eq!(observer(input, &valid), None);
            assert_eq!(calls.get(), denied);
            assert_eq!(observer(study.raw(0), &|| true), None);
            let log = trace.lock().unwrap();
            assert!(log.stopped && !log.mismatch);
            assert_eq!(log.voice, [None; 2]);
            assert_eq!(log.wake, [None; 2]);
            assert_eq!(log.scoped.len(), usize::from(denied == last));
        }
    });
}

#[tokio::test]
async fn voice_drift_alone_invalidates_the_comparison() {
    let mut study = data(2);
    study.vad = Arc::new(|_, valid| valid().then_some(true));
    let row =
        stats::compare_with::<1>(&Arc::new(study), scoped(&engines()), Condition::Identity, 2)
            .await;
    assert_eq!(row["with_wake"]["mismatches"], 1);
    assert_eq!(row["with_wake"]["complete"], 1);
    assert_eq!(row["with_wake"]["stopped_in_callback"], 0);
    assert_eq!(row["with_wake"]["pass"], false);
    assert_eq!(row["pass"], false);
}

#[test]
fn busy_wake_engine_does_not_claim_success_or_revoke_vad() {
    bounded(|| {
        let wake = engines().remove(0);
        let _held = wake.lock().unwrap();
        let study = data(2);
        let read = parallel::measure(study.raw(0), &|| true, study.vad.as_ref(), &wake).unwrap();
        assert!(!read.stopped && read.scores.is_none());
        assert!(read.timing.wake.is_none(), "busy engine never called");
        assert_eq!(read.voice, Some(true));
    });
}

#[test]
fn poisoned_wake_engine_cannot_be_confused_with_a_busy_detector() {
    bounded(|| {
        let wake = engines().remove(0);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = wake.lock().unwrap();
            panic!("synthetic poison");
        }));
        assert!(wake.is_poisoned());
        let study = data(2);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            parallel::measure(study.raw(0), &|| true, study.vad.as_ref(), &wake)
        }));
        let payload = result.err().expect("poison must fail on the wake reader");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"HF123 wake failed"));
    });
}
