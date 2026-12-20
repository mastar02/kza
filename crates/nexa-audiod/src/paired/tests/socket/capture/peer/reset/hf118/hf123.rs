//! HF123-P. Synthetic callback and real peer-worker checks. Timings here
//! are not estimates of the cost of either native model.
use super::*;
use std::sync::{Barrier, mpsc};
use std::thread;
use worker::Readers;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_four_room_coverage_and_inverted_levels_as_serial() {
    let engines = engines();
    let study = Arc::new(data(4));
    let serial = stats::compare::<4>(&study, &engines, Condition::Identity, 4).await;
    let parallel =
        stats::compare_with::<4>(&study, Readers::Scoped(&engines), Condition::Identity, 4).await;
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
    // One VAD check, a start and end check and two per frame in cold.
    assert_eq!(measured["scoped"]["relayed_checks"], 32 * (3 + 2 * FRAMES));
    let levels = stats::compare_with::<1>(
        &Arc::new(data(6)),
        Readers::Scoped(&engines),
        Condition::Levels,
        6,
    )
    .await;
    for detector in ["voice", "wake"] {
        let field = format!("{detector}_neither_peer_live_both");
        assert_eq!(levels["with_wake"][&field], serde_json::json!([0, 3, 3, 0]));
        assert_eq!(
            levels["with_wake"][format!("lower_live_{field}")],
            serde_json::json!([0, 1, 2, 0])
        );
    }
}

#[tokio::test]
async fn real_room_revocation_absence_expiry_and_short_window() {
    let report = worker::controls_with(&Arc::new(data(4)), Readers::Scoped(&engines())).await;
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
async fn failed_vad_cannot_earn_a_wake_even_when_both_readers_ran() {
    let mut study = data(2);
    study.vad = Arc::new(|_, valid| {
        assert!(valid());
        None
    });
    let row = worker::batch::<1>(
        &Arc::new(study),
        Some(Readers::Scoped(&engines())),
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
    assert!(row.trace.scoped[0].scores_returned);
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
    let failed =
        stats::compare_with::<1>(&study, Readers::Scoped(&[failure]), Condition::Identity, 2).await;
    assert_eq!(failed["lost_peer"], 0);
    assert_eq!(failed["with_wake"]["reset_pairs"], 2);
    assert_eq!(failed["with_wake"]["scoped"]["wake_returned"], 0);
    assert_eq!(failed["with_wake"]["complete"], 0);
    assert_eq!(failed["pass"], false);
    let mut wrong = data(2);
    wrong.reference[1][FRAMES - 1] ^= 1;
    assert!(!crossed(&wrong.reference[1]));
    let drift = stats::compare_with::<1>(
        &Arc::new(wrong),
        Readers::Scoped(&engines()),
        Condition::Identity,
        2,
    )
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
        let read = parallel::measure(pcm, &valid, &vad, &wake);
        assert_eq!(read.voice, Some(true));
        assert!(read.scores.is_some());
        assert!(!read.stopped);
        assert!(read.timing.overlap > Duration::ZERO);
        assert!(read.timing.wall >= read.timing.vad.max(read.timing.wake));
        assert!(read.timing.overlap <= read.timing.vad.min(read.timing.wake));
        assert_eq!(calls.get(), read.timing.checks + 1);
        assert_eq!(read.timing.checks, 4 + 2 * FRAMES);
    });
}

#[test]
fn a_single_denial_is_terminal_including_the_post_join_check() {
    bounded(|| {
        let study = data(2);
        for denied in [1, 15, 4 + 2 * FRAMES] {
            let calls = Cell::new(0);
            let read = parallel::measure(
                study.raw(0),
                &|| {
                    calls.set(calls.get() + 1);
                    calls.get() != denied
                },
                study.vad.as_ref(),
                &engines()[0],
            );
            assert!(read.stopped);
            assert!(read.scores.is_none() && read.voice.is_none());
            assert_eq!(calls.get(), read.timing.checks + 1);
            assert!(calls.get() >= denied);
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
                None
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
        // The first two checks let cold enter its first score. Once the
        // barrier opens, both readers need an answer and neither gets one.
        let calls = Cell::new(0);
        let valid = || {
            calls.set(calls.get() + 1);
            assert!(calls.get() <= 2, "synthetic owner failure");
            true
        };
        let study = data(2);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            parallel::measure(study.raw(0), &valid, &vad, &wake)
        }));
        assert!(result.is_err());
        assert_eq!(calls.get(), 3);
        assert_eq!(denied.load(SeqCst), 1);
        assert!(wake.try_lock().is_ok());
    });
}
