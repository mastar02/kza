//! VF107-C. Begin after selection, with the same accelerated synthetic secondary
//! in every run. Barriers control dispatch and model completion independently.
//! Virtual time applies to Tokio deadlines, never the model's wall-clock metric.
use super::*;
use futures_util::FutureExt;
use std::sync::atomic::AtomicUsize;
use tokio::time;

mod residual;

const HANG: Duration = Duration::from_secs(5);

fn now() -> Instant {
    time::Instant::now().into_std()
}

// 24 frames, trigger and 13 frames to the endpoint. PCM still represents
// 80 ms per frame; the unpaced producer can deliver them much faster.
fn selected(arbiter: &WakeArbiter, epoch: u64) -> Recording {
    let end = now();
    let at = |i| end - Duration::from_millis(37 - i);
    let stamp = |i| FrameTime::new(at(i), at(i)).in_epoch(epoch);
    let mut proof = arbiter
        .quiet_proof(at(24), Duration::from_secs(2))
        .unwrap()
        .with_capture(stamp(24).with_preroll(Some((at(21), at(23)))));
    assert_eq!(proof.through() - end, Duration::from_millis(1487));
    let mut rec = Recording::new(UtteranceKind::MultiRateWake, 0.9);
    for i in 0..38 {
        let unix_ms = rec.time - (37 - i);
        let frame = FrameOrigin {
            index: i + 1,
            bound: AmbientStamp {
                at: at(i),
                unix_ms,
                source_bound_ms: unix_ms,
            },
            channels: None,
        };
        let sample = if (4..=28).contains(&i) { 0.125 } else { 0.001 };
        rec.append_stamped(&[sample; FRAME_SAMPLES], Some(frame));
        if i > 24 {
            proof.extend_capture(stamp(i));
        }
    }
    rec.time -= 13;
    rec.quiet_proof = Some(proof);
    assert_eq!(rec.sample_span.unwrap().1.index, 38);
    rec
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Delay {
    Dispatch,
    ModelLock,
    Service,
}

struct Hold(sync::Sender<()>, sync::Receiver<()>);

impl Hold {
    fn wait(self) {
        self.0.send(()).unwrap();
        self.1.recv_timeout(HANG).unwrap();
    }
}

struct Verifier {
    calls: Arc<AtomicUsize>,
    hold: Option<Hold>,
}

impl ShadowStt for Verifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(hold) = self.hold.take() {
            hold.wait();
        }
        assert_eq!(samples.len(), 46 * FRAME_SAMPLES);
        Ok(MARKER.into())
    }
}

// Only one blocking thread. The sentinel queued behind transcribe proves the
// join result is available before we poll the publisher, without a real sleep.
fn drain(release: sync::Sender<()>) {
    let (sentinel, done) = sync::channel();
    drop(tokio::task::spawn_blocking(move || {
        sentinel.send(()).unwrap()
    }));
    release.send(()).unwrap();
    done.recv_timeout(HANG).unwrap();
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Poll {
    BeforeRelease,
    BeforeReleaseKeepOpen,
    AfterCompletion(u64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rival {
    None,
    Withdrawn,
    QueuedPrimary,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Outcome {
    Secondary,
    WorkerTimeout,
    InvalidProof,
    NextTurn,
}

async fn simulate(ms: u64, delay: Delay, poll: Poll, rival: Rival, expected: Outcome) {
    let log = Log::default();
    let _guard = log.listen();
    let (service, gate, stop) = setup();
    let epoch = gate.epoch().unwrap();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let (busy, entered) = sync::channel();
    let (release, wait) = sync::channel();
    let hold = Hold(busy, wait);
    let (hold, lock) = match delay {
        Delay::Dispatch => {
            drop(tokio::task::spawn_blocking(move || hold.wait()));
            (None, None)
        }
        Delay::ModelLock => (None, Some(hold)),
        Delay::Service => (Some(hold), None),
    };
    let mut shadow = SharedShadow::new(Verifier {
        calls: calls.clone(),
        hold,
    });
    let (reached, at_lock) = sync::sync_channel(0);
    let held = lock.map(|hold| {
        shadow.before_model_lock = Some(reached);
        let model = Arc::clone(&shadow.model);
        let thread = std::thread::spawn(move || {
            let _guard = model.lock().unwrap();
            hold.wait();
        });
        // Occupy the model before dispatch without consuming the blocking lane.
        entered.recv_timeout(HANG).unwrap();
        assert!(shadow.model.try_lock().is_err());
        thread
    });
    let delivered = SecondaryDelivery::default();
    let (send, pending) = mpsc::channel(1);
    let start = now();
    send.try_send(selected(&arbiter, epoch)).unwrap();
    let publisher = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
    tokio::pin!(publisher);
    poll_pending(publisher.as_mut()).await;
    if held.is_some() {
        // Rendezvous after dispatch, immediately before the occupied lock.
        // No further deadline or cancellation check until after lock().
        at_lock.recv_timeout(HANG).unwrap();
        assert!(shadow.model.try_lock().is_err());
    } else {
        entered.recv_timeout(HANG).unwrap();
    }
    assert_eq!(shadow.permit.available_permits(), 0);
    let before = calls.load(Ordering::SeqCst);
    assert_eq!(before, usize::from(delay == Delay::Service));
    if rival != Rival::None {
        // Generation has changed even if no primary ever reaches the queue.
        time::advance(Duration::from_millis(400)).await;
        let room = if rival == Rival::Withdrawn {
            "peer"
        } else {
            ROOM
        };
        drop(arbiter.begin(room, now(), 0.85, 0.1));
    }
    time::advance(start + Duration::from_millis(ms) - now()).await;
    if rival == Rival::QueuedPrimary {
        let mut primary = Recording::new(UtteranceKind::Command, 0.9);
        primary.samples = vec![0.25; 20 * FRAME_SAMPLES];
        send.try_send(primary).unwrap();
    }
    if !matches!(poll, Poll::AfterCompletion(_)) {
        poll_pending(publisher.as_mut()).await;
    }
    let early = counts(&service).await;
    let cancelled = early.0 == 1;
    assert_eq!(
        cancelled,
        !matches!(poll, Poll::AfterCompletion(_))
            && matches!(expected, Outcome::WorkerTimeout | Outcome::NextTurn)
    );
    if cancelled {
        assert_eq!(early, (1, u64::from(expected == Outcome::NextTurn)));
        assert_eq!(calls.load(Ordering::SeqCst), before);
        if delay == Delay::ModelLock {
            assert!(shadow.model.try_lock().is_err());
        }
        assert_eq!(shadow.permit.available_permits(), 0);
        // Lab::replay can finish the room before the blocked job starts.
        if poll != Poll::BeforeReleaseKeepOpen {
            stop.send_replace(true);
        }
    } else {
        assert_eq!(early, (0, 0));
    }
    drain(release);
    if let Some(thread) = held {
        thread.join().unwrap();
    }
    assert_eq!(now() - start, Duration::from_millis(ms));
    assert_eq!(shadow.permit.available_permits(), 1);
    let after = calls.load(Ordering::SeqCst);
    let skipped = delay != Delay::Service && (cancelled || ms >= 1800);
    assert_eq!(after, usize::from(!skipped));
    if let Poll::AfterCompletion(when) = poll {
        time::advance(Duration::from_millis(when - ms)).await;
        assert_eq!(now() - start, Duration::from_millis(when));
    }
    if !cancelled {
        poll_pending(publisher.as_mut()).await;
        if ms < 1487 {
            time::advance(Duration::from_millis(1486 - ms)).await;
            poll_pending(publisher.as_mut()).await;
            assert_eq!(counts(&service).await, (0, 0));
            time::advance(Duration::from_millis(2)).await;
            poll_pending(publisher.as_mut()).await;
        }
    } else if poll == Poll::BeforeReleaseKeepOpen {
        // The abandoned reply cannot produce a delayed or duplicate delivery.
        poll_pending(publisher.as_mut()).await;
        assert_eq!(counts(&service).await, early);
    }
    stop.send_replace(true);
    publisher.await;
    let outcome = counts(&service).await;
    let kind = match expected {
        Outcome::Secondary => {
            assert_eq!(outcome, (0, 1));
            assert!(log.fields().iter().all(|e| e.get("wake_dropped").is_none()));
            Some(UtteranceKind::MultiRateWake)
        }
        Outcome::WorkerTimeout => {
            assert_eq!(outcome, (1, 0));
            log.rejected("unavailable_or_timeout", "worker_timeout");
            None
        }
        Outcome::InvalidProof => {
            assert_eq!(outcome, (1, 0));
            log.dropped("secondary_publication", json!({
                "message":"verified clip superseded before publication", "cause":"quiet_proof_invalid"
            }));
            None
        }
        Outcome::NextTurn => {
            assert_eq!(outcome, (1, 1));
            log.dropped(
                "secondary_verification",
                json!({
                    "message":"additional wake verification cancelled", "cause":"next_turn"
                }),
            );
            Some(UtteranceKind::Command)
        }
    };
    if let Some(kind) = kind {
        let item = stream.next().now_or_never().unwrap().unwrap().unwrap();
        assert_eq!(item.kind(), kind);
        let expected_frames = if kind == UtteranceKind::Command {
            20
        } else {
            38
        };
        assert_eq!(item.pcm_f32le.len(), expected_frames * FRAME_SAMPLES * 4);
        let expected_text = if kind == UtteranceKind::Command {
            ""
        } else {
            MARKER
        };
        assert!(item.parakeet_shadow_text == expected_text);
    }
    assert!(stream.next().now_or_never().is_none());
    assert_eq!(
        delivered.0.load(Ordering::Acquire),
        if expected == Outcome::Secondary {
            38
        } else {
            0
        }
    );
    eprintln!(
        "VF107 ms={ms} delay={delay:?} rival={rival:?} poll={poll:?} calls={before}->{after} outcome={expected:?} dropped={} published={}",
        outcome.0, outcome.1
    );
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_time()
        .start_paused(true)
        .build()
        .unwrap()
}

use Delay::{Dispatch, ModelLock, Service as InModel};
use Outcome::{InvalidProof, NextTurn, Secondary, WorkerTimeout};
use Poll::{AfterCompletion, BeforeRelease};
use Rival::{QueuedPrimary, Withdrawn};

#[test]
fn submitted_but_not_started_can_time_out_before_any_model_call() {
    runtime().block_on(async {
        // Quiet arbitration is a lower bound. Waiting alone never invalidates it.
        for delay in [Dispatch, ModelLock, InModel] {
            for ms in [100, 1799] {
                simulate(ms, delay, BeforeRelease, Rival::None, Secondary).await;
            }
            simulate(1801, delay, BeforeRelease, Rival::None, WorkerTimeout).await;
        }
    });
}

#[test]
fn a_withdrawn_claim_and_a_queued_primary_have_distinct_loss_paths() {
    runtime().block_on(async {
        for ms in [1799, 1801] {
            simulate(ms, Dispatch, BeforeRelease, QueuedPrimary, NextTurn).await;
        }
        simulate(1799, Dispatch, BeforeRelease, Withdrawn, InvalidProof).await;
        simulate(1801, Dispatch, BeforeRelease, Withdrawn, WorkerTimeout).await;
    });
}

#[test]
fn a_timely_completion_can_be_observed_after_the_deadline() {
    runtime().block_on(async {
        for delay in [Dispatch, ModelLock, InModel] {
            simulate(1799, delay, AfterCompletion(1802), Rival::None, Secondary).await;
        }
    });
}

#[test]
fn a_queued_job_cannot_enter_the_model_after_timeout_with_the_gate_still_open() {
    runtime().block_on(async {
        for delay in [Dispatch, ModelLock, InModel] {
            for ms in [1801, 1800] {
                simulate(
                    ms,
                    delay,
                    Poll::BeforeReleaseKeepOpen,
                    Rival::None,
                    WorkerTimeout,
                )
                .await;
            }
        }
    });
}

#[test]
fn a_late_poll_cannot_publish_an_overdue_worker_result() {
    // Both futures are ready at 1802 ms, just as in the timely control.
    runtime().block_on(async {
        for delay in [InModel, Dispatch, ModelLock] {
            for ms in [1801, 1800] {
                simulate(ms, delay, AfterCompletion(1802), Rival::None, WorkerTimeout).await;
            }
        }
    });
}

#[test]
fn next_turn_abandons_queued_work_even_before_timeout_without_closing_capture() {
    runtime().block_on(async {
        for delay in [Dispatch, ModelLock, InModel] {
            simulate(
                1799,
                delay,
                Poll::BeforeReleaseKeepOpen,
                QueuedPrimary,
                NextTurn,
            )
            .await;
        }
    });
}

#[test]
fn a_late_permit_is_not_a_dispatch_or_a_fresh_budget() {
    runtime().block_on(async {
        for (granted, finished) in [(1799, 1799), (1799, 1800), (1800, 1800), (1801, 1801)] {
            let (_service, gate, _stop) = setup();
            let epoch = gate.epoch().unwrap();
            let (busy, entered) = sync::channel();
            let (release, wait) = sync::channel();
            let shadow = SharedShadow::new(Reply::Block(busy, wait));
            let permit = shadow.permit.try_acquire().unwrap();
            let arbiter = WakeArbiter::default();
            let job = shadow.resolve(gate, epoch, selected(&arbiter, epoch));
            tokio::pin!(job);
            assert!(job.as_mut().now_or_never().is_none());
            time::advance(Duration::from_millis(granted)).await;
            drop(permit);
            if granted >= 1800 {
                assert!(matches!(
                    job.as_mut().now_or_never(),
                    Some(Err(ShadowFailure::PermitTimeout))
                ));
                assert!(entered.try_recv().is_err());
            } else {
                assert!(job.as_mut().now_or_never().is_none());
                entered.recv_timeout(HANG).unwrap();
                time::advance(Duration::from_millis(finished - granted)).await;
                drain(release);
                time::advance(Duration::from_millis(1802 - finished)).await;
                if finished < 1800 {
                    assert!(matches!(job.await, Ok(Some(_))));
                } else {
                    assert!(matches!(job.await, Err(ShadowFailure::WorkerTimeout)));
                }
            }
            assert_eq!(shadow.permit.available_permits(), 1);
        }
    });
}

#[test]
fn closing_capture_before_dispatch_skips_even_an_in_budget_job() {
    runtime().block_on(async {
        let (_service, gate, stop) = setup();
        let epoch = gate.epoch().unwrap();
        let (busy, entered) = sync::channel();
        let (release, wait) = sync::channel();
        drop(tokio::task::spawn_blocking(move || Hold(busy, wait).wait()));
        entered.recv_timeout(HANG).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let shadow = SharedShadow::new(Verifier {
            calls: calls.clone(),
            hold: None,
        });
        let job = shadow.resolve(gate, epoch, selected(&WakeArbiter::default(), epoch));
        tokio::pin!(job);
        assert!(job.as_mut().now_or_never().is_none());
        stop.send_replace(true);
        drain(release);
        assert!(matches!(job.await, Ok(None)));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(shadow.permit.available_permits(), 1);
    });
}

#[test]
fn a_revoked_worker_skips_the_occupied_lock_before_dispatch() {
    runtime().block_on(async {
        let (_service, gate, stop) = setup();
        let epoch = gate.epoch().unwrap();
        let (busy, entered) = sync::channel();
        let (release, wait) = sync::channel();
        drop(tokio::task::spawn_blocking(move || Hold(busy, wait).wait()));
        entered.recv_timeout(HANG).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut shadow = SharedShadow::new(Verifier {
            calls: calls.clone(),
            hold: None,
        });
        let (reached, event) = sync::sync_channel(0);
        shadow.before_model_lock = Some(reached.clone());
        let job = shadow.resolve(gate, epoch, selected(&WakeArbiter::default(), epoch));
        tokio::pin!(job);
        assert!(job.as_mut().now_or_never().is_none());
        assert_eq!(shadow.permit.available_permits(), 0);
        stop.send_replace(true);
        {
            let _held = shadow.model.try_lock().unwrap();
            // The only blocking lane signals either before the lock (permit
            // still held) or from this sentinel after the worker has exited.
            drop(tokio::task::spawn_blocking(move || {
                let _ = reached.send(());
            }));
            release.send(()).unwrap();
            event.recv_timeout(HANG).unwrap();
            assert_eq!(shadow.permit.available_permits(), 1);
        }
        assert!(matches!(job.await, Ok(None)));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn a_seal_during_inference_invalidates_the_reply_but_keeps_the_permit() {
    runtime().block_on(async {
        let (service, gate, _stop) = setup();
        let epoch = gate.epoch().unwrap();
        let (busy, entered) = sync::channel();
        let (release, wait) = sync::channel();
        let shadow = SharedShadow::new(Reply::Block(busy, wait));
        let job = shadow.resolve(
            gate.clone(),
            epoch,
            selected(&WakeArbiter::default(), epoch),
        );
        tokio::pin!(job);
        assert!(job.as_mut().now_or_never().is_none());
        entered.recv_timeout(HANG).unwrap();
        service
            .capture_controller()
            .lock()
            .unwrap()
            .set_muted(true, epoch)
            .unwrap();
        assert_eq!(gate.epoch(), None);
        time::advance(Duration::from_millis(1799)).await;
        assert_eq!(shadow.permit.available_permits(), 0);
        drain(release);
        assert_eq!(shadow.permit.available_permits(), 1);
        assert!(matches!(job.await, Ok(None)));
    });
}

#[test]
fn ordinary_commands_keep_their_unpadded_shadow_without_a_verifier_deadline() {
    struct Ordinary;
    impl ShadowStt for Ordinary {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
            assert_eq!(samples, &[0.1; FRAME_SAMPLES]);
            Ok(MARKER.into())
        }
    }

    runtime().block_on(async {
        let (_service, gate, _stop) = setup();
        let epoch = gate.epoch().unwrap();
        let shadow = SharedShadow::new(Ordinary);
        let permit = shadow.permit.try_acquire().unwrap();
        let mut command = recording();
        command.kind = UtteranceKind::Command;
        let job = shadow.resolve(gate, epoch, command);
        tokio::pin!(job);
        assert!(job.as_mut().now_or_never().is_none());
        time::advance(Duration::from_millis(1801)).await;
        assert!(job.as_mut().now_or_never().is_none());
        drop(permit);
        assert!(
            matches!(job.await, Ok(Some(ShadowResult { text: Ok(text), .. })) if text == MARKER)
        );
    });
}
