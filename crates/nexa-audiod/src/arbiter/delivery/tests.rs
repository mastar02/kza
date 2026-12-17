use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Wake, Waker};

use futures_util::FutureExt;
use tokio::sync::Notify;
use tokio::time;

use super::*;
use crate::arbiter::{ArbitrationOutcome, OVERLAP_WINDOW, WakeArbiter, WakeClaim};

const EPOCH: u64 = 9;

// Observe the registered waker independently of the next poll of the
// future. A blind repoll could read the new value even after a lost wake.
struct Signal(Notify);

impl Signal {
    fn fired(&self) -> bool {
        self.0.notified().now_or_never().is_some()
    }
}

impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.0.notify_one();
    }
}

fn assert_pending(task: Pin<&mut impl Future<Output = ()>>) -> Arc<Signal> {
    let signal = Arc::new(Signal(Notify::new()));
    let waker = Waker::from(Arc::clone(&signal));
    assert!(task.poll(&mut Context::from_waker(&waker)).is_pending());
    assert!(!signal.fired());
    signal
}

async fn history_origin() -> Instant {
    let t = time::Instant::now().into_std();
    time::advance(Duration::from_secs(7)).await;
    t
}

fn blocked(proof: QuietProof, epoch: u64) {
    assert!(
        proof
            .send_if_current("a", epoch, || -> Result<(), ()> {
                panic!("a rejected proof reached broadcast")
            })
            .is_none()
    );
}

fn frame(now: Instant, offset: u64) -> FrameTime {
    FrameTime::new(
        now + Duration::from_secs(6),
        now + Duration::from_millis(offset),
    )
    .in_epoch(EPOCH)
}

fn secondary(arb: &WakeArbiter, t: Instant) -> QuietProof {
    let mut proof = arb
        .quiet_proof(t + Duration::from_secs(2), Duration::ZERO)
        .unwrap()
        .with_capture(frame(t, 2000));
    proof.extend_capture(frame(t, 2200));
    proof
}

fn pending(arb: &WakeArbiter, t: Instant) -> Reservation {
    secondary(arb, t)
        .reserve("a", EPOCH, time::Instant::now().into_std())
        .unwrap()
}

fn delayed(arb: &WakeArbiter, time: FrameTime) -> WakeClaim {
    arb.begin_with_lead("b", time, 1.0, 0.9, [0.; 2])
}

fn yielded(claim: WakeClaim, end: FrameTime) {
    yielded_to(claim, end, "a");
}

fn yielded_to(claim: WakeClaim, end: FrameTime, room: &str) {
    let (decision, reserve, evidence) = claim.finish_capture(1.0, end, true);
    assert_eq!(
        decision,
        ArbitrationOutcome::Yielded {
            winner_room: room.into()
        }
    );
    assert!(reserve.is_none());
    assert_eq!(evidence, Default::default());
}

fn won(claim: WakeClaim, end: FrameTime) {
    let (decision, reserve, evidence) = claim.finish_capture(1.0, end, true);
    assert_eq!(decision, ArbitrationOutcome::Won);
    assert!(reserve.is_none());
    assert!(evidence.alone);
}

#[tokio::test(start_paused = true)]
async fn a_primary_in_the_last_verification_gap_wins_even_if_withdrawn() {
    let t = history_origin().await;
    let arb = WakeArbiter::default();
    let proof = secondary(&arb, t);
    assert!(proof.current());
    drop(delayed(&arb, frame(t, 2100)));
    blocked(proof, EPOCH);
}

#[test]
fn proof_needs_a_real_capture_matching_the_open_epoch_and_the_full_wait() {
    let t = Instant::now();
    let arb = WakeArbiter::default();
    let at = t + Duration::from_secs(2) + OVERLAP_WINDOW;
    assert!(
        arb.quiet_proof(t, Duration::ZERO)
            .unwrap()
            .reserve("a", EPOCH, at)
            .is_none()
    );
    assert!(secondary(&arb, t).reserve("a", EPOCH + 1, at).is_none());
    assert!(
        secondary(&arb, t)
            .reserve("a", EPOCH, at - Duration::from_nanos(1))
            .is_none()
    );
    assert!(secondary(&arb, t).reserve("a", EPOCH, at).is_some());
}

#[tokio::test(start_paused = true)]
async fn a_send_is_not_a_vote_and_a_failed_send_spends_nothing() {
    let t = history_origin().await;
    for sent in [true, false] {
        let arb = WakeArbiter::default();
        let mut one = None;
        let result = secondary(&arb, t).send_if_current("a", EPOCH, || {
            // Re-entry demonstrates that broadcast holds no arbitration lock.
            one = Some(delayed(&arb, frame(t, 2080)));
            if sent { Ok(1) } else { Err(()) }
        });
        assert_eq!(result.unwrap().is_ok(), sent);
        let claim = one.unwrap();
        if sent {
            yielded(claim, frame(t, 2120));
        } else {
            won(claim, frame(t, 2120));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_verifier_and_the_commit_recheck_share_the_same_deadline() {
    let arb = WakeArbiter::default();
    let arrived = time::Instant::now().into_std();
    time::advance(Duration::from_millis(80)).await;
    let start = time::Instant::now();
    let t = start.into_std();
    // The trigger arrived before inference. Both a deadline based on its
    // arrival and one reset at the last extension would be incorrect.
    let open = || {
        arb.quiet_proof(t, Duration::ZERO)
            .unwrap()
            .with_capture(FrameTime::new(t, arrived).in_epoch(EPOCH))
    };
    let (mut early, mut edge, mut ready) = (open(), open(), open());
    blocked(open(), EPOCH);
    time::advance(Duration::from_millis(240)).await;
    let last = time::Instant::now().into_std();
    for proof in [&mut early, &mut edge, &mut ready] {
        proof.extend_capture(FrameTime::new(last, last).in_epoch(EPOCH));
        assert_eq!(proof.through(), t + Duration::from_millis(1500));
    }
    // Exercise the shared deadline, without running any verifier model.
    let mut wait = pin!(time::sleep_until(ready.through().into()));
    assert_pending(wait.as_mut());
    time::advance(Duration::from_millis(1259)).await;
    assert_eq!(start.elapsed(), Duration::from_millis(1499));
    assert_pending(wait.as_mut());
    blocked(early, EPOCH);
    time::advance(Duration::from_nanos(999_999)).await;
    assert_eq!(
        ready.through() - time::Instant::now().into_std(),
        Duration::from_nanos(1)
    );
    assert_pending(wait.as_mut());
    blocked(edge, EPOCH);
    assert!(arb.state.lock().unwrap().deliveries.0.is_empty());
    time::advance(Duration::from_nanos(1)).await;
    wait.await;
    assert_eq!(time::Instant::now().into_std(), ready.through());
    assert_eq!(
        ready.send_if_current("a", EPOCH, || Ok::<_, ()>(1)),
        Some(Ok(1))
    );
}

#[tokio::test(start_paused = true)]
async fn extension_cannot_create_a_capture_or_rebind_its_epoch() {
    let t = history_origin().await;
    let arb = WakeArbiter::default();
    let mut absent = arb.quiet_proof(t, Duration::ZERO).unwrap();
    absent.extend_capture(frame(t, 2200));
    blocked(absent, EPOCH);

    let mut original = secondary(&arb, t);
    original.extend_capture(frame(t, 4160).in_epoch(EPOCH + 1));
    blocked(original, EPOCH + 1);
    assert!(arb.state.lock().unwrap().deliveries.0.is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_foreign_extension_can_only_widen_the_original_duplicate_veto() {
    let t = history_origin().await;
    // process_frames fixes one epoch. Even if a synthetic extension breaks
    // that invariant, only the right edge grows conservatively. No prefix
    // or permission to publish in the foreign epoch is transferred.
    let extra = frame(t, 4160)
        .in_epoch(EPOCH + 1)
        .with_preroll(Some((frame(t, 100).arrived, frame(t, 200).arrived)));
    for (extend, offset, epoch, veto) in [
        (false, 4160, EPOCH, false),
        (true, 4160, EPOCH, true),
        (true, 4161, EPOCH, false),
        (true, 4160, EPOCH + 1, false),
        (true, 100, EPOCH, false),
    ] {
        let arb = WakeArbiter::default();
        let mut proof = secondary(&arb, t);
        if extend {
            proof.extend_capture(extra);
        }
        assert_eq!(
            proof.send_if_current("a", EPOCH, || Ok::<_, ()>(1)),
            Some(Ok(1))
        );
        let at = frame(t, offset).in_epoch(epoch);
        let claim = delayed(&arb, at);
        if veto {
            yielded(claim, at);
        } else {
            won(claim, at);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_regressing_extension_cannot_erase_a_measured_or_fallback_end() {
    let t = history_origin().await;
    let stop = frame(t, 4160);
    let fallback = FrameTime::captured(stop.decided, None, stop.arrived).in_epoch(EPOCH);
    assert!(!fallback.measured);
    let earlier = frame(t, 4080);
    let missing = FrameTime::captured(earlier.decided, None, earlier.arrived).in_epoch(EPOCH);
    for (end, regression, later) in [
        (stop, earlier, false),
        (stop, earlier, true),
        (fallback, earlier, false),
        (fallback, earlier, true),
        (stop, missing, false),
        (stop, missing, true),
    ] {
        let arb = WakeArbiter::default();
        let mut proof = secondary(&arb, t);
        proof.extend_capture(end);
        proof.extend_capture(regression);
        assert_eq!(
            proof.send_if_current("a", EPOCH, || Ok::<_, ()>(())),
            Some(Ok(()))
        );

        // The trigger separation exceeds 1500 ms. Only the actual right
        // edge can veto here. A missing stamp can still veto at read time.
        let at = FrameTime::new(
            stop.decided,
            stop.arrived + Duration::from_nanos(u64::from(later)),
        )
        .in_epoch(EPOCH);
        let claim = delayed(&arb, at);
        if later {
            won(claim, at);
        } else {
            yielded(claim, at);
        }
    }
}

#[cfg(panic = "unwind")]
#[tokio::test(start_paused = true)]
async fn unwind_during_send_leaves_a_terminal_duplicate_veto() {
    let t = history_origin().await;
    for offset in [2100, 4160] {
        let arb = WakeArbiter::default();
        let mut entered = false;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            secondary(&arb, t).send_if_current("a", EPOCH, || -> Result<(), ()> {
                entered = true;
                panic!("synthetic failure after entering broadcast")
            })
        }));
        assert!(entered && result.is_err());
        let claim = delayed(&arb, frame(t, offset));
        assert!(claim.in_flight.is_none());
        if offset == 2100 {
            yielded(claim, frame(t, 2180));
        } else {
            won(claim, frame(t, 4240));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn only_the_original_capture_and_its_voiced_prefix_count() {
    let t = history_origin().await;
    for (trigger, last, prefix, expected) in [
        (0, 1999, None, false),
        (0, 2000, None, true),
        (500, 510, None, true),
        (3500, 3550, None, true),
        (3501, 3600, None, false),
        (4000, 4010, Some((1900, 2000)), true),
        (4000, 4010, Some((100, 150)), false),
        (5000, 5500, None, false),
    ] {
        let arb = WakeArbiter::default();
        assert_eq!(
            secondary(&arb, t).send_if_current("a", EPOCH, || Ok::<_, ()>(1)),
            Some(Ok(1))
        );
        let start = frame(t, trigger)
            .with_preroll(prefix.map(|(x, y)| (frame(t, x).arrived, frame(t, y).arrived)));
        let claim = delayed(&arb, start);
        assert!(claim.in_flight.is_none());
        if expected {
            yielded(claim, frame(t, last));
        } else {
            won(claim, frame(t, last));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_late_secondary_can_have_a_voiced_prefix_before_its_trigger() {
    let t = history_origin().await;
    for last in [199, 200] {
        let arb = WakeArbiter::default();
        let start =
            frame(t, 2500).with_preroll(Some((frame(t, 200).arrived, frame(t, 300).arrived)));
        let mut p = secondary(&arb, t).with_capture(start);
        // Later frames can extend the right edge, never replace the
        // original prefix which was part of the delivered capture.
        p.extend_capture(
            frame(t, 2660).with_preroll(Some((frame(t, 2340).arrived, frame(t, 2580).arrived))),
        );
        assert_eq!(
            p.send_if_current("a", EPOCH, || Ok::<_, ()>(1)),
            Some(Ok(1))
        );
        let claim = delayed(&arb, frame(t, 0));
        if last == 200 {
            yielded(claim, frame(t, last));
        } else {
            won(claim, frame(t, last));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn one_room_and_new_epochs_keep_their_own_boundaries() {
    let t = history_origin().await;
    for (room, epoch) in [("a", EPOCH), ("b", EPOCH + 1)] {
        let arb = WakeArbiter::default();
        assert_eq!(
            secondary(&arb, t).send_if_current("a", EPOCH, || Ok::<_, ()>(1)),
            Some(Ok(1))
        );
        let at = frame(t, 2100).in_epoch(epoch);
        let claim = arb.begin_with_lead(room, at, 1., 1., [0.; 2]);
        assert!(claim.in_flight.is_none());
        won(claim, at);
    }
}

#[tokio::test(start_paused = true)]
async fn settle_allows_a_concurrent_failure_without_waiting_for_the_timeout() {
    let t = history_origin().await;
    let now = time::Instant::now();
    let arb = WakeArbiter::default();
    let permit = pending(&arb, t);
    let mut claim = delayed(&arb, frame(t, 2100));
    assert!(claim.in_flight.is_some());
    let end = frame(t, 2180);
    {
        let mut wait = pin!(claim.settle_delivery(end));
        assert_pending(wait.as_mut());
        time::advance(Duration::from_millis(19)).await;
        let registered = assert_pending(wait.as_mut());
        // Keep the channel open to isolate cancellation from sender closure.
        let open = permit.0.clone();
        drop(permit);
        assert_eq!(*open.borrow(), Outcome::Cancelled);
        assert!(registered.fired());
        assert!(wait.now_or_never().is_some());
    }
    assert_eq!(now.elapsed(), Duration::from_millis(19));
    won(claim, end);
}

#[tokio::test(start_paused = true)]
async fn commit_wakes_at_contact_with_the_trigger_or_its_prefix_before_sender_drop() {
    let t = history_origin().await;
    for (prefix, edge) in [(None, 2000), (Some((200, 300)), 200)] {
        let arb = WakeArbiter::default();
        let now = time::Instant::now();
        let start = frame(t, 2000)
            .with_preroll(prefix.map(|(x, y)| (frame(t, x).arrived, frame(t, y).arrived)));
        let permit = secondary(&arb, t)
            .with_capture(start)
            .reserve("a", EPOCH, now.into_std())
            .unwrap();
        let mut claim = delayed(&arb, frame(t, 0));
        let end = frame(t, edge);
        {
            let mut wait = pin!(claim.settle_delivery(end));
            let registered = assert_pending(wait.as_mut());
            time::advance(Duration::from_millis(19)).await;
            assert!(!registered.fired());
            assert_eq!(permit.0.send_replace(Outcome::Sent), Outcome::Pending);
            // Closing the channel must not mask a missing change notification.
            assert!(registered.fired());
            assert!(wait.now_or_never().is_some());
        }
        assert_eq!(now.elapsed(), Duration::from_millis(19));
        yielded(claim, end);
        drop(permit);
    }
}

#[tokio::test(start_paused = true)]
async fn an_unresolved_handoff_cannot_authorize_a_second_delivery() {
    let t = history_origin().await;
    for sent in [false, true] {
        let now = time::Instant::now();
        let arb = WakeArbiter::default();
        // The two reservations are 2 s apart, but each overlaps the primary.
        // Resolving the first at 19 ms must leave just 1 ms for the other.
        let first = arb
            .quiet_proof(t, Duration::ZERO)
            .unwrap()
            .with_capture(frame(t, 0))
            .reserve("c", EPOCH, now.into_std())
            .unwrap();
        let permit = pending(&arb, t);
        let mut claim = delayed(&arb, frame(t, 1000));
        assert_eq!(claim.in_flight.as_ref().unwrap().pending.len(), 2);
        let end = frame(t, 1080);
        {
            let mut wait = pin!(claim.settle_delivery(end));
            assert_pending(wait.as_mut());
            time::advance(Duration::from_millis(19)).await;
            let registered = assert_pending(wait.as_mut());
            if sent {
                assert_eq!(first.0.send_replace(Outcome::Sent), Outcome::Pending);
            } else {
                drop(first);
            }
            assert!(registered.fired());
            let deadline = assert_pending(wait.as_mut());
            // Leave the handoff parked. Only the timer can signal it now.
            // This timeout is a hang guard on the paused clock.
            time::timeout(Duration::from_secs(1), deadline.0.notified())
                .await
                .unwrap();
            assert_eq!(now.elapsed(), Duration::from_millis(20));
            assert!(wait.now_or_never().is_some());
        }
        assert_eq!(now.elapsed(), Duration::from_millis(20));
        yielded_to(claim, end, if sent { "c" } else { "a" });
        drop(permit);
    }
}

#[tokio::test(start_paused = true)]
async fn cancelling_the_wait_does_not_cancel_the_sender() {
    let t = history_origin().await;
    let now = time::Instant::now();
    let arb = WakeArbiter::default();
    let status = || arb.state.lock().unwrap().deliveries.0[0].status();
    let sent = secondary(&arb, t).send_if_current("a", EPOCH, || {
        let mut claim = delayed(&arb, frame(t, 2100));
        let end = frame(t, 2180);
        {
            let mut wait = pin!(claim.settle_delivery(end));
            assert_pending(wait.as_mut());
        }
        assert!(claim.in_flight.is_none());
        assert_eq!(status(), Outcome::Pending);
        yielded(claim, end);
        Ok::<_, ()>(1)
    });
    assert_eq!(sent, Some(Ok(1)));
    assert_eq!(status(), Outcome::Sent);
    assert_eq!(now.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn an_earlier_nonoverlapping_capture_does_not_wait_for_a_pending_send() {
    let t = history_origin().await;
    let now = time::Instant::now();
    let arb = WakeArbiter::default();
    let permit = pending(&arb, t);
    // At begin, the eventual endpoint could still reach the secondary.
    let mut claim = delayed(&arb, frame(t, 0));
    assert!(claim.in_flight.is_some());
    let end = frame(t, 1999);
    claim.settle_delivery(end).await;
    assert_eq!(now.elapsed(), Duration::ZERO);
    won(claim, end);
    drop(permit);
}

#[test]
fn history_is_bounded_and_a_retired_handoff_still_protects_an_open_claim() {
    let t = Instant::now();
    let mut history = History::default();
    let span = CaptureWindow {
        prefix: None,
        trigger: t,
        last: t,
    };
    let mut permits = Vec::new();
    for _ in 0..LIMIT {
        permits.push(history.reserve("a", EPOCH, t, span).unwrap());
    }
    assert!(history.reserve("a", EPOCH, t, span).is_none());
    let later = t + RETENTION_WINDOW + Duration::from_nanos(1);
    assert!(history.reserve("a", EPOCH, later, span).is_none());
    assert!(history.reserve("b", EPOCH, later, span).is_none());
    let record = permits.pop().unwrap();
    record.0.send_replace(Outcome::Sent);
    drop(record);
    drop(permits);
    let witnessed = history.snapshot("b", EPOCH, t + RETENTION_WINDOW, span);
    assert_eq!(history.0.len(), 1);
    assert!(
        history
            .reserve("b", EPOCH, t + RETENTION_WINDOW, span)
            .is_none()
    );
    assert!(
        history
            .snapshot("b", EPOCH, later, span)
            .winner(span)
            .is_none()
    );
    assert_eq!(witnessed.winner(span), Some("a"));
    assert!(history.0.is_empty());
    assert!(history.reserve("b", EPOCH, later, span).is_some());
}
