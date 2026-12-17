use super::*;
use crate::arbiter::{ArbitrationOutcome, OVERLAP_WINDOW, WakeArbiter, WakeClaim};

const EPOCH: u64 = 9;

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
    proof.capture_to(t + Duration::from_millis(2200));
    proof
}

fn delayed(arb: &WakeArbiter, time: FrameTime) -> WakeClaim {
    arb.begin_with_lead("b", time, 1.0, 0.9, [0.; 2])
}

fn yielded(claim: WakeClaim, end: FrameTime) {
    let (decision, reserve, evidence) = claim.finish_capture(1.0, end, true);
    assert_eq!(
        decision,
        ArbitrationOutcome::Yielded {
            winner_room: "a".into()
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

#[test]
fn a_primary_in_the_last_verification_gap_wins_even_if_withdrawn() {
    let t = Instant::now() - Duration::from_secs(7);
    let arb = WakeArbiter::default();
    let proof = secondary(&arb, t);
    assert!(proof.current());
    drop(delayed(&arb, frame(t, 2100)));
    assert!(
        proof
            .send_if_current("a", EPOCH, || -> Result<(), ()> { panic!() })
            .is_none()
    );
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

#[test]
fn a_send_is_not_a_vote_and_a_failed_send_spends_nothing() {
    for sent in [true, false] {
        let arb = WakeArbiter::default();
        let t = Instant::now() - Duration::from_secs(7);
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
    let t = tokio::time::Instant::now().into_std();
    let p = secondary(&arb, t);
    let end = p.through();
    assert!(p.send_if_current("a", EPOCH, || Ok::<_, ()>(1)).is_none());
    tokio::time::sleep_until(end.into()).await;
    assert_eq!(
        secondary(&arb, t).send_if_current("a", EPOCH, || Ok::<_, ()>(1)),
        Some(Ok(1))
    );
}

#[test]
fn only_the_original_capture_and_its_voiced_prefix_count() {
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
        let t = Instant::now() - Duration::from_secs(7);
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

#[test]
fn a_late_secondary_can_have_a_voiced_prefix_before_its_trigger() {
    for last in [199, 200] {
        let t = Instant::now() - Duration::from_secs(7);
        let arb = WakeArbiter::default();
        let start =
            frame(t, 2500).with_preroll(Some((frame(t, 200).arrived, frame(t, 300).arrived)));
        let p = secondary(&arb, t).with_capture(start);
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

#[test]
fn one_room_and_new_epochs_keep_their_own_boundaries() {
    let t = Instant::now() - Duration::from_secs(7);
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

#[tokio::test]
async fn settle_allows_a_concurrent_failure_without_waiting_for_the_timeout() {
    let t = Instant::now() - Duration::from_secs(7);
    let arb = WakeArbiter::default();
    let permit = secondary(&arb, t)
        .reserve("a", EPOCH, Instant::now())
        .unwrap();
    let mut claim = delayed(&arb, frame(t, 2100));
    assert!(claim.in_flight.is_some());
    let end = frame(t, 2180);
    tokio::join!(biased; claim.settle_delivery(end), async { drop(permit); });
    won(claim, end);
}

#[tokio::test]
async fn an_unresolved_handoff_cannot_authorize_a_second_delivery() {
    let t = Instant::now() - Duration::from_secs(7);
    let arb = WakeArbiter::default();
    let permit = secondary(&arb, t)
        .reserve("a", EPOCH, Instant::now())
        .unwrap();
    let mut claim = delayed(&arb, frame(t, 2100));
    let end = frame(t, 2180);
    tokio::time::timeout(Duration::from_secs(1), claim.settle_delivery(end))
        .await
        .unwrap();
    yielded(claim, end);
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
