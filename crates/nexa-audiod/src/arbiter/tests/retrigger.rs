//! A new capture may ignore its own room's past loss, but not another
//! room's stronger signal. Exercise actual arbitration, not the storage.
use super::*;

#[derive(Clone, Copy, Debug)]
enum Loss {
    Rejected,
    Yielded,
}

fn two_losses(arb: &WakeArbiter, at: Instant, loss: Loss, reverse: bool) -> WakeClaim {
    let hall = arb.begin("hall", at, 0.8, 0.30);
    let mut earlier = [("cocina", 0.12), ("living", 0.10)].map(|(room, level)| match loss {
        Loss::Rejected => arb.begin(room, at, 0.75, level),
        Loss::Yielded => voiced(arb, room, at, level),
    });
    if reverse {
        earlier.reverse();
    }
    for c in earlier {
        match loss {
            Loss::Rejected => c.reject_endpoint(),
            Loss::Yielded => {
                let (outcome, hold, _) = c.finish_capture(0., at, true);
                assert!(matches!(outcome, ArbitrationOutcome::Yielded { .. }));
                assert!(hold.is_none());
            }
        }
    }
    // The high peak in hall was a transient. Its eventual voice is faint.
    for _ in 0..3 {
        hall.observe_frame(0.02, 0.8, 0.01);
    }
    hall
}

fn check_retrigger(loss: Loss) {
    let at = Instant::now();
    let after = at + Duration::from_millis(800);
    for reverse in [false, true] {
        for level in [0.08, 0.10, 0.11] {
            let arb = WakeArbiter::default();
            let hall = two_losses(&arb, at, loss, reverse);
            let late = voiced(&arb, "cocina", after, level);
            let (outcome, hold, source) = late.finish_capture(level, after, true);
            assert!(hold.is_none() && !source.alone);
            // Rejected peaks also block an equal peak. A voice tie may select
            // audio but can never establish a destination.
            if level < 0.10 || (level == 0.10 && matches!(loss, Loss::Rejected)) {
                assert_eq!(
                    outcome,
                    ArbitrationOutcome::Yielded {
                        winner_room: "living".into()
                    },
                    "{loss:?} {reverse} {level}"
                );
            } else {
                assert_eq!(outcome, ArbitrationOutcome::Won);
                assert!(source.ambiguous);
            }
            let (outcome, hold, _) = hall.finish_capture(0.02, after, true);
            assert!(matches!(outcome, ArbitrationOutcome::Yielded { .. }));
            assert!(hold.is_none());
        }
    }
}

#[test]
fn retains_the_other_rejected_peak() {
    check_retrigger(Loss::Rejected);
}

#[test]
fn retains_the_other_yielded_voice() {
    check_retrigger(Loss::Yielded);
}

#[test]
fn ignoring_own_loss_is_local_to_this_decision_not_the_next_room() {
    let at = Instant::now();
    let after = at + Duration::from_millis(800);
    for loss in [Loss::Rejected, Loss::Yielded] {
        let arb = WakeArbiter::default();
        let hall = two_losses(&arb, at, loss, false);
        let cocina = voiced(&arb, "cocina", after, 0.08);
        drop(hall);
        // Only the retrigger in cocina can carry its earlier 0.12 signal
        // to living. The new 0.08 voice alone cannot block a 0.11 capture.
        let living = voiced(&arb, "living", after, 0.11);
        let (outcome, hold, _) = living.finish_capture(0.11, after, true);
        assert_eq!(
            outcome,
            ArbitrationOutcome::Yielded {
                winner_room: "cocina".into()
            },
            "{loss:?}"
        );
        assert!(hold.is_none());
        let (outcome, hold, _) = cocina.finish_capture(0.08, after, true);
        assert!(matches!(outcome, ArbitrationOutcome::Yielded { .. }));
        assert!(hold.is_none());
    }
}
