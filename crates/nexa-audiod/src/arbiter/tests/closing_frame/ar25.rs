//! Recovery is never granted on withdrawal. Only the original reserve's
//! acoustic evidence can outlive a gap and restrict origin at publication.
use super::*;

const CLEAR_SINGLE: SourceEvidence = SourceEvidence {
    alone: true,
    ambiguous: false,
};
const UNCERTAIN: SourceEvidence = SourceEvidence {
    alone: false,
    ambiguous: true,
};

fn clock(t: Instant, n: u64, lag: u64) -> FrameTime {
    let arrived = t + Duration::from_millis(n * 80);
    FrameTime::new(arrived + Duration::from_millis(lag), arrived).in_epoch(7)
}

// A completes after #14. B continues through #17 until a gap, so the last
// three frames can overlap only B. B's loss must not release A's recording.
fn pair(arb: &WakeArbiter, t: Instant) -> (PendingWake, Mic) {
    let mut b = Mic::open(arb, "B", clock(t, 0, 1), STRONG);
    let mut a = Mic::open(arb, "A", clock(t, 0, 2), WEAK);
    for n in 1..=14 {
        b.step(clock(t, n, 1), STRONG, Listening);
        a.step(
            clock(t, n, 2),
            if n <= 6 { WEAK } else { BACKGROUND },
            if n == 14 { Complete } else { Listening },
        );
    }
    let (out, pending, origin) = a.finish(clock(t, 14, 2));
    assert_eq!(out, yielded_to("B"));
    assert_eq!(origin, SourceEvidence::default());
    for n in 15..=17 {
        b.step(clock(t, n, 1), STRONG, Listening);
    }
    (pending.expect("ordinary two-room standby"), b)
}

fn lose(arb: &WakeArbiter, t: Instant) {
    let (pending, b) = pair(arb, t);
    drop(b);
    assert_eq!(
        pending.poll(clock(t, 18, 2).decided, false),
        Some(yielded_to("B"))
    );
}

fn complete(arb: &WakeArbiter, room: &str, start: FrameTime, level: (f32, f32)) -> SourceEvidence {
    let mut c = Mic::open(arb, room, start, level);
    let at = |n: u64| {
        let dt = Duration::from_millis(n * 80);
        FrameTime::new(start.decided + dt, start.arrived + dt).in_epoch(start.epoch)
    };
    for n in 1..=14 {
        c.step(
            at(n),
            if n <= 6 { level } else { BACKGROUND },
            if n == 14 { Complete } else { Listening },
        );
    }
    let (out, pending, origin) = c.finish(at(14));
    assert_eq!(out, ArbitrationOutcome::Won);
    assert!(pending.is_none());
    origin
}

#[test]
fn loss_does_not_bind_an_independent_phrase_or_promote_a_delayed_copy() {
    for (trigger, lag, expected) in [
        // The last queued frame of B is shared. C's level beats A but not B.
        (17, 83, UNCERTAIN),
        // Separate even within the 1.5 s duplicate horizon of the old starts.
        (18, 3, CLEAR_SINGLE),
        // Outside the trigger window but still within the standby deadline.
        (21, 3, CLEAR_SINGLE),
    ] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        lose(&arb, t);
        assert_eq!(
            complete(&arb, "C", clock(t, trigger, lag), MEDIUM),
            expected
        );
    }
}

#[test]
fn same_room_and_new_epoch_do_not_inherit_the_blockers_voice() {
    for (room, epoch, expected) in [
        ("B", 7, CLEAR_SINGLE), // only B itself covers #17
        ("C", 8, CLEAR_SINGLE),
        ("A", 7, UNCERTAIN), // the other room is still a real competitor
    ] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        lose(&arb, t);
        assert_eq!(
            complete(&arb, room, clock(t, 17, 83).in_epoch(epoch), MEDIUM),
            expected
        );
    }
}

#[test]
fn losing_the_first_replacement_cannot_hide_the_blocker_from_a_fourth_room() {
    for before_loss in [true, false] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let (pending, mut b) = pair(&arb, t);
        for n in 18..=24 {
            b.step(clock(t, n, 1), STRONG, Listening);
        }
        let c = Mic::open(&arb, "C", clock(t, 24, 2), WEAK);
        if before_loss {
            drop(c);
            drop(b);
        } else {
            drop(b);
            drop(c);
        }
        assert_eq!(
            pending.poll(clock(t, 25, 2).decided, false),
            Some(yielded_to("B"))
        );
        // A's span ends at #14. The surviving direct evidence must come
        // from B. A fourth microphone never inherits C's evidence.
        assert_eq!(complete(&arb, "D", clock(t, 24, 83), MEDIUM), UNCERTAIN);
    }
}
