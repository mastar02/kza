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

#[test]
fn clear_lead_still_localizes_after_loss_and_overlap_is_not_transitive() {
    let t = Instant::now();
    let arb = WakeArbiter::default();
    lose(&arb, t);
    assert_eq!(complete(&arb, "C", clock(t, 17, 83), (0.20, 0.9)), CLEAR);

    let arb = WakeArbiter::default();
    lose(&arb, t);
    // C shared B's last frame, then saw D's first. D did not share any
    // frame with A or B. Dropping C cannot transfer or extend either span.
    let mut c = Mic::open(&arb, "C", clock(t, 17, 83), WEAK);
    for n in 18..=21 {
        c.step(clock(t, n, 83), WEAK, Listening);
    }
    drop(c);
    assert_eq!(complete(&arb, "D", clock(t, 21, 84), MEDIUM), CLEAR_SINGLE);
}

#[test]
fn a_queued_prefix_is_checked_at_entry_against_the_original_deadline() {
    // #30 sees #15..17 only in its lead. The claim's own trigger and tail
    // do not overlap either lost source. Finish after the original cutoff,
    // including when entry was still in time by one millisecond.
    for (remaining, expected) in [(1, UNCERTAIN), (0, CLEAR_SINGLE)] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        lose(&arb, t);
        let deadline = clock(t, 14, 2).decided + RESERVE_WINDOW;
        let start = deadline - Duration::from_millis(remaining);
        let time = |n: u64| {
            FrameTime::new(
                start + Duration::from_millis(6 * n),
                clock(t, 30 + n, 0).arrived,
            )
            .in_epoch(7)
        };
        let window = (clock(t, 15, 0).arrived, clock(t, 17, 0).arrived);
        let trigger = time(0).with_preroll(Some(window));
        let endpoint = PostWakeEndpoint::with_preroll_speech(BACKGROUND.0, true);
        let claim = arb.begin_with_lead("C", trigger, 0.8, BACKGROUND.0, [0.; 2]);
        // As in runtime, only begin gets the prefix. W0 has its own clock.
        claim.observe_frame_at(
            BACKGROUND.0,
            BACKGROUND.1,
            endpoint.level_threshold(),
            Some(time(0)),
        );
        let mut levels = vec![BACKGROUND.0; 16];
        levels[..3].fill(MEDIUM.0);
        let mut c = Mic {
            endpoint,
            claim,
            levels,
        };
        for n in 1..=15 {
            c.step(
                time(n),
                BACKGROUND,
                if n == 15 { Complete } else { Listening },
            );
        }
        let (out, pending, origin) = c.finish(time(15));
        assert_eq!(out, ArbitrationOutcome::Won);
        assert!(pending.is_none());
        assert_eq!(origin, expected);
    }
}

#[test]
fn a_lost_pair_shares_the_replacement_limit_and_never_renews_it() {
    use std::mem::size_of;
    assert!(size_of::<OriginVoice>() <= size_of::<(CaptureWindow, f32)>());
    println!(
        "AR25 bytes claim={} state={} retired={} snapshot={} limit={}",
        size_of::<Claim>(),
        size_of::<State>(),
        size_of::<ReplacedVoice>(),
        size_of::<OriginVoice>(),
        REPLACEMENT_LIMIT
    );
    let t = Instant::now();
    let deadline = clock(t, 14, 2).decided + RESERVE_WINDOW;
    let arb = WakeArbiter::default();
    let (pending, b) = pair(&arb, t);
    // Force pressure on the ledger only. Such a rapid series of completed
    // pairs is not a claim about the physical rate of four microphones.
    {
        let mut state = arb.state.lock().unwrap();
        for _ in 0..REPLACEMENT_LIMIT / 2 {
            let other = WakeArbiter::default();
            lose(&other, t);
            state
                .replaced
                .append(&mut other.state.lock().unwrap().replaced);
        }
        assert_eq!(state.replaced.len(), REPLACEMENT_LIMIT);
    }
    drop(b);
    assert_eq!(
        pending.poll(clock(t, 18, 2).decided, false),
        Some(yielded_to("B"))
    );
    {
        let state = arb.state.lock().unwrap();
        assert_eq!(state.replaced.len(), REPLACEMENT_LIMIT);
        assert_eq!(state.overflow_until, Some(deadline));
        assert!(state.reserve.is_none());
    }
    // At the original deadline even a queued candidate is independent.
    let at = FrameTime::new(deadline, clock(t, 30, 0).arrived).in_epoch(7);
    assert_eq!(complete(&arb, "D", at, WEAK), CLEAR_SINGLE);
    assert!(arb.state.lock().unwrap().replaced.is_empty());
}
