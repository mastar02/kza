//! AR18. At 80 ms per tick B reaches the 5 s cap at #63. A finishes after
//! eight quiet frames. C either yields with weak voice or proves NoSpeech.
//! Only the direct A/B overlap should constrain A. No group recovery.
use super::*;

fn ordinary(
    (start, end): (u64, u64),
    third: u64,
    weak: bool,
    width: u64,
    leader: (f32, f32),
) -> bool {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let stamp = |n: u64, lag: u64| {
        let arrival = t + Duration::from_millis(n * 80);
        FrameTime::new(arrival + Duration::from_millis(lag), arrival)
    };
    let level = if weak { WEAK } else { BACKGROUND };
    let last = third + if weak { 13 } else { 32 };
    let mut b = Some(Mic::open(&arb, LONG, stamp(0, 1), leader));
    let mut a = None;
    let mut c = None;
    let mut result = None;
    for n in 1..=end.max(63).max(last) {
        if n == 63 {
            let mut capped = b.take().expect("B");
            capped.step(stamp(n, 1), leader, IncompleteAtMax);
            capped.claim.reject_endpoint();
        } else if let Some(b) = &mut b {
            b.step(stamp(n, 1), leader, Listening);
        }

        let at = stamp(n, 2);
        if n == start {
            a = Some(Mic::open(&arb, SHORT, at, MEDIUM));
        } else if n == end {
            let mut complete = a.take().expect("A");
            complete.step(at, BACKGROUND, Complete);
            let (decision, hold, source) = complete.finish(at);
            assert!(hold.is_none(), "a third claim rules out recovery");
            assert!(!source.alone);
            if decision == ArbitrationOutcome::Won {
                assert!(source.ambiguous);
            } else {
                assert_eq!(decision, yielded_to(LONG));
            }
            result = Some(decision == ArbitrationOutcome::Won);
        } else if let Some(a) = &mut a {
            let frame = if n > end - 8 {
                BACKGROUND
            } else if (3..3 + width).contains(&(n - start)) {
                (0.26, 0.02)
            } else {
                MEDIUM
            };
            a.step(at, frame, Listening);
        }

        let at = stamp(n, 3);
        if n == third {
            c = Some(Mic::open(&arb, "cocina", at, level));
        } else if n == last {
            let mut other = c.take().expect("C");
            if weak {
                other.step(at, BACKGROUND, Complete);
                let (out, hold, _) = other.finish(at);
                assert!(matches!(out, ArbitrationOutcome::Yielded { .. }));
                assert!(hold.is_none());
            } else {
                other.step(at, BACKGROUND, EndpointDecision::NoSpeech);
                other.claim.reject_silence_at(Some(at));
            }
        } else if let Some(c) = &mut c {
            c.step(
                at,
                if n <= third + 5 { level } else { BACKGROUND },
                Listening,
            );
        }
    }
    result.expect("A must finish")
}

fn count(start: u64, end: u64, third: u64, leader: (f32, f32)) -> usize {
    let mut wins = 0;
    for weak in [false, true] {
        for width in [1, 2] {
            wins += usize::from(ordinary((start, end), third, weak, width, leader));
        }
    }
    wins
}

#[test]
fn third_claim_must_not_upgrade_the_weaker_overlapping_voice() {
    let mut before = 0;
    let mut after = 0;
    let mut late = 0;
    for start in [16, 19] {
        // Wakes on both sides of the pair's 1500 ms trigger window.
        for third in [44, 60] {
            before += count(start, 72, third, STRONG);
        }
        // B has already withdrawn when C joins A.
        after += count(start, 72, 64, STRONG);
    }
    // A has three measured frames during B's speech, even when A joins last.
    for third in [56, 60] {
        late += count(59, 72, third, STRONG);
    }
    println!("AR18 ordinary before={before}/16 after={after}/8 late={late}/8");
    assert_eq!((before, after, late), (0, 0, 0));
}

#[test]
fn live_leader_and_unmeasured_peak_remain_distinct() {
    for start in [16, 19] {
        for third in [44, 60] {
            assert_eq!(count(start, 62, third, STRONG), 0);
            // B has enough speech evidence for the endpoint but no rankable
            // voice. A's transient is louder than B's peak.
            for end in [62, 72] {
                assert_eq!(count(start, end, third, (STRONG.0, 0.30)), 4);
            }
        }
    }
}

#[test]
fn overlap_via_a_third_claim_does_not_link_distinct_voices() {
    // B is already closed. The only link between B and A is C. As in all
    // these fixtures A has a quiet prefix, with no earlier voiced interval.
    for start in [64, 66] {
        assert_eq!(count(start, start + 13, 60, STRONG), 4);
    }
}
