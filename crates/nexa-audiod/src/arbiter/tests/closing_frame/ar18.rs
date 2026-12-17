//! AR18. At 80 ms per tick B reaches the 5 s cap at #63. A finishes after
//! eight quiet frames. C can yield, prove NoSpeech or itself hit the cap.
//! Only the direct A/B overlap should constrain A. No group recovery.
use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Third {
    Silent,
    Weak,
    Capped,
}

fn ordinary(
    (start, end): (u64, u64),
    third: u64,
    mode: Third,
    width: u64,
    leader: (f32, f32),
    delayed: bool,
) -> bool {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let stamp = |n: u64, lag: u64| {
        let arrival = t + Duration::from_millis(n * 80);
        FrameTime::new(arrival + Duration::from_millis(lag), arrival)
    };
    let (level, last) = match mode {
        Third::Silent => (BACKGROUND, third + 32),
        Third::Weak => (WEAK, third + 13),
        Third::Capped => (WEAK, third + 63),
    };
    let retire = if delayed { 65 } else { 63 };
    let mut b = Some(Mic::open(&arb, LONG, stamp(0, 1), leader));
    let mut a = None;
    let mut c = None;
    let mut result = None;
    for n in 1..=end.max(retire).max(last) {
        if n == retire {
            let mut capped = b.take().expect("B");
            capped.step(stamp(63, 1 + 80 * (n - 63)), leader, IncompleteAtMax);
            capped.claim.reject_endpoint();
        } else if n < 63 {
            b.as_mut().expect("B").step(stamp(n, 1), leader, Listening);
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
            if mode == Third::Capped {
                other.step(at, level, IncompleteAtMax);
                other.claim.reject_endpoint();
            } else if mode == Third::Weak {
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
                if mode == Third::Capped || n <= third + 5 {
                    level
                } else {
                    BACKGROUND
                },
                Listening,
            );
        }
    }
    result.expect("A must finish")
}

fn count(start: u64, end: u64, third: u64, leader: (f32, f32)) -> usize {
    let mut wins = 0;
    for mode in [Third::Silent, Third::Weak] {
        for width in [1, 2] {
            wins += usize::from(ordinary((start, end), third, mode, width, leader, false));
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

#[test]
fn delayed_last_block_is_not_audio_from_a_later_order() {
    // B's last audio arrives at #63. Its decision is 161 ms late, after A's
    // trigger in both cases. Only #62 shares audio with the capped room.
    for mode in [Third::Silent, Third::Weak] {
        // C can join before or after B's retirement.
        for third in [60, 66] {
            assert!(ordinary((64, 77), third, mode, 1, STRONG, true));
            assert!(!ordinary((62, 75), third, mode, 1, STRONG, true));
        }
    }
}

#[test]
fn two_direct_rejections_keep_the_strongest_level_and_its_tiebreak() {
    // C hits its own cap at #64. Either retirement can run first. An equal
    // voice at the same wake score loses to B's earlier registration.
    for delayed in [false, true] {
        for leader in [STRONG, MEDIUM, WEAK] {
            let won = ordinary((16, 72), 1, Third::Capped, 1, leader, delayed);
            assert_eq!(won, leader == WEAK);
        }
    }
}

#[test]
fn equal_rejected_voices_require_a_measured_tie_winner_in_either_order() {
    // B beats A on confidence. C has the same voice level but would lose
    // the tie. Both start with voiced pre-roll, then share 48 frames with A.
    for reverse in [false, true] {
        for missing in [false, true] {
            for overtake in [false, true] {
                let arb = WakeArbiter::default();
                let t = Instant::now();
                let at = |n: u64| {
                    let arrival = t + Duration::from_millis(n * 80);
                    FrameTime::new(arrival + Duration::from_millis(1), arrival)
                };
                let threshold = PostWakeEndpoint::new(NOISE_FLOOR_DEFAULT).level_threshold();
                let opening = at(3).with_preroll(Some((at(0).arrived, at(2).arrived)));
                let lead = [MEDIUM.0 / threshold; 2];
                let b = arb.begin_with_lead(LONG, opening, 0.85, MEDIUM.0, lead);
                let c = arb.begin_with_lead("cocina", opening, 0.75, MEDIUM.0, lead);
                let mut a = None;
                for n in 0..=63 {
                    let time = at(n + 3);
                    let stamp = if missing && n == 32 {
                        FrameTime::captured(time.decided, None, time.arrived)
                    } else {
                        time
                    };
                    b.observe_frame_at(MEDIUM.0, MEDIUM.1, threshold, Some(stamp));
                    c.observe_frame_at(MEDIUM.0, MEDIUM.1, threshold, Some(time));
                    if n == 16 {
                        a = Some(Mic::open(&arb, SHORT, time, MEDIUM));
                    } else if let Some(a) = &mut a {
                        let level = if n == 20 { (0.26, 0.02) } else { MEDIUM };
                        a.step(time, level, Listening);
                    }
                }
                for peer in if reverse { [c, b] } else { [b, c] } {
                    peer.reject_endpoint();
                }
                let mut a = a.expect("A");
                for n in 64..=74 {
                    let level = if n > 66 {
                        BACKGROUND
                    } else if overtake {
                        STRONG
                    } else {
                        MEDIUM
                    };
                    a.step(at(n + 3), level, if n == 74 { Complete } else { Listening });
                }
                let (out, hold, source) = a.finish(at(77));
                assert!(hold.is_none() && !source.alone);
                if missing || overtake {
                    assert_eq!(out, ArbitrationOutcome::Won);
                    assert!(source.ambiguous);
                } else {
                    assert_eq!(out, yielded_to(LONG));
                }
            }
        }
    }
}
