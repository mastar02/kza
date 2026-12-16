//! Extra rejection on overlap in the PCM queue. A newer decision time
//! cannot retract a winner or turn a lost contest into a local command.

use super::*;

fn at(zero: Instant, ms: u64) -> Instant {
    zero + Duration::from_millis(ms)
}

fn recorded(arb: &WakeArbiter, t: Instant, room: &str, start: u64, end: u64) {
    let claim = arb.begin(room, at(t, start), 0.80, 0.09);
    assert_eq!(claim.finish(0.08, at(t, end)), ArbitrationOutcome::Won);
}

fn delayed(arb: &WakeArbiter, t: Instant, room: &str, pcm: u64, read: u64) -> WakeClaim {
    let timer = FrameTime::new(at(t, read), at(t, pcm));
    arb.begin_with_lead(room, timer, 0.99, 0.95, [2., 3.])
}

fn check(claim: WakeClaim, end: FrameTime, prior: Option<&str>) {
    let (result, pending, source) = claim.finish_capture(1., end, true);
    assert!(pending.is_none());
    if let Some(other) = prior {
        assert_eq!(
            result,
            ArbitrationOutcome::Yielded {
                winner_room: other.into()
            }
        );
        assert!(!source.alone);
    } else {
        assert_eq!(result, ArbitrationOutcome::Won);
        assert!(source.alone);
    }
}

#[test]
fn an_earlier_trigger_can_prove_overlap_only_at_the_end_of_the_queued_recording() {
    let t = Instant::now();
    for (end, prior) in [(1999, None), (2000, Some("hall")), (2100, Some("hall"))] {
        let arb = WakeArbiter::default();
        recorded(&arb, t, "hall", 2000, 2700);
        let earlier = delayed(&arb, t, "living", 100, 3650);
        check(earlier, FrameTime::new(at(t, 4200), at(t, end)), prior);
    }
}

#[test]
fn decision_time_and_enqueue_time_are_independent_reasons_to_yield() {
    let t = Instant::now();
    for (arrival, decision, duplicate) in [
        (0, 2000, true),
        (599, 2200, true),
        (2100, 2110, true),
        (2101, 2220, false),
        (3000, 3500, false),
    ] {
        let arb = WakeArbiter::default();
        recorded(&arb, t, "hall", 600, 900);
        let next = delayed(&arb, t, "living", arrival, decision);
        check(next, at(t, 4200).into(), duplicate.then_some("hall"));
    }
    // Even if arrival times are over 1.5 s apart, the existing trigger
    // check still applies to decisions less than 1.5 s apart.
    let arb = WakeArbiter::default();
    let winner = delayed(&arb, t, "living", 0, 1000);
    check(winner, FrameTime::new(at(t, 1400), at(t, 900)), None);
    check(
        delayed(&arb, t, "hall", 2199, 2200),
        at(t, 2900).into(),
        Some("living"),
    );
}

#[test]
fn overlap_in_a_long_utterance_preserves_the_existing_cross_room_rule() {
    let t = Instant::now();
    for (trigger, prior) in [(2000, Some("living")), (3000, Some("living")), (3001, None)] {
        let arb = WakeArbiter::default();
        recorded(&arb, t, "living", 100, 3000);
        check(
            delayed(&arb, t, "hall", trigger, 3500),
            at(t, 4300).into(),
            prior,
        );
    }
}

#[test]
fn a_completed_reserve_has_the_original_capture_edges() {
    let t = Instant::now();
    for (trigger, prior) in [(1000, Some("escritorio")), (2100, None)] {
        let arb = WakeArbiter::default();
        let (louder, held) = competing_pair(&arb, t);
        louder.reject_endpoint();
        assert_eq!(held.poll(at(t, 2300), false), Some(ArbitrationOutcome::Won));
        // The delivery was deferred until 2300, its last sample was 1800.
        check(
            delayed(&arb, t, "living", trigger, 2900),
            at(t, 3400).into(),
            prior,
        );
    }
}

#[test]
fn veto_is_latched_across_winner_retirement_but_does_not_hold_a_reserve() {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    recorded(&arb, t, "living", 0, 1040);
    let a = delayed(&arb, t, "hall", 300, 2000);
    check(a, FrameTime::new(at(t, 16100), at(t, 1000)), Some("living"));
    assert!(arb.quiet_proof(at(t, 20000), Duration::ZERO).is_some());
}

#[test]
fn a_lost_or_rejected_claim_cannot_create_a_winner() {
    let t = Instant::now();
    for room in ["hall", "cocina"] {
        let arb = WakeArbiter::default();
        arb.begin("hall", t, 0.85, 0.1).reject_endpoint();
        check(delayed(&arb, t, room, 10, 2100), at(t, 2350).into(), None);
    }
    let arb = WakeArbiter::default();
    recorded(&arb, t, "hall", 0, 1040);
    // Same-room retriggers are handled by the endpoint and speech guards.
    check(
        delayed(&arb, t, "hall", 300, 2200),
        at(t, 3030).into(),
        None,
    );
}

#[test]
fn capture_clock_thresholds_match_the_interval_reference_on_a_small_grid() {
    let t = Instant::now();
    let mut tested = 0;
    for i in [0, 1, 18, 19, 20, 40, 79] {
        for j in [0, 1, 18, 19, 20, 40, 79] {
            for duration in [0, 1, 4, 19, 42] {
                for tail in [0, 1, 7, 22] {
                    for lag in [1, 18, 19, 23, 24] {
                        let left = CaptureWindow {
                            prefix: None,
                            trigger: at(t, i * 80),
                            last: at(t, (i + duration) * 80),
                        };
                        let right = CaptureWindow {
                            prefix: None,
                            trigger: at(t, j * 80 + lag),
                            last: at(t, (j + tail) * 80 + lag),
                        };
                        let close = (80 * i).abs_diff(80 * j + lag) <= 1500;
                        let gap =
                            (i + duration) * 80 < j * 80 + lag || (j + tail) * 80 + lag < i * 80;
                        assert_eq!(left.overlaps(right), close || !gap);
                        assert_eq!(right.overlaps(left), close || !gap);
                        tested += 1;
                    }
                }
            }
        }
    }
    assert_eq!(tested, 4900);
}

#[test]
fn delayed_silent_trigger_includes_retained_speech_but_not_a_stalled_gap() {
    let t = Instant::now();
    for (first, last, veto) in [
        (100, 200, true), // touches the start of the winning command
        (300, 460, true), // the entire retained speech is a duplicate
        (1199, 1210, true),
        (1201, 1450, false),
        (0, 199, false),     // a completed verifier was stalled before a new trigger
        (4100, 4500, false), // a timestamp beyond the trigger is not evidence
        (1050, 140, false),  // or out of order
    ] {
        let arb = WakeArbiter::default();
        recorded(&arb, t, "hall", 200, 1200);
        let time = FrameTime::new(at(t, 3000), at(t, 2700))
            .with_preroll(Some((at(t, first), at(t, last))));
        let claim = arb.begin_with_lead("living", time, 0.91, 0.2, [0.; 2]);
        check(claim, at(t, 4200).into(), veto.then_some("hall"));
    }
}

#[test]
fn earlier_queued_recordings_cannot_republish_a_winners_prefix() {
    let t = Instant::now();
    let arb = WakeArbiter::default();
    let time =
        FrameTime::new(at(t, 2300), at(t, 2000)).with_preroll(Some((at(t, 580), at(t, 740))));
    let winner = arb.begin_with_lead("hall", time, 0.5, 0.1, [0.; 2]);
    check(winner, at(t, 2800).into(), None);
    let queued = delayed(&arb, t, "living", 200, 4000);
    check(
        queued,
        FrameTime::new(at(t, 4100), at(t, 600)),
        Some("hall"),
    );
}

#[test]
fn prefixes_do_not_bridge_a_gap_or_shift_the_original_trigger_window() {
    let t = Instant::now();
    let interval = |start, end, trigger, last| CaptureWindow {
        trigger: at(t, trigger),
        last: at(t, last),
        prefix: Some((at(t, start), at(t, end))),
    };
    for (a, b, expected) in [
        (
            interval(40, 120, 1600, 1650),
            interval(120, 180, 3200, 3500),
            true,
        ),
        (
            interval(40, 120, 1600, 1650),
            interval(121, 180, 3200, 3500),
            false,
        ),
        (
            interval(40, 120, 1600, 1650),
            interval(650, 850, 3100, 3500),
            true,
        ),
        (
            interval(40, 120, 1600, 1650),
            interval(650, 850, 3101, 3500),
            false,
        ),
    ] {
        assert_eq!(a.overlaps(b), expected);
        assert_eq!(b.overlaps(a), expected);
    }
}

mod multipeer;
