//! AR20. The reserve itself is never recovered after a new activation.
//! Exercise the publication-only evidence across the original deadline.
use super::*;

const POWER: f32 = 0.09;

fn hold(arb: &WakeArbiter, t: Instant) -> PendingWake {
    let noise = arb.begin("hall", t, 0.7, 0.24);
    let earlier = voiced(arb, "escritorio", t, POWER);
    let end = t + Duration::from_millis(1800);
    let (outcome, reserve, _) = earlier.finish_capture(POWER, end, true);
    assert_eq!(
        outcome,
        ArbitrationOutcome::Yielded {
            winner_room: "hall".into()
        }
    );
    noise.reject_endpoint();
    reserve.expect("deferred voice")
}

fn open(arb: &WakeArbiter, room: &str, time: FrameTime, level: f32) -> WakeClaim {
    let x = arb.begin_with_lead(room, time, 0.9, level, [0.; 2]);
    for _ in 0..3 {
        x.observe_frame(level, 0.9, 0.01)
    }
    x
}

fn winner(x: WakeClaim, end: FrameTime, level: f32) -> SourceEvidence {
    let (outcome, pending, source) = x.finish_capture(level, end, true);
    assert_eq!(outcome, ArbitrationOutcome::Won);
    assert!(pending.is_none());
    source
}

#[test]
fn replacing_a_ready_voice_only_restricts_the_overlapping_source() {
    for (name, room, epoch, lag, level, alone, ambiguous) in [
        ("queued", "living", 0, 1700, 0.05, false, true),
        ("tie", "living", 0, 1700, POWER, false, true),
        ("narrow", "living", 0, 1700, 0.12, false, true),
        ("clear", "living", 0, 1700, 0.14, false, false),
        ("same", "escritorio", 0, 1700, 0.05, true, false),
        ("epoch", "living", 1, 1700, 0.05, true, false),
        ("fresh", "living", 0, 2040, 0.05, true, false),
    ] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let pending = hold(&arb, t);
        let at = t + Duration::from_millis(2040);
        let mut stamp = FrameTime::new(at, t + Duration::from_millis(lag)).in_epoch(epoch);
        if name == "epoch" {
            stamp = stamp.with_preroll(Some((t, t + Duration::from_millis(100))));
        }
        let claim = open(&arb, room, stamp, level);
        assert!(matches!(
            pending.poll(at, false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
        // Earlier evidence was valid when the new recording started. Its
        // ownership and its original deadline cannot move with this endpoint.
        let end = t + Duration::from_secs(5);
        let source = winner(claim, FrameTime::new(end, end).in_epoch(epoch), level);
        assert_eq!(source, SourceEvidence { alone, ambiguous }, "{name}");
    }
}

#[test]
fn a_lost_intermediary_does_not_promote_a_later_copy_or_extend_the_deadline() {
    for (offset, ambiguous) in [(4299, true), (4300, false), (4301, false)] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let pending = hold(&arb, t);
        // First replacement is dropped. The next room still has the same
        // earlier frames in its voiced prefix. Trigger times alone are far.
        drop(arb.begin("cocina", at(1900), 0.7, 0.02));
        drop(pending);
        let at_start =
            FrameTime::new(at(offset), at(3200)).with_preroll(Some((at(1560), at(1720))));
        let next = open(&arb, "living", at_start, 0.03);
        let result = winner(next, FrameTime::new(at(5500), at(5200)), 0.03);
        assert_eq!(
            result,
            SourceEvidence {
                alone: !ambiguous,
                ambiguous
            }
        );
    }
}

#[test]
fn final_arrival_disambiguates_a_queued_trigger_that_led_the_first_recording() {
    for (last, ambiguous) in [(1520, false), (1600, true)] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let pending = hold(&arb, at(1600));
        let next = open(&arb, "living", FrameTime::new(at(3500), t), 0.05);
        drop(pending);
        let result = winner(next, FrameTime::new(at(3600), at(last)), 0.05);
        assert_eq!(
            result,
            SourceEvidence {
                alone: !ambiguous,
                ambiguous
            }
        );
    }
}

#[test]
fn saturation_is_bounded_and_never_opens_a_local_action_or_a_second_standby() {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let until = t + Duration::from_millis(4300);
    let pending = hold(&arb, t);
    {
        let mut state = arb.state.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..REPLACEMENT_LIMIT {
            state.replaced.push(ReplacedVoice {
                room: "living".into(),
                epoch: 1,
                expires: until,
                earlier: 0.,
                prefix_cut: false,
                voice: OriginVoice {
                    span: CaptureWindow {
                        prefix: None,
                        trigger: t,
                        last: t,
                    },
                    level: 1.,
                    direct_only: false,
                },
            });
        }
    }
    let at = t + Duration::from_secs(2);
    let current = open(&arb, "cocina", FrameTime::new(at, at), 0.10);
    assert!(matches!(
        pending.poll(at, false),
        Some(ArbitrationOutcome::Yielded { .. })
    ));
    let state = arb.state.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(state.replaced.len(), REPLACEMENT_LIMIT);
    drop(state);
    let end = t + Duration::from_millis(3150);
    assert_eq!(
        winner(current, FrameTime::new(end, end), 0.10),
        SourceEvidence {
            alone: false,
            ambiguous: true
        }
    );
    let new = arb.begin("cocina", until, 0.9, 0.07);
    let after = until + Duration::from_millis(1120);
    assert_eq!(
        winner(new, FrameTime::new(after, after), 0.07),
        SourceEvidence {
            alone: true,
            ambiguous: false
        }
    );
    assert!(
        arb.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replaced
            .is_empty()
    );
}
