//! AR163-M. The earlier W0 has no post-trigger voice, not an incomplete
//! endpoint. The second W0 arrives 19 frames (1520 ms) later. Their last
//! frames arrive simultaneously. Only decision times vary; no waits or ASR.
//! Count arbitration outcomes, never inferred physical destinations.
use super::*;
use crate::endpoint::EndpointDecision::NoSpeech;

const OFFSETS: [u64; 4] = [1499, 1500, 1501, 1520];

fn at(t: Instant, frame: u64, lag: u64) -> FrameTime {
    let pcm = t + Duration::from_millis(frame * 80);
    FrameTime::new(pcm + Duration::from_millis(lag), pcm).in_epoch(7)
}

fn second(arb: &WakeArbiter, room: &str, t: Instant, offset: u64) -> Mic {
    let trigger = at(t, 19, 24 + offset - 1520);
    let first = at(t, 0, 24);
    assert_eq!(
        trigger.decided - first.decided,
        Duration::from_millis(offset)
    );
    Mic::open(arb, room, trigger, MEDIUM)
}

// Five post-trigger speech frames, then eight quiet ones. The endpoint
// therefore closes on the first whole frame beyond one second (1040 ms).
fn voice_step(mic: &mut Mic, t: Instant, start: u64, n: u64) {
    let level = if n - start <= 5 { MEDIUM } else { BACKGROUND };
    let decision = if n - start == 13 { Complete } else { Listening };
    mic.step(at(t, n, 25), level, decision);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Suppressed,
    Restricted,
    Ambiguous,
}

// A loud but unvoiced transient at W0 is sufficient for the fallback.
// A low peak controls for the same NoSpeech endpoint with no peak veto.
fn silence([first, later]: [&str; 2], offset: u64, lag: u64, peak: f32) -> Route {
    let t = Instant::now();
    let arb = WakeArbiter::default();
    let mut a = Mic::open(&arb, first, at(t, 0, 24), (peak, 0.02));
    a.endpoint = a.endpoint.with_late_onset_allowed(true);
    for n in 1..19 {
        a.step(at(t, n, 26), BACKGROUND, Listening);
    }
    let mut b = second(&arb, later, t, offset);
    for n in 19..32 {
        if n > 19 {
            voice_step(&mut b, t, 19, n);
        }
        a.step(at(t, n, 26), BACKGROUND, Listening);
    }
    let retire = || {
        let end = at(t, 32, lag);
        a.step(end, BACKGROUND, NoSpeech);
        assert!(a.endpoint.telemetry().peak_vad < 0.2);
        a.claim.reject_silence_at(Some(end));
    };
    let finish = || {
        voice_step(&mut b, t, 19, 32);
        assert_eq!(b.endpoint.telemetry().vad_voice_ms, 400);
        b.finish(at(t, 32, 25))
    };
    let (outcome, hold, source) = if lag == 24 {
        retire();
        finish()
    } else {
        assert_eq!(lag, 26);
        let closed = finish();
        retire();
        closed
    };
    if outcome == ArbitrationOutcome::Won {
        assert!(source.ambiguous && !source.alone && hold.is_none());
        return Route::Ambiguous;
    }
    assert_eq!(outcome, yielded_to(first));
    assert_eq!(source, SourceEvidence::default());
    let Some(hold) = hold else {
        return Route::Suppressed;
    };
    assert_eq!(
        hold.poll(at(t, 33, 25).decided, false),
        Some(ArbitrationOutcome::Won)
    );
    assert_eq!(
        hold.poll(at(t, 34, 25).decided, false),
        Some(yielded_to(first))
    );
    Route::Restricted
}

#[test]
fn no_speech_on_the_same_frame_is_order_sensitive_only_beyond_the_trigger_window() {
    for rooms in [[LONG, SHORT], [SHORT, LONG]] {
        for offset in OFFSETS {
            let outcomes = |peak| [24, 26].map(|lag| silence(rooms, offset, lag, peak));
            let high = outcomes(STRONG.0);
            assert_eq!(outcomes(WEAK.0), [Route::Ambiguous; 2]);
            assert_eq!(
                high,
                if offset <= 1500 {
                    [Route::Restricted; 2]
                } else {
                    [Route::Ambiguous, Route::Suppressed]
                }
            );
            eprintln!("AR163-M NoSpeech offset_ms={offset} first_last={high:?}");
        }
    }
}

#[test]
fn two_separate_voiced_commands_still_obey_the_independent_duplicate_guard() {
    // The first speech ends at #5, its endpoint at #13. The second
    // microphone hears none of it in its own quiet prefix. This control
    // models different commands, with no semantic information at selection.
    for [first, later] in [[LONG, SHORT], [SHORT, LONG]] {
        for offset in OFFSETS {
            let arb = WakeArbiter::default();
            let t = Instant::now();
            let mut a = Mic::open(&arb, first, at(t, 0, 24), MEDIUM);
            for n in 1..=13 {
                voice_step(&mut a, t, 0, n);
            }
            let (outcome, hold, source) = a.finish(at(t, 13, 25));
            assert_eq!(outcome, ArbitrationOutcome::Won);
            assert!(hold.is_none() && source.alone && !source.ambiguous);
            let mut b = second(&arb, later, t, offset);
            for n in 20..=32 {
                voice_step(&mut b, t, 19, n);
            }
            let (outcome, hold, source) = b.finish(at(t, 32, 25));
            assert!(hold.is_none());
            if offset <= 1500 {
                assert_eq!(outcome, yielded_to(first));
                assert_eq!(source, SourceEvidence::default());
            } else {
                assert_eq!(outcome, ArbitrationOutcome::Won);
                assert!(source.alone && !source.ambiguous);
            }
        }
    }
}
