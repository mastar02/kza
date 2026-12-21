//! AR167-T. A's own veto and B's inherited one are distinguishable
//! without reading the arbiter state or constructing a reserve by hand.
use super::*;
use crate::endpoint::EndpointDecision::NoSpeech;

fn short_blocker(arb: &WakeArbiter, t: Instant, marked: bool) -> PendingWake {
    // W0 and two positive frames give A a sustained rank. Only the two
    // post-trigger frames count towards its 240 ms speech minimum.
    let (mut a, held) = start_pair(arb, t, marked, 2);
    for n in 23..=32 {
        a.frame(
            queued(t, 80 * n, 1200 + 80 * n),
            NOISE_FLOOR_DEFAULT,
            if n == 32 { NoSpeech } else { Listening },
        );
    }
    // Match the runtime branch for NoSpeech with a non-silent VAD peak.
    let stats = a.endpoint.telemetry();
    assert_eq!(stats.voice_ms, 160);
    assert!(stats.peak_vad >= 0.2);
    a.claim.reject_endpoint();
    held
}

#[test]
fn a_late_cut_blocks_b_but_b_cannot_relay_it_to_c() {
    for marked in [false, true] {
        // Polling spends B. Run the identical pair again for each C,
        // letting the new claim supersede B before that first poll.
        let t = Instant::now();
        let arb = WakeArbiter::default();
        let held = short_blocker(&arb, t, marked);
        let expected = if marked {
            yielded()
        } else {
            ArbitrationOutcome::Won
        };
        assert_eq!(held.poll(at(t, 3761), false), Some(expected));

        // A ends at 2560, B covers 1920..2960. C has no voiced prefix.
        // Its trigger ending at 2480 touches both, at 2640 only B.
        for arrival in [2480, 2640] {
            let t = Instant::now();
            let arb = WakeArbiter::default();
            let held = short_blocker(&arb, t, marked);
            let c = Mic::open(&arb, 2, queued(t, arrival, 3761), HIGH);
            assert_eq!(held.poll(at(t, 3762), false), Some(yielded()));
            let cut = marked && arrival == 2480;
            assert_eq!(finish_c(c, t, arrival, 3761), (false, cut, cut));
        }
    }
}

// Reverse the arrival order. B's last sample is 1040, well before A's
// first. B decides at 1790, after A has acquired a three-frame rank.
// Losing the blocker retires both recordings before C enters.
fn lost_pair(arb: &WakeArbiter, t: Instant, prefix: bool, marked: bool) {
    let b_time = |n: u64| queued(t, 80 * n, 750 + 80 * n);
    let mut b = Mic::open(arb, 1, b_time(0), LOW);
    for n in 1..=10 {
        b.short_frame(b_time(n), n, LOW);
    }
    let trigger = stamp(t, 1600)
        .with_preroll(prefix.then(|| (at(t, 1280), at(t, 1360))))
        .with_prefix_cut(marked);
    let mut a = Mic::open(arb, 0, trigger, BLOCKER);
    b.short_frame(b_time(11), 11, LOW);
    a.frame(stamp(t, 1680), BLOCKER, Listening);
    b.short_frame(b_time(12), 12, LOW);
    a.frame(stamp(t, 1760), BLOCKER, Listening);
    b.short_frame(b_time(13), 13, LOW);
    let (outcome, held, _, _) = b.claim.finish_recording(short_rms(LOW), b_time(13), true);
    assert_eq!(outcome, yielded());
    let held = held.unwrap();
    assert_eq!(held.poll(at(t, 1791), false), None);
    drop(a);
    assert_eq!(held.poll(at(t, 1792), false), Some(yielded()));
}

#[test]
fn the_final_arrival_must_reach_the_retired_trigger_or_its_voiced_prefix() {
    for prefix in [false, true] {
        let edge = if prefix { 1280 } else { 1600 };
        for marked in [false, true] {
            for last in [edge - 1, edge, edge + 1] {
                let t = Instant::now();
                let arb = WakeArbiter::default();
                lost_pair(&arb, t, prefix, marked);
                // C already touches B. It starts within 1500 ms of A's
                // trigger, but that proximity alone cannot transmit a cut.
                let arrival = last - 13 * 80;
                let c = Mic::open(&arb, 2, queued(t, arrival, 1800), HIGH);
                let cut = marked && last >= edge;
                assert_eq!(finish_c(c, t, arrival, 1800), (false, cut, cut));
            }
        }
        // C starts one frame after A's last arrival. Neither retired
        // voice can affect this independent capture despite close starts.
        let t = Instant::now();
        let arb = WakeArbiter::default();
        lost_pair(&arb, t, prefix, true);
        let c = Mic::open(&arb, 2, stamp(t, 1840), HIGH);
        assert_eq!(finish_c(c, t, 1840, 1840), (true, false, false));
    }
}

#[test]
fn a_replacement_before_the_first_post_retirement_poll_obeys_the_original_expiry() {
    for decision in [5460, 5461, 5462] {
        let t = Instant::now();
        let arb = WakeArbiter::default();
        let (a, held) = reserve(&arb, t, true);
        retire(a, t);
        // No poll between A's rejection and the opening of C. A snapshot
        // taken one ms before expiry remains binding through C's endpoint.
        let c = Mic::open(&arb, 2, queued(t, 4960, decision), HIGH);
        assert_eq!(held.poll(at(t, decision + 1), false), Some(yielded()));
        let cut = decision < 5461;
        assert_eq!(finish_c(c, t, 4960, decision), (!cut, cut, cut));
    }
}
