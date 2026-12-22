//! AR426. A sufficient mechanism for the AR413 synthetic slot 12 split.
//! Use rounded aggregates and a synthetic quiet tail with the default floor.
//! The clock orders calls to finish. No ORT, publication or action is simulated.
//! The ordinary 15-frame prefix, three votes in it, and clip RMS are inputs.
//! These tests observe endpoint and election results, not PCM boundaries.
use super::*;
use crate::dsp::NOISE_FLOOR_DEFAULT;
use crate::endpoint::{EndpointDecision, PostWakeEndpoint};

const ROOMS: [&str; 3] = ["escritorio", "living", "cocina"];
const W: [usize; 3] = [45, 45, 46];
const SCORE: [f32; 3] = [0.619, 0.5188, 0.4995];
const TRIGGER: [f32; 3] = [0.002077, 0.002018, 0.002010];
const PEAK: [f32; 3] = [0.0021171, 0.0020330, 0.0020168];
const CLIP: [f32; 3] = [0.03710478, 0.08289822, 0.01020985];

// The post-wake endpoint sees W+1 onwards. The rank sees W too. Put each
// observed live maximum at W+1 and use quiet frames for the rest. Neither
// the exact position of that low maximum nor the remaining VAD tail is known.
async fn election(arb: WakeArbiter, living_first: bool, early_peak: bool) -> Option<usize> {
    let zero = Instant::now();
    let arrival = |n: usize| zero + frame_duration((n + 1) * FRAME_SAMPLES);
    let mut claims: [Option<WakeClaim>; 3] = [None, None, None];
    let mut endpoints = W.map(|_| PostWakeEndpoint::with_preroll_speech(NOISE_FLOOR_DEFAULT, true));
    let mut trigger = TRIGGER;
    let mut clip = CLIP;
    if early_peak {
        // Control: a single larger W0 is already visible before either finish.
        // Keep the other 30 equal-duration frames unchanged.
        trigger[1] = 0.040;
        clip[1] = (CLIP[1].powi(2) + (trigger[1].powi(2) - TRIGGER[1].powi(2)) / 31.).sqrt();
        assert!(trigger[1] > clip[0]);
    }
    let mut wins = Vec::new();
    let mut yields = Vec::new();
    for n in 45..=61 {
        if n == 60 {
            // The earlier loud prefix is still absent from every live rank.
            let state = arb.state.lock().expect("arbitration state");
            for (i, room) in ROOMS.iter().enumerate() {
                let claim = state
                    .claims
                    .iter()
                    .find(|c| c.room_id == *room)
                    .expect("live");
                assert_eq!(claim.sustained_voice, 0.);
                assert_eq!(claim.peak_rms, PEAK[i].max(trigger[i]));
            }
        }
        // Move only the completions on frame 60 by 200 us. Keep W0 order,
        // all PCM arrival stamps and the third room's schedule unchanged.
        let order = if n == 60 && living_first {
            [1, 0, 2]
        } else {
            [0, 1, 2]
        };
        for (slot, i) in order.into_iter().enumerate() {
            if !(W[i]..=W[i] + 15).contains(&n) {
                continue;
            }
            let queued = arrival(n);
            let decided = queued + Duration::from_micros(500 + 200 * slot as u64);
            let at = FrameTime::new(decided, queued).in_epoch(1);
            let endpoint = &mut endpoints[i];
            let threshold = endpoint.level_threshold();
            if n == W[i] {
                // Assume three latest prefix votes up to W-2 (desk) or W-1.
                // W-1 is below level even when its VAD passes. Thus W-2
                // cannot seed a live triple. The ordinary 15-frame prefix
                // gives no late_primary_level bonus.
                assert!([0.002093, 0.002065, 0.002023][i] < threshold);
                let last = n - if i == 0 { 2 } else { 1 };
                let prefix = (arrival(last - 2), arrival(last));
                let claim = arb.begin_with_floor(
                    ROOMS[i],
                    at.with_preroll(Some(prefix)),
                    SCORE[i],
                    trigger[i],
                    [0.; 2],
                    1.,
                );
                claim.observe_frame_at(trigger[i], [0.059, 0.506, 0.404][i], threshold, Some(at));
                claims[i] = Some(claim);
                continue;
            }
            let (rms, vad) = if n == W[i] + 1 {
                (PEAK[i], [0.037, 0.117, 0.174][i])
            } else {
                (NOISE_FLOOR_DEFAULT, 0.01)
            };
            claims[i]
                .as_ref()
                .expect("open")
                .observe_frame_at(rms, vad, threshold, Some(at));
            let decision = endpoint.observe_primary(
                rms,
                Some(vad),
                frame_duration(FRAME_SAMPLES),
                true,
                || false,
            );
            if n < W[i] + 15 {
                assert_eq!(decision, EndpointDecision::Listening);
                continue;
            }
            assert_eq!(decision, EndpointDecision::Complete);
            assert_eq!(endpoint.telemetry().voice_ms, 0);
            let mut claim = claims[i].take().expect("one endpoint");
            claim.settle_delivery(at).await;
            let (result, reserve, source, cut) = claim.finish_recording(clip[i], at, true);
            assert!(reserve.is_none() && !cut);
            match result {
                ArbitrationOutcome::Won => {
                    assert!(source.ambiguous && !source.alone);
                    let state = arb.state.lock().expect("winning claim");
                    let selected = state.claims.iter().find(|c| c.won).expect("one winner");
                    assert_eq!(selected.room_id, ROOMS[i]);
                    assert_eq!(selected.capture.trigger, arrival(45));
                    assert_eq!(selected.capture.last, arrival(60));
                    assert_eq!(selected.peak_rms, clip[i]);
                    wins.push(i);
                }
                ArbitrationOutcome::Yielded { winner_room } => {
                    assert_eq!(source, SourceEvidence::default());
                    if n == 60 && slot == 0 {
                        // A loser can still block the next finisher. In particular,
                        // the live-rank trial must preserve the full closing peak.
                        let state = arb.state.lock().expect("remaining claims");
                        let peer = state
                            .claims
                            .iter()
                            .find(|c| c.room_id == winner_room)
                            .expect("live peer");
                        let (peak, room) = peer
                            .rejected_peaks
                            .strongest_except(&winner_room)
                            .expect("peak veto");
                        assert_eq!((*peak, room.as_str()), (clip[i], ROOMS[i]));
                    }
                    yields.push(winner_room);
                }
                ArbitrationOutcome::Expired => panic!("overlapping claims expired"),
            }
        }
    }
    match wins.as_slice() {
        [winner] => {
            assert_eq!(yields, [ROOMS[*winner]; 2]);
            Some(*winner)
        }
        [] => {
            assert_eq!(yields, [ROOMS[0], ROOMS[1], ROOMS[1]]);
            None
        }
        _ => panic!("duplicate winner"),
    }
}

#[tokio::test(start_paused = true)]
async fn only_the_finishing_room_has_its_full_clip_level() {
    assert_eq!(
        election(WakeArbiter::default(), false, false).await,
        Some(0)
    );
    assert_eq!(election(WakeArbiter::default(), true, false).await, Some(1));
}

#[tokio::test(start_paused = true)]
async fn a_louder_live_peer_can_win_even_when_it_closes_second() {
    assert_eq!(election(WakeArbiter::default(), false, true).await, Some(1));
    assert_eq!(election(WakeArbiter::default(), true, true).await, Some(1));
}

#[cfg(feature = "voice-lab")]
#[tokio::test(start_paused = true)]
async fn live_rank_loses_the_recording_when_living_yields_first() {
    // AR429 negative result: living loses on its live peak (0.0020330),
    // but its full 0.08289822 vetoes both remaining clips. No reserve.
    let trial = WakeArbiter::synthetic_live_peak;
    assert_eq!(election(trial(), false, false).await, Some(0));
    assert_eq!(election(trial(), true, false).await, None);
}

#[cfg(feature = "voice-lab")]
#[tokio::test(start_paused = true)]
async fn live_rank_preserves_an_early_living_peak_in_both_orders() {
    for living_first in [false, true] {
        assert_eq!(
            election(WakeArbiter::synthetic_live_peak(), living_first, true).await,
            Some(1)
        );
    }
}

#[cfg(feature = "voice-lab")]
fn assert_yield(claim: WakeClaim, rms: f32, now: Instant, winner: &str) {
    let (decision, reserve, source) = claim.finish_capture(rms, now, true);
    assert_eq!(
        decision,
        ArbitrationOutcome::Yielded {
            winner_room: winner.into()
        }
    );
    assert!(reserve.is_none());
    assert_eq!(source, SourceEvidence::default());
}

#[cfg(feature = "voice-lab")]
#[test]
fn two_rooms_still_count_the_closing_peak() {
    let now = Instant::now();
    for arb in [WakeArbiter::default(), WakeArbiter::synthetic_live_peak()] {
        let desk = arb.begin(ROOMS[0], now, SCORE[0], PEAK[0]);
        let living = arb.begin(ROOMS[1], now, SCORE[1], PEAK[1]);
        let (decision, reserve, source) = living.finish_capture(CLIP[1], now, true);
        assert_eq!(decision, ArbitrationOutcome::Won);
        assert!(reserve.is_none() && source.ambiguous && !source.alone);
        assert_yield(desk, CLIP[0], now, ROOMS[1]);
    }
}

#[cfg(feature = "voice-lab")]
#[test]
fn sustained_voice_beats_a_larger_live_peak_in_either_arbiter() {
    let now = Instant::now();
    for arb in [WakeArbiter::default(), WakeArbiter::synthetic_live_peak()] {
        let desk = voiced(&arb, ROOMS[0], now, 0.060);
        let living = voiced(&arb, ROOMS[1], now, 0.030);
        let kitchen = voiced(&arb, ROOMS[2], now, 0.020);
        living.observe_frame(0.100, 0.01, 0.01);
        let (decision, reserve, source) = desk.finish_capture(0.040, now, true);
        assert_eq!(decision, ArbitrationOutcome::Won);
        assert!(reserve.is_none() && !source.ambiguous && !source.alone);
        for peer in [living, kitchen] {
            assert_yield(peer, 0.020, now, ROOMS[0]);
        }
    }
}
