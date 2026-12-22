//! AR426. A sufficient mechanism for the AR413 synthetic slot 12 split.
//! Use rounded aggregates and a synthetic quiet tail with the default floor.
//! The clock orders calls to finish. No ORT, publication or action is simulated.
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
async fn election(living_first: bool, early_peak: bool) -> usize {
    let arb = WakeArbiter::default();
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
                    let start = (W[i] - 15) * FRAME_SAMPLES;
                    assert_eq!((start, (n + 1) * FRAME_SAMPLES - start), (38_400, 39_680));
                    wins.push(i);
                }
                ArbitrationOutcome::Yielded { winner_room } => yields.push(winner_room),
                ArbitrationOutcome::Expired => panic!("overlapping claims expired"),
            }
        }
    }
    assert_eq!(wins.len(), 1);
    assert_eq!(yields, [ROOMS[wins[0]]; 2]);
    wins[0]
}

#[tokio::test(start_paused = true)]
async fn only_the_finishing_room_has_its_full_clip_level() {
    assert_eq!(election(false, false).await, 0);
    assert_eq!(election(true, false).await, 1);
}

#[tokio::test(start_paused = true)]
async fn a_louder_live_peer_can_win_even_when_it_closes_second() {
    assert_eq!(election(false, true).await, 1);
    assert_eq!(election(true, true).await, 1);
}
