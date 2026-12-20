//! The same capture timestamps can reach arbitration in different orders.
//! W0s at 0 and 1600 ms are outside the trigger window. B's three voiced
//! pre-roll marks cover 1360..=1520 ms. Do not infer overlap from the
//! decision clock, even when the two endpoints are open together.

use super::*;
use crate::endpoint::{EndpointDecision, PostWakeEndpoint};

const B_TRIGGER: u64 = 20;
const B_END: u64 = 33;

fn run(a_end: u64, through: u64, b_first: bool, b_epoch: u64, earlier: f32) -> SourceEvidence {
    let start = Instant::now();
    let at = |n| start + Duration::from_millis(80 * n);
    let mut frames = Vec::new();
    for n in 0..=a_end {
        // Drain up to 17 buffered frames (24 fit) at 1 ms per frame.
        // For A first, resume at B's trigger instead of B's completion.
        let mut decided = at(n);
        if n > through {
            let fence = if b_first { B_END } else { B_TRIGGER };
            decided = decided.max(at(fence) + Duration::from_millis(n - through));
        }
        frames.push((decided, 0, n));
    }
    for n in B_TRIGGER..=B_END {
        frames.push((at(n), 1, n));
    }
    frames.sort_unstable();
    let arb = WakeArbiter::default();
    let mut active = [None, None];
    let mut order = Vec::new();
    let mut winner = None;
    for (decided, room, n) in frames {
        let time = FrameTime::new(decided, at(n)).in_epoch([7, b_epoch][room]);
        let trigger = [0, B_TRIGGER][room];
        let end = [a_end, B_END][room];
        let voice = [0.04, 0.02][room];
        if n == trigger {
            let (begin, open, prior) = if room == 0 {
                (time, [0.; 2], 0.)
            } else {
                (time.with_preroll(Some((at(17), at(19)))), [8.; 2], earlier)
            };
            let claim = arb.begin_with_floor(
                ROOMS[room],
                begin,
                0.9,
                voice,
                VoiceLead {
                    open,
                    earlier: prior,
                },
                1.,
            );
            let endpoint = PostWakeEndpoint::with_preroll_speech(0.01 / 1.8, room == 1);
            // Runtime ranks W0 but the endpoint starts with the next frame.
            claim.observe_frame_at(voice, 0.95, endpoint.level_threshold(), Some(time));
            active[room] = Some((claim, endpoint));
            continue;
        }
        let (claim, mut endpoint) = active[room].take().unwrap();
        let (rms, vad) = if n + 8 <= end {
            (voice, 0.95)
        } else {
            (0.005, 0.)
        };
        claim.observe_frame_at(rms, vad, endpoint.level_threshold(), Some(time));
        let decision = endpoint.observe(rms, Some(vad), Duration::from_millis(80));
        if n < end {
            assert_eq!(decision, EndpointDecision::Listening);
            active[room] = Some((claim, endpoint));
            continue;
        }
        assert_eq!(decision, EndpointDecision::Complete);
        order.push(room);
        let (result, reserve, source) = claim.finish_capture(voice, time, true);
        assert!(reserve.is_none());
        if room == 0 {
            assert_eq!(result, ArbitrationOutcome::Won);
            assert!(!source.alone);
            assert!(winner.replace(source).is_none());
        } else {
            assert_eq!(
                result,
                ArbitrationOutcome::Yielded {
                    winner_room: ROOMS[0].into()
                }
            );
        }
    }
    assert_eq!(order, if b_first { [1, 0] } else { [0, 1] });
    winner.unwrap()
}

#[test]
fn separate_audio_another_epoch_and_a_weak_prefix_leave_the_same_leader() {
    for b_first in [false, true] {
        // The last sample of A precedes the first mark of B by 80 ms.
        assert!(!run(16, 15, b_first, 7, 8.).ambiguous);
        assert!(!run(B_END, 16, b_first, 8, 8.).ambiguous);
        assert!(!run(B_END, 16, b_first, 7, 2.).ambiguous);
    }
}

#[test]
fn draining_the_first_shared_frame_after_the_peer_yields_must_not_grant_a_room() {
    let active = run(B_END, 16, false, 7, 8.);
    assert!(active.ambiguous);
    // B yields when A has already processed +1360 ms.
    assert_eq!(run(B_END, 17, true, 7, 8.), active);
    // A has seen only +1280 ms when B yields. The remaining 17 frames
    // have the exact same arrival stamps and endpoint as above.
    assert_eq!(run(B_END, 16, true, 7, 8.), active);
}

#[test]
fn a_single_common_stamp_at_the_final_boundary_is_still_an_overlap() {
    let active = run(17, 16, false, 7, 8.);
    assert!(active.ambiguous);
    assert_eq!(run(17, 16, true, 7, 8.), active);
}
