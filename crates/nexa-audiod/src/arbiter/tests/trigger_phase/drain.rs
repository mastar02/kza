//! The same capture timestamps can reach arbitration in different orders.
//! W0s at 0 and 1600 ms are outside the trigger window. B's three voiced
//! pre-roll marks cover 1360..=1520 ms. Do not infer overlap from the
//! decision clock, even when the two endpoints are open together.

use super::*;
use crate::endpoint::{EndpointDecision, PostWakeEndpoint};

const B_TRIGGER: u64 = 20;
const B_END: u64 = 33;

fn run(a_end: u64, through: u64, b_first: bool, b_epoch: u64, earlier: f32) -> SourceEvidence {
    election(
        a_end,
        through,
        b_epoch,
        earlier,
        None,
        if b_first { &[1, 0] } else { &[0, 1] },
    )
}

fn election(
    a_end: u64,
    through: u64,
    b_epoch: u64,
    b_level: f32,
    c_level: Option<f32>,
    closing: &[usize],
) -> SourceEvidence {
    let start = Instant::now();
    let at = |n| start + Duration::from_millis(80 * n);
    let mut frames = Vec::new();
    let triggers = [0, B_TRIGGER, B_TRIGGER + 2];
    let ends = [a_end, B_END, B_END + 2];
    let last = ends[closing.len() - 1];
    for n in 0..=a_end {
        // Drain up to 20 buffered frames (24 fit) at 1 ms per frame.
        // For A first, resume at B's trigger instead of B's completion.
        let mut decided = at(n);
        if n > through {
            let fence = if closing[0] == 0 { B_TRIGGER } else { last };
            decided = decided.max(at(fence) + Duration::from_millis(n - through));
        }
        frames.push((decided, 0, n));
    }
    for room in 1..closing.len() {
        for n in triggers[room]..=ends[room] {
            // Hold only the final frame of B to make C yield first.
            let decided = if closing[0] == 2 && room == 1 && n == B_END {
                at(last) + Duration::from_micros(500)
            } else {
                at(n)
            };
            frames.push((decided, room, n));
        }
    }
    frames.sort_unstable();
    let arb = WakeArbiter::default();
    let mut active = [None, None, None];
    let mut order = Vec::new();
    let mut winner = None;
    for (decided, room, n) in frames {
        let time = FrameTime::new(decided, at(n)).in_epoch([7, b_epoch, 7][room]);
        let trigger = triggers[room];
        let end = ends[room];
        let voice = [0.04, 0.02, 0.02][room];
        if n == trigger {
            let (begin, open, prior) = if room == 0 {
                (time, [0.; 2], 0.)
            } else {
                let level = if room == 1 { b_level } else { c_level.unwrap() };
                (
                    time.with_preroll(Some((at(n - 3), at(n - 1)))),
                    [8.; 2],
                    level,
                )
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
            let endpoint = PostWakeEndpoint::with_preroll_speech(0.01 / 1.8, room != 0);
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
    assert_eq!(order, closing);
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

#[test]
fn two_yields_keep_each_level_with_its_own_first_contact() {
    // B has marks 17..=19, C 19..=21. The winner cannot use the
    // earlier date from B and the higher amplitude from C together.
    let mut false_clear = 0;
    let mut false_veto = 0;
    for order in [[1, 2, 0], [2, 1, 0]] {
        for (b, c) in [(2., 8.), (8., 2.), (8., 8.), (2., 2.)] {
            for end in [16, 17, 18, 19, B_END + 2] {
                let expected = (end >= 17 && b == 8.) || (end >= 19 && c == 8.);
                let source = election(end, 15, 7, b, Some(c), &order);
                false_clear += u32::from(expected && !source.ambiguous);
                false_veto += u32::from(!expected && source.ambiguous);
            }
        }
    }
    assert_eq!((false_clear, false_veto), (0, 0));
}

fn two_claims() -> (Claim, Claim) {
    let arb = WakeArbiter::default();
    let start = Instant::now();
    let at = |n: u64| start + Duration::from_millis(n * 80);
    let stamp = |n| FrameTime::new(at(n), at(n)).in_epoch(7);
    let a = arb.begin_with_lead(ROOMS[0], stamp(0), 0.9, 0.04, [0.; 2]);
    for n in 0..=16 {
        a.observe_frame_at(0.04, 0.95, 0.01, Some(stamp(n)));
    }
    let b = arb.begin_with_floor(
        ROOMS[1],
        stamp(20).with_preroll(Some((at(17), at(19)))),
        0.9,
        0.02,
        VoiceLead {
            open: [8.; 2],
            earlier: 8.,
        },
        1.,
    );
    for n in 20..=33 {
        b.observe_frame_at(0.02, 0.95, 0.01, Some(stamp(n)));
    }
    let state = arb.state.lock().unwrap();
    (state.claims[0].clone(), state.claims[1].clone())
}

#[test]
fn the_queue_does_not_close_a_one_millisecond_gap() {
    let (leader, peer) = two_claims();
    let first = peer.capture.prefix.unwrap().0;
    let delta = Duration::from_millis(1);
    for end in [first - delta, first, first + delta] {
        let mut delayed = leader.clone();
        delayed.note_earlier(&peer);
        delayed.capture.last = end;
        delayed.close_earlier();
        delayed.voiced_yields = 1;
        delayed
            .yielded_voices
            .record(&peer.room_id, peer.sustained_voice);
        let source = delayed.publication_source(std::iter::empty()).0;
        let mut active = leader.clone();
        active.capture.last = end;
        assert_eq!(active.capture.overlaps(peer.capture), end >= first);
        assert_eq!(
            active
                .publication_source(std::iter::once(&peer))
                .0
                .ambiguous,
            end >= first
        );
        assert_eq!(source.ambiguous, end >= first);
    }
}

// Force pressure independently of microphone turnover. Do not pretend a
// real 24-frame queue could buffer seventeen full consecutive endpoints.
#[test]
fn pending_evidence_is_bounded_and_only_overflow_vetoes_a_disjoint_leader() {
    let (mut leader, peer) = two_claims();
    for _ in 0..REPLACEMENT_LIMIT {
        leader.note_earlier(&peer);
    }
    let mut excess = leader.clone();
    excess.note_earlier(&peer);
    for (mut claim, overflow) in [(leader, false), (excess, true)] {
        claim.close_earlier();
        assert!(
            claim
                .pending_earlier
                .as_ref()
                .is_none_or(|p| p.capacity() == 0)
        );
        let input = std::iter::once(&peer);
        assert!(!claim.source(input.clone()).0.ambiguous);
        assert_eq!(claim.publication_source(input).0.ambiguous, overflow);
    }
    println!(
        "HF81-P pending bytes: claim={} field={} entry={} limit={REPLACEMENT_LIMIT}",
        size_of::<Claim>(),
        size_of::<Option<Vec<(Instant, f32)>>>(),
        size_of::<(Instant, f32)>()
    );
}
