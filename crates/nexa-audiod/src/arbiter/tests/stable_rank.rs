//! One synchronized synthetic frame reaches the four rooms in opposite orders.
//! The selected recording and certainty of location are separate assertions.

use super::*;

const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];
const AMBIGUOUS: SourceEvidence = SourceEvidence {
    alone: false,
    ambiguous: true,
};

fn finish(
    mut claims: [Option<WakeClaim>; 4],
    order: [usize; 4],
    final_rms: [f32; 4],
    at: Instant,
) -> Vec<(usize, SourceEvidence)> {
    let mut wins = Vec::new();
    for role in order {
        let Some(claim) = claims[role].take() else {
            continue;
        };
        let (outcome, reserve, source) = claim.finish_capture(final_rms[role], at, true);
        assert!(reserve.is_none());
        match outcome {
            ArbitrationOutcome::Won => wins.push((role, source)),
            ArbitrationOutcome::Yielded { .. } => (),
            ArbitrationOutcome::Expired => panic!("synthetic election expired"),
        }
    }
    assert!(wins.len() <= 1);
    wins
}

fn candidate() -> WakeArbiter {
    WakeArbiter::synthetic_stable_rank(ROOMS)
}

// Simulate a final frame that arrives after the other room withdraws. The
// trial compares equal streams only through the frame currently available.
// Its synthetic slot priority must not outlive that evidence, or be lost if
// the third voiced observation is still queued in one of the rooms.
fn late_tie(ready: bool, stays_equal: bool) -> (ArbitrationOutcome, bool) {
    let arb = candidate();
    arb.synthetic_rank_frame(0, true);
    let t = Instant::now();
    let first = arb.begin(ROOMS[1], t, 0.74, 0.20);
    let retired = voiced(&arb, ROOMS[0], t, 0.05);
    for _ in 0..2 {
        first.observe_frame(0.05, 0.88, 0.01);
    }
    if ready {
        first.observe_frame(0.05, 0.88, 0.01);
    }
    retired.reject_endpoint();
    arb.synthetic_rank_frame(1, stays_equal);
    if !ready {
        first.observe_frame(0.05, 0.88, 0.01);
    }
    let (outcome, reserve, source) =
        first.finish_capture(0.05, t + Duration::from_millis(400), true);
    if outcome == ArbitrationOutcome::Won {
        assert_eq!(source, AMBIGUOUS);
    }
    (outcome, reserve.is_some())
}

#[test]
fn a_retired_synthetic_tie_waits_for_the_final_sustained_level() {
    let expected = late_tie(true, true);
    assert!(expected.1 && matches!(expected.0, ArbitrationOutcome::Yielded { .. }));
    assert_eq!(late_tie(false, true), expected);
}

#[test]
fn a_retired_synthetic_tie_cannot_outlive_identical_input() {
    for ready in [false, true] {
        assert_eq!(late_tie(ready, false), (ArbitrationOutcome::Won, false));
    }
}

#[test]
fn two_retired_ties_keep_the_correct_room_for_each_final_order() {
    for reverse in [false, true] {
        for identical in [false, true] {
            let arb = candidate();
            arb.synthetic_rank_frame(0, true);
            let t = Instant::now();
            let at = |n: u64| {
                let time = t + Duration::from_millis(n * 80);
                FrameTime::new(time, time)
            };
            let begin = |i: usize| arb.begin_with_lead(ROOMS[i], at(0), 0.74, 0.05, [0.; 2]);
            // Arrival would prefer cocina. Equal synthetic PCM prefers
            // escritorio. Neither of them may be replaced by living.
            let c = begin(2);
            let a = begin(1);
            let b = begin(0);
            for n in 0..3 {
                for claim in [&a, &b, &c] {
                    claim.observe_frame_at(0.05, 0.88, 0.01, Some(at(n)));
                }
            }
            for peer in if reverse { [c, b] } else { [b, c] } {
                peer.reject_endpoint();
            }
            arb.synthetic_rank_frame(1, identical);
            a.observe_frame_at(0.13, 0.02, 0.01, Some(at(3)));
            let (outcome, pending, source) = a.finish_capture(0.13, at(3), true);
            let selected = ROOMS[if identical { 0 } else { 2 }];
            assert_eq!(
                outcome,
                ArbitrationOutcome::Yielded {
                    winner_room: selected.to_owned()
                }
            );
            assert!(pending.is_none());
            assert_eq!(source, SourceEvidence::default());
        }
    }
}

fn gain(arb: WakeArbiter, order: [usize; 4], closing_rms: f32) -> Vec<(usize, SourceEvidence)> {
    arb.synthetic_rank_frame(0, false);
    let at = Instant::now();
    // A late trigger can put a loud syllable entirely before the trigger.
    // The higher-gain room has no 240 ms of post-wake VAD evidence.
    let mut claims = [const { None }; 4];
    for i in order {
        claims[i] = Some(if i == 1 {
            arb.begin(ROOMS[i], at, 0.74, 0.02)
        } else {
            voiced(&arb, ROOMS[i], at, [0.06, 0., 0.02, 0.01][i])
        });
    }
    arb.synthetic_rank_frame(1, false);
    finish(
        claims,
        order,
        [0.03, closing_rms, 0.01, 0.01],
        at + Duration::from_millis(1_040),
    )
}

#[test]
fn a_same_frame_final_rms_cannot_erase_the_only_ambiguous_recording() {
    for closing_rms in [0.02, 0.08] {
        let first = gain(candidate(), [3, 2, 0, 1], closing_rms);
        let reverse = gain(candidate(), [1, 0, 2, 3], closing_rms);
        assert_eq!(first, vec![(0, AMBIGUOUS)]);
        assert_eq!(reverse, first, "closing_rms={closing_rms}");
    }
}

fn disconnected(
    arb: WakeArbiter,
    drop_first: bool,
    prior_frame: bool,
) -> Vec<(usize, SourceEvidence)> {
    arb.synthetic_rank_frame(0, false);
    let at = Instant::now();
    let mut lost = Some(voiced(&arb, ROOMS[0], at, 0.11));
    let next = at + Duration::from_millis(80);
    if !prior_frame {
        arb.synthetic_rank_frame(1, false);
    }
    if drop_first {
        drop(lost.take());
    }
    if prior_frame {
        arb.synthetic_rank_frame(1, false);
    }
    let winner = voiced(&arb, ROOMS[1], next, 0.08);
    let weak = voiced(&arb, ROOMS[3], next, 0.02);
    drop(lost);
    arb.synthetic_rank_frame(2, false);
    let last = voiced(&arb, ROOMS[2], next + Duration::from_millis(80), 0.01);
    finish(
        [None, Some(winner), Some(last), Some(weak)],
        [1, 2, 3, 0],
        [0.01; 4],
        next + Duration::from_millis(1_040),
    )
}

#[test]
fn a_same_frame_disconnect_cannot_certify_a_clear_source() {
    assert_eq!(
        disconnected(candidate(), false, false),
        vec![(1, AMBIGUOUS)]
    );
    assert_eq!(
        disconnected(candidate(), true, false),
        disconnected(candidate(), false, false)
    );
}

#[test]
fn equal_voice_and_confidence_choose_one_stable_but_ambiguous_recording() {
    let mut reference = None;
    for starts in completion_orders() {
        for ends in completion_orders() {
            let arb = candidate();
            arb.synthetic_rank_frame(0, true);
            let at = Instant::now();
            let mut claims = [const { None }; 4];
            for i in starts {
                claims[i] = Some(voiced(&arb, ROOMS[i], at, 0.05));
            }
            arb.synthetic_rank_frame(1, true);
            let result = finish(claims, ends, [0.01; 4], at + Duration::from_millis(1_040));
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].1, AMBIGUOUS);
            assert_eq!(
                *reference.get_or_insert(result[0].0),
                result[0].0,
                "{starts:?} {ends:?}"
            );
        }
    }
}

#[test]
fn default_and_instrumented_arbiters_keep_the_original_decisions() {
    for make in [WakeArbiter::default, WakeArbiter::synthetic_rank_witness] {
        assert!(gain(make(), [1, 0, 2, 3], 0.08).is_empty());
        assert_eq!(gain(make(), [3, 2, 0, 1], 0.08), vec![(0, AMBIGUOUS)]);
        assert!(!disconnected(make(), true, false)[0].1.ambiguous);
        assert!(disconnected(make(), false, false)[0].1.ambiguous);
        assert_eq!(tied(make(), "same"), vec![(3, AMBIGUOUS)]);
    }
    assert!(!disconnected(candidate(), true, true)[0].1.ambiguous);
}

fn tied(arb: WakeArbiter, case: &str) -> Vec<(usize, SourceEvidence)> {
    let at = Instant::now();
    if case != "unmarked" {
        arb.synthetic_rank_frame(0, true);
    }
    let mut claims = [const { None }; 4];
    for i in [3, 2, 1, 0] {
        if i == 2 && case == "later" {
            arb.synthetic_rank_frame(1, true);
        }
        let score = if case == "score" && i == 2 {
            0.91
        } else {
            0.75
        };
        let rms = if case == "level" && i == 1 {
            0.10
        } else {
            0.05
        };
        let c = arb.begin(ROOMS[i], at, score, rms);
        for _ in 0..3 {
            c.observe_frame(rms, 1., 0.01);
        }
        claims[i] = Some(c);
    }
    if case == "different" {
        arb.synthetic_rank_frame(1, false);
        arb.synthetic_rank_frame(2, true);
    }
    finish(
        claims,
        [0, 1, 2, 3],
        [0.01; 4],
        at + Duration::from_millis(1040),
    )
}

#[test]
fn distinct_start_pcm_or_acoustic_evidence_keeps_the_live_ranking() {
    assert_eq!(tied(candidate(), "same"), vec![(0, AMBIGUOUS)]);
    for case in ["unmarked", "later", "score", "level", "different"] {
        let before = tied(WakeArbiter::default(), case);
        assert_eq!(tied(candidate(), case), before, "{case}");
        assert_eq!(
            before[0].0,
            match case {
                "score" => 2,
                "level" => 1,
                _ => 3,
            }
        );
    }
}

#[test]
fn the_full_veto_survives_later_frames_rejections_and_cancellation() {
    for case in [
        "next", "empty", "loss", "new", "reject", "live", "prior", "late",
    ] {
        let arb = candidate();
        arb.synthetic_rank_frame(0, false);
        let at = Instant::now();
        let leader = voiced(&arb, ROOMS[0], at, 0.06);
        let third = arb.begin(
            ROOMS[2],
            at,
            0.75,
            if case == "prior" { 0.07 } else { 0.01 },
        );
        if case == "late" {
            arb.synthetic_rank_frame(1, false);
        }
        let second = arb.begin(ROOMS[1], at, 0.82, if case == "live" { 0.06 } else { 0.02 });
        let mut third = Some(third);
        if case == "prior" {
            assert!(matches!(
                third.take().unwrap().finish(0.01, at),
                ArbitrationOutcome::Yielded { .. }
            ));
        }
        assert!(matches!(
            second.finish(0.08, at),
            ArbitrationOutcome::Yielded { .. }
        ));
        match case {
            "next" => arb.synthetic_rank_frame(1, false),
            "empty" => {
                arb.synthetic_rank_frame(1, false);
                arb.synthetic_rank_frame(2, false);
            }
            "loss" => drop(third.take()),
            "new" => drop(arb.begin(ROOMS[3], at, 0.40, 0.01)),
            "reject" => third.take().unwrap().reject_endpoint(),
            _ => (),
        }
        let (decision, hold, _) = leader.finish_capture(0.01, at, true);
        assert!(
            matches!(decision, ArbitrationOutcome::Yielded { .. }),
            "{case}"
        );
        assert!(hold.is_none());
    }
}

#[test]
fn a_third_voice_cannot_make_a_cycle_or_inherit_a_losers_tie() {
    let triples: Vec<_> = completion_orders()
        .into_iter()
        .filter(|order| order[3] == 3)
        .collect();
    assert_eq!(triples.len(), 6);
    assert!(triples.contains(&[1, 2, 0, 3]));
    for starts in &triples {
        for &ends in &triples {
            for identical in [true, false] {
                for (third, strongest) in [(0.03, 2), (0.05, 3), (0.08, 1)] {
                    let arb = candidate();
                    arb.synthetic_rank_frame(0, true);
                    let t = Instant::now();
                    let mut claims = [const { None }; 4];
                    // Equal peaks and wake scores. After three voiced frames
                    // only the sustained levels can distinguish these signals.
                    for &i in &starts[..3] {
                        let c = arb.begin(ROOMS[i], t, 0.74, 0.11);
                        let level = if i == 2 { third } else { 0.05 };
                        for _ in 0..3 {
                            c.observe_frame(level, 0.88, 0.01);
                        }
                        claims[i] = Some(c);
                    }
                    arb.synthetic_rank_frame(1, identical);
                    let actual = finish(claims, ends, [0.01; 4], t + Duration::from_millis(960));
                    let expected = if strongest == 1 {
                        (
                            2,
                            SourceEvidence {
                                alone: false,
                                ambiguous: false,
                            },
                        )
                    } else if identical {
                        (0, AMBIGUOUS)
                    } else {
                        let first = starts.iter().find(|&&slot| slot < strongest).unwrap();
                        (*first, AMBIGUOUS)
                    };
                    assert_eq!(
                        actual,
                        [expected],
                        "{starts:?} {ends:?} identical={identical} third={third}"
                    );
                }
            }
        }
    }
}

fn later_leader(drop_first: bool, order: [usize; 4]) -> Vec<(usize, SourceEvidence)> {
    let arb = candidate();
    let t = Instant::now();
    arb.synthetic_rank_frame(0, false);
    let mut lost = Some(voiced(&arb, ROOMS[0], t, 0.12));
    arb.synthetic_rank_frame(1, false);
    if drop_first {
        drop(lost.take());
    }
    let weak = t + Duration::from_millis(80);
    let first = voiced(&arb, ROOMS[1], weak, 0.02);
    let second = voiced(&arb, ROOMS[2], weak, 0.03);
    drop(lost);
    arb.synthetic_rank_frame(2, false);
    let leader = voiced(&arb, ROOMS[3], weak + Duration::from_millis(80), 0.08);
    let at = t + Duration::from_millis(1040);
    let result = finish(
        [None, Some(first), Some(second), Some(leader)],
        order,
        [0.01; 4],
        at,
    );
    // The last overlapping claimant has completed. A new, independent
    // command must not inherit a stale disconnect or an ambiguous tie.
    arb.synthetic_rank_frame(3, false);
    let later = at + OVERLAP_WINDOW + Duration::from_millis(1);
    let fresh = voiced(&arb, ROOMS[0], later, 0.04);
    let (verdict, hold, evidence) = fresh.finish_capture(0.01, later, true);
    assert_eq!(verdict, ArbitrationOutcome::Won);
    assert!(hold.is_none() && evidence.alone && !evidence.ambiguous);
    result
}

#[test]
fn a_later_stronger_winner_must_keep_the_same_frame_disconnect_uncertainty() {
    for order in completion_orders().into_iter().filter(|o| o[3] == 0) {
        let known = later_leader(false, order);
        assert_eq!(known, [(3, AMBIGUOUS)]);
        assert_eq!(later_leader(true, order), known, "{order:?}");
    }
}

#[test]
fn overlapping_starts_cannot_renew_the_original_loss_forever() {
    let arb = candidate();
    let t = Instant::now();
    arb.synthetic_rank_frame(0, false);
    drop(voiced(&arb, ROOMS[0], t, 0.09));
    let weak = voiced(&arb, ROOMS[1], t, 0.02);
    arb.synthetic_rank_frame(1, false);
    let near_limit = t + RETENTION_WINDOW - Duration::from_millis(80);
    let recent = voiced(&arb, ROOMS[2], near_limit, 0.04);
    {
        let state = arb.state.lock().unwrap();
        assert_eq!(state.claims.len(), 2);
        assert!(state.claims.iter().all(Claim::requires_uncertainty));
    }
    arb.synthetic_rank_frame(2, false);
    let expired = near_limit + Duration::from_millis(160);
    let latest = voiced(&arb, ROOMS[3], expired, 0.10);
    {
        let state = arb.state.lock().unwrap();
        assert_eq!(state.claims.len(), 2);
        assert!(state.claims[0].requires_uncertainty());
        assert!(!state.claims[1].requires_uncertainty());
    }
    // The expired marker does not authorize clearing an unaccounted peer.
    let (result, pending, source) = latest.finish_capture(0., expired, true);
    assert_eq!(result, ArbitrationOutcome::Won);
    assert!(pending.is_none());
    assert_eq!(source, AMBIGUOUS);
    drop((recent, weak));
}
