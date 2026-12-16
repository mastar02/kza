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

fn gain(order: [usize; 4], closing_rms: f32) -> Vec<(usize, SourceEvidence)> {
    let arb = WakeArbiter::default();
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
        let first = gain([3, 2, 0, 1], closing_rms);
        let reverse = gain([1, 0, 2, 3], closing_rms);
        assert_eq!(first, vec![(0, AMBIGUOUS)]);
        assert_eq!(reverse, first, "closing_rms={closing_rms}");
    }
}

fn disconnected(drop_first: bool) -> Vec<(usize, SourceEvidence)> {
    let arb = WakeArbiter::default();
    let at = Instant::now();
    let mut lost = Some(voiced(&arb, ROOMS[0], at, 0.11));
    let next = at + Duration::from_millis(80);
    if drop_first {
        drop(lost.take());
    }
    let winner = voiced(&arb, ROOMS[1], next, 0.08);
    let weak = voiced(&arb, ROOMS[3], next, 0.02);
    drop(lost);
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
    assert_eq!(disconnected(false), vec![(1, AMBIGUOUS)]);
    assert_eq!(disconnected(true), disconnected(false));
}

#[test]
fn equal_voice_and_confidence_choose_one_stable_but_ambiguous_recording() {
    let mut reference = None;
    for starts in completion_orders() {
        for ends in completion_orders() {
            let arb = WakeArbiter::default();
            let at = Instant::now();
            let mut claims = [const { None }; 4];
            for i in starts {
                claims[i] = Some(voiced(&arb, ROOMS[i], at, 0.05));
            }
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
