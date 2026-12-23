//! Negative controls for the publication witnesses in the four-room matrix.
use super::*;

fn pair() -> (Case, Observed, [Clip; 2]) {
    let case = grid().into_iter().find(|c| c.tag == "pair_desk").unwrap();
    let inputs = case.inputs();
    let rooms = [0, 3];
    let trace = Observed {
        frame: FRAMES - 1,
        opened: rooms
            .map(|room| Opening {
                room,
                tempo: true,
                frame: 42,
                at: Instant::now(),
            })
            .into(),
        drops: vec![Loss {
            room: 3,
            openings: 2,
            stage: "secondary_publication".into(),
            cause: "quiet_proof_invalid".into(),
        }],
    };
    let verified = rooms.map(|room| {
        Clip::identify(
            &inputs,
            &inputs[room].pcm[24 * FRAME_SAMPLES..56 * FRAME_SAMPLES],
        )
    });
    (case, trace, verified)
}

#[test]
fn peer_with_the_same_pulse_and_one_verified_delivery() {
    let (case, trace, calls) = pair();
    trace.reconcile(case, false, &calls, &calls[..1]);
}

#[test]
#[should_panic(expected = "proof veto without a delivery")]
fn a_veto_cannot_substitute_for_a_peer_delivery() {
    let (case, trace, calls) = pair();
    trace.reconcile(case, false, &calls, &[]);
}

#[test]
#[should_panic(expected = "same-room proof veto")]
fn a_winner_cannot_be_its_own_peer() {
    let (case, trace, calls) = pair();
    trace.reconcile(case, false, &calls, &calls[1..]);
}

#[test]
#[should_panic(expected = "veto outside the shared opening")]
fn a_late_opening_cannot_explain_an_earlier_veto() {
    let (case, mut trace, calls) = pair();
    trace.drops[0].openings = 1;
    trace.reconcile(case, false, &calls, &calls[..1]);
}

#[test]
#[should_panic(expected = "veto outside the shared opening")]
fn the_opening_must_be_inside_the_suppressed_clip() {
    let (case, trace, mut calls) = pair();
    calls[1].end = 42;
    trace.reconcile(case, false, &calls, &calls[..1]);
}

#[test]
#[should_panic(expected = "unreconciled secondary PCM")]
fn a_different_publication_cannot_explain_a_veto() {
    let (case, trace, calls) = pair();
    let mut foreign = calls[0].clone();
    foreign.sha = calls[1].sha.clone();
    trace.reconcile(case, false, &calls, &[foreign]);
}

#[test]
#[should_panic(expected = "duplicate secondary delivery")]
fn a_peer_veto_does_not_excuse_a_duplicate() {
    let (case, trace, calls) = pair();
    trace.reconcile(case, false, &calls, &calls);
}

#[test]
#[should_panic(expected = "no late primary before veto")]
fn the_delayed_flag_alone_is_not_evidence_of_a_primary() {
    let (mut case, trace, calls) = pair();
    case.delayed = true;
    trace.reconcile(case, false, &calls[1..], &[]);
}

#[test]
#[should_panic(expected = "missing late primary veto")]
fn a_delayed_primary_requires_the_actual_veto() {
    let (mut case, mut trace, calls) = pair();
    case.delayed = true;
    trace.drops.clear();
    trace.reconcile(case, false, &calls[1..], &[]);
}

#[test]
#[should_panic(expected = "duplicate proof veto")]
fn two_losses_cannot_account_for_one_clip() {
    let (case, mut trace, calls) = pair();
    let (_, second, _) = pair();
    trace.drops.extend(second.drops);
    trace.reconcile(case, false, &calls, &calls[..1]);
}

#[test]
#[should_panic(expected = "unexpected veto during an election")]
fn a_peer_veto_is_not_an_election_yield() {
    let (case, trace, calls) = pair();
    trace.reconcile(case, true, &calls, &calls[..1]);
}

#[test]
#[should_panic(expected = "unexpected primary in a secondary pair")]
fn a_primary_is_not_a_secondary_witness() {
    let (case, mut trace, calls) = pair();
    trace.opened[0].tempo = false;
    trace.reconcile(case, false, &calls, &calls[..1]);
}
