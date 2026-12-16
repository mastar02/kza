//! Synthetic queue and decision clocks. Count selections, not actions.
//! All times are offsets from one origin, including ties at the same tick.

use super::*;

fn timer(t: Instant, pcm: u64, read: u64) -> FrameTime {
    assert!(pcm <= read);
    FrameTime::new(at(t, read), at(t, pcm))
}

fn lost_to(room: &str) -> ArbitrationOutcome {
    ArbitrationOutcome::Yielded {
        winner_room: room.into(),
    }
}

fn speech(claim: &WakeClaim, level: f32) {
    for _ in 0..3 {
        claim.observe_frame(level, 0.92, 0.01);
    }
}

fn resolve(claim: WakeClaim, end: FrameTime) -> ArbitrationOutcome {
    let (result, pending, source) = claim.finish_capture(0.01, end, true);
    assert!(pending.is_none());
    if result != ArbitrationOutcome::Won {
        assert_eq!(source, SourceEvidence::default());
    }
    result
}

#[test]
fn a_winner_with_three_queued_rivals_survives_all_start_and_finish_orders() {
    let t = Instant::now();
    let rooms = ["cocina", "living", "hall", "escritorio"];
    let orders = completion_orders();
    let mut cases = 0;
    for starts in &orders {
        let [winner, b, c, d] = starts.map(|i| rooms[i]);
        for ends in orders.iter().filter(|order| order[3] == 3) {
            let arb = WakeArbiter::default();
            recorded(&arb, t, winner, 0, 1040);
            let mut claims = [
                delayed(&arb, t, b, 0, 1520),
                delayed(&arb, t, c, 0, 1600),
                delayed(&arb, t, d, 0, 1680),
            ]
            .map(Some);
            for (n, &i) in ends[..3].iter().enumerate() {
                let Some(claim) = claims[i].take() else {
                    panic!("invalid completion order")
                };
                check(claim, timer(t, 1040, 1760 + 80 * n as u64), Some(winner));
            }
            cases += 1;
        }
    }
    assert_eq!(cases, 24 * 6);
}

#[test]
fn two_late_votes_cannot_reopen_a_promoted_reserve_or_poison_the_next_event() {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let (blocker, held) = competing_pair(&arb, t);
    blocker.reject_endpoint();
    assert_eq!(held.poll(at(t, 2300), false), Some(ArbitrationOutcome::Won));
    let a = delayed(&arb, t, "cocina", 160, 2400);
    let b = delayed(&arb, t, "living", 160, 2480);
    check(b, timer(t, 1800, 2560), Some("escritorio"));
    check(a, timer(t, 1800, 2640), Some("escritorio"));
    assert_eq!(held.poll(at(t, 2640), false), Some(lost_to("hall")));
    check(
        delayed(&arb, t, "hall", 2720, 2720),
        at(t, 3760).into(),
        None,
    );
}

// First event [0,1040]. Three microphones hear the repeat. The strongest
// trigger can be a frame earlier than the other two. Keeping the decisions
// fixed and setting all queue stamps equal to them makes the new veto
// redundant here, a control for the old decision-clock rule.
fn second_event(first_pcm: u64, other_pcm: u64) -> [ArbitrationOutcome; 3] {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    recorded(&arb, t, "living", 0, 1040);
    let rival =
        |room, pcm, level| arb.begin_with_lead(room, timer(t, pcm, 1600), 0.85, level, [0.; 2]);
    let b = rival("hall", first_pcm, 0.12);
    let c = rival("cocina", other_pcm, 0.06);
    let d = rival("escritorio", other_pcm, 0.03);
    speech(&b, 0.12);
    speech(&c, 0.06);
    speech(&d, 0.03);
    [
        resolve(b, timer(t, first_pcm + 1040, 2640)),
        resolve(c, timer(t, other_pcm + 1040, 2640)),
        resolve(d, timer(t, other_pcm + 1040, 2640)),
    ]
}

#[test]
fn a_frame_of_skew_can_suppress_a_repeat_even_for_two_mics_outside_the_window() {
    let second = [ArbitrationOutcome::Won, lost_to("hall"), lost_to("hall")];
    assert_eq!(second_event(1600, 1600), second);
    assert_eq!(second_event(1520, 1520), second);
    // Characterize the conservative trade-off. The strongest room yields
    // to the first event, then its sustained voice still vetoes the others.
    assert_eq!(
        second_event(1440, 1520),
        [lost_to("living"), lost_to("hall"), lost_to("hall")]
    );
}

// Same PCM and decision timestamps in both runs. At 1600 ms only the
// serialization of the late endpoint and the two fresh starts changes.
fn late_copy(close_first: bool) -> [ArbitrationOutcome; 2] {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    recorded(&arb, t, "living", 0, 1040);
    let copy = delayed(&arb, t, "hall", 0, 1520);
    speech(&copy, 0.12);
    let finish = || check(copy, timer(t, 1040, 1600), Some("living"));
    let start = || {
        [
            arb.begin("cocina", at(t, 1600), 0.85, 0.06),
            arb.begin("escritorio", at(t, 1600), 0.85, 0.03),
        ]
    };
    let [c, d] = if close_first {
        finish();
        start()
    } else {
        let pair = start();
        finish();
        pair
    };
    speech(&c, 0.06);
    speech(&d, 0.03);
    let end = at(t, 2640).into();
    [resolve(c, end), resolve(d, end)]
}

#[test]
fn an_already_vetoed_copy_can_still_change_a_later_election() {
    assert_eq!(
        late_copy(true),
        [ArbitrationOutcome::Won, lost_to("cocina")]
    );
    assert_eq!(late_copy(false), [lost_to("hall"), lost_to("hall")]);
}

#[test]
fn a_start_witness_survives_retirement_in_two_readers_but_not_a_new_reader() {
    let t = Instant::now();
    let arb = WakeArbiter::default();
    recorded(&arb, t, "living", 0, 1040);
    let a = delayed(&arb, t, "cocina", 0, 2000);
    let b = delayed(&arb, t, "hall", 0, 2080);
    check(a, timer(t, 1040, 16040), Some("living"));
    check(b, timer(t, 1040, 16041), Some("living"));
    // Deliberately exceed retention. This is a bound on arbiter state, not
    // evidence that a continuous 24-frame capture ring can hold 16 s of PCM.
    check(
        delayed(&arb, t, "escritorio", 0, 16042),
        timer(t, 1040, 16122),
        None,
    );
}

#[test]
fn an_end_only_overlap_is_lost_if_the_winner_retires_before_the_last_frame() {
    let t = Instant::now();
    for (read, expected) in [(17560, Some("living")), (17561, None)] {
        let arb = WakeArbiter::default();
        recorded(&arb, t, "living", 1520, 2560);
        let late = delayed(&arb, t, "cocina", 0, 3040);
        let copy = delayed(&arb, t, "hall", 1520, 3120);
        check(copy, timer(t, 2560, 3200), Some("living"));
        // Unlike the other room, this claim needs its final sample to
        // prove overlap. The claim itself is younger than 15 s at finish.
        let (result, pending, _) = late.finish_capture(1., timer(t, 1600, read), true);
        assert!(pending.is_none());
        assert_eq!(result, expected.map_or(ArbitrationOutcome::Won, lost_to));
    }
}
