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

// A loud trigger in hall is followed by 32 silent frames. Its last frame
// arrived at 2560 ms but took another tick to process. At 2640 ms a fresh
// wake with no voiced prefix starts in escritorio. Only the order of the
// hall rejection and that wake under the arbiter mutex changes.
fn silent_bridge(reject_first: bool, fourth_room: bool) -> ArbitrationOutcome {
    use crate::endpoint::{EndpointDecision, PostWakeEndpoint};
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let tick = Duration::from_millis(80);
    let begin = |room, ms, peak, vad| {
        let claim = arb.begin(room, at(t, ms), 0.76, peak);
        let endpoint = PostWakeEndpoint::new(0.005);
        claim.observe_frame(peak, vad, endpoint.level_threshold());
        (claim, endpoint)
    };
    let frame = |(claim, endpoint): &mut (WakeClaim, PostWakeEndpoint), level, expected| {
        let (rms, vad) = if level > 0. {
            (level, 0.94)
        } else {
            (0.001, 0.02)
        };
        claim.observe_frame(rms, vad, endpoint.level_threshold());
        assert_eq!(endpoint.observe(rms, Some(vad), tick), expected);
    };
    let mut hall = begin("hall", 0, 0.16, 0.02);
    for _ in 1..=16 {
        frame(&mut hall, 0., EndpointDecision::Listening);
    }
    let mut bridge = begin("living", 1280, 0.008, 0.02);
    for _ in 17..=31 {
        frame(&mut hall, 0., EndpointDecision::Listening);
        frame(&mut bridge, 0., EndpointDecision::Listening);
    }
    frame(&mut bridge, 0., EndpointDecision::Listening);
    let retire = || {
        frame(&mut hall, 0., EndpointDecision::NoSpeech);
        assert!(hall.1.telemetry().peak_vad < 0.2);
        hall.0.reject_silence();
    };
    let mut leader = if reject_first {
        retire();
        begin("escritorio", 2640, 0.08, 0.94)
    } else {
        let leader = begin("escritorio", 2640, 0.08, 0.94);
        retire();
        leader
    };
    frame(&mut bridge, 0., EndpointDecision::Listening);
    let mut peer = fourth_room.then(|| begin("cocina", 2720, 0.02, 0.94));
    for n in 1..=15 {
        if n < 15 {
            frame(&mut bridge, 0., EndpointDecision::Listening);
        } else {
            frame(&mut bridge, 0., EndpointDecision::NoSpeech);
        }
        frame(
            &mut leader,
            if n <= 8 { 0.08 } else { 0. },
            EndpointDecision::Listening,
        );
        if n > 1
            && let Some(peer) = &mut peer
        {
            frame(
                peer,
                if n <= 9 { 0.02 } else { 0. },
                EndpointDecision::Listening,
            );
        }
    }
    bridge.0.reject_silence(); // 3840 ms, before either decision.
    if let Some(peer) = &mut peer {
        frame(peer, 0., EndpointDecision::Listening);
    }
    frame(&mut leader, 0., EndpointDecision::Complete);
    let (outcome, hold, source) = leader.0.finish_capture(0.06, at(t, 3920), true);
    assert!(hold.is_none());
    if outcome == ArbitrationOutcome::Won {
        assert!(!source.alone && source.ambiguous);
        if let Some(mut peer) = peer {
            frame(&mut peer, 0., EndpointDecision::Complete);
            assert_eq!(resolve(peer.0, at(t, 4000).into()), lost_to("escritorio"));
        }
    }
    outcome
}

#[test]
fn a_retired_silent_peak_cannot_veto_a_disjoint_wake_through_a_live_peer() {
    let results = [false, true].map(|fourth_room| {
        [false, true].map(|reject_first| silent_bridge(reject_first, fourth_room))
    });
    assert!(
        results
            .iter()
            .flatten()
            .all(|outcome| *outcome == ArbitrationOutcome::Won),
        "three/four rooms, rejection last/first: {results:?}"
    );
}

// Repeat the same timing, perturbing just one witness at a time. These
// guards exercise the arbiter independently of the endpoint classifier.
fn bridge_case(arb: &WakeArbiter, t: Instant, case: &str) -> WakeClaim {
    let old = timer(t, 0, if case == "old backlog" { 80 } else { 0 });
    let hall = arb.begin_with_lead("hall", old, 0.76, 0.16, [0.; 2]);
    let bridge = arb.begin("living", at(t, 1280), 0.76, 0.008);
    if case != "unmeasured" {
        for n in 0..=32 {
            match (n, case) {
                (16, "muted") => hall.observe_frame(0., 0., 0.01),
                (16, "missing vad") => hall.observe_rms(0.001),
                (16, "invalid vad") => hall.observe_frame(0.001, f32::NAN, 0.01),
                (16, "uncertain") => hall.observe_frame(0.001, 0.2, 0.01),
                (0, _) => hall.observe_frame(0.16, 0.02, 0.01),
                _ => hall.observe_frame(0.001, 0.02, 0.01),
            }
        }
    }
    if case == "ordinary rejection" {
        hall.reject_endpoint();
    } else {
        hall.reject_silence();
    }
    let new = match case {
        "queued" => timer(t, 2480, 2640),
        "shared edge" => timer(t, 2560, 2640),
        "prefix" => timer(t, 2640, 2640).with_preroll(Some((at(t, 2320), at(t, 2560)))),
        _ => timer(t, 2640, 2640),
    };
    let lead = if case == "lead" { [1., 1.] } else { [0.; 2] };
    let leader = arb.begin_with_lead("escritorio", new, 0.85, 0.08, lead);
    if case != "no voice" {
        speech(&leader, 0.08);
    }
    if case == "equal rival" || case == "strong rival" {
        bridge.observe_rms(if case == "equal rival" { 0.08 } else { 0.12 });
        bridge.reject_endpoint();
    } else {
        bridge.reject_silence();
    }
    leader
}

#[test]
fn only_a_fresh_measured_leader_can_outlive_a_certified_silent_peak() {
    for case in [
        "fresh",
        "unmeasured",
        "muted",
        "missing vad",
        "invalid vad",
        "uncertain",
        "ordinary rejection",
        "old backlog",
        "queued",
        "shared edge",
        "prefix",
        "lead",
        "no voice",
        "equal rival",
        "strong rival",
    ] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let leader = bridge_case(&arb, t, case);
        let (result, hold, source) = leader.finish_capture(0.06, at(t, 3920), true);
        assert!(hold.is_none());
        if case == "fresh" {
            assert_eq!(result, ArbitrationOutcome::Won);
            assert!(source.ambiguous && !source.alone);
            let late = delayed(&arb, t, "cocina", 2640, 4000);
            check(late, timer(t, 3920, 4320), Some("escritorio"));
        } else {
            assert_eq!(result, lost_to("hall"), "{case}");
            assert_eq!(source, SourceEvidence::default());
        }
    }
}

#[test]
fn a_fresh_reader_cannot_remove_the_peak_for_a_queued_reader() {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let leader = bridge_case(&arb, t, "fresh");
    let queued = arb.begin_with_lead("cocina", timer(t, 2480, 3920), 0.87, 0.10, [0.; 2]);
    drop(leader);
    speech(&queued, 0.10);
    assert_eq!(resolve(queued, timer(t, 3760, 4240)), lost_to("hall"));
}

#[test]
fn a_second_measured_voice_still_needs_a_clear_lead_in_both_orders() {
    for close_first in [false, true] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let leader = bridge_case(&arb, t, "fresh");
        let peer = arb.begin_with_lead("cocina", timer(t, 2640, 3840), 0.81, 0.07, [0.; 2]);
        speech(&peer, 0.07);
        let end = timer(t, 3920, 4240);
        let mut pair = [(leader, "hall"), (peer, "escritorio")];
        if close_first {
            pair.reverse();
        }
        for (claim, room) in pair {
            assert_eq!(resolve(claim, end), lost_to(room));
        }
    }
}

#[test]
fn merging_silence_keeps_the_latest_tie_and_the_other_blockers_in_every_order() {
    let t = Instant::now();
    for sticky in [0.04, 0.12, 0.16] {
        let peaks = [
            (0.16, Some(at(t, 2560))),
            (0.16, Some(at(t, 2800))),
            (0.08, Some(at(t, 3120))),
            (sticky, None),
        ];
        for order in completion_orders() {
            for split in 0..=4 {
                let mut left = SilentVeto::default();
                let mut right = SilentVeto::default();
                for (n, i) in order.into_iter().enumerate() {
                    let target = if n < split { &mut left } else { &mut right };
                    target.record(peaks[i].0, peaks[i].1);
                }
                left.inherit(right);
                assert_eq!(left.strongest, Some((0.16, at(t, 2800))));
                assert_eq!(left.other, sticky.max(0.08));
            }
        }
    }
}
