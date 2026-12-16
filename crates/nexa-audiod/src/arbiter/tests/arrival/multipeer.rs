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
// arrived at 2560 ms and was processed at 2639 ms. At 2640 ms a fresh
// wake with no voiced prefix starts in escritorio. Only the order of the
// hall rejection and that wake under the arbiter mutex changes.
fn silent_bridge(reject_first: bool, fourth_room: bool) -> ArbitrationOutcome {
    use crate::endpoint::{EndpointDecision, PostWakeEndpoint};
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let tick = Duration::from_millis(80);
    let measured = |pcm, read| FrameTime::captured(at(t, read), Some(at(t, pcm)), at(t, read));
    let begin = |room, ms, peak, vad| {
        let time = measured(ms, ms);
        let claim = arb.begin_with_lead(room, time, 0.76, peak, [0.; 2]);
        let endpoint = PostWakeEndpoint::new(0.005);
        claim.observe_frame_at(peak, vad, endpoint.level_threshold(), Some(time));
        (claim, endpoint, ms)
    };
    let frame =
        |(claim, endpoint, ms): &mut (WakeClaim, PostWakeEndpoint, u64), level, expected| {
            *ms += 80;
            let read = if *ms == 2560 && expected == EndpointDecision::NoSpeech {
                2639
            } else {
                *ms
            };
            let time = measured(*ms, read);
            let (rms, vad) = if level > 0. {
                (level, 0.94)
            } else {
                (0.001, 0.02)
            };
            claim.observe_frame_at(rms, vad, endpoint.level_threshold(), Some(time));
            assert_eq!(endpoint.observe(rms, Some(vad), tick), expected);
            time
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
        let end = frame(&mut hall, 0., EndpointDecision::NoSpeech);
        assert!(hall.1.telemetry().peak_vad < 0.2);
        hall.0.reject_silence_at(Some(end));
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
    bridge.0.reject_silence_at(Some(timer(t, 3840, 3840)));
    if let Some(peer) = &mut peer {
        frame(peer, 0., EndpointDecision::Listening);
    }
    let end = frame(&mut leader, 0., EndpointDecision::Complete);
    let (outcome, hold, source) = leader.0.finish_capture(0.06, end, true);
    assert!(hold.is_none());
    if outcome == ArbitrationOutcome::Won {
        assert!(!source.alone && source.ambiguous);
        if let Some(mut peer) = peer {
            let end = frame(&mut peer, 0., EndpointDecision::Complete);
            assert_eq!(resolve(peer.0, end), lost_to("escritorio"));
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
    let missing = |ms| FrameTime::captured(at(t, ms), None, at(t, ms));
    let old_at = |n: u64| {
        let mut ms = n * 80;
        if n >= 16 && matches!(case, "gap" | "after gap") {
            ms += 400;
        }
        match (n, case) {
            (0, "old start missing") | (16, "mid missing") | (32, "last missing") => missing(ms),
            (0, "old start omitted") => t.into(),
            (0, "old backlog") => timer(t, 0, 80),
            (1, "old backlog") => timer(t, 80, 120),
            (16, "mid rewind") => timer(t, ms - 160, ms),
            (16, "batched arrivals") => timer(t, ms - 80, ms),
            // Arrival advances from 1200 to 1280 while the decision
            // regresses from 1320 to 1280. Both frames are valid alone.
            (15, "decision rewind") => timer(t, ms, ms + 120),
            (32, "late decision") => timer(t, ms, 2880),
            (32, "equal decision") => timer(t, ms, 2640),
            (32, "inverted") => FrameTime::new(at(t, ms), at(t, ms + 1)),
            _ => timer(t, ms, ms),
        }
    };
    let trigger = match case {
        "first arrival mismatch" | "first decision mismatch" => timer(t, 0, 8),
        _ => old_at(0),
    };
    let hall = arb.begin_with_lead("hall", trigger, 0.76, 0.16, [0.; 2]);
    let bridge = arb.begin_with_lead("living", timer(t, 1280, 1280), 0.76, 0.008, [0.; 2]);
    for n in 0..=32 {
        let ms = 1280 + n * 80;
        bridge.observe_frame_at(
            if n == 0 { 0.008 } else { 0.001 },
            0.02,
            0.01,
            Some(timer(t, ms, ms)),
        );
    }
    if case != "unmeasured" {
        for n in 0..=32 {
            let stamp = Some(match (n, case) {
                (0, "first arrival mismatch") => timer(t, 1, 8),
                (0, "first decision mismatch") => timer(t, 0, 9),
                _ => old_at(n),
            });
            match (n, case) {
                (16, "muted") => hall.observe_frame_at(0., 0., 0.01, stamp),
                (16, "missing vad") => hall.observe_rms(0.001),
                (16, "invalid vad") => hall.observe_frame_at(0.001, f32::NAN, 0.01, stamp),
                (16, "uncertain") => hall.observe_frame_at(0.001, 0.2, 0.01, stamp),
                (16, "time omitted") => hall.observe_frame(0.001, 0.02, 0.01),
                (0, _) => hall.observe_frame_at(0.16, 0.02, 0.01, stamp),
                _ => hall.observe_frame_at(0.001, 0.02, 0.01, stamp),
            }
        }
    }
    match case {
        "ordinary rejection" => hall.reject_endpoint(),
        "no terminal" => hall.reject_silence(),
        "retirement arrival mismatch" => hall.reject_silence_at(Some(timer(t, 2559, 2560))),
        "retirement decision mismatch" => hall.reject_silence_at(Some(timer(t, 2560, 2561))),
        "retirement fallback" => hall.reject_silence_at(Some(missing(2560))),
        _ => hall.reject_silence_at(Some(old_at(32))),
    }
    let start = if case == "after gap" { 3040 } else { 2640 };
    let new = match case {
        "gap" | "late decision" => timer(t, 2640, 3040),
        "queued" => timer(t, 2480, 2640),
        "shared edge" => timer(t, 2560, 2640),
        "prefix" => timer(t, 2640, 2640).with_preroll(Some((at(t, 2320), at(t, 2560)))),
        "new start missing" => missing(2640),
        "new start omitted" => at(t, 2640).into(),
        "new inverted" => FrameTime::new(at(t, 2640), at(t, 2641)),
        _ => timer(t, start, start),
    };
    let lead = if case == "lead" { [1., 1.] } else { [0.; 2] };
    let leader = arb.begin_with_lead("escritorio", new, 0.85, 0.08, lead);
    for n in 0..=16 {
        let ms = start + n * 80;
        let time = match (n, case) {
            (0, _) => new,
            (8, "new mid missing") | (16, "new last missing") => missing(ms),
            (_, "gap" | "late decision") => timer(t, ms, ms.max(3040 + 40 * n)),
            _ => timer(t, ms, ms),
        };
        let (rms, vad) = if case != "no voice" && n <= 8 {
            (0.08, 0.94)
        } else {
            (0.001, 0.02)
        };
        leader.observe_frame_at(rms, vad, 0.01, Some(time));
    }
    if case == "equal rival" || case == "strong rival" {
        bridge.observe_rms(if case == "equal rival" { 0.08 } else { 0.12 });
        bridge.reject_endpoint();
    } else {
        bridge.reject_silence_at(Some(timer(t, 3840, 3840)));
    }
    leader
}

#[test]
fn only_a_fresh_measured_leader_can_outlive_a_certified_silent_peak() {
    for case in [
        "fresh",
        "after gap",
        "gap",
        "late decision",
        "equal decision",
        "old start missing",
        "old start omitted",
        "batched arrivals",
        "mid missing",
        "last missing",
        "mid rewind",
        "decision rewind",
        "first arrival mismatch",
        "first decision mismatch",
        "inverted",
        "time omitted",
        "no terminal",
        "retirement arrival mismatch",
        "retirement decision mismatch",
        "retirement fallback",
        "new start missing",
        "new start omitted",
        "new inverted",
        "new mid missing",
        "new last missing",
        "new end omitted",
        "new end arrival mismatch",
        "new end decision mismatch",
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
        let offset = if case == "after gap" { 400 } else { 0 };
        let end = match case {
            "new end omitted" => at(t, 3920).into(),
            "new end arrival mismatch" => timer(t, 3919, 3920),
            "new end decision mismatch" => timer(t, 3920, 3921),
            _ => timer(t, 3920 + offset, 3920 + offset),
        };
        let (result, hold, source) = leader.finish_capture(0.06, end, true);
        assert!(hold.is_none());
        if matches!(case, "fresh" | "after gap") {
            assert_eq!(result, ArbitrationOutcome::Won, "{case}");
            assert!(source.ambiguous && !source.alone);
            let late = delayed(&arb, t, "cocina", 2640 + offset, 4000 + offset);
            check(
                late,
                timer(t, 3920 + offset, 4320 + offset),
                Some("escritorio"),
            );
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
    for n in 0..=16 {
        let (rms, vad) = if n <= 8 { (0.10, 0.94) } else { (0.001, 0.02) };
        queued.observe_frame_at(rms, vad, 0.01, Some(timer(t, 2480 + n * 80, 3920 + n * 20)));
    }
    assert_eq!(resolve(queued, timer(t, 3760, 4240)), lost_to("hall"));
}

#[test]
fn a_second_measured_voice_still_needs_a_clear_lead_in_both_orders() {
    for close_first in [false, true] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let leader = bridge_case(&arb, t, "fresh");
        let peer = arb.begin_with_lead("cocina", timer(t, 2640, 3840), 0.81, 0.07, [0.; 2]);
        for n in 0..=16 {
            let (rms, vad) = if n <= 8 { (0.07, 0.94) } else { (0.001, 0.02) };
            peer.observe_frame_at(rms, vad, 0.01, Some(timer(t, 2640 + n * 80, 3840 + n * 5)));
        }
        let end = timer(t, 3920, 3920);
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

#[test]
fn a_fallback_clock_can_still_veto_duplicates_and_select_an_uncontested_capture() {
    for prior in [false, true] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        if prior {
            recorded(&arb, t, "living", 0, 1040);
        }
        let fallback = FrameTime::captured(at(t, 2000), None, at(t, 960));
        let next = arb.begin_with_lead("hall", fallback, 0.83, 0.09, [0.; 2]);
        check(next, timer(t, 2080, 3040), prior.then_some("living"));
    }
}

#[test]
fn a_measured_late_reader_cannot_copy_a_fallback_winner() {
    // No close starts. The only shared interval is the PCM ending
    // 80 ms after the second trigger. Use an explicit fallback at
    // both ends of the first capture, never a measured timestamp.
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let first = FrameTime::captured(at(t, 80), None, t);
    let last = FrameTime::captured(at(t, 1120), None, at(t, 1040));
    check(
        arb.begin_with_lead("hall", first, 0.9, 0.08, [0.; 2]),
        last,
        None,
    );
    check(
        delayed(&arb, t, "living", 960, 2000),
        timer(t, 2080, 3120),
        Some("hall"),
    );
}

mod retired;
