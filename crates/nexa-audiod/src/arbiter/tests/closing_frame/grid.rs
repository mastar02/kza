//! VT5-T. Default primary arbitration, measured arrivals and fixed 80 ms
//! frames. All claims start together with equal wake scores. Decisions on W13
//! are serialized at +3, +4 and +5 ms, never by sleeping or ageing a claim.
//! The pending pair can remove certainty, not buy a rank, a vote or a reserve.
//! This measures endpoint selection only, not delivery or physical location.
use super::*;
use std::f32::consts::SQRT_2;

type Frame = (f32, f32);
const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];
const UNCERTAIN: SourceEvidence = SourceEvidence {
    alone: false,
    ambiguous: true,
};

// Every ordered subset, and every assignment of the short/long roles to
// admission slots. Inactive slots have one canonical order. 24 + 144 + 288.
fn placements(mut check: impl FnMut(&[&str], usize, usize)) {
    let mut counts = [0; 3];
    for order in completion_orders() {
        let names = order.map(|i| ROOMS[i]);
        for n in 2..=4 {
            if !order[n..].is_sorted() {
                continue;
            }
            for short in 0..n {
                for long in 0..n {
                    if short != long {
                        check(&names[..n], short, long);
                        counts[n - 2] += 1;
                    }
                }
            }
        }
    }
    assert_eq!(counts, [24, 144, 288]);
}

fn at(start: Instant, frame: u64, lag: u64) -> FrameTime {
    let arrival = start + Duration::from_millis(80 * frame);
    FrameTime::captured(arrival + Duration::from_millis(lag), Some(arrival), arrival)
}

fn leader() -> Frame {
    let threshold = PostWakeEndpoint::new(NOISE_FLOOR_DEFAULT).level_threshold();
    (8. * SQRT_2 * threshold, 0.90)
}

struct Closing {
    start: Instant,
    short: Mic,
    long: Mic,
    others: Vec<Mic>,
}

fn prepare(
    rooms: &[&str],
    short: usize,
    long: usize,
    base: Frame,
    pair: [Frame; 2],
    peer: Frame,
) -> Closing {
    let arb = WakeArbiter::default();
    let start = Instant::now();
    let short_level = leader();
    let mut mics = Vec::with_capacity(rooms.len());
    for (i, room) in rooms.iter().enumerate() {
        let level = if i == short {
            short_level
        } else if i == long {
            base
        } else {
            peer
        };
        mics.push(Mic::open(&arb, room, at(start, 0, 3), level));
    }
    let short = short - usize::from(long < short);
    let mut long = mics.remove(long);
    let mut short = mics.remove(short);
    for n in 1..=12 {
        let stamp = at(start, n, 3);
        let level = match n {
            11 => pair[0],
            12 => pair[1],
            _ => base,
        };
        long.step(stamp, level, Listening);
        short.step(
            stamp,
            if n <= 5 { short_level } else { BACKGROUND },
            Listening,
        );
        for mic in &mut mics {
            mic.step(stamp, if n <= 5 { peer } else { BACKGROUND }, Listening);
        }
    }
    Closing {
        start,
        short,
        long,
        others: mics,
    }
}

fn close(
    mut mic: Mic,
    end: FrameTime,
) -> (ArbitrationOutcome, Option<PendingWake>, SourceEvidence) {
    mic.step(end, BACKGROUND, Complete);
    mic.finish(end)
}

fn yielded(others: Vec<Mic>, end: FrameTime, to: &str) {
    for peer in others {
        let (outcome, standby, source) = close(peer, end);
        assert_eq!(outcome, yielded_to(to));
        assert!(standby.is_none());
        assert_eq!(source, SourceEvidence::default());
    }
}

// Any late surge in the long room is confined to W11 and W12.
// W13 is weak: even after processing it, no third high frame exists.
fn resolve(
    scene: Closing,
    winner: &str,
    long_wins: bool,
    two: bool,
    early: bool,
) -> SourceEvidence {
    let Closing {
        start,
        short,
        mut long,
        mut others,
    } = scene;
    if early {
        yielded(std::mem::take(&mut others), at(start, 13, 3), winner);
    }
    let (first, hold, first_source) = close(short, at(start, 13, 4));
    assert_eq!(hold.is_some(), two && long_wins);
    yielded(others, at(start, 13, 5), winner);
    long.step(at(start, 13, 5), WEAK, Listening);
    for n in 14..21 {
        let stamp = at(start, n, 3);
        long.step(stamp, BACKGROUND, Listening);
        if let Some(pending) = &hold {
            assert_eq!(pending.poll(stamp.decided, false), None);
        }
    }
    let (last, other_hold, last_source) = close(long, at(start, 21, 3));
    assert!(other_hold.is_none());
    if let Some(pending) = hold {
        assert_eq!(
            pending.poll(at(start, 21, 4).decided, false),
            Some(yielded_to(winner))
        );
    }
    if long_wins {
        assert_eq!(first, yielded_to(winner));
        assert_eq!(first_source, SourceEvidence::default());
        assert_eq!(last, ArbitrationOutcome::Won);
        last_source
    } else {
        assert_eq!(first, ArbitrationOutcome::Won);
        assert_eq!(last, yielded_to(winner));
        assert_eq!(last_source, SourceEvidence::default());
        first_source
    }
}

#[test]
fn pair_margin_and_vad_change_only_certainty() {
    // Probe adjacent representable RMS values on the actual level scale.
    // Equality at sqrt(2) is sufficient. The smaller of both frames matters.
    let t = PostWakeEndpoint::new(NOISE_FLOOR_DEFAULT).level_threshold();
    let edge = 8. * t;
    let lead = leader().0 / t;
    assert!(SQRT_2 * (edge.next_down() / t) < lead);
    assert_eq!(SQRT_2 * (edge / t), lead);
    assert!(SQRT_2 * (edge.next_up() / t) > lead);
    let above = (edge.next_up(), 0.5);
    let low_vad = (STRONG.0, 0.5_f32.next_down());
    let low_level = (t.next_down(), 0.9);
    let mut clear = 0;
    let mut ambiguous = 0;
    let mut false_clear = 0;
    let mut false_ambiguous = 0;
    placements(|rooms, short, long| {
        for (pair, early, expected) in [
            ([(edge.next_down(), 0.5), STRONG], false, CLEAR),
            ([STRONG, (edge, 0.5)], true, CLEAR),
            ([low_vad, STRONG], false, CLEAR),
            ([STRONG, low_vad], true, CLEAR),
            ([low_level, STRONG], false, CLEAR),
            ([STRONG, low_level], true, CLEAR),
            ([above, STRONG], false, UNCERTAIN),
            ([STRONG, above], true, UNCERTAIN),
            ([STRONG; 2], false, UNCERTAIN),
            ([STRONG; 2], true, UNCERTAIN),
        ] {
            let scene = prepare(rooms, short, long, WEAK, pair, WEAK);
            let source = resolve(scene, rooms[short], false, rooms.len() == 2, early);
            assert!(!source.alone);
            if expected == CLEAR {
                clear += 1;
                false_ambiguous += usize::from(source.ambiguous);
            } else {
                ambiguous += 1;
                false_clear += usize::from(!source.ambiguous);
            }
        }
    });
    println!(
        "VT5 clear={clear} ambiguous={ambiguous} false_clear={false_clear} false_ambiguous={false_ambiguous}"
    );
    assert_eq!((clear, ambiguous), (2736, 1824));
    assert_eq!((false_clear, false_ambiguous), (0, 0));
}

#[test]
fn equal_triples_keep_admission_order_and_two_room_standby() {
    let mut ties = 0;
    let mut reserved = 0;
    placements(|rooms, short, long| {
        // Same established voice and wake. A louder unfinished pair in
        // the long room cannot overtake the first claim or resolve a tie.
        let scene = prepare(rooms, short, long, leader(), [STRONG; 2], WEAK);
        let winner = rooms[short.min(long)];
        assert_eq!(
            resolve(scene, winner, long < short, rooms.len() == 2, true),
            UNCERTAIN
        );
        ties += 1;
        reserved += usize::from(rooms.len() == 2 && long < short);
    });
    println!("VT5 ties={ties} reserved={reserved}");
    assert_eq!((ties, reserved), (456, 12));
}

#[test]
fn earlier_close_margin_remains_ambiguous_even_after_a_peer_yields() {
    let mut retained = 0;
    placements(|rooms, short, long| {
        // A sustained runner-up inside the margin, without a tie. With
        // three or four rooms this evidence belongs only to prior yields.
        // The open rival has no pending pair that could explain the veto.
        let runner = (0.036, 0.90);
        let two = rooms.len() == 2;
        let base = if two { runner } else { WEAK };
        let scene = prepare(rooms, short, long, base, [WEAK; 2], runner);
        assert_eq!(resolve(scene, rooms[short], false, two, true), UNCERTAIN);
        retained += 1;
    });
    println!("VT5 retained={retained}");
    assert_eq!(retained, 456);
}

#[test]
fn loud_unvoiced_pair_keeps_peak_veto_and_recovery_only_in_two_rooms() {
    let mut vetoes = 0;
    let mut recovered = 0;
    placements(|rooms, short, long| {
        // Unlike the low-VAD transient in the first test, this peer has
        // no measured speech at all. It must still block the quieter peak.
        let noise = (STRONG.0, 0.02);
        let blocker = rooms[long];
        let Closing {
            start,
            short: first,
            mut long,
            others,
        } = prepare(rooms, short, long, BACKGROUND, [noise; 2], WEAK);
        yielded(others, at(start, 13, 3), rooms[short]);
        let (outcome, hold, source) = close(first, at(start, 13, 4));
        assert_eq!(outcome, yielded_to(blocker));
        assert_eq!(source, SourceEvidence::default());
        assert_eq!(hold.is_some(), rooms.len() == 2);
        vetoes += 1;
        long.step(at(start, 13, 5), BACKGROUND, Listening);
        for n in 14..32 {
            let stamp = at(start, n, 5);
            long.step(stamp, BACKGROUND, Listening);
            if let Some(pending) = &hold {
                assert_eq!(pending.poll(stamp.decided, false), None);
            }
        }
        let end = at(start, 32, 5);
        long.step(end, BACKGROUND, EndpointDecision::NoSpeech);
        long.claim.reject_silence_at(Some(end));
        if let Some(pending) = hold {
            assert_eq!(
                pending.poll(at(start, 32, 6).decided, false),
                Some(ArbitrationOutcome::Won)
            );
            recovered += 1;
        }
    });
    println!("VT5 vetoes={vetoes} recovered={recovered}");
    assert_eq!((vetoes, recovered), (456, 24));
}
