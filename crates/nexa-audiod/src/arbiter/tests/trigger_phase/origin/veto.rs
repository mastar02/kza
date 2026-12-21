//! AR165-A. Synthetic arbitration only. A lost prefix is a veto on the
//! selected recording, independently of other reasons to doubt its source.
use super::super::ROOMS;
use crate::arbiter::{ArbitrationOutcome, FrameTime, PendingWake, WakeArbiter, WakeClaim};
use std::time::{Duration, Instant};

const EPOCH: u64 = 7;
const HIGH: f32 = 0.08;
const LOW: f32 = 0.02;

fn at(t: Instant, ms: u64) -> Instant {
    t + Duration::from_millis(ms)
}

fn stamp(t: Instant, ms: u64) -> FrameTime {
    FrameTime::new(at(t, ms), at(t, ms)).in_epoch(EPOCH)
}

fn begin(arb: &WakeArbiter, room: usize, time: FrameTime, level: f32) -> WakeClaim {
    arb.begin_with_lead(ROOMS[room], time, 0.9, level, [0.; 2])
}

fn voices(t: Instant, strong: &WakeClaim, weak: &WakeClaim, weak_vad: f32) {
    for ms in [0, 80, 160] {
        strong.observe_frame_at(HIGH, 0.9, 0.01, Some(stamp(t, ms)));
        weak.observe_frame_at(LOW, weak_vad, 0.01, Some(stamp(t, ms)));
    }
}

fn winner(strong: WakeClaim, end: FrameTime, expected_cut: bool) -> bool {
    let (outcome, pending, source, rival_cut) = strong.finish_recording(HIGH, end, true);
    assert_eq!(outcome, ArbitrationOutcome::Won);
    assert!(pending.is_none());
    assert_eq!(rival_cut, expected_cut);
    if expected_cut {
        assert!(source.ambiguous && !source.alone);
    }
    source.ambiguous
}

fn yield_to(weak: WakeClaim, room: usize, end: FrameTime, standby: bool) -> Option<PendingWake> {
    let (outcome, pending, _, _) = weak.finish_recording(LOW, end, standby);
    assert_eq!(
        outcome,
        ArbitrationOutcome::Yielded {
            winner_room: ROOMS[room].into(),
        }
    );
    pending
}

#[derive(Clone, Copy, PartialEq)]
enum Exit {
    Live,
    Yield,
    Incomplete,
    Silence,
    Aborted,
}

#[test]
fn a_direct_cut_survives_both_registration_orders_and_each_departure() {
    use Exit::*;
    let t = Instant::now();
    for weak_first in [false, true] {
        for cut in [false, true] {
            for exit in [Live, Yield, Incomplete, Silence, Aborted] {
                let arb = WakeArbiter::default();
                let high = || begin(&arb, 0, stamp(t, 0), HIGH);
                let low = || begin(&arb, 1, stamp(t, 0).with_prefix_cut(cut), LOW);
                let (strong, weak) = if weak_first {
                    let weak = low();
                    (high(), weak)
                } else {
                    (high(), low())
                };
                voices(t, &strong, &weak, if exit == Silence { 0. } else { 0.9 });
                match exit {
                    Live => {}
                    Yield => assert!(yield_to(weak, 0, stamp(t, 960), false).is_none()),
                    Incomplete => weak.reject_endpoint(),
                    Silence => weak.reject_silence_at(Some(stamp(t, 160))),
                    Aborted => drop(weak),
                }
                // Withdrawal also removes a localization witness, even
                // when there was no cut. Check the fourth bit separately.
                let ambiguous = winner(strong, stamp(t, 1040), cut);
                assert_eq!(ambiguous, cut || !matches!(exit, Live | Yield));
            }
        }
    }
}

#[test]
fn an_endpoint_only_cut_vetoes_standby_and_reaches_the_remaining_winner() {
    let t = Instant::now();
    let arb = WakeArbiter::default();
    let strong = begin(&arb, 0, stamp(t, 0), HIGH);
    let weak = begin(&arb, 1, stamp(t, 0), LOW);
    voices(t, &strong, &weak, 0.9);
    assert!(yield_to(weak, 0, stamp(t, 960).with_prefix_cut(true), true).is_none());
    assert!(winner(strong, stamp(t, 1040), true));
}

#[test]
fn only_an_uncut_pair_can_reserve_a_losing_recording() {
    let t = Instant::now();
    for rejected_first in [false, true] {
        for (own, rival) in [(false, false), (true, false), (false, true)] {
            let arb = WakeArbiter::default();
            let strong = begin(&arb, 0, stamp(t, 0).with_prefix_cut(rival), HIGH);
            let weak = begin(&arb, 1, stamp(t, 0).with_prefix_cut(own), LOW);
            voices(t, &strong, &weak, 0.9);
            let mut blocker = Some(strong);
            if rejected_first {
                blocker.take().unwrap().reject_endpoint();
            }
            let pending = yield_to(weak, 0, stamp(t, 960), true);
            assert_eq!(pending.is_some(), !own && !rival);
            assert_eq!(
                arb.state.lock().unwrap().reserve.is_some(),
                pending.is_some()
            );
            if let Some(active) = blocker {
                if let Some(hold) = &pending {
                    assert_eq!(hold.poll(at(t, 1040), false), None);
                }
                active.reject_endpoint();
            }
            if let Some(hold) = pending {
                assert_eq!(hold.poll(at(t, 1120), false), Some(ArbitrationOutcome::Won));
            }
        }
    }
}

#[test]
fn veto_uses_the_capture_clock_room_epoch_and_only_the_actual_voiced_prefix() {
    let t = Instant::now();
    // Both claims begin at 2200 ms on the decision clock. The arrival
    // clock alone establishes contact between eligible rivals.
    for (room, epoch, trigger, last, prefix, cut) in [
        (1, EPOCH, 1500, 240, None, true),
        (1, EPOCH, 1501, 240, None, false),
        (1, EPOCH + 1, 1500, 240, None, false),
        (0, EPOCH, 1500, 240, None, false),
        (1, EPOCH, 2000, 1999, None, false),
        (1, EPOCH, 2000, 2000, None, true),
        (1, EPOCH, 2000, 800, Some((800, 880)), true),
        (1, EPOCH, 2000, 799, Some((800, 880)), false),
    ] {
        for exit in [Exit::Live, Exit::Incomplete, Exit::Yield] {
            // Two claims from the same room never rank against each other.
            if room == 0 && exit == Exit::Yield {
                continue;
            }
            let arb = WakeArbiter::default();
            let start = FrameTime::new(at(t, 2200), t)
                .in_epoch(epoch)
                .with_prefix_cut(true);
            let weak = begin(&arb, room, start, LOW);
            let later = FrameTime::new(at(t, 2200), at(t, trigger))
                .in_epoch(EPOCH)
                .with_preroll(prefix.map(|(a, b)| (at(t, a), at(t, b))));
            let strong = begin(&arb, 0, later, HIGH);
            let last = FrameTime::new(at(t, 2400), at(t, last)).in_epoch(epoch);
            weak.observe_frame_at(LOW, 0., 0.01, Some(last));
            if exit == Exit::Incomplete {
                weak.reject_endpoint();
            } else if exit == Exit::Yield {
                assert!(yield_to(weak, 0, last, false).is_none());
            }
            winner(strong, stamp(t, 3200), cut);
        }
    }
}

#[test]
fn an_inherited_veto_does_not_relay_to_a_third_room() {
    let t = Instant::now();
    for direct in [false, true] {
        for exit in [Exit::Live, Exit::Incomplete, Exit::Yield] {
            let arb = WakeArbiter::default();
            let a = begin(&arb, 0, stamp(t, 0).with_prefix_cut(true), LOW);
            let b = begin(&arb, 1, stamp(t, 960).with_prefix_cut(direct), LOW);
            let c = begin(&arb, 2, stamp(t, 1920), HIGH);
            // A touches B, B touches C, but A never reaches C.
            drop(a);
            {
                let state = arb.state.lock().unwrap();
                let middle = state.claims.iter().find(|p| p.id == b.id).unwrap();
                assert!(middle.rival_cut);
                assert_eq!(middle.prefix_cut, direct);
                let last = state.claims.iter().find(|p| p.id == c.id).unwrap();
                assert!(!last.rival_cut);
            }
            if exit == Exit::Incomplete {
                b.reject_endpoint();
            } else if exit == Exit::Yield {
                assert!(yield_to(b, 2, stamp(t, 2000), false).is_none());
            }
            winner(c, stamp(t, 2880), direct);
        }
    }
}

#[test]
fn a_clean_departure_cannot_erase_another_rooms_direct_cut() {
    let t = Instant::now();
    for cut_first in [false, true] {
        for yield_first in [false, true] {
            let arb = WakeArbiter::default();
            let first = begin(&arb, 0, stamp(t, 0).with_prefix_cut(cut_first), LOW);
            let second = begin(&arb, 1, stamp(t, 0).with_prefix_cut(!cut_first), LOW);
            let strong = begin(&arb, 2, stamp(t, 0), HIGH);
            if yield_first {
                assert!(yield_to(first, 2, stamp(t, 960), false).is_none());
                second.reject_endpoint();
            } else {
                first.reject_endpoint();
                assert!(yield_to(second, 2, stamp(t, 960), false).is_none());
            }
            assert!(winner(strong, stamp(t, 1040), true));
        }
    }
}

/// A delayed reader can still reach a departed rival's *first* sample.
/// Only this reader's final span is allowed to close that gap.
#[test]
fn contact_can_become_visible_after_the_only_cut_peer_has_left() {
    let t = Instant::now();
    for prefix in [false, true] {
        let edge = if prefix { 1760 } else { 2000 };
        for last in [edge - 1, edge] {
            for withdrawn in [false, true] {
                let arb = WakeArbiter::default();
                let queued = FrameTime::new(at(t, 2200), t).in_epoch(EPOCH);
                let strong = begin(&arb, 0, queued, HIGH);
                let begin_at = stamp(t, 2000)
                    .with_prefix_cut(true)
                    .with_preroll(prefix.then_some((at(t, 1760), at(t, 1840))));
                let weak = begin(
                    &arb,
                    1,
                    FrameTime {
                        decided: at(t, 2210),
                        ..begin_at
                    },
                    LOW,
                );
                if withdrawn {
                    weak.reject_endpoint();
                } else {
                    assert!(yield_to(weak, 0, stamp(t, 2400), false).is_none());
                }
                winner(
                    strong,
                    FrameTime::new(at(t, 2700), at(t, last)).in_epoch(EPOCH),
                    last == edge,
                );
            }
        }
    }
}

#[test]
fn a_late_arrival_cannot_release_an_unsafe_reserved_clip() {
    let t = Instant::now();
    for last in [1999, 2000] {
        for marked in [false, true] {
            for silence in [false, true] {
                let arb = WakeArbiter::default();
                let queued = FrameTime::new(at(t, 2200), t)
                    .in_epoch(EPOCH)
                    .with_prefix_cut(marked);
                let strong = begin(&arb, 0, queued, HIGH);
                let weak = begin(
                    &arb,
                    1,
                    FrameTime::new(at(t, 2210), at(t, 2000)).in_epoch(EPOCH),
                    LOW,
                );
                let held = yield_to(weak, 0, stamp(t, 2400), true).expect("no contact yet");
                assert!(held.poll(at(t, 2410), false).is_none());
                let delayed = FrameTime::new(at(t, 2460), at(t, last)).in_epoch(EPOCH);
                strong.observe_frame_at(LOW, 0., 0.01, Some(delayed));
                if silence {
                    strong.reject_silence_at(Some(delayed));
                } else {
                    strong.reject_endpoint();
                }
                let decision = held.poll(at(t, 2480), false);
                if marked && last == 2000 {
                    assert!(matches!(decision, Some(ArbitrationOutcome::Yielded { .. })));
                } else {
                    assert_eq!(decision, Some(ArbitrationOutcome::Won));
                }
                assert!(arb.state.lock().unwrap().reserve.is_none());
            }
        }
    }
}

mod supersede;
