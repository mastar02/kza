//! AR24. The primary detections, RMS and VAD are scripted. Exercise real
//! post-wake endpoints, floor and arbiter, stopping at selection. No playback,
//! retries, services or claim about the physical origin of an utterance.
use super::*;
use crate::dsp::NoiseFloorTracker;

const A: usize = 0; // complete, first standby poll
const B: usize = 1; // stronger, reaches cap or loses its source
const C: usize = 2; // queued copy of the shared phrase
const D: usize = 3; // optional still weaker copy
const ROOMS: [&str; 4] = ["hall", "escritorio", "living", "cocina"];
const LOW: (f32, f32) = (0.010, 0.9);

#[derive(Clone, Copy, Debug, PartialEq)]
enum ExitAt63 {
    Cap,
    Gap,
}

#[derive(Debug, PartialEq, Eq)]
enum Choice {
    None,
    Recovered,
    Ordinary(SourceEvidence),
}

// After quiet lead frames C and D detect at #48. The idle step in C
// changes only the bound on certainty, with the same p20 and voice.
fn queued(arb: &WakeArbiter, room: usize, time: FrameTime, rms: f32, raised: bool) -> Mic {
    let mut tracker = NoiseFloorTracker::default();
    let last = if raised {
        2. * BACKGROUND.0
    } else {
        BACKGROUND.0
    };
    for frame in 0..125 {
        tracker.observe(if frame < 93 { BACKGROUND.0 } else { last });
    }
    let (floor, scale) = tracker.floor_and_source_scale();
    assert_eq!(floor, BACKGROUND.0);
    assert_eq!(scale, if raised { 0.5 } else { 1. });
    let endpoint = PostWakeEndpoint::new(floor);
    let claim = arb.begin_with_floor(ROOMS[room], time, 0.8, rms, [0.; 2], scale);
    claim.observe_frame_at(rms, 0.9, endpoint.level_threshold(), Some(time));
    let mut levels = vec![last; 15];
    levels.push(rms);
    Mic {
        endpoint,
        claim,
        levels,
    }
}

fn hold(arb: &WakeArbiter, stamp: impl Fn(u64, u64) -> FrameTime, held: f32) -> (PendingWake, Mic) {
    let mut b = Mic::open(arb, ROOMS[B], stamp(0, 1), LOW);
    let mut a = Mic::open(arb, ROOMS[A], stamp(0, 2), LOW);
    for n in 1..=62 {
        let shared = (48..=54).contains(&n);
        b.step(
            stamp(n, n * 80 + 1),
            if shared { STRONG } else { LOW },
            Listening,
        );
        a.step(
            stamp(n, n * 80 + 2),
            if shared {
                (held, 0.9)
            } else if n > 54 {
                BACKGROUND
            } else {
                LOW
            },
            if n == 62 { Complete } else { Listening },
        );
    }
    let (outcome, pending, source) = a.finish(stamp(62, 62 * 80 + 2));
    assert_eq!(outcome, yielded_to(ROOMS[B]));
    assert_eq!(source, SourceEvidence::default());
    let pending = pending.expect("A must have a complete recording held behind B");
    (pending, b)
}

// A and B have ongoing low speech from #0. All microphones directly
// observe seven common voiced frames #48..54. A settles at #62 while B
// still hears low speech. C/D drain a 15-frame queue (<24 frames, <2 s).
// Only the order at #63 and the final processing lag of C/D vary.
fn run(
    order: &[usize],
    reverse_close: bool,
    exit: ExitAt63,
    held: f32,
    copy: f32,
    raised: bool,
) -> Choice {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let stamp = |frame, ms| FrameTime::new(at(ms), at(frame * 80)).in_epoch(7);
    let (pending, b) = hold(&arb, stamp, held);
    let mut b = Some(b);
    let mut poll = None;
    let mut active = Vec::new();
    for (i, &room) in order.iter().enumerate() {
        let ms = 63 * 80 + 3 + i as u64;
        match room {
            A => poll = pending.poll(at(ms), false),
            B => {
                let mut blocker = b.take().expect("one exit");
                if exit == ExitAt63::Cap {
                    blocker.step(stamp(63, ms), LOW, IncompleteAtMax);
                    blocker.claim.reject_endpoint();
                } // A transport gap instead drops the live claim without releasing A.
            }
            C | D => {
                let rms = if room == C { copy } else { LOW.0 };
                let mic = queued(&arb, room, stamp(48, ms), rms, room == C && raised);
                active.push((room, ms, rms, mic));
            }
            _ => unreachable!(),
        }
    }
    assert!(b.is_none());
    // Six ms per queued frame. The final decision always follows A's
    // possible second poll. The arrival stamps remain on the common grid.
    for n in 49..62 {
        for (_, start, level, mic) in &mut active {
            mic.step(
                stamp(n, *start + 6 * (n - 48)),
                if n <= 54 { (*level, 0.9) } else { BACKGROUND },
                Listening,
            );
        }
    }
    // If A polled before B exited, the next poll sees the replacement.
    let poll = poll.or_else(|| pending.poll(at(64 * 80 + 6), false));
    let mut choice = match poll {
        Some(ArbitrationOutcome::Won) => {
            assert_eq!(exit, ExitAt63::Cap);
            Choice::Recovered
        }
        Some(ArbitrationOutcome::Yielded { .. }) => Choice::None,
        other => panic!("unresolved A: {other:?}"),
    };
    drop(pending);
    if reverse_close {
        active.reverse();
    }
    let mut later = None;
    for (i, (room, _, _, mut mic)) in active.into_iter().enumerate() {
        let end = stamp(62, 64 * 80 + 8 + i as u64);
        mic.step(end, BACKGROUND, Complete);
        let (out, reserve, source) = mic.finish(end);
        if let Some(reserve) = reserve {
            assert!(later.replace(reserve).is_none());
        }
        match out {
            ArbitrationOutcome::Won => {
                assert_eq!(room, C, "weaker D cannot outrank C");
                assert_eq!(choice, Choice::None, "duplicate selection");
                choice = Choice::Ordinary(source);
            }
            ArbitrationOutcome::Yielded { .. } => assert_eq!(source, SourceEvidence::default()),
            ArbitrationOutcome::Expired => panic!("live endpoint expired"),
        }
    }
    if let Some(later) = later {
        assert!(matches!(
            later.poll(at(64 * 80 + 14), false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
    }
    choice
}

fn orders(mut check: impl FnMut(&[usize], bool)) {
    for order in completion_orders() {
        if order[3] == D {
            check(&order[..3], false);
        }
        for reverse in [false, true] {
            check(&order, reverse);
        }
    }
}

#[test]
fn clear_late_leader_keeps_the_audio_and_only_a_stale_floor_costs_certainty() {
    let mut recovered = 0;
    let mut ordinary = 0;
    orders(|order, reverse| {
        if order[0] != B {
            return;
        }
        for raised in [false, true] {
            let choice = run(order, reverse, ExitAt63::Cap, 0.09, 0.20, raised);
            if order[1] == A {
                assert_eq!(choice, Choice::Recovered);
                recovered += 1;
            } else {
                assert_eq!(
                    choice,
                    Choice::Ordinary(SourceEvidence {
                        alone: false,
                        ambiguous: raised
                    })
                );
                ordinary += 1;
            }
        }
    });
    assert_eq!((recovered, ordinary), (10, 18));
}

#[test]
fn a_gap_cannot_release_a_reserve_already_replaced_by_a_queued_voice() {
    let mut covered = 0;
    orders(|order, reverse| {
        let first = order.iter().find(|&&id| id != A);
        if first != Some(&B) {
            let choice = run(order, reverse, ExitAt63::Gap, 0.09, 0.06, false);
            assert!(matches!(
                choice,
                Choice::None
                    | Choice::Ordinary(SourceEvidence {
                        alone: false,
                        ambiguous: true
                    })
            ));
            covered += 1;
        }
    });
    assert_eq!(covered, 35);
}

// Same event and common audio in every permutation. A late entrant can
// supersede A and keep its own recording. Neither a completed A nor a
// missing B can be evidence *for* the late entrant's localization.
fn unearned(exit: ExitAt63, held: f32, copy: f32, raised: bool) -> usize {
    // Per scene: no selection, recovered, ambiguous, clear peer, alone.
    let mut counts = [[0_usize; 5]; 2];
    orders(|order, reverse| {
        let kind = match run(order, reverse, exit, held, copy, raised) {
            Choice::None => 0,
            Choice::Recovered => 1,
            Choice::Ordinary(s) if s.alone => 4,
            Choice::Ordinary(s) if s.ambiguous => 2,
            Choice::Ordinary(_) => 3,
        };
        // Keep the order witness: a poll before B leaves is still pending.
        // A claim opened before B leaves sees the live blocker.
        if kind >= 3 {
            assert_eq!(order.iter().find(|&&id| id != A), Some(&B));
        }
        if kind == 1 {
            assert_eq!(&order[..2], &[B, A]);
        }
        counts[order.len() - 3][kind] += 1;
    });
    let [three, four] = counts;
    assert_eq!(three.iter().sum::<usize>(), 6);
    assert_eq!(four.iter().sum::<usize>(), 48);
    println!("AR24 {exit:?} raised={raised} three={three:?} four={four:?}");
    three[3] + three[4] + four[3] + four[4]
}

#[test]
fn lost_blocker_cannot_make_a_queued_copy_clearer_than_the_completed_standby() {
    // Even ignoring B, A's full seven voiced frames are stronger than C
    // (0.09 vs 0.06), or prevent a clear lead after C's floor step
    // (0.09 vs 0.20 * 0.5). Loss must not release the standby either.
    let stable = unearned(ExitAt63::Gap, 0.09, 0.06, false);
    let raised = unearned(ExitAt63::Gap, 0.09, 0.20, true);
    assert_eq!([stable, raised], [0, 0]);
}

#[test]
fn rejected_blocker_still_prevents_a_clear_origin_for_the_same_voiced_frames() {
    // A alone (0.02) would allow C's clear lead in both cases. B heard
    // the same frames at 0.12 and explicitly rejected at IncompleteAtMax.
    // Its incomplete recording cannot win, but C's 0.06 (or 0.20 * 0.5)
    // is insufficient for a local attribution. No transitive overlap.
    let stable = unearned(ExitAt63::Cap, 0.02, 0.06, false);
    let raised = unearned(ExitAt63::Cap, 0.02, 0.20, true);
    assert_eq!([stable, raised], [0, 0]);
}

#[test]
fn a_late_trigger_needs_no_processing_backlog_to_share_the_standby_voice() {
    // C detects at #63 itself. The ordinary 15-frame prefix contains
    // #48..54 and then eight quiet frames. Only the latest three voice
    // marks establish overlap, with no voice immediately before W0.
    for exit in [ExitAt63::Cap, ExitAt63::Gap] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let at = |n, delay| t + Duration::from_millis(n * 80 + delay);
        let (pending, mut b) = hold(
            &arb,
            |n, ms| FrameTime::new(at(0, ms), at(n, 0)).in_epoch(7),
            0.09,
        );
        let stamp = |n: u64, ms| FrameTime::new(at(n, ms), at(n, 0)).in_epoch(7);
        if exit == ExitAt63::Cap {
            b.step(stamp(63, 1), LOW, IncompleteAtMax);
            b.claim.reject_endpoint();
        } else {
            drop(b);
        }
        let w0 = stamp(63, 2);
        let endpoint = PostWakeEndpoint::with_preroll_speech(BACKGROUND.0, true);
        let opening = w0.with_preroll(Some((at(52, 0), at(54, 0))));
        let claim = arb.begin_with_lead(ROOMS[C], opening, 0.8, BACKGROUND.0, [0.; 2]);
        claim.observe_frame_at(
            BACKGROUND.0,
            BACKGROUND.1,
            endpoint.level_threshold(),
            Some(w0),
        );
        let mut levels = vec![MEDIUM.0; 7];
        levels.resize(16, BACKGROUND.0);
        let mut c = Mic {
            endpoint,
            claim,
            levels,
        };
        assert!(matches!(
            pending.poll(at(63, 3), false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
        for n in 64..=78 {
            c.step(
                stamp(n, 2),
                BACKGROUND,
                if n == 78 { Complete } else { Listening },
            );
        }
        let (out, reserve, source) = c.finish(stamp(78, 2));
        assert!(reserve.is_none());
        assert_ne!(out, ArbitrationOutcome::Expired);
        if exit == ExitAt63::Cap {
            assert_eq!(out, ArbitrationOutcome::Won);
        }
        if out == ArbitrationOutcome::Won {
            assert_eq!(
                source,
                SourceEvidence {
                    alone: false,
                    ambiguous: true
                },
                "{exit:?}"
            );
        }
    }
}
