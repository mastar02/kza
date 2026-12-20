//! HF81-P, synthetic upper bound only. The generator knows a common PCM
//! origin. Two live queue stamps do not give that guarantee. No decision
//! here can deliver, re-rank or authorize a recording.
use super::*;

struct Track {
    trigger: usize,
    // Only strong voiced frames in the retained recording are eligible.
    levels: [Option<f32>; END],
}

fn tracks(scene: Scene, rooms: usize) -> Vec<Track> {
    // The common stationary floor in the fixture is 64 S16 units.
    let threshold = crate::endpoint::PostWakeEndpoint::new(64. / 32768.).level_threshold();
    (0..rooms)
        .map(|role| Track {
            trigger: scene.trigger(role),
            levels: std::array::from_fn(|i| {
                if i < scene.first(role) || scene.prefix == Prefix::PriorClause {
                    return None;
                }
                let frame = scene.frame(role, i);
                let rms = frame_rms(&frame);
                (Voice.speech_probability(&frame).unwrap() >= 0.5 && rms >= threshold)
                    .then_some(rms / threshold)
            }),
        })
        .collect()
}

// Require all seven aligned frames to be present and strongly voiced.
// Independently compare the minima of the three frames immediately before
// and the three strictly after the latest W0. Never reuse W0 itself.
fn aligned(input: &[Track], shift: [isize; 3]) -> Option<usize> {
    assert!((2..=3).contains(&input.len()));
    let center = input.iter().zip(shift).try_fold(0usize, |latest, (t, d)| {
        Some(latest.max(t.trigger.checked_add_signed(-d)?))
    })?;
    let mut evidence = vec![];
    for (track, d) in input.iter().zip(shift) {
        let i = center.checked_add_signed(d)?;
        let span = track.levels.get(i.checked_sub(3)?..=i.checked_add(3)?)?;
        let minimum = |part: &[Option<f32>]| {
            part.iter()
                .try_fold(f32::INFINITY, |m, v| Some(m.min((*v)?)))
        };
        span[3]?;
        evidence.push([minimum(&span[..3])?, minimum(&span[4..])?]);
    }
    (0..input.len()).find(|&winner| {
        (0..input.len()).filter(|&j| j != winner).all(|j| {
            (0..2).all(|side| Group::clear_lead(evidence[winner][side], evidence[j][side]))
        })
    })
}

// Hypothetical lower and upper bounds on the same numbered sample in
// each room, in ms on a common monotonic clock. Round relative offsets
// outwards and include the full Cartesian product. This can abstain on
// combinations that would not be feasible together. It cannot establish
// any such bound from the queue's arrival stamps alone.
fn bounded(input: &[Track], clocks: &[Option<[i32; 2]>]) -> Option<usize> {
    if clocks.len() != input.len() {
        return None;
    }
    let [lo, hi] = clocks[0]?;
    if lo > hi {
        return None;
    }
    let shifts = |i: usize| {
        let [left, right] = clocks[i]?;
        if left > right {
            return None;
        }
        let start = lo.checked_sub(right)?.div_euclid(80);
        let end = left.checked_sub(hi)?.div_euclid(80).checked_neg()?;
        if start < -(END as i32) || end > END as i32 {
            return None;
        }
        Some(start as isize..=end as isize)
    };
    let mut winner = None;
    for b in shifts(1)? {
        let third = if input.len() == 3 { shifts(2)? } else { 0..=0 };
        for c in third {
            let selected = aligned(input, [0, b, c])?;
            if winner.is_some_and(|prior| prior != selected) {
                return None;
            }
            winner = Some(selected);
        }
    }
    winner
}

#[test]
fn simultaneous_evidence_can_distinguish_the_voice_but_is_phase_sensitive() {
    let delayed = Scene {
        wakes: [40, 37],
        ..CONTROL
    };
    // Five false-clear acoustic cases from the original matrix. Count
    // room counts and microphone positions, not repeated endpoint orders.
    let mut exact = 0;
    let mut stable = [0usize; 4];
    // Sensitivity only. 241/401 ms use the arithmetic of the 160/320 ms
    // ALSA buffer examples plus 80 ms and rounding, not hardware bounds.
    let margins = [0, 80, 241, 401];
    for scene in [
        delayed,
        Scene {
            prefix: Prefix::Extended,
            ..delayed
        },
        Scene {
            wakes: [41, 37],
            ..delayed
        },
        Scene {
            wakes: [43, 37],
            ..delayed
        },
        Scene {
            tail: 704,
            ..delayed
        },
    ] {
        for n in 2..=3 {
            let mut input = tracks(scene, n);
            for near in 0..2 {
                assert_eq!(aligned(&input, [0; 3]), Some(near));
                exact += 1;
                for (k, ms) in margins.iter().enumerate() {
                    let result = bounded(&input, &[Some([-ms, 0]); 3][..n]);
                    assert!(result.is_none_or(|i| i == near));
                    let retained = match *ms {
                        0 => true,
                        80 => scene.wakes[0] != 41,
                        // With a pair, if 37 becomes the later trigger,
                        // its adjacent triples both include a quiet syllable
                        // (34 or 40). A third mic can move that anchor.
                        _ => n == 2 && scene.wakes[0] == 40,
                    };
                    assert_eq!(result, retained.then_some(near), "{scene:?} n={n} ms={ms}");
                    stable[k] += usize::from(result.is_some());
                }
                input.swap(0, 1);
            }
        }
    }
    eprintln!("HF81-P paired exact={exact} margins_ms={margins:?} robust={stable:?}");
    assert_eq!((exact, stable), (20, [20, 16, 6, 6]));
}

#[test]
fn a_cut_missing_frame_equal_copy_or_change_of_leader_prevents_agreement() {
    let scene = Scene {
        wakes: [40, 37],
        ..CONTROL
    };
    for n in 2..=3 {
        for wakes in [[40, 37], [37, 40]] {
            let equal = Scene {
                wakes,
                near_gain: 1,
                ..CONTROL
            };
            assert_eq!(aligned(&tracks(equal, n), [0; 3]), None);
        }
        for prefix in [Prefix::Separate, Prefix::PriorClause] {
            let interrupted = Scene { prefix, ..scene };
            assert_eq!(aligned(&tracks(interrupted, n), [0; 3]), None);
        }
        let mut input = tracks(scene, n);
        for i in 37..=43 {
            let saved = input[n - 1].levels[i].take();
            assert_eq!(aligned(&input, [0; 3]), None);
            input[n - 1].levels[i] = saved;
        }
        // Another speaker dominates after the shared peak.
        let [a, b, ..] = &mut input[..] else {
            unreachable!()
        };
        a.levels[41..].swap_with_slice(&mut b.levels[41..]);
        assert_eq!(aligned(&input, [0; 3]), None);
    }
}

#[test]
fn equal_arrival_times_do_not_prove_equal_sample_times() {
    let changed = Scene {
        wakes: [41, 37],
        ..CONTROL
    };
    let input = tracks(changed, 2);
    // Both can reach the queue together, either aligned or with frame 0
    // of the first microphone captured 80 ms before its peer's frame 0.
    let now = Some([0, 0]);
    let earlier = Some([-80, -80]);
    assert_eq!(bounded(&input, &[now, now]), Some(0));
    assert_eq!(bounded(&input, &[earlier, now]), None);
    assert_eq!(bounded(&input, &[Some([-80, 0]), now]), None);
    // A sustained contrast can survive broad bounds if enough jointly
    // voiced frames exist on both sides. Unknown bounds cannot qualify.
    let plateau = Scene {
        wakes: [40, 37],
        prefix: Prefix::Extended,
        tail: 2048,
        ..CONTROL
    };
    let long = tracks(plateau, 2);
    assert_eq!(bounded(&long, &[Some([-401, 0]); 2]), Some(0));
    assert_eq!(bounded(&long, &[now, None]), None);
    assert_eq!(bounded(&long, &[Some([1, 0]), now]), None);
    assert_eq!(bounded(&long, &[now, Some([i32::MIN, i32::MAX])]), None);
}
