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

// Fix room zero as clock origin, then enumerate a full frame of uncertainty
// independently on each other microphone. These are sensitivity cases,
// not estimates of the clock error in any installed device.
fn robust(input: &[Track]) -> Option<usize> {
    let reference = aligned(input, [0; 3])?;
    let n = isize::from(input.len() == 3);
    for b in -1..=1 {
        for c in -n..=n {
            if aligned(input, [0, b, c]) != Some(reference) {
                return None;
            }
        }
    }
    Some(reference)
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
    let mut stable = 0;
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
                let result = robust(&input);
                assert_eq!(result, (scene.wakes[0] != 41).then_some(near));
                stable += usize::from(result.is_some());
                input.swap(0, 1);
            }
        }
    }
    eprintln!("HF81-P paired exact={exact} robust={stable}");
    assert_eq!((exact, stable), (20, 16));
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
