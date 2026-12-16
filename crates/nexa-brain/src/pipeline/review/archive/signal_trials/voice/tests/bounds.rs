//! AC6. Compare the accepted summaries with all actual sequences, without
//! assuming what happens between the first and last positive frames.
use super::*;
use std::collections::HashSet;

fn measured([first, last, first_strong, last_strong]: [u32; 4]) -> TrialVoiceBounds {
    TrialVoiceBounds {
        first: Some(first),
        last: Some(last),
        first_strong: Some(first_strong),
        last_strong: Some(last_strong),
    }
}

#[test]
fn voice_bounds_accept_exactly_the_realizable_short_sequences() {
    for frames in 1..=6 {
        // One ternary digit per frame: quiet, voiced only, or strong.
        let mut truth = HashSet::new();
        for mut code in 0..3u32.pow(frames) {
            let (mut voiced, mut strong, mut run, mut longest) = (0, 0, 0, 0);
            let mut edges = [0; 4];
            for i in 1..=frames {
                let state = code % 3;
                code /= 3;
                if state != 0 {
                    if voiced == 0 {
                        edges[0] = i;
                    }
                    edges[1] = i;
                    voiced += 1;
                }
                if state == 2 {
                    if strong == 0 {
                        edges[2] = i;
                    }
                    edges[3] = i;
                    strong += 1;
                    run += 1;
                    longest = longest.max(run);
                } else {
                    run = 0;
                }
            }
            truth.insert(([voiced, strong, longest], edges));
        }
        let stats = levels(197, frames as usize * 1280);
        let mut v = trial();
        v.frames = Some(frames);
        for voiced in 0..=frames {
            v.voiced = Some(voiced);
            for strong in 0..=voiced {
                v.strong = Some(strong);
                for longest in 0..=strong {
                    v.longest = Some(longest);
                    let counters = [voiced, strong, longest];
                    for mut code in 0..(frames + 1).pow(4) {
                        let edges = std::array::from_fn(|_| {
                            let i = code % (frames + 1);
                            code /= frames + 1;
                            i
                        });
                        v.bounds = Some(measured(edges));
                        assert_eq!(
                            Activity::checked(&v, &stats).is_some_and(|a| a.bounds.is_some()),
                            truth.contains(&(counters, edges)),
                            "frames={frames} counters={counters:?} edges={edges:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn voice_bounds_invalid_or_absent_keep_ac4_counters_without_inventing_zeroes() {
    let stats = levels(197, 6 * 1280);
    let mut v = trial();
    let counters = json!({"frames":6,"voiced":5,"strong":4,"longest":2});
    assert_eq!(Activity::checked(&v, &stats).unwrap().card(true), counters);
    for i in 0..4 {
        for wrong in [None, Some(0), Some(7), Some(u32::MAX)] {
            let mut b = measured([1, 6, 2, 6]);
            *[
                &mut b.first,
                &mut b.last,
                &mut b.first_strong,
                &mut b.last_strong,
            ][i] = wrong;
            v.bounds = Some(b);
            assert_eq!(Activity::checked(&v, &stats).unwrap().card(true), counters);
        }
    }
    v.bounds = Some(measured([1, 6, 2, 6]));
    let a = Activity::checked(&v, &stats).unwrap();
    assert_eq!(a.card(false), counters);
    assert_eq!(json!(a), counters);
    assert_eq!(a.card(true)["bounds"]["first_strong"], 2);
    // Bounds cannot override a bad model recipe or inconsistent energy.
    assert!(Activity::checked(&v, &levels(196, 6 * 1280)).is_none());
    v.recipe.clear();
    assert!(Activity::checked(&v, &stats).is_none());
}

#[test]
fn voice_bounds_whole_frames_only_through_the_87th_and_true_empty_sets() {
    let stats = levels(197, 112_000);
    let mut v = TrialVoice {
        frames: Some(87),
        voiced: Some(87),
        strong: Some(87),
        longest: Some(87),
        bounds: Some(measured([1, 87, 1, 87])),
        ..trial()
    };
    assert_eq!(
        Activity::checked(&v, &stats).unwrap().card(true)["bounds"]["last_strong"],
        87
    );
    v.bounds = Some(measured([1, 88, 1, 87]));
    assert!(
        Activity::checked(&v, &stats)
            .unwrap()
            .card(true)
            .get("bounds")
            .is_none()
    );
    v.strong = Some(0);
    v.longest = Some(0);
    v.bounds = Some(measured([1, 87, 0, 0]));
    assert_eq!(
        Activity::checked(&v, &stats).unwrap().card(true)["bounds"]["first_strong"],
        0
    );
    v.voiced = Some(0);
    v.bounds = Some(measured([0; 4]));
    let quiet = Activity::checked(&v, &levels(0, 112_000)).unwrap();
    assert_eq!(
        quiet.card(true)["bounds"],
        json!({"first":0,"last":0,"first_strong":0,"last_strong":0})
    );
}
