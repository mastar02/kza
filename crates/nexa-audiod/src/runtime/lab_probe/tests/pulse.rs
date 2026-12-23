//! HX879. Pulse and observation times count consumed frames. VAD indices
//! and the start of a half-open PCM interval are zero-based.
use super::*;

mod stages;

// Same contiguous signal in both arms, even on frames without a VAD vote.
// Nonzero floor, no post-trigger speech, all samples on the S16 grid.
fn level(i: u64) -> f32 {
    let units = if (30..48).contains(&i) { 1024 + i } else { 8 };
    units as f32 / 32768.0
}

type Snapshot = (Stage, Option<(u64, Recording)>, AmbientStamp);

fn drive(count: u64, tick: u64, votes: &[u64], signal: impl Fn(u64) -> f32) -> Snapshot {
    let (probe, out, base) = simulate_until(count, |i, t| {
        t.probe = Some(if i + 1 == tick { 0.90 } else { 0.0 });
        t.level = Some(signal(i));
        t.voice = votes.contains(&i);
    });
    (probe.0, out, base)
}

fn run(count: u64, tick: u64, votes: &[u64]) -> Snapshot {
    drive(count, tick, votes, level)
}

fn check_clip(rec: &Recording, base: AmbientStamp, start: u64, end: u64) {
    let (first, last) = rec.sample_span.unwrap();
    assert_eq!(first.at, base.at + Duration::from_millis(start * 80));
    assert_eq!(first.unix_ms, base.unix_ms + start * 80);
    assert_eq!(first.source_bound_ms, base.unix_ms + start * 80);
    assert_eq!(last.index, end);
    assert_eq!(
        last.bound.at - first.at,
        Duration::from_millis((end - start - 1) * 80)
    );
    assert_eq!(rec.samples.len(), (end - start) as usize * FRAME_SAMPLES);
    let (blocks, partial) = rec.samples.as_chunks::<FRAME_SAMPLES>();
    assert!(partial.is_empty());
    for (i, block) in (start..end).zip(blocks) {
        assert!(block.iter().all(|&s| s == level(i)), "PCM at {i}");
    }
    assert!(!rec.leading_speech_cut);
    assert_eq!(rec.score, 0.90);
}

fn check_submitted(snapshot: Snapshot, start: u64, end: u64) {
    let (Stage::Submitted(_), Some((at, rec)), base) = snapshot else {
        panic!("expected one submission after the quiet tail");
    };
    assert_eq!(at + 1, end + 24);
    check_clip(&rec, base, start, end);
    assert_eq!(rec.endpoint.unwrap().voice_ms, 0);
}

#[test]
fn three_pulse_times_share_the_opening_but_one_preroll_vote_changes_the_close() {
    let two: &[u64] = &[30, 31, 33, 47];
    let three: &[u64] = &[30, 31, 33, 34, 47];
    for (tick, delay) in [(43, 6), (44, 5), (45, 4)] {
        for votes in [two, three] {
            let (Stage::Looking(timer), None, _) = run(tick, tick, votes) else {
                panic!("pulse at {tick} did not arm");
            };
            assert_eq!(timer.pending, Some((delay, 0.90)));
            assert!(matches!(run(48, tick, votes), (Stage::Looking(_), None, _)));
            let (Stage::Listening(clip), None, base) = run(49, tick, votes) else {
                panic!("no opening at 49 for pulse {tick}");
            };
            check_clip(&clip.1, base, 24, 49);
        }

        // Only 33 and 47 voted in [33,48). Feed the exact next frame to
        // the endpoint extracted after 80 frames to check NoSpeech. Probe
        // itself exposes only Stopped on the separate replay through 81.
        let (Stage::Listening(mut clip), None, _) = run(80, tick, two) else {
            panic!("expected 31 quiet frames following the opening");
        };
        assert_eq!(
            clip.0
                .observe(level(80), Some(0.01), Duration::from_millis(80)),
            EndpointDecision::NoSpeech
        );
        assert!(matches!(run(81, tick, two), (Stage::Stopped, None, _)));
        assert!(matches!(run(110, tick, two), (Stage::Stopped, None, _)));

        // With vote 34 the endpoint dispatches on preroll alone. The 24
        // frames of tail evidence are observed but excluded from the PCM.
        assert!(matches!(
            run(63, tick, three),
            (Stage::Listening(_), None, _)
        ));
        assert!(matches!(
            run(64, tick, three),
            (Stage::Closing(24, ..), None, _)
        ));
        assert!(matches!(
            run(87, tick, three),
            (Stage::Closing(1, ..), None, _)
        ));
        check_submitted(run(110, tick, three), 24, 64);
    }
}

#[test]
fn four_frames_before_first_vote_are_inclusive_but_three_stop_at_expiry() {
    // Diagnostic outside the three scheduled arms. Keep three recent votes
    // and a strong pair even when the first vote is removed.
    let votes = &[30, 31, 36, 37, 47];
    for tick in [48, 49] {
        let (Stage::Looking(timer), None, _) = run(tick + 2, tick, votes) else {
            panic!("expected pending pulse {tick} one frame before expiry");
        };
        assert_eq!(timer.pending, Some((1, 0.90)));
    }
    check_submitted(run(110, 48, votes), 26, 66);
    assert!(matches!(run(52, 49, votes), (Stage::Stopped, None, _)));
    assert!(matches!(run(110, 49, votes), (Stage::Stopped, None, _)));
    // Removing only vote 30 restores the fourth clean frame.
    check_submitted(run(110, 49, &votes[1..]), 27, 67);
}

#[test]
fn tail_votes_need_level_and_cannot_extend_or_reopen_the_closed_clip() {
    // Keep VAD fixed. S16 levels 65 and 66 straddle the 0.002 RMS gate.
    // Tail [64,88) follows the very same fast close in all four runs.
    let votes = &[30, 31, 33, 34, 47, 64, 65, 86, 87, 88];
    for (raised, veto) in [
        (&[64, 65][..], true), // consecutive at the start
        (&[64, 86], false),    // two isolated frames
        (&[87], true),         // uncertain final frame
        (&[88], false),        // outside the tail
    ] {
        let replay = |count| {
            drive(count, 44, votes, |i| {
                if i < 64 {
                    level(i)
                } else if raised.contains(&i) {
                    66.0 / 32768.0
                } else {
                    65.0 / 32768.0
                }
            })
        };
        let (Stage::Closing(1, _, rec), None, base) = replay(87) else {
            panic!("tail must wait for its last frame");
        };
        check_clip(&rec, base, 24, 64);
        if veto {
            assert!(matches!(replay(88), (Stage::Stopped, None, _)));
            assert!(matches!(replay(110), (Stage::Stopped, None, _)));
        } else {
            check_submitted(replay(110), 24, 64);
        }
    }
}
