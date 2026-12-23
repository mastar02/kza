//! HX879. Pulse and observation times count consumed frames. VAD indices
//! and the start of a half-open PCM interval are zero-based.
use super::*;

// Same contiguous signal in both arms, even on frames without a VAD vote.
// Nonzero floor, no post-trigger speech, all samples on the S16 grid.
fn level(i: u64) -> f32 {
    let units = if (30..48).contains(&i) { 1024 + i } else { 8 };
    units as f32 / 32768.0
}

fn run(count: u64, tick: u64, votes: &[u64]) -> (Stage, Option<(u64, Recording)>) {
    let (probe, out) = simulate_until(count, |i, t| {
        t.probe = Some(if i + 1 == tick { 0.90 } else { 0.0 });
        t.level = Some(level(i));
        t.voice = votes.contains(&i);
    });
    (probe.0, out)
}

fn check_clip(rec: &Recording, start: u64, end: u64) {
    let (first, last) = rec.sample_span.unwrap();
    assert_eq!(last.index, end);
    assert_eq!(
        last.bound.at - first.at,
        Duration::from_millis((end - start - 1) * 80)
    );
    assert_eq!(rec.samples.len(), (end - start) as usize * FRAME_SAMPLES);
    for (i, block) in (start..end).zip(rec.samples.chunks_exact(FRAME_SAMPLES)) {
        assert!(block.iter().all(|&s| s == level(i)), "PCM at {i}");
    }
    assert!(!rec.leading_speech_cut);
    assert_eq!(rec.score, 0.90);
}

#[test]
fn three_pulse_times_share_the_opening_but_one_preroll_vote_changes_the_close() {
    let two: &[u64] = &[30, 31, 33, 47];
    let three: &[u64] = &[30, 31, 33, 34, 47];
    for (tick, delay) in [(43, 6), (44, 5), (45, 4)] {
        for votes in [two, three] {
            let (Stage::Looking(timer), None) = run(tick, tick, votes) else {
                panic!("pulse at {tick} did not arm");
            };
            assert_eq!(timer.pending, Some((delay, 0.90)));
            assert!(matches!(run(48, tick, votes), (Stage::Looking(_), None)));
            let (Stage::Listening(clip), None) = run(49, tick, votes) else {
                panic!("no opening at 49 for pulse {tick}");
            };
            check_clip(&clip.1, 24, 49);
        }

        // Only 33 and 47 voted in [33,48). Inspect the actual endpoint
        // one frame before Probe discards it, then replay through the stop.
        let (Stage::Listening(mut clip), None) = run(80, tick, two) else {
            panic!("expected 31 quiet frames following the opening");
        };
        assert_eq!(
            clip.0
                .observe(level(80), Some(0.01), Duration::from_millis(80)),
            EndpointDecision::NoSpeech
        );
        assert!(matches!(run(81, tick, two), (Stage::Stopped, None)));
        assert!(matches!(run(110, tick, two), (Stage::Stopped, None)));

        // With vote 34 the endpoint dispatches on preroll alone. The 24
        // frames of tail evidence are observed but excluded from the PCM.
        assert!(matches!(run(63, tick, three), (Stage::Listening(_), None)));
        assert!(matches!(
            run(64, tick, three),
            (Stage::Closing(24, ..), None)
        ));
        assert!(matches!(
            run(87, tick, three),
            (Stage::Closing(1, ..), None)
        ));
        let (Stage::Submitted(_), Some((at, rec))) = run(110, tick, three) else {
            panic!("no submission for pulse {tick}");
        };
        assert_eq!(at + 1, 88);
        check_clip(&rec, 24, 64);
        assert_eq!(rec.endpoint.unwrap().voice_ms, 0);
    }
}

#[test]
fn four_frames_before_first_vote_are_inclusive_but_three_stop_at_expiry() {
    // Diagnostic outside the three scheduled arms. Keep three recent votes
    // and a strong pair even when the first vote is removed.
    let votes = &[30, 31, 36, 37, 47];
    let (_, Some((at, rec))) = run(110, 48, votes) else {
        panic!("four clean frames should suffice");
    };
    assert_eq!(at + 1, 90);
    check_clip(&rec, 26, 66);

    assert!(matches!(run(51, 49, votes), (Stage::Looking(_), None)));
    assert!(matches!(run(52, 49, votes), (Stage::Stopped, None)));
    let (_, Some((at, rec))) = run(110, 49, &votes[1..]) else {
        panic!("removing only vote 30 should restore the fourth clean frame");
    };
    assert_eq!(at + 1, 91);
    check_clip(&rec, 27, 67);
}
