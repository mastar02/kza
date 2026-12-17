use super::*;
use nexa_proto::v1::{
    PrivateChannelFloor, PrivatePeerVoice, PrivateRawPairs, PrivateSoftPairs, PrivateVoiceMatch,
    PrivateVoicePairs,
};

fn voice(assessed: u64, speech_like: u64) -> PrivatePeerVoice {
    PrivatePeerVoice {
        opportunities: assessed,
        assessed,
        speech_like,
    }
}

fn counts([known, quiet, sustained, peer_known, peer_quiet, both]: [u64; 6]) -> PrivateVoiceMatch {
    PrivateVoiceMatch {
        known,
        quiet,
        sustained,
        peer_known,
        peer_quiet,
        both,
    }
}

// Three soft windows, a gap, a mixed 12+13 window, then 75 low frames.
// Distinct (assessed, speech_like) totals in each band expose swapped links.
fn report() -> PrivateWakeCoverage {
    PrivateWakeCoverage {
        measured_frames: 750,
        starts: Some(Default::default()),
        channel_floor: Some(PrivateChannelFloor {
            paired_frames: 175,
            low_frames: 87,
            sustained: 1,
            runs: 1,
            raw_pairs: Some(PrivateRawPairs {
                live_zero: 87,
                ..Default::default()
            }),
            soft: Some(PrivateSoftPairs {
                frames: 88,
                ..Default::default()
            }),
            early_voice: Some(voice(2, 2)),
            peer_voice: Some(voice(1, 1)),
            soft_voice: Some(voice(3, 1)),
            mixed_voice: Some(voice(1, 0)),
            voice_pairs: Some(PrivateVoicePairs {
                early: Some(counts([2, 1, 1, 2, 1, 1])),
                sustained: Some(counts([1, 1, 0, 1, 1, 0])),
                soft: Some(counts([3, 1, 1, 1, 0, 0])),
                mixed: Some(counts([1, 0, 1, 0, 0, 0])),
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn pairs_mut(sample: &mut PrivateWakeCoverage) -> &mut PrivateVoicePairs {
    let floor = sample.channel_floor.as_mut().unwrap();
    floor.voice_pairs.as_mut().unwrap()
}

fn assert_older_views(sample: PrivateWakeCoverage) {
    let mut previous = sample;
    previous.channel_floor.as_mut().unwrap().voice_pairs = None;
    for mode in [
        "pc1", "pc2", "hf4", "hf5", "hf6", "hf9", "hf10", "hf12", "hf16",
    ] {
        let old = project_coverage(previous, mode).unwrap();
        assert_eq!(project_coverage(sample, mode), Some(old), "{mode}");
    }
}

#[test]
fn only_hf18_returns_complete_pairs_including_explicit_zeros_and_unknown_live() {
    let zeros = Some(PrivateVoicePairs {
        early: Some(Default::default()),
        sustained: Some(Default::default()),
        soft: Some(Default::default()),
        mixed: Some(Default::default()),
    });
    let mut empty = hf12_report();
    let f = empty.channel_floor.as_mut().unwrap();
    f.mixed_voice = Some(Default::default());
    f.voice_pairs = zeros;
    let mut unknown = report();
    unknown.channel_floor.as_mut().unwrap().voice_pairs = zeros;
    for sample in [empty, unknown, report()] {
        assert_eq!(
            project_coverage(sample, "hf18"),
            Some(PrivateWakeCoverage {
                starts: None,
                ..sample
            })
        );
        assert_older_views(sample);
        for mode in ["", "HF18", "hf18 ", "hf16,hf18"] {
            assert_eq!(project_coverage(sample, mode), None);
        }
    }
}

#[test]
fn missing_or_impossible_matches_veto_only_the_new_projection() {
    let mut absent = report();
    absent.channel_floor.as_mut().unwrap().voice_pairs = None;
    assert_eq!(project_coverage(absent, "hf18"), None);
    for i in 0..4 {
        for replacement in [None, Some(counts([u64::MAX, 0, 0, 0, 0, 0]))] {
            let mut sample = report();
            let p = pairs_mut(&mut sample);
            match i {
                0 => p.early = replacement,
                1 => p.sustained = replacement,
                2 => p.soft = replacement,
                _ => p.mixed = replacement,
            }
            assert_eq!(project_coverage(sample, "hf18"), None, "band {i}");
            assert_older_views(sample);
        }
    }

    // Each marginal fits on its own. These would require a negative cell
    // in the known remainder or in the unknown live windows, respectively.
    for impossible in [
        [3, 2, 1, 1, 0, 0],
        [3, 2, 1, 1, 1, 1],
        [3, 0, 0, 0, 0, 0],
        [2, 0, 0, 2, 0, 0],
    ] {
        let mut sample = report();
        pairs_mut(&mut sample).soft = Some(counts(impossible));
        assert_eq!(project_coverage(sample, "hf18"), None, "{impossible:?}");
        assert_older_views(sample);
    }
}

#[test]
fn hf18_retains_all_predecessor_checks() {
    for i in 0..10 {
        let mut sample = report();
        let f = sample.channel_floor.as_mut().unwrap();
        match i {
            0 => sample.measured_frames = 751,
            1 => sample.censored_primary = 1,
            2 => f.early_voice = None,
            3 => f.peer_voice = None,
            4 => f.soft_voice = None,
            5 => f.mixed_voice = None,
            6 => f.raw_pairs = None,
            7 => f.soft = None,
            8 => f.mixed_voice.as_mut().unwrap().opportunities = 0,
            _ => f.soft.as_mut().unwrap().frames -= 1,
        }
        for mode in ["hf16", "hf18"] {
            assert_eq!(project_coverage(sample, mode), None, "{mode} mutation {i}");
        }
    }
}

#[test]
fn two_assessments_match_the_oracle_for_all_16384_small_counter_tuples() {
    // One observed window per row. Columns are peer speech_like followed
    // by the six wire counters. Sum pairs of observations independently.
    let windows: [[u64; 7]; 8] = [
        [0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 1, 0, 0],
        [0, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 1, 1, 0],
        [0, 1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 1, 0, 1],
    ];
    let mut possible = BTreeSet::<[u64; 7]>::new();
    for a in windows {
        for b in windows {
            possible.insert(std::array::from_fn(|i| a[i] + b[i]));
        }
    }
    assert_eq!(possible.len(), 36);
    for bits in 0..(1_u64 << 14) {
        let row: [u64; 7] = std::array::from_fn(|i| (bits >> (2 * i)) & 3);
        let [positive, rest @ ..] = row;
        assert_eq!(
            valid_voice_match(&voice(2, positive), &counts(rest)),
            possible.contains(&row),
            "{row:?}"
        );
    }
}

#[test]
fn voice_residuals_cannot_wrap_at_the_wire_limit() {
    let m = u64::MAX;
    let v = voice(m, m);
    for row in [[m, m - 1, 1, m, m - 1, 1], [0; 6]] {
        assert!(valid_voice_match(&v, &counts(row)));
    }
    for row in [
        [m, m, 1, m, m, 1],
        [m, m - 1, 1, m, m - 1, 0],
        [m, 0, 0, 0, 0, 0],
    ] {
        assert!(!valid_voice_match(&v, &counts(row)));
    }
}
