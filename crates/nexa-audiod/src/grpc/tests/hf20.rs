use super::*;
use nexa_proto::v1::{
    PrivateChannelFloor, PrivatePeerVoice, PrivateRawPairs, PrivateResetCell, PrivateResetMatch,
    PrivateResetPairs, PrivateSoftPairs, PrivateVoiceMatch, PrivateVoicePairs,
};

fn cell([known, peer_known, active, both]: [u64; 4]) -> PrivateResetCell {
    PrivateResetCell {
        known,
        peer_known,
        active,
        both,
    }
}

fn rows([quiet, brief, sustained]: [[u64; 4]; 3]) -> PrivateResetMatch {
    PrivateResetMatch {
        quiet: Some(cell(quiet)),
        brief: Some(cell(brief)),
        sustained: Some(cell(sustained)),
    }
}

fn voice(assessed: u64, speech_like: u64) -> PrivatePeerVoice {
    PrivatePeerVoice {
        opportunities: assessed,
        assessed,
        speech_like,
    }
}

fn live([known, quiet, sustained, peer_known, peer_quiet, both]: [u64; 6]) -> PrivateVoiceMatch {
    PrivateVoiceMatch {
        known,
        quiet,
        sustained,
        peer_known,
        peer_quiet,
        both,
    }
}

// Three runs of 125 low frames, eight soft windows and a 12+13 mixed
// window. The ninth late peer assessment is positive with unknown live
// VAD, so it cannot be spent by *any* of the three late reset rows.
pub(super) fn report() -> PrivateWakeCoverage {
    PrivateWakeCoverage {
        measured_frames: 750,
        starts: Some(Default::default()),
        channel_floor: Some(PrivateChannelFloor {
            paired_frames: 600,
            low_frames: 387,
            sustained: 153,
            runs: 3,
            raw_pairs: Some(PrivateRawPairs {
                live_zero: 387,
                ..Default::default()
            }),
            soft: Some(PrivateSoftPairs {
                frames: 213,
                ..Default::default()
            }),
            early_voice: Some(voice(6, 3)),
            peer_voice: Some(voice(9, 5)),
            soft_voice: Some(voice(8, 4)),
            mixed_voice: Some(voice(1, 0)),
            voice_pairs: Some(PrivateVoicePairs {
                early: Some(live([6, 1, 3, 3, 1, 1])),
                sustained: Some(live([8, 3, 4, 4, 0, 3])),
                soft: Some(live([8, 2, 2, 4, 2, 1])),
                mixed: Some(live([1, 1, 0, 0, 0, 0])),
            }),
            reset_pairs: Some(PrivateResetPairs {
                early: Some(rows([[1, 1, 1, 1], [2, 1, 0, 0], [3, 1, 3, 1]])),
                sustained: Some(rows([[3, 0, 1, 0], [1, 1, 1, 1], [4, 3, 2, 1]])),
                soft: Some(rows([[2, 2, 1, 1], [4, 1, 2, 0], [2, 1, 1, 0]])),
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn resets(v: &mut PrivateWakeCoverage) -> &mut PrivateResetPairs {
    v.channel_floor
        .as_mut()
        .unwrap()
        .reset_pairs
        .as_mut()
        .unwrap()
}

fn older_views(v: PrivateWakeCoverage) {
    let mut previous = v;
    previous.channel_floor.as_mut().unwrap().reset_pairs = None;
    for mode in [
        "pc1", "pc2", "hf4", "hf5", "hf6", "hf9", "hf10", "hf12", "hf16", "hf18",
    ] {
        let old = project_coverage(previous, mode).unwrap();
        assert_eq!(project_coverage(v, mode), Some(old), "{mode}");
    }
}

#[test]
fn hf20_alone_projects_resets_including_explicit_empty_and_partial_rows() {
    let mut empty = report();
    let zero = Some(rows([[0; 4]; 3]));
    *resets(&mut empty) = PrivateResetPairs {
        early: zero,
        sustained: zero,
        soft: zero,
    };
    let mut no_opportunities = hf12_report();
    let f = no_opportunities.channel_floor.as_mut().unwrap();
    f.mixed_voice = Some(Default::default());
    f.voice_pairs = Some(PrivateVoicePairs {
        early: Some(Default::default()),
        sustained: Some(Default::default()),
        soft: Some(Default::default()),
        mixed: Some(Default::default()),
    });
    f.reset_pairs = empty.channel_floor.unwrap().reset_pairs;
    let mut partial = report();
    resets(&mut partial).soft.as_mut().unwrap().brief = Some(cell([2, 1, 1, 0]));
    for v in [report(), empty, partial, no_opportunities] {
        assert_eq!(
            project_coverage(v, "hf20"),
            Some(PrivateWakeCoverage { starts: None, ..v })
        );
        older_views(v);
        for mode in ["", "hf19", "HF20", "hf20 ", "hf18,hf20"] {
            assert_eq!(project_coverage(v, mode), None);
        }
    }
}

#[test]
fn missing_or_impossible_resets_never_break_the_previous_views() {
    fn group(v: &mut PrivateWakeCoverage, band: usize) -> &mut Option<PrivateResetMatch> {
        let r = resets(v);
        match band {
            0 => &mut r.early,
            1 => &mut r.sustained,
            _ => &mut r.soft,
        }
    }
    let mut absent = report();
    absent.channel_floor.as_mut().unwrap().reset_pairs = None;
    assert_eq!(project_coverage(absent, "hf20"), None);
    older_views(absent);
    for band in 0..3 {
        let mut missing = report();
        *group(&mut missing, band) = None;
        assert_eq!(project_coverage(missing, "hf20"), None);
        older_views(missing);
        for slot in 0..3 {
            for replacement in [None, Some(cell([0, 0, 0, 1]))] {
                let mut v = report();
                let m = group(&mut v, band).as_mut().unwrap();
                match slot {
                    0 => m.quiet = replacement,
                    1 => m.brief = replacement,
                    _ => m.sustained = replacement,
                }
                assert_eq!(project_coverage(v, "hf20"), None, "band {band} row {slot}");
                older_views(v);
            }
        }
    }
}

#[test]
fn hf20_cannot_borrow_from_another_row_band_or_unknown_live() {
    for scenario in 0..5 {
        let mut v = report();
        let r = resets(&mut v);
        match scenario {
            0 => std::mem::swap(&mut r.early, &mut r.soft),
            1 => std::mem::swap(&mut r.sustained, &mut r.soft),
            2 => {
                let m = r.soft.as_mut().unwrap();
                std::mem::swap(&mut m.quiet, &mut m.sustained);
            }
            // A measured peer negative is impossible in this all-positive row.
            3 => r.early.as_mut().unwrap().quiet = Some(cell([1, 0, 0, 0])),
            // Brief has just one positive. The unknown live positive is not brief.
            _ => r.sustained.as_mut().unwrap().brief = Some(cell([2, 2, 1, 1])),
        }
        assert_eq!(project_coverage(v, "hf20"), None, "mutation {scenario}");
        older_views(v);
    }
}

#[test]
fn full_predecessor_is_required_even_for_bands_without_resets() {
    for i in 0..10 {
        let mut v = report();
        let floor = v.channel_floor.as_mut().unwrap();
        let pairs = floor.voice_pairs.as_mut().unwrap();
        match i {
            0 => pairs.mixed = None,
            1 => pairs.mixed.as_mut().unwrap().peer_known = 1,
            2 => pairs.early.as_mut().unwrap().quiet = u64::MAX,
            3 => pairs.sustained.as_mut().unwrap().both = u64::MAX,
            4 => pairs.soft = None,
            5 => floor.voice_pairs = None,
            6 => floor.raw_pairs = None,
            7 => floor.mixed_voice = None,
            8 => v.measured_frames = 751,
            _ => v.channel_floor = None,
        }
        for mode in ["hf18", "hf20"] {
            assert_eq!(project_coverage(v, mode), None, "{mode} mutation {i}");
        }
    }
}

#[test]
fn all_three_window_partitions_match_an_independent_oracle() {
    // Each observation contributes [HF18 peer positive, known, peer_known,
    // active, both]. The first two outcomes have no reset assessment.
    let events: [[u64; 5]; 6] = [
        [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 1, 1, 1, 1],
    ];
    let mut possible = BTreeSet::<[u64; 5]>::new();
    for a in events {
        for b in events {
            for c in events {
                possible.insert(std::array::from_fn(|i| a[i] + b[i] + c[i]));
            }
        }
    }
    assert_eq!(possible.len(), 56);
    for bits in 0..1024_u64 {
        let row: [u64; 5] = std::array::from_fn(|i| (bits >> (2 * i)) & 3);
        let [positive, rest @ ..] = row;
        assert_eq!(
            valid_reset_cell(3, positive, &cell(rest)),
            possible.contains(&row),
            "{row:?}"
        );
    }
}

#[test]
fn reset_partitions_do_not_wrap_at_u64_limits() {
    let m = u64::MAX;
    for (p, data) in [
        (m, [m, m, m, m]),
        (m, [0; 4]),
        (m - 1, [m, m - 1, m - 1, m - 2]),
        (0, [m, 0, m, 0]),
    ] {
        assert!(valid_reset_cell(m, p, &cell(data)));
    }
    for (n, p, data) in [
        (0, m, [0; 4]),
        (m, m, [1, 0, 0, 0]),
        (m, m - 1, [m, m, 0, 0]),
        (m, m - 1, [m, m - 1, m - 1, m - 3]),
        (m, m, [m, m, m - 1, m]),
        (m, m, [m, m - 1, m, m]),
    ] {
        assert!(!valid_reset_cell(n, p, &cell(data)));
    }
}
