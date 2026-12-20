use super::*;
use crate::traits::AudioError;
use std::fs;
use std::os::unix::fs::PermissionsExt;

// A probe for the harness only. It has no route to the sealed ONNX run.
#[derive(Default)]
struct Marker {
    frames: usize,
    resets: usize,
}

impl VadEngine for Marker {
    fn reset(&mut self) {
        self.resets += 1;
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.frames += 1;
        Ok(if frame_rms(samples) >= 0.005 {
            0.95
        } else {
            0.02
        })
    }
}

fn fixture() -> (Case, Vec<f32>) {
    let case = Case {
        id: "marker".into(),
        sha256: String::new(),
        voice_index: 0,
        pair: 1,
        profile: "near".into(),
        category: "request".into(),
        onset: 30 * N,
        end: 43 * N,
        samples: 109 * N,
    };
    let pcm = (0..case.samples)
        .map(|i| {
            let sign = if i / 40 % 2 == 0 { 1. } else { -1. };
            if !(case.onset..case.end).contains(&i) {
                if i / 20 % 2 == 0 { 0.00055 } else { -0.00055 }
            } else if i < 35 * N {
                sign * 0.035
            } else if i < 35 * N + 80 {
                sign * 0.012
            } else {
                sign * 0.050
            }
        })
        .collect();
    (case, pcm)
}

#[test]
fn the_pair_shares_one_trace_and_never_counts_a_cut_or_a_control() {
    let (case, pcm) = fixture();
    let mut vad = Marker::default();
    let mut row = measure(&case, &pcm, 400, Mix::SoftRaised, &mut vad);
    assert_eq!((vad.resets, vad.frames), (1, case.samples / N));
    assert_eq!(row.edge, 35 * N);
    assert_eq!(row.longest_soft, 8);
    assert_eq!(row.baseline.decision, "incomplete");
    assert!(row.candidate.good());
    let mut counts = Counts::default();
    counts.observe(&row);
    row.category = "negated".into();
    counts.observe(&row);
    row.category = "request".into();
    row.candidate.quiet = false;
    counts.observe(&row);
    let mut clipped = case;
    clipped.end = row.candidate.stop + 1;
    let short = measure(&clipped, &pcm, 400, Mix::SoftRaised, &mut vad);
    assert!(!short.candidate.intact);
    counts.observe(&short);
    assert_eq!((counts.changed, counts.gains, counts.vetoes), (4, 1, 3));
    let clean = measure(&clipped, &pcm, 400, Mix::Soft, &mut vad);
    assert_eq!(clean.baseline, clean.candidate);
    assert_eq!(vad.resets, 3);
}

#[test]
fn all_profiles_keep_the_original_prefix_and_retain_nonuniform_speech() {
    let (_, pcm) = fixture();
    let edge = 35 * N;
    for profile in ["near", "far", "pause"] {
        for mode in MIXES {
            let out = mix(&pcm, edge, profile, mode);
            assert_eq!(&out[..edge], &pcm[..edge]);
            assert_eq!(out.len(), pcm.len());
            assert!(out[edge..edge + N].iter().any(|x| *x > 0.));
            assert!(out[edge..edge + N].iter().any(|x| *x < 0.));
            assert_ne!(
                frame_rms(&out[edge..edge + N]),
                frame_rms(&out[edge + N..edge + 2 * N])
            );
        }
    }
}

#[test]
fn the_closing_frame_and_the_entire_tail_can_veto_a_gain() {
    const AFTER: usize = FRAMES as usize;
    let mut tail = [Frame {
        rms: 0.0029,
        vad: 0.02,
    }; AFTER + 1];
    assert!(quiet(&tail));
    assert!(!quiet(&tail[..AFTER]));
    tail[0].vad = 0.9;
    tail[1].vad = 0.9;
    assert!(!quiet(&tail));
    tail[1].vad = 0.02;
    tail[AFTER].vad = 0.9;
    assert!(!quiet(&tail));
}

#[test]
fn reject_a_foreign_bank_before_loading_any_model_or_writing_a_result() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let bank = root.join("ba15-bank-a");
    fs::create_dir(&bank).unwrap();
    for path in [&root, &bank] {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    fs::write(bank.join("manifest.jsonl"), b"{}\n").unwrap();
    let opened = std::cell::Cell::new(false);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sealed::run(&root, "design", "forward", |_| {
            opened.set(true);
            Marker::default()
        });
    }));
    assert!(result.is_err() && !opened.get());
    assert_eq!(fs::read_dir(root).unwrap().count(), 1);
}

#[test]
fn only_disjoint_voices_and_script_keys_enter_the_two_partitions() {
    let (mut case, _) = fixture();
    let mut counts = [0; 3];
    for voice in 0..4 {
        case.voice_index = voice;
        for item in 0..72 {
            case.pair = item % 12;
            for profile in ["near", "far", "pause", "overlap"] {
                case.profile = profile.into();
                match case.part() {
                    Some("design") => {
                        assert!(voice == 0 && [1, 5, 9].contains(&case.pair));
                        assert_ne!(profile, "overlap");
                        counts[0] += 1;
                    }
                    Some("validation") => {
                        assert!(voice != 0 && ![1, 5, 9].contains(&case.pair));
                        assert_ne!(profile, "overlap");
                        counts[1] += 1;
                    }
                    None => counts[2] += 1,
                    _ => panic!("unknown partition"),
                }
            }
        }
    }
    assert_eq!(counts, [54, 486, 612]);
}

#[test]
#[should_panic(expected = "missing trigger or pre-roll")]
fn a_short_prefix_is_rejected_before_indexing_the_trigger() {
    let (mut case, pcm) = fixture();
    case.onset = 10 * N;
    measure(&case, &pcm, 400, Mix::SoftRaised, &mut Marker::default());
}

#[test]
#[should_panic(expected = "marker outside window")]
fn a_marker_beyond_the_last_frame_is_rejected_before_inference() {
    let (case, pcm) = fixture();
    measure(&case, &pcm, 8_000, Mix::SoftRaised, &mut Marker::default());
}
