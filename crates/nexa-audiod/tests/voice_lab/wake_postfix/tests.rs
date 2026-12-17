//! Pure transport, causal timing and sealed-file checks. No ONNX required.
use super::*;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::panic::catch_unwind;

#[derive(Default)]
struct Tap {
    seen: Vec<u32>,
    fault: Option<(usize, Option<f32>)>,
}

impl WakeEngine for Tap {
    fn reset(&mut self) {
        self.seen.clear();
    }

    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        self.seen.push(frame[0].to_bits());
        Ok(0.)
    }

    fn additional_score(&self) -> Option<f32> {
        if let Some((i, value)) = self.fault
            && self.seen.len() == i + 1
        {
            return value;
        }
        self.seen.last().copied().map(f32::from_bits)
    }
}

struct Voice {
    scores: Vec<f32>,
    seen: Vec<u32>,
}

impl VadEngine for Voice {
    fn reset(&mut self) {
        self.seen.clear();
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let value = self.scores[self.seen.len()];
        self.seen.push(samples[0].to_bits());
        Ok(value)
    }
}

fn fixture() -> (Engines<Tap, Voice>, Vec<Frame>) {
    let mut scores = vec![0.20_f32.next_down(); 25];
    scores[5] = 0.35;
    scores[11] = 1.; // Never retry an early or disqualified first anchor.
    let frames = (1..=25).map(|k| [k as f32 / 64.; FRAME_SAMPLES]).collect();
    (
        Engines {
            reference: Tap::default(),
            control: Tap::default(),
            copy: Tap::default(),
            vad: Voice {
                scores,
                seen: Vec::new(),
            },
        },
        frames,
    )
}

#[test]
fn only_the_copy_receives_the_five_preceding_frames_in_order() {
    let (mut engines, frames) = fixture();
    let original: Vec<_> = frames.iter().map(|x| x[0].to_bits()).collect();
    let scan = engines.scan(&frames);
    assert_eq!(scan.anchor, Some(5));
    assert!(scan.eligible);
    assert_eq!(engines.vad.seen, original);
    assert_eq!(engines.reference.seen, original);
    assert_eq!(engines.control.seen, original);
    assert_eq!(
        engines.copy.seen,
        [&original[..15], &original[..5]].concat()
    );
    for (i, row) in scan.trace.iter().enumerate() {
        let j = if (15..20).contains(&i) { i - 15 } else { i };
        assert_eq!(
            (row[1], row[4], row[5]),
            (original[i], original[i], original[j])
        );
    }
    // Every prefix has the exact same history. No future-signal condition,
    // synthetic padding of short tails, or use of a previous wave's state.
    for n in (1..=25).rev() {
        let short = engines.scan(&frames[..n]);
        assert_eq!(short.trace, scan.trace[..n]);
        assert_eq!(short.anchor, (n > 5).then_some(5));
        assert_eq!(short.eligible, n > 5);
        assert_eq!(engines.copy.seen.len(), n.min(20));
    }
}

#[test]
fn first_anchor_requires_both_f32_thresholds_and_exactly_five_quiet_predecessors() {
    let (mut engines, mut frames) = fixture();
    frames[5].fill(0.002_f32.next_down());
    assert_eq!(engines.scan(&frames).anchor, Some(11));
    frames[5].fill(0.002);
    assert!(engines.scan(&frames).eligible);
    engines.vad.scores[5] = 0.35_f32.next_down();
    let later = engines.scan(&frames);
    assert_eq!(later.anchor, Some(11));
    assert!(later.eligible); // VAD at 5 is outside [6,11).
    assert_eq!(later.trace[21][5], frames[6][0].to_bits());
    assert_eq!(later.trace[24][5], frames[9][0].to_bits()); // Partial tail.
    for i in 6..11 {
        engines.vad.scores[i] = 0.20;
        let scan = engines.scan(&frames);
        assert_eq!(scan.anchor, Some(11));
        assert!(!scan.eligible);
        assert!(scan.trace.iter().all(|r| r[1] == r[5]));
        engines.vad.scores[i] = 0.;
    }
    engines.vad.scores[4] = 0.35;
    let early = engines.scan(&frames);
    assert_eq!(early.anchor, Some(4));
    assert!(!early.eligible);
    engines.vad.scores.fill(0.);
    let absent = engines.scan(&frames);
    assert!(absent.anchor.is_none() && !absent.eligible);
    assert_eq!(engines.copy.seen, engines.reference.seen);
}

fn outcome(primary: [f32; 2], bank: [f32; 2], post: [f32; 2], request: bool) -> Value {
    let trace = (0..2)
        .map(|i| [primary[i], bank[i], 0., 0., bank[i], post[i]].map(f32::to_bits))
        .collect();
    let case = bank::Case {
        id: "synthetic".into(),
        sha256: "wave".into(),
        request,
        samples: 2 * FRAME_SAMPLES,
        clipped: 0,
    };
    Scan {
        trace,
        ..Default::default()
    }
    .row(&case, "pcm".into())
}

#[test]
fn combined_first_cannot_hide_losses_or_exposure_after_a_primary() {
    let p = [0.40_f32.next_down(); 2];
    let below = [0.55_f32.next_down(); 2];
    let now = [0.55, 0.];
    let later = [0., 0.55];
    let gain = outcome(p, below, now, true);
    assert_eq!(gain.as_object().unwrap().len(), 14);
    assert!(gain["first"].is_null());
    assert_eq!(gain["post_first"], 0);
    assert_eq!(gain["combined_first"], 0);
    assert_eq!(gain["new"], true);
    assert_eq!(gain["earlier"], false);
    assert_eq!(gain["exposed"], false);
    let loss = outcome(p, later, below, true);
    assert_eq!(loss["lost"], true);
    assert!(loss["post_first"].is_null());
    assert_eq!(loss["combined_first"], 1);
    let delayed = outcome(p, now, later, true);
    assert_eq!(delayed["post_first"], 1);
    assert_eq!(delayed["combined_first"], 0);
    assert_eq!(delayed["earlier"], false);
    assert_eq!(delayed["lost"], false);
    let early = outcome(p, later, now, false);
    assert_eq!(early["earlier"], true);
    assert_eq!(early["new"], false);
    assert_eq!(early["exposed"], true);
    let prior = outcome([0.40, 0.], below, later, false);
    assert_eq!(prior["first"], 0);
    assert_eq!(prior["post_first"], 0);
    assert_eq!(prior["new"], false);
    assert_eq!(prior["earlier"], false);
    assert_eq!(prior["exposed"], true);
    assert_eq!(outcome(p, now, now, false)["exposed"], false);
}

#[test]
fn discarded_model_invalid_values_and_one_bit_drift_are_fatal() {
    for (control, i, value) in [
        (false, 14, Some((15.0_f32 / 64.).next_up())),
        (true, 24, Some((25.0_f32 / 64.).next_down())),
        (false, 15, None),
        (false, 19, Some(f32::NAN)),
        (true, 0, Some(f32::INFINITY)),
    ] {
        assert!(
            catch_unwind(|| {
                let (mut engines, frames) = fixture();
                let target = if control {
                    &mut engines.control
                } else {
                    &mut engines.copy
                };
                target.fault = Some((i, value));
                engines.scan(&frames);
            })
            .is_err()
        );
    }
}

#[test]
fn pcm_identity_uses_little_endian_float_bits_and_never_pads() {
    let mut wav = std::io::Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(
        &mut wav,
        hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for _ in 0..FRAME_SAMPLES / 4 {
        for value in [i16::MIN, -1, 0, i16::MAX] {
            writer.write_sample(value).unwrap();
        }
    }
    writer.finalize().unwrap();
    let bytes = wav.into_inner();
    let (pcm, pin) = bank::decode(&bytes, FRAME_SAMPLES);
    assert_eq!(&pcm[..4], &[-1., -1. / 32768., 0., 32767. / 32768.]);
    assert_eq!(
        pin,
        "5ad10ec484b2c126ba4b01b6c1d23932950b93f6c44c943af7351dad54aea5af"
    );
    assert!(catch_unwind(|| bank::decode(&bytes, FRAME_SAMPLES + 1)).is_err());
}

#[test]
fn reject_nonprivate_root_bad_digests_aliases_and_reuse() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let mode = |mode| fs::set_permissions(&root, fs::Permissions::from_mode(mode)).unwrap();
    let dest = root.join("we5-a.jsonl");
    mode(0o755);
    assert!(catch_unwind(|| bank::destination(&root, &dest)).is_err());
    mode(0o700);
    bank::destination(&root, &dest);
    assert!(catch_unwind(|| bank::destination(&root, &root.join("dir/../we5-a.jsonl"))).is_err());
    fs::write(&dest, b"abc").unwrap();
    fs::set_permissions(&dest, fs::Permissions::from_mode(0o600)).unwrap();
    let pin = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(bank::checked(&dest, pin, 3).as_slice(), b"abc");
    assert!(catch_unwind(|| bank::destination(&root, &dest)).is_err());
    assert!(catch_unwind(|| bank::checked(&dest, "bad", 3)).is_err());
    assert!(catch_unwind(|| bank::checked(&dest, pin, 2)).is_err());
    let link = root.join("we5-b.jsonl");
    symlink(&dest, &link).unwrap();
    assert!(catch_unwind(|| bank::checked(&link, pin, 3)).is_err());
    symlink("missing", root.join(".git")).unwrap();
    assert!(catch_unwind(|| bank::destination(&root, &root.join("we5-c.jsonl"))).is_err());
}
