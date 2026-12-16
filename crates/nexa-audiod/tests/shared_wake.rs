//! Diagnostic P12 against two independent classifiers. Frozen tune WAVs only.
#![cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#![allow(clippy::unwrap_used)]

use std::collections::HashSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Cursor;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::hw::onnx::{OpenWakeWord, init_cpu};
use nexa_audiod::traits::{AudioError, WakeEngine};
use ring::digest::{SHA256, digest};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const TUNE: &str = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da";
const MODELS: [(&str, &str); 4] = [
    (
        "melspectrogram.onnx",
        "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    ),
    (
        "embedding_model.onnx",
        "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    ),
    (
        "nexa.onnx",
        "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11",
    ),
    (
        "probe-12.onnx",
        "9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184",
    ),
];
const LEAD: usize = 30;
const TAIL: usize = 10;
const STRIDE: usize = 8;
const TOLERANCE: f32 = 1e-6;

#[path = "shared_wake/concurrent.rs"]
mod concurrent;
#[path = "shared_wake/private.rs"]
mod private;

fn sha(bytes: &[u8]) -> String {
    use std::fmt::Write;
    digest(&SHA256, bytes)
        .as_ref()
        .iter()
        .fold(String::new(), |mut s, b| {
            write!(&mut s, "{b:02x}").unwrap();
            s
        })
}

fn checked(path: &Path, pin: &str) -> Vec<u8> {
    assert_eq!(path.canonicalize().unwrap(), path);
    let bytes = fs::read(path).unwrap();
    assert_eq!(sha(&bytes), pin);
    bytes
}

#[derive(Deserialize)]
struct Case {
    id: String,
    schema: String,
    split: String,
    sha256: String,
    samples: usize,
}

impl Case {
    fn frames(&self, root: &Path) -> Vec<f32> {
        assert_eq!(self.schema, "nexa-synthetic-v1");
        assert_eq!(self.split, "tune");
        assert!(
            self.id.starts_with("tune-")
                && self
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        );
        let bytes = checked(&root.join(format!("{}.wav", self.id)), &self.sha256);
        let mut wav = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        let spec = wav.spec();
        assert_eq!(
            (
                spec.sample_rate,
                spec.channels,
                spec.bits_per_sample,
                spec.sample_format
            ),
            (16_000, 1, 16, hound::SampleFormat::Int)
        );
        assert!(self.samples > 0 && self.samples.is_multiple_of(FRAME_SAMPLES));
        let mut pcm = vec![0.0; LEAD * FRAME_SAMPLES];
        pcm.extend(
            wav.samples::<i16>()
                .map(|s| f32::from(s.unwrap()) / 32_768.0),
        );
        assert_eq!(pcm.len(), self.samples + LEAD * FRAME_SAMPLES);
        pcm.resize(pcm.len() + TAIL * FRAME_SAMPLES, 0.0);
        pcm
    }
}

fn preflight(
    base: &mut OpenWakeWord,
    probe: &mut OpenWakeWord,
    pair: &mut OpenWakeWord,
    models: &Path,
) {
    let p12 = models.join("probe-12.onnx");
    let temp = tempfile::tempdir().unwrap();
    for i in 0_usize..80 {
        match i {
            1 | 31 => pair.attach_lab_probe(&p12).unwrap(),
            // Wrong window, then a missing file. Both must leave the primary
            // running without returning a stale observation or resetting it.
            21 => assert!(pair.attach_lab_probe(&models.join("nexa.onnx")).is_err()),
            25 => assert!(
                pair.attach_lab_probe(&temp.path().join("absent.onnx"))
                    .is_err()
            ),
            37 => assert!(matches!(pair.lab_scores(&[]), Err(AudioError::Rejected))),
            47 => {
                base.reset();
                probe.reset();
                pair.reset();
            }
            _ => {}
        }
        let frame = [if i.is_multiple_of(2) { 0.12 } else { -0.18 }; FRAME_SAMPLES];
        let a = base.wake_score(&frame).unwrap();
        let b = probe.wake_score(&frame).unwrap();
        if i == 42 {
            // Ordinary calls must not disable or desynchronize either window.
            assert_eq!(pair.wake_score(&frame).unwrap(), a);
            continue;
        }
        let (primary, observed) = pair.lab_scores(&frame).unwrap();
        assert_eq!(primary, a);
        assert_eq!(
            observed,
            if i == 0 || (21..31).contains(&i) {
                None
            } else {
                Some(b)
            }
        );
        if (47..58).contains(&i) {
            assert_eq!((primary, observed), (0.0, Some(0.0)));
        }
    }
}

struct Timed<T> {
    scores: Vec<T>,
    wave_ns: u64,
    sampled_ns: Vec<u64>,
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap()
}

fn timed<T>(
    model: &mut OpenWakeWord,
    pcm: &[f32],
    offset: usize,
    mut score: impl FnMut(&mut OpenWakeWord, &[f32]) -> T,
) -> Timed<T> {
    model.reset();
    let count = pcm.len() / FRAME_SAMPLES;
    let mut scores = Vec::with_capacity(count);
    let mut sampled_ns = Vec::with_capacity(count.div_ceil(STRIDE));
    let started = Instant::now();
    for (i, frame) in pcm.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
        if i % STRIDE == offset {
            let tick = Instant::now();
            let value = score(model, frame);
            sampled_ns.push(elapsed_ns(tick));
            scores.push(value);
        } else {
            scores.push(score(model, frame));
        }
    }
    Timed {
        wave_ns: elapsed_ns(started),
        scores,
        sampled_ns,
    }
}

#[derive(Default, Serialize)]
struct Agreement {
    verified_frames: usize,
    bit_differences: usize,
    max_abs_error: f32,
    verified_peak_positions: usize,
    waves_at_threshold: usize,
}

impl Agreement {
    fn compare(&mut self, reference: &[f32], shared: &[[f32; 2]], head: usize, threshold: f32) {
        assert_eq!(reference.len(), shared.len());
        let mut peak_a = (-1.0, 0);
        let mut peak_b = (-1.0, 0);
        for (i, (&a, scores)) in reference.iter().zip(shared).enumerate() {
            let b = scores[head];
            let error = (a - b).abs();
            assert!(error <= TOLERANCE, "changed score at frame {i}");
            assert_eq!(
                a >= threshold,
                b >= threshold,
                "changed decision at frame {i}"
            );
            self.verified_frames += 1;
            self.bit_differences += usize::from(a.to_bits() != b.to_bits());
            self.max_abs_error = self.max_abs_error.max(error);
            if i >= LEAD {
                if a > peak_a.0 {
                    peak_a = (a, i + 1 - LEAD);
                }
                if b > peak_b.0 {
                    peak_b = (b, i + 1 - LEAD);
                }
            }
        }
        assert_eq!(peak_a.1, peak_b.1);
        self.verified_peak_positions += 1;
        self.waves_at_threshold += usize::from(peak_a.0 >= threshold);
    }
}

fn distribution(mut ns: Vec<u64>) -> Value {
    ns.sort_unstable();
    let quantile = |q: usize| ns[(ns.len() * q).div_ceil(100) - 1];
    json!({"n":ns.len(),"sum_ns":ns.iter().sum::<u64>(),"p50_ns":quantile(50),"p95_ns":quantile(95),"p99_ns":quantile(99)})
}

#[derive(Default)]
struct Timing {
    wave: Vec<u64>,
    frames: Vec<u64>,
}

impl Timing {
    fn add<T>(&mut self, t: &Timed<T>) {
        self.wave.push(t.wave_ns);
        self.frames.extend_from_slice(&t.sampled_ns);
    }

    fn report(self) -> Value {
        json!({"wave":distribution(self.wave),"sampled_frame":distribution(self.frames)})
    }
}

fn single(model: &mut OpenWakeWord, pcm: &[f32], offset: usize) -> Timed<f32> {
    timed(model, pcm, offset, |m, x| m.wake_score(x).unwrap())
}

#[test]
#[ignore = "requires the pinned synthetic tune bank and four CPU ONNX models"]
fn synthetic_shared_wake() {
    let root = PathBuf::from(env::var_os("NEXA_LAB_BANK").unwrap());
    let models = PathBuf::from(env::var_os("NEXA_LAB_MODELS").unwrap()).join("wakeword");
    let output = env::var_os("NEXA_LAB_SHARED_REPORT").map(PathBuf::from);
    if let Some(path) = &output {
        let parent = path.parent().unwrap();
        assert_eq!(parent.canonicalize().unwrap(), parent);
        assert!(!parent.ancestors().any(|dir| dir.join(".git").exists()));
        assert!(!path.exists() && !path.starts_with(&root) && !path.starts_with(&models));
    }
    let manifest = checked(&root.join("manifest.jsonl"), TUNE);
    let cases: Vec<Case> = std::str::from_utf8(&manifest)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(cases.len(), 348);
    assert_eq!(
        cases
            .iter()
            .map(|row| &row.id)
            .collect::<HashSet<_>>()
            .len(),
        348
    );
    for (name, pin) in MODELS {
        checked(&models.join(name), pin);
    }
    init_cpu().unwrap();
    let mut base = OpenWakeWord::open(&models.join("nexa.onnx")).unwrap();
    let mut probe = OpenWakeWord::open(&models.join("probe-12.onnx")).unwrap();
    let mut pair = OpenWakeWord::open(&models.join("nexa.onnx")).unwrap();
    preflight(&mut base, &mut probe, &mut pair, &models);

    let mut primary = Agreement::default();
    let mut diagnostic = Agreement::default();
    let mut primary_time = Timing::default();
    let mut probe_time = Timing::default();
    let mut independent_time = Timing::default();
    let mut shared_time = Timing::default();
    for (n, row) in cases.iter().enumerate() {
        let pcm = row.frames(&root);
        let offset = n % STRIDE;
        let mut independent = || {
            (
                single(&mut base, &pcm, offset),
                single(&mut probe, &pcm, offset),
            )
        };
        let mut shared = || {
            timed(&mut pair, &pcm, offset, |m, x| {
                let (a, b) = m.lab_scores(x).unwrap();
                [a, b.unwrap()]
            })
        };
        let ((a, b), both) = if n.is_multiple_of(2) {
            (independent(), shared())
        } else {
            let both = shared();
            (independent(), both)
        };
        primary.compare(&a.scores, &both.scores, 0, 0.40);
        diagnostic.compare(&b.scores, &both.scores, 1, 0.90);
        primary_time.add(&a);
        probe_time.add(&b);
        shared_time.add(&both);
        independent_time.wave.push(a.wave_ns + b.wave_ns);
        assert_eq!(a.sampled_ns.len(), b.sampled_ns.len());
        assert_eq!(a.sampled_ns.len(), both.sampled_ns.len());
        independent_time
            .frames
            .extend(a.sampled_ns.iter().zip(&b.sampled_ns).map(|(x, y)| x + y));
    }
    for (name, pin) in MODELS {
        checked(&models.join(name), pin);
    }
    let report = json!({
        "schema":"nexa-shared-wake-v1","manifest_sha256":TUNE,"weights":MODELS,
        "test_sha256":sha(include_bytes!("shared_wake.rs")),
        "implementation_sha256":sha(include_bytes!("../src/hw/onnx/wake.rs")),
        "waves":cases.len(),"lead_frames":LEAD,"tail_frames":TAIL,"frame_stride":STRIDE,
        "thresholds":[0.40,0.90],"tolerance":TOLERANCE,
        "primary":primary,"probe":diagnostic,
        "timing":{"primary":primary_time.report(),"probe":probe_time.report(),
            "independent":independent_time.report(),"shared":shared_time.report()},
    });
    if let Some(path) = output {
        let out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .unwrap();
        serde_json::to_writer_pretty(out, &report).unwrap();
    }
    println!("{report}");
}
