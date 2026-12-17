//! SF-W1. Vary the age of a live WakeBank before the same 32 sealed MA1
//! waveforms. No capture service, output devices, shadow recognizer or actions.
#![cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#![allow(clippy::unwrap_used)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufWriter, Cursor, ErrorKind, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use nexa_audiod::dsp::FRAME_SAMPLES as FRAME;
use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};
use nexa_audiod::traits::{AudioError, VadEngine, WakeEngine};
use nexa_audiod::wake_bank::WakeBank;
use ring::digest::{SHA256, digest};
use serde::{Deserialize, Serialize};

const MA1: &str = "657dc9b9ef2a62dfc8d090669558528c0953ca038d9953c8db49813754277e2b";
const LEADS: [usize; 12] = [0, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40];
const SILENCE: [f32; FRAME] = [0.; FRAME];
const ASSETS: [(&str, &str); 5] = [
    (
        "lib/libonnxruntime.so",
        "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b",
    ),
    (
        "models/vad/silero_vad.onnx",
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    ),
    (
        "models/wakeword/melspectrogram.onnx",
        "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    ),
    (
        "models/wakeword/embedding_model.onnx",
        "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    ),
    (
        "models/wakeword/nexa.onnx",
        "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11",
    ),
];

fn checked(path: &Path, pin: &str, cap: u64) -> Vec<u8> {
    assert!(path.canonicalize().unwrap() == path);
    let stat = path.metadata().unwrap();
    assert!(stat.is_file() && stat.len() <= cap);
    let data = fs::read(path).unwrap();
    let mut actual = String::with_capacity(64);
    for byte in digest(&SHA256, &data).as_ref() {
        write!(actual, "{byte:02x}").unwrap();
    }
    assert_eq!(actual, pin);
    data
}

fn assets(root: &Path) {
    let assets = root.join("assets");
    let ort = PathBuf::from(env::var_os("ORT_DYLIB_PATH").unwrap());
    assert!(ort == assets.join("lib/libonnxruntime.so"));
    for (name, pin) in ASSETS {
        checked(&assets.join(name), pin, 128 << 20);
    }
}

#[derive(Deserialize)]
struct Case {
    id: String,
    pair: usize,
    sha256: String,
    samples: usize,
}

fn selection(bank: &Path) -> Vec<Case> {
    let bytes = checked(&bank.join("manifest.jsonl"), MA1, 1 << 20);
    let rows: Vec<Case> = std::str::from_utf8(&bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 640);
    let cases: Vec<_> = rows.into_iter().filter(|c| c.pair == 0).collect();
    assert_eq!(cases.len(), 32);
    for (i, c) in cases.iter().enumerate() {
        let n = 700 + 40 * (i / 8) + 20 * ((i / 4) % 2);
        assert_eq!(c.id, format!("blind-0-{n:03}-{}", i % 4));
    }
    cases
}

fn wave(bank: &Path, case: &Case) -> Vec<f32> {
    let wav = checked(
        &bank.join(format!("{}.wav", case.id)),
        &case.sha256,
        1 << 20,
    );
    let mut reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
    let s = reader.spec();
    assert_eq!(
        (
            s.channels,
            s.sample_rate,
            s.bits_per_sample,
            s.sample_format
        ),
        (1, 16000, 16, hound::SampleFormat::Int)
    );
    let pcm: Vec<_> = reader
        .samples::<i16>()
        .map(|v| f32::from(v.unwrap()) / 32768.)
        .collect();
    assert_eq!(pcm.len(), case.samples);
    pcm
}

fn bits(score: f32) -> u32 {
    assert!((0.0..=1.0).contains(&score), "invalid probability");
    score.to_bits()
}

// Observe calls at the actual input cadence of each view. WakeBank owns
// all interpolation, resampling residue and source-frame aggregation.
struct Tap<'a, W>(&'a mut W, Vec<u32>);

impl<W: WakeEngine> WakeEngine for &mut Tap<'_, W> {
    fn reset(&mut self) {
        assert!(self.1.is_empty());
        self.0.reset();
    }

    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        assert_eq!(pcm.len(), FRAME);
        let p = self.0.wake_score(pcm)?;
        self.1.push(bits(p));
        Ok(p)
    }
}

#[derive(Serialize)]
struct Row<'a> {
    id: &'a str,
    sha256: &'a str,
    samples: usize,
    lead: usize,
    primary: Vec<u32>,
    tempo11: Vec<u32>,
    tempo12: Vec<u32>,
    extra: Vec<u32>,
    vad: Option<Vec<u32>>,
}

fn measure<'a>(
    case: &'a Case,
    pcm: &[f32],
    lead: usize,
    models: &mut [impl WakeEngine; 3],
    detector: &mut impl VadEngine,
) -> Row<'a> {
    assert!(LEADS.contains(&lead));
    let (frames, remainder) = pcm.as_chunks::<FRAME>();
    assert!(
        !frames.is_empty() && remainder.is_empty(),
        "partial source frame"
    );
    assert_eq!(pcm.len(), case.samples);
    let n = frames.len() + lead;
    let mut vad = matches!(lead, 0 | 30 | 31 | 40).then(|| Vec::with_capacity(n));
    if vad.is_some() {
        detector.reset();
    }
    let [mut main, mut slow, mut slower] = models.each_mut().map(|m| Tap(m, Vec::new()));
    let mut primary = Vec::with_capacity(n);
    let mut extra = Vec::with_capacity(n);
    {
        let mut bank = WakeBank::new(&mut main, Some([&mut slow, &mut slower]));
        bank.reset();
        for frame in std::iter::repeat_n(&SILENCE, lead).chain(frames) {
            if let Some(series) = &mut vad {
                series.push(bits(detector.speech_probability(frame).unwrap()));
            }
            primary.push(bits(bank.wake_score(frame).unwrap()));
            extra.push(bits(bank.additional_score().unwrap()));
        }
    }
    assert!(primary == main.1, "primary changed");
    assert_eq!(slow.1.len(), n * 11 / 10);
    assert_eq!(slower.1.len(), n * 12 / 10);
    Row {
        id: &case.id,
        sha256: &case.sha256,
        samples: case.samples,
        lead,
        primary,
        tempo11: slow.1,
        tempo12: slower.1,
        extra,
        vad,
    }
}

fn output(root: &Path) -> PathBuf {
    assert!(root.is_absolute() && root.canonicalize().unwrap() == root);
    for dir in root.ancestors() {
        assert!(
            fs::symlink_metadata(dir.join(".git")).is_err_and(|e| e.kind() == ErrorKind::NotFound)
        );
    }
    let out = PathBuf::from(env::var_os("NEXA_SFW_OUT").unwrap());
    assert!(out.parent() == Some(root));
    let name = out.file_name().unwrap().to_str().unwrap();
    assert!(name.starts_with("sfw1-") && name.ends_with(".jsonl"));
    assert!(
        out.symlink_metadata()
            .is_err_and(|e| e.kind() == ErrorKind::NotFound)
    );
    out
}

#[test]
#[ignore = "SF-W1 requires the sealed MA1 synthetic bank and CPU models"]
fn synthetic_wake_phase() {
    let root = PathBuf::from(env::var_os("NEXA_SFW_ROOT").unwrap());
    let out = output(&root);
    let bank = root.join("ma1-bank-a");
    let mut cases = selection(&bank);
    let mut leads = LEADS;
    if let Some(reverse) = env::var_os("NEXA_SFW_REVERSE") {
        assert_eq!(reverse, "1");
        cases.reverse();
        leads.reverse();
    }
    assets(&root);
    init_cpu().unwrap();
    let dir = root.join("assets/models");
    let mut vad = Silero::open(&dir.join("vad/silero_vad.onnx")).unwrap();
    let mut models =
        std::array::from_fn(|_| OpenWakeWord::open(&dir.join("wakeword/nexa.onnx")).unwrap());
    let mut tmp = tempfile::NamedTempFile::new_in(&root).unwrap();
    assert_eq!(
        tmp.as_file().metadata().unwrap().permissions().mode() & 0o777,
        0o600
    );
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        for case in &cases {
            let pcm = wave(&bank, case);
            for lead in leads {
                let row = measure(case, &pcm, lead, &mut models, &mut vad);
                serde_json::to_writer(&mut writer, &row).unwrap();
                writeln!(writer).unwrap();
            }
        }
        writer.flush().unwrap();
    }
    tmp.as_file().sync_all().unwrap();
    assets(&root);
    tmp.persist_noclobber(out).unwrap();
}

// A descending ramp makes the last sample identify each completed
// interpolation block. The first sample independently checks the VAD clock.
#[derive(Default)]
struct Marker {
    resets: usize,
    calls: usize,
}

impl WakeEngine for Marker {
    fn reset(&mut self) {
        self.resets += 1;
        self.calls = 0;
    }
    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        self.calls += 1;
        Ok(frame[FRAME - 1])
    }
}

impl VadEngine for Marker {
    fn reset(&mut self) {
        WakeEngine::reset(self);
    }
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        self.calls += 1;
        Ok(frame[0])
    }
}

fn fixture(samples: usize) -> Case {
    Case {
        id: "synthetic".into(),
        pair: 0,
        sha256: "test".into(),
        samples,
    }
}

#[test]
fn phase_residue_cycles_and_observation_clocks() {
    let case = fixture(10 * FRAME);
    let pcm: Vec<_> = (1..=case.samples)
        .rev()
        .map(|v| v as f32 / 32768.)
        .collect();
    let mut vad = Marker::default();
    let mut models = <[Marker; 3]>::default();
    let mut first11 = Vec::new();
    let mut first12 = Vec::new();
    for (i, lead) in LEADS.into_iter().enumerate() {
        let previous = (vad.resets, vad.calls);
        let row = measure(&case, &pcm, lead, &mut models, &mut vad);
        let n = lead + 10;
        assert_eq!(models.each_ref().map(|m| m.resets), [i + 1; 3]);
        assert_eq!(
            models.each_ref().map(|m| m.calls),
            [n, n * 11 / 10, n * 12 / 10]
        );
        assert_eq!(row.primary.len(), n);
        assert_eq!(row.extra.len(), n);
        assert!(row.primary[..lead].iter().all(|&p| p == 0));
        assert_eq!(row.primary[lead], pcm[FRAME - 1].to_bits());
        if [0, 30, 31, 40].contains(&lead) {
            let recorded = row.vad.as_ref().unwrap();
            assert_eq!((vad.resets, vad.calls), (previous.0 + 1, n));
            assert_eq!(recorded.len(), n);
            assert!(recorded[..lead].iter().all(|&p| p == 0));
            assert_eq!(recorded[lead], pcm[0].to_bits());
        } else {
            assert!(row.vad.is_none());
            assert_eq!((vad.resets, vad.calls), previous);
        }
        if lead == 0 {
            // Source frame 4 emits one slow block, two slower blocks. A
            // last-only tap would silently discard the actual winning score.
            assert!(row.tempo12[4] > row.tempo12[5].max(row.tempo11[4]));
            assert_eq!(row.extra[4], row.tempo12[4]);
        } else {
            first11.push(row.tempo11[lead * 11 / 10]);
            first12.push(row.tempo12[lead * 12 / 10]);
        }
    }
    assert_eq!(first11[0], first11[10]);
    assert_eq!(first12[..6], first12[5..]);
    let unique = |v: Vec<u32>| {
        v.into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    assert_eq!(unique(first11), 10);
    assert_eq!(unique(first12), 5);
}

#[test]
#[should_panic(expected = "partial source frame")]
fn phase_rejects_partial_frame_instead_of_padding_or_truncation() {
    let pcm = [0.; FRAME + 1];
    measure(
        &fixture(pcm.len()),
        &pcm,
        0,
        &mut <[Marker; 3]>::default(),
        &mut Marker::default(),
    );
}
