//! RW2-ONNX. Only the 64 frozen EA3 crops, with no model inputs from stdin.
#![cfg(all(target_os = "linux", feature = "voice-lab", feature = "hardware"))]
#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::env;
use std::fmt::Write;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nexa_audiod::dsp::FRAME_SAMPLES as FRAME;
use nexa_audiod::hw::onnx::{OpenWakeWord, init_cpu};
use nexa_audiod::traits::{AudioError, WakeEngine};
use nexa_audiod::wake_bank::WakeBank;
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use serde_json::{Value, json};

const DOC: &str = include_str!("../../../tests-v2/voice_lab/WAKE_TEMPO_ONNX.md");
const PROTOCOL: &str = "a1bf4fab2971d89cfea6b72bb317dc956c9ef55764e7ec216c58b1b75d217f37";
const EA3: &str = "7584e56358d37552ebdb1ffc8212f70cf1c4f8d0e87bd4ae3c553edb6c314d3b";
const ORT: &str = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b";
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

fn sha(data: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in digest(&SHA256, data).as_ref() {
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

fn checked(path: &Path, pin: &str, cap: u64) -> Vec<u8> {
    assert_eq!(path.canonicalize().unwrap(), path);
    let meta = path.metadata().unwrap();
    assert!(meta.is_file() && meta.len() <= cap);
    let data = fs::read(path).unwrap();
    assert_eq!(sha(&data), pin);
    data
}

fn assets(root: &Path) -> Value {
    let library = root.join("assets/lib/libonnxruntime.so");
    assert_eq!(
        PathBuf::from(env::var_os("ORT_DYLIB_PATH").unwrap()),
        library
    );
    checked(&library, ORT, 128 << 20);
    let mut pins = serde_json::Map::new();
    for (name, pin) in MODELS {
        let dir = if name == "probe-12.onnx" {
            "assets/review-models"
        } else {
            "assets/models/wakeword"
        };
        checked(&root.join(dir).join(name), pin, 128 << 20);
        pins.insert(name.to_owned(), json!(pin));
    }
    Value::Object(pins)
}

#[derive(Deserialize)]
struct Case {
    id: String,
    sha256: String,
    samples: usize,
    onset: usize,
}

struct Clip {
    pcm: Vec<f32>,
    pin: String,
}

fn selection(root: &Path, pin: &str) -> Vec<Clip> {
    let bank = root.join("ea3-bank-a");
    let data = checked(&bank.join("manifest.jsonl"), EA3, 1 << 20);
    let cases: HashMap<_, _> = std::str::from_utf8(&data)
        .unwrap()
        .lines()
        .map(|line| {
            let row: Case = serde_json::from_str(line).unwrap();
            (row.id.clone(), row)
        })
        .collect();
    assert_eq!(cases.len(), 768);
    assert_eq!(sha(DOC.as_bytes()), PROTOCOL);
    let mut seal = format!("{PROTOCOL}\n{EA3}\n");
    let mut clips = Vec::new();
    for line in DOC.lines().filter_map(|l| l.strip_prefix("RW2 ")) {
        let [pair, voice, condition, shape]: [usize; 4] = line
            .split_ascii_whitespace()
            .map(|v| v.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        for item in [pair, pair + 12] {
            let id = format!("holdout-{}-{item:03}-{condition}", 80 + voice);
            let row = &cases[&id];
            let bytes = checked(&bank.join(format!("{id}.wav")), &row.sha256, 1 << 20);
            let mut wav = hound::WavReader::new(Cursor::new(bytes)).unwrap();
            let spec = wav.spec();
            assert_eq!(
                (
                    spec.channels,
                    spec.sample_rate,
                    spec.bits_per_sample,
                    spec.sample_format
                ),
                (1, 16000, 16, hound::SampleFormat::Int)
            );
            assert_eq!(wav.duration() as usize, row.samples);
            let (start, n, divisor) = match shape {
                0 => (0, 111360, 1),
                1 => (row.onset - 6400, 63999, 1),
                2 => (row.onset + 4800, 48017, 1),
                3 => (row.onset - 2560, 63999, 4),
                4 => (row.onset, 1279, 1),
                5 => (row.onset, 1281, 1),
                6 => (0, 192000, 1),
                _ => unreachable!(),
            };
            assert!(start < row.samples);
            let mut pcm: Vec<_> = wav
                .samples::<i16>()
                .skip(start)
                .take(n)
                .map(|s| f32::from(s.unwrap()) / 32768.0 / divisor as f32)
                .collect();
            pcm.resize(n, 0.0);
            let hash = sha(&pcm.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>());
            writeln!(
                seal,
                "{} {id} {start} {n} {divisor} {} {hash}",
                clips.len(),
                row.sha256
            )
            .unwrap();
            clips.push(Clip { pcm, pin: hash });
        }
    }
    assert_eq!(clips.len(), 64);
    assert_eq!(sha(seal.as_bytes()), pin);
    clips
}

#[derive(Default)]
struct Peak {
    value: f32,
    frame: usize,
}

impl Peak {
    fn see(&mut self, value: f32, frame: usize) {
        assert!((0.0..=1.0).contains(&value));
        if self.frame == 0 || value > self.value {
            self.value = value;
            self.frame = frame;
        }
    }

    fn record(&self) -> Value {
        assert!(self.frame > 0);
        json!([self.value.to_bits(), self.frame])
    }
}

struct Meter {
    engine: OpenWakeWord,
    rate: usize,
    blocks: usize,
    main: Peak,
    probe: Peak,
}

impl Meter {
    fn open(root: &Path, rate: usize) -> Self {
        let mut engine =
            OpenWakeWord::open(&root.join("assets/models/wakeword/nexa.onnx")).unwrap();
        if rate == 10 {
            engine
                .attach_lab_probe(&root.join("assets/review-models/probe-12.onnx"))
                .unwrap();
        }
        Self {
            engine,
            rate,
            blocks: 0,
            main: Peak::default(),
            probe: Peak::default(),
        }
    }
}

impl WakeEngine for &mut Meter {
    fn reset(&mut self) {
        self.engine.reset();
        self.blocks = 0;
        self.main = Peak::default();
        self.probe = Peak::default();
    }

    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        let (main, probe) = self.engine.lab_scores(pcm)?;
        assert_eq!(probe.is_some(), self.rate == 10);
        self.blocks += 1;
        let lead = 30 * self.rate / 10;
        if self.blocks > lead {
            self.main.see(main, self.blocks - lead);
            if let Some(p12) = probe {
                self.probe.see(p12, self.blocks - lead);
            }
        }
        Ok(main)
    }
}

fn run(slot: usize, clip: &Clip, engines: &mut [Meter; 3]) -> Value {
    let n = clip.pcm.len();
    let count = 40 + n.div_ceil(FRAME);
    let mut input = vec![0.0; count * FRAME];
    input[30 * FRAME..30 * FRAME + n].copy_from_slice(&clip.pcm);
    let tick = Instant::now();
    {
        let [original, a, b] = engines;
        let mut bank = WakeBank::new(original, Some([a, b]));
        bank.reset();
        let (blocks, tail) = input.as_chunks::<FRAME>();
        assert!(tail.is_empty());
        for frame in blocks {
            bank.wake_score(frame).unwrap();
            assert!(bank.additional_score().is_some());
        }
    }
    let us = tick.elapsed().as_micros();
    for meter in engines.iter() {
        assert_eq!(meter.blocks, count * meter.rate / 10);
    }
    let [original, a, b] = engines;
    json!({"slot":slot,"n":n,"pcm":clip.pin,"us":us,"scores":[
        original.main.record(), original.probe.record(), a.main.record(), b.main.record()
    ]})
}

#[test]
#[ignore = "fixed synthetic EA3 inputs, pinned local ONNX models and CPU runtime"]
fn synthetic_wake_tempo_onnx() {
    assert_eq!(FRAME, 1280);
    let root = PathBuf::from(env::var_os("NEXA_LAB_ROOT").unwrap());
    assert_eq!(root.canonicalize().unwrap(), root);
    assert!(!root.ancestors().any(|p| p.join(".git").exists()));
    let seal = env::var("NEXA_RW2_SHA").unwrap();
    let clips = selection(&root, &seal);
    let pins = assets(&root);
    init_cpu().unwrap();
    let mut engines = [10, 11, 12].map(|r| Meter::open(&root, r));
    let rows: Vec<_> = clips
        .iter()
        .enumerate()
        .map(|(i, c)| run(i, c, &mut engines))
        .collect();
    assert_eq!(assets(&root), pins);
    let result = json!({"schema":"nexa-rw2-onnx-native-v1","protocol":PROTOCOL,
        "manifest":EA3,"seal":seal,"ort":ORT,"models":pins,"rows":rows});
    println!("\nRW2_ONNX={result}");
}
