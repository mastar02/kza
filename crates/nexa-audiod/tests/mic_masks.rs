//! MM1-P. Only pinned synthetic mixtures arrive over stdin, never device audio.
#![cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#![allow(clippy::unwrap_used)]

use std::env;
use std::fmt::Write;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::hw::onnx::{Silero, init_cpu};
use nexa_audiod::traits::VadEngine;
use nexa_proto::v1::{AudioUtterance, ChannelComparison, CommandReviewStatus};
use ring::digest::{Context, SHA256, digest};
use serde_json::{Value, json};

// Include the unmodified projection in this opt-in test only. These are the
// two archive geometry constants referenced from its private parent module.
const MAX_ROWS: usize = 8192;
const MAX_PCM_BYTES: usize = 12 * 16_000 * 4;
#[path = "../../nexa-brain/src/pipeline/review/archive/channels.rs"]
mod channels;

const FRAMES: usize = 87;
const SAMPLES: usize = FRAME_SAMPLES * FRAMES;
const NONE: i32 = i32::MIN;
const INDEX: &str = "35d13cade6c4785c20cee43190e52a296db5acb259c295fef83903a510b3925d";
const INPUTS: [(&str, usize, &str); 3] = [
    (
        "tune",
        174,
        "9620e22655128582c3e0ee125ea446e60b2d0f15c6848a2f28586f3acc34cce2",
    ),
    (
        "guard",
        144,
        "b5918b350edd9b8e579c3c72a38079ff87a43e614a7c47bab5cdd6d153432dda",
    ),
    (
        "holdout",
        70,
        "87870e1a7e8dfd9c5a30d8a2aacdf1c97a1e89d2fe4732df16b884d75203f77b",
    ),
];

fn hex(bytes: &[u8]) -> String {
    let mut result = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(result, "{b:02x}").unwrap();
    }
    result
}

fn sha(bytes: &[u8]) -> String {
    hex(digest(&SHA256, bytes).as_ref())
}

struct Witness {
    pcm: Context,
    probabilities: Context,
    classes: Context,
    ratios: Context,
    ranks: Context,
    near_vad: usize,
    near_cut: usize,
    available: usize,
}

impl Witness {
    fn new() -> Self {
        Self {
            pcm: Context::new(&SHA256),
            probabilities: Context::new(&SHA256),
            classes: Context::new(&SHA256),
            ratios: Context::new(&SHA256),
            ranks: Context::new(&SHA256),
            near_vad: 0,
            near_cut: 0,
            available: 0,
        }
    }
    fn finish(self, rows: usize) -> Value {
        json!({
            "rows":rows,
            "pcm":hex(self.pcm.finish().as_ref()),
            "probabilities":hex(self.probabilities.finish().as_ref()),
            "classes":hex(self.classes.finish().as_ref()),
            "ratios":hex(self.ratios.finish().as_ref()),
            "ranks":hex(self.ranks.finish().as_ref()),
            "near_vad":self.near_vad,
            "near_cut":self.near_cut,
            "available":self.available
        })
    }
}

struct Channel {
    raw: Vec<u8>,
    mono: Vec<f32>,
    energy: Vec<u64>,
    near: u32,
    zero: u32,
    labels: Vec<u8>,
}

impl Channel {
    fn new(samples: &[i16]) -> Self {
        assert!(samples.len().is_multiple_of(FRAME_SAMPLES));
        let energy: Vec<u64> = samples
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .map(|block| {
                block
                    .iter()
                    .map(|s| u64::from(s.unsigned_abs()).pow(2))
                    .sum()
            })
            .collect();
        Self {
            raw: samples.iter().flat_map(|s| s.to_le_bytes()).collect(),
            mono: samples.iter().map(|&s| f32::from(s) / 32768.0).collect(),
            near: samples
                .iter()
                .filter(|s| s.unsigned_abs() >= 32_441)
                .count() as u32,
            zero: energy.iter().filter(|&&e| e == 0).count() as u32,
            energy,
            labels: Vec::new(),
        }
    }

    fn read(
        input: &mut impl Read,
        expected: &Value,
        vad: &mut Silero,
        witness: &mut Witness,
    ) -> Self {
        let mut bytes = vec![0_u8; SAMPLES * 4];
        input.read_exact(&mut bytes).unwrap();
        let mut clipped = 0_u32;
        let samples: Vec<i16> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| {
                let x = f32::from_le_bytes(b);
                assert!(x.is_finite());
                let rounded = (x * 32768.).round_ties_even();
                clipped += u32::from(!(-32768.0..=32767.).contains(&rounded));
                rounded as i16
            })
            .collect();
        let mut channel = Self::new(&samples);
        let pin = sha(&channel.raw);
        assert_eq!(expected["s16le_sha256"], pin);
        assert_eq!(expected["clipped"], clipped);
        witness.pcm.update(pin.as_bytes());
        witness.pcm.update(&clipped.to_le_bytes());
        vad.reset();
        for frame in channel.mono.as_chunks::<FRAME_SAMPLES>().0 {
            let p = vad.speech_probability(frame).unwrap();
            assert!((0.0..=1.0).contains(&p));
            witness.probabilities.update(&p.to_le_bytes());
            // Same strict floor and inclusive speech threshold as Frame::classify.
            witness.near_vad += usize::from((p - 0.2).abs().min((p - 0.5).abs()) <= 1e-5);
            channel.labels.push(if p >= 0.5 {
                b'V'
            } else if p < 0.2 {
                b'B'
            } else {
                b'U'
            });
        }
        witness.classes.update(&channel.labels);
        channel
    }
}

// Independently accumulate S16 powers under one mask and use Brain's own
// validation, display rounding and totals. Keep physical channel order fixed.
fn project(pair: [&Channel; 2], live: usize, mask: &[u8]) -> [i32; 6] {
    let count = |target| mask.iter().filter(|&&v| v == target).count() as u32;
    let voice = count(b'V');
    let background = count(b'B');
    let grouped = |tag| {
        pair.map(|ch| {
            assert_eq!(mask.len(), ch.energy.len());
            ch.energy
                .iter()
                .zip(mask)
                .filter_map(|(&e, &k)| (k == tag).then_some(e))
                .sum::<u64>()
        })
        .to_vec()
    };
    let u = AudioUtterance {
        sample_rate: 16000,
        pcm_f32le: pair[live]
            .mono
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
        channels: Some(ChannelComparison {
            live_channel: Some(live as u32),
            voice_frames: voice,
            background_frames: background,
            energy: pair.map(|c| c.energy.iter().sum()).to_vec(),
            voice_energy: grouped(b'V'),
            background_energy: grouped(b'B'),
            clipped_samples: pair.map(|c| c.near).to_vec(),
            zero_frames: pair.map(|c| c.zero).to_vec(),
        }),
        ..Default::default()
    };
    let validated = channels::Paired::validated(&u).unwrap();
    assert_eq!(validated.live() as usize, live);
    assert!(validated.matches_other(&pair[1 - live].raw));
    let mut status = CommandReviewStatus::default();
    validated.add(&mut status);
    let totals = status.channel_totals.unwrap();
    assert_eq!(
        (totals.voice_frames, totals.background_frames),
        (voice, background)
    );
    let card = validated.card();
    let [x, y] = [0_usize, 1].map(|i| {
        card["power_ratio_db"][i]
            .as_f64()
            .map_or(NONE, |v| (10. * v).round() as i32)
    });
    let (delta, rank) = if voice >= 3 && background >= 3 && x != NONE && y != NONE {
        let difference = x - y;
        let preference = match difference {
            30.. => 1,
            ..=-30 => -1,
            _ => 0,
        };
        (difference, preference)
    } else {
        (NONE, -2)
    };
    [voice as i32, background as i32, x, y, delta, rank]
}

fn observe(row: &Value, input: &mut impl Read, vad: &mut Silero, w: &mut Witness) {
    let views = ["A", "B", "C", "A160"].map(|k| Channel::read(input, &row["views"][k], vad, w));
    let start = row["mixing"]["onset"].as_u64().unwrap() as usize;
    let end = row["mixing"]["end"].as_u64().unwrap() as usize;
    let window: Vec<u8> = (0..SAMPLES)
        .step_by(FRAME_SAMPLES)
        .map(|i| {
            if start <= i && i + FRAME_SAMPLES <= end {
                b'V'
            } else if i + FRAME_SAMPLES <= start || i >= end {
                b'B'
            } else {
                b'U'
            }
        })
        .collect();
    w.classes.update(&window);
    for (a, b) in [(0, 1), (0, 2), (1, 2), (3, 1)] {
        let pair = [&views[a], &views[b]];
        for (live, mask) in [(0, &pair[0].labels), (1, &pair[1].labels), (0, &window)] {
            let result = project(pair, live, mask);
            for value in &result[..4] {
                w.ratios.update(&value.to_le_bytes());
            }
            for value in &result[4..] {
                w.ranks.update(&value.to_le_bytes());
            }
            w.near_cut += usize::from((29..=31).contains(&result[4].unsigned_abs()));
            w.available += usize::from(result[4] != NONE);
        }
    }
}

#[test]
fn mic_mask_vectors() {
    let channel = |high, low, n, total| {
        Channel::new(
            &(0..total)
                .flat_map(|i| std::iter::repeat_n(if i < n { high } else { low }, FRAME_SAMPLES))
                .collect::<Vec<_>>(),
        )
    };
    let a = channel(4096, 256, 3, 12);
    let b = channel(8192, 256, 6, 12);
    assert_eq!(
        project([&a, &b], 1, b"VVVVVVBBBBBB"),
        [6, 6, 211, 301, -90, -1]
    );
    assert_eq!(
        project([&a, &b], 0, b"VVVBBBBBBBBB"),
        [3, 9, 241, 48, 193, 1]
    );
    let flat = channel(10000, 10000, 3, 6);
    for (x, tenths) in [(14044, 29), (14045, 30), (14206, 30), (14207, 31)] {
        let c = channel(x, 10000, 3, 6);
        let rank = i32::from(tenths >= 30);
        assert_eq!(
            project([&c, &flat], 0, b"VVVBBB"),
            [3, 3, tenths, 0, tenths, rank]
        );
        assert_eq!(
            project([&c, &flat], 1, b"BBBVVV"),
            [3, 3, -tenths, 0, -tenths, -rank]
        );
    }
    let silent = channel(0, 100, 3, 6);
    assert_eq!(
        project([&flat, &silent], 0, b"VVVBBB"),
        [3, 3, 0, NONE, NONE, -2]
    );
    assert_eq!(
        project([&flat, &flat], 0, b"VVUBBB"),
        [2, 3, 0, 0, NONE, -2]
    );
}

#[test]
#[ignore = "MM1-P pinned synthetic frames only, no devices"]
fn synthetic_mic_masks() {
    mic_mask_vectors();
    let path = |k| PathBuf::from(env::var_os(k).unwrap());
    let root = path("NEXA_MM1_FOLDER");
    let index = fs::read(root.join("run.json")).unwrap();
    assert_eq!(sha(&index), INDEX);
    let metadata: Value = serde_json::from_slice(&index).unwrap();
    let model = path("NEXA_MM1_MODEL");
    assert_eq!(
        metadata["protocol"]["vad_sha256"],
        sha(&fs::read(&model).unwrap())
    );
    let ort = sha(&fs::read(path("ORT_DYLIB_PATH")).unwrap());
    for (split, _, _) in INPUTS {
        assert_eq!(metadata["banks"][split]["cache_key"]["ort"], ort);
    }
    init_cpu().unwrap();
    let mut vad = Silero::open(&model).unwrap();
    let mut input = io::stdin().lock();
    let mut result = json!({});
    for (split, n, pin) in INPUTS {
        let raw = fs::read_to_string(root.join(format!("{split}.jsonl"))).unwrap();
        assert_eq!(sha(raw.as_bytes()), pin);
        assert_eq!(raw.lines().count(), n);
        let mut witness = Witness::new();
        for line in raw.lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            observe(&row, &mut input, &mut vad, &mut witness);
        }
        result[split] = witness.finish(n);
    }
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    serde_json::to_writer(
        fs::File::create_new(path("NEXA_MM1_RESULT")).unwrap(),
        &result,
    )
    .unwrap();
}
