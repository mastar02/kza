//! The ignored test independently authenticates the three synthetic cache
//! files before deriving paths from them. No generic audio input is accepted.
use super::{FRAME_SAMPLES, PREFIX, sha};
use nexa_audiod::dsp::frame_rms;
use serde::Deserialize;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

pub(super) const BANKS: [(&str, &str, usize); 3] = [
    (
        "tune",
        "bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246",
        348,
    ),
    (
        "guard",
        "dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde",
        576,
    ),
    (
        "holdout",
        "567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae",
        280,
    ),
];

#[derive(Deserialize)]
pub(super) struct Plan {
    pub schema: String,
    pub rows: Vec<Row>,
}

#[derive(Deserialize)]
pub(super) struct Row {
    pub id: String,
    pub split: String,
    wav: String,
    pcm: String,
    extended: String,
    frames: usize,
    first: Option<usize>,
    onset: usize,
    pub natural: String,
    pub slots: Vec<Slot>,
}

#[derive(Deserialize)]
pub(super) struct Slot {
    pub gap: usize,
    pub p: Option<usize>,
    pub served: Option<String>,
    why: String,
}

#[derive(Deserialize)]
struct Archive {
    bank: Bank,
}

#[derive(Deserialize)]
struct Bank {
    waves: Vec<Record>,
}

#[derive(Deserialize)]
pub(super) struct Record {
    signal: Signal,
    scores: Vec<Score>,
}

#[derive(Deserialize)]
struct Signal {
    id: String,
    wav: String,
    pcm: String,
    frames: Vec<String>,
}

#[derive(Deserialize, Clone, Copy, Default)]
pub(super) struct Score {
    pub vad: u32,
    pub primary: u32,
}

#[derive(Clone)]
pub(super) struct Wave {
    pub pcm: Arc<[f32]>,
    pub scores: Arc<[Score]>,
}

pub(super) fn external(path: &Path) {
    assert!(path.is_absolute() && !path.ancestors().any(|p| p.join(".git").exists()));
    assert_eq!(path, path.canonicalize().unwrap(), "noncanonical path");
}

pub(super) fn read(path: &Path, pin: &str) -> Vec<u8> {
    external(path);
    let raw = std::fs::read(path).unwrap();
    assert_eq!(sha(&raw), pin);
    raw
}

pub(super) fn records(root: &Path, split: &str, pin: &str, count: usize) -> Vec<Record> {
    let path = root.join(format!("rc24b-cache-{split}/inference.json"));
    let cache: Archive = serde_json::from_slice(&read(&path, pin)).unwrap();
    assert_eq!(cache.bank.waves.len(), count);
    cache.bank.waves
}

impl Record {
    pub(super) fn load(self, root: &Path, split: &str, row: &Row) -> Wave {
        let s = self.signal;
        assert_eq!(row.split, split);
        assert!(s.id.starts_with(&format!("{split}-")));
        assert!(s.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
        assert_eq!(s.id, row.id);
        assert_eq!(s.wav, row.wav);
        assert_eq!(s.pcm, row.pcm);
        let raw = read(&root.join(split).join(format!("{}.wav", s.id)), &s.wav);
        let mut wav = hound::WavReader::new(Cursor::new(raw)).unwrap();
        let spec = wav.spec();
        assert_eq!(
            (
                spec.channels,
                spec.bits_per_sample,
                spec.sample_rate,
                spec.sample_format
            ),
            (1, 16, 16000, hound::SampleFormat::Int)
        );
        let mut pcm = vec![0.001_f32; PREFIX * FRAME_SAMPLES];
        pcm.extend(wav.samples::<i16>().map(|s| f32::from(s.unwrap()) / 32768.));
        let bytes = pcm
            .iter()
            .map(|s| s.to_le_bytes())
            .collect::<Vec<_>>()
            .into_flattened();
        let original = &bytes[PREFIX * FRAME_SAMPLES * 4..];
        assert_eq!(original.len(), row.frames * FRAME_SAMPLES * 4);
        assert_eq!(sha(original), s.pcm);
        assert_eq!(sha(&bytes), row.extended);
        assert_eq!(s.frames.len(), row.frames);
        assert_eq!(self.scores.len(), row.frames);
        for (frame, pin) in original
            .as_chunks::<{ FRAME_SAMPLES * 4 }>()
            .0
            .iter()
            .zip(&s.frames)
        {
            assert_eq!(sha(frame), *pin);
        }
        let first = self
            .scores
            .iter()
            .position(|t| f32::from_bits(t.primary) >= 0.40);
        assert_eq!(first, row.first);
        let mut scores = vec![Score::default(); PREFIX];
        scores.extend(self.scores);
        assert_eq!(row.slots.len(), 5);
        for (gap, slot) in (31..=35).zip(&row.slots) {
            assert_eq!(slot.gap, gap);
            let target = first.map(|n| n + PREFIX - gap);
            assert_eq!(slot.p, target);
            let why = match target {
                None => "no_crossing",
                Some(p) if (p + 1) * FRAME_SAMPLES > row.onset + PREFIX * FRAME_SAMPLES => {
                    "after_onset"
                }
                Some(p)
                    if scores[p - 24..=p]
                        .iter()
                        .any(|s| f32::from_bits(s.vad) >= 0.1) =>
                {
                    "prior_vad"
                }
                Some(p)
                    if (p - 24..=p).any(|i| {
                        frame_rms(&pcm[i * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES]) > 0.002
                    }) =>
                {
                    "prior_energy"
                }
                Some(p) if p < PREFIX => "prefix",
                Some(_) => "wav",
            };
            assert_eq!(slot.why, why);
            assert_eq!(slot.served.is_some(), matches!(why, "prefix" | "wav"));
        }
        Wave {
            pcm: pcm.into(),
            scores: scores.into(),
        }
    }
}
