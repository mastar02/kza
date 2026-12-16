//! The manifest pin is supplied independently by the synthetic producer.
use super::{FRAME_SAMPLES, sha};
use serde::Deserialize;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const SILERO: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";
const PAUSES: [usize; 9] = [0, 240, 400, 480, 560, 640, 720, 800, 960];
const PROFILES: [&str; 3] = ["natural", "soft_return", "far_echo"];
const CATEGORIES: [&str; 12] = [
    "off",
    "on",
    "off",
    "room_on",
    "time",
    "state",
    "phonetic",
    "quote",
    "negated",
    "correction",
    "correction",
    "correction",
];
const COUNT: usize = 4 * CATEGORIES.len() * PAUSES.len() * PROFILES.len();

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    schema: String,
    split: String,
    pub id: String,
    pub sha256: String,
    pub samples: usize,
    voice: usize,
    item: usize,
    profile: String,
    pause_ms: usize,
    onset: usize,
    first_end: usize,
    second_start: usize,
    end: usize,
    request: bool,
    category: String,
}

fn valid_pin(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

impl Case {
    fn valid(&self, index: usize) -> bool {
        let block = index / PROFILES.len();
        let speaker_item = block / PAUSES.len();
        let item = speaker_item % CATEGORIES.len();
        index < COUNT
            && self.id == format!("tune-ea2-{index:04}")
            && self.schema == "nexa-synthetic-v1"
            && self.split == "tune"
            && valid_pin(&self.sha256)
            && self.voice == speaker_item / CATEGORIES.len()
            && self.item == item
            && self.request == (item < 6)
            && self.category == CATEGORIES[item]
            && self.pause_ms == PAUSES[block % PAUSES.len()]
            && self.profile == PROFILES[index % PROFILES.len()]
            && self.samples <= 4 * 1024 * 1024
            && self.samples.is_multiple_of(FRAME_SAMPLES)
            && self.onset >= 32 * FRAME_SAMPLES
            && self.onset < self.first_end
            && self.first_end <= self.second_start
            && self.second_start < self.end
            && self.end <= self.samples
            && self.samples - self.end >= 40 * FRAME_SAMPLES
            && self.second_start - self.first_end == self.pause_ms * 16
    }

    pub(super) fn pulse_end(&self) -> usize {
        (self.onset + 6400).div_ceil(FRAME_SAMPLES) * FRAME_SAMPLES
    }
}

fn parse(data: &[u8]) -> Vec<Case> {
    let lines = data.strip_suffix(b"\n").unwrap().split(|&b| b == b'\n');
    let mut cases = Vec::with_capacity(COUNT);
    for (index, line) in lines.enumerate() {
        assert!(
            line.starts_with(b"{")
                && line.ends_with(b"}")
                && !line.iter().any(u8::is_ascii_whitespace)
        );
        let case: Case =
            serde_json::from_slice(line).unwrap_or_else(|_| panic!("invalid EA2 record {index}"));
        assert!(case.valid(index), "inconsistent EA2 record {index}");
        cases.push(case);
    }
    assert_eq!(cases.len(), COUNT);
    cases
}

fn canonical(path: &Path) {
    assert!(path.is_absolute() && path.canonicalize().unwrap() == path);
}

fn read(path: &Path, cap: usize, pin: &str) -> Vec<u8> {
    canonical(path);
    let info = fs::symlink_metadata(path).unwrap();
    assert!(info.is_file() && info.nlink() == 1 && info.len() <= cap as u64);
    let mut bytes = Vec::with_capacity(info.len() as usize);
    File::open(path)
        .unwrap()
        .take(cap as u64 + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() == info.len() as usize && sha(&bytes) == pin);
    bytes
}

fn decode(wav: &[u8], samples: usize) -> Arc<[f32]> {
    // Exactly the producer's canonical 44-byte RIFF mono 16 kHz S16LE format.
    assert_eq!(wav.len(), 44 + samples * 2);
    assert!(&wav[..4] == b"RIFF" && wav[4..8] == (wav.len() as u32 - 8).to_le_bytes());
    assert!(&wav[8..16] == b"WAVEfmt " && &wav[36..40] == b"data");
    assert!(wav[16..20] == 16u32.to_le_bytes()); // fmt chunk size
    assert!(wav[20..24] == [1, 0, 1, 0]); // integer PCM, mono
    assert!(wav[24..28] == 16000u32.to_le_bytes());
    assert!(wav[28..32] == 32000u32.to_le_bytes());
    assert!(wav[32..36] == [2, 0, 16, 0]); // two bytes, 16 bits
    assert!(wav[40..44] == (samples as u32 * 2).to_le_bytes());
    let pcm: Arc<[f32]> = wav[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect();
    let (frames, remainder) = pcm.as_chunks::<FRAME_SAMPLES>();
    assert!(remainder.is_empty() && !frames.is_empty());
    assert!(frames.iter().all(|frame| frame.iter().any(|&x| x != 0.0)));
    pcm
}

pub(super) struct Bank {
    dir: PathBuf,
    pin: String,
    pub model: PathBuf,
    pub cases: Vec<Case>,
    out: PathBuf,
}

impl Bank {
    pub(super) fn from_env() -> Self {
        let root = PathBuf::from(env::var_os("NEXA_EA_ROOT").unwrap());
        canonical(&root);
        assert!(root.is_dir() && !root.ancestors().any(|p| p.join(".git").exists()));
        let child = |key| {
            let p = PathBuf::from(env::var_os(key).unwrap());
            assert!(p.parent() == Some(root.as_path()));
            assert!(p.file_name().unwrap().to_str().unwrap().starts_with("ea2-"));
            p
        };
        let dir = child("NEXA_EA_BANK");
        canonical(&dir);
        let out = child("NEXA_EA_OUT");
        assert!(out.extension().is_some_and(|ext| ext == "jsonl"));
        assert!(!out.try_exists().unwrap());
        let pin = env::var("NEXA_EA_PIN").unwrap();
        assert!(valid_pin(&pin));
        let model = root.join("assets/models/vad/silero_vad.onnx");
        let cases = parse(&read(&dir.join("manifest.jsonl"), COUNT * 1024, &pin));
        let bank = Self {
            dir,
            pin,
            model,
            cases,
            out,
        };
        bank.check_count();
        bank.check_model();
        bank
    }

    fn check_count(&self) {
        assert_eq!(fs::read_dir(&self.dir).unwrap().count(), COUNT + 1);
    }

    pub(super) fn check_model(&self) {
        read(&self.model, 16 * 1024 * 1024, SILERO);
    }

    fn bytes(&self, case: &Case) -> Vec<u8> {
        read(
            &self.dir.join(format!("{}.wav", case.id)),
            44 + case.samples * 2,
            &case.sha256,
        )
    }

    pub(super) fn wave(&self, case: &Case) -> Arc<[f32]> {
        decode(&self.bytes(case), case.samples)
    }

    pub(super) fn publish(&self, rows: &[u8]) {
        self.check_model();
        self.check_count();
        read(&self.dir.join("manifest.jsonl"), COUNT * 1024, &self.pin);
        for case in &self.cases {
            self.bytes(case);
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&self.out)
            .unwrap();
        file.write_all(rows).unwrap();
        file.sync_all().unwrap();
        assert!(read(&self.out, rows.len(), &sha(rows)) == rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn grid_order_gaps_pulse_and_rejected_fields() {
        let n = FRAME_SAMPLES;
        let mut row = json!({
            "id":"tune-ea2-0000", "schema":"nexa-synthetic-v1", "split":"tune",
            "sha256": "1".repeat(64), "samples":88*n,
            "voice":0, "item":0, "category":"off", "request":true,
            "profile":"natural", "pause_ms":0, "onset":32*n,
            "first_end":40*n, "second_start":40*n, "end":48*n,
        });
        let mut c: Case = serde_json::from_value(row.clone()).unwrap();
        assert!(c.valid(0) && !c.valid(1));
        assert_eq!(c.pulse_end(), 37 * n);
        c.onset += 1;
        assert!(c.valid(0));
        assert_eq!(c.pulse_end(), 38 * n);
        c.second_start += 1;
        assert!(!c.valid(0));
        c.second_start -= 1;
        c.samples -= n;
        assert!(!c.valid(0));
        row["text"] = json!("synthetic");
        assert!(serde_json::from_value::<Case>(row).is_err());
    }

    #[test]
    fn full_nested_grid_with_lf_and_no_permutation() {
        let mut data = Vec::new();
        let mut index = 0;
        let mut first_len = 0;
        for voice in 0..4 {
            for (item, category) in CATEGORIES.iter().enumerate() {
                for pause_ms in PAUSES {
                    for profile in PROFILES {
                        let row = json!({
                            "id":format!("tune-ea2-{index:04}"), "schema":"nexa-synthetic-v1", "split":"tune",
                            "sha256": "a".repeat(64), "samples":100*FRAME_SAMPLES,
                            "voice":voice, "item":item, "category":category, "request":item<6,
                            "profile":profile, "pause_ms":pause_ms, "onset":32*FRAME_SAMPLES,
                            "first_end":40*FRAME_SAMPLES, "second_start":40*FRAME_SAMPLES + 16*pause_ms,
                            "end":60*FRAME_SAMPLES,
                        });
                        serde_json::to_writer(&mut data, &row).unwrap();
                        data.push(b'\n');
                        if index == 0 {
                            first_len = data.len();
                        }
                        index += 1;
                    }
                }
            }
        }
        assert_eq!(parse(&data).len(), 1296);
        assert!(std::panic::catch_unwind(|| parse(&data[..first_len])).is_err());
        assert!(std::panic::catch_unwind(|| parse(&data[first_len..])).is_err());
    }

    #[test]
    fn canonical_wave_and_digital_blanks() {
        let mut out = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut out, spec).unwrap();
        for i in 0..FRAME_SAMPLES {
            writer
                .write_sample(if i == 0 { i16::MIN } else { i16::MAX })
                .unwrap();
        }
        writer.finalize().unwrap();
        let mut wav = out.into_inner();
        let pcm = decode(&wav, FRAME_SAMPLES);
        assert_eq!(pcm[0], -1.0);
        assert_eq!(pcm[FRAME_SAMPLES - 1], 32767.0 / 32768.0);
        wav[44..].fill(0);
        assert!(std::panic::catch_unwind(|| decode(&wav, FRAME_SAMPLES)).is_err());
        wav[44] = 1;
        wav[24] = 0;
        assert!(std::panic::catch_unwind(|| decode(&wav, FRAME_SAMPLES)).is_err());
    }
}
