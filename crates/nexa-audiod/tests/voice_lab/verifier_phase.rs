//! VP2: shift only the zero padding of the secondary verifier. No detector,
//! oracle, transcript selection, command dispatch or audio device.
use std::fmt::Write as _;
use std::fs;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use serde::Deserialize;

use super::{
    BufRead, FRAME_SAMPLES, Instant, OpenOptions, Parakeet, PathBuf, SHA256, ShadowStt, Value,
    Write, cases_from, digest, env, init_cpu, json,
};

struct Bank {
    split: &'static str,
    manifest: &'static str,
    capture: &'static str,
    // WAVs, published clips of both kinds, verifier clips.
    counts: (usize, usize, usize),
}

// Aggregate pins from ctc_crops.BANKS and VERIFIER_PHASE.md. No per-clip
// data, labels or transcripts enter the choice of input or margins.
const BANKS: [Bank; 3] = [
    Bank {
        split: "tune",
        manifest: "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
        capture: "49b9702d7084bd8908688fd088d037b21afef77481f846909e758492039bf0c2",
        counts: (348, 112, 68),
    },
    Bank {
        split: "guard",
        manifest: "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
        capture: "c1717ee4a2ddf7e0d67efee5ab0408104342424a7be25f8e54bde0a734be396e",
        counts: (576, 185, 88),
    },
    Bank {
        split: "holdout",
        manifest: "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
        capture: "40730cb80a7a65372dcb0d16c74aa9d80d5a4013aeb4acf73c11664589e6fc97",
        counts: (280, 152, 46),
    },
];

fn sha(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in digest(&SHA256, bytes).as_ref() {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

#[derive(Deserialize)]
struct Capture {
    id: String,
    sha256: String,
    frames: usize,
    clips: Vec<Clip>,
}

#[derive(Deserialize)]
struct Clip {
    kind: i32,
    start: usize,
    end: usize,
    shadow: String,
}

struct Crop {
    id: String,
    sha256: String,
    start: usize,
    samples: Vec<f32>,
}

fn crops(
    bank: &Bank,
    cases: impl Iterator<Item = (Value, Vec<f32>)>,
    capture: &[u8],
) -> Result<Vec<Crop>, &'static str> {
    let mut events = capture.lines();
    let mut counts = (0, 0);
    let mut result = Vec::new();
    for (row, pcm) in cases {
        let line = events
            .next()
            .ok_or("missing capture")?
            .map_err(|_| "capture I/O")?;
        let event: Capture = serde_json::from_str(&line).map_err(|_| "invalid capture")?;
        if row["split"] != bank.split
            || row["id"] != event.id
            || row["sha256"] != event.sha256
            || event.frames != pcm.len() / FRAME_SAMPLES
            || event.clips.len() > 1
        {
            return Err("capture mismatch");
        }
        counts.0 += 1;
        let Some(clip) = event.clips.first() else {
            continue;
        };
        counts.1 += 1;
        if !matches!(clip.kind, 1 | 5)
            || clip.start >= clip.end
            || clip.end > pcm.len()
            || !clip.start.is_multiple_of(FRAME_SAMPLES)
            || !clip.end.is_multiple_of(FRAME_SAMPLES)
        {
            return Err("invalid clip");
        }
        if clip.kind == 5 {
            if clip.shadow.trim().is_empty() {
                return Err("missing original verifier");
            }
            result.push(Crop {
                id: event.id,
                sha256: event.sha256,
                start: clip.start,
                samples: pcm[clip.start..clip.end].to_vec(),
            });
        }
    }
    if events.next().is_some() || (counts.0, counts.1, result.len()) != bank.counts {
        return Err("inventory mismatch");
    }
    Ok(result)
}

fn external(path: &Path) -> PathBuf {
    let path = path.canonicalize().unwrap();
    assert!(!path.ancestors().any(|p| p.join(".git").exists()));
    path
}

fn inputs(root: &Path, capture: &Path) -> Vec<Crop> {
    let root = external(root);
    let bank = BANKS.iter().find(|b| root.ends_with(b.split)).unwrap();
    let manifest = fs::read(external(&root.join("manifest.jsonl"))).unwrap();
    assert_eq!(sha(&manifest), bank.manifest);
    let bytes = fs::read(external(capture)).unwrap();
    assert_eq!(sha(&bytes), bank.capture);
    // Only decode WAVs after binding *both* artifacts. Parse those same bytes.
    crops(bank, cases_from(root, manifest.as_slice()), &bytes).unwrap()
}

const PHASES: [(&str, usize); 4] = [
    ("base", 320),
    ("candidate", 280),
    ("control", 240),
    ("repeat", 320),
];

fn read(model: &mut impl ShadowStt, crop: &Crop) -> Value {
    let bytes: Vec<_> = crop.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let reads = PHASES.map(|(name, left_ms)| {
        let before = Instant::now();
        let start = left_ms * FRAME_SAMPLES / 80;
        let mut padded = vec![0.; crop.samples.len() + 8 * FRAME_SAMPLES];
        padded[start..start + crop.samples.len()].copy_from_slice(&crop.samples);
        let text = model.transcribe(&padded).unwrap();
        let latency_ms = before.elapsed().as_secs_f64() * 1000.;
        json!({
            "name": name, "left_ms": left_ms, "right_ms": 640 - left_ms,
            "text": text, "latency_ms": latency_ms,
        })
    });
    // Each pinned WAV has zero or one clip. Reject any other multiplicity
    // before assigning the original zero-based ordinal.
    json!({
        "id": crop.id, "clip": 0, "sha256": crop.sha256,
        "start": crop.start, "end": crop.start + crop.samples.len(),
        "pcm_f32le_sha256": sha(&bytes), "reads": reads,
    })
}

pub(super) fn run() {
    let path = |name| PathBuf::from(env::var_os(name).unwrap());
    let out = path("NEXA_LAB_ASR");
    let out = external(out.parent().unwrap()).join(out.file_name().unwrap());
    assert!(!out.try_exists().unwrap(), "VP2 output already exists");
    let clips = inputs(&path("NEXA_LAB_BANK"), &path("NEXA_LAB_CAPTURE"));
    let models = path("NEXA_LAB_MODELS");
    init_cpu().unwrap();
    let mut model = Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3")).unwrap();
    let mut lines = Vec::new();
    for clip in clips {
        writeln!(lines, "{}", read(&mut model, &clip)).unwrap();
    }
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(out)
        .unwrap();
    output.write_all(&lines).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AudioError;

    fn events() -> Vec<Value> {
        let mut rows: Vec<_> = (0..3)
            .map(|i| {
                json!({
                    "id": format!("tune-{i}"), "sha256": format!("wav-{i}"),
                    "frames": 2, "clips": [],
                })
            })
            .collect();
        rows[1]["clips"] = json!([{"start":0,"end":1280,"kind":1,"shadow":""}]);
        rows[2]["clips"] = json!([{"start":1280,"end":2560,"kind":5,"shadow":"ok"}]);
        rows
    }

    fn select(rows: &[Value]) -> Result<Vec<Crop>, &'static str> {
        let bank = Bank {
            counts: (3, 2, 1),
            ..BANKS[0]
        };
        let cases = (0..3).map(|i| {
            let row = json!({
                "split":"tune", "id":format!("tune-{i}"), "sha256":format!("wav-{i}"),
            });
            let mut pcm = vec![-0.5; 2 * FRAME_SAMPLES];
            pcm[FRAME_SAMPLES] = 0.25;
            pcm[2 * FRAME_SAMPLES - 1] = 0.75;
            (row, pcm)
        });
        let lines = rows
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        crops(&bank, cases, lines.as_bytes())
    }

    #[test]
    fn keeps_every_sample_and_all_four_raw_reads() {
        struct Probe(Vec<Vec<f32>>);

        impl ShadowStt for Probe {
            fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
                let text = [" base ", "", "control", "different"][self.0.len()];
                self.0.push(samples.to_vec());
                Ok(text.to_owned())
            }
        }

        let clips = select(&events()).unwrap();
        assert_eq!(clips.len(), 1);
        let mut model = Probe(Vec::new());
        let row = read(&mut model, &clips[0]);
        assert_eq!(row["id"], "tune-2");
        assert_eq!(row["sha256"], "wav-2");
        assert_eq!(row["clip"], 0);
        assert_eq!(row["start"], 1280);
        assert_eq!(row["end"], 2560);
        let mut pcm = [-0.5_f32; 1280];
        pcm[0] = 0.25;
        pcm[1279] = 0.75;
        let bytes: Vec<_> = pcm.into_iter().flat_map(f32::to_le_bytes).collect();
        assert_eq!(row["pcm_f32le_sha256"], sha(&bytes));
        assert_eq!(row["reads"].as_array().unwrap().len(), 4);
        for (i, (name, left, text)) in [
            ("base", 5120, " base "),
            ("candidate", 4480, ""),
            ("control", 3840, "control"),
            ("repeat", 5120, "different"),
        ]
        .into_iter()
        .enumerate()
        {
            let mut expected = vec![0.; 11520];
            expected[left..left + 1280].copy_from_slice(&pcm);
            assert_eq!(model.0[i], expected);
            let item = &row["reads"][i];
            assert_eq!(item["name"], name);
            assert_eq!(item["left_ms"], left / 16);
            assert_eq!(item["right_ms"], (10240 - left) / 16);
            assert_eq!(item["text"], text);
            assert!(item["latency_ms"].as_f64().unwrap() >= 0.);
        }
    }

    #[test]
    fn rejects_gaps_extra_rows_and_mismatched_primary_even_when_skipped() {
        let mut rows = events();
        assert!(select(&rows[..2]).is_err());
        rows.push(rows[0].clone());
        assert!(select(&rows).is_err());
        rows.pop();
        rows.swap(0, 1);
        assert!(select(&rows).is_err());
        rows.swap(0, 1);
        rows[1]["sha256"] = json!("wav-0");
        assert!(select(&rows).is_err());
    }

    #[test]
    fn rejects_invalid_bounds_kinds_and_incomplete_secondary() {
        for (pointer, value) in [
            ("/id", json!("tune-1")),
            ("/frames", json!(1)),
            ("/clips/0/start", json!(-1)),
            ("/clips/0/start", json!(1280.0)),
            ("/clips/0/start", json!(1281)),
            ("/clips/0/end", json!(1280)),
            ("/clips/0/end", json!(2559)),
            ("/clips/0/end", json!(3840)),
            ("/clips/0/kind", json!(2)),
            ("/clips/0/kind", json!(1)),
            ("/clips/0/shadow", json!("   ")),
            ("/clips", json!([])),
        ] {
            let mut rows = events();
            *rows[2].pointer_mut(pointer).unwrap() = value;
            assert!(select(&rows).is_err(), "{pointer}");
        }
        let mut rows = events();
        let clip = rows[2]["clips"][0].clone();
        rows[2]["clips"] = json!([clip, clip]);
        assert!(select(&rows).is_err());
    }
}
