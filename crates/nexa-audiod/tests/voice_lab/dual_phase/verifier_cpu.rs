//! VT1. Replay the already published secondary intervals, not a new
//! selection. One CPU model and one execution order per isolated process.
use super::*;
use ring::digest::Context;

#[path = "verifier_cpu/bursts.rs"]
mod bursts;
#[path = "verifier_cpu/room_load.rs"]
pub(crate) mod room_load;

const CAPTURE: &str = "sfw2-rc52sf2n1a-forward-single.jsonl";
const PIN: &str = "51e5dc0f60afd4d542e96c816ddf3566f45b826a25325a362c1d256683e9fb5f";
const CLIPS: usize = 129;
const PAD: usize = 4 * FRAME_SAMPLES; // 320 ms on each side, as in SharedShadow.

// The same full-precision export as tdt_engine.FILES, including provenance.
const WEIGHTS: [(&str, &str); 6] = [
    (
        "config.json",
        "666903c76b9798caf2c210afd4f6cd60b08a8dbf9800ec8d7a3bc0d2148ac466",
    ),
    (
        "decoder_joint-model.onnx",
        "e978ddf6688527182c10fde2eb4b83068421648985ef23f7a86be732be8706c1",
    ),
    (
        "encoder-model.onnx",
        "98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1",
    ),
    (
        "encoder-model.onnx.data",
        "9a22d372c51455c34f13405da2520baefb7125bd16981397561423ed32d24f36",
    ),
    (
        "nemo128.onnx",
        "95afc3b529db4f84e038461d7d02e090c5aa2d28c68bc6c83f4255a9b3562f60",
    ),
    (
        "vocab.txt",
        "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    ),
];

fn weight(path: &Path, pin: &str) {
    let (mut file, len) = bounded(path, 4 << 30);
    let mut hash = Context::new(&SHA256);
    let mut buf = vec![0; 1 << 20];
    let mut count = 0;
    loop {
        let n = file.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        count += n as u64;
    }
    assert!(
        count == len && hex(hash.finish().as_ref()) == pin,
        "VT1 model drift"
    );
}

fn inputs(root: &Path, verifier: &Path) -> Vec<u8> {
    assets(root);
    for (name, pin) in WEIGHTS {
        weight(&verifier.join(name), pin);
    }
    checked(&root.join(CAPTURE), PIN, 64 << 20)
}

fn output(root: &Path, out: &Path) -> (u64, u64) {
    destination_for(root, out, "vp3-")
}

fn destination_for(root: &Path, out: &Path, prefix: &str) -> (u64, u64) {
    let identity = private(root);
    let name = out.file_name().unwrap().to_str().unwrap();
    let label = name
        .strip_prefix(prefix)
        .and_then(|s| s.strip_suffix(".jsonl"))
        .unwrap();
    assert!(
        !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    );
    assert!(out.as_os_str() == root.join(name).as_os_str() && missing(out));
    identity
}

#[derive(Deserialize)]
struct Capture {
    id: String,
    sha256: String,
    phase_arm: String,
    frames: usize,
    threshold: f32,
    clips: Vec<Clip>,
}

#[derive(Deserialize)]
struct Clip {
    kind: u8,
    start: usize,
    end: usize,
    shadow: String,
}

struct Crop {
    id: String,
    clip: usize,
    start: usize,
    end: usize,
    padded: Vec<f32>,
}

fn select(
    cases: &[Case],
    capture: &[u8],
    mut load: impl FnMut(&Case) -> Arc<[f32]>,
) -> Result<Vec<Crop>, &'static str> {
    let mut lines = capture
        .strip_suffix(b"\n")
        .ok_or("incomplete capture")?
        .split(|&b| b == b'\n');
    let mut crops = Vec::new();
    for case in cases {
        let line = lines.next().ok_or("missing case")?;
        let row: Capture = serde_json::from_slice(line).map_err(|_| "capture format")?;
        if row.phase_arm != "single"
            || row.threshold != 0.40
            || row.id != case.id
            || row.sha256 != case.sha256
            || row.frames != case.samples / FRAME_SAMPLES
        {
            return Err("capture identity");
        }
        // Verify even waves with no detection, including their exact PCM length.
        let pcm = load(case);
        if pcm.len() != case.samples {
            return Err("wave length");
        }
        for (clip, entry) in row.clips.into_iter().enumerate() {
            let Clip {
                kind,
                start,
                end,
                shadow,
            } = entry;
            if start >= end
                || end > pcm.len()
                || !start.is_multiple_of(FRAME_SAMPLES)
                || !end.is_multiple_of(FRAME_SAMPLES)
            {
                return Err("interval");
            }
            match kind {
                1 if shadow.is_empty() => continue,
                5 if !shadow.trim().is_empty() => {}
                _ => return Err("verifier identity"),
            }
            let mut padded = vec![0.; end - start + 2 * PAD];
            padded[PAD..PAD + (end - start)].copy_from_slice(&pcm[start..end]);
            crops.push(Crop {
                id: row.id.clone(),
                clip,
                start,
                end,
                padded,
            });
        }
    }
    if lines.next().is_some() {
        return Err("extra case");
    }
    Ok(crops)
}

fn measure(
    model: &mut impl ShadowStt,
    mut crops: Vec<Crop>,
    threads: usize,
    reverse: bool,
) -> Result<Vec<u8>, AudioError> {
    // One fixed, unmeasured warm-up, even for a reverse-order pass.
    model.transcribe(&crops.first().ok_or(AudioError::Rejected)?.padded)?;
    if reverse {
        crops.reverse();
    }
    let mut rows = Vec::new();
    for crop in crops {
        let start = Instant::now();
        let result = model.transcribe(&crop.padded);
        let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap();
        let text = result?;
        let row = json!({
            "id": crop.id, "clip": crop.clip, "start": crop.start, "end": crop.end,
            "threads": threads, "reverse": reverse, "text": text, "elapsed_ns": elapsed_ns,
        });
        writeln!(rows, "{row}")?;
    }
    Ok(rows)
}

fn settings(threads: &str, reverse: Option<&std::ffi::OsStr>) -> Option<(usize, bool)> {
    let threads = match threads {
        "1" => 1,
        "2" => 2,
        "4" => 4,
        _ => return None,
    };
    let reverse = match reverse {
        None => false,
        Some(v) if v == "1" => true,
        _ => return None,
    };
    Some((threads, reverse))
}

pub(crate) fn run() {
    replay(false);
}

pub(crate) fn run_bursts() {
    replay(true);
}

fn replay(burst: bool) {
    assert!(!env::vars_os().any(|(key, _)| key.as_bytes().starts_with(b"NEXA_LAB_")));
    let (name, other) = if burst {
        ("VT2", b"NEXA_VP3_")
    } else {
        ("VP3", b"NEXA_VT2_")
    };
    assert!(!env::vars_os().any(|(key, _)| key.as_bytes().starts_with(other)));
    let root = PathBuf::from(env::var_os(format!("NEXA_{name}_ROOT")).unwrap());
    let out = PathBuf::from(env::var_os(format!("NEXA_{name}_OUT")).unwrap());
    let (threads, reverse) = settings(
        &env::var(format!("NEXA_{name}_THREADS")).unwrap(),
        env::var_os(format!("NEXA_{name}_REVERSE")).as_deref(),
    )
    .unwrap();
    let check = || {
        if burst {
            destination_for(&root, &out, "vt2-")
        } else {
            output(&root, &out)
        }
    };
    let identity = check();
    let bank = root.join("ma1-bank-a");
    let source = private(&bank);
    let cases = inventory(&bank);
    let verifier = root.join("assets/models/stt/nemo-parakeet-tdt-0.6b-v3");
    let crops = select(&cases, &inputs(&root, &verifier), |case| wave(&bank, case)).unwrap();
    assert_eq!(crops.len(), CLIPS);
    init_cpu().unwrap();
    let data = {
        let mut model = Parakeet::lab_encoder_threads(&verifier, threads).unwrap();
        if burst {
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap()
                .block_on(bursts::measure(model, crops, threads, reverse))
                .unwrap()
        } else {
            measure(&mut model, crops, threads, reverse).unwrap()
        }
    };
    assert_eq!(
        std::str::from_utf8(&data).unwrap().lines().count(),
        if burst { CLIPS + 3 } else { CLIPS }
    );

    assert_eq!(check(), identity);
    let mut tmp = tempfile::NamedTempFile::new_in(&root).unwrap();
    assert_eq!(tmp.as_file().metadata().unwrap().mode() & 0o777, 0o600);
    tmp.write_all(&data).unwrap();
    tmp.as_file().sync_all().unwrap();
    inputs(&root, &verifier);
    recheck(&bank, source);
    assert_eq!(check(), identity);
    tmp.persist_noclobber(out).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn fixture() -> (Vec<Case>, Vec<Value>) {
        let cases: Vec<_> = (0..3)
            .map(|i| Case {
                id: format!("c{i}"),
                sha256: format!("wav{i}"),
                samples: 4 * FRAME_SAMPLES,
            })
            .collect();
        let mut rows: Vec<_> = cases
            .iter()
            .map(|c| {
                json!({
                    "id": c.id, "sha256": c.sha256, "frames": 4, "threshold": 0.40_f32,
                    "phase_arm": "single", "clips": [],
                })
            })
            .collect();
        rows[0]["clips"] = json!([
            {"start": 0, "end": 1280, "kind": 1, "shadow": ""},
            {"start": 1280, "end": 3840, "kind": 5, "shadow": "original"},
        ]);
        rows[2]["clips"] = json!([
            {"start": 0, "end": 1280, "kind": 5, "shadow": "otro"},
            {"start": 2560, "end": 5120, "kind": 5, "shadow": "fin"},
        ]);
        (cases, rows)
    }

    fn encode(rows: &[Value]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for row in rows {
            writeln!(bytes, "{row}").unwrap();
        }
        bytes
    }

    fn signal(_: &Case) -> Arc<[f32]> {
        (0..4 * FRAME_SAMPLES)
            .map(|i| (i + 1) as f32 / 8192.)
            .collect()
    }

    fn selected() -> Vec<Crop> {
        let (cases, rows) = fixture();
        let mut opened = 0;
        let clips = select(&cases, &encode(&rows), |case| {
            opened += 1;
            signal(case)
        })
        .unwrap();
        assert_eq!(opened, 3);
        clips
    }

    #[derive(Default)]
    struct Tap {
        starts: Vec<usize>,
        fail: Option<usize>,
    }

    impl ShadowStt for Tap {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
            let pad = 5120;
            let end = samples.len() - pad;
            assert!(
                samples[..pad]
                    .iter()
                    .chain(&samples[end..])
                    .all(|v| v.to_bits() == 0)
            );
            let start = (samples[pad] * 8192.) as usize - 1;
            self.starts.push(start);
            for (i, x) in samples[pad..end].iter().enumerate() {
                assert_eq!(*x, (start + i + 1) as f32 / 8192.);
            }
            let n = self.starts.len();
            if self.fail == Some(n) {
                return Err(AudioError::Rejected);
            }
            Ok(format!(" lectura {n}\n"))
        }
    }

    #[test]
    fn unmeasured_warmup_is_fixed_and_reversal_keeps_clip_ordinals_and_exact_text() {
        for reverse in [false, true] {
            let mut tap = Tap::default();
            let crops = selected();
            assert_eq!(crops.len(), 3);
            for (crop, length) in crops.iter().zip([2560, 1280, 2560]) {
                assert_eq!(crop.padded.len(), 2 * 5120 + length);
            }
            let bytes = measure(&mut tap, crops, 2, reverse).unwrap();
            let mut expected: [(&str, usize, usize, usize); 3] = [
                ("c0", 1, 1280, 3840),
                ("c2", 0, 0, 1280),
                ("c2", 1, 2560, 5120),
            ];
            if reverse {
                expected.reverse();
            }
            assert_eq!(
                tap.starts,
                [1280, expected[0].2, expected[1].2, expected[2].2]
            );
            let mut lines = std::str::from_utf8(&bytes).unwrap().lines();
            for (n, (id, clip, start, end)) in expected.into_iter().enumerate() {
                let mut row: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
                assert!(
                    row.as_object_mut()
                        .unwrap()
                        .remove("elapsed_ns")
                        .unwrap()
                        .is_u64()
                );
                assert_eq!(
                    row,
                    json!({
                        "id": id, "clip":clip, "start":start, "end":end, "threads":2,
                        "reverse":reverse, "text": format!(" lectura {}\n",n+2),
                    })
                );
            }
            assert!(lines.next().is_none());
        }
    }

    #[test]
    fn no_partial_result_on_warmup_or_any_inference_failure() {
        for fail in 1..=4 {
            let mut tap = Tap {
                fail: Some(fail),
                ..Tap::default()
            };
            assert!(measure(&mut tap, selected(), 1, false).is_err());
            assert_eq!(tap.starts.len(), fail);
        }
        let mut tap = Tap::default();
        assert!(measure(&mut tap, Vec::new(), 4, true).is_err());
        assert!(tap.starts.is_empty());
    }

    #[test]
    fn reject_wrong_source_order_unverified_secondary_or_damaged_geometry() {
        let (cases, rows) = fixture();
        for (path, bad, reason) in [
            ("/0/sha256", json!("wav1"), "capture identity"),
            ("/1/id", json!("c2"), "capture identity"),
            ("/2/phase_arm", json!("dual"), "capture identity"),
            ("/0/threshold", json!(0.41), "capture identity"),
            ("/0/frames", json!(3), "capture identity"),
            ("/0/clips/1/kind", json!(3), "verifier identity"),
            ("/0/clips/0/shadow", json!("wrong"), "verifier identity"),
            ("/0/clips/1/shadow", json!("  "), "verifier identity"),
            ("/0/clips/1/start", json!(1281), "interval"),
            ("/0/clips/1/end", json!(1280), "interval"),
            ("/0/clips/1/end", json!(6400), "interval"),
            ("/0/clips/0/end", json!(1279), "interval"),
            ("/2/clips/0/kind", json!(true), "capture format"),
        ] {
            let mut changed = Value::Array(rows.clone());
            *changed.pointer_mut(path).unwrap() = bad;
            assert_eq!(
                select(&cases, &encode(changed.as_array().unwrap()), signal).err(),
                Some(reason)
            );
        }
        let data = encode(&rows);
        assert_eq!(
            select(&cases, &data[..data.len() - 1], signal).err(),
            Some("incomplete capture")
        );
        assert_eq!(
            select(&cases, &encode(&rows[..2]), signal).err(),
            Some("missing case")
        );
        assert_eq!(select(&cases[..2], &data, signal).err(), Some("extra case"));
        assert_eq!(
            select(&cases, &data, |_| Arc::from([0.])).err(),
            Some("wave length")
        );
        let mut reversed = rows;
        reversed.reverse();
        assert_eq!(
            select(&cases, &encode(&reversed), signal).err(),
            Some("capture identity")
        );
    }

    #[test]
    fn require_one_exact_encoder_setting_and_one_order() {
        use std::ffi::OsStr;
        for (arg, n) in [("1", 1), ("2", 2), ("4", 4)] {
            assert_eq!(settings(arg, None), Some((n, false)));
            assert_eq!(settings(arg, Some(OsStr::new("1"))), Some((n, true)));
        }
        for arg in ["", "0", "01", " 2", "3", "8", "+4"] {
            assert_eq!(settings(arg, None), None);
            assert_eq!(settings("1", Some(OsStr::new(arg))), None);
        }
    }

    #[test]
    fn weights_stream_across_chunks_and_output_cannot_replace_a_source() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let source = root.join("fixture");
        let mut bytes = vec![1u8; (1 << 20) + 1];
        let pin = sha(&bytes);
        fs::write(&source, &bytes).unwrap();
        weight(&source, &pin);
        *bytes.last_mut().unwrap() = 2;
        fs::write(&source, &bytes).unwrap();
        assert!(std::panic::catch_unwind(|| weight(&source, &pin)).is_err());
        let out = root.join("vp3-pass1.jsonl");
        output(&root, &out);
        let rejects = |p: &Path| std::panic::catch_unwind(|| output(&root, p)).is_err();
        assert!(rejects(&root.join(CAPTURE)));
        assert!(rejects(&root.join("nested/vp3-pass1.jsonl")));
        assert!(rejects(&root.join("vp3-.jsonl")));
        symlink(&source, &out).unwrap();
        assert!(rejects(&out));
        assert_eq!(fs::read(source).unwrap(), bytes);
    }
}
