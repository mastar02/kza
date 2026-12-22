//! WK554. Screen two independent, unresampled OWW clocks on sealed BA1 only.
//! No continuation at EOF, VAD, recognition, publication or actuation.
#![cfg(unix)]
#![allow(clippy::unwrap_used)]

use nexa_audiod::{dsp::FRAME_SAMPLES as FRAME, traits::WakeEngine};
use ring::digest::{Context, SHA256, digest};
use rustix::{fs::OFlags, process::geteuid};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const HALF: usize = 640;
const _: () = assert!(FRAME == HALF * 2);

#[derive(Deserialize)]
struct Case {
    id: String,
    sha256: String,
    samples: usize,
}

// Indices use the zero-based source clock, not a shifted annotation clock.
// A crossing is every qualifying frame, including adjacent hits.
#[derive(Serialize)]
struct Row<'a> {
    id: &'a str,
    sha256: &'a str,
    samples: usize,
    primary40: Vec<usize>,
    shifted40: Vec<usize>,
    shifted60: Vec<usize>,
    trace_sha256: String,
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn measure<'a>(case: &'a Case, pcm: &[f32], models: &mut [impl WakeEngine; 2]) -> Row<'a> {
    let (frames, rest) = pcm.as_chunks::<FRAME>();
    assert!(!frames.is_empty() && rest.is_empty() && pcm.len() == case.samples);
    let [primary, shifted] = models;
    primary.reset();
    shifted.reset();
    let mut delayed = [0.0; FRAME];
    let mut trace = Context::new(&SHA256);
    let mut row = Row {
        id: &case.id,
        sha256: &case.sha256,
        samples: pcm.len(),
        primary40: vec![],
        shifted40: vec![],
        shifted60: vec![],
        trace_sha256: String::new(),
    };
    for (i, frame) in frames.iter().enumerate() {
        delayed[HALF..].copy_from_slice(&frame[..HALF]);
        let p = primary.wake_score(frame).unwrap();
        let s = shifted.wake_score(&delayed).unwrap();
        // Exactly two little-endian f32s per source frame, primary first.
        for score in [p, s] {
            assert!((0.0..=1.0).contains(&score), "invalid probability");
            trace.update(&score.to_le_bytes());
        }
        if p >= 0.40 {
            row.primary40.push(i);
        }
        if s >= 0.40 {
            row.shifted40.push(i);
        }
        if s >= 0.60 {
            row.shifted60.push(i);
        }
        delayed[..HALF].copy_from_slice(&frame[HALF..]);
    }
    row.trace_sha256 = hex(trace.finish().as_ref());
    row
}

// FJ1 manifest order. Only the runtime and three OWW assets from SF-W1.
const BANKS: [(&str, usize, &str); 3] = [
    (
        "tune",
        348,
        "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
    ),
    (
        "holdout",
        280,
        "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
    ),
    (
        "guard",
        576,
        "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
    ),
];
const ASSETS: [(&str, &str); 4] = [
    (
        "lib/libonnxruntime.so",
        "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b",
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
    let stamp = |m: fs::Metadata| {
        assert!(m.is_file() && m.uid() == geteuid().as_raw() && m.nlink() == 1);
        assert!((1..=cap).contains(&m.len()));
        (m.dev(), m.ino(), m.len(), m.ctime(), m.ctime_nsec())
    };
    let before = stamp(path.symlink_metadata().unwrap());
    assert!(path.canonicalize().unwrap().as_os_str() == path.as_os_str());
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .unwrap();
    assert_eq!(stamp(file.metadata().unwrap()), before);
    let mut raw = Vec::with_capacity(before.2 as usize);
    Read::by_ref(&mut file)
        .take(before.2 + 1)
        .read_to_end(&mut raw)
        .unwrap();
    assert_eq!(stamp(file.metadata().unwrap()), before);
    assert_eq!(stamp(path.symlink_metadata().unwrap()), before);
    assert!(
        raw.len() as u64 == before.2 && hex(digest(&SHA256, &raw).as_ref()) == pin,
        "input drift"
    );
    raw
}

fn inventory(root: &Path, ort: &Path) -> Vec<(PathBuf, Case)> {
    let mut bank = Vec::with_capacity(1204);
    for (split, count, pin) in BANKS {
        let dir = root.join(split);
        let manifest = dir.join("manifest.jsonl");
        let raw = checked(&manifest, pin, 2 << 20);
        let mut names = HashSet::from([manifest]);
        for line in std::str::from_utf8(&raw).unwrap().lines() {
            let case: Case = serde_json::from_str(line).unwrap();
            let Case { id, samples, .. } = &case;
            assert!(id.starts_with(&format!("{split}-")));
            assert!(id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
            assert!((FRAME..=400_000).contains(samples) && samples.is_multiple_of(FRAME));
            let path = dir.join(format!("{id}.wav"));
            assert!(names.insert(path.clone()));
            bank.push((path, case));
        }
        assert_eq!(names.len(), count + 1);
        for entry in fs::read_dir(dir).unwrap() {
            assert!(names.remove(&entry.unwrap().path()));
        }
        assert!(names.is_empty());
    }
    assert_eq!(bank.len(), 1204);
    let assets = root.join("assets");
    assert!(ort.as_os_str() == assets.join(ASSETS[0].0).as_os_str());
    for (name, pin) in ASSETS {
        checked(&assets.join(name), pin, 128 << 20);
    }
    bank
}

const BA1_PCM: hound::WavSpec = hound::WavSpec {
    channels: 1,
    sample_rate: 16_000,
    bits_per_sample: 16,
    sample_format: hound::SampleFormat::Int,
};

fn decode(raw: &[u8], samples: usize) -> Vec<f32> {
    assert_eq!(raw.len(), 44 + 2 * samples);
    let mut wav = hound::WavReader::new(std::io::Cursor::new(raw)).unwrap();
    assert_eq!(wav.spec(), BA1_PCM);
    assert_eq!(wav.duration() as usize, samples);
    wav.samples::<i16>()
        .map(|v| f32::from(v.unwrap()) / 32768.)
        .collect()
}

fn destination(root: &Path, out: &Path) -> (u64, u64) {
    let stat = root.symlink_metadata().unwrap();
    assert!(stat.is_dir() && stat.uid() == geteuid().as_raw() && stat.mode() & 0o7777 == 0o700);
    assert!(root.is_absolute() && root.canonicalize().unwrap().as_os_str() == root.as_os_str());
    let missing = |p: &Path| {
        p.symlink_metadata()
            .is_err_and(|e| e.kind() == ErrorKind::NotFound)
    };
    assert!(root.ancestors().all(|dir| missing(&dir.join(".git"))));
    let name = out.file_name().unwrap().to_str().unwrap();
    assert!(name.starts_with("wk554-") && name.ends_with(".jsonl"));
    assert!(out.as_os_str() == root.join(name).as_os_str() && missing(out));
    (stat.dev(), stat.ino())
}

fn acquire<W: WakeEngine>(
    root: &Path,
    out: &Path,
    ort: &Path,
    reverse: bool,
    load: impl FnOnce(&Path) -> [W; 2],
) {
    let identity = destination(root, out);
    let mut bank = inventory(root, ort);
    if reverse {
        bank.reverse();
    }
    let mut models = load(&root.join("assets").join(ASSETS[3].0));
    assert_eq!(destination(root, out), identity);
    let mut tmp = tempfile::NamedTempFile::new_in(root).unwrap();
    assert_eq!(tmp.as_file().metadata().unwrap().mode() & 0o7777, 0o600);
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        for (path, case) in &bank {
            let bytes = checked(path, &case.sha256, 2 << 20);
            let pcm = decode(&bytes, case.samples);
            let row = measure(case, &pcm, &mut models);
            serde_json::to_writer(&mut writer, &row).unwrap();
            writeln!(writer).unwrap();
        }
        writer.flush().unwrap();
    }
    tmp.as_file().sync_all().unwrap();
    // Verify the complete sealed collection again before publishing.
    for (path, case) in inventory(root, ort) {
        checked(&path, &case.sha256, 2 << 20);
    }
    assert_eq!(destination(root, out), identity);
    tmp.persist_noclobber(out).unwrap();
}

#[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#[test]
#[ignore = "WK554 requires sealed BA1 and CPU ONNX assets"]
fn synthetic_wake_half_frame() {
    use nexa_audiod::hw::onnx::{OpenWakeWord, init_cpu};
    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let reverse = std::env::var_os("NEXA_WK554_REVERSE").is_some_and(|v| {
        assert_eq!(v, "1");
        true
    });
    acquire(
        &path("NEXA_WK554_ROOT"),
        &path("NEXA_WK554_OUT"),
        &path("ORT_DYLIB_PATH"),
        reverse,
        |file| {
            init_cpu().unwrap();
            std::array::from_fn(|_| OpenWakeWord::open(file).unwrap())
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_audiod::traits::AudioError;

    #[derive(Default)]
    struct Marker {
        frames: Vec<f32>,
        resets: usize,
    }

    impl WakeEngine for Marker {
        fn reset(&mut self) {
            self.frames.clear();
            self.resets += 1;
        }

        fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
            assert_eq!(frame.len(), FRAME);
            self.frames.extend_from_slice(frame);
            Ok(frame[FRAME - 1])
        }
    }

    fn fixture(samples: usize) -> Case {
        Case {
            id: "synthetic".into(),
            sha256: "test".into(),
            samples,
        }
    }

    #[test]
    fn causal_halves_reset_without_lookahead_or_flush() {
        let mut models = <[Marker; 2]>::default();
        let n = 4 * FRAME;
        let ramp: Vec<_> = (1..=n).map(|i| i as f32 / 32768.).collect();
        let expected = [vec![0.; HALF], ramp[..n - HALF].to_vec()].concat();
        measure(&fixture(n), &ramp, &mut models);
        assert_eq!(models[0].frames, ramp);
        assert_eq!(models[1].frames, expected);
        let row = fixture(FRAME);
        let quiet = measure(&row, &[0.; FRAME], &mut models);
        assert_eq!(models.each_ref().map(|m| m.resets), [2, 2]);
        for m in models {
            assert_eq!(m.frames, vec![0.; FRAME]);
        }
        assert!(
            quiet.primary40.is_empty() && quiet.shifted40.is_empty() && quiet.shifted60.is_empty()
        );
    }

    #[test]
    fn inclusive_thresholds_and_digest_of_all_score_bits() {
        let a = [0.4f32.next_down(), 0.4, 1., 0., -0.];
        let b = [0.4f32, 0.4f32.next_down(), 0.6f32.next_down(), 0.6, 1.];
        let mut pcm = vec![0.; a.len() * FRAME];
        let mut bytes = vec![];
        for (frame, (p, s)) in pcm
            .as_chunks_mut::<FRAME>()
            .0
            .iter_mut()
            .zip(a.into_iter().zip(b))
        {
            frame[FRAME - 1] = p;
            frame[HALF - 1] = s;
            bytes.extend_from_slice(&p.to_le_bytes());
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let case = fixture(pcm.len());
        let row = measure(&case, &pcm, &mut <[Marker; 2]>::default());
        let expected = serde_json::json!({
            "id":case.id, "sha256":case.sha256, "samples":pcm.len(),
            "primary40":[1, 2], "shifted40":[0, 2, 3, 4], "shifted60":[3, 4],
            "trace_sha256":hex(digest(&SHA256, &bytes).as_ref())
        });
        assert_eq!(serde_json::to_value(row).unwrap(), expected);
    }

    #[test]
    fn rejects_partial_frames_and_bad_probabilities_on_either_clock() {
        let reject = |pcm: &[f32]| {
            let case = fixture(pcm.len());
            let run = || measure(&case, pcm, &mut <[Marker; 2]>::default());
            assert!(std::panic::catch_unwind(run).is_err());
        };
        for n in [0, FRAME - 1, FRAME + 1] {
            reject(&vec![0.; n]);
        }
        for at in [HALF - 1, FRAME - 1] {
            for score in [f32::NAN, f32::INFINITY, 1f32.next_up(), -0.01] {
                let mut pcm = [0.; FRAME];
                pcm[at] = score;
                reject(&pcm);
            }
        }
    }

    #[test]
    fn decodes_ba1_s16_extremes_and_checks_input_identity() {
        let mut raw = std::io::Cursor::new(Vec::new());
        let mut wav = hound::WavWriter::new(&mut raw, BA1_PCM).unwrap();
        for sample in [i16::MIN, -1, 0, i16::MAX].into_iter().cycle().take(FRAME) {
            wav.write_sample(sample).unwrap();
        }
        wav.finalize().unwrap();
        let data = raw.into_inner();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().canonicalize().unwrap().join("example.wav");
        fs::write(&path, &data).unwrap();
        let pin = hex(digest(&SHA256, &data).as_ref());
        let wave = || checked(&path, &pin, 2 << 20);
        let pcm = decode(&wave(), FRAME);
        assert_eq!(&pcm[..4], &[-1., -1. / 32768., 0., 32767. / 32768.]);
        assert_eq!(pcm.len(), FRAME);
        let alias = path.with_extension("link");
        std::os::unix::fs::symlink(&path, &alias).unwrap();
        assert!(std::panic::catch_unwind(|| checked(&alias, &pin, 2 << 20)).is_err());
        fs::write(&path, vec![0; data.len()]).unwrap();
        assert!(std::panic::catch_unwind(wave).is_err());
    }

    #[test]
    fn wrong_bank_never_opens_models_or_creates_an_output() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let out = root.join("wk554-forward.jsonl");
        destination(&root, &out);
        fs::create_dir(root.join("tune")).unwrap();
        fs::write(root.join("tune/manifest.jsonl"), b"{}\n").unwrap();
        let ort = root.join("assets/lib/libonnxruntime.so");
        let opened = std::sync::atomic::AtomicBool::new(false);
        let load = |_: &Path| {
            opened.store(true, std::sync::atomic::Ordering::Relaxed);
            <[Marker; 2]>::default()
        };
        assert!(std::panic::catch_unwind(|| acquire(&root, &out, &ort, false, load)).is_err());
        assert!(!opened.into_inner() && !out.exists());
        fs::write(&out, b"existing").unwrap();
        assert!(std::panic::catch_unwind(|| destination(&root, &out)).is_err());
    }
}
