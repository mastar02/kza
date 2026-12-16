//! QD10-A. Synthetic QD7 primary-only replay. Never alter an inference, an
//! input sample, a cache key, the existing trace or a secondary channel.
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nexa_audiod::dsp::{FRAME_SAMPLES, frame_rms};
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use tempfile::NamedTempFile;

use super::{RawWake, cases, cases_from, env};

const GATE: f32 = 0.40;
const RUN: u8 = 26;
const WAVES: usize = 612;
const MANIFEST: &str = "74f8ce91403c1683a766f22c6b318fd576fd7ef73f2d8af0f799a9edc1ca186f";
const ASSETS: [(&str, &str); 4] = [
    (
        "wakeword/nexa.onnx",
        "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11",
    ),
    (
        "wakeword/melspectrogram.onnx",
        "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    ),
    (
        "wakeword/embedding_model.onnx",
        "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    ),
    (
        "vad/silero_vad.onnx",
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    ),
];

fn allowed(key: &OsStr) -> bool {
    !key.as_bytes().starts_with(b"NEXA_LAB_")
        || matches!(
            key.to_str(),
            Some(
                "NEXA_LAB_BANK"
                    | "NEXA_LAB_MODELS"
                    | "NEXA_LAB_CAPTURE"
                    | "NEXA_LAB_PRIMARY_ONLY"
                    | "NEXA_LAB_THRESHOLD"
                    | "NEXA_LAB_QUIET_TRIGGER"
            )
        )
}

fn absent(path: &Path) -> bool {
    matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

fn external(path: &Path) {
    // A pinned file cannot contain .git. Start at its parent to avoid
    // conflating ENOTDIR with proof that the marker is absent.
    let mut dirs = path.ancestors().skip(usize::from(path.is_file()));
    assert!(
        path.is_absolute()
            && path
                .canonicalize()
                .is_ok_and(|p| p.as_os_str() == path.as_os_str())
            && dirs.all(|p| absent(&p.join(".git"))),
        "QD10 requires canonical paths outside Git"
    );
}

fn pinned(path: &Path, pin: &str) -> Vec<u8> {
    external(path);
    assert!(path.is_file() && path.metadata().unwrap().len() <= 128 * 1024 * 1024);
    let bytes = fs::read(path).unwrap();
    let hash = digest(&SHA256, &bytes);
    assert!(
        pin.len() == 64
            && hash
                .as_ref()
                .iter()
                .enumerate()
                .all(|(i, &v)| { u8::from_str_radix(&pin[2 * i..2 * i + 2], 16) == Ok(v) }),
        "unexpected QD10 input"
    );
    bytes
}

fn inputs(root: &Path, models: &Path) -> Vec<u8> {
    let manifest = pinned(&root.join("manifest.jsonl"), MANIFEST);
    for (asset, pin) in ASSETS {
        pinned(&models.join(asset), pin);
    }
    manifest
}

fn new_destinations(capture: &Path) -> PathBuf {
    let Some((parent, name)) = capture.parent().zip(capture.file_name()) else {
        panic!("QD10 requires a canonical capture filename");
    };
    external(parent);
    // Path equality alone ignores repeated separators and a trailing slash.
    assert!(
        parent.is_dir() && parent.join(name).as_os_str() == capture.as_os_str(),
        "QD10 requires a canonical capture filename"
    );
    assert!(
        !name.as_bytes().eq_ignore_ascii_case(b".git"),
        "QD10 capture cannot be a Git marker"
    );
    let mut filename = capture.as_os_str().to_owned();
    filename.push(".qd10.jsonl");
    let report = PathBuf::from(filename);
    for path in [capture, &report] {
        assert!(absent(path), "QD10 requires new output files");
    }
    report
}

pub(super) struct Trial {
    manifest: Vec<u8>,
    root: PathBuf,
    models: PathBuf,
    capture: PathBuf,
    rows: NamedTempFile,
    records: Vec<u8>,
    next: usize,
}

impl Trial {
    pub(super) fn open(
        root: &Path,
        models: &Path,
        capture: &Path,
        threshold: f32,
        bank: bool,
    ) -> Option<Self> {
        let flag = env::var_os("NEXA_LAB_QUIET_TRIGGER")?;
        assert!(
            flag == "qd10"
                && !bank
                && threshold == GATE
                && env::var_os("NEXA_LAB_THRESHOLD").as_deref() == Some(OsStr::new("0.40"))
                && env::vars_os().all(|(k, _)| allowed(&k)),
            "QD10 requires qd10, only primary at 0.40 and no other laboratory options"
        );
        new_destinations(capture);
        Some(Self {
            manifest: inputs(root, models),
            root: root.to_owned(),
            models: models.to_owned(),
            capture: capture.to_owned(),
            rows: NamedTempFile::new_in(capture.parent().unwrap()).unwrap(),
            records: Vec::new(),
            next: 0,
        })
    }

    pub(super) fn complete(&mut self, cursor: Cursor, row: &Value, result: &Value) {
        assert!(self.next < WAVES);
        let record = cursor.finish(self.next, row, result);
        writeln!(self.records, "{record}").unwrap();
        writeln!(self.rows, "{result}").unwrap();
        self.next += 1;
    }

    pub(super) fn finish(self, n: usize) {
        assert_eq!((n, self.next), (WAVES, WAVES), "incomplete QD10 bank");
        inputs(&self.root, &self.models);
        self.publish();
    }

    fn publish(self) {
        self.persist_pair(|| {}).unwrap();
    }

    fn persist_pair(self, between: impl FnOnce()) -> Result<fs::File, tempfile::PersistError> {
        let report = new_destinations(&self.capture);
        let mut temp = NamedTempFile::new_in(report.parent().unwrap()).unwrap();
        temp.write_all(&self.records).unwrap();
        temp.as_file().sync_all().unwrap();
        self.rows.as_file().sync_all().unwrap();
        // A late collision may leave this report beside another writer's
        // capture. Never unlink either name on failure. Only pin both files
        // after a successful run. QD10-S checks both external digests.
        temp.persist_noclobber(report)?;
        between();
        self.rows.persist_noclobber(self.capture)
    }
}

/// Consume the authenticated manifest bytes, without reopening by name.
pub(super) fn waves(
    root: PathBuf,
    trial: Option<&mut Trial>,
) -> Box<dyn Iterator<Item = (Value, Vec<f32>)>> {
    match trial {
        None => Box::new(cases(root)),
        Some(t) => {
            assert_eq!(root, t.root);
            Box::new(cases_from(
                root,
                std::io::Cursor::new(std::mem::take(&mut t.manifest)),
            ))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Start,
    ResetWake,
    Vad,
    Wake(bool),
}

struct State {
    // Same Arc as Pcm, decoded by cases_from after verifying the WAV digest.
    // Check each pair of model inputs against this buffer without copying it.
    pcm: Arc<[f32]>,
    step: Step,
    run: u8,
    frames: usize,
    low26: usize,
    raw: usize,
    masked: usize,
    valid: usize,
}

impl State {
    fn check(&self, samples: &[f32]) {
        let at = self.frames * FRAME_SAMPLES;
        assert!(
            samples.len() == FRAME_SAMPLES && self.pcm.get(at..at + FRAME_SAMPLES) == Some(samples),
            "QD10 frame mismatch"
        );
    }
}

#[derive(Clone)]
pub(super) struct Cursor(Arc<Mutex<State>>);

impl Cursor {
    pub(super) fn new(pcm: Arc<[f32]>) -> Self {
        assert!(
            !pcm.is_empty() && pcm.len().is_multiple_of(FRAME_SAMPLES),
            "QD10 requires nonempty whole frames"
        );
        Self(Arc::new(Mutex::new(State {
            pcm,
            step: Step::Start,
            run: 0,
            frames: 0,
            low26: 0,
            raw: 0,
            masked: 0,
            valid: 0,
        })))
    }

    pub(super) fn reset_vad(&self) {
        let mut s = self.0.lock().unwrap();
        assert!(s.step == Step::Start, "unexpected QD10 reset");
        s.step = Step::ResetWake;
    }

    pub(super) fn reset_wake(&self) {
        let mut s = self.0.lock().unwrap();
        assert!(s.step == Step::ResetWake, "unexpected QD10 wake reset");
        s.step = Step::Vad;
    }

    pub(super) fn vad(&self, samples: &[f32], value: f32) {
        let mut s = self.0.lock().unwrap();
        assert!(
            s.step == Step::Vad && (0.0..=1.0).contains(&value),
            "invalid QD10 VAD"
        );
        s.check(samples);
        let rms = frame_rms(samples);
        assert!((0.0..=1.0).contains(&rms));
        s.step = Step::Wake(value < 0.20 && rms <= 0.004);
    }

    pub(super) fn wake(&self, samples: &[f32], raw: RawWake) -> f32 {
        let mut s = self.0.lock().unwrap();
        let Step::Wake(low) = s.step else {
            panic!("unexpected QD10 wake")
        };
        s.check(samples);
        assert!(
            raw.bank.is_none()
                && raw.probe.is_none()
                && (0.0..=1.0).contains(&raw.primary)
                && raw.native_ms.is_finite()
                && raw.native_ms >= 0.,
            "invalid QD10 wake"
        );
        s.run = if low { (s.run + 1).min(RUN) } else { 0 };
        let high = raw.primary >= GATE;
        let sustained = s.run == RUN;
        let hide = sustained && high;
        s.frames += 1;
        s.low26 += usize::from(sustained);
        s.raw += usize::from(high);
        s.masked += usize::from(hide);
        s.valid += usize::from(high && !hide);
        s.step = Step::Vad;
        if hide { 0.0 } else { raw.primary }
    }

    fn finish(self, index: usize, row: &Value, result: &Value) -> Value {
        let s = Arc::try_unwrap(self.0)
            .unwrap_or_else(|_| panic!("active QD10 worker"))
            .into_inner()
            .unwrap();
        let trace = result["trace"].as_array().unwrap();
        assert!(
            s.step == Step::Vad
                && s.frames * FRAME_SAMPLES == s.pcm.len()
                && s.frames == trace.len()
                && result["frames"] == s.frames,
            "incomplete QD10 inference"
        );
        assert_eq!(
            s.raw,
            trace
                .iter()
                .filter(|r| r[0].as_f64().unwrap() as f32 >= GATE)
                .count(),
            "QD10 trace crossing mismatch"
        );
        assert_eq!(s.raw, s.masked + s.valid);
        assert!(s.masked <= s.low26 && s.low26 <= s.frames);
        // cases_from has validated the manifest strings and WAV contents.
        for key in ["id", "sha256"] {
            assert!(
                row[key].is_string() && row[key] == result[key],
                "QD10 capture identity mismatch"
            );
        }
        json!({
            "schema": "nexa-synthetic-quiet-trigger-v1",
            "index": index, "id": row["id"], "sha256": row["sha256"],
            "frames": s.frames, "low26": s.low26, "raw": s.raw, "masked": s.masked,
            "valid": s.valid
        })
    }
}

#[cfg(test)]
#[path = "quiet_trigger_tests.rs"]
mod tests;
