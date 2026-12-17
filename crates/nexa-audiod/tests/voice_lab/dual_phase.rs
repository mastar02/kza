//! SF-W2. Run one sealed MA1 arm through the ordinary capture laboratory.
//! Only the optional temporal views receive a second sample phase.
use super::*;
use rustix::fs::OFlags;
use rustix::process::geteuid;
use serde::Deserialize;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufWriter, ErrorKind, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

#[path = "dual_phase/paced_rooms.rs"]
mod paced_rooms;
#[path = "dual_phase/verifier_cpu.rs"]
pub(super) mod verifier_cpu;

// WakeBank has one model type for all slots. Its unused primary slot on
// the shifted side must not open a model or supply a score to the pipeline.
struct Slot<W>(Option<W>);

impl<W: WakeEngine> WakeEngine for Slot<W> {
    fn reset(&mut self) {
        if let Some(model) = &mut self.0 {
            model.reset();
        }
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        match &mut self.0 {
            Some(model) => model.wake_score(samples),
            None => Ok(0.),
        }
    }
}

struct Phased<W> {
    original: WakeBank<W>,
    shifted: Option<WakeBank<Slot<W>>>,
    additional: Option<f32>,
    resets: usize,
}

impl<W: WakeEngine> Phased<W> {
    fn new(mut open: impl FnMut() -> W, arm: &str) -> Self {
        assert!(matches!(arm, "single" | "dual"));
        Self {
            original: WakeBank::new(open(), Some([open(), open()])),
            shifted: (arm == "dual")
                .then(|| WakeBank::new(Slot(None), Some([Slot(Some(open())), Slot(Some(open()))]))),
            additional: None,
            resets: 0,
        }
    }
}

fn shifted_peak<W: WakeEngine>(
    bank: &mut WakeBank<Slot<W>>,
    frame: &[f32],
) -> Result<f32, AudioError> {
    assert_eq!(bank.wake_score(frame)?, 0.);
    // WakeBank degrades to primary-only on a failed optional inference.
    // Such a partial arm must fail the study, not count as a negative.
    bank.additional_score().ok_or(AudioError::Rejected)
}

impl<W: WakeEngine> WakeEngine for Phased<W> {
    fn reset(&mut self) {
        self.resets += 1;
        self.additional = None;
        self.original.reset();
        if let Some(bank) = &mut self.shifted {
            bank.reset();
            // 384 and 768 samples remain in the 11/10 and 12/10 views.
            // Ignore all preparation scores, even the last one.
            for _ in 0..3 {
                shifted_peak(bank, &[0.; FRAME_SAMPLES]).unwrap();
            }
        }
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.additional = None;
        if self.resets == 0 {
            return Err(AudioError::Rejected);
        }
        let primary = self.original.wake_score(samples)?;
        let peak = self
            .original
            .additional_score()
            .ok_or(AudioError::Rejected)?;
        self.additional = Some(match &mut self.shifted {
            Some(bank) => peak.max(shifted_peak(bank, samples)?),
            None => peak,
        });
        Ok(primary)
    }

    fn additional_score(&self) -> Option<f32> {
        self.additional
    }
}

const COUNT: usize = 640;
const INVENTORY: &str = "d6b19aaf3e42ac686ef2ed4be46db12a66f8cc9b7fc353c4afea7e15ba92a784";
const MA1: &str = "657dc9b9ef2a62dfc8d090669558528c0953ca038d9953c8db49813754277e2b";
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

fn sha(bytes: &[u8]) -> String {
    hex(digest(&SHA256, bytes).as_ref())
}

fn hex(hash: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in hash {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

fn bounded(path: &Path, cap: u64) -> (std::io::Take<File>, u64) {
    assert!(path.symlink_metadata().unwrap().is_file());
    assert!(path.canonicalize().unwrap().as_os_str() == path.as_os_str());
    let file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .unwrap();
    let stat = file.metadata().unwrap();
    assert!(stat.is_file() && stat.len() <= cap);
    assert!(stat.uid() == geteuid().as_raw() && stat.nlink() == 1);
    (file.take(stat.len() + 1), stat.len())
}

fn checked(path: &Path, pin: &str, cap: u64) -> Vec<u8> {
    let (mut file, len) = bounded(path, cap);
    let mut data = Vec::with_capacity(len as usize);
    file.read_to_end(&mut data).unwrap();
    assert_eq!(data.len() as u64, len);
    assert!(sha(&data) == pin, "unexpected SF-W2 input");
    data
}

fn assets(root: &Path) {
    let assets = root.join("assets");
    let ort = env::var_os("ORT_DYLIB_PATH").unwrap();
    assert!(ort == assets.join("lib/libonnxruntime.so").as_os_str());
    for (name, pin) in ASSETS {
        checked(&assets.join(name), pin, 128 << 20);
    }
    // The external launcher seals the Parakeet assets separately.
    let verifier = assets.join("models/stt/nemo-parakeet-tdt-0.6b-v3");
    assert!(
        verifier.is_dir() && verifier.canonicalize().unwrap().as_os_str() == verifier.as_os_str()
    );
}

fn missing(path: &Path) -> bool {
    path.symlink_metadata()
        .is_err_and(|e| e.kind() == ErrorKind::NotFound)
}

fn private(path: &Path) -> (u64, u64) {
    let stat = path.symlink_metadata().unwrap();
    assert!(stat.is_dir() && stat.uid() == geteuid().as_raw() && stat.mode() & 0o7777 == 0o700);
    assert!(path.is_absolute() && path.canonicalize().unwrap().as_os_str() == path.as_os_str());
    assert!(path.ancestors().all(|dir| missing(&dir.join(".git"))));
    (stat.dev(), stat.ino())
}

fn destination(root: &Path, out: &Path) -> (u64, u64) {
    let identity = private(root);
    let name = out.file_name().unwrap().to_str().unwrap();
    assert!(name.starts_with("sfw2-") && name.ends_with(".jsonl"));
    assert!(out.as_os_str() == root.join(name).as_os_str() && missing(out));
    identity
}

#[derive(Deserialize)]
struct Case {
    id: String,
    sha256: String,
    samples: usize,
}

fn inventory(bank: &Path) -> Vec<Case> {
    let manifest = checked(&bank.join("manifest.jsonl"), MA1, 1 << 20);
    let mut files = format!("{MA1}  manifest.jsonl\n");
    let rows: Vec<_> = std::str::from_utf8(&manifest)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let case: Case = serde_json::from_str(line).unwrap();
            assert_eq!(case.id, format!("blind-0-{:03}-{}", 700 + i / 4, i % 4));
            assert!(case.samples > 0 && case.samples.is_multiple_of(FRAME_SAMPLES));
            writeln!(files, "{}  {}.wav", case.sha256, case.id).unwrap();
            case
        })
        .collect();
    assert_eq!(rows.len(), COUNT);
    assert_eq!(sha(files.as_bytes()), INVENTORY);
    let mut expected: HashSet<_> = rows
        .iter()
        .map(|row| bank.join(format!("{}.wav", row.id)))
        .collect();
    expected.insert(bank.join("manifest.jsonl"));
    for entry in fs::read_dir(bank).unwrap() {
        assert!(expected.remove(&entry.unwrap().path()));
    }
    assert!(expected.is_empty());
    rows
}

fn wave(bank: &Path, case: &Case) -> Arc<[f32]> {
    let wav = checked(
        &bank.join(format!("{}.wav", case.id)),
        &case.sha256,
        1 << 20,
    );
    // The pinned MA1 files use canonical 44-byte RIFF headers. Decode the
    // very bytes checked above once, without padding even the last frame.
    assert_eq!(wav.len(), 44 + 2 * case.samples);
    let mut reader = hound::WavReader::new(std::io::Cursor::new(wav)).unwrap();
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
    let pcm: Arc<[f32]> = reader
        .samples::<i16>()
        .map(|v| f32::from(v.unwrap()) / 32768.)
        .collect();
    assert_eq!(pcm.len(), case.samples);
    pcm
}

pub(super) async fn run() {
    assert!(!env::vars_os().any(|(key, _)| key.as_bytes().starts_with(b"NEXA_LAB_")));
    let root = PathBuf::from(env::var_os("NEXA_SFW2_ROOT").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_SFW2_OUT").unwrap());
    let arm = env::var("NEXA_SFW2_ARM").unwrap();
    let identity = destination(&root, &out);
    let bank = root.join("ma1-bank-a");
    let source = private(&bank);
    let mut rows = inventory(&bank);
    if let Some(reverse) = env::var_os("NEXA_SFW2_REVERSE") {
        assert_eq!(reverse, "1");
        rows.reverse();
    }
    assets(&root);
    init_cpu().unwrap();
    let models = root.join("assets/models");
    let open = || OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap();
    let lab = Lab {
        threshold: 0.40,
        input: probe_input::Input::Mixed,
        guard_rejections: 0,
        probe_delay_ms: 0,
        settle_ms: 0,
        probe: None,
        wake: Arc::new(Mutex::new(Phased::new(open, &arm))),
        vad: Arc::new(Mutex::new(
            Silero::open(&models.join("vad/silero_vad.onnx")).unwrap(),
        )),
        verifier: Arc::new(SharedShadow::new(Verifier(
            Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3")).unwrap(),
        ))),
    };
    assert_eq!(destination(&root, &out), identity);
    let mut tmp = tempfile::NamedTempFile::new_in(&root).unwrap();
    assert_eq!(tmp.as_file().metadata().unwrap().mode() & 0o777, 0o600);
    let mut count = 0;
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        for row in rows {
            let replay = lab.replay(wave(&bank, &row), None, None, None, None, None);
            let mut result = tokio::time::timeout(Duration::from_secs(12), replay)
                .await
                .unwrap();
            assert_eq!(lab.wake.lock().unwrap().resets, count + 1);
            assert_eq!(result["frames"], row.samples / FRAME_SAMPLES);
            result["id"] = json!(row.id);
            result["sha256"] = json!(row.sha256);
            result["threshold"] = json!(lab.threshold);
            result["phase_arm"] = json!(arm);
            writeln!(writer, "{result}").unwrap();
            count += 1;
        }
        writer.flush().unwrap();
    }
    assert_eq!(count, COUNT);
    tmp.as_file().sync_all().unwrap();
    assets(&root);
    recheck(&bank, source);
    assert_eq!(destination(&root, &out), identity);
    tmp.persist_noclobber(out).unwrap();
}

fn recheck(bank: &Path, source: (u64, u64)) {
    assert_eq!(private(bank), source);
    for case in inventory(bank) {
        checked(
            &bank.join(format!("{}.wav", case.id)),
            &case.sha256,
            1 << 20,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    type Frames = Arc<Mutex<Vec<Vec<f32>>>>;
    struct Tap {
        input: Frames,
        score: f32,
    }

    impl WakeEngine for Tap {
        fn reset(&mut self) {
            self.input.lock().unwrap().clear();
        }

        fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
            self.input.lock().unwrap().push(samples.to_vec());
            // A very high score during preparation must never leak into the trace.
            Ok(if samples.iter().all(|&s| s == 0.) {
                0.99
            } else {
                self.score
            })
        }
    }

    fn taps(arm: &str, scores: [f32; 5]) -> (Phased<Tap>, Vec<Frames>) {
        let mut log = Vec::new();
        let engine = Phased::new(
            || {
                let input = Frames::default();
                let score = scores[log.len()];
                log.push(input.clone());
                Tap { input, score }
            },
            arm,
        );
        (engine, log)
    }

    #[test]
    fn exactly_three_zero_frames_and_fractional_residues_only_in_the_second_bank() {
        let (mut engine, log) = taps("dual", [0.1; 5]);
        let frame = [0.5; FRAME_SAMPLES];
        assert_eq!(log.len(), 5);
        assert!(engine.wake_score(&frame).is_err());
        for reset in 1..=2 {
            engine.reset();
            assert_eq!(engine.resets, reset);
            assert_eq!(engine.additional_score(), None);
            for (i, tap) in log.iter().enumerate() {
                let inputs = tap.lock().unwrap();
                assert_eq!(inputs.len(), if i < 3 { 0 } else { 3 });
                assert!(inputs.iter().flatten().all(|&sample| sample == 0.));
            }
            for _ in 0..10 {
                assert_eq!(engine.wake_score(&frame).unwrap(), 0.1);
                assert_eq!(engine.additional_score(), Some(0.1));
            }
            for (tap, (total, index, offset)) in log.iter().zip([
                (10, 0, 0),
                (11, 0, 0),
                (12, 0, 0),
                (14, 3, 384),
                (15, 3, 768),
            ]) {
                let inputs = tap.lock().unwrap();
                assert_eq!(inputs.len(), total);
                assert_eq!(inputs[index].iter().position(|&s| s > 0.), Some(offset));
            }
            assert!(log[0].lock().unwrap().iter().all(|f| f.as_slice() == frame));
        }
    }

    #[test]
    fn measured_trace_keeps_the_primary_and_both_maxima_without_a_probe() {
        for (arm, scores, expected) in [
            ("single", [0.1, 0.2, 0.3, 0.9, 0.8], 0.3),
            ("dual", [0.1, 0.2, 0.3, 0.9, 0.8], 0.9),
            ("dual", [0.1, 0.2, 0.3, 0.6, 0.8], 0.8),
            ("dual", [0.1, 0.9, 0.3, 0.8, 0.7], 0.9),
            ("dual", [0.9, 0.1, 0.2, 0.1, 0.2], 0.2),
        ] {
            let (engine, log) = taps(arm, scores);
            assert_eq!(log.len(), if arm == "single" { 3 } else { 5 });
            let mut w = Measured::<_, Tap> {
                input: probe_input::Input::Mixed,
                delay: delayed_probe::Delay::new(0),
                engine: Arc::new(Mutex::new(engine)),
                probe: None,
                additional: None,
                trace: Arc::default(),
                cursor: None,
            };
            w.reset();
            assert!(w.trace.lock().unwrap().is_empty());
            assert_eq!(w.wake_score(&[0.5; FRAME_SAMPLES]).unwrap(), scores[0]);
            assert_eq!(w.lab_probe_score(), None);
            assert_eq!(w.additional_score(), Some(expected));
            let trace = w.trace.lock().unwrap();
            assert_eq!(trace.len(), 1);
            let [primary, extra, ms] = trace[0];
            assert_eq!((primary, extra), (scores[0], expected));
            assert!(ms.is_finite() && ms >= 0.);
        }
    }

    #[test]
    fn a_lost_optional_view_invalidates_the_arm_instead_of_reusing_its_last_score() {
        for (arm, bad) in [("single", 1), ("dual", 2), ("dual", 3), ("dual", 4)] {
            let mut scores = [0.5; 5];
            scores[bad] = f32::NAN;
            let (mut engine, _) = taps(arm, scores);
            engine.reset();
            engine.wake_score(&[0.; FRAME_SAMPLES]).unwrap();
            assert_eq!(engine.additional_score(), Some(0.99));
            assert!(engine.wake_score(&[0.5; FRAME_SAMPLES]).is_err());
            assert_eq!(engine.additional_score(), None);
        }
    }

    #[test]
    fn only_new_direct_outputs_and_pinned_bounded_inputs() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let out = root.join("sfw2-test.jsonl");
        destination(&root, &out);
        let rejects = |p: &Path| std::panic::catch_unwind(|| destination(&root, p)).is_err();
        assert!(rejects(&root.join("nested/sfw2-test.jsonl")));
        assert!(rejects(&root.join("sfw1-test.jsonl")));
        let input = root.join("fixture");
        fs::write(&input, b"fake").unwrap();
        let pin = sha(b"fake");
        assert_eq!(checked(&input, &pin, 4), b"fake");
        assert!(std::panic::catch_unwind(|| checked(&input, &pin, 3)).is_err());
        assert!(std::panic::catch_unwind(|| checked(&input, &sha(b"swap"), 4)).is_err());
        symlink(&input, &out).unwrap();
        assert!(rejects(&out));
        assert!(std::panic::catch_unwind(|| checked(&out, &pin, 4)).is_err());
        assert_eq!(fs::read(&input).unwrap(), b"fake");
    }
}
