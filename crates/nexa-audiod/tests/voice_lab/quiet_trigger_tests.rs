//! Generated frame values, no model or bank access.
use super::*;
use crate::{
    AudioError, Engine, Measured, Observation, VadEngine, WakeEngine, delayed_probe, probe_input,
};
use std::panic::catch_unwind;

type Frame = (f32, f32, f32); // RMS (constant frame), VAD, primary
const HIGH: Frame = (0.004, 0.20_f32.next_down(), GATE);

struct Head(std::vec::IntoIter<f32>);
impl VadEngine for Head {
    fn speech_probability(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        Ok(self.0.next().unwrap())
    }
}
impl WakeEngine for Head {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        Ok(self.0.next().unwrap())
    }
}

fn run(data: &[Frame], active: bool) -> (Vec<f32>, Option<Value>) {
    let pcm: Arc<[f32]> = data.iter().flat_map(|f| [f.0; FRAME_SAMPLES]).collect();
    let low = active.then(|| Cursor::new(pcm.clone()));
    let cursor = low.clone().map(Observation::Quiet);
    let make = |values: Vec<f32>| Arc::new(Mutex::new(Head(values.into_iter())));
    let mut vad = Engine {
        model: make(data.iter().map(|f| f.1).collect()),
        cursor: cursor.clone(),
    };
    let mut wake = Measured::<Head, Head> {
        input: probe_input::Input::Mixed,
        delay: delayed_probe::Delay::new(0),
        engine: make(data.iter().map(|f| f.2).collect()),
        probe: None,
        additional: None,
        trace: Arc::default(),
        cursor,
    };
    vad.reset();
    wake.reset();
    let mut visible = Vec::new();
    for (samples, &(_, v, _)) in pcm.as_chunks::<FRAME_SAMPLES>().0.iter().zip(data) {
        assert_eq!(vad.speech_probability(samples).unwrap(), v);
        visible.push(wake.wake_score(samples).unwrap());
        assert!(wake.additional_score().is_none() && wake.lab_probe_score().is_none());
    }
    assert!(vad.model.lock().unwrap().0.next().is_none());
    assert!(wake.engine.lock().unwrap().0.next().is_none());
    let trace = wake.trace.lock().unwrap().clone();
    drop((vad, wake));
    assert_eq!(trace.len(), data.len());
    for (&[score, extra, ms], frame) in trace.iter().zip(data) {
        assert_eq!([score, extra], [frame.2, 0.]);
        assert!(ms.is_finite() && ms >= 0.);
    }
    let record = low.map(|c| {
        c.finish(
            12,
            &json!({"id":"tune-0", "sha256":"wave"}),
            &json!({
                "id":"tune-0", "sha256":"wave", "frames":data.len(), "trace":trace,
                "shadow":"synthetic-sentinel"
            }),
        )
    });
    (visible, record)
}

#[test]
fn exactly_the_26th_and_later_highs_are_hidden_without_editing_the_trace() {
    let mut data = [HIGH; 30];
    data[26].2 = GATE.next_down();
    data[27].2 = 1.;
    data[28].1 = 0.20;
    let (mut expected, baseline) = run(&data, false);
    assert!(baseline.is_none());
    assert_eq!(expected, data.map(|f| f.2));
    expected[25] = 0.;
    expected[27] = 0.;
    let (scores, record) = run(&data, true);
    assert_eq!(scores, expected);
    assert_eq!(
        record,
        Some(json!({
            "schema":"nexa-synthetic-quiet-trigger-v1", "id":"tune-0", "sha256":"wave",
            "index":12, "frames":30, "low26":3, "raw":29, "masked":2, "valid":27
        }))
    );
}

#[test]
fn a_false_start_does_not_hide_a_new_loud_or_voiced_trigger() {
    for (level, speech) in [(0.004_f32.next_up(), 0.), (0., 0.20)] {
        let mut data = [(0., 0., 0.); 53];
        data[25] = (0., 0., 0.9);
        data[26] = (level, speech, 0.8);
        data[51] = HIGH;
        data[52] = HIGH;
        let (scores, record) = run(&data, true);
        assert_eq!(
            [scores[25], scores[26], scores[51], scores[52]],
            [0., 0.8, GATE, 0.]
        );
        assert_eq!(record.unwrap()["low26"], 2);
    }
    // Neither the old run nor a preceding voice activity crosses case boundaries.
    assert_eq!(run(&[HIGH; 25], true).0, [GATE; 25]);
}

#[test]
fn controls_include_digital_silence_and_never_create_a_crossing() {
    for score in [0., GATE.next_down()] {
        let (visible, row) = run(&[(0., 0., score); 300], true);
        assert_eq!(visible, [score; 300]);
        let row = row.unwrap();
        assert_eq!(row["low26"], 275);
        for name in ["raw", "masked", "valid"] {
            assert_eq!(row[name], 0);
        }
    }
}

#[test]
fn malformed_missing_reordered_or_restarted_inference_is_fatal() {
    for len in [0, FRAME_SAMPLES - 1] {
        rejected("nonempty whole frames", || {
            Cursor::new(Arc::from(vec![0.; len]));
        });
    }
    for bad in 0..22 {
        let reason = match bad {
            0 => "unexpected QD10 wake reset",
            1 => "unexpected QD10 reset",
            2 | 6 | 7 | 17 => "invalid QD10 VAD",
            3 | 4 | 13 | 15 => "QD10 frame mismatch",
            5 | 14 => "unexpected QD10 wake",
            12 => "incomplete QD10 inference",
            16 => "QD10 trace crossing mismatch",
            _ => "invalid QD10 wake",
        };
        rejected(reason, || {
            let frame = [0.; FRAME_SAMPLES];
            let other = [0.1; FRAME_SAMPLES];
            let c = Cursor::new(Arc::from(frame));
            let row = json!({"id":"tune-0","sha256":"wave"});
            let mut raw = RawWake {
                primary: GATE,
                bank: None,
                probe: None,
                native_ms: 1.,
            };
            if bad != 0 {
                c.reset_vad();
            }
            c.reset_wake();
            match bad {
                1 => c.reset_vad(),
                2 => c.vad(&frame, f32::NAN),
                3 => c.vad(&other, 0.),
                4 => c.vad(&frame[..10], 0.),
                5 => (),
                6 => c.vad(&frame, 1.1),
                17 => c.vad(&frame, -0.1),
                _ => c.vad(&frame, 0.),
            }
            match bad {
                7 => c.vad(&frame, 0.),
                8 => raw.bank = Some(0.),
                9 => raw.probe = Some(0.),
                10 => raw.primary = -0.1,
                11 => raw.native_ms = f32::INFINITY,
                18 => raw.primary = 1.1,
                19 => raw.primary = f32::NAN,
                20 => raw.native_ms = -1.,
                21 => raw.native_ms = f32::NAN,
                12 => {
                    c.finish(
                        0,
                        &row,
                        &json!({"id":"tune-0","sha256":"wave","trace":[],"frames":0}),
                    );
                    return;
                }
                _ => (),
            }
            c.wake(if bad == 13 { &other } else { &frame }, raw);
            match bad {
                14 => {
                    c.wake(&frame, raw);
                }
                15 => c.vad(&frame, 0.),
                16 => {
                    c.finish(
                        0,
                        &row,
                        &json!({"id":"tune-0","sha256":"wave","trace":[[0.0]],"frames":1}),
                    );
                }
                _ => (),
            };
        });
    }
}

#[test]
fn options_are_exclusive_and_fail_before_loading_models_or_creating_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for (name, value) in [
        ("QUIET_TRIGGER", "1"),
        ("QUIET_TRIGGER", ""),
        ("PRIMARY_ONLY", "0"),
        ("THRESHOLD", "0.401"),
        ("THRESHOLD", "0.4"),
        ("WAKE", "alternate"),
        ("CACHE_READ", "unused"),
        ("CACHE_WRITE", "unused"),
        ("PROBE", "probe"),
        ("PROBE_MIN", "0.90"),
        ("PROBE_SUBORDINATE", "1"),
        ("PROBE_REARM", "1"),
        ("PROBE_DELAY_MS", "0"),
        ("SETTLE_MS", "0"),
        ("GUARD_REJECTIONS", "1"),
        ("TAIL_REPORT", "1"),
        ("PACED", "1"),
        ("FOLLOW_REPORT", "1"),
        ("UNKNOWN", "1"),
    ] {
        let output = command(&root, "synthetic_capture")
            .env(format!("NEXA_LAB_{name}"), value)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("QD10 requires qd10"),
            "{name}"
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    }
}

fn command(root: &Path, entry: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(env::current_exe().unwrap());
    cmd.args(["--ignored", "--exact", entry, "--nocapture"])
        .env_clear()
        .env("NEXA_LAB_BANK", root)
        .env("NEXA_LAB_MODELS", root)
        .env("NEXA_LAB_CAPTURE", root.join("capture.jsonl"))
        .env("NEXA_LAB_PRIMARY_ONLY", "1")
        .env("NEXA_LAB_THRESHOLD", "0.40")
        .env("NEXA_LAB_QUIET_TRIGGER", "qd10");
    cmd
}

#[test]
fn correct_flags_still_require_the_exact_bank_and_two_new_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let reject = |entry, reason: &str| {
        let out = command(&root, entry).output().unwrap();
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(reason),
            "{entry}: {reason}"
        );
    };
    for entry in [
        "ambient::synthetic_ambient",
        "synthetic_activity",
        "synthetic_replay_reference",
        "synthetic_verifier_phase",
        "synthetic_parakeet",
    ] {
        reject(entry, "QD10 requires synthetic_capture");
    }
    let absent = command(&root, "synthetic_capture")
        .env_remove("NEXA_LAB_THRESHOLD")
        .output()
        .unwrap();
    assert!(!absent.status.success());
    assert!(String::from_utf8_lossy(&absent.stderr).contains("QD10 requires qd10"));
    fs::write(root.join("manifest.jsonl"), b"synthetic sentinel").unwrap();
    reject("synthetic_capture", "unexpected QD10 input");
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    for name in ["capture.jsonl.qd10.jsonl", "capture.jsonl"] {
        let path = root.join(name);
        fs::write(&path, b"previous").unwrap();
        reject("synthetic_capture", "QD10 requires new output files");
        assert_eq!(fs::read(&path).unwrap(), b"previous");
        fs::remove_file(path).unwrap();
    }
}

fn rejected(reason: &str, run: impl FnOnce() + std::panic::UnwindSafe) {
    let panic = catch_unwind(run).unwrap_err();
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap();
    assert!(message.contains(reason), "{message}");
}

#[test]
fn only_literal_canonical_new_output_paths_are_valid() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let capture = root.join("capture.jsonl");
    assert_eq!(
        new_destinations(&capture),
        root.join("capture.jsonl.qd10.jsonl")
    );
    std::os::unix::fs::symlink(&root, root.join("alias")).unwrap();
    for path in [
        PathBuf::from("/"),
        PathBuf::from("capture.jsonl"),
        PathBuf::from(format!("{}/", capture.display())),
        PathBuf::from(format!("{}//capture.jsonl", root.display())),
        root.join("alias/capture.jsonl"),
    ] {
        rejected("canonical", || {
            new_destinations(&path);
        });
    }
    std::os::unix::fs::symlink("missing", &capture).unwrap();
    rejected("new output files", || {
        new_destinations(&capture);
    });
    fs::create_dir(root.join(".git")).unwrap();
    rejected("outside Git", || {
        new_destinations(&root.join("other"));
    });
}

#[test]
fn even_a_dangling_git_marker_invalidates_both_inputs_and_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let nested = root.join("nested");
    fs::create_dir(&nested).unwrap();
    let input = nested.join("input");
    fs::File::create_new(&input).unwrap();
    let direct = root.join("capture.jsonl");
    let child = nested.join("capture.jsonl");
    external(&input);
    external(&root);
    assert_eq!(
        new_destinations(&direct),
        root.join("capture.jsonl.qd10.jsonl")
    );
    assert_eq!(
        new_destinations(&child),
        nested.join("capture.jsonl.qd10.jsonl")
    );
    std::os::unix::fs::symlink("missing", root.join(".git")).unwrap();
    rejected("outside Git", || external(&input));
    rejected("outside Git", || external(&root));
    for path in [&direct, &child] {
        rejected("outside Git", || {
            new_destinations(path);
        });
    }
}

#[test]
fn the_capture_name_must_not_create_a_git_marker() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for name in [".git", ".GIT", ".GiT"] {
        rejected("Git marker", || {
            new_destinations(&root.join(name));
        });
    }
    assert_eq!(
        new_destinations(&root.join(".git.jsonl")),
        root.join(".git.jsonl.qd10.jsonl")
    );
    assert_eq!(fs::read_dir(root).unwrap().count(), 0);
}

#[test]
fn only_not_found_proves_absence() {
    use std::io::ErrorKind;
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let marker = root.join(".git");
    assert!(absent(&marker));
    fs::File::create_new(&marker).unwrap();
    let invalid = marker.join("child");
    assert_eq!(
        invalid.symlink_metadata().unwrap_err().kind(),
        ErrorKind::NotADirectory
    );
    assert!(!absent(&invalid));

    // The same marker is inaccessible without directory search permission,
    // or still visible to a privileged runner. Neither proves absence.
    let original = fs::metadata(&root).unwrap().permissions();
    fs::set_permissions(&root, fs::Permissions::from_mode(0o600)).unwrap();
    let probe = marker.symlink_metadata();
    let missing = absent(&marker);
    fs::set_permissions(&root, original).unwrap();
    match probe {
        Err(error) => assert_eq!(error.kind(), ErrorKind::PermissionDenied),
        Ok(metadata) => assert!(metadata.is_file()),
    }
    assert!(!missing);
}

fn sample(index: usize) -> (Cursor, Value, Value) {
    let frame = [0.; FRAME_SAMPLES];
    let c = Cursor::new(Arc::from(frame));
    c.reset_vad();
    c.reset_wake();
    c.vad(&frame, 0.);
    let score = c.wake(
        &frame,
        RawWake {
            primary: GATE,
            bank: None,
            probe: None,
            native_ms: 1.,
        },
    );
    let row = json!({"id":format!("tune-{index}"),"sha256":"a".repeat(64)});
    let result = json!({"id":row["id"],"sha256":row["sha256"],"frames":1,"trace":[[score,0.,1.]]});
    (c, row, result)
}

#[test]
fn identity_is_required_and_checked_against_the_current_row() {
    for key in ["id", "sha256"] {
        for bad in [
            None,
            Some(Value::Null),
            Some(json!(12)),
            Some(json!("different")),
        ] {
            let (c, row, mut result) = sample(0);
            result.as_object_mut().unwrap().remove(key);
            if let Some(value) = bad {
                result[key] = value;
            }
            rejected("QD10 capture identity mismatch", || {
                c.finish(0, &row, &result);
            });
        }
    }
    let (c, row, result) = sample(0);
    let _active = c.clone();
    rejected("active QD10 worker", || {
        c.finish(0, &row, &result);
    });
}

// Only the staging and publication code is exercised here. No real manifest,
// assets or inference are used to manufacture a passing end-to-end run.
fn stage(root: &Path, n: usize) -> Trial {
    let mut trial = Trial {
        manifest: Vec::new(),
        root: root.to_owned(),
        models: root.to_owned(),
        capture: root.join("capture.jsonl"),
        rows: NamedTempFile::new_in(root).unwrap(),
        records: Vec::new(),
        next: 0,
    };
    for index in 0..n {
        let (c, row, result) = sample(index);
        trial.complete(c, &row, &result);
    }
    new_destinations(&trial.capture);
    trial
}

#[test]
fn incomplete_bank_or_final_pin_failure_exposes_neither_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fs::write(root.join("manifest.jsonl"), b"changed").unwrap();
    for (n, reason) in [
        (1, "incomplete QD10 bank"),
        (WAVES, "unexpected QD10 input"),
    ] {
        let trial = stage(&root, n);
        rejected(reason, || trial.finish(n));
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    }
}

#[test]
fn publication_preserves_jsonl_bytes_and_never_replaces_a_late_arrival() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let capture = root.join("capture.jsonl");
    let side = new_destinations(&capture);
    for path in [&capture, &side] {
        let trial = stage(&root, 1);
        fs::write(path, b"previous").unwrap();
        rejected("new output files", || trial.publish());
        assert_eq!(fs::read(path).unwrap(), b"previous");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_file(path).unwrap();
    }
    stage(&root, 1).publish();
    let (_, row, result) = sample(0);
    let record = json!({
        "schema":"nexa-synthetic-quiet-trigger-v1","index":0,"id":row["id"],"sha256":row["sha256"],
        "frames":1,"low26":0,"raw":1,"masked":0,"valid":1
    });
    assert_eq!(fs::read_to_string(capture).unwrap(), format!("{result}\n"));
    assert_eq!(fs::read_to_string(side).unwrap(), format!("{record}\n"));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
}

#[test]
fn a_dangling_arrival_at_either_name_aborts_before_publishing_the_report() {
    for is_report in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let trial = stage(&root, 1);
        let capture = trial.capture.clone();
        let side = new_destinations(&capture);
        let arrival = if is_report { &side } else { &capture };
        let target = root.join("missing");
        std::os::unix::fs::symlink(&target, arrival).unwrap();
        // The final preflight must reject this before either persist, not
        // merely fail when attempting to create the capture.
        rejected("new output files", || trial.publish());
        assert_eq!(fs::read_link(arrival).unwrap(), target);
        assert!(absent(&target));
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    }
}

#[test]
fn a_dangling_capture_after_the_report_is_never_followed_or_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let trial = stage(&root, 1);
    let capture = trial.capture.clone();
    let side = new_destinations(&capture);
    let records = trial.records.clone();
    let target = root.join("missing");
    let collision = trial
        .persist_pair(|| {
            assert_eq!(fs::read(&side).unwrap(), records);
            std::os::unix::fs::symlink(&target, &capture).unwrap();
        })
        .unwrap_err();
    assert_eq!(collision.error.kind(), std::io::ErrorKind::AlreadyExists);
    drop(collision);
    assert_eq!(fs::read_link(capture).unwrap(), target);
    assert!(absent(&target));
    assert_eq!(fs::read(side).unwrap(), records);
    assert_eq!(fs::read_dir(root).unwrap().count(), 2);
}

#[test]
fn a_collision_after_the_report_fails_without_overwriting_or_rolling_back() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let trial = stage(&root, 1);
    let capture = trial.capture.clone();
    let side = new_destinations(&capture);
    let records = trial.records.clone();
    let collision = trial
        .persist_pair(|| {
            // The preflight has succeeded and the first final name exists.
            assert_eq!(fs::read(&side).unwrap(), records);
            let mut other = fs::File::create_new(&capture).unwrap();
            other.write_all(b"other writer").unwrap();
        })
        .unwrap_err();
    assert_eq!(collision.error.kind(), std::io::ErrorKind::AlreadyExists);
    drop(collision);
    assert_eq!(fs::read(&capture).unwrap(), b"other writer");
    assert_eq!(fs::read(&side).unwrap(), records);
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
}
