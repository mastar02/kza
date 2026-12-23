//! HX856. Offline binary marker through the native room and verifier.
//! Only the three frozen synthetic splits. No access to input devices.

use super::{BANKS, Cache, input, publish, sha};
use crate::{
    FRAME_SAMPLES, Lab, Observation, OpenWakeWord, Parakeet, SharedShadow, Silero, Verifier,
    WakeBank, cases, init_cpu, probe_input::Input,
};
use serde::Deserialize;
use serde_json::json;
use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// Order agrees with BANKS. Each digest pins the full manifest-ordered plan,
// including the WAV digests and all abstentions, before the first replay.
const PLANS: [(&str, &str); 3] = [
    (
        "tune",
        "7b619849579a106e1f4562df8c2b99b495ad15c905ca368b859bff4b3bcebf2e",
    ),
    (
        "guard",
        "dd7b564dd596e01d4ec290e3e4493dd56f697a8ae556f1ddf402088ecc9f8f3c",
    ),
    (
        "holdout",
        "40c02552ad76f382049c3dd84b82e8f0896aad28490df86f73fd1b41f7fe6d64",
    ),
];
const SOURCE: &str = "10202ed4300f6635f9275d8adcb4c8f058527b414b0c51eeaa276c108ab35f4b";
const VARS: [&str; 8] = [
    "NEXA_LAB_BANK",
    "NEXA_LAB_MODELS",
    "NEXA_LAB_CAPTURE",
    "NEXA_LAB_CACHE_READ",
    "NEXA_LAB_GUARD_REJECTIONS",
    "NEXA_HX856_PLAN",
    "NEXA_HX856_ARM",
    "NEXA_HX856_ORDER",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    split: String,
    rows: Vec<(String, String, usize, Option<usize>, bool)>,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Arm {
    Silent,
    Geometry,
    Instant,
    Budget,
    Delayed,
}

impl Arm {
    fn parse(name: &str) -> Self {
        match name {
            "silent" => Self::Silent,
            "geometry" => Self::Geometry,
            "instant" => Self::Instant,
            "budget" => Self::Budget,
            "delayed" => Self::Delayed,
            _ => panic!("unknown synthetic arm"),
        }
    }

    fn pulse(self, frames: usize, tick: Option<usize>, eligible: bool) -> Option<usize> {
        assert!(frames > 0 && (!eligible || tick.is_some()));
        let close = tick?;
        assert!((1..=frames).contains(&close));
        let delay = match self {
            Self::Silent => return None,
            Self::Geometry => 1,
            _ if !eligible => return None,
            Self::Instant => 0,
            Self::Budget => 1,
            Self::Delayed => 2,
        };
        close.checked_add(delay).filter(|&n| n <= frames)
    }
}

fn reverse(name: &str) -> bool {
    match name {
        "forward" => false,
        "inverse" => true,
        _ => panic!("unknown synthetic order"),
    }
}

fn mask(path: &Path, manifest: &str, count: usize) -> (Plan, String) {
    assert_eq!(path.canonicalize().unwrap(), path);
    assert!(path.metadata().unwrap().len() <= 256 * 1024);
    let bytes = input(path);
    let pin = sha(&bytes);
    let index = PLANS.iter().position(|&(_, p)| p == pin).unwrap();
    assert_eq!(BANKS[index], (manifest, count));
    let plan: Plan = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(plan.schema, "nexa-synthetic-hx856-v1");
    assert_eq!(plan.split, PLANS[index].0);
    assert_eq!(plan.rows.len(), count);
    (plan, pin)
}

fn lab(models: &Path, head: &Path, guard_rejections: u8) -> Lab {
    init_cpu().unwrap();
    let open = || OpenWakeWord::open(head).unwrap();
    Lab {
        guard_rejections,
        input: Input::Mixed, // Replaced for each wave, including silent controls.
        probe_delay_ms: 0,
        settle_ms: 0,
        probe: None,
        vad: Arc::new(Mutex::new(
            Silero::open(&models.join("vad/silero_vad.onnx")).unwrap(),
        )),
        wake: Arc::new(Mutex::new(WakeBank::new(open(), Some([open(), open()])))),
        verifier: Arc::new(SharedShadow::new(Verifier(
            Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3")).unwrap(),
        ))),
        threshold: 0.40,
    }
}

fn environment() {
    for (key, _) in env::vars_os() {
        if key.as_encoded_bytes().starts_with(b"NEXA_") {
            assert!(
                VARS.contains(&key.to_str().unwrap()),
                "unexpected Nexa setting"
            );
        }
    }
    for name in VARS {
        assert!(env::var_os(name).is_some_and(|v| !v.is_empty()));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "HX856 synthetic BA14 read cache and sealed KS840 plans only"]
async fn temporal_capture() {
    environment();
    let path = |name| PathBuf::from(env::var_os(name).unwrap());
    let root = path("NEXA_LAB_BANK");
    let models = path("NEXA_LAB_MODELS");
    let out = path("NEXA_LAB_CAPTURE");
    let table = path("NEXA_HX856_PLAN");
    let head = models.join("wakeword/nexa.onnx");
    let flag = env::var("NEXA_LAB_GUARD_REJECTIONS").unwrap();
    assert!(flag.starts_with("ba14/"));
    let name = env::var("NEXA_HX856_ARM").unwrap();
    let arm = Arm::parse(&name);
    let inverse = reverse(&env::var("NEXA_HX856_ORDER").unwrap());
    let mut cache = Cache::open(&root, &models, &head, true, None, &out).unwrap();
    let rejections = cache.configure_guard_pressure(OsStr::new(&flag), 0.40, 0, false);
    let (mut plan, pin) = mask(&table, &cache.request.manifest, cache.count);
    // Verify every original WAV first. Reversal never changes sample time.
    let mut waves: Vec<_> = cases(root).collect();
    assert_eq!(waves.len(), plan.rows.len());
    if inverse {
        waves.reverse();
        plan.rows.reverse();
        cache.data.waves.make_contiguous().reverse();
    }
    let mut room = lab(&models, &head, rejections);
    let mut pulses = 0_usize;
    let mut frames = 0_usize;
    for ((row, samples), (id, wav, n, tick, eligible)) in waves.into_iter().zip(plan.rows) {
        assert_eq!(row["id"], id);
        assert_eq!(row["sha256"], wav);
        assert_eq!(row["split"], plan.split);
        assert_eq!(n.checked_mul(FRAME_SAMPLES), Some(samples.len()));
        let pulse = arm.pulse(n, tick, eligible);
        frames += n;
        pulses += usize::from(pulse.is_some());
        room.input = Input::temporal(pulse, n);
        let pcm = Arc::<[f32]>::from(samples);
        let cursor = cache.start(&row, Arc::clone(&pcm));
        let replay = room.replay(
            pcm,
            None,
            None,
            Some(Observation::Cache(cursor.clone())),
            None,
            None,
        );
        let mut result = tokio::time::timeout(Duration::from_secs(12), replay)
            .await
            .unwrap();
        result["id"] = row["id"].clone();
        result["sha256"] = row["sha256"].clone();
        result["threshold"] = json!(room.threshold);
        cache.complete(cursor, &result, None, None);
    }

    // A temporal run may never be mistaken for an ordinary cache receipt.
    // Repeat the read-mode integrity checks before publishing either file.
    assert_eq!(frames, cache.frames);
    assert_eq!(cache.count, cache.processed);
    assert!(cache.data.waves.is_empty());
    assert_eq!(cache.request, cache.assets.key());
    assert_eq!(sha(&input(&table)), pin);
    let loaded = cache.loaded_sha256().unwrap();
    assert_eq!(sha(&input(&cache.path)), loaded);
    let report = json!({
        "schema": "nexa-synthetic-hx856-run-v1",
        "synthetic_only": true, "production_authorized_by_report": false,
        "physical_actions_measured": false, "independent_validation": false,
        "source_sha256": SOURCE, "plan_sha256": pin, "split": plan.split,
        "arm": name, "inverse": inverse, "guard_rejections": rejections,
        "cases": cache.count, "frames": frames, "pulses": pulses,
        "manifest_sha256": cache.request.manifest, "cache_sha256": loaded,
        "capture_sha256": sha(&cache.capture),
    });
    publish(&out, &cache.capture);
    publish(&cache.report, &serde_json::to_vec(&report).unwrap());
}

#[test]
fn pulses_never_precede_the_window_or_extend_the_wave() {
    for (name, delay) in [
        ("silent", None),
        ("geometry", Some(1)),
        ("instant", Some(0)),
        ("budget", Some(1)),
        ("delayed", Some(2)),
    ] {
        let arm = Arm::parse(name);
        for frames in 1..=50 {
            assert_eq!(arm.pulse(frames, None, false), None);
            for tick in 1..=frames {
                for eligible in [true, false] {
                    let expected = delay
                        .map(|d| tick + d)
                        .filter(|&k| (eligible || name == "geometry") && k <= frames);
                    assert_eq!(arm.pulse(frames, Some(tick), eligible), expected);
                }
            }
        }
    }
    for (n, t, eligible) in [
        (0, None, false),
        (7, Some(0), false),
        (7, Some(8), true),
        (7, None, true),
    ] {
        assert!(std::panic::catch_unwind(|| Arm::Silent.pulse(n, t, eligible)).is_err());
    }
    assert_eq!(Arm::Delayed.pulse(usize::MAX, Some(usize::MAX), true), None);
    assert!(reverse("inverse") && !reverse("forward"));
    for unknown in ["", "Budget", " delayed", "reverse", "0"] {
        assert!(std::panic::catch_unwind(|| Arm::parse(unknown)).is_err());
        assert!(std::panic::catch_unwind(|| reverse(unknown)).is_err());
    }
}

#[test]
fn synthetic_plans_cannot_be_substituted_or_mixed_with_detectors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().canonicalize().unwrap().join("bank.json");
    std::fs::write(
        &path,
        br#"{"schema":"nexa-synthetic-hx856-v1","split":"tune","rows":[]}"#,
    )
    .unwrap();
    for &(manifest, n) in &BANKS[..3] {
        assert!(std::panic::catch_unwind(|| mask(&path, manifest, n)).is_err());
    }
    for extra in [
        "NEXA_LAB_PROBE",
        "NEXA_LAB_SETTLE_MS",
        "NEXA_LAB_CACHE_WRITE",
        "NEXA_HX856_REPEAT",
    ] {
        let mut cmd = std::process::Command::new(env::current_exe().unwrap());
        cmd.args([
            "--ignored",
            "--exact",
            "inference_cache::late_tick::temporal_capture",
            "--nocapture",
        ])
        .env_clear()
        .env(extra, "1");
        for name in VARS {
            cmd.env(name, &path);
        }
        let result = cmd.output().unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("unexpected Nexa setting"));
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
