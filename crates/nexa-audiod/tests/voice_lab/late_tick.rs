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
const VARS: [&str; 9] = [
    "NEXA_HX856_SOURCE",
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

/// Delivery is observed at the native getter, after the bank and primary
/// were consumed. Index belongs to the cache, not the pulse generator.
#[derive(Default)]
pub(super) struct Meter {
    frames: usize,
    first: Option<usize>,
}

impl Meter {
    fn observe(&mut self, index: usize, score: f32) {
        assert_eq!(index, self.frames + 1, "skipped or repeated probe read");
        if score == 0.90 {
            assert!(self.first.is_none(), "second probe pulse");
            self.first = Some(index);
        } else {
            assert_eq!(score.to_bits(), 0.0_f32.to_bits());
        }
        self.frames = index;
    }

    fn check(&self, n: usize, tick: Option<usize>) -> u32 {
        assert_eq!(self.frames, n);
        assert_eq!(self.first, tick);
        u32::try_from(self.first.unwrap_or_default()).unwrap()
    }
}

impl super::Cursor {
    fn begin_meter(&self) {
        let mut stream = self.0.lock().unwrap();
        assert!(stream.replay && stream.bank && !stream.probe);
        assert_eq!(stream.phase, super::Phase::Start);
        assert_eq!(stream.index, 0);
        assert!(stream.meter.is_none());
        stream.meter = Some(Meter::default());
    }

    pub(crate) fn observe_tick(&self, consumed: usize, value: f32) {
        let mut stream = self.0.lock().unwrap();
        assert_eq!(stream.phase, super::Phase::Vad);
        assert_eq!(stream.index, consumed);
        stream.meter.as_mut().unwrap().observe(consumed, value);
    }

    fn end_meter(&self, tick: Option<usize>) -> (usize, u32) {
        let mut stream = self.0.lock().unwrap();
        let meter = stream.meter.take().unwrap();
        (
            meter.frames,
            meter.check(stream.wave.signal.frames.len(), tick),
        )
    }
}

fn source(path: &Path, table: &Path, pin: &str) -> String {
    assert_eq!(path.canonicalize().unwrap(), path);
    assert_eq!(path.parent(), table.parent());
    assert!(path.metadata().unwrap().len() <= 8192);
    let bytes = input(path);
    let identity = sha(&bytes);
    assert_eq!(identity, SOURCE);
    let line = format!("{pin}  {}", table.to_str().unwrap());
    assert_eq!(
        std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .filter(|&s| s == line)
            .count(),
        1
    );
    identity
}

fn environment() {
    for (key, _) in env::vars_os() {
        if key.as_encoded_bytes().starts_with(b"NEXA_") {
            assert!(
                key.to_str().is_some_and(|v| VARS.contains(&v)),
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
    run(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "HX894 synthetic geometry with pulse and publication diagnostics only"]
async fn temporal_diagnostics() {
    run(true).await;
}

async fn run(observe: bool) {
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
    assert!(!observe || arm == Arm::Geometry);
    let mut stages = Vec::new();
    let inverse = reverse(&env::var("NEXA_HX856_ORDER").unwrap());
    let mut cache = Cache::open(&root, &models, &head, true, None, &out).unwrap();
    let rejections = cache.configure_guard_pressure(OsStr::new(&flag), 0.40, 0, false);
    let (mut plan, pin) = mask(&table, &cache.request.manifest, cache.count);
    let inventory = path("NEXA_HX856_SOURCE");
    let source_pin = source(&inventory, &table, &pin);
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
    let mut truncated = 0_usize;
    let mut observed_frames = 0_usize;
    let mut ticks = Vec::with_capacity(4 * cache.count);
    let mut frames = 0_usize;
    for ((row, samples), (id, wav, n, tick, eligible)) in waves.into_iter().zip(plan.rows) {
        assert_eq!(row["id"], id);
        assert_eq!(row["sha256"], wav);
        assert_eq!(row["split"], plan.split);
        assert_eq!(n.checked_mul(FRAME_SAMPLES), Some(samples.len()));
        let pulse = arm.pulse(n, tick, eligible);
        frames += n;
        let planned = tick.is_some() && (arm == Arm::Geometry || (arm != Arm::Silent && eligible));
        truncated += usize::from(planned && pulse.is_none());
        room.input = Input::temporal(pulse, n);
        let pcm = Arc::<[f32]>::from(samples);
        let cursor = cache.start(&row, Arc::clone(&pcm));
        cursor.begin_meter();
        let screen = observe.then(|| {
            Arc::new(nexa_audiod::runtime::LabProbeScreen::diagnostic(
                crate::live_words::accepts,
            ))
        });
        let replay = room.replay(
            pcm,
            None,
            None,
            Some(Observation::Cache(cursor.clone())),
            None,
            screen
                .as_ref()
                .map(|s| crate::live_screen::Trial::Screen(s.clone())),
        );
        let mut result = tokio::time::timeout(Duration::from_secs(12), replay)
            .await
            .unwrap();
        result["id"] = row["id"].clone();
        result["sha256"] = row["sha256"].clone();
        result["threshold"] = json!(room.threshold);
        let (observed, delivered) = cursor.end_meter(pulse);
        observed_frames += observed;
        pulses += usize::from(delivered != 0);
        ticks.extend_from_slice(&delivered.to_le_bytes());
        // replay has joined both workers. Never wait for an additional
        // verification, nor infer a particular clip from its score or text.
        if let Some(log) = screen {
            let log = Arc::try_unwrap(log).unwrap();
            stages.push((id, log.snapshot().unwrap()));
        }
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
    assert_eq!(source(&inventory, &table, &pin), source_pin);
    assert_eq!(observed_frames, frames);
    let report = json!({
        "schema": "nexa-synthetic-hx856-run-v2",
        "observed_frames": observed_frames, "truncated": truncated,
        "ticks_sha256": sha(&ticks),
        "synthetic_only": true, "production_authorized_by_report": false,
        "physical_actions_measured": false, "independent_validation": false,
        "source_sha256": source_pin, "plan_sha256": pin, "split": plan.split,
        "arm": name, "inverse": inverse, "guard_rejections": rejections,
        "cases": cache.count, "frames": frames, "pulses": pulses,
        "manifest_sha256": cache.request.manifest, "cache_sha256": loaded,
        "capture_sha256": sha(&cache.capture),
    });
    let report = if observe {
        assert_eq!(stages.len(), cache.processed);
        json!({
            "schema": "nexa-synthetic-hx894-run-v1",
            "base": report,
            "stages": stages,
        })
    } else {
        assert!(stages.is_empty());
        report
    };
    // Publish the receipt first. Readers must validate the pair and the
    // outer campaign seal, never process a stand-alone file.
    publish(&cache.report, &serde_json::to_vec(&report).unwrap());
    publish(&out, &cache.capture);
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

#[test]
fn marker_receipt_is_derived_from_complete_non_repeating_reads() {
    fn observed(scores: &[(usize, f32)], n: usize, tick: Option<usize>) -> u32 {
        let mut m = Meter::default();
        for &(i, s) in scores {
            m.observe(i, s);
        }
        m.check(n, tick)
    }
    let good = [(1, 0.), (2, 0.90)];
    assert_eq!(observed(&good, 2, Some(2)), 2);
    assert_eq!(observed(&[(1, 0.)], 1, None), 0);
    for (r, n, t) in [
        (&good[..], 2, None),
        (&good[..], 2, Some(1)),
        (&good[..1], 2, None),
        (&good[1..], 1, Some(1)),
        (&[(1, 0.9), (2, 0.9)][..], 2, Some(1)),
        (&[(1, 0.), (1, 0.)][..], 2, None),
        (&[(1, -0.)][..], 1, None),
        (&[(1, 0.90_f32.next_down())][..], 1, Some(1)),
        (&[(1, f32::NAN)][..], 1, None),
    ] {
        assert!(std::panic::catch_unwind(|| observed(r, n, t)).is_err());
    }
}

#[test]
fn only_an_authenticated_plan_and_its_source_are_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().canonicalize().unwrap();
    let table = path.join("mask.json");
    let inventory = path.join("inventory");
    let link = path.join("linked");
    std::fs::write(&table, b"invalid").unwrap();
    std::os::unix::fs::symlink(&table, &link).unwrap();
    let pin = sha(b"invalid");
    std::fs::write(&inventory, format!("{pin}  {}\n", table.display())).unwrap();
    assert!(std::panic::catch_unwind(|| source(&inventory, &table, &pin)).is_err());
    assert!(std::panic::catch_unwind(|| mask(&link, BANKS[0].0, BANKS[0].1)).is_err());
    std::fs::File::create(&table)
        .unwrap()
        .set_len(256 * 1024 + 1)
        .unwrap();
    assert!(std::panic::catch_unwind(|| mask(&table, BANKS[0].0, BANKS[0].1)).is_err());
}
