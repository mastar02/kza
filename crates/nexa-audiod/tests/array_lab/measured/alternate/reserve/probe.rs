//! AR245. One pinned synthetic AR231 row, all four rooms and both orders.
//! Only the witness carries roles and the optional counterfactual.
use super::*;
use std::ffi::OsStr;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

const PLAN_PIN: &str = "7624cd82643cd2e2cc6bae3c2ed2d7e7cc767635b3d589b47a1cfc06e668ded3";
const WAVE_PIN: &str = "ac35891079c25d89abf76872574e4ffe945fc39a1c943e5faed3b200d17496e0";
const SLOT: usize = 192;
const FRAMES: usize = 112;
const FIRST: usize = SLOT * MODES.len() * RUNS;
const LIMIT: usize = FIRST + MODES.len() * RUNS;

fn pinned_plan(path: &Path) -> Plan {
    assert!(path.is_file() && !path.is_symlink());
    let data = std::fs::read(path).unwrap();
    assert_eq!(fingerprint(&data), PLAN_PIN);
    let plan = read_plan(data.as_slice()); // Full 280 x 5 x 8 validation before selection.
    focus(&plan);
    plan
}

fn focus(plan: &Plan) -> &Sample {
    let s = &plan.samples[SLOT];
    assert_eq!(s.id, "holdout-1-013-0");
    assert_eq!(s.sha256, WAVE_PIN);
    assert_eq!((s.onset, s.end, s.samples), (38_400, 58_182, 143_360));
    for t in &plan.trials[FIRST..LIMIT] {
        assert_eq!((t.sample, t.seed), (SLOT, 3_224_287_928));
    }
    s
}

fn compare(option: Option<&OsStr>) -> bool {
    match option {
        None => false,
        Some(s) if s == "1" => true,
        Some(_) => panic!("unsupported rank variant"),
    }
}

fn outputs(paths: [PathBuf; 3]) -> [BufWriter<File>; 3] {
    assert_eq!(paths[1].parent(), paths[2].parent());
    for (i, p) in paths.iter().enumerate() {
        assert!(!paths[..i].contains(p) && !p.try_exists().unwrap() && !p.is_symlink());
    }
    paths.map(|p| BufWriter::new(File::create_new(p).unwrap()))
}

// Preserve the rank snapshot, including f32 bit patterns, as taken before
// finish() accounts for the closing RMS. IDs are local to one election.
fn by_role(mut events: Vec<Value>, rotation: usize) -> Vec<Value> {
    assert!(events.len() <= 2 * FRAMES * ROOMS.len());
    for event in &mut events {
        assert!(event["frame"].as_u64().unwrap() < FRAMES as u64);
        let id = event["id"].as_u64().unwrap();
        let mut current = None;
        for claim in event["active"].as_array_mut().unwrap() {
            let room = ROOMS.iter().position(|r| claim["room"] == *r).unwrap();
            let role = (room + 4 - rotation) % 4;
            claim["role"] = json!(role);
            if claim["id"] == id {
                assert!(current.replace(role).is_none());
            }
        }
        event["role"] = json!(current.unwrap());
    }
    events
}

async fn replay(
    t: &Trial,
    p: &Profile,
    inputs: &[Input; 4],
    observer: &Checked,
    stable: bool,
) -> (Value, Vec<Value>) {
    let arb = if stable {
        WakeArbiter::synthetic_stable_rank(ROOMS)
    } else {
        WakeArbiter::synthetic_rank_witness()
    };
    let mut identical = true;
    let before_frame = |n: usize| {
        if stable {
            // Same causal bit test as measured/rank.rs. Once different,
            // streams never regain eligibility for an identical-PCM tie.
            let frame = |i: usize| &inputs[i].pcm[n * F..(n + 1) * F];
            identical = identical
                && (1..4).all(|i| {
                    frame(0)
                        .iter()
                        .zip(frame(i))
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                });
            arb.synthetic_rank_frame(n, identical);
        } else {
            arb.synthetic_frame(n);
        }
    };
    let observed = tokio::time::timeout(
        Duration::from_secs(15),
        replay_observed(
            t,
            p,
            inputs.clone(),
            arb.clone(),
            before_frame,
            Some(observer),
        ),
    )
    .await
    .unwrap();
    for room in ROOMS {
        let published = observed["publications"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["room"] == room)
            .count();
        assert_eq!(observed["counts"][room]["published"], published);
    }
    (observed, by_role(arb.synthetic_rank_events(), t.rotation))
}

fn line(file: &mut impl Write, row: Value) {
    let bytes = serde_json::to_vec(&row).unwrap();
    assert!(bytes.len() <= 1 << 20);
    file.write_all(&bytes).unwrap();
    file.write_all(b"\n").unwrap();
}

async fn probe(
    plan: &Plan,
    wave: &[f32],
    vad: impl VadEngine,
    wake: impl WakeEngine,
    [traces, mut results, mut witness]: [impl Write; 3],
    compare_stable: bool,
) {
    let sample = focus(plan);
    let mut cache = Cache::new(vad, wake, None, traces);
    for base in (FIRST..LIMIT).step_by(RUNS) {
        let first_trial = &plan.trials[base];
        let profile = &plan.profiles[&first_trial.profile];
        let inputs = [0, 1, 2, 3].map(|role| {
            let mut input = mix(sample, wave, profile, first_trial, role);
            let mut feed = cache.resolve(input.pcm.clone());
            feed.arm = Arm::Primary;
            input.feed = Some(feed);
            input
        });
        let traces = inputs.each_ref().map(|v| &v.feed.as_ref().unwrap().trace);
        let hashes = traces.map(|tr| &tr.hash);
        let first = traces.map(|tr| {
            tr.primary
                .iter()
                .copied()
                .enumerate()
                .find(|&(_, score)| score >= 0.40)
        });
        for (offset, t) in plan.trials[base..base + RUNS].iter().enumerate() {
            let index = base + offset;
            let streams = Streams {
                by_role: inputs.each_ref().map(|v| v.pcm.clone()),
                rotation: t.rotation,
            };
            let observer = Checked { streams, first };
            let (observed, events) = replay(t, profile, &inputs, &observer, false).await;
            let stable = if compare_stable {
                let (candidate, _) = replay(t, profile, &inputs, &observer, true).await;
                json!({"observed": candidate, "changed": candidate != observed})
            } else {
                Value::Null
            };
            line(
                &mut results,
                json!({"index":index,"hashes":hashes,"observed":observed}),
            );
            line(
                &mut witness,
                json!({"index":index,"profile":t.profile,"rotation":t.rotation,
                "order":t.order,"events":events,"stable":stable}),
            );
        }
    }
    cache.flush();
    results.flush().unwrap();
    witness.flush().unwrap();
}

#[cfg(all(target_os = "linux", feature = "hardware"))]
#[tokio::test]
#[ignore = "AR245. Sealed AR231 synthetic slot 192 only. CPU ONNX, no devices."]
async fn synthetic_array_rank_probe() {
    use crate::path;
    use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};

    let stable = compare(std::env::var_os("NEXA_ARRAY_STABLE").as_deref());
    let plan = pinned_plan(&path("NEXA_ARRAY_PLAN"));
    let wave = plan.samples[SLOT].load_wave(&path("NEXA_ARRAY_BANK"));
    let models = path("NEXA_ARRAY_MODELS");
    init_cpu().unwrap();
    let vad = Silero::open(&models.join("vad/silero_vad.onnx")).unwrap();
    let wake = OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap();
    let files = outputs(
        [
            "NEXA_ARRAY_TRACES",
            "NEXA_ARRAY_RESULTS",
            "NEXA_ARRAY_WITNESS",
        ]
        .map(path),
    );
    probe(&plan, &wave, vad, wake, files, stable).await;
}

fn fixture() -> Plan {
    // Only the in-memory doubles use this metadata. The ignored test above
    // authenticates both the full original plan and the WAV before inference.
    let mut plan = read_plan(grid().as_slice());
    let s = &mut plan.samples[SLOT];
    s.sha256 = WAVE_PIN.into();
    s.samples = FRAMES * F;
    s.end = 58_182;
    validate(&plan);
    plan
}

#[test]
fn only_the_registered_focus_files_and_flag_are_accepted() {
    let mut plan = fixture();
    focus(&plan);
    let bad = |p: &Plan| assert!(std::panic::catch_unwind(|| focus(p)).is_err());
    plan.samples[SLOT].end += 1;
    bad(&plan);
    plan.samples[SLOT].end -= 1;
    plan.samples[SLOT].sha256 = "0".repeat(64);
    bad(&plan);
    plan.samples[SLOT].sha256 = WAVE_PIN.into();
    plan.trials[LIMIT - 1].seed += 1;
    bad(&plan);
    assert!(!compare(None));
    assert!(compare(Some(OsStr::new("1"))));
    for s in ["", "0", "true"] {
        assert!(std::panic::catch_unwind(|| compare(Some(OsStr::new(s)))).is_err());
    }

    let tmp = tempfile::tempdir().unwrap();
    let path = |p| tmp.path().join(p);
    let files = [path("traces"), path("results"), path("witness")];
    let mut wrong = files.clone();
    wrong[2] = wrong[1].clone();
    assert!(std::panic::catch_unwind(|| outputs(wrong)).is_err());
    wrong = files.clone();
    wrong[2] = path("elsewhere/witness");
    assert!(std::panic::catch_unwind(|| outputs(wrong)).is_err());
    let [mut traces, _, _] = outputs(files.clone());
    traces.write_all(b"keep").unwrap();
    drop(traces);
    assert!(std::panic::catch_unwind(|| outputs(files.clone())).is_err());
    assert_eq!(std::fs::read(&files[0]).unwrap(), b"keep");
    let other = path("different-plan");
    std::fs::write(&other, grid()).unwrap();
    assert!(std::panic::catch_unwind(|| pinned_plan(&other)).is_err());

    for (frame, id, room) in [(112, 1, ROOMS[0]), (0, 2, ROOMS[0]), (0, 1, "unknown")] {
        let event = json!({"frame":frame, "id":id, "active":[{"id":1,"room":room}]});
        assert!(std::panic::catch_unwind(|| by_role(vec![event], 0)).is_err());
    }
}

#[derive(Default)]
struct Head {
    n: usize,
    quiet: bool,
}

impl VadEngine for Head {
    fn reset(&mut self) {
        self.n = 0;
    }
    fn speech_probability(&mut self, data: &[f32]) -> Result<f32, AudioError> {
        if self.n == 0 {
            self.quiet = frame_rms(data) < 0.0015;
        }
        let n = self.n;
        self.n += 1;
        Ok(match n {
            43 => 0.95,
            42 | 44 if self.quiet => 0.95,
            30..=44 => 0.4,
            _ => 0.02,
        })
    }
}

impl WakeEngine for Head {
    fn reset(&mut self) {
        self.n = 0;
    }
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.n += 1;
        Ok(if self.n == 43 { 0.8 } else { 0. })
    }
}

#[tokio::test]
async fn witness_preserves_the_historical_rows_and_maps_every_rotation() {
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let mut plan = fixture();
    let mut wave = vec![0.; FRAMES * F];
    wave[30 * F..38 * F].fill(0.3125);
    wave[38 * F..45 * F].fill(0.015625);
    let (mut traces, mut results, mut witness) = (vec![], vec![], vec![]);
    probe(
        &plan,
        &wave,
        Head::default(),
        Head::default(),
        [&mut traces, &mut results, &mut witness],
        true,
    )
    .await;

    // The ordinary AR231 runner numbers a test subset from zero. Check
    // the byte representation after restoring only the global row index.
    let mut sources = vec![vec![]; SAMPLES];
    sources[SLOT] = wave;
    plan.trials = plan.trials.drain(FIRST..LIMIT).collect();
    let (mut old_traces, mut old_rows) = (vec![], vec![]);
    run(
        &plan,
        &sources,
        Head::default(),
        Head::default(),
        &mut old_traces,
        &mut old_rows,
    )
    .await;
    assert!(!traces.is_empty() && traces == old_traces);
    let mut previous = vec![];
    for mut row in rows(&old_rows) {
        row["index"] = json!(FIRST + row["index"].as_u64().unwrap() as usize);
        line(&mut previous, row);
    }
    assert!(results == previous);

    let native = rows(&results);
    assert_eq!(native.len(), 40);
    let evidence = rows(&witness);
    assert_eq!(evidence.len(), 40);
    for (j, w) in evidence.iter().enumerate() {
        let t = &plan.trials[j];
        assert_eq!(w["index"], 7680 + j);
        assert_eq!(w["profile"], t.profile);
        assert_eq!(w["rotation"], t.rotation);
        assert_eq!(w["order"], json!(t.order));
        let events = w["events"].as_array().unwrap();
        assert_eq!(events.len(), 8);
        for (i, e) in events.iter().enumerate() {
            assert_eq!(e["role"], t.order[i % 4]);
            assert_eq!(e["event"], if i < 4 { "begin" } else { "finish" });
            for c in e["active"].as_array().unwrap() {
                let role = c["role"].as_u64().unwrap() as usize;
                assert_eq!(c["room"], ROOMS[(role + t.rotation) % 4]);
            }
        }
        let stable = &w["stable"];
        assert_eq!(
            stable["changed"],
            stable["observed"] != native[j]["observed"]
        );
        if t.profile == "skew" {
            assert_eq!(stable["changed"], j % 2 == 1);
            assert_eq!(
                stable["observed"]["publications"][0]["room"],
                ROOMS[t.rotation]
            );
        }
    }
}
