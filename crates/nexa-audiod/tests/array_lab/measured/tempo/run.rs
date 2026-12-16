//! Write once per distinct mixture, then reopen the complete set before
//! entering the simulated capture loop. Never use device or home clients.
use super::*;
use crate::{
    AudioRpc, Driver, Empty, Plan, Request, SharedShadow, SubscribeUtterancesRequest, Trial,
    WakeArbiter, path, simulated_service, synthesize,
};
use nexa_audiod::traits::ShadowStt;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{OpenOptions, read};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::time::{Duration, Instant};

const TUNE: &str = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da";
const PROFILES: [&str; 4] = ["clear", "gain", "tie", "quiet"];

fn output(path: &Path) -> std::fs::File {
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .unwrap()
}

fn private(root: &Path, directory: &Path) {
    assert_eq!(directory.parent().unwrap(), root);
    assert_eq!(directory.canonicalize().unwrap(), directory);
    assert_eq!(
        directory.metadata().unwrap().permissions().mode() & 0o777,
        0o700
    );
}

fn checked(path: &Path, expected: &str) -> Vec<u8> {
    assert!(path.is_file() && !path.is_symlink());
    let bytes = read(path).unwrap();
    assert_eq!(fingerprint(&bytes), expected);
    bytes
}

struct Matrix {
    plan: Plan,
    waves: Vec<Vec<f32>>,
}

impl Matrix {
    fn load(root: &Path, out: &Path, plan_sha: &str) -> Self {
        let bank = root.join("tune");
        assert!(!bank.is_symlink());
        let manifest = checked(&bank.join("manifest.jsonl"), TUNE);
        let catalog = std::str::from_utf8(&manifest)
            .unwrap()
            .lines()
            .map(|line| {
                let row: Value = serde_json::from_str(line).unwrap();
                (row["id"].as_str().unwrap().to_owned(), row)
            })
            .collect::<BTreeMap<_, _>>();
        let plan: Plan =
            serde_json::from_slice(&checked(&out.join("plan.json"), plan_sha)).unwrap();
        assert_eq!(
            (plan.samples.len(), plan.profiles.len(), plan.trials.len()),
            (72, 4, 288)
        );
        let waves = plan
            .samples
            .iter()
            .enumerate()
            .map(|(n, s)| {
                let index = if n % 24 < 19 { n % 24 } else { n % 24 + 34 };
                assert_eq!(s.id, format!("tune-{}-{index:03}-0", n / 24));
                let row = &catalog[&s.id];
                assert_eq!(row["sha256"], s.sha256);
                assert_eq!(row["samples"], s.samples);
                assert_eq!(row["onset"], s.onset);
                assert_eq!(row["end"], s.end);
                s.load(&bank)
            })
            .collect();
        for (i, t) in plan.trials.iter().enumerate() {
            assert_eq!(t.sample, i / 4);
            assert_eq!(t.profile, PROFILES[i % 4]);
            assert_eq!(t.rotation, 0);
            let p = &plan.profiles[&t.profile];
            assert!(p.loss.is_none() && p.hit.is_none());
            let mut order = t.order;
            order.sort_unstable();
            assert_eq!(order, [0, 1, 2, 3]);
        }
        Self { plan, waves }
    }

    fn channels(&self, t: &Trial) -> [Input; 4] {
        std::array::from_fn(|role| {
            synthesize(
                &self.plan.samples[t.sample],
                &self.waves[t.sample],
                &self.plan.profiles[&t.profile],
                role,
                t.seed,
            )
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Link {
    index: usize,
    pcm_sha256: [String; 4],
}

#[cfg(all(target_os = "linux", feature = "hardware"))]
fn measure(matrix: &Matrix, root: &Path, out: &Path) {
    use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};
    let models = root.join("assets/models");
    init_cpu().unwrap();
    let vad = Silero::open(&models.join("vad/silero_vad.onnx")).unwrap();
    let models =
        std::array::from_fn(|_| OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap());
    let mut session = Session::new(vad, models);
    let mut traces = std::io::BufWriter::new(output(&out.join("trace.jsonl")));
    let mut links = std::io::BufWriter::new(output(&out.join("links.jsonl")));
    let mut seen = BTreeSet::new();
    for (index, t) in matrix.plan.trials.iter().enumerate() {
        let pcm_sha256 = matrix.channels(t).map(|input| {
            let key = sha(&input.pcm);
            if seen.insert(key.clone()) {
                let motion = session.measure(&input.pcm);
                assert_eq!(key, motion.pcm_sha256);
                serde_json::to_writer(&mut traces, &motion).unwrap();
                writeln!(traces).unwrap();
            }
            key
        });
        serde_json::to_writer(&mut links, &Link { index, pcm_sha256 }).unwrap();
        writeln!(links).unwrap();
    }
    traces.flush().unwrap();
    links.flush().unwrap();
}

struct Reject;
impl ShadowStt for Reject {
    fn additional_only(&self) -> bool {
        true
    }
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        Ok(String::new())
    }
}

async fn consume(inputs: [Input; 4], motions: [&Motion; 4], order: [usize; 4]) {
    let service = simulated_service();
    let _subscription = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let verifier = Arc::new(SharedShadow::new(Reject));
    let audits: [Audit; 4] = std::array::from_fn(|_| Audit::default());
    let frames = inputs[0].voiced.len();
    let mut iter = inputs.into_iter();
    let mut drivers: [Driver; 4] = std::array::from_fn(|room| {
        let mut input = iter.next().unwrap();
        assert_eq!(input.voiced.len(), frames);
        motions[room].bind(&mut input);
        Driver::spawn_with(
            room,
            input,
            service.clone(),
            arbiter.clone(),
            |primary| motions[room].playback(primary, audits[room].clone()),
            verifier.clone(),
        )
    });
    for driver in &mut drivers {
        assert_eq!(driver.ready.recv().await, Some(0));
    }
    let start = Instant::now();
    for n in 0..frames {
        for room in order {
            drivers[room].advance(n, false).await;
        }
    }
    assert!(start.elapsed() < Duration::from_millis(1500));
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(status.microphones.len(), 4);
    for m in status.microphones {
        assert_eq!(m.frames_captured as usize, frames);
        assert_eq!(m.recoveries, 0);
    }
    for d in &drivers {
        d.shutdown.send_replace(true);
    }
    for d in drivers {
        d.worker.await.unwrap();
    }
    for (audit, motion) in audits.iter().zip(motions) {
        audit.verify(motion);
    }
}

fn lines<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Vec<T> {
    assert!(bytes.ends_with(b"\n"));
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

async fn replay(matrix: &Matrix, trace_bytes: &[u8], link_bytes: &[u8]) -> Value {
    let mut traces = BTreeMap::new();
    for motion in lines::<Motion>(trace_bytes) {
        motion.validate();
        assert!(traces.insert(motion.pcm_sha256.clone(), motion).is_none());
    }
    let links = lines::<Link>(link_bytes);
    assert_eq!(links.len(), matrix.plan.trials.len());
    let mut used = BTreeSet::new();
    let mut frames = 0;
    for (index, (t, link)) in matrix.plan.trials.iter().zip(links).enumerate() {
        assert_eq!(link.index, index);
        let motions = link.pcm_sha256.each_ref().map(|key| {
            used.insert(key.clone());
            let motion = &traces[key];
            frames += motion.vad.len();
            motion
        });
        let job = consume(matrix.channels(t), motions, t.order);
        tokio::time::timeout(Duration::from_secs(8), job)
            .await
            .unwrap();
    }
    assert_eq!(traces.len(), used.len());
    json!({"frames":frames,"distinct":traces.len(),"trace_sha256":fingerprint(trace_bytes),
        "links_sha256":fingerprint(link_bytes),"scenes":matrix.plan.trials.len()})
}

fn argument(name: &str) -> String {
    std::env::var(name).unwrap()
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR5-A. Run the sealed launcher tests-v2/voice_lab/array_tempo.py"]
async fn synthetic_array_tempo() {
    let root = path("NEXA_TEMPO_ROOT");
    assert_eq!(root.canonicalize().unwrap(), root);
    assert!(!root.ancestors().any(|p| p.join(".git").exists()));
    let out = path("NEXA_TEMPO_OUT");
    private(&root, &out);
    let proof = path("NEXA_TEMPO_PROOF_DIR");
    private(&root, &proof);
    let plan_sha = argument("NEXA_TEMPO_PLAN_SHA256");
    let matrix = Matrix::load(&root, &out, &plan_sha);
    let (traces, links) = match argument("NEXA_TEMPO_MODE").as_str() {
        #[cfg(all(target_os = "linux", feature = "hardware"))]
        "measure" => {
            assert_eq!(proof, out);
            measure(&matrix, &root, &out);
            (
                read(out.join("trace.jsonl")).unwrap(),
                read(out.join("links.jsonl")).unwrap(),
            )
        }
        "replay" => {
            assert_ne!(proof, out);
            (
                checked(
                    &out.join("trace.jsonl"),
                    &argument("NEXA_TEMPO_TRACE_SHA256"),
                ),
                checked(
                    &out.join("links.jsonl"),
                    &argument("NEXA_TEMPO_LINKS_SHA256"),
                ),
            )
        }
        _ => panic!("unknown PR5 mode"),
    };
    let mut result = replay(&matrix, &traces, &links).await;
    result["plan_sha256"] = json!(plan_sha);
    writeln!(output(&proof.join("proof.json")), "{result}").unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn four_independent_consumers_drain_the_same_trace_through_the_final_frame() {
    let (input, motion) = super::tests::fixture();
    tokio::time::timeout(
        Duration::from_secs(5),
        consume(
            std::array::from_fn(|_| input.clone()),
            [&motion; 4],
            [3, 1, 2, 0],
        ),
    )
    .await
    .unwrap();
}
