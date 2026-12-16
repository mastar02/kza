//! Frozen synthetic PCM and raw ONNX decisions from the delay witness.
//! No model reload, microphone, hardware feature or physical action.
use super::*;
use crate::{WakeArbiter, path, replay_with};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read};
use std::path::Path;

const PLAN: &str = "fc260f712f95a3464da1f7b04bf3dee63519d508d79557dc931315c91fa56d23";
const TRACES: &str = "42ae05f7d054fd35e067e878a0f1c45b9603f4fd9063a7a35822efd481326ba5";
const OBSERVED: &str = "6bb99cd6a35fb2e8890b218c3b834dcc61c5f4f12f2e94ba304112d7bc0736b5";

fn pinned(path: &Path, pin: &str) -> BufReader<File> {
    assert!(path.is_file() && !path.is_symlink());
    let mut file = File::open(path).unwrap();
    let mut hash = Hasher::new(&SHA256);
    let mut buf = [0; 8192];
    loop {
        let read = file.read(&mut buf).unwrap();
        if read == 0 {
            break;
        }
        hash.update(&buf[..read]);
    }
    assert_eq!(hex(hash), pin);
    std::io::Seek::rewind(&mut file).unwrap();
    BufReader::new(file)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bits {
    pcm_sha256: String,
    vad: Vec<u32>,
    primary: Vec<u32>,
    probe: Vec<u32>,
}

fn traces(file: &Path) -> BTreeMap<String, Arc<Trace>> {
    let mut cache = BTreeMap::new();
    for line in pinned(file, TRACES).lines() {
        let bits: Bits = serde_json::from_str(&line.unwrap()).unwrap();
        let frames = bits.vad.len();
        let scores = |raw: Vec<u32>| {
            assert_eq!(raw.len(), frames);
            let values: Vec<_> = raw.into_iter().map(f32::from_bits).collect();
            assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
            values
        };
        let trace = Trace {
            hash: bits.pcm_sha256,
            vad: scores(bits.vad),
            primary: scores(bits.primary),
            probe: scores(bits.probe),
        };
        assert!(cache.insert(trace.hash.clone(), Arc::new(trace)).is_none());
    }
    cache
}

fn focus(trial: &Trial) -> Option<(&'static str, Arm)> {
    if trial.rotation != 0 {
        return None;
    }
    match (trial.sample, trial.profile.as_str()) {
        (27, "gain_1111" | "gain_1102" | "gain_1120") => Some(("primary", Arm::Primary)),
        (20 | 24, "disconnected") | (20, "tie") => Some(("all_p12", Arm::Hypothetical)),
        _ => None,
    }
}

#[tokio::test]
#[ignore = "Synthetic six-pair diagnostic. See STABLE_RANK.md"]
async fn delayed_rank_witness() {
    let config = path("NEXA_ARRAY_PLAN");
    let plan: Plan = serde_json::from_reader(pinned(&config, PLAN)).unwrap();
    let cache = traces(&config.with_file_name("trace.jsonl"));
    let mut baseline = pinned(&config.with_file_name("observed.jsonl"), OBSERVED).lines();
    let mut output = BufWriter::new(File::create_new(path("NEXA_ARRAY_RESULTS")).unwrap());
    let mut examined = 0;
    for (index, trial) in plan.trials.iter().enumerate() {
        let line = baseline.next().unwrap().unwrap();
        let Some((arm, mode)) = focus(trial) else {
            continue;
        };
        let saved: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(saved["index"], index);
        let sample = &plan.samples[trial.sample];
        let pcm = sample.load(&path("NEXA_ARRAY_BANK"));
        let profile = &plan.profiles[&trial.profile];
        let views = [0, 1, 2, 3].map(|role| {
            let mut input = synthesize(sample, &pcm, profile, role, trial.seed);
            let key = sha(&input.pcm);
            assert_eq!(saved["observed"]["pcm"][role], key);
            let trace = cache[&key].clone();
            assert_eq!(trace.vad.len(), input.voiced.len());
            input.feed = Some(Feed {
                trace,
                arm: mode,
                pcm: input.pcm.clone(),
            });
            input
        });
        let hashes = views
            .each_ref()
            .map(|v| v.feed.as_ref().unwrap().paired_hash());
        let arb = WakeArbiter::synthetic_rank_witness();
        let mut observed = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            replay_with(trial, profile, views, arb.clone(), |n| {
                arb.synthetic_frame(n)
            }),
        )
        .await
        .unwrap();
        observed["scores_sha256"] = json!(hashes);
        assert!(
            observed == saved["observed"]["arms"][arm],
            "observer drift at {index}"
        );
        let row = json!({"index":index,"sample":trial.sample,"profile":trial.profile,
            "order":trial.order,"arm":arm,"events":arb.synthetic_rank_events()});
        writeln!(output, "{row}").unwrap();
        examined += 1;
    }
    output.flush().unwrap();
    assert!(baseline.next().is_none());
    assert_eq!(examined, 12);
}

fn same_frame(pcm: &[Arc<[f32]>; 4], n: usize) -> bool {
    let from = n * FRAME_SAMPLES;
    let range = from..from + FRAME_SAMPLES;
    let Some(first) = pcm[0].get(range.clone()) else {
        return false;
    };
    pcm[1..].iter().all(|channel| {
        channel.get(range.clone()).is_some_and(|other| {
            first
                .iter()
                .zip(other)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        })
    })
}

#[test]
fn current_pcm_identity_cannot_consult_future_samples_or_bridge_a_loss() {
    let same = Arc::<[f32]>::from(vec![0.01; FRAME_SAMPLES * 2]);
    let mut channels = std::array::from_fn(|_| same.clone());
    Arc::make_mut(&mut channels[2])[FRAME_SAMPLES] = 0.02;
    assert!(same_frame(&channels, 0));
    assert!(!same_frame(&channels, 1));
    channels[2] = Arc::from(&same[..FRAME_SAMPLES]);
    assert!(same_frame(&channels, 0));
    assert!(!same_frame(&channels, 1));
    assert!(!same_frame(&channels, 2));
}

async fn stable_arm(
    trial: &Trial,
    profile: &crate::Profile,
    mut views: [Input; 4],
    name: &str,
) -> Value {
    for (role, v) in views.iter_mut().enumerate() {
        let room = crate::ROOMS[(trial.rotation + role) % 4];
        v.feed.as_mut().unwrap().arm =
            if name == "all_p12" || (name == "desk_p12" && room == "escritorio") {
                Arm::Hypothetical
            } else {
                Arm::Primary
            };
    }
    let scores = views
        .each_ref()
        .map(|v| v.feed.as_ref().unwrap().paired_hash());
    let pcm = views.each_ref().map(|v| v.pcm.clone());
    let arb = WakeArbiter::synthetic_stable_rank(crate::ROOMS);
    let mut identical = true;
    let mut outcome = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        replay_with(trial, profile, views, arb.clone(), |n| {
            identical = identical && same_frame(&pcm, n);
            arb.synthetic_rank_frame(n, identical);
        }),
    )
    .await
    .unwrap();
    outcome["scores_sha256"] = json!(scores);
    outcome
}

#[tokio::test]
#[ignore = "Frozen 6960 x 3 synthetic elections. See STABLE_RANK.md"]
async fn delayed_stable_rank() {
    assert_eq!(
        std::env::var("NEXA_ARRAY_WITNESS").as_deref(),
        Ok("sustained-v1")
    );
    assert_eq!(
        std::env::var("KZA_LAB_ARRAY_PERSISTENCE").as_deref(),
        Ok("strength-v1")
    );
    let config = path("NEXA_ARRAY_PLAN");
    let plan: Plan = serde_json::from_reader(pinned(&config, PLAN)).unwrap();
    assert_eq!(plan.trials.len(), 6960);
    let cache = traces(&config.with_file_name("trace.jsonl"));
    let mut baseline = pinned(&config.with_file_name("observed.jsonl"), OBSERVED).lines();
    let sources: Vec<_> = plan
        .samples
        .iter()
        .map(|s| s.load(&path("NEXA_ARRAY_BANK")))
        .collect();
    let mut output = BufWriter::new(File::create_new(path("NEXA_ARRAY_RESULTS")).unwrap());
    let mut prior = None;
    let mut cached: Option<[Input; 4]> = None;
    for (index, t) in plan.trials.iter().enumerate() {
        let profile = &plan.profiles[&t.profile];
        let key = (t.sample, &t.profile, t.seed);
        if prior != Some(key) {
            cached = Some([0, 1, 2, 3].map(|role| {
                let mut input = synthesize(
                    &plan.samples[t.sample],
                    &sources[t.sample],
                    profile,
                    role,
                    t.seed,
                );
                let trace = cache[&sha(&input.pcm)].clone();
                assert_eq!(trace.vad.len(), input.voiced.len());
                input.feed = Some(Feed {
                    trace,
                    arm: Arm::Primary,
                    pcm: input.pcm.clone(),
                });
                input
            }));
            prior = Some(key);
        }
        let inputs = cached.as_ref().unwrap();
        let pcm = inputs
            .each_ref()
            .map(|v| &v.feed.as_ref().unwrap().trace.hash);
        // Never pass a prior verdict, schedule label or source target to the arbiter.
        let mut arms = serde_json::Map::new();
        for arm in ["primary", "desk_p12", "all_p12"] {
            arms.insert(
                arm.into(),
                stable_arm(t, profile, inputs.clone(), arm).await,
            );
        }
        let old: Value = serde_json::from_str(&baseline.next().unwrap().unwrap()).unwrap();
        assert_eq!(old["index"], index);
        assert_eq!(old["observed"]["pcm"], json!(pcm));
        for (name, new) in &arms {
            let original = &old["observed"]["arms"][name];
            for field in ["scores_sha256", "signals"] {
                assert_eq!(new[field], original[field], "{index} {name}");
            }
        }
        let row = json!({"index":index, "observed":{"pcm":pcm, "arms":arms}});
        writeln!(output, "{row}").unwrap();
        if (index + 1).is_multiple_of(480) {
            println!("synthetic elections {}/{}", index + 1, plan.trials.len());
        }
    }
    assert!(baseline.next().is_none());
    output.flush().unwrap();
}
