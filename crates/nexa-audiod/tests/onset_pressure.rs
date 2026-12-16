//! LP4. Paired offline pressure relative to the first annotated and combined
//! speech frames. Only the three synthetic GP1 banks and the frozen LP1 plan.
#![cfg(all(feature = "voice-lab", unix))]
#![allow(clippy::unwrap_used)]

use nexa_audiod::dsp::{FRAME_SAMPLES, frame_rms};
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs::{OpenOptions, read};
use std::io::{BufWriter, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[path = "late_pressure/inputs.rs"]
mod inputs;
#[path = "late_pressure/replay.rs"]
mod replay;

const PREFIX: usize = 60;
const PLAN: &str = "8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f";
const SCHEMA: &str = "nexa-synthetic-onset-pressure-v1";
const LP2: &str = "71387d9eebaaf4d9a193cacb477f60b557ea9961";
const LP3: &str = "89b7a42dde5b79d51cd06011a0ae93010152c591";
const PULSE: u32 = 0.99_f32.to_bits();

fn sha(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in digest(&SHA256, bytes).as_ref() {
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

fn git(args: &[&str]) -> String {
    let output = Command::new("git").args(args).output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

// A second view of the very same pinned bytes. The LP1 reader keeps its
// annotation fields private and still validates its original five slots.
#[derive(Deserialize)]
struct Plan {
    manifests: BTreeMap<String, String>,
    caches: BTreeMap<String, String>,
    tools: BTreeMap<String, String>,
    rows: Vec<Annotation>,
}

#[derive(Deserialize)]
struct Annotation {
    id: String,
    frames: usize,
    onset: usize,
    end: usize,
    first: Option<usize>,
    wav: String,
    pcm: String,
    extended: String,
}

fn header(plan: &Plan) -> Value {
    assert!(git(&["status", "--porcelain", "--untracked-files=all"]).is_empty());
    let commit = git(&["rev-parse", "HEAD"]);
    assert_eq!(commit, env::var("NEXA_LP_GIT").unwrap());
    let tree = git(&["rev-parse", "HEAD:crates/nexa-audiod/src"]);
    let arm = match tree.as_str() {
        LP2 => "A",
        LP3 => "B",
        "49c08289442dbc9a60ec2ffa5f1e232c7bc7815b" if cfg!(feature = "voice-lab") => "C",
        _ => panic!("unexpected LP4 source tree"),
    };
    let mut compiled = serde_json::Map::new();
    for (path, bytes) in [
        (
            "tests/onset_pressure.rs",
            include_bytes!("onset_pressure.rs").as_slice(),
        ),
        (
            "tests/late_pressure/inputs.rs",
            include_bytes!("late_pressure/inputs.rs").as_slice(),
        ),
        (
            "tests/late_pressure/replay.rs",
            include_bytes!("late_pressure/replay.rs").as_slice(),
        ),
        (
            "src/runtime.rs",
            include_bytes!("../src/runtime.rs").as_slice(),
        ),
        (
            "src/endpoint.rs",
            include_bytes!("../src/endpoint.rs").as_slice(),
        ),
    ] {
        let hash = sha(bytes);
        let local = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        assert_eq!(sha(&read(local).unwrap()), hash);
        if path.starts_with("tests/late_pressure/") {
            assert_eq!(plan.tools[&format!("crates/nexa-audiod/{path}")], hash);
        }
        compiled.insert(path.to_owned(), json!(hash));
    }
    json!({"schema":SCHEMA,"plan":PLAN,"git":commit,"tree":tree,"arm":arm,"compiled":compiled})
}

struct Tick {
    vad: f32,
    rms: f32,
    primary: u32,
}

impl Tick {
    fn strong(&self) -> bool {
        self.vad >= 0.50 && self.rms >= 0.006
    }

    fn quiet(&self) -> bool {
        self.vad < 0.20 && self.rms > 0. && self.rms <= 0.004
    }
}

fn ticks(a: &Annotation, wave: &inputs::Wave) -> Vec<Tick> {
    assert!(a.onset < a.end && a.end <= a.frames * FRAME_SAMPLES);
    assert_eq!(wave.scores.len(), PREFIX + a.frames);
    let (frames, tail) = wave.pcm.as_chunks::<FRAME_SAMPLES>();
    assert!(tail.is_empty());
    assert_eq!(frames.len(), wave.scores.len());
    let ticks: Vec<_> = frames
        .iter()
        .zip(wave.scores.iter())
        .map(|(frame, score)| {
            let vad = f32::from_bits(score.vad);
            let rms = frame_rms(frame);
            for value in [vad, rms, f32::from_bits(score.primary)] {
                assert!((0.0..=1.).contains(&value));
            }
            Tick {
                vad,
                rms,
                primary: score.primary,
            }
        })
        .collect();
    assert_eq!(
        ticks[PREFIX..]
            .iter()
            .position(|t| f32::from_bits(t.primary) >= 0.40),
        a.first
    );
    ticks
}

fn served(ticks: &[Tick], pulse: Option<usize>) -> String {
    let mut pairs = Vec::with_capacity(ticks.len() * 8);
    for (i, tick) in ticks.iter().enumerate() {
        pairs.extend(tick.vad.to_le_bytes());
        let score = if Some(i) == pulse {
            PULSE
        } else {
            tick.primary
        };
        pairs.extend(score.to_le_bytes());
    }
    sha(&pairs)
}

struct Job {
    gap: usize,
    p: Option<usize>,
    pin: String,
}

fn schedule(a: &Annotation, ticks: &[Tick], causal: Option<usize>) -> (Vec<Value>, Vec<Job>) {
    let mut slots = Vec::with_capacity(6);
    let mut jobs = vec![Job {
        gap: 0,
        p: None,
        pin: served(ticks, None),
    }];
    let annotated = Some(a.onset / FRAME_SAMPLES);
    for (anchor, target) in [("annotated", annotated), ("causal", causal)] {
        for gap in [31, 32, 35] {
            let Some(frame) = target else {
                slots.push(json!({
                    "anchor":anchor, "gap":gap, "p":null, "why":"no_causal",
                    "run":null, "served":null
                }));
                continue;
            };
            let p = PREFIX + frame - gap;
            let history = &ticks[p - 24..=p];
            let vad = history.iter().map(|t| t.vad).fold(0., f32::max);
            let rms = history.iter().map(|t| t.rms).fold(0., f32::max);
            let why = if (p + 1) * FRAME_SAMPLES > PREFIX * FRAME_SAMPLES + a.onset {
                "after_onset"
            } else if a.first.is_some_and(|i| PREFIX + i <= p) {
                "prior_crossing"
            } else if vad >= 0.10 {
                "prior_vad"
            } else if rms > 0.002 {
                "prior_energy"
            } else if p < PREFIX {
                "prefix"
            } else {
                "wav"
            };
            // One intervention per physical position, even across gaps.
            // Do not drop the second slot or change its nominal distance.
            let run = matches!(why, "prefix" | "wav").then(|| {
                if let Some(index) = jobs.iter().position(|job| job.p == Some(p)) {
                    index
                } else {
                    let pin = served(ticks, Some(p));
                    jobs.push(Job {
                        gap,
                        p: Some(p),
                        pin,
                    });
                    jobs.len() - 1
                }
            });
            slots.push(json!({
                "anchor":anchor, "gap":gap, "p":p, "why":why, "run":run,
                "served":run.map(|index| &jobs[index].pin),
                "original":ticks[p].primary, "vad":ticks[p].vad.to_bits(),
                "rms":ticks[p].rms.to_bits(), "prior_max_vad":vad.to_bits(),
                "prior_max_rms":rms.to_bits(),
                "quiet30":ticks[p+1..=p+30].iter().filter(|t| t.quiet()).count(),
                "strong31":ticks.get(p+31).map(Tick::strong),
                "strong32":ticks.get(p+32).map(Tick::strong),
            }));
        }
    }
    (slots, jobs)
}

fn number(v: &Value) -> usize {
    usize::try_from(v.as_u64().unwrap()).unwrap()
}

fn validate(job: &Job, ticks: &[Tick], run: &Value) {
    assert_eq!(run["gap"], job.gap);
    assert_eq!(run["p"], json!(job.p));
    assert_eq!(run["served"], job.pin);
    let t = &run["timeline"];
    let events = |key: &str| {
        let frames: Vec<_> = t[key].as_array().unwrap().iter().map(number).collect();
        assert!(frames.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(frames.iter().all(|&i| i < ticks.len()));
        frames
    };
    let detected = events("detected");
    let selected = events("selected");
    let blocked = events("blocked");
    let first = job
        .p
        .or_else(|| ticks.iter().position(|t| f32::from_bits(t.primary) >= 0.40));
    assert_eq!(detected.first().copied(), first);
    let score = |i: usize| {
        if job.p == Some(i) {
            PULSE
        } else {
            ticks[i].primary
        }
    };
    for &i in detected.iter().chain(&blocked) {
        assert!(f32::from_bits(score(i)) >= 0.40);
    }
    let states = t["states"].as_str().unwrap().as_bytes();
    assert_eq!(states.len(), ticks.len());
    assert_eq!(states[0], b'N');
    let mut voice = [0_usize; 3];
    let mut denied = [0_usize; 2];
    let mut denied_voice = [0_usize; 2];
    for (i, code) in states.iter().enumerate() {
        let group = b"NSC".iter().position(|b| b == code).unwrap();
        let count = usize::from(ticks[i].vad >= 0.5);
        voice[group] += count;
        if blocked.contains(&i) {
            assert!(group > 0 && !detected.contains(&i));
            denied[group - 1] += 1;
            denied_voice[group - 1] += count;
        }
    }
    assert_eq!(t["voice"], json!(voice));
    assert_eq!(t["denied"], json!(denied));
    assert_eq!(t["denied_voice"], json!(denied_voice));

    let mut terminal = selected.clone();
    for key in ["incomplete", "no_speech", "yielded"] {
        terminal.extend(events(key));
    }
    terminal.sort_unstable();
    let drops = number(&t["dropped"]);
    // The original WAV may end with one capture still waiting. Never pad it.
    assert!(terminal.len() <= detected.len() && detected.len() <= terminal.len() + drops + 1);
    for (i, &end) in terminal.iter().enumerate() {
        assert!(end >= detected[i] && (i == 0 || terminal[i - 1] < end));
        if drops == 0 && i + 1 < detected.len() {
            assert!(end < detected[i + 1]);
        }
    }
    let clips = run["clips"].as_array().unwrap();
    assert_eq!(clips.len(), number(&t["published"]));
    assert_eq!(clips.len(), selected.len());
    for (&end, clip) in selected.iter().zip(clips) {
        assert_eq!(number(&clip["end"]).div_ceil(FRAME_SAMPLES), end + 1);
        if drops == 0 {
            // Use the actual sequence of claims, not uniqueness of score values.
            let start = detected[terminal.binary_search(&end).unwrap()];
            assert_eq!(clip["score"], score(start));
            assert!(number(&clip["start"]) <= start * FRAME_SAMPLES);
        }
    }
}

async fn observe(row: &inputs::Row, a: &Annotation, wave: &inputs::Wave) -> Value {
    let ticks = ticks(a, wave);
    let causal = ticks[PREFIX..].iter().position(Tick::strong);
    let (slots, jobs) = schedule(a, &ticks, causal);
    assert_eq!(jobs[0].pin, row.natural);
    let mut runs = Vec::with_capacity(jobs.len() + 1);
    for job in jobs.iter().chain(std::iter::once(&jobs[0])) {
        let run = replay::arm(wave, job.gap, job.p, &job.pin).await;
        validate(job, &ticks, &run);
        runs.push(run);
    }
    assert_eq!(runs.first(), runs.last(), "control drift on {}", row.id);
    json!({
        "id":row.id, "split":row.split, "frames":a.frames, "onset":a.onset, "end":a.end,
        "wav":a.wav, "pcm":a.pcm, "extended":a.extended, "natural":row.natural,
        "first":a.first, "annotated":a.onset/FRAME_SAMPLES, "causal":causal,
        "slots":slots, "runs":runs
    })
}

fn open_result(root: &Path, path: &Path) -> BufWriter<std::fs::File> {
    inputs::external(path.parent().unwrap());
    for dir in [
        "assets",
        "tune",
        "guard",
        "holdout",
        "blind",
        "rc24b-cache-tune",
        "rc24b-cache-guard",
        "rc24b-cache-holdout",
    ] {
        assert!(!path.starts_with(root.join(dir)));
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .unwrap();
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    BufWriter::new(file)
}

#[tokio::test]
#[ignore = "LP4 requires the frozen LP1 plan and three pinned synthetic GP1 banks"]
async fn synthetic_onset_pressure() {
    let root = PathBuf::from(env::var_os("NEXA_LP_ROOT").unwrap());
    let path = PathBuf::from(env::var_os("NEXA_LP_PLAN").unwrap());
    let result = PathBuf::from(env::var_os("NEXA_LP_RESULT").unwrap());
    inputs::external(&root);
    let raw = inputs::read(&path, PLAN);
    let frozen: inputs::Plan = serde_json::from_slice(&raw).unwrap();
    let plan: Plan = serde_json::from_slice(&raw).unwrap();
    assert_eq!(frozen.schema, "nexa-synthetic-late-pressure-v1");
    assert_eq!(frozen.rows.len(), 1204);
    assert_eq!(plan.rows.len(), frozen.rows.len());
    let source = header(&plan);
    let mut out = open_result(&root, &result);
    writeln!(out, "{source}").unwrap();
    let mut ids = BTreeSet::new();
    let mut rows = frozen.rows.iter().zip(&plan.rows);
    for (split, pin, count) in inputs::BANKS {
        let manifest = root.join(split).join("manifest.jsonl");
        assert_eq!(plan.caches[split], pin);
        inputs::read(&manifest, &plan.manifests[split]);
        for record in inputs::records(&root, split, pin, count) {
            let (row, a) = rows.next().unwrap();
            assert_eq!(row.id, a.id);
            assert!(ids.insert(row.id.as_str()));
            let wave = record.load(&root, split, row);
            let observation = tokio::time::timeout(Duration::from_secs(60), observe(row, a, &wave))
                .await
                .unwrap();
            inputs::read(&root.join(split).join(format!("{}.wav", row.id)), &a.wav);
            writeln!(out, "{observation}").unwrap();
        }
        inputs::read(&manifest, &plan.manifests[split]);
        inputs::read(
            &root.join(format!("rc24b-cache-{split}/inference.json")),
            pin,
        );
        out.flush().unwrap();
    }
    assert!(rows.next().is_none());
    assert_eq!(ids.len(), 1204);
    assert_eq!(header(&plan), source);
    inputs::read(&path, PLAN);
    writeln!(out, "{}", json!({"complete":ids.len(),"plan":PLAN})).unwrap();
    out.flush().unwrap();
}
