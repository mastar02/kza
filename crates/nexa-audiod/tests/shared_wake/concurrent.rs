//! PC1-C. Four CPU wake streams on a shared absolute schedule. Synthetic only.
use super::*;
use std::{thread, time::Duration};

const LANES: usize = 4;
const WARM: usize = 32;
const COUNT: usize = 750;
const TICK: Duration = Duration::from_millis(80);
const DEADLINE_NS: u64 = 80_000_000;
const MODES: [bool; 4] = [false, true, true, false];
const PHRASES: [usize; 9] = [1, 0, 5, 7, 12, 17, 34, 48, 3];

fn outside(key: &str) -> PathBuf {
    let path = PathBuf::from(env::var_os(key).unwrap());
    assert!(path.is_absolute());
    let resolved = path.canonicalize().unwrap();
    for location in [&path, &resolved] {
        assert!(!location.ancestors().any(|d| d.join(".git").exists()));
    }
    assert_eq!(path, resolved);
    resolved
}

fn inputs(root: &Path) -> [Vec<f32>; LANES] {
    let manifest = checked(&root.join("manifest.jsonl"), TUNE);
    let cases: Vec<Case> = std::str::from_utf8(&manifest)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(cases.len(), 348);
    assert_eq!(
        cases
            .iter()
            .map(|row| &row.id)
            .collect::<HashSet<_>>()
            .len(),
        cases.len()
    );
    let mut used = HashSet::new();
    std::array::from_fn(|i| {
        let mut pcm = Vec::with_capacity(COUNT * FRAME_SAMPLES);
        for (j, phrase) in PHRASES.iter().enumerate() {
            let id = format!("tune-{}-{phrase:03}-{}", (i + j) % 3, (i + j) % 2);
            let case = cases.iter().find(|c| c.id == id).unwrap();
            assert!(used.insert(id));
            let frames = case.frames(root);
            let n = (87 * FRAME_SAMPLES).min(COUNT * FRAME_SAMPLES - pcm.len());
            assert!(case.samples >= n && n > 0);
            let from = LEAD * FRAME_SAMPLES;
            // Case::frames appends a separate tail for the single-room
            // test. Do not include any of either pad in this sequence.
            let stop = frames.len() - TAIL * FRAME_SAMPLES;
            assert_eq!(stop, from + case.samples);
            assert!(from + n <= stop);
            pcm.extend_from_slice(&frames[from..from + n]);
        }
        assert_eq!(pcm.len(), COUNT * FRAME_SAMPLES);
        pcm
    })
}

fn warm(model: &mut OpenWakeWord) -> [u32; WARM] {
    model.reset();
    std::array::from_fn(|_| {
        let score = model.wake_score(&[0.; FRAME_SAMPLES]).unwrap();
        assert!((0.0..=1.0).contains(&score));
        score.to_bits()
    })
}

fn reference(model: &Path, pcm: &[Vec<f32>; LANES]) -> [Vec<bool>; LANES] {
    let mut independent = OpenWakeWord::open(model).unwrap();
    std::array::from_fn(|i| {
        warm(&mut independent);
        pcm[i]
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .map(|frame| {
                let p = independent.wake_score(frame).unwrap();
                assert!((0.0..=1.0).contains(&p));
                p >= 0.90
            })
            .collect()
    })
}

#[derive(Clone, Copy)]
struct Step {
    lag: u64,
    primary: u64,
    bits: u32,
    extra: Option<(u64, bool)>,
}

impl Step {
    fn work(&self) -> u64 {
        self.primary + self.extra.map_or(0, |x| x.0)
    }
    fn missed(&self) -> bool {
        self.lag + self.work() > DEADLINE_NS
    }
}
struct Trace {
    warmup: [u32; WARM],
    steps: Vec<Step>,
}
type Round = [Trace; LANES];

fn ns(d: Duration) -> u64 {
    d.as_nanos().try_into().unwrap()
}

fn run(models: &Path, pcm: &[Vec<f32>; LANES], pc1: bool, stop: Instant) -> Round {
    // No loading, reference predictions or input copies compete with the timed calls.
    let ready = pcm.each_ref().map(|samples| {
        let mut engine = OpenWakeWord::open(&models.join("nexa.onnx")).unwrap();
        if pc1 {
            assert!(engine.enable_private_meter(&models.join("probe-12.onnx")));
        }
        let trace = Trace {
            warmup: warm(&mut engine),
            steps: Vec::with_capacity(COUNT),
        };
        (engine, trace, samples)
    });
    let origin = Instant::now() + Duration::from_millis(250);
    assert!(origin + TICK * COUNT as u32 <= stop);
    let complete = thread::scope(|scope| {
        let workers = ready.map(|(mut engine, mut trace, samples)| {
            scope.spawn(move || {
                for (i, frame) in samples.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
                    let due = origin + TICK * i as u32;
                    if let Some(wait) = due.checked_duration_since(Instant::now()) {
                        thread::sleep(wait);
                    }
                    let start = Instant::now();
                    let primary = engine.wake_score(frame).unwrap();
                    let mid = Instant::now();
                    let crossed = pc1.then(|| engine.lab_private_crossing().unwrap());
                    let end = Instant::now();
                    // Lag, primary and incremental work use one sequence of
                    // monotonic samples. Do not charge the absent head in A.
                    let extra = crossed.map(|bit| (ns(end - mid), bit));
                    let completed = if pc1 { end } else { mid };
                    assert_eq!(
                        ns(completed - due),
                        ns(start - due) + ns(mid - start) + extra.map_or(0, |(elapsed, _)| elapsed)
                    );
                    assert!(start >= due && start < stop && (0.0..=1.0).contains(&primary));
                    trace.steps.push(Step {
                        lag: ns(start - due),
                        primary: ns(mid - start),
                        bits: primary.to_bits(),
                        extra,
                    });
                }
                (engine, trace)
            })
        });
        workers.map(|worker| worker.join().unwrap())
    });
    // Keep all four engines alive until the last worker has completed.
    complete.map(|(_, trace)| trace)
}

fn matches(base: &Trace, observed: &Trace, probe: &[bool], pc1: bool) -> bool {
    base.warmup == observed.warmup
        && base.steps.len() == probe.len()
        && observed.steps.len() == probe.len()
        && !probe.is_empty()
        && base
            .steps
            .iter()
            .zip(&observed.steps)
            .zip(probe)
            .all(|((a, b), &p)| {
                a.bits == b.bits && a.extra.is_none() && b.extra.map(|x| x.1) == pc1.then_some(p)
            })
}

fn summary(values: impl Iterator<Item = u64>) -> Value {
    let times: Vec<_> = values.collect();
    let maximum = times.iter().max().copied().unwrap();
    let mut stats = distribution(times);
    stats["max_ns"] = json!(maximum);
    stats
}

fn timing<'a>(events: impl Iterator<Item = &'a Step>) -> Value {
    let steps: Vec<_> = events.collect();
    let enabled = steps[0].extra.is_some();
    assert!(steps.iter().all(|s| s.extra.is_some() == enabled));
    let primary_late = steps
        .iter()
        .filter(|s| s.lag + s.primary > DEADLINE_NS)
        .count();
    let missed = steps.iter().filter(|s| s.missed()).count();
    json!({
        "n":steps.len(),
        "start_lag":summary(steps.iter().map(|s|s.lag)),
        "primary":summary(steps.iter().map(|s|s.primary)),
        "extra":enabled.then(||summary(steps.iter().map(|s|s.extra.unwrap().0))),
        "work":summary(steps.iter().map(|s|s.work())),
        "completion":summary(steps.iter().map(|s|s.lag+s.work())),
        "started_after_deadline":steps.iter().filter(|s|s.lag>DEADLINE_NS).count(),
        "primary_late":primary_late,"additional_late":missed-primary_late,"missed":missed,
        "work_over_period":steps.iter().filter(|s|s.work()>DEADLINE_NS).count()
    })
}

fn report(rounds: &[&Round]) -> Value {
    let lanes: Vec<_> = (0..LANES)
        .map(|i| timing(rounds.iter().flat_map(|r| &r[i].steps)))
        .collect();
    let mut missed_slots = 0;
    let mut spreads = Vec::new();
    for round in rounds {
        for i in 0..COUNT {
            let starts = round.each_ref().map(|lane| lane.steps[i].lag);
            spreads.push(starts.iter().max().unwrap() - starts.iter().min().unwrap());
            missed_slots += usize::from(round.iter().any(|lane| lane.steps[i].missed()));
        }
    }
    let all = timing(
        rounds
            .iter()
            .flat_map(|r| r.iter().flat_map(|lane| &lane.steps)),
    );
    json!({"all":all,"lanes":lanes,"missed_slots":missed_slots,
           "start_spread":summary(spreads.into_iter())})
}

fn paired(a: &Round, b: &Round) -> Value {
    let mut matrix = [[0_usize; 2]; 2];
    for (left, right) in a.iter().zip(b) {
        for (one, two) in left.steps.iter().zip(&right.steps) {
            matrix[usize::from(one.missed())][usize::from(two.missed())] += 1;
        }
    }
    json!({"both_met":matrix[0][0],"only_b_missed":matrix[0][1],
           "only_a_missed":matrix[1][0],"both_missed":matrix[1][1]})
}

const ORT: &str = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b";

fn verify_weights(models: &Path, ort: &Path) {
    for (name, pin) in MODELS {
        checked(&models.join(name), pin);
    }
    checked(ort, ORT);
}

#[test]
#[ignore = "PC1-C: four CPU wake streams over pinned tune PCM, four minutes"]
fn synthetic_private_cost() {
    let started = Instant::now();
    let stop = started + Duration::from_secs(300);
    let root = outside("NEXA_LAB_BANK");
    let models = outside("NEXA_LAB_MODELS").join("wakeword");
    let ort = outside("ORT_DYLIB_PATH");
    verify_weights(&models, &ort);
    let pcm = inputs(&root);
    let pins = pcm.each_ref().map(|channel| {
        sha(&channel
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>())
    });
    assert_eq!(pins.iter().collect::<HashSet<_>>().len(), LANES);
    init_cpu().unwrap();
    let probe = reference(&models.join("probe-12.onnx"), &pcm);
    let positives = probe.iter().flatten().filter(|&&active| active).count();
    assert!((1..LANES * COUNT).contains(&positives));
    let rounds = MODES.map(|mode| run(&models, &pcm, mode, stop));
    for (round, pc1) in rounds.iter().zip(MODES) {
        for (i, lane) in round.iter().enumerate() {
            assert_eq!(lane.steps.len(), COUNT);
            assert!(
                matches(&rounds[0][i], lane, &probe[i], pc1),
                "PC1-C parity, lane {i}"
            );
        }
    }
    let main = rounds[0]
        .iter()
        .flat_map(|lane| &lane.steps)
        .filter(|s| f32::from_bits(s.bits) >= 0.40)
        .count();
    assert!((1..LANES * COUNT).contains(&main));
    verify_weights(&models, &ort);
    assert!(inputs(&root) == pcm);
    let [a0, b0, b1, a1] = &rounds;
    let b = report(&[b0, b1]);
    let below = b["all"]["extra"]["p99_ns"].as_u64().unwrap() < 1_000_000;
    assert!(Instant::now() < stop);
    let result = json!({
        "schema":"nexa-private-wake-pc1-c","synthetic_only":true,
        "manifest_sha256":TUNE,"weights":MODELS,"ort_sha256":ORT,
        "test":sha(include_bytes!("concurrent.rs")),
        "reader":sha(include_bytes!("../shared_wake.rs")),
        "head":sha(include_bytes!("../../src/hw/onnx/wake/private.rs")),
        "wake":sha(include_bytes!("../../src/hw/onnx/wake.rs")),
        "input_f32le_sha256":pins,"frames_per_lane":COUNT,"warmup_per_lane":WARM,
        "period_ns":DEADLINE_NS,"lanes":LANES,"order":["A","B","B","A"],
        "primary_positive_per_round":main,"secondary_positive_per_b":positives,
        "primary_bits_verified":(MODES.len()-1)*LANES*(COUNT+WARM),
        "secondary_crossings_verified":2*LANES*COUNT,
        "rounds":[report(&[a0]),report(&[b0]),report(&[b1]),report(&[a1])],
        "A":report(&[a0,a1]),"B":b,"paired":[paired(a0,b0),paired(a1,b1)],
        "extra_p99_below_1ms":below,"wall_ns":elapsed_ns(started)
    });
    println!("{result}");
}

#[test]
fn absolute_deadlines_include_start_lag_and_keep_a_unmeasured() {
    let step = Step {
        lag: DEADLINE_NS - 4,
        primary: 3,
        bits: 0,
        extra: Some((1, false)),
    };
    let frames = [
        step,
        Step {
            lag: DEADLINE_NS - 3,
            ..step
        },
        Step {
            lag: DEADLINE_NS + 1,
            ..step
        },
        Step {
            lag: 0,
            primary: DEADLINE_NS + 1,
            ..step
        },
    ];
    let stats = timing(frames.iter());
    assert_eq!(stats["missed"], 3);
    assert_eq!(stats["primary_late"], 2);
    assert_eq!(stats["started_after_deadline"], 1);
    assert_eq!(stats["additional_late"], 1);
    assert_eq!(stats["work_over_period"], 1);
    assert_eq!(stats["completion"]["max_ns"], DEADLINE_NS + 5);
    let normal = Step {
        extra: None,
        ..step
    };
    assert!(timing([&normal].into_iter())["extra"].is_null());
    let q = summary(1..=100);
    for (key, value) in [
        ("p50_ns", 50),
        ("p95_ns", 95),
        ("p99_ns", 99),
        ("max_ns", 100),
    ] {
        assert_eq!(q[key], value);
    }
}

#[test]
fn parity_requires_primary_bits_warmup_and_all_eligible_probe_results() {
    let step = Step {
        lag: 0,
        primary: 1,
        bits: 0.4_f32.to_bits(),
        extra: None,
    };
    let base = Trace {
        warmup: [0; WARM],
        steps: vec![step],
    };
    let mut sample = Trace {
        warmup: base.warmup,
        steps: vec![step],
    };
    assert!(matches(&base, &sample, &[false], false));
    assert!(!matches(&base, &sample, &[false], true));
    sample.steps[0].extra = Some((1, true));
    assert!(matches(&base, &sample, &[true], true));
    assert!(!matches(&base, &sample, &[false], true));
    assert!(!matches(&base, &sample, &[true], false));
    assert!(!matches(&base, &sample, &[], true));
    sample.warmup[0] = 1;
    assert!(!matches(&base, &sample, &[true], true));
    sample.warmup[0] = 0;
    sample.steps[0].bits += 1;
    assert!(!matches(&base, &sample, &[true], true));
}

#[test]
fn paired_deadlines_keep_lanes_and_shared_slots_separate() {
    let round = |enabled: bool| {
        std::array::from_fn(|_| Trace {
            warmup: [0; WARM],
            steps: vec![
                Step {
                    lag: 0,
                    primary: 10,
                    bits: 0,
                    extra: enabled.then_some((5, false))
                };
                COUNT
            ],
        })
    };
    let mut a = round(false);
    let mut b = round(true);
    a[0].steps[7].lag = DEADLINE_NS;
    a[1].steps[7].lag = DEADLINE_NS;
    b[1].steps[7].lag = DEADLINE_NS;
    b[0].steps[8].lag = DEADLINE_NS;
    assert_eq!(
        paired(&a, &b),
        json!({"both_met":LANES*COUNT-3,"only_a_missed":1,"only_b_missed":1,"both_missed":1})
    );
    let stats = report(&[&a]);
    assert_eq!(stats["all"]["missed"], 2);
    assert_eq!(stats["missed_slots"], 1);
    assert_eq!(stats["start_spread"]["max_ns"], DEADLINE_NS);
    assert_eq!(report(&[&b])["missed_slots"], 2);
}
