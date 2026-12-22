//! AR413. Only the pre-registered AR369 synthetic plan can reach the
//! paced pipelines. Every trial opens fresh CPU sessions. No output can
//! enter the running assistant. Clock arithmetic is done after shutdown.
use super::*;
use crate::clock_lane::Played;
use crate::measured::alternate::{self, Streams};
use crate::objection::Meter;
use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};

const PLAN_DIGEST: &str = "6db8839a263cb5129d4a22030b079242b22ec763f285c2ddbfea46d812d07819";
const INDICES: [usize; 12] = [8, 10, 12, 200, 472, 474, 476, 912, 936, 938, 940, 1216];

fn group(position: usize) -> (usize, usize, [(u64, bool); 6]) {
    assert!(position < 2 * INDICES.len());
    let second = position >= INDICES.len();
    let i = if second {
        2 * INDICES.len() - 1 - position
    } else {
        position
    };
    let mut arms = [
        (0, false),
        (0, true),
        (40, true),
        (240, true),
        (640, true),
        (800, true),
    ];
    if i % 2 == 1 {
        arms.swap(0, 1);
    }
    if second {
        arms.reverse();
    }
    (1 + usize::from(second), INDICES[i], arms)
}

fn read_plan(bytes: &[u8]) -> Plan {
    let mut value = String::with_capacity(64);
    for byte in digest(&SHA256, bytes).as_ref() {
        use std::fmt::Write as _;
        write!(value, "{byte:02x}").unwrap();
    }
    assert_eq!(value, PLAN_DIGEST);
    let plan: Plan = serde_json::from_slice(bytes).unwrap();
    alternate::validate(&plan);
    plan
}

fn observed(play: &Played, inputs: &[Input; 4]) -> Value {
    let ns = |at: Instant| {
        u64::try_from(at.checked_duration_since(play.start).unwrap().as_nanos()).unwrap()
    };
    let streams = Streams::unrotated(inputs);
    let mut events = Vec::new();
    for u in &play.publications {
        let mut event = json!({
            "room":u.room_id, "recovered":u.kind()==UtteranceKind::RecoveredCommand,
            "solo":u.uncontested_wake, "ambiguous":u.ambiguous_source
        });
        streams.annotate(u, &mut event);
        events.push(event);
    }
    let mut meter = Meter::default();
    let mut frames = Vec::new();
    for i in 0..play.frames[0].len() {
        let f = play.frames.each_ref().map(|rows| rows[i]);
        let masks = meter
            .push(
                f.map(|v| v.rms),
                f.map(|v| v.vad),
                f.map(|v| v.score >= 0.4),
            )
            .unwrap();
        // The four entries are always in source, living, kitchen, hall
        // order. Keep F32 bits, never a decimal transcription of a score.
        frames.push([0, 1, 2, 3].map(|r| {
            let v = f[r];
            json!({
                "seq":v.sequence, "epoch":v.epoch, "speaking":v.speaking,
                "queued":ns(v.queued_at.unwrap()), "observed":ns(v.observed_at),
                "dispatch":v.dispatch_at.map(ns),
                "rms":v.rms.to_bits(), "vad":v.vad.to_bits(), "primary":v.score.to_bits(),
                "mask":masks[r],
            })
        }));
    }
    json!({"counts": play.counts, "publications": events, "frames": frames,
           "stall": [ns(play.stall.0), ns(play.stall.1)]})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
#[ignore = "AR413. Six paced synthetic trials, no device access."]
async fn synthetic_array_clock() {
    let (run, index, arms) = group(env::var("NEXA_ARRAY_CLOCK_GROUP").unwrap().parse().unwrap());
    let plan = read_plan(&std::fs::read(path("NEXA_ARRAY_PLAN")).unwrap());
    let trial = &plan.trials[index];
    assert_eq!(trial.rotation, 0);
    let sample = &plan.samples[trial.sample];
    let source = sample.load(&path("NEXA_ARRAY_BANK"));
    let inputs = [0, 1, 2, 3].map(|role| {
        synthesize(
            sample,
            &source,
            &plan.profiles[&trial.profile],
            role,
            trial.seed,
        )
    });
    let hashes = inputs.each_ref().map(|v| measured::sha(&v.pcm));
    let models = path("NEXA_ARRAY_MODELS");
    init_cpu().unwrap();
    let mut writer = BufWriter::new(File::create_new(path("NEXA_ARRAY_RESULTS")).unwrap());
    for (delay, observe) in arms {
        let engines = std::array::from_fn(|_| {
            (
                Silero::open(&models.join("vad/silero_vad.onnx")).unwrap(),
                OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap(),
            )
        });
        let play = clock_lane::play(inputs.clone(), engines, delay, observe).await;
        let row = json!({
            "run":run, "index":index, "delay":delay, "observe":observe,
            "hashes":hashes, "observed":observed(&play,&inputs)
        });
        writeln!(writer, "{row}").unwrap();
        writer.flush().unwrap();
    }
}

#[test]
fn exact_reverse_including_the_unobserved_comparator() {
    for slot in 0..12 {
        let (1, index, forward) = group(slot) else {
            panic!()
        };
        let (2, other, mut back) = group(23 - slot) else {
            panic!()
        };
        back.reverse();
        assert_eq!(index, other);
        assert_eq!(forward, back);
        assert_eq!(forward[slot % 2], (0, false));
        assert_eq!(forward[1 - slot % 2], (0, true));
        assert_eq!(
            forward[2..],
            [(40, true), (240, true), (640, true), (800, true)]
        );
    }
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn reject_unregistered_plan_before_opening_any_file() {
    let _ = read_plan(br#"{"samples":[],"profiles":{},"trials":[]}"#);
}
