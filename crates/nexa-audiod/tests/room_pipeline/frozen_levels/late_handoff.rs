//! HF363. A late primary preempts an open secondary. Only a publication
//! exposes PCM. On NoSpeech the observations stop at the endpoint counters.
use super::*;
use std::sync::Mutex;
use tracing::field::{Field, Visit};
use tracing::instrument::WithSubscriber;
use tracing_subscriber::{Layer, layer::Context, prelude::*};

#[derive(Debug, PartialEq)]
enum Mark {
    Secondary(u64, u64),
    Superseded,
    Primary(u64, u64, bool),
    Complete(u64),
    NoSpeech(u64),
}
use Mark::*;

#[derive(Default)]
struct Fields {
    kept: Option<u64>,
    votes: Option<u64>,
    cut: Option<bool>,
    secondary: bool,
    dropped: bool,
    provisional: bool,
    threshold: bool,
    duration: Option<u64>,
    voice: Option<u64>,
    vad_voice: Option<u64>,
    end: Option<String>,
}

impl Visit for Fields {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "preroll_frames" => self.kept = Some(value),
            "preroll_voiced_frames" => self.votes = Some(value),
            "duration_ms" => self.duration = Some(value),
            "voice_ms" => self.voice = Some(value),
            "vad_voice_ms" => self.vad_voice = Some(value),
            _ => (),
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        match field.name() {
            "leading_speech_cut" => self.cut = Some(value),
            "multi_rate" => self.secondary = value,
            "wake_dropped" => self.dropped = value,
            _ => (),
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "stage" => self.provisional = value == "provisional",
            "cause" => self.threshold = value == "primary_threshold_met",
            _ => (),
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "decision" {
            self.end = Some(format!("{value:?}"));
        }
    }
}

struct Witness(Arc<Mutex<Vec<Mark>>>);

impl<S: tracing::Subscriber> Layer<S> for Witness {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let meta = event.metadata();
        let has = |key: &str| meta.fields().field(key).is_some();
        let mut f = Fields::default();
        let mark = match meta.target() {
            "nexa_audiod::runtime" if has("preroll_voiced_frames") => {
                event.record(&mut f);
                let (kept, votes) = (f.kept.unwrap(), f.votes.unwrap());
                if f.secondary {
                    assert!(f.cut.is_none());
                    Secondary(kept, votes)
                } else {
                    Primary(kept, votes, f.cut.unwrap())
                }
            }
            "nexa_audiod::wake_drop" if has("wake_dropped") => {
                event.record(&mut f);
                assert!(f.dropped && f.provisional && f.threshold);
                Superseded
            }
            "nexa_audiod::runtime" if has("vad_voice_ms") => {
                event.record(&mut f);
                assert_eq!((f.voice, f.vad_voice), (Some(0), Some(0)));
                let ms = f.duration.unwrap();
                match f.end.as_deref() {
                    Some("Complete") => Complete(ms),
                    Some("NoSpeech") => NoSpeech(ms),
                    _ => panic!("unexpected endpoint"),
                }
            }
            _ => return,
        };
        self.0.lock().unwrap().push(mark);
    }
}

fn scene(primary: Option<i16>, bank: bool, last_vote: f32) -> Arc<Slot> {
    let frames: Vec<_> = (0..76)
        .map(|i| {
            // Frame 27 tests an extra VAD vote at the same quiet magnitude.
            let (level, vad) = match i {
                20..=26 => (1000 + i, 0.9),
                27 => (32, last_vote),
                _ => (if i % 2 == 0 { 32 } else { -32 }, 0.01),
            };
            let score = if primary == Some(i) { 0.9 } else { 0. };
            let extra = if bank && i == 21 { 0.7 } else { 0. };
            (level, vad, score, extra)
        })
        .collect();
    fixture(&frames)
}

fn check_pcm(slot: &Slot, u: &AudioUtterance) {
    // interval binds the complete payload to a unique input slice. Also
    // check every raw little-endian sample against the intended stimulus.
    let (start, end) = interval(slot, u);
    assert!(start <= 20 * FRAME_SAMPLES && end >= 27 * FRAME_SAMPLES);
    assert_eq!(end % FRAME_SAMPLES, 0);
    for (i, frame) in u.pcm_f32le.chunks_exact(4 * FRAME_SAMPLES).enumerate() {
        let n = start / FRAME_SAMPLES + i;
        let expected = match n {
            20..=26 => (1000 + n) as f32,
            27 => 32.,
            n if n.is_multiple_of(2) => 32.,
            _ => -32.,
        };
        let bytes = (expected / 32768.).to_le_bytes();
        assert!(
            frame.chunks_exact(4).all(|x| x == bytes),
            "PCM at frame {n}"
        );
    }
}

async fn observe(slot: Arc<Slot>, quiet_context: bool) -> (Value, Vec<Mark>) {
    // replay owns a current-thread runtime. The processing and publishing
    // futures are polled together. Attach only during their polls, never to
    // unrelated tasks or the blocking verifier (bound separately by clip).
    // As in repetition_tests, keep mixed callsite interest under parallel
    // tests without installing OFF as the default subscriber.
    let _off = tracing::Dispatch::new(
        tracing_subscriber::registry().with(tracing::level_filters::LevelFilter::OFF),
    );
    let marks = Arc::new(Mutex::new(Vec::new()));
    let reporter = tracing_subscriber::registry().with(Witness(marks.clone()));
    let mut inspected = 0;
    let run = run_inspected(slot.clone(), quiet_context, |u| {
        check_pcm(&slot, u);
        inspected += 1;
    });
    let result = tokio::time::timeout(Duration::from_secs(6), run.with_subscriber(reporter))
        .await
        .unwrap();
    assert_eq!(result["enabled"], quiet_context);
    assert_eq!(result["guard"], 0);
    assert_eq!(result["incomplete"], 0);
    assert_eq!(result["followups"], 0);
    assert_eq!(result["replies"], json!([]));
    assert_eq!(result["published"], inspected);
    let seen = std::mem::take(&mut *marks.lock().unwrap());
    (result, seen)
}

fn published(result: &Value, kind: UtteranceKind, start: usize, end: usize, score: f32) {
    assert_eq!(result["selected"], 1);
    assert_eq!(result["published"], 1);
    assert_eq!(result["no_speech"], 0);
    let [clip] = result["clips"].as_array().unwrap().as_slice() else {
        panic!("expected exactly one publication");
    };
    assert_eq!(clip["parent"], Value::Null);
    assert_eq!(clip["kind"], kind as i32);
    assert_eq!(clip["score"], json!(score));
    assert_eq!(clip["matches"], 1);
    assert_eq!(clip["start"], start * FRAME_SAMPLES);
    assert_eq!(clip["end"], end * FRAME_SAMPLES);
    assert_eq!(clip["solo"], true);
    assert_eq!(clip["ambiguous"], false);
    assert_eq!(clip["leading_speech_cut"], false);
}

#[test]
fn an_unopposed_secondary_can_finish_on_the_same_speech() {
    replay(async {
        tokio::time::pause();
        // One earlier vote at 21 buys ten frames. At 31 the most recent
        // vote is exactly five frames old. Settle on pre-roll alone at 46.
        for quiet_context in [false, true] {
            let (result, marks) = observe(scene(None, true, 0.01), quiet_context).await;
            assert_eq!(marks, [Secondary(24, 7), Complete(40 * 80)]);
            assert_eq!(result["detected"], 1);
            assert_eq!(result["dropped"], 0);
            published(&result, UtteranceKind::MultiRateWake, 7, 47, 0.7);
        }
    });
}

#[test]
fn quiet_context_changes_an_eligible_prefix_on_the_same_input() {
    replay(async {
        tokio::time::pause();
        // At W=35 the first loud frame is W-15. Only this positive control
        // can add three quiet frames. Neither arm enables a different verifier.
        let slot = scene(Some(35), false, 0.01);
        for (enabled, start) in [(false, 20), (true, 17)] {
            let (result, marks) = observe(slot.clone(), enabled).await;
            assert_eq!(result["detected"], 1);
            assert_eq!(result["dropped"], 0);
            published(&result, UtteranceKind::Command, start, 51, 0.9);
            assert_eq!(
                marks,
                [Primary(15, 7, false), Complete((51 - start as u64) * 80)]
            );
        }
    });
}

#[test]
fn the_third_preroll_vote_expires_at_takeover_on_identical_input() {
    replay(async {
        tokio::time::pause();
        let baseline = scene(None, true, 0.01);
        for (primary, last_vote, votes) in [
            (39, 0.01, 3),
            (40, 0.01, 2),
            (40, 0.35_f32.next_down(), 2),
            (40, 0.35, 3),
        ] {
            for (bank, quiet_context) in
                [(true, true), (false, true), (false, false), (true, false)]
            {
                let slot = scene(Some(primary), bank, last_vote);
                assert!(slot.pcm == baseline.pcm, "synthetic inputs differ");
                let (result, marks) = observe(slot, quiet_context).await;
                assert_eq!(result["detected"], 1 + usize::from(bank));
                assert_eq!(result["dropped"], usize::from(bank));
                // The trigger reports a pre-roll beginning at 16. Only votes
                // in the last 15 frames count: [24,39) or [25,40).
                let kept = (primary - 16) as u64;
                let mut expected = Vec::new();
                if bank {
                    expected.extend([Secondary(24, 7 + u64::from(last_vote >= 0.35)), Superseded]);
                }
                expected.push(Primary(kept, votes, false));
                if votes == 3 {
                    expected.push(Complete((kept + 1 + 15) * 80));
                    published(
                        &result,
                        UtteranceKind::Command,
                        16,
                        primary as usize + 16,
                        0.9,
                    );
                } else {
                    expected.push(NoSpeech((kept + 1 + 32) * 80));
                    assert_eq!(result["no_speech"], 1);
                    assert_eq!(result["selected"], 0);
                    assert_eq!(result["published"], 0);
                    assert_eq!(result["clips"], json!([]));
                }
                assert_eq!(marks, expected);
            }
        }
    });
}
