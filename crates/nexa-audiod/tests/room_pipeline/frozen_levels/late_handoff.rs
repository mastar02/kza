//! HF363. Characterize a late primary taking over an open secondary.
//! Frames are zero-based. The mock verifier only binds a secondary's PCM.
use super::*;
use std::sync::Mutex;
use tracing::field::{Field, Visit};
use tracing_subscriber::{Layer, layer::Context, prelude::*};

#[derive(Default)]
struct Marks {
    kept: Vec<u64>,
    votes: Vec<u64>,
    primary_cut: Vec<bool>,
    duration: Vec<u64>,
    post_voice: Vec<u64>,
    superseded: usize,
}

impl Visit for Marks {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "preroll_frames" => self.kept.push(value),
            "preroll_voiced_frames" => self.votes.push(value),
            "duration_ms" => self.duration.push(value),
            "voice_ms" => self.post_voice.push(value),
            _ => (),
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "leading_speech_cut" {
            self.primary_cut.push(value);
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "cause" && value == "primary_threshold_met" {
            self.superseded += 1;
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

struct Witness(Arc<Mutex<Marks>>);

impl<S: tracing::Subscriber> Layer<S> for Witness {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let fields = event.metadata().fields();
        if ["preroll_voiced_frames", "wake_dropped", "vad_voice_ms"]
            .iter()
            .any(|key| fields.field(key).is_some())
        {
            event.record(&mut *self.0.lock().unwrap());
        }
    }
}

fn scene(primary: Option<i16>, bank: bool, last_vote: f32) -> Arc<Slot> {
    // The S16 waveform is identical across all trials, with a unique marker
    // in every loud frame. Only the frozen detector readings vary.
    let frames: Vec<_> = (0..76)
        .map(|i| {
            // Frame 27 tests an extra VAD vote at the unchanged quiet level.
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

async fn observe(slot: Arc<Slot>, enabled: bool) -> (Value, Marks) {
    // Keep interest dependent on the current thread when other tests also
    // encounter these callsites. Never install the OFF dispatch as default.
    let _off = tracing::Dispatch::new(
        tracing_subscriber::registry().with(tracing::level_filters::LevelFilter::OFF),
    );
    let marks = Arc::new(Mutex::new(Marks::default()));
    let reporter = tracing_subscriber::registry().with(Witness(marks.clone()));
    let _guard = tracing::subscriber::set_default(reporter);
    let result = tokio::time::timeout(Duration::from_secs(6), run(slot, enabled))
        .await
        .unwrap();
    assert_eq!(result["guard"], 0);
    assert_eq!(result["incomplete"], 0);
    assert_eq!(result["followups"], 0);
    assert_eq!(result["replies"], json!([]));
    let seen = std::mem::take(&mut *marks.lock().unwrap());
    assert_eq!(seen.post_voice, [0]);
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
        for enabled in [false, true] {
            let (result, marks) = observe(scene(None, true, 0.01), enabled).await;
            assert!(marks.primary_cut.is_empty());
            assert_eq!(marks.kept, [24]);
            assert_eq!(marks.votes, [7]);
            assert_eq!(marks.duration, [40 * 80]);
            assert_eq!(marks.superseded, 0);
            assert_eq!(result["detected"], 1);
            assert_eq!(result["dropped"], 0);
            published(&result, UtteranceKind::MultiRateWake, 7, 47, 0.7);
        }
    });
}

#[test]
fn identical_voice_survives_in_pcm_but_the_third_vote_expires_at_takeover() {
    replay(async {
        tokio::time::pause();
        let baseline = scene(None, true, 0.01);
        for (primary, last_vote, votes) in [
            (39, 0.01, 3),
            (40, 0.01, 2),
            (40, 0.35_f32.next_down(), 2),
            (40, 0.35, 3),
        ] {
            for (bank, enabled) in [(true, true), (false, true), (false, false), (true, false)] {
                let slot = scene(Some(primary), bank, last_vote);
                assert_eq!(slot.pcm, baseline.pcm);
                let (result, marks) = observe(slot, enabled).await;
                assert_eq!(result["detected"], 1 + usize::from(bank));
                assert_eq!(result["dropped"], usize::from(bank));
                assert_eq!(marks.superseded, usize::from(bank));
                // Both primary recordings start at 16. Only votes in the
                // last 15 frames count: [24,39) or [25,40), respectively.
                let kept = (primary - 16) as u64;
                assert_eq!(marks.primary_cut, [false]);
                if bank {
                    assert_eq!(marks.kept, [24, kept]);
                    assert_eq!(marks.votes, [7 + u64::from(last_vote >= 0.35), votes]);
                } else {
                    assert_eq!(marks.kept, [kept]);
                    assert_eq!(marks.votes, [votes]);
                }
                if votes == 3 {
                    assert_eq!(marks.duration, [(kept + 1 + 15) * 80]);
                    published(
                        &result,
                        UtteranceKind::Command,
                        16,
                        primary as usize + 16,
                        0.9,
                    );
                } else {
                    assert_eq!(marks.duration, [(kept + 1 + 32) * 80]);
                    assert_eq!(result["no_speech"], 1);
                    assert_eq!(result["selected"], 0);
                    assert_eq!(result["published"], 0);
                    assert_eq!(result["clips"], json!([]));
                }
            }
        }
    });
}
