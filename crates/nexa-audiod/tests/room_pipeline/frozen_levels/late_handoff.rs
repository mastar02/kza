//! HF363. A late primary preempts an open secondary. Only a publication
//! exposes PCM. On NoSpeech the observations stop at the endpoint counters.
use super::*;
use std::sync::Mutex;
use tracing::field::{Field, Visit};
use tracing::instrument::WithSubscriber;
use tracing_subscriber::{Layer, layer::Context, prelude::*};

#[cfg(feature = "voice-lab")]
#[path = "late_handoff/strict_controls.rs"]
mod strict_controls;

#[derive(Debug, PartialEq)]
enum Mark {
    Secondary(u64, u64),
    Superseded,
    Primary(u64, u64, bool),
    Complete(u64),
    NoSpeech(u64),
    Unexpected(&'static str),
}
use Mark::*;

#[derive(Default)]
struct Fields {
    kept: Option<u64>,
    votes: Option<u64>,
    cut: Option<bool>,
    secondary: Option<bool>,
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
            "multi_rate" => self.secondary = Some(value),
            "wake_dropped" => self.dropped = value,
            _ => (),
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "decision" => self.end = Some(value.to_owned()),
            "stage" => self.provisional = value == "provisional",
            "cause" => self.threshold = value == "primary_threshold_met",
            _ => (),
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if matches!(field.name(), "decision" | "stage" | "cause") {
            self.record_str(field, &format!("{value:?}"));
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
                // Primary has a cut field and no multi_rate field. Record
                // malformed events for checks after the subscriber detaches.
                match (f.kept, f.votes, f.secondary, f.cut) {
                    (Some(k), Some(v), Some(true), None) if !has("leading_speech_cut") => {
                        Secondary(k, v)
                    }
                    (Some(k), Some(v), None, Some(cut)) if !has("multi_rate") => Primary(k, v, cut),
                    _ => Unexpected("trigger"),
                }
            }
            "nexa_audiod::wake_drop" if has("wake_dropped") => {
                event.record(&mut f);
                if f.dropped && f.provisional && f.threshold {
                    Superseded
                } else {
                    Unexpected("drop")
                }
            }
            "nexa_audiod::runtime" if has("vad_voice_ms") => {
                event.record(&mut f);
                match (f.end.as_deref(), f.duration, f.voice, f.vad_voice) {
                    (Some("Complete"), Some(ms), Some(0), Some(0)) => Complete(ms),
                    (Some("NoSpeech"), Some(ms), Some(0), Some(0)) => NoSpeech(ms),
                    _ => Unexpected("endpoint"),
                }
            }
            _ => return,
        };
        self.0
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .push(mark);
    }
}

fn scene(primary: Option<i16>, bank: bool, last_vote: f32) -> Arc<Slot> {
    scored_scene(primary.map(|i| (i, 0.9)), bank, last_vote)
}

fn scored_scene(primary: Option<(i16, f32)>, bank: bool, last_vote: f32) -> Arc<Slot> {
    let frames: Vec<_> = (0..76)
        .map(|i| {
            // Frame 27 tests an extra VAD vote at the same quiet magnitude.
            let (level, vad) = match i {
                20..=26 => (1000 + i, 0.9),
                27 => (32, last_vote),
                _ => (if i % 2 == 0 { 32 } else { -32 }, 0.01),
            };
            let score = primary
                .filter(|(at, _)| *at == i)
                .map_or(0., |(_, score)| score);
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
    assert!(u.rms.is_finite() && u.rms > 0.0);
    assert!(start <= 20 * FRAME_SAMPLES && end >= 28 * FRAME_SAMPLES);
    assert_eq!(start % FRAME_SAMPLES, 0);
    assert_eq!(end % FRAME_SAMPLES, 0);
    assert_eq!(u.pcm_f32le.len(), (end - start) * 4);
    let (frames, tail) = u.pcm_f32le.as_chunks::<{ 4 * FRAME_SAMPLES }>();
    assert!(tail.is_empty());
    for (i, frame) in frames.iter().enumerate() {
        let n = start / FRAME_SAMPLES + i;
        let expected = match n {
            20..=26 => (1000 + n) as f32,
            27 => 32.,
            n if n.is_multiple_of(2) => 32.,
            _ => -32.,
        };
        let bytes = (expected / 32768.).to_le_bytes();
        assert!(
            frame.as_chunks::<4>().0.iter().all(|x| *x == bytes),
            "PCM at frame {n}"
        );
    }
}

async fn observe(slot: Arc<Slot>, quiet_context: bool) -> (Value, Vec<Mark>) {
    let (result, seen, _) = observe_guard(slot, quiet_context, 0).await;
    assert_eq!(result["guard"], 0);
    (result, seen)
}

async fn observe_guard(
    slot: Arc<Slot>,
    quiet_context: bool,
    rejections: u8,
) -> (Value, Vec<Mark>, nexa_proto::v1::WakeCounters) {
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
    let (_, service) = services();
    let run = run_seeded(
        Feed(slot.clone()),
        service,
        slot.clone(),
        quiet_context,
        rejections,
        |u| {
            check_pcm(&slot, u);
            inspected += 1;
        },
    );
    let (result, counts) =
        tokio::time::timeout(Duration::from_secs(6), run.with_subscriber(reporter))
            .await
            .unwrap();
    assert_eq!(result["enabled"], quiet_context);
    assert_eq!(result["incomplete"], 0);
    assert_eq!(result["followups"], 0);
    assert_eq!(result["replies"], json!([]));
    assert_eq!(result["published"], inspected);
    let seen = std::mem::take(&mut *marks.lock().unwrap());
    (result, seen, counts)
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
        // At W=35 the first loud frame is W-15. An open provisional
        // recording interrupts the quiet history even if preempted.
        for bank in [false, true] {
            let slot = scene(Some(35), bank, 0.01);
            for enabled in [false, true] {
                let start = if enabled && !bank { 17 } else { 20 };
                let (result, marks) = observe(slot.clone(), enabled).await;
                assert_eq!(result["detected"], 1 + usize::from(bank));
                assert_eq!(result["dropped"], usize::from(bank));
                published(&result, UtteranceKind::Command, start, 51, 0.9);
                let mut expected = Vec::new();
                if bank {
                    expected.extend([Secondary(24, 7), Superseded]);
                }
                expected.extend([Primary(15, 7, false), Complete((51 - start as u64) * 80)]);
                assert_eq!(marks, expected);
            }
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

// HF776. Characterize the order of two decisions without changing either
// veto. The bank opens at 31. Only the primary score at 32 changes.
// Seed the guard without an earlier claim or playback.
#[cfg(feature = "voice-lab")]
#[test]
fn strict_guard_can_lose_both_routes_at_takeover() {
    use Outcome::*;
    enum Outcome {
        BankOnly,
        BothLost,
        PrimaryOnly,
    }

    replay(async {
        tokio::time::pause();
        let baseline = scene(None, true, 0.01);
        // Expected publication with zero and three prior rejections.
        for (score, routes) in [
            (0.39, [BankOnly, BankOnly]),
            (0.40_f32.next_down(), [BankOnly, BankOnly]),
            (0.40, [PrimaryOnly, BothLost]),
            (0.40_f32.next_up(), [PrimaryOnly, BothLost]),
            (0.42, [PrimaryOnly, BothLost]),
            (0.45_f32.next_down(), [PrimaryOnly, BothLost]),
            (0.45, [PrimaryOnly, PrimaryOnly]),
            (0.45_f32.next_up(), [PrimaryOnly, PrimaryOnly]),
        ] {
            let slot = scored_scene(Some((32, score)), true, 0.01);
            assert!(slot.pcm == baseline.pcm);
            for (rejects, expected) in [0, 3].into_iter().zip(routes) {
                let (result, marks, w) = observe_guard(slot.clone(), true, rejects).await;
                let context = format!("score={score:?} rejects={rejects}");
                let (detected, dropped, selected, blocked) = match expected {
                    BankOnly => {
                        assert_eq!(marks, [Secondary(24, 7), Complete(40 * 80)], "{context}");
                        published(&result, UtteranceKind::MultiRateWake, 7, 47, 0.7);
                        (1, 0, 1, 0)
                    }
                    BothLost => {
                        // Superseded requires provisional / primary_threshold_met.
                        // No primary trigger or endpoint follows the veto.
                        assert_eq!(marks, [Secondary(24, 7), Superseded], "{context}");
                        assert_eq!(result["clips"], json!([]), "{context}");
                        (1, 1, 0, 1)
                    }
                    PrimaryOnly => {
                        assert_eq!(
                            marks,
                            [
                                Secondary(24, 7),
                                Superseded,
                                Primary(15, 7, false),
                                Complete(31 * 80),
                            ],
                            "{context}"
                        );
                        published(&result, UtteranceKind::Command, 17, 48, score);
                        (2, 1, 1, 0)
                    }
                };
                let (normal, strict) = if rejects == 0 { (76, 0) } else { (0, 76) };
                assert_eq!(
                    w,
                    nexa_proto::v1::WakeCounters {
                        detected,
                        dropped,
                        selected,
                        published: selected,
                        guard_normal_frames: normal,
                        guard_strict_frames: strict,
                        guard_normal_voice_frames: if rejects == 0 { 7 } else { 0 },
                        guard_strict_voice_frames: if rejects == 0 { 0 } else { 7 },
                        guard_blocked_frames: blocked,
                        guard_strict_blocked_frames: blocked,
                        ..Default::default()
                    },
                    "{context}"
                );
            }
        }
    });
}

#[cfg(feature = "voice-lab")]
#[test]
fn strict_guard_block_only_preempts_a_still_open_secondary() {
    replay(async {
        tokio::time::pause();
        // Same blocked primary at the last frame needed by the secondary
        // endpoint, then one frame later, with the same PCM, VAD and bank.
        let baseline = scene(None, true, 0.01);
        for at in [46, 47] {
            let slot = scored_scene(Some((at, 0.42)), true, 0.01);
            assert!(slot.pcm == baseline.pcm);
            let (result, marks, w) = observe_guard(slot, true, 3).await;
            assert_eq!(w.guard_strict_frames, 76);
            assert_eq!(w.guard_strict_blocked_frames, 1);
            assert_eq!(w.guard_strict_blocked_voice_frames, 0);
            assert_eq!(w.detected, 1);
            if at == 46 {
                assert_eq!(marks, [Secondary(24, 7), Superseded]);
                assert_eq!((w.dropped, w.selected, w.published), (1, 0, 0));
                assert_eq!(result["clips"], json!([]));
            } else {
                assert_eq!(marks, [Secondary(24, 7), Complete(40 * 80)]);
                assert_eq!(w.dropped, 0);
                published(&result, UtteranceKind::MultiRateWake, 7, 47, 0.7);
            }
        }
    });
}
