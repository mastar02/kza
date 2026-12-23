//! EC916. Same microphone input, different synthetic speaker references.
//! No ASR, semantic labels or actions. The threshold shift is a measurement,
//! not a requirement that the current behaviour be preserved.
//! cargo test -p nexa-audiod --test room_pipeline playback::echo_floor -- --ignored --nocapture

use super::*;
use futures_util::FutureExt;
use nexa_audiod::dsp::{NOISE_FLOOR_DEFAULT, frame_rms};
use nexa_proto::v1::CancelPlaybackRequest;
use tracing::field::{Field, Visit};
use tracing::instrument::WithSubscriber;
use tracing_subscriber::{Layer, layer::Context, prelude::*};

const ROOM: &str = "living";
const W: usize = 3; // Zero-based. Exactly three complete frames precede the wake.
const LEVEL: f32 = 0.0018;
const LONG: usize = 449;
const TWO: usize = 111;
const OTHER: usize = 89;

fn waveform(preroll: bool, longest: usize) -> Vec<Vec<f32>> {
    // W+64 fences the full five-second cap (62 full frames and one half).
    let mut frames = vec![vec![LEVEL; FRAME_SAMPLES]; W + 65];
    if preroll {
        for frame in &mut frames[..W] {
            frame.fill(0.03);
        }
    }
    frames[W].fill(0.65);
    // W+4 and W+5 correlate with either reference. Only LONG correlates
    // thereafter. Match RMS throughout, including the unrelated control.
    // Reuse the parked speaker history. The 29-frame stress case reaches
    // the no-speech timeout and does not model a physical room delay.
    for post in 4..4 + longest {
        let delay = post * 83 % 2100;
        let mut mix = echo(LONG, delay, -0.7);
        if post <= 5 {
            for (sample, other) in mix.iter_mut().zip(echo(TWO, delay, 0.7)) {
                *sample += other;
            }
        }
        let scale = LEVEL / frame_rms(&mix);
        for x in &mut mix {
            *x *= scale;
        }
        assert!((frame_rms(&mix) - LEVEL).abs() < 1e-8);
        frames[W + post] = mix;
    }
    frames
}

struct ScriptedVad {
    peak: f32,
    n: usize,
    observed: mpsc::UnboundedSender<Vec<f32>>,
}

impl VadEngine for ScriptedVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.observed.send(samples.to_vec()).unwrap();
        let n = self.n;
        self.n += 1;
        Ok(match n.checked_sub(W) {
            None | Some(0) => TaggedVad.speech_probability(samples)?,
            Some(1..=3) => self.peak,
            _ => 0.,
        })
    }
}

// Observe the trigger and endpoint on this room future. The published
// PCM alone cannot tell us the two thresholds or the pre-wake votes.
#[derive(Default, PartialEq)]
struct Mark {
    kept: Option<u64>,
    votes: Option<u64>,
    decision: Option<String>,
    duration_ms: Option<u64>,
    level: Option<f32>,
    voice_ms: Option<u64>,
    vad_ms: Option<u64>,
    peak: Option<f32>,
}

impl Visit for Mark {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "decision" {
            self.decision = Some(format!("{value:?}"));
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "preroll_frames" => self.kept = Some(value),
            "preroll_voiced_frames" => self.votes = Some(value),
            "duration_ms" => self.duration_ms = Some(value),
            "voice_ms" => self.voice_ms = Some(value),
            "vad_voice_ms" => self.vad_ms = Some(value),
            _ => (),
        }
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        match field.name() {
            "level_threshold" => self.level = Some(value as f32),
            "peak_vad" => self.peak = Some(value as f32),
            _ => (),
        }
    }
}

struct Witness(mpsc::UnboundedSender<Mark>);

impl<S: tracing::Subscriber> Layer<S> for Witness {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let meta = event.metadata();
        if meta.target() == "nexa_audiod::runtime"
            && (meta.fields().field("vad_voice_ms").is_some()
                || meta.fields().field("preroll_voiced_frames").is_some())
        {
            let mut mark = Mark::default();
            event.record(&mut mark);
            let _ = self.0.send(mark);
        }
    }
}

async fn capture(
    wave: &[Vec<f32>],
    preroll: bool,
    peak: f32,
    speaker: Option<usize>,
    masks: usize,
) -> Mark {
    let mut lab = Lab::new().await;
    let (mic, rx) = mpsc::channel(1);
    let (observed, mut seen) = mpsc::unbounded_channel();
    let (send, mut events) = mpsc::unbounded_channel();
    let vad = ScriptedVad {
        peak,
        n: 0,
        observed,
    };
    let pipe = RoomPipeline::new(&room(ROOM), Source(rx), vad, Detector, 0.4)
        .with_quiet_context()
        .with_arbiter(lab.arbiter.clone());
    let subscriber = tracing_subscriber::registry().with(Witness(send));
    lab.workers.push(tokio::spawn(
        pipe.run(
            lab.service.clone(),
            Arc::new(SharedShadow::new(Shadow)),
            lab.stop.subscribe(),
        )
        .with_subscriber(subscriber),
    ));

    let mut playing = None;
    let mut expected = Vec::new();
    for (i, raw) in wave.iter().enumerate() {
        // The VAD callback for W+3 has already passed the echo check.
        if i == W + 4
            && let Some(seed) = speaker
        {
            playing = Some(lab.play(ROOM, seed).await);
        }
        mic.send(Some(raw.clone())).await.unwrap();
        let frame = seen.recv().await.unwrap();
        let masked = (W + 4..W + 4 + masks).contains(&i);
        assert_eq!(frame.len(), FRAME_SAMPLES);
        if masked {
            assert!(frame.iter().all(|x| x.to_bits() == 0), "missed echo at {i}");
        } else {
            assert!(
                frame
                    .iter()
                    .zip(raw)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "altered frame at {i}"
            );
        }
        expected.extend(frame.into_iter().flat_map(f32::to_le_bytes));
    }
    let start = events.recv().await.unwrap();
    assert_eq!(start.kept, Some(W as u64));
    assert_eq!(start.votes, Some(if preroll { W as u64 } else { 0 }));
    assert_eq!(start.level, Some(NOISE_FLOOR_DEFAULT * 1.8));
    let end = events.recv().await.unwrap();
    let decision = end.decision.as_deref().unwrap();
    assert_eq!(end.vad_ms, Some(0));
    assert_eq!(end.peak, Some(peak));
    let sent = decision == "Complete";
    if sent {
        let u = lab.commands.next().await.unwrap().unwrap();
        assert_eq!(u.kind(), UtteranceKind::Command);
        assert!(u.follow_up_of.is_empty());
        assert_eq!(u.sample_rate, 16_000);
        let bytes = end.duration_ms.unwrap() as usize * 64;
        assert!(u.pcm_f32le == expected[..bytes]);
    }
    let status = lab
        .service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let w = status.microphones[0].wake.unwrap();
    assert_eq!(w.detected, 1);
    assert_eq!(
        (w.selected, w.published, w.dropped),
        (u64::from(sent), u64::from(sent), 0)
    );
    assert_eq!(w.no_speech, u64::from(decision == "NoSpeech"));
    assert_eq!(w.incomplete, u64::from(decision == "IncompleteAtMax"));
    assert_eq!(w.published + w.no_speech + w.incomplete, 1);
    if let Some(task) = playing {
        lab.assert_playing(ROOM, wave.len() as u64).await;
        lab.service
            .cancel_playback(Request::new(CancelPlaybackRequest {
                zone_id: format!("zone_{ROOM}"),
                barge_in_token: format!("token-{ROOM}"),
            }))
            .await
            .unwrap();
        let receipt = task.await.unwrap();
        assert!(!receipt.completed && !receipt.interrupted_by_barge_in);
    }
    assert!(lab.commands.next().now_or_never().is_none());
    lab.close().await;
    assert!(matches!(
        events.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
    end
}

// A future change to echo handling should revisit these observations.
// The first scene runs even when the full lab matrix is excluded.
#[tokio::test]
async fn the_third_mask_has_the_effect_of_an_input_zero() {
    three_masks().await;
}

async fn three_masks() {
    check_floor(true, 0.01, 3, ("IncompleteAtMax", 5000, 4760)).await;
}

#[tokio::test]
#[ignore = "EC916 synthetic characterization of masked levels, not a desired endpoint policy"]
async fn three_echoes_and_the_post_wake_floor() {
    three_masks().await;
    check_floor(false, 0.21, 10, ("Complete", 1040, 240)).await;
    check_floor(false, 0.19, 10, ("NoSpeech", 2560, 1760)).await;
    check_floor(false, 0.19, 29, ("NoSpeech", 2560, 240)).await;
}

async fn check_floor(preroll: bool, peak: f32, longest: usize, expected: (&str, u64, u64)) {
    let mut wave = waveform(preroll, longest);
    for (speaker, masks) in [
        (None, 0),
        (Some(OTHER), 0),
        (Some(TWO), 2),
        (Some(LONG), longest),
    ] {
        let end = tokio::time::timeout(
            Duration::from_secs(5),
            capture(&wave, preroll, peak, speaker, masks),
        )
        .await
        .unwrap();
        let post_ms = end.duration_ms.unwrap() - (W as u64 + 1) * 80;
        let decision = end.decision.as_deref().unwrap();
        let threshold = end.level.unwrap();
        let voice = end.voice_ms.unwrap();
        assert!(threshold.is_finite() && threshold > 0.0);
        println!(
            "pre={preroll} peak={peak} span={longest} playback={} masks={masks} threshold={threshold:.6} post_ms={post_ms} voice_ms={voice} decision={decision}",
            speaker.is_some()
        );
        if masks < 3 {
            assert_eq!(threshold, NOISE_FLOOR_DEFAULT * 1.8);
            assert_eq!(voice, 0);
            assert_eq!(
                (decision, post_ms),
                if preroll {
                    ("Complete", 1200)
                } else {
                    ("NoSpeech", 2560)
                }
            );
        } else {
            // A masked frame is currently indistinguishable from a
            // physical zero here. Record the cost of that assumption.
            assert_eq!(threshold, nexa_audiod::dsp::NOISE_FLOOR_MIN * 1.8);
            assert_eq!((decision, post_ms, voice), expected);
            // Final arm only. Feed the same zeros directly with no speaker,
            // as a counterfactual to a change from playback state alone.
            // A later policy may deliberately distinguish the two cases.
            for frame in &mut wave[W + 4..W + 4 + longest] {
                frame.fill(0.0);
            }
            let quiet = tokio::time::timeout(
                Duration::from_secs(5),
                capture(&wave, preroll, peak, None, 0),
            )
            .await
            .unwrap();
            println!("zero_control_matches={}", quiet == end);
            assert!(quiet == end, "pre={preroll} peak={peak} masks={masks}");
        }
    }
}
