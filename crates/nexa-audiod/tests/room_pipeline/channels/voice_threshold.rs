//! AC968/977. One-room primary captures with fixed stereo S16 and scripted VAD.
//! Count channel labels across the actual published samples, independently
//! of the post-wake endpoint. No model, playback, admission or device.

use super::*;
use futures_util::FutureExt;
use nexa_proto::v1::{ChannelComparison, WakeCounters};
use tokio::sync::oneshot;

const W: usize = 15;
const N: usize = W + 1 + 33; // One observation beyond the no-speech deadline.

#[derive(Clone, Copy)]
struct Scene {
    pairs: [[i16; 2]; N],
    scores: [f32; N],
}

impl Scene {
    fn new() -> Self {
        let mut pairs = std::array::from_fn(|i| [64, -2000 - i as i16]);
        pairs[W][0] = -64; // Preserve the post-wake trials' original marker.
        pairs[W + 8][0] = 0; // Genuine digital silence, never an echo mask.
        Self {
            pairs,
            scores: [0.01; N],
        }
    }

    fn post(n: usize, level: i16, peak: f32) -> Self {
        let mut scene = Self::new();
        for pair in &mut scene.pairs[W + 1..=W + n] {
            pair[0] = level;
        }
        scene.scores[W + 1] = peak; // Exactly one peak, even with six loud frames.
        scene
    }

    fn prefix(third: f32) -> Self {
        let mut scene = Self::new();
        for pair in &mut scene.pairs[W - 3..W] {
            pair[0] = 1024;
        }
        scene.pairs[W] = scene.pairs[W - 1];
        scene.scores[W - 3..W].copy_from_slice(&[0.35, 0.35, third]);
        scene
    }
}

// Use the frame clock so even a completely silent input has the same
// scripted primary detection. Check the active samples on rejections too.
struct Crossing {
    index: usize,
    pairs: [[i16; 2]; N],
}

impl WakeEngine for Crossing {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let i = self.index;
        self.index += 1;
        let pair = self.pairs.get(i).ok_or(AudioError::Unavailable)?;
        let expected = f32::from(pair[0]) / 32768.;
        if samples.len() != FRAME_SAMPLES || samples.iter().any(|&s| s != expected) {
            return Err(AudioError::Unavailable);
        }
        Ok(if i == W { 0.90 } else { 0. })
    }
}

struct Votes {
    scores: [f32; N],
    index: usize,
    decision: usize,
    fence: mpsc::UnboundedSender<(usize, oneshot::Sender<()>)>,
}

impl VadEngine for Votes {
    fn speech_probability(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        let i = self.index;
        self.index += 1;
        // Inference runs on the blocking worker. By entry to the next
        // inference the preceding frame has completed endpoint processing.
        if i == self.decision || i == self.decision + 1 {
            let (release, wait) = oneshot::channel();
            self.fence
                .send((i, release))
                .map_err(|_| AudioError::Unavailable)?;
            wait.blocking_recv().map_err(|_| AudioError::Unavailable)?;
        }
        self.scores.get(i).copied().ok_or(AudioError::Unavailable)
    }
}

struct Tap(mpsc::UnboundedSender<Vec<u8>>);

impl ShadowStt for Tap {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        self.0
            .send(samples.iter().flat_map(|x| x.to_le_bytes()).collect())
            .map_err(|_| AudioError::Unavailable)?;
        Ok("synthetic".into())
    }
}

async fn counts(service: &AudioService<Ma1260, Simulation>) -> WakeCounters {
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(status.microphones.len(), 1);
    status.microphones[0].wake.unwrap()
}

fn check_labels(
    stats: ChannelComparison,
    scene: &Scene,
    active: usize,
    through: usize,
    voice: u32,
    middle: u32,
) {
    let frames = through as u32 + 1;
    assert_eq!(stats.live_channel, Some(active as u32));
    assert_eq!(stats.voice_frames, voice);
    assert_eq!(stats.background_frames, frames - voice - middle);
    assert_eq!(stats.clipped_samples, [0, 0]);
    for side in 0..2 {
        let sum = |include: fn(f32) -> bool| -> u64 {
            (0..=through)
                .filter(|&i| include(scene.scores[i]))
                .map(|i| (i64::from(scene.pairs[i][side]).pow(2) as u64) * FRAME_SAMPLES as u64)
                .sum()
        };
        let output = active ^ side;
        let zeros = scene.pairs[..=through]
            .iter()
            .filter(|p| p[side] == 0)
            .count();
        assert_eq!(stats.zero_frames[output], zeros as u32);
        assert_eq!(stats.energy[output], sum(|_| true));
        assert_eq!(stats.voice_energy[output], sum(|p| p >= 0.50));
        assert_eq!(stats.background_energy[output], sum(|p| p < 0.20));
    }
}

// Some((K, voice, middle)) means one complete command ending at W+K.
// None must reach an actual NoSpeech at W+32, never just a missing reply.
async fn trial(scene: Scene, active: usize, expected: Option<(usize, u32, u32)>) {
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, blocks) = mpsc::channel(N);
    let (tap, mut observed) = mpsc::unbounded_channel();
    let (fence, mut reached) = mpsc::unbounded_channel();
    let decision = W + expected.map_or(32, |e| e.0);
    let mut room = room("living");
    room.mic_channel = active as _;
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room,
            StereoSource { active, blocks },
            Votes {
                scores: scene.scores,
                index: 0,
                decision,
                fence,
            },
            Crossing {
                index: 0,
                pairs: scene.pairs,
            },
            0.4,
        )
        .with_quiet_context()
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(Tap(tap))),
            shutdown,
        ),
    );

    for pair in scene.pairs {
        tx.send((pair, 1)).await.unwrap();
    }
    let published = u64::from(expected.is_some());
    for after in [0_u64, 1] {
        let (index, release) = reached.recv().await.unwrap();
        assert_eq!(index, decision + after as usize);
        let w = counts(&service).await;
        assert_eq!(w.detected, 1);
        assert_eq!(
            (w.selected, w.no_speech),
            (after * published, after * (1 - published))
        );
        release.send(()).unwrap();
    }
    wait_for_frames(&service, N as u64).await;
    if let Some((_, voice, middle)) = expected {
        let command = plain.next().await.unwrap().unwrap();
        let mut rich = review.next().await.unwrap().unwrap();
        let stats = rich.channels.take().unwrap();
        assert!(command == rich && command.channels.is_none());
        assert_eq!(command.kind(), UtteranceKind::Command);
        assert_eq!(command.wake_score, 0.90);
        assert!(command.uncontested_wake && !command.ambiguous_source);
        assert!(command.follow_up_of.is_empty() && !command.leading_speech_cut);
        assert_eq!(command.parakeet_shadow_text, "synthetic");
        let bytes: Vec<_> = scene.pairs[..=decision]
            .iter()
            .flat_map(|p| {
                (f32::from(p[0]) / 32768.)
                    .to_le_bytes()
                    .repeat(FRAME_SAMPLES)
            })
            .collect();
        assert!(command.pcm_f32le == bytes);
        assert!(observed.recv().await.unwrap() == bytes);
        check_labels(stats, &scene, active, decision, voice, middle);
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    let w = counts(&service).await;
    assert_eq!(
        (w.detected, w.no_speech, w.selected, w.published),
        (1, 1 - published, published, published)
    );
    assert_eq!(w.incomplete + w.yielded + w.dropped + w.recovered, 0);
    assert!(plain.next().now_or_never().is_none() && review.next().now_or_never().is_none());
    assert!(observed.try_recv().is_err());
}

#[tokio::test]
async fn level_evidence_can_publish_with_every_frame_classified_as_background() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for active in 0..2 {
            for (peak, expected) in [
                (0.10_f32.next_down(), None),
                (0.10, Some((14, 0, 0))),
                (0.10_f32.next_up(), Some((14, 0, 0))),
                (0.20_f32.next_down(), Some((14, 0, 0))),
                (0.20, Some((14, 0, 1))),
                (0.20_f32.next_up(), Some((14, 0, 1))),
                (0.50_f32.next_down(), Some((14, 0, 1))),
                (0.50, Some((14, 1, 0))),
                (0.50_f32.next_up(), Some((14, 1, 0))),
            ] {
                trial(Scene::post(6, 1024, peak), active, expected).await;
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn level_duration_and_peak_are_required_below_the_middle_band() {
    tokio::time::timeout(Duration::from_secs(5), async {
        // The other channel always exceeds RMS 0.025. Only the active
        // channel crosses it between the adjacent S16 values 819 and 820.
        for active in 0..2 {
            trial(Scene::post(6, 819, 0.10), active, None).await;
            trial(Scene::post(6, 820, 0.10), active, Some((14, 0, 0))).await;
            trial(Scene::post(5, 1024, 0.20_f32.next_down()), active, None).await;
            trial(Scene::post(5, 1024, 0.20), active, Some((13, 0, 1))).await;

            // The endpoint takes separate post-wake maxima. The VAD peak
            // can occur on silence after all six loud frames, but not at W.
            let mut separate = Scene::post(6, 1024, 0.10);
            separate.scores.swap(W + 1, W + 8);
            trial(separate, active, Some((14, 0, 0))).await;
            separate.scores.swap(W + 8, W);
            trial(separate, active, None).await;
        }
    })
    .await
    .unwrap();
}

async fn compare_third_vote(mut scene: Scene, active: usize) {
    // Identical stereo samples at both positions and across both trials.
    // Only the timing of the third vote relative to the trigger changes.
    assert_eq!(scene.pairs[W - 1], scene.pairs[W]);
    trial(scene, active, Some((15, 0, 3))).await;
    scene.scores.swap(W - 1, W);
    trial(scene, active, None).await;
}

#[tokio::test]
async fn three_weak_preroll_votes_need_no_post_trigger_voice() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in 0..2 {
            trial(Scene::prefix(0.35_f32.next_down()), active, None).await;
            trial(Scene::prefix(0.35_f32.next_up()), active, Some((15, 0, 3))).await;
            compare_third_vote(Scene::prefix(0.35), active).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn scripted_preroll_votes_can_publish_flat_low_or_silent_active_pcm() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for level in [64, 0] {
            let mut flat = Scene::prefix(0.35);
            for pair in &mut flat.pairs {
                pair[0] = level;
            }
            for active in 0..2 {
                compare_third_vote(flat, active).await;
            }
        }
    })
    .await
    .unwrap();
}
