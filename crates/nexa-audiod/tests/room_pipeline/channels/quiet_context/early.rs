//! LP166-T. Keep the primary decision on its original samples. Compare
//! the final mono and both channels against the same synthetic timeline.
use super::*;

const TRIGGER: usize = W0 + 16;
const ORIGINAL: usize = 20;
const START: usize = TRIGGER - ORIGINAL;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scene {
    Stable,
    Cold,
    Short,
    Quiet(i16),
    First(i16),
    Dip(usize),
    PriorVoice,
    Zero,
    Clause,
    Gap,
    Mono,
    Renew(usize),
}

fn timeline(scene: Scene, onset: usize, frames: usize) -> Vec<[i16; 2]> {
    // The first 16 frames establish a real floor near .0017, below
    // 115/32768 divided by 1.8. Without them the initial .002 floor
    // already accepts that same last quiet frame for the normal extension.
    let first = TRIGGER - onset;
    let end = START + frames;
    (0..end)
        .map(|i| {
            let live = match scene {
                Scene::PriorVoice if i == TRIGGER - 24 => 4096,
                Scene::Zero if i == TRIGGER - 24 => 0,
                Scene::Clause if (TRIGGER - 28..TRIGGER - 24).contains(&i) => 4096,
                Scene::Quiet(n) if i + 1 == first => n,
                Scene::First(n) if i == first => n,
                Scene::Dip(n) if i == TRIGGER - n => 198,
                _ if i + 1 == first => 115,
                _ if i == TRIGGER => 24576,
                _ if (first..end - 8).contains(&i) => 4096 + i as i16,
                _ if (TRIGGER - 24..START).contains(&i) => 40 + i as i16,
                _ => 56,
            };
            [live, 64 + i as i16]
        })
        .collect()
}

struct Levels;

fn vad(level: i16) -> f32 {
    match level {
        130 => 0.2,
        131 => 0.2_f32.next_down(),
        196 | 197 => 0.5,
        198 => 0.5_f32.next_down(),
        328.. => 0.9,
        _ => 0.09,
    }
}

impl VadEngine for Levels {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(vad((samples[0] * 32768.) as i16))
    }
}

// As in HF27, hand the real writer to the test. Fence every push at the
// detector, and every real loss at the reset. Never sleep for a handoff.
struct Input(mpsc::UnboundedSender<CaptureProducer>);

impl CaptureSource for Input {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        self.0.send(producer).unwrap();
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Trigger(mpsc::UnboundedSender<Option<i16>>);

impl WakeEngine for Trigger {
    fn reset(&mut self) {
        self.0.send(None).unwrap();
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.0.send(Some((samples[0] * 32768.) as i16)).unwrap();
        Detector.wake_score(samples)
    }
}

fn push(writer: &mut CaptureProducer, active: usize, mut pair: [i16; 2], n: usize) {
    let live = f32::from(pair[0]) / 32768.;
    pair.swap(0, active);
    writer
        .try_push_stereo(
            &vec![live; n],
            &pair.repeat(n),
            active,
            writer.comparison_generation(),
        )
        .unwrap();
}

fn totals(stats: ChannelComparison, active: usize, pairs: &[[i16; 2]]) {
    assert_eq!(stats.live_channel, Some(active as u32));
    let voice = |pair: &&[i16; 2]| vad(pair[0]) >= 0.5;
    let quiet = |pair: &&[i16; 2]| vad(pair[0]) < 0.2;
    assert_eq!(
        stats.voice_frames as usize,
        pairs.iter().filter(voice).count()
    );
    assert_eq!(
        stats.background_frames as usize,
        pairs.iter().filter(quiet).count()
    );
    for side in 0..2 {
        let energy = |p: &[i16; 2]| i64::from(p[side]).pow(2) as u64 * FRAME_SAMPLES as u64;
        let channel = active ^ side;
        assert_eq!(stats.energy[channel], pairs.iter().map(energy).sum::<u64>());
        assert_eq!(
            stats.voice_energy[channel],
            pairs.iter().filter(voice).map(energy).sum::<u64>()
        );
        assert_eq!(
            stats.background_energy[channel],
            pairs.iter().filter(quiet).map(energy).sum::<u64>()
        );
    }
}

async fn replay(active: usize, onset: usize, frames: usize, scene: Scene, enabled: bool) -> usize {
    let pairs = timeline(scene, onset, frames);
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (sources, mut writers) = mpsc::unbounded_channel();
    let (progress, mut seen) = mpsc::unbounded_channel();
    let (tap, mut observed) = mpsc::unbounded_channel();
    let pipe = RoomPipeline::new(
        &RoomDefinition {
            mic_channel: active as u8,
            ..room("escritorio")
        },
        Input(sources),
        Levels,
        Trigger(progress),
        0.4,
    );
    let pipe = if enabled {
        pipe.with_quiet_context()
    } else {
        pipe
    };
    let worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(Tap(tap))),
        shutdown,
    ));
    let mut writer = writers.recv().await.unwrap();
    assert_eq!(seen.recv().await, Some(None));
    let generation = writer.comparison_generation().unwrap();
    let skip = match scene {
        Scene::Cold => TRIGGER - 24,
        Scene::Short => TRIGGER - 23,
        _ => 0,
    };
    for (i, &pair) in pairs.iter().enumerate().skip(skip) {
        if scene == Scene::Gap && i == START - 1 {
            writer.mark_discontinuity();
            push(&mut writer, active, pair, FRAME_SAMPLES);
            assert_eq!(seen.recv().await, Some(None));
            continue;
        }
        if scene == Scene::Renew(i) {
            push(&mut writer, active, pair, 320);
            drop(review);
            review = subscribe(&service, true).await;
            while writer
                .comparison_generation()
                .is_none_or(|g| g == generation)
            {
                tokio::task::yield_now().await;
            }
            push(&mut writer, active, pair, FRAME_SAMPLES - 320);
        } else if scene == Scene::Mono && i == START - 1 {
            writer
                .try_push(&[f32::from(pair[0]) / 32768.; FRAME_SAMPLES])
                .unwrap();
        } else {
            push(&mut writer, active, pair, FRAME_SAMPLES);
        }
        assert_eq!(seen.recv().await, Some(Some(pair[0])));
    }

    let clip = plain.next().await.unwrap().unwrap();
    let mut rich = review.next().await.unwrap().unwrap();
    let shadow = observed.recv().await.unwrap();
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let wake = status.microphones[0].wake.unwrap();
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (1, 1, 1, 0)
    );
    assert_eq!(
        wake.incomplete + wake.no_speech + wake.yielded + wake.recovered,
        0
    );
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(plain.next().now_or_never().is_none() && review.next().now_or_never().is_none());
    assert!(observed.try_recv().is_err());
    let stats = rich.channels.take();
    assert!(clip.channels.is_none() && rich == clip);
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!(clip.room_id, "escritorio");
    assert_eq!((clip.capture_epoch, clip.sample_rate), (0, 16_000));
    assert_eq!(clip.wake_score, 0.9);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert_eq!(clip.leading_speech_cut, scene == Scene::Clause);
    assert_eq!(clip.parakeet_shadow_text, "synthetic");

    // 55 post-trigger speech frames plus 600 ms of silence exactly fill
    // the five-second endpoint budget. Only half the last frame is used.
    let half = frames == 84;
    let trimmed = if half { FRAME_SAMPLES / 2 } else { 0 };
    let n = shadow.len() + trimmed;
    assert!(n.is_multiple_of(FRAME_SAMPLES));
    let start = pairs.len() - n / FRAME_SAMPLES;
    let mut expected = pairs[start..]
        .iter()
        .flat_map(|p| std::iter::repeat_n(f32::from(p[0]) / 32768., FRAME_SAMPLES))
        .collect::<Vec<_>>();
    expected.truncate(n - trimmed);
    assert!(shadow == expected);
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(expected.iter().copied().flat_map(f32::to_le_bytes))
    );
    assert_eq!(
        clip.rms.to_bits(),
        frame_rms(&expected[(TRIGGER - 15 - start) * FRAME_SAMPLES..]).to_bits()
    );
    assert!(n - trimmed <= 112_000);
    assert_eq!(n - trimmed <= 64_000, frames <= 50);
    let unbound = matches!(scene, Scene::Renew(at) if at >= start);
    assert_eq!(clip.audio_start_bound_unix_ms == 0, unbound);
    assert!(clip.audio_start_bound_unix_ms <= clip.captured_at_unix_ms);
    if half || unbound || (scene == Scene::Mono && start < START) {
        assert!(stats.is_none());
    } else {
        totals(stats.unwrap(), active, &pairs[start..]);
    }
    TRIGGER - start
}

async fn contrast(active: usize, onset: usize, frames: usize, scene: Scene, expected: usize) {
    tokio::time::timeout(Duration::from_secs(5), async {
        let original = replay(active, onset, frames, scene, false).await;
        assert_eq!(
            original,
            if scene == Scene::Cold {
                onset + 4
            } else {
                ORIGINAL
            },
            "baseline {scene:?}, W-{onset}, {frames}"
        );
        let actual = replay(active, onset, frames, scene, true).await;
        assert_eq!(actual, expected, "opt-in {scene:?}, W-{onset}, {frames}");
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn four_quiet_frames_before_the_first_strong_vote_fit_exactly_or_above_four_seconds() {
    for active in [0, 1] {
        for onset in 17..=19 {
            let kept = onset + 4;
            for frames in [50 - (kept - ORIGINAL), 51] {
                contrast(active, onset, frames, Scene::Stable, kept).await;
            }
        }
    }
    // Longest complete frames at the endpoint. Even 83 + 3 stays under 7 s.
    contrast(1, 19, 83, Scene::Stable, 23).await;
}

#[tokio::test]
async fn neither_a_partial_prefix_nor_a_shorter_tail_can_buy_the_extra_context() {
    for onset in 17..=19 {
        for frames in 51 - (onset + 4 - ORIGINAL)..=50 {
            contrast(0, onset, frames, Scene::Stable, ORIGINAL).await;
        }
    }
    // Same native 83.5 frames and no whole-frame comparison at the cap.
    contrast(1, 19, 84, Scene::Stable, ORIGINAL).await;
}

#[tokio::test]
async fn s16_and_vad_limits_include_the_last_quiet_and_first_strong_values() {
    // 131 / 32768 < .004 and 197 / 32768 > .006.
    // The VAD scores are just below .20 and exactly .50 respectively.
    for scene in [Scene::Quiet(131), Scene::First(197), Scene::Dip(13)] {
        contrast(1, 17, 49, scene, 21).await;
    }
}

#[tokio::test]
async fn vetoed_or_incomplete_evidence_preserves_the_original_twenty_frames() {
    for scene in [
        Scene::Short,
        Scene::Gap,
        Scene::Zero,
        Scene::PriorVoice,
        Scene::Clause,
        Scene::Quiet(132),
        Scene::Quiet(130), // VAD .20
        Scene::First(196),
        Scene::First(198), // VAD just below .50
        Scene::Dip(15),
        Scene::Dip(14),
    ] {
        contrast(0, 17, 49, scene, ORIGINAL).await;
    }
    // With fewer than thirteen idle observations, no quiet frame needs
    // rescuing. The natural 21-frame result must not widen again.
    contrast(0, 17, 49, Scene::Cold, 21).await;
}

#[tokio::test]
async fn missing_review_evidence_only_removes_unproved_metadata_from_the_longer_mono() {
    // W-21 is outside the 20-frame reference. A missing stereo witness
    // there costs only the extended totals. A renewal inside a frame also
    // invalidates review timing on every recording containing that frame.
    for scene in [
        Scene::Mono,
        Scene::Renew(START - 1),
        Scene::Renew(TRIGGER + 2),
    ] {
        contrast(1, 17, 49, scene, 21).await;
    }
}
