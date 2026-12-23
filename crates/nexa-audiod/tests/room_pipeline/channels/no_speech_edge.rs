//! CM1012. A NoSpeech endpoint owns its last frame. Compare the room-wide
//! VAD count with the exact, possibly shorter interval of the next command.
//! All indices are one-based and inclusive. No ASR or real input.

use super::*;
use futures_util::FutureExt;
use nexa_audiod::traits::DisabledShadow;
use nexa_proto::v1::ChannelComparison;
use tokio::sync::oneshot;

const W: usize = 64;
const BURST: std::ops::RangeInclusive<usize> = 65..=72;
const LAST: usize = 80;
const END: usize = 105; // Beyond both NoSpeech deadlines and the command tail.

#[derive(Debug, Clone, Copy)]
struct Scene {
    prior: Option<usize>,
    wake: bool,
    vote: usize,
    post: (i16, f32),
}

impl Scene {
    // The detector schedule and the position of the lone VAD vote never
    // change the PCM. The second channel has its own time-varying markers.
    fn level(self, i: usize) -> i16 {
        match i {
            63 => 768,
            W => 48,
            _ if BURST.contains(&i) => self.post.0,
            _ => 32,
        }
    }

    fn check_totals(self, totals: &ChannelComparison, active: usize, first: usize) {
        let voice = u32::from((first..=LAST).contains(&self.vote));
        let background = |&i: &usize| i != self.vote && (!BURST.contains(&i) || self.post.1 < 0.2);
        assert_eq!(totals.live_channel, Some(active as u32));
        assert_eq!(totals.voice_frames, voice, "{self:?}");
        assert_eq!(
            totals.background_frames,
            (first..=LAST).filter(background).count() as u32
        );
        for pair in [
            &totals.energy,
            &totals.voice_energy,
            &totals.background_energy,
        ] {
            assert_eq!(pair.len(), 2);
        }
        assert_eq!(totals.clipped_samples, [0; 2]);
        assert_eq!(totals.zero_frames, [0; 2]);
        for channel in 0..=1 {
            let energy = |i: usize| {
                let level = if channel == active {
                    self.level(i)
                } else {
                    -(i as i16)
                };
                u64::from(level.unsigned_abs()).pow(2) * FRAME_SAMPLES as u64
            };
            assert_eq!(
                totals.energy[channel],
                (first..=LAST).map(energy).sum::<u64>()
            );
            assert_eq!(
                totals.voice_energy[channel],
                u64::from(voice) * energy(self.vote)
            );
            assert_eq!(
                totals.background_energy[channel],
                (first..=LAST).filter(background).map(energy).sum::<u64>()
            );
        }
    }
}

// Each engine checks its own sample clock, even on rejected recordings
// where no published clip will be available for a PCM comparison.
struct Frames {
    scene: Scene,
    frame: Arc<AtomicUsize>,
}

impl Frames {
    fn new(scene: Scene) -> Self {
        Self {
            scene,
            frame: Arc::default(),
        }
    }

    fn advance(&mut self, samples: &[f32]) -> usize {
        let i = self.frame.fetch_add(1, Ordering::Relaxed) + 1;
        let expected = f32::from(self.scene.level(i)) / 32768.;
        assert_eq!(samples.len(), FRAME_SAMPLES);
        assert!(samples.iter().all(|&s| s == expected), "frame {i}");
        i
    }
}

impl VadEngine for Frames {
    fn reset(&mut self) {
        self.frame.store(0, Ordering::Relaxed);
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let i = self.advance(samples);
        Ok(if i == self.scene.vote {
            0.50
        } else if BURST.contains(&i) {
            self.scene.post.1
        } else {
            0.
        })
    }
}

struct Crossings {
    input: Frames,
    processed: mpsc::UnboundedSender<(usize, oneshot::Sender<()>)>,
}

impl WakeEngine for Crossings {
    fn reset(&mut self) {
        self.input.reset();
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let i = self.input.advance(samples);
        // A synchronous detector runs on the room's blocking worker. Fence
        // frame i before its score reaches the endpoint, including W itself.
        let (resume, wait) = oneshot::channel();
        self.processed
            .send((i, resume))
            .map_err(|_| AudioError::Unavailable)?;
        wait.blocking_recv().map_err(|_| AudioError::Unavailable)?;
        Ok(if Some(i) == self.input.scene.prior {
            0.40
        } else if i == W && self.input.scene.wake {
            0.90
        } else {
            0.
        })
    }
}

async fn replay(active: usize, scene: Scene, start: Option<usize>, rejections: &[usize]) {
    // All scenes have a single voice vote, outside the subsequent burst.
    assert!((0.0..0.5).contains(&scene.post.1));
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, blocks) = mpsc::channel(1);
    let (processed, mut seen) = mpsc::unbounded_channel();
    let vad = Frames::new(scene);
    let vad_frame = Arc::clone(&vad.frame);
    let wake = Crossings {
        input: Frames::new(scene),
        processed,
    };
    let mut config = room("escritorio");
    config.mic_channel = active as u8;
    let worker = tokio::spawn(
        RoomPipeline::new(&config, StereoSource { active, blocks }, vad, wake, 0.4)
            .with_quiet_context()
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(DisabledShadow)),
                shutdown,
            ),
    );
    let status = || async {
        service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .microphones
            .remove(0)
    };
    let published = u64::from(start.is_some());
    let rejected = rejections.len() as u64;
    let mut i = 0;
    let end_fence = loop {
        i += 1;
        tx.send(([scene.level(i), -(i as i16)], 1)).await.unwrap();
        let (step, resume) = seen.recv().await.unwrap();
        assert_eq!(step, i);
        if i == END {
            // In this gapless run infer_frame completes VAD before the wake
            // fence. Check its position since the opening reset, including
            // the quiet suffix where a mid-stream reset could go unnoticed.
            assert_eq!(vad_frame.load(Ordering::Relaxed), step);
            break resume;
        }
        // Capture i is visible, but only decisions through i-1 are complete.
        // In particular observe both sides of each NoSpeech and selection.
        let mic = status().await;
        assert_eq!(mic.frames_captured, i as u64);
        assert_eq!(mic.last_rms, f32::from(scene.level(i)) / 32768.);
        let counters = mic.wake.unwrap();
        let detected = if i <= W {
            u64::from(scene.prior.is_some_and(|p| p < i))
        } else {
            rejected + published
        };
        assert_eq!(counters.guard_normal_frames, (i - 1) as u64);
        assert_eq!(
            counters.guard_normal_voice_frames,
            u64::from(scene.vote < i)
        );
        assert_eq!(
            (counters.detected, counters.no_speech, counters.selected),
            (
                detected,
                rejections.iter().filter(|&&frame| frame < i).count() as u64,
                u64::from(i > LAST) * published,
            ),
            "{scene:?} before frame {i}"
        );
        resume.send(()).unwrap();
    };

    if let Some(first) = start {
        let clip = plain.next().await.unwrap().unwrap();
        let mut rich = review.next().await.unwrap().unwrap();
        let totals = rich.channels.take().unwrap();
        assert!(clip.channels.is_none() && clip == rich);
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert_eq!((clip.sample_rate, clip.wake_score), (16_000, 0.9));
        assert_eq!(clip.capture_epoch, 0);
        // The single vote lost at the NoSpeech boundary cannot establish
        // a cut by itself. This does not prove an intact word.
        assert!(!clip.leading_speech_cut, "{scene:?}");
        assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
        let length = LAST - first + 1;
        assert_eq!(clip.pcm_f32le.len(), length * FRAME_SAMPLES * 4);
        assert!(
            clip.pcm_f32le
                .iter()
                .copied()
                .eq(
                    (first..=LAST).flat_map(|i| (f32::from(scene.level(i)) / 32768.)
                        .to_le_bytes()
                        .repeat(FRAME_SAMPLES))
                )
        );
        scene.check_totals(&totals, active, first);
    }

    // Keep END blocked even while draining the two independent subscriptions.
    let mic = status().await;
    assert_eq!(mic.last_rms, f32::from(scene.level(END)) / 32768.);
    let w = mic.wake.unwrap();
    assert_eq!((mic.frames_captured, mic.recoveries), (END as u64, 0));
    // The heartbeat publishes the previous inference. The single >=.50
    // vote was observed even if its original recording failed.
    assert_eq!(w.guard_normal_frames, END as u64 - 1);
    assert_eq!(w.guard_normal_voice_frames, 1);
    assert_eq!(
        (w.detected, w.no_speech),
        (rejected + published, rejected),
        "{scene:?}"
    );
    assert_eq!((w.selected, w.published), (published, published));
    assert_eq!(w.incomplete + w.dropped + w.recovered + w.yielded, 0);
    assert_eq!(w.guard_blocked_frames + w.playback_blocked_frames, 0);
    // Check both streams in the live epoch as well as after shutdown.
    assert!(plain.next().now_or_never().is_none());
    assert!(review.next().now_or_never().is_none());
    end_fence.send(()).unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(plain.next().now_or_never().is_none());
    assert!(review.next().now_or_never().is_none());
}

#[tokio::test]
async fn last_rejected_frame_is_not_preroll_and_a_busy_crossing_is_not_replayed() {
    tokio::time::timeout(Duration::from_secs(15), async {
        for active in 0..=1 {
            for post in [(512, 0.25), (1024, 0.125)] {
                for vote in [63, W] {
                    // Prior 30, 31, 32 reaches 32 post-trigger frames at
                    // 62, 63, 64. In the last case W is still in capture.
                    for (prior, first, rejections) in [
                        (None, Some(49), &[][..]),
                        (Some(30), Some(63), &[62]),
                        (Some(31), Some(W), &[63]),
                        (Some(32), None, &[64]),
                    ] {
                        let scene = Scene {
                            prior,
                            wake: true,
                            vote,
                            post,
                        };
                        replay(active, scene, first, rejections).await;
                    }
                }
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn neither_an_untriggered_burst_nor_insufficient_evidence_produces_a_command() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in 0..=1 {
            for vote in [63, W] {
                for post in [(512, 0.25), (1024, 0.125)] {
                    let untriggered = |prior| Scene {
                        prior,
                        wake: false,
                        vote,
                        post,
                    };
                    replay(active, untriggered(Some(31)), None, &[63]).await;
                    replay(active, untriggered(None), None, &[]).await;
                }
                let weak = |prior| Scene {
                    prior,
                    wake: true,
                    vote,
                    post: (512, 0.125),
                };
                replay(active, weak(Some(31)), None, &[63, 96]).await;
                replay(active, weak(None), None, &[96]).await;
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn second_endpoint_straddles_both_post_trigger_evidence_thresholds() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in 0..=1 {
            // The vote at W is in the clip but precedes the endpoint's
            // post-trigger observations. Hold one factor fixed in each pair.
            for vote in [63, W] {
                let scene = |post| Scene {
                    prior: Some(31),
                    wake: true,
                    vote,
                    post,
                };
                let below = scene((512, 0.20_f32.next_down()));
                replay(active, below, None, &[63, 96]).await;
                replay(active, scene((512, 0.20)), Some(W), &[63]).await;

                // 819 and 820 straddle .025 RMS in S16 at the same low VAD.
                replay(active, scene((819, 0.125)), None, &[63, 96]).await;
                replay(active, scene((820, 0.125)), Some(W), &[63]).await;

                // Same published PCM on both sides of the background boundary.
                for vad in [0.20_f32.next_down(), 0.20] {
                    replay(active, scene((820, vad)), Some(W), &[63]).await;
                }
            }
        }
    })
    .await
    .unwrap();
}
