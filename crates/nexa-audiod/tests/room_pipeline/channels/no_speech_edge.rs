//! CM1012. A NoSpeech endpoint owns its last frame. Compare the room-wide
//! VAD count with the exact, possibly shorter interval of the next command.
//! All indices are one-based and inclusive. No ASR or real input.

use super::*;
use futures_util::FutureExt;
use nexa_audiod::traits::DisabledShadow;
use tokio::sync::oneshot;

const W: usize = 64;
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
            65..=72 => self.post.0,
            _ => 32,
        }
    }
}

impl VadEngine for Scene {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let level = (samples[0] * 32768.) as i16;
        Ok(if level == self.level(self.vote) {
            0.50
        } else if level == self.post.0 {
            self.post.1
        } else {
            0.
        })
    }
}

struct Crossings {
    scene: Scene,
    frame: usize,
    processed: mpsc::UnboundedSender<(usize, oneshot::Sender<()>)>,
}

impl WakeEngine for Crossings {
    fn reset(&mut self) {
        self.frame = 0;
    }

    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.frame += 1;
        // A synchronous detector runs on the room's blocking worker. Fence
        // frame i before its score reaches the endpoint, including W itself.
        let (resume, wait) = oneshot::channel();
        self.processed
            .send((self.frame, resume))
            .map_err(|_| AudioError::Unavailable)?;
        wait.blocking_recv().map_err(|_| AudioError::Unavailable)?;
        Ok(if Some(self.frame) == self.scene.prior {
            0.40
        } else if self.frame == W && self.scene.wake {
            0.90
        } else {
            0.
        })
    }
}

async fn replay(active: usize, scene: Scene, start: Option<usize>, rejected: u64) {
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, blocks) = mpsc::channel(1);
    let (processed, mut seen) = mpsc::unbounded_channel();
    let wake = Crossings {
        scene,
        frame: 0,
        processed,
    };
    let mut config = room("escritorio");
    config.mic_channel = active as u8;
    let worker = tokio::spawn(
        RoomPipeline::new(&config, StereoSource { active, blocks }, scene, wake, 0.4)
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
    for i in 1..=END {
        tx.send(([scene.level(i), -(i as i16)], 1)).await.unwrap();
        let (step, resume) = seen.recv().await.unwrap();
        assert_eq!(step, i);
        if (62..=65).contains(&i) {
            // This heartbeat includes exactly the decisions through i-1.
            let counters = status().await.wake.unwrap();
            assert_eq!(counters.guard_normal_frames, (i - 1) as u64);
            assert_eq!(
                counters.guard_normal_voice_frames,
                u64::from(scene.vote < i)
            );
            assert_eq!(
                counters.no_speech,
                u64::from(scene.prior.is_some_and(|p| p + 32 < i)),
                "{scene:?} frame {i}"
            );
        }
        resume.send(()).unwrap();
    }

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
        let voice = u32::from(scene.vote >= first);
        let middle = if scene.post.1 == 0.25 { 8 } else { 0 };
        assert_eq!(totals.live_channel, Some(active as u32));
        assert_eq!(totals.voice_frames, voice, "{scene:?}");
        assert_eq!(totals.background_frames, length as u32 - middle - voice);
        let squared = |x: usize| (x * x * FRAME_SAMPLES) as u64;
        assert_eq!(
            totals.energy[1 - active],
            (first..=LAST).map(squared).sum::<u64>()
        );
        assert_eq!(
            totals.voice_energy[1 - active],
            u64::from(voice) * squared(scene.vote)
        );
    }

    let mic = status().await;
    let w = mic.wake.unwrap();
    assert_eq!((mic.frames_captured, mic.recoveries), (END as u64, 0));
    // The heartbeat publishes the previous inference. The single >=.50
    // vote was observed even if its original recording failed.
    assert_eq!(w.guard_normal_frames, END as u64 - 1);
    assert_eq!(w.guard_normal_voice_frames, 1);
    let published = u64::from(start.is_some());
    assert_eq!(
        (w.detected, w.no_speech),
        (rejected + published, rejected),
        "{scene:?}"
    );
    assert_eq!((w.selected, w.published), (published, published));
    assert_eq!(w.incomplete + w.dropped + w.recovered + w.yielded, 0);
    assert_eq!(w.guard_blocked_frames + w.playback_blocked_frames, 0);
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
                    for (prior, first) in [
                        (None, Some(49)),
                        (Some(30), Some(63)),
                        (Some(31), Some(W)),
                        (Some(32), None),
                    ] {
                        let scene = Scene {
                            prior,
                            wake: true,
                            vote,
                            post,
                        };
                        replay(active, scene, first, u64::from(prior.is_some())).await;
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
            let scene = Scene {
                prior: Some(31),
                wake: false,
                vote: 63,
                post: (512, 0.25),
            };
            replay(active, scene, None, 1).await;
            replay(
                active,
                Scene {
                    prior: None,
                    ..scene
                },
                None,
                0,
            )
            .await;
            // With the vote outside the second clip, halve the level of
            // the 0.125 case. Both endpoints should now reject.
            replay(
                active,
                Scene {
                    wake: true,
                    post: (512, 0.125),
                    ..scene
                },
                None,
                2,
            )
            .await;
        }
    })
    .await
    .unwrap();
}
