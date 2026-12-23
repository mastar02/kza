//! Paired synthetic XVF reads. Neither channel is opened on the host.

use super::*;

#[path = "channels/cut_follow_window.rs"]
mod cut_follow_window;
#[path = "channels/grant_prefix.rs"]
mod grant_prefix;
#[path = "channels/no_speech_edge.rs"]
mod no_speech_edge;
#[path = "channels/quiet_context.rs"]
mod quiet_context;
#[path = "channels/voice_threshold.rs"]
mod voice_threshold;

struct StereoSource {
    active: usize,
    blocks: mpsc::Receiver<([i16; 2], usize)>,
}

impl CaptureSource for StereoSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some((mut pair, frames)) = self.blocks.recv().await {
            if frames == 0 {
                // Simulate losing and reopening the same device.
                return Err(AudioError::Unavailable);
            }
            if self.active == 1 {
                pair.swap(0, 1);
            }
            let raw = pair.repeat(FRAME_SAMPLES);
            let mono: Vec<_> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| f32::from(p[self.active]) / 32768.)
                .collect();
            for i in 0..frames {
                // The XVF may deliver less than a frame at a time.
                let step = if i.is_multiple_of(2) { 319 } else { 641 };
                for (part, stereo) in mono.chunks(step).zip(raw.chunks(step * 2)) {
                    let before = producer.comparison_generation();
                    loop {
                        match producer.try_push_stereo(part, stereo, self.active, before) {
                            Ok(()) => break,
                            Err(PushError::Closed) => return Ok(()),
                            Err(PushError::Full) => tokio::task::yield_now().await,
                        }
                    }
                }
            }
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

async fn subscribe(
    service: &AudioService<Ma1260, Simulation>,
    include_ambient: bool,
) -> <AudioService<Ma1260, Simulation> as AudioRpc>::SubscribeUtterancesStream {
    service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest { include_ambient }))
        .await
        .unwrap()
        .into_inner()
}

#[tokio::test]
async fn paired_totals_match_emitted_mono_including_prefix_but_excluding_trimmed_silence() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in 0..=1 {
            let (_, service) = services();
            let mut ambient = subscribe(&service, true).await;
            let (stop, shutdown) = watch::channel(false);
            let (tx, blocks) = mpsc::channel(4);
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    StereoSource { active, blocks },
                    Detector,
                    Simulation,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown,
                ),
            );
            for block in [
                ([32, 64], 3),
                ([32, 0], 3),
                ([4096, i16::MIN], 12),
                ([0, i16::MAX], 8),
            ] {
                tx.send(block).await.unwrap();
            }
            let u = ambient.next().await.unwrap().unwrap();
            assert_eq!(u.kind(), UtteranceKind::Ambient);
            assert!(u.audio_start_bound_unix_ms > 0);
            let expected: Vec<_> = [(32., 6), (4096., 12)]
                .into_iter()
                .flat_map(|(level, n)| (level / 32768_f32).to_le_bytes().repeat(n * FRAME_SAMPLES))
                .collect();
            assert_eq!(u.pcm_f32le.len(), expected.len());
            assert!(u.pcm_f32le == expected);
            let Some(channels) = u.channels else {
                panic!("missing paired totals")
            };
            assert_eq!(channels.live_channel, Some(active as u32));
            assert_eq!((channels.voice_frames, channels.background_frames), (12, 6));
            let other = 1 - active;
            let n = FRAME_SAMPLES as u64;
            assert_eq!(channels.clipped_samples[active], 0);
            assert_eq!(channels.clipped_samples[other], (n * 12) as u32);
            assert_eq!(channels.zero_frames[active], 0);
            assert_eq!(channels.zero_frames[other], 3);
            assert_eq!(channels.voice_energy[active], n * 12 * 4096 * 4096);
            assert_eq!(channels.voice_energy[other], n * 12 * 32768 * 32768);
            assert_eq!(channels.background_energy[active], n * 6 * 32 * 32);
            assert_eq!(channels.background_energy[other], n * 3 * 64 * 64);
            for i in 0..2 {
                assert_eq!(
                    channels.energy[i],
                    channels.voice_energy[i] + channels.background_energy[i]
                );
            }
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn stereo_command_preserves_pcm_but_requires_stable_ambient_demand_for_totals() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for (begin, switch, late) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let (_, service) = services();
            let mut commands = subscribe(&service, false).await;
            let mut review = if begin {
                Some(subscribe(&service, true).await)
            } else {
                None
            };
            let (stop, shutdown) = watch::channel(false);
            let (tx, blocks) = mpsc::channel(5);
            let entered = Arc::new(Notify::new());
            let (release, wait) = std::sync::mpsc::channel();
            let shadow = BlockingShadow {
                entered: entered.clone(),
                release: wait,
            };
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    StereoSource { active: 0, blocks },
                    Detector,
                    Detector,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(shadow)),
                    shutdown,
                ),
            );
            tx.send(([24576, i16::MAX], 1)).await.unwrap();
            tx.send(([4096, i16::MIN], 2)).await.unwrap();
            wait_for_frames(&service, 3).await;
            if switch {
                drop(review.take());
                review = Some(subscribe(&service, true).await);
            }
            tx.send(([4096, 0], 2)).await.unwrap();
            tx.send(([0, 0], 12)).await.unwrap();
            entered.notified().await;
            if late {
                // Demand changed while the complete command was in STT.
                drop(review.take());
                review = Some(subscribe(&service, true).await);
            }
            release.send(()).unwrap();
            let plain = commands.next().await.unwrap().unwrap();
            assert_eq!(plain.kind(), UtteranceKind::Command);
            assert!(plain.channels.is_none());
            assert_eq!(&plain.pcm_f32le[..4], &0.75_f32.to_le_bytes());
            if let Some(mut stream) = review {
                let rich = stream.next().await.unwrap().unwrap();
                assert_eq!(rich.utterance_id, plain.utterance_id);
                assert!(rich.pcm_f32le == plain.pcm_f32le);
                assert_eq!(rich.channels.is_some(), !switch && !late);
                if let Some(stats) = rich.channels {
                    assert_eq!(stats.clipped_samples, [0, 3 * FRAME_SAMPLES as u32]);
                    assert_eq!(stats.voice_frames, 5);
                    assert_eq!(
                        (stats.voice_frames + stats.background_frames) as usize * FRAME_SAMPLES * 4,
                        plain.pcm_f32le.len()
                    );
                }
            }
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_review_restart_mid_command_or_follow_up_drops_only_the_totals() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for follow_up in [true, false] {
            let (_, service) = services();
            let mut review = subscribe(&service, true).await;
            let (stop, shutdown) = watch::channel(false);
            let (tx, blocks) = mpsc::channel(4);
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("hall"),
                    StereoSource { active: 1, blocks },
                    Detector,
                    Detector,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            tx.send(([24576, 0], 1)).await.unwrap();
            let (parent, prior) = if follow_up {
                tx.send(([4096, 0], 4)).await.unwrap();
                tx.send(([0, 0], 12)).await.unwrap();
                let command = review.next().await.unwrap().unwrap();
                assert_eq!(command.kind(), UtteranceKind::Command);
                assert!(command.channels.is_some());
                (command.utterance_id, 17)
            } else {
                (String::new(), 1)
            };
            tx.send(([4096, i16::MAX], 18)).await.unwrap();
            wait_for_frames(&service, prior + 18).await;
            drop(review);
            let mut fresh = subscribe(&service, true).await;
            tx.send(([2048, 0], 18)).await.unwrap();
            tx.send(([0, 0], 12)).await.unwrap();
            let clip = fresh.next().await.unwrap().unwrap();
            assert_eq!(
                clip.kind(),
                if follow_up {
                    UtteranceKind::FollowUp
                } else {
                    UtteranceKind::Command
                }
            );
            assert_eq!(clip.follow_up_of, parent);
            assert!(clip.channels.is_none());
            for value in [0.125_f32, 0.0625] {
                let count = clip
                    .pcm_f32le
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|word| **word == value.to_le_bytes())
                    .count();
                assert_eq!(count, 18 * FRAME_SAMPLES);
            }
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn stereo_mute_or_reopen_cannot_transfer_totals_into_the_next_segment() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for mute in [true, false] {
            let (control, service) = services();
            let mut ambient = subscribe(&service, true).await;
            let (stop, shutdown) = watch::channel(false);
            let (tx, blocks) = mpsc::channel(4);
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    StereoSource { active: 0, blocks },
                    Detector,
                    Simulation,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown.clone(),
                ),
            );
            let coordinator = tokio::spawn(run_capture_control(control.clone(), shutdown));
            tx.send(([4096, i16::MIN], 8)).await.unwrap();
            wait_for_frames(&service, 8).await;
            if mute {
                control.lock().unwrap().set_muted(true, 0).unwrap();
                while !control.lock().unwrap().status().total_mute_confirmed {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                control.lock().unwrap().set_muted(false, 1).unwrap();
            } else {
                tx.send(([0, 0], 0)).await.unwrap();
            }
            tx.send(([4096, 0], 12)).await.unwrap();
            tx.send(([0, i16::MAX], 8)).await.unwrap();
            let fresh = ambient.next().await.unwrap().unwrap();
            assert_eq!(fresh.kind(), UtteranceKind::Ambient);
            assert_eq!(fresh.pcm_f32le.len(), 12 * 4 * FRAME_SAMPLES);
            let stats = fresh.channels.unwrap();
            assert_eq!(stats.zero_frames, [0, 12]);
            assert_eq!(stats.clipped_samples, [0, 0]);
            assert_eq!(stats.energy[1], 0);
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
            coordinator.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}
