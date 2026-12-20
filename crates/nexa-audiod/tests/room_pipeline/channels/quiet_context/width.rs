//! LP147. Keep the LP146 onset or flag a corroborated loss on both streams.
//! A published command is not evidence of recognition, admission or action.
use super::*;
use nexa_proto::v1::{CommandTailState, WaitForCommandTailRequest};

#[tokio::test]
async fn one_voiced_frame_before_the_boundary_is_recovered_or_marked() {
    // The parent checks both streams, the shadow, exact samples through
    // the quiet endpoint, paired totals, ordered clocks and the same cut.
    // The 180/32768 marker at W-17 now touches voice at W-16.
    for active in [0, 1] {
        for (case, onset) in [(Case::Quiet, 16usize), (Case::Isolated, 17)] {
            tokio::time::timeout(Duration::from_secs(4), async {
                let mut lost_ms = Vec::new();
                for frames in 47..=51 {
                    let body = frames - (15 + 1 + 8);
                    if case == Case::Quiet {
                        // No opt-in. LP146's original primary still omits W-16.
                        assert_eq!(
                            outcome(active, Case::Original, BASE - 1, body).await,
                            (15, false)
                        );
                    }
                    let (prefix, cut) = outcome(active, case, BASE - 1, body).await;
                    assert_eq!(cut, (48..=50).contains(&frames));
                    let samples = (frames + prefix - 15) * FRAME_SAMPLES;
                    assert_eq!(samples <= 64_000, frames <= 50);
                    assert_eq!(prefix, if (48..=50).contains(&frames) { 15 } else { 18 });
                    lost_ms.push(onset.saturating_sub(prefix) * 80);
                }
                let loss = (onset - 15) * 80;
                assert_eq!(lost_ms, [0, loss, loss, loss, 0]);
            })
            .await
            .unwrap();
        }
    }
}

// Identical samples at W-15. Only its VAD changes, from 1 to 0.20.
struct Notch(bool);

impl VadEngine for Notch {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if self.0 && samples[0] == (4096 + BASE) as f32 / 32768. {
            return Ok(0.20);
        }
        Detector.speech_probability(samples)
    }
}

async fn trace(
    active: usize,
    frames: usize,
    prior: usize,
    notch: bool,
    enabled: bool,
) -> (Vec<u8>, ChannelComparison, bool) {
    let end = BASE + frames;
    let pairs: Vec<[i16; 2]> = (0..end)
        .map(|i| {
            let live = match i {
                W0 => 24576,
                // One prior voiced frame, preceded by an energetic but
                // unvoiced W-17, activates the ordinary energy bridge.
                _ if prior == 1 && i == BASE - 2 => 256,
                _ if (BASE - prior..end - 8).contains(&i) => 4096 + i as i16,
                _ => 32 + i as i16,
            };
            [live, 64 + i as i16]
        })
        .collect();
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, blocks) = mpsc::channel(1);
    let (tap, mut observed) = mpsc::unbounded_channel();
    let pipe = RoomPipeline::new(
        &RoomDefinition {
            mic_channel: active as u8,
            ..room("escritorio")
        },
        StereoSource { active, blocks },
        Notch(notch),
        Detector,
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
    for &pair in &pairs {
        tx.send((pair, 1)).await.unwrap();
    }
    let clip = plain.next().await.unwrap().unwrap();
    let mut rich = review.next().await.unwrap().unwrap();
    let shadow = observed.recv().await.unwrap();
    tx.send(([32, 64], 24)).await.unwrap();
    wait_for_frames(&service, (end + 24) as u64).await;
    let tail = service
        .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
            room_id: clip.room_id.clone(),
            utterance_id: clip.utterance_id.clone(),
            capture_epoch: clip.capture_epoch,
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(tail.state(), CommandTailState::Quiet);
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(plain.next().now_or_never().is_none() && review.next().now_or_never().is_none());
    assert!(observed.try_recv().is_err());
    let stats = rich.channels.take().unwrap();
    assert!(clip.channels.is_none() && rich == clip);
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert!((1..=clip.captured_at_unix_ms).contains(&clip.audio_start_bound_unix_ms));
    let start = end - shadow.len() / FRAME_SAMPLES;
    let expected = pairs[start..]
        .iter()
        .flat_map(|p| std::iter::repeat_n(f32::from(p[0]) / 32768., FRAME_SAMPLES));
    assert!(shadow.into_iter().eq(expected.clone()));
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(expected.flat_map(f32::to_le_bytes))
    );
    let neutral = if notch { (4096 + BASE) as i16 } else { 300 };
    check_totals(&stats, active, &pairs[start..], neutral);
    (clip.pcm_f32le, stats, clip.leading_speech_cut)
}

#[tokio::test]
async fn two_voiced_frames_survive_a_vad_dip_or_keep_the_original_clip_with_a_veto() {
    for active in [0, 1] {
        for frames in 47..=51 {
            // Each comparison has its own pipelines and clocks. Bound one
            // complete set rather than sharing a deadline across 60 runs.
            tokio::time::timeout(Duration::from_secs(4), async {
                // With uninterrupted VAD, W-17 goes through the existing primary
                // extension, independent of the optional three-frame budget.
                let (full, expected, cut) = trace(active, frames, 2, false, true).await;
                let (old, original, marked) = trace(active, frames, 2, false, false).await;
                assert!(!marked && old == full && original == expected);
                assert!(!cut);
                assert_eq!(full.len(), (frames + 6) * FRAME_SAMPLES * 4);

                let (plain, totals, cut) = trace(active, frames, 0, true, true).await;
                assert!(!cut);
                assert_eq!(plain.len(), frames * FRAME_SAMPLES * 4);
                let (lost, paired, cut) = trace(active, frames, 2, true, false).await;
                assert!(!cut && lost == plain && paired == totals);
                assert!(full.ends_with(&lost));

                // Same inputs as the unmarked LP146 loss. The endpoint stays
                // fixed, including all eight quiet frames in the decision.
                let (actual, paired, cut) = trace(active, frames, 2, true, true).await;
                if (48..=50).contains(&frames) {
                    assert!(cut && actual == lost && paired == totals);
                } else {
                    assert!(!cut && actual.ends_with(&lost) && full.ends_with(&actual));
                    assert_eq!(actual.len(), (frames + 3) * FRAME_SAMPLES * 4);
                    assert_ne!(paired, totals);
                }

                // A third omitted voiced frame does trip the existing veto,
                // although the PCM and paired totals are still identical.
                let (blocked, paired, cut) = trace(active, frames, 3, true, true).await;
                assert!(cut && blocked == plain && paired == totals);
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn an_ordinary_energy_bridge_keeps_its_original_prefix_even_at_the_limit() {
    for active in [0, 1] {
        tokio::time::timeout(Duration::from_secs(4), async {
            for frames in 47..=51 {
                let (base, stats, cut) = trace(active, frames, 1, false, false).await;
                let (opted, paired, marked) = trace(active, frames, 1, false, true).await;
                assert!(!cut && !marked && opted == base && paired == stats);
                assert_eq!(base.len(), (frames + 6) * FRAME_SAMPLES * 4);
                assert_eq!(stats.voice_frames as usize, frames + 1 - 8);
            }
        })
        .await
        .unwrap();
    }
}
