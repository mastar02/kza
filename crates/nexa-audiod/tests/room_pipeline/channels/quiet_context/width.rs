//! LP146. Characterize a synthetic loss at the left edge of a primary.
//! A published command is not evidence of recognition, admission or action.
use super::*;
use nexa_proto::v1::{CommandTailState, WaitForCommandTailRequest};

#[tokio::test]
async fn one_voiced_frame_before_the_boundary_can_be_lost_without_a_cut() {
    tokio::time::timeout(Duration::from_secs(8), async {
        // The parent checks both streams, the shadow, exact samples through
        // the quiet endpoint, paired totals, ordered nonzero clocks and no cut.
        // W-16 is now above the VAD threshold. The 180/32768 marker at W-17
        // in Isolated touches that voice here, unlike the detached control.
        for active in [0, 1] {
            for (case, onset) in [(Case::Quiet, 16usize), (Case::Isolated, 17)] {
                let mut lost_ms = Vec::new();
                for frames in 47..=51 {
                    let body = frames - (15 + 1 + 8);
                    let prefix = kept(active, case, BASE - 1, body).await;
                    let samples = (frames + prefix - 15) * FRAME_SAMPLES;
                    assert_eq!(samples <= 64_000, frames <= 50);
                    assert_eq!(prefix, if (48..=50).contains(&frames) { 15 } else { 18 });
                    lost_ms.push(onset.saturating_sub(prefix) * 80);
                }
                let loss = (onset - 15) * 80;
                assert_eq!(lost_ms, [0, loss, loss, loss, 0]);
            }
        }
    })
    .await
    .unwrap();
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

async fn trace(frames: usize, prior: usize, notch: bool) -> (Vec<u8>, ChannelComparison, bool) {
    let end = BASE + frames;
    let pairs: Vec<[i16; 2]> = (0..end)
        .map(|i| {
            let live = match i {
                W0 => 24576,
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
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            StereoSource { active: 0, blocks },
            Notch(notch),
            Detector,
            0.4,
        )
        .with_quiet_context()
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(Tap(tap))),
            shutdown,
        ),
    );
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
    for side in [0, 1] {
        let energy: u64 = pairs[start..]
            .iter()
            .map(|p| i64::from(p[side]).pow(2) as u64)
            .sum();
        assert_eq!(stats.energy[side], energy * FRAME_SAMPLES as u64);
    }
    (clip.pcm_f32le, stats, clip.leading_speech_cut)
}

#[tokio::test]
async fn two_earlier_voiced_frames_can_leave_no_trace_after_a_one_frame_vad_dip() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for frames in 47..=51 {
            // With uninterrupted VAD, W-17 goes through the existing primary
            // extension, independent of the optional three-frame budget.
            let (full, _, cut) = trace(frames, 2, false).await;
            assert!(!cut);
            assert_eq!(full.len(), (frames + 6) * FRAME_SAMPLES * 4);

            let (plain, totals, cut) = trace(frames, 0, true).await;
            assert!(!cut);
            assert_eq!(plain.len(), frames * FRAME_SAMPLES * 4);
            let (lost, paired, cut) = trace(frames, 2, true).await;
            assert!(!cut && lost == plain && paired == totals);
            assert!(full.ends_with(&lost));

            // A third omitted voiced frame does trip the existing veto,
            // although the PCM and paired totals are still identical.
            let (blocked, paired, cut) = trace(frames, 3, true).await;
            assert!(cut && blocked == plain && paired == totals);
        }
    })
    .await
    .unwrap();
}
