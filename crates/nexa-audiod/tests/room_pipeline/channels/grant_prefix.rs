//! HF27. The primary detector sees every sample of a continuous mono stream.
//! Replacing an ambient reader must not decide where that stream is cropped.
//! No pressure, speech recognizer, device, Brain admission or physical action.

use super::*;
use nexa_audiod::traits::DisabledShadow;
use nexa_proto::v1::{AudioUtterance, CommandTailState, WaitForCommandTailRequest};

const W0: usize = 24;
const END: usize = W0 + 1 + 13; // three voiced frames + ten quiet after W0
const PERIOD: usize = 320;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    Stable,
    Overlap,
    Between,
    Inside,
    Lost,
    Reopen,
}

// Hand the real writer to the test. An explicit fault ends the source session.
struct Source(
    mpsc::UnboundedSender<CaptureProducer>,
    mpsc::UnboundedReceiver<()>,
);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        self.0.send(producer).unwrap();
        self.1.recv().await;
        Err(AudioError::Unavailable)
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

// Acknowledge the exact blocks observed by the detector, including resets.
// Wait for this signal instead of guessing which reads finished by a deadline.
struct Wake(mpsc::UnboundedSender<Option<i16>>);

impl WakeEngine for Wake {
    fn reset(&mut self) {
        self.0.send(None).unwrap();
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let value = samples[0];
        assert_eq!(samples.len(), FRAME_SAMPLES);
        assert!(samples.iter().all(|&x| x == value));
        self.0.send(Some((value * 32768.) as i16)).unwrap();
        Detector.wake_score(samples)
    }
}

// The first two strong frames can precede the VAD decision. The 15-frame
// suffix is identical for both shapes. Only W0 crosses the wake threshold.
fn sample(i: usize, first_vad: usize) -> i16 {
    match i {
        W0 => 24576,
        _ if (first_vad..=W0 + 3).contains(&i) => 4096,
        7 | 8 => 256,
        _ => 32,
    }
}

fn push(writer: &mut CaptureProducer, level: i16, n: usize) {
    writer
        .try_push_stereo(
            &vec![f32::from(level) / 32768.; n],
            &[level, 64].repeat(n),
            0,
            writer.comparison_generation(),
        )
        .unwrap();
}

async fn run(change: Change, at: usize, first_vad: usize) -> AudioUtterance {
    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (writers, mut sessions) = mpsc::unbounded_channel();
    let (fail, lost) = mpsc::unbounded_channel();
    let (progress, mut seen) = mpsc::unbounded_channel();
    let (stop, shutdown) = watch::channel(false);
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            Source(writers, lost),
            Detector,
            Wake(progress),
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    let mut writer = sessions.recv().await.unwrap();
    assert_eq!(seen.recv().await, Some(None));
    let start = writer.comparison_generation().unwrap();
    for i in 0..END {
        let level = sample(i, first_vad);
        if i == at {
            // After the preceding block's inference, exactly one period is
            // already in the ring or in the consumer's partially filled frame.
            let n = if change == Change::Between { 0 } else { PERIOD };
            if n > 0 {
                push(&mut writer, level, n);
            }
            match change {
                Change::Stable => (),
                Change::Overlap => {
                    let next = subscribe(&service, true).await;
                    drop(review);
                    review = next;
                }
                Change::Inside | Change::Between => {
                    drop(review);
                    review = subscribe(&service, true).await;
                    while writer.comparison_generation().is_none_or(|g| g == start) {
                        tokio::task::yield_now().await;
                    }
                }
                Change::Lost => writer.mark_discontinuity(),
                Change::Reopen => {
                    fail.send(()).unwrap();
                    writer = sessions.recv().await.unwrap();
                    assert_eq!(seen.recv().await, Some(None));
                    continue;
                }
            }
            push(&mut writer, level, FRAME_SAMPLES - n);
            if change == Change::Lost {
                assert_eq!(seen.recv().await, Some(None));
                continue;
            }
        } else {
            push(&mut writer, level, FRAME_SAMPLES);
        }
        assert_eq!(seen.recv().await, Some(Some(level)));
    }
    let changed = matches!(change, Change::Inside | Change::Between);
    assert_eq!(writer.comparison_generation().unwrap() != start, changed);
    let u = commands.next().await.unwrap().unwrap();
    let rich = review.next().await.unwrap().unwrap();
    // Exercise the real tail check, rather than infer its verdict from
    // silence or the lack of a second publication. No synthetic permit.
    for _ in 0..24 {
        push(&mut writer, 32, FRAME_SAMPLES);
        assert_eq!(seen.recv().await, Some(Some(32)));
    }
    let tail = service
        .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
            room_id: u.room_id.clone(),
            utterance_id: u.utterance_id.clone(),
            capture_epoch: u.capture_epoch,
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(tail.state(), CommandTailState::Quiet);
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let wake = status.microphones[0].wake.as_ref().unwrap();
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (1, 1, 1, 0)
    );
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(rich.utterance_id, u.utterance_id);
    assert!(rich.pcm_f32le == u.pcm_f32le);
    assert!(u.channels.is_none());
    assert_eq!(u.kind(), UtteranceKind::Command);
    assert_eq!(u.capture_epoch, 0);
    assert_eq!(u.wake_score, 0.9);
    assert_eq!(u.room_id, "escritorio");
    assert_eq!(u.sample_rate, 16_000);
    assert!(u.uncontested_wake && !u.ambiguous_source);
    assert!(u.follow_up_of.is_empty() && u.parakeet_shadow_text.is_empty());
    assert_eq!(u.pcm_f32le.len() % (4 * FRAME_SAMPLES), 0);
    let first = END - u.pcm_f32le.len() / (4 * FRAME_SAMPLES);
    let ranked = (9.max(first)..END)
        .flat_map(|i| std::iter::repeat_n(f32::from(sample(i, first_vad)) / 32768., FRAME_SAMPLES))
        .collect::<Vec<_>>();
    assert_eq!(u.rms, nexa_audiod::dsp::frame_rms(&ranked));
    assert!(u.pcm_f32le.iter().copied().eq((first..END).flat_map(|i| {
        (f32::from(sample(i, first_vad)) / 32768.)
            .to_le_bytes()
            .repeat(FRAME_SAMPLES)
    })));
    if changed && first <= at {
        assert!(rich.channels.is_none());
        if change == Change::Inside {
            assert_eq!(u.audio_start_bound_unix_ms, 0);
        }
    } else if !changed {
        assert!(rich.channels.is_some());
    }
    println!(
        "HF27 {change:?} at={at} vad={first_vad} first={first} kept={} cut={} paired={} bound={}",
        W0 - first,
        u.leading_speech_cut,
        rich.channels.is_some(),
        u.audio_start_bound_unix_ms != 0
    );
    u
}

#[tokio::test]
async fn identical_onset_with_stable_overlapping_or_between_frame_listeners() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for (vad, start) in [(9, 3), (4, 0)] {
            for change in [Change::Stable, Change::Overlap, Change::Between] {
                let u = run(change, 7, vad).await;
                assert_eq!(u.pcm_f32le.len(), (END - start) * 4 * FRAME_SAMPLES);
                assert!(!u.leading_speech_cut);
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_mixed_frame_outside_the_needed_prefix_does_not_shorten_it() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let u = run(Change::Inside, 2, 9).await;
        assert_eq!(u.pcm_f32le.len(), (END - 3) * 4 * FRAME_SAMPLES);
        assert!(!u.leading_speech_cut);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_real_gap_or_source_reopen_never_restores_the_old_prefix() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for change in [Change::Lost, Change::Reopen] {
            // The last 320 samples before the break belong to frame 11.
            // The next frame is 12. Even the 15-frame suffix must shrink.
            let u = run(change, 11, 4).await;
            assert_eq!(u.pcm_f32le.len(), (END - 12) * 4 * FRAME_SAMPLES);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_partial_read_during_renewal_keeps_the_primary_bridge_and_no_private_totals() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let clean = run(Change::Stable, 7, 9).await;
        // One missed stamp at the bridge or eight frames *inside* the
        // normal suffix. Collect both before asserting coverage.
        let bridge = run(Change::Inside, 7, 9).await;
        let later = run(Change::Inside, 17, 9).await;
        for other in [bridge, later] {
            assert_eq!(clean.pcm_f32le.len(), other.pcm_f32le.len());
            assert!(clean.pcm_f32le == other.pcm_f32le);
            assert!(!other.leading_speech_cut);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn the_same_voiced_onset_does_not_become_a_clipped_clause_on_renewal() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let clean = run(Change::Stable, 7, 4).await;
        let other = run(Change::Inside, 7, 4).await;
        assert_eq!(clean.leading_speech_cut, other.leading_speech_cut);
        assert!(clean.pcm_f32le == other.pcm_f32le);
    })
    .await
    .unwrap();
}
