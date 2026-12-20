//! LP131. The previous endpoint must not feed the next quiet lead.

use super::*;

struct Batches(mpsc::Receiver<Vec<f32>>);

impl CaptureSource for Batches {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(batch) = self.0.recv().await {
            // One write assigns one arrival to *all* complete frames in it.
            producer
                .push(&batch)
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

fn samples(levels: &[f32]) -> Vec<f32> {
    levels
        .iter()
        .flat_map(|&level| std::iter::repeat_n(level, FRAME_SAMPLES))
        .collect()
}

// Trigger, six voiced frames and exactly eight quiet frames through closure.
// The first tail could pass the quiet-level test if it leaked into the next
// pre-roll. Use different samples in every part of the two commands.
fn command(trigger: f32, body: f32, tail: f32) -> Vec<f32> {
    samples(&[&[trigger][..], &[body; 6], &[tail; 8]].concat())
}

async fn second(wake: impl WakeEngine + 'static, history: usize, follow: bool) -> (usize, u64) {
    let (_, service) = services();
    let mut reader = subscribe(&service, false).await;
    let (tx, rx) = mpsc::channel(1);
    let (capture, mut observed) = mpsc::unbounded_channel();
    let (stop, shutdown) = watch::channel(false);
    let worker = tokio::spawn(
        RoomPipeline::new(&room("escritorio"), Batches(rx), Detector, wake, 0.4)
            .with_quiet_context()
            .with_follow_up_window(if follow {
                Duration::from_secs(30)
            } else {
                Duration::ZERO
            })
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(Tap(capture))),
                shutdown,
            ),
    );

    let first = command(0.875, 0.3125, 32. / 32768.);
    tx.send(first.clone()).await.unwrap();
    let prior = reader.next().await.unwrap().unwrap();
    assert_eq!(prior.kind(), UtteranceKind::Command);
    assert!(!prior.leading_speech_cut && !prior.utterance_id.is_empty());
    assert!(observed.recv().await.unwrap() == first);
    assert!(
        prior
            .pcm_f32le
            .iter()
            .copied()
            .eq(first.into_iter().flat_map(f32::to_le_bytes))
    );

    let mut levels = [0.1875; 24];
    for (i, x) in levels[..9].iter_mut().enumerate() {
        *x = (64 + i) as f32 / 32768.;
    }
    tx.send(samples(&levels[24 - history..])).await.unwrap();
    let body = command(0.75, 0.25, 48. / 32768.);
    tx.send(body.clone()).await.unwrap();
    let clip = reader.next().await.unwrap().unwrap();
    let shadow = observed.recv().await.unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(reader.next().now_or_never().is_none() && observed.try_recv().is_err());
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!(clip.capture_epoch, prior.capture_epoch);
    assert_ne!(clip.utterance_id, prior.utterance_id);
    assert_eq!(
        clip.follow_up_of,
        if follow {
            prior.utterance_id
        } else {
            String::new()
        }
    );
    assert!(clip.uncontested_wake && !clip.ambiguous_source && !clip.leading_speech_cut);
    let kept = (shadow.len() - body.len()) / FRAME_SAMPLES;
    assert!(matches!(kept, 15 | 18) && kept <= history);
    let mut expected = samples(&levels[24 - kept..]);
    expected.extend(body);
    assert!(shadow == expected);
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(expected.into_iter().flat_map(f32::to_le_bytes))
    );
    (kept, clip.audio_start_bound_unix_ms)
}

#[tokio::test]
async fn new_history_must_refill_after_close_and_a_follow_up_stays_ineligible() {
    tokio::time::timeout(Duration::from_secs(5), async {
        // Even with 18..23 fresh frames the extra three would fit, but
        // the full proof would have to borrow quiet from the first tail.
        for n in 16..=24 {
            let (kept, bound) = second(Detector, n, false).await;
            assert_eq!(kept, if n == 24 { 18 } else { 15 }, "new frames: {n}");
            assert_ne!(bound, 0);
        }
        assert_eq!(second(Detector, 24, true).await.0, 15);
    })
    .await
    .unwrap();
}

// The arrival clock is std::time::Instant, not Tokio's virtual time. Stall
// one inference on its blocking worker. The entire second body (including
// W0) was written atomically before this clock starts, so the next frame
// has already been queued for *at least* the observed duration.
struct HoldOne {
    level: f32,
    started: Option<Instant>,
    witness: Option<tokio::sync::oneshot::Sender<Duration>>,
}

impl WakeEngine for HoldOne {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if let Some(start) = self.started.take() {
            self.witness.take().unwrap().send(start.elapsed()).unwrap();
        } else if self.witness.is_some() && samples[0].to_bits() == self.level.to_bits() {
            self.started = Some(Instant::now());
            std::thread::sleep(Duration::from_millis(2_010));
        }
        Detector.wake_score(samples)
    }
}

async fn aged(level: f32) -> usize {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let wake = HoldOne {
        level,
        started: None,
        witness: Some(tx),
    };
    let (kept, bound) = tokio::time::timeout(Duration::from_secs(8), second(wake, 24, false))
        .await
        .unwrap();
    let queued_for = rx.await.unwrap();
    assert!(queued_for > Duration::from_secs(2));
    assert_eq!(bound, 0);
    kept
}

#[tokio::test]
async fn expired_trigger_evidence_keeps_the_ordinary_crop() {
    assert_eq!(aged(0.75).await, 15);
}

#[tokio::test]
async fn expired_body_arrival_cannot_extend_the_ordinary_crop() {
    // Same frames and occupied ring as the W0 control. Hold W+1 instead.
    // W+2 is already more than two seconds old, even without a subscriber
    // transition or a source gap. Retain the command on the base boundary.
    assert_eq!(aged(0.25).await, 15);
}
