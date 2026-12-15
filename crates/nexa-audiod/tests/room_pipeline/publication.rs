//! Synthetic delivery races between an additional wake and the next primary.
use super::*;
use nexa_proto::v1::AudioUtterance;

struct Wake {
    view: SecondView,
    pause: Option<(Arc<Notify>, std::sync::mpsc::Receiver<()>)>,
}

impl WakeEngine for Wake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let primary = self.view.wake_score(samples)?;
        if samples[0] == 0.0005
            && let Some((started, wait)) = self.pause.take()
        {
            started.notify_one();
            wait.recv_timeout(Duration::from_secs(4))
                .map_err(|_| AudioError::Unavailable)?;
        }
        // A false acoustic trigger at a level below VAD and endpoint speech.
        Ok(if samples[0] == 0.0005 { 0.9 } else { primary })
    }

    fn additional_score(&self) -> Option<f32> {
        self.view.additional_score()
    }
}

struct Verifier {
    ready: Arc<Notify>,
    wait: Option<std::sync::mpsc::Receiver<()>>,
}

impl ShadowStt for Verifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.ready.notify_one();
        if let Some(wait) = self.wait.take() {
            wait.recv_timeout(Duration::from_secs(4))
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok("verified".into())
    }
}

#[derive(Clone, Copy, Debug)]
enum Next {
    FalseWake,
    Direct,
    // These frames are captured while the previous verifier is in flight.
    DuringVerification(usize),
    DuringInference,
    Supersede,
}

async fn exercise(gap: usize, next: Next) -> Vec<AudioUtterance> {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let (sender, receiver) = mpsc::channel(128);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let ready = Arc::new(Notify::new());
    let (release, wait) = std::sync::mpsc::channel();
    let inferring = matches!(next, Next::DuringInference);
    let hold = inferring || matches!(next, Next::DuringVerification(_) | Next::Supersede);
    let paused = Arc::new(Notify::new());
    let (resume, inference) = std::sync::mpsc::channel();
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            FrameSource(receiver),
            Detector,
            Wake {
                view: SecondView::default(),
                pause: inferring.then_some((paused.clone(), inference)),
            },
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(Verifier {
                ready: ready.clone(),
                wait: hold.then_some(wait),
            })),
            shutdown,
        ),
    );
    let mut sent = 0;
    for (count, level) in [
        (24, 0.001),
        (10, 0.04),
        (1, 0.3),
        (7, 0.04),
        (1, 0.037),
        (12, 0.04),
        (gap, 0.001),
    ] {
        frames(&sender, count, level).await;
        sent += count;
    }
    ready.notified().await;
    if let Next::DuringVerification(count) = next {
        frames(&sender, count, 0.06).await;
        sent += count;
        wait_for_frames(&service, sent as u64).await;
        release.send(()).unwrap();
    }
    if inferring {
        // Complete the delivery after processing the new frame has
        // started but before the synthetic wake score returns.
        frames(&sender, 1, 0.0005).await;
        paused.notified().await;
        release.send(()).unwrap();
    }
    let mut published = Vec::new();
    if !matches!(next, Next::Supersede) {
        let secondary = stream.next().await.unwrap().unwrap();
        assert_eq!(secondary.kind(), UtteranceKind::MultiRateWake);
        published.push(secondary);
    }
    let false_wake = inferring || matches!(next, Next::FalseWake);
    if inferring {
        resume.send(()).unwrap();
    } else {
        frames(&sender, 1, if false_wake { 0.0005 } else { 0.9 }).await;
    }
    frames(&sender, 6, if false_wake { 0. } else { 0.21 }).await;
    if matches!(next, Next::Supersede) {
        // Keep the ordinary wake open while the verifier completes.
        wait_for_frames(&service, (sent + 7) as u64).await;
        release.send(()).unwrap();
    }
    // Let even the no-speech timeout elapse before checking for extras.
    frames(&sender, 28, 0.).await;
    wait_for_frames(&service, (sent + 35) as u64).await;
    while let Ok(Some(result)) =
        tokio::time::timeout(Duration::from_millis(80), stream.next()).await
    {
        published.push(result.unwrap());
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    published
}

fn levels(utterance: &AudioUtterance) -> Vec<f32> {
    assert_eq!(utterance.kind(), UtteranceKind::Command);
    utterance
        .pcm_f32le
        .as_chunks::<{ FRAME_SAMPLES * 4 }>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(chunk[..4].try_into().unwrap()))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn secondary_speech_cannot_complete_a_later_silent_primary() {
    tokio::time::timeout(Duration::from_secs(20), async {
        let mut counts = Vec::new();
        for gap in [8, 11, 12, 13, 15] {
            counts.push(exercise(gap, Next::FalseWake).await.len());
        }
        assert_eq!(counts, [1; 5]);
    })
    .await
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn a_new_primary_keeps_only_samples_after_the_delivered_endpoint() {
    tokio::time::timeout(Duration::from_secs(20), async {
        for gap in [8, 11, 12, 13, 15] {
            let published = exercise(gap, Next::Direct).await;
            assert_eq!(published.len(), 2);
            let pcm = levels(&published[1]);
            assert_eq!(&pcm[..gap - 8], vec![0.001; gap - 8]);
            assert_eq!(pcm[gap - 8], 0.9, "gap={gap} frames");
            assert!(!published[1].leading_speech_cut);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn an_acknowledgement_keeps_new_audio_and_its_clipped_speech_guard() {
    tokio::time::timeout(Duration::from_secs(9), async {
        for count in [4, 37] {
            let published = exercise(8, Next::DuringVerification(count)).await;
            assert_eq!(published.len(), 2);
            let pcm = levels(&published[1]);
            let kept = count.min(15);
            assert_eq!(&pcm[..kept], vec![0.06; kept]);
            assert_eq!(pcm[kept], 0.9);
            assert_eq!(published[1].leading_speech_cut, count > 15);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_delivery_during_inference_wins_before_the_returned_score_can_reuse_pcm() {
    tokio::time::timeout(Duration::from_secs(6), async {
        let published = exercise(8, Next::DuringInference).await;
        assert_eq!(published.len(), 1);
        assert_eq!(published[0].kind(), UtteranceKind::MultiRateWake);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_primary_before_delivery_keeps_its_history_and_supersedes_the_verifier() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let published = exercise(8, Next::Supersede).await;
        assert_eq!(published.len(), 1);
        let pcm = levels(&published[0]);
        assert_eq!(&pcm[..7], &[0.04; 7]);
        assert_eq!(pcm[15], 0.9);
        assert!(published[0].leading_speech_cut);
    })
    .await
    .unwrap();
}
