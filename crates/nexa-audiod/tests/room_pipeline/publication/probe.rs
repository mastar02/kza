//! Keep the verifier in flight while a competing ordinary score arrives.
use super::*;

#[derive(Default)]
struct Trial {
    ordinary: SecondView,
    probe: f32,
}

impl WakeEngine for Trial {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.probe = if samples[0] == 0.29 { 0.94 } else { 0.01 };
        self.ordinary.wake_score(samples)
    }

    fn additional_score(&self) -> Option<f32> {
        self.ordinary.additional_score()
    }

    fn lab_probe_score(&self) -> Option<f32> {
        Some(self.probe)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rival {
    None,
    BankOnly,
    Primary,
}

async fn run(rival: Rival) {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let (sender, receiver) = mpsc::channel(160);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let ready = Arc::new(Notify::new());
    let (release, wait) = std::sync::mpsc::channel();
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            FrameSource(receiver),
            Detector,
            Trial::default(),
            0.40,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(Verifier {
                ready: ready.clone(),
                wait: Some(wait),
            })),
            shutdown,
        ),
    );
    let mut sent = 0;
    for (n, level) in [(29, 0.001), (10, 0.04), (1, 0.29), (14, 0.04), (40, 0.001)] {
        frames(&sender, n, level).await;
        sent += n;
    }
    ready.notified().await;
    if rival == Rival::BankOnly {
        // The crossing is below primary. It has no preceding VAD and
        // therefore produces no ordinary clip that could cancel the verifier.
        frames(&sender, 1, 0.30).await;
        frames(&sender, 2, 0.001).await;
        sent += 3;
    } else if rival == Rival::Primary {
        frames(&sender, 1, 0.9).await;
        frames(&sender, 6, 0.06).await;
        sent += 7;
    }
    wait_for_frames(&service, sent as u64).await;
    release.send(()).unwrap();
    if rival == Rival::Primary {
        frames(&sender, 28, 0.001).await;
        wait_for_frames(&service, sent as u64 + 28).await;
    }
    if rival != Rival::BankOnly {
        let u = stream.next().await.unwrap().unwrap();
        if rival == Rival::None {
            assert_eq!(u.kind(), UtteranceKind::MultiRateWake);
            assert!(u.uncontested_wake);
            assert_eq!(frame_markers(&u)[16], 0.29);
        } else {
            assert_eq!(u.kind(), UtteranceKind::Command);
            let pcm = frame_markers(&u);
            assert!(pcm.contains(&0.9) && !pcm.contains(&0.29));
        }
    }
    // Wait for a terminal disposition, not a brief absence on the stream.
    let wake = loop {
        let status = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let w = status.microphones[0].wake.unwrap();
        if w.published + w.dropped >= w.selected {
            break w;
        }
        tokio::task::yield_now().await;
    };
    assert_eq!(wake.detected, 1 + u64::from(rival == Rival::Primary));
    assert_eq!(wake.selected, wake.detected);
    assert_eq!(wake.dropped, u64::from(rival != Rival::None));
    assert_eq!(wake.published, u64::from(rival != Rival::BankOnly));
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
}

#[tokio::test]
async fn probe_preserves_the_ordinary_turn_even_after_submission() {
    tokio::time::timeout(Duration::from_secs(9), async {
        run(Rival::None).await;
        run(Rival::BankOnly).await;
        run(Rival::Primary).await;
    })
    .await
    .unwrap();
}
