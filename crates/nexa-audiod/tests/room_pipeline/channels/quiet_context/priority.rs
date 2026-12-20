//! LP150. While the secondary is only counting down it owns no recording.
//! A primary crossing must still use the original quiet lead and score.
use super::*;

#[tokio::test]
async fn primary_keeps_its_full_start_if_it_preempts_a_secondary_timer() {
    for active in [0, 1] {
        for early in [1, 2, 3] {
            tokio::time::timeout(Duration::from_secs(5), async {
                for (case, first, body) in [
                    (Case::Adjacent, BASE, 23),
                    (Case::Quiet, BASE + 3, 16),
                    (Case::Rise, BASE, 27),
                ] {
                    for score in [0.55_f32.next_down(), 0.55, 0.99] {
                        let observed =
                            with_preview(active, case, first, body, Some((early, score))).await;
                        assert_eq!(observed, (18, false), "{active} {early} {score} {case:?}");
                    }
                }
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn the_secondary_can_expire_but_cannot_create_a_second_command() {
    // The timer starts ten frames after voice onset and expires eight
    // frames later. Include its exact deadline and a real provisional.
    for primary in [Some(7), Some(8), Some(9), None] {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (_, service) = services();
            let mut stream = subscribe(&service, false).await;
            let (stop, shutdown) = watch::channel(false);
            let (tx, rx) = mpsc::channel(64);
            let calls = Arc::new(AtomicUsize::new(0));
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("escritorio"),
                    FrameSource(rx),
                    Detector,
                    SecondView::default(),
                    0.4,
                )
                .with_quiet_context()
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(ExtraVerifier(calls.clone()))),
                    shutdown,
                ),
            );
            frames(&tx, 24, 0.001).await;
            frames(&tx, 10, 0.04).await;
            frames(&tx, 1, 0.3).await;
            for i in 1..=14 {
                frames(&tx, 1, if primary == Some(i) { 0.8 } else { 0.04 }).await;
            }
            frames(&tx, 11, 0.001).await;
            let clip = stream.next().await.unwrap().unwrap();
            wait_for_frames(&service, 60).await;
            assert!(clip.follow_up_of.is_empty() && clip.uncontested_wake);
            assert!(!clip.ambiguous_source && !clip.leading_speech_cut);
            if primary.is_some() {
                assert_eq!(clip.kind(), UtteranceKind::Command);
                assert_eq!(clip.wake_score, 0.9);
                assert_eq!(calls.load(Ordering::Relaxed), 0);
            } else {
                assert_eq!(clip.kind(), UtteranceKind::MultiRateWake);
                assert_eq!(clip.wake_score, 0.81);
                assert_eq!(calls.load(Ordering::Relaxed), 1);
            }
            let wake = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner()
                .microphones[0]
                .wake
                .unwrap();
            assert_eq!(wake.detected, 1 + u64::from(primary == Some(9)));
            assert_eq!(wake.dropped, u64::from(primary == Some(9)));
            assert_eq!((wake.selected, wake.published), (1, 1));
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
            assert!(stream.next().now_or_never().is_none());
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn the_secondary_timer_never_relaxes_review_or_clip_boundaries() {
    for active in [0, 1] {
        tokio::time::timeout(Duration::from_secs(5), async {
            for (case, first, body, kept, cut) in [
                (Case::Original, BASE, 23, 15, false),
                (Case::PriorClause, BASE, 23, 15, true),
                (Case::Detached, BASE, 23, 15, false),
                (Case::Isolated, BASE, 23, 15, false),
                (Case::Rise, BASE, 24, 15, false),
                (Case::Quiet, BASE - 1, 25, 15, true),
                (Case::RiseRenew, BASE, 27, 18, false),
            ] {
                let reference = outcome(active, case, first, body).await;
                assert_eq!(reference, (kept, cut), "reference {case:?}");
                let actual = with_preview(active, case, first, body, Some((2, 0.88))).await;
                assert_eq!(reference, actual, "{case:?}");
            }
        })
        .await
        .unwrap();
    }
}
