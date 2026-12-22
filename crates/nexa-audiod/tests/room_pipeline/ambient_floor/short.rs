//! AM328-T. The VAD sees both bursts. Only the published samples and ratio
//! show which frames survived, and which of those counted towards admission.

use super::*;

const PREFIX: usize = 6;

struct Seen(mpsc::UnboundedSender<f32>);

impl VadEngine for Seen {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        self.0.send(frame[0]).unwrap();
        Detector.speech_probability(frame)
    }
}

// Each expectation is the exact retained range (including six leading frames)
// and the number of positive votes *after* the prefix.
async fn bursts(first: usize, gap: usize, second: usize, expected: &[(Range<usize>, usize)]) {
    let (_, service) = services();
    let mut review = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        }))
        .await
        .unwrap()
        .into_inner();
    let mut commands = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (tx, rx) = mpsc::channel(1);
    let (seen, mut levels) = mpsc::unbounded_channel();
    let (arrived, at_gap) = tokio::sync::oneshot::channel();
    let (resume, pause) = std::sync::mpsc::channel();
    let (stop, shutdown) = watch::channel(false);
    let calls = Arc::new(AtomicUsize::new(0));
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            FrameSource(rx),
            Seen(seen),
            BoundaryDetector {
                arrived: Some(arrived),
                resume: pause,
            },
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(CountShadow(calls.clone()))),
            shutdown,
        ),
    );

    let a = PREFIX..PREFIX + first;
    let b = a.end + gap..a.end + gap + second;
    // Unique frame markers, below any wake and well clear of the VAD boundary.
    let mut pcm: Vec<_> = (0..b.end + QUIET + 1)
        .map(|i| {
            let base = if a.contains(&i) || b.contains(&i) {
                1024.
            } else {
                32.
            };
            (base + i as f32) / S16
        })
        .collect();
    // Hold the last quiet decision (eighth when it closes a segment).
    // With a one-slot channel, sending two more frames beyond b guarantees
    // that FrameSource has pushed all of b before the cooldown can start.
    // At most 19 of the 24 ring slots are occupied during this barrier.
    pcm[a.end + gap.min(QUIET) - 1] = 0.004;
    for &sample in &pcm[..b.end + 2] {
        tx.send(Ok(sample)).await.unwrap();
    }
    at_gap.await.unwrap();
    resume.send(()).unwrap();
    for &sample in &pcm[b.end + 2..] {
        tx.send(Ok(sample)).await.unwrap();
    }
    // Entry of the ninth quiet frame proves publication has finished.
    for &sample in &pcm {
        assert_eq!(levels.recv().await, Some(sample));
    }
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mic = &snapshot.microphones[0];
    assert_eq!(mic.frames_captured, pcm.len() as u64);
    let wake = mic.wake.as_ref().unwrap();
    assert_eq!(wake.guard_normal_voice_frames, (first + second) as u64);
    assert_eq!((wake.detected, wake.published), (0, 0));

    for (span, votes) in expected {
        let clip = review.next().now_or_never().unwrap().unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Ambient);
        assert_eq!(clip.room_id, "living");
        assert_eq!(clip.sample_rate, 16_000);
        assert_eq!(clip.capture_epoch, 0);
        assert!(!clip.continues_segment && clip.follow_up_of.is_empty());
        assert_eq!(
            clip.speech_ratio,
            *votes as f32 / (span.len() - PREFIX + QUIET) as f32
        );
        assert_eq!(clip.pcm_f32le.len(), span.len() * FRAME_SAMPLES * 4);
        for (bytes, sample) in clip
            .pcm_f32le
            .as_chunks::<{ FRAME_SAMPLES * 4 }>()
            .0
            .iter()
            .zip(&pcm[span.clone()])
        {
            assert!(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|word| *word == sample.to_le_bytes())
            );
        }
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(review.next().now_or_never().is_none());
    assert!(commands.next().now_or_never().is_none());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert!(health.detail.contains(&format!(
        "utterances_published={}; utterances_dropped=0; utterances_lagged=0;",
        expected.len()
    )));
}

#[tokio::test]
async fn seven_quiet_frames_bridge_two_short_bursts_but_eight_split_them() {
    tokio::time::timeout(Duration::from_secs(10), async {
        // Six quiet prefix frames, 5V + 7Q + 5V retained, 8Q trimmed.
        bursts(5, 7, 5, &[(0..23, 10)]).await;
        bursts(5, 8, 5, &[]).await;
        // A rejected first burst did not impose a cooldown on the second.
        bursts(5, 8, 10, &[(13..29, 10)]).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn six_queued_onset_frames_are_prefix_not_votes_after_publication() {
    tokio::time::timeout(Duration::from_secs(10), async {
        // First clip is always 6Q + 10V. After its eight terminal negatives,
        // the next six frames survive only as prefix, leaving nine or ten votes.
        bursts(10, 8, 15, &[(0..16, 10)]).await;
        bursts(10, 8, 16, &[(0..16, 10), (24..40, 10)]).await;
        // One extra quiet frame consumes the first cooldown slot. All 15V
        // now survive, with 1Q + 5V as prefix and the same 10/18 ratio.
        bursts(10, 9, 15, &[(0..16, 10), (24..40, 10)]).await;
    })
    .await
    .unwrap();
}
