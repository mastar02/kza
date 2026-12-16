//! Synthetic delivery races between an additional wake and the next primary.
use super::*;
use nexa_proto::v1::AudioUtterance;

#[cfg(feature = "voice-lab")]
#[path = "publication/probe.rs"]
mod probe;

struct Wake {
    view: SecondView,
    pause: Option<(Arc<Notify>, std::sync::mpsc::Receiver<()>)>,
    second_recording: Arc<Notify>,
}

impl WakeEngine for Wake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let primary = self.view.wake_score(samples)?;
        if samples[0] == 0.039 {
            self.second_recording.notify_one();
        }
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
    Additional { before_delivery: bool },
}

async fn begin_another_secondary(sender: &mpsc::Sender<Result<f32, AudioError>>) {
    // The delayed detector opens eight frames after 0.3. The final
    // marker proves capture has advanced into the second recording.
    for (count, level) in [(10, 0.06), (1, 0.3), (8, 0.06), (1, 0.039)] {
        frames(sender, count, level).await;
    }
}

async fn exercise(gap: usize, next: Next) -> Vec<AudioUtterance> {
    exercise_tail(next, Detector, &[(8, 0.001), (gap - 8, 0.0008)]).await
}

async fn exercise_tail(
    next: Next,
    vad: impl VadEngine + 'static,
    tail: &[(usize, f32)],
) -> Vec<AudioUtterance> {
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
    let second_recording = Arc::new(Notify::new());
    let before_delivery = matches!(
        next,
        Next::Additional {
            before_delivery: true
        }
    );
    let hold = inferring
        || before_delivery
        || matches!(next, Next::DuringVerification(_) | Next::Supersede);
    let paused = Arc::new(Notify::new());
    let (resume, inference) = std::sync::mpsc::channel();
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            FrameSource(receiver),
            vad,
            Wake {
                view: SecondView::default(),
                pause: inferring.then_some((paused.clone(), inference)),
                second_recording: second_recording.clone(),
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
    ]
    .into_iter()
    .chain(tail.iter().copied())
    {
        frames(&sender, count, level).await;
        sent += count;
    }
    ready.notified().await;
    if before_delivery {
        begin_another_secondary(&sender).await;
        second_recording.notified().await;
        release.send(()).unwrap();
    }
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
    if let Next::Additional { before_delivery } = next {
        if !before_delivery {
            begin_another_secondary(&sender).await;
        }
        frames(&sender, 11, 0.06).await;
        frames(&sender, 8, 0.001).await;
        wait_for_frames(&service, (sent + 20 + 11 + 8) as u64).await;
    } else {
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
        // A final frame past the no-speech timeout proves the endpoint
        // has been handled, independently of how slowly the worker ran.
        frames(&sender, 28, 0.).await;
        wait_for_frames(&service, (sent + 35) as u64).await;
    }
    if !false_wake {
        published.push(stream.next().await.unwrap().unwrap());
    }
    // Each activation has a terminal disposition. An extra selection,
    // even if still queued or dropped, cannot hide behind a short timeout.
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let wake = snapshot.microphones[0].wake.as_ref().unwrap();
    assert_eq!(wake.detected, 2, "{next:?}");
    assert_eq!(wake.no_speech, u64::from(false_wake), "{next:?}");
    assert_eq!(wake.selected, 1 + u64::from(!false_wake), "{next:?}");
    assert_eq!(wake.published, published.len() as u64, "{next:?}");
    assert_eq!(
        wake.dropped,
        u64::from(matches!(next, Next::Supersede)),
        "{next:?}"
    );
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    published
}

fn levels(utterance: &AudioUtterance) -> Vec<f32> {
    assert_eq!(utterance.kind(), UtteranceKind::Command);
    frame_markers(utterance)
}

fn frame_markers(utterance: &AudioUtterance) -> Vec<f32> {
    utterance
        .pcm_f32le
        .as_chunks::<{ FRAME_SAMPLES * 4 }>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(chunk[..4].try_into().unwrap()))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn consecutive_verifiers_keep_the_quiet_proof_without_copying_previous_samples() {
    tokio::time::timeout(Duration::from_secs(60), async {
        for gap in [8, 11, 12, 13, 15] {
            for before_delivery in [false, true] {
                let published = exercise(gap, Next::Additional { before_delivery }).await;
                assert_eq!(
                    published.len(),
                    2,
                    "gap={gap} before_delivery={before_delivery}"
                );
                let second = &published[1];
                assert_eq!(second.kind(), UtteranceKind::MultiRateWake);
                assert!(!second.leading_speech_cut);
                let pcm = frame_markers(second);
                let quiet = (gap - 8).min(6);
                assert_eq!(&pcm[..quiet], vec![0.0008; quiet]);
                assert_eq!(&pcm[quiet..quiet + 10], &[0.06; 10]);
                assert_eq!(pcm[quiet + 10], 0.3);
                assert_eq!(pcm[quiet + 19], 0.039);
            }
        }
    })
    .await
    .unwrap();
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
            assert_eq!(&pcm[..gap - 8], vec![0.0008; gap - 8]);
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

const PREFIX: f32 = 0.012;

struct PrefixVad;
impl VadEngine for PrefixVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if samples[0] == PREFIX {
            // Audible for the prefix guard. Below the endpoint's VAD and
            // strong-level thresholds after the previous 0.04 peak.
            Ok(0.4)
        } else {
            Detector.speech_probability(samples)
        }
    }
}

const NEXT_TURNS: [Next; 3] = [
    Next::Direct,
    Next::Additional {
        before_delivery: false,
    },
    Next::Additional {
        before_delivery: true,
    },
];

#[tokio::test(start_paused = true)]
async fn a_clean_turn_never_inherits_the_previous_secondary_or_its_fading_voice() {
    tokio::time::timeout(Duration::from_secs(60), async {
        for next in NEXT_TURNS {
            // No new clause in a continuous decay, an isolated pulse
            // or a quiet tail.
            for (old, fresh) in [(0, 0), (4, 0), (0, 1)] {
                let turns = exercise_tail(
                    next,
                    PrefixVad,
                    &[
                        (old, PREFIX),
                        (8 - old - fresh, 0.001),
                        (fresh, PREFIX),
                        (15, 0.0008),
                    ],
                )
                .await;
                assert_eq!(turns.len(), 2);
                assert!(!turns[1].leading_speech_cut);
                assert!(!turns[1].ambiguous_source);
                assert!(turns[1].uncontested_wake);
                assert!(!frame_markers(&turns[1]).contains(&PREFIX));
            }
        }
    })
    .await
    .unwrap();
}

// The same four-frame acoustic marker can represent a possible introduction
// to the next wake. Only its alignment with the prior endpoint changes.
#[tokio::test(start_paused = true)]
async fn a_clause_straddling_the_previous_endpoint_keeps_its_veto() {
    tokio::time::timeout(Duration::from_secs(120), async {
        for next in NEXT_TURNS {
            for gap in [15, 31, 32, 33] {
                let mut baseline = None;
                for leading in 0..=4 {
                    let turns = exercise_tail(
                        next,
                        PrefixVad,
                        &[(8 - leading, 0.001), (4, PREFIX), (gap, 0.0008)],
                    )
                    .await;
                    assert_eq!(turns.len(), 2);
                    let first = frame_markers(&turns[0]);
                    assert_eq!(
                        first.iter().rev().take_while(|&&v| v == PREFIX).count(),
                        leading
                    );
                    let second = &turns[1];
                    let kind = match next {
                        Next::Additional { .. } => UtteranceKind::MultiRateWake,
                        _ => UtteranceKind::Command,
                    };
                    assert_eq!(second.kind(), kind);
                    assert_eq!(second.room_id, "escritorio");
                    assert!(second.uncontested_wake && !second.ambiguous_source);
                    assert!(second.follow_up_of.is_empty());
                    assert!(!frame_markers(second).contains(&PREFIX));
                    let pcm = &second.pcm_f32le;
                    assert!(pcm == baseline.get_or_insert_with(|| pcm.clone()));
                    assert_eq!(
                        second.leading_speech_cut,
                        gap < 32,
                        "{next:?} leading={leading} gap={gap}"
                    );
                }
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_delayed_or_cancelled_verifier_cannot_excuse_a_new_introduction() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for (next, count) in [(Next::DuringVerification(15), 2), (Next::Supersede, 1)] {
            let turns =
                exercise_tail(next, PrefixVad, &[(7, 0.001), (4, PREFIX), (15, 0.0008)]).await;
            assert_eq!(turns.len(), count);
            let primary = turns.last().unwrap();
            assert!(primary.leading_speech_cut);
            assert!(!levels(primary).contains(&PREFIX));
            assert_eq!(primary.room_id, "escritorio");
        }
    })
    .await
    .unwrap();
}
