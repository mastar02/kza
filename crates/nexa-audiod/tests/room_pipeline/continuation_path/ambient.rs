//! AF513. The last follow-up frame still belongs to the old opportunity.
//! Compare the entire published PCM, including the eligible ambient suffix.
use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Released(usize),
    CommandsOnly,
    Renew,
    Grant,
    Revoke,
    Regrant,
    NoReceipt,
    LastOnset,
}

type Stream = <Service as AudioRpc>::SubscribeUtterancesStream;

async fn subscribe(service: &Service, include_ambient: bool) -> Stream {
    service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest { include_ambient }))
        .await
        .unwrap()
        .into_inner()
}

enum FrameInput {
    Sample(f32),
    // Return the actual demand seen at the producer. Acknowledging without
    // an additional push separates subscription edges from fresh samples.
    Demand(tokio::sync::oneshot::Sender<Option<u64>>),
}

struct Buffered(mpsc::Receiver<FrameInput>);

impl CaptureSource for Buffered {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        loop {
            let next = self.0.recv().await.ok_or(AudioError::Unavailable)?;
            let sample = match next {
                FrameInput::Sample(sample) => sample,
                FrameInput::Demand(ack) => {
                    let _ = ack.send(producer.comparison_generation());
                    continue;
                }
            };
            match producer.push(&[sample; FRAME_SAMPLES]).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Input {
    tx: mpsc::Sender<FrameInput>,
    count: u64,
}

impl Input {
    async fn feed(&mut self, levels: &[f32]) {
        for &level in levels {
            self.tx.send(FrameInput::Sample(level)).await.unwrap();
            self.count += 1;
        }
    }

    async fn demand(&self) -> Option<u64> {
        let (ack, fence) = tokio::sync::oneshot::channel();
        self.tx.send(FrameInput::Demand(ack)).await.unwrap();
        fence.await.unwrap()
    }

    async fn changed(&self, enabled: bool, before: Option<u64>) -> Option<u64> {
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let value = self.demand().await;
                if value.is_some() == enabled && value != before {
                    return value;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap()
    }
}

fn marked<const N: usize>(start: u16) -> [f32; N] {
    std::array::from_fn(|i| f32::from(start + i as u16) / 32768.)
}

fn exact_pcm(u: &AudioUtterance, prefix: &[f32], body: &[f32]) {
    let (frames, partial) = u.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>();
    assert!(partial.is_empty());
    assert_eq!(frames.len(), prefix.len() + body.len());
    for (i, (frame, level)) in frames.iter().zip(prefix.iter().chain(body)).enumerate() {
        assert!(
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .all(|v| *v == level.to_le_bytes()),
            "wrong frame at {i}"
        );
    }
}

async fn exercise(case: Case) {
    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let mut review = if matches!(case, Case::CommandsOnly | Case::Grant) {
        None
    } else {
        Some(subscribe(&service, true).await)
    };
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(1);
    let mut input = Input { tx, count: 0 };
    let (arrived, held) = tokio::sync::oneshot::channel();
    let (resume, resume_rx) = std::sync::mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let pipeline = RoomPipeline::new(
        &room(DESK),
        Buffered(rx),
        Detector,
        BoundaryDetector {
            arrived: Some(arrived),
            resume: resume_rx,
        },
        0.4,
    )
    .with_quiet_context()
    .with_follow_up_window(WINDOW);
    let worker = tokio::spawn(pipeline.run(
        service.clone(),
        Arc::new(SharedShadow::new(ExtraVerifier(calls.clone()))),
        shutdown,
    ));

    let mut command = [0.2; 14];
    command[0] = 0.8;
    command[5..].copy_from_slice(&marked::<9>(18));
    input.feed(&command).await;
    let first = commands.next().await.unwrap().unwrap();
    assert_eq!(first.kind(), Command);
    assert_eq!(first.room_id, DESK);
    assert!(first.uncontested_wake && first.parakeet_shadow_text.is_empty());
    assert!(first.follow_up_of.is_empty() && !first.leading_speech_cut);
    assert!(!first.ambiguous_source && !first.utterance_id.is_empty());
    exact_pcm(&first, &[], &command);
    if let Some(stream) = review.as_mut() {
        assert!(stream.next().await.unwrap().unwrap() == first);
    }

    let mut quiet = marked::<24>(30);
    quiet[23] = 100. / 32768.; // Distinct release marker, still VAD-negative.
    input.feed(&quiet[..23]).await;
    wait_for_frames(&service, input.count).await;
    // Capture can precede inference, but frame 24 has not even been sent.
    assert!(tail(&service, &first).now_or_never().is_none());
    if case != Case::NoReceipt {
        reject(&service, &first, Receipt::Exact).await;
    }
    let speech = marked::<10>(2_000);
    let last_onset = case == Case::LastOnset;
    input
        .feed(&[if last_onset { speech[0] } else { quiet[23] }])
        .await;
    let state = tail(&service, &first).await;
    assert_eq!(
        state,
        if last_onset {
            CommandTailState::Unspecified
        } else {
            CommandTailState::Quiet
        }
    );

    let mut child = None;
    let linked = last_onset || case == Case::NoReceipt;
    if linked {
        input.feed(&speech[usize::from(last_onset)..]).await;
        input.feed(&marked::<8>(60)).await;
        let follow = commands.next().await.unwrap().unwrap();
        assert_eq!(follow.kind(), FollowUp);
        assert!(!follow.utterance_id.is_empty());
        assert_ne!(follow.utterance_id, first.utterance_id);
        child = Some(follow.utterance_id.clone());
        assert_eq!(follow.follow_up_of, first.utterance_id);
        assert_eq!(follow.room_id, DESK);
        assert_eq!(follow.capture_epoch, first.capture_epoch);
        assert!(!follow.uncontested_wake);
        assert!(review.as_mut().unwrap().next().await.unwrap().unwrap() == follow);
        let end = if last_onset { 23 } else { 24 };
        exact_pcm(&follow, &quiet[end - 4..end], &speech);
    }

    if matches!(
        case,
        Case::Renew | Case::Grant | Case::Revoke | Case::Regrant
    ) {
        // Hold inference over an audience change with two later frames
        // already in the ring. None may enter a newly authorized clip.
        input.feed(&marked::<9>(3_000)).await;
        input.feed(&[0.004]).await;
        held.await.unwrap();
        let before = input.demand().await;
        assert_eq!(before.is_some(), case != Case::Grant);
        input.feed(&[0.005, 0.006]).await;
        // Same FIFO as push. Both queued frames arrived under the old demand.
        assert_eq!(input.demand().await, before);
        drop(review.take());
        if !matches!(case, Case::Revoke | Case::Regrant) {
            review = Some(subscribe(&service, true).await);
        }
        resume.send(()).unwrap();
        wait_for_frames(&service, input.count).await;
        let after = input.changed(review.is_some(), before).await;
        assert_ne!(before, after);
        if case == Case::Regrant {
            // Drain the old recording and enough marked, unauthorized
            // frames to occupy the entire history before granting again.
            assert!(review.is_none());
            input.feed(&marked::<11>(5_000)).await;
            input.feed(&marked::<10>(260)).await;
            wait_for_frames(&service, input.count).await;
            assert_eq!(input.demand().await, None);
            review = Some(subscribe(&service, true).await);
            // This arm drained the ineligible history. Await the new
            // generation before sending even the first eligible frame.
            assert_ne!(input.changed(true, after).await, before);
        }
    }

    let gap = match case {
        Case::Released(n) => n,
        Case::Renew | Case::Grant | Case::Revoke | Case::Regrant => 2,
        _ => 0,
    };
    let fresh = marked::<7>(110);
    // The same first ten votes and eight quiet frames are either a
    // follow-up or an ambient clip. After a follow-up use a fresh canary.
    let body = if linked { marked::<10>(4_000) } else { speech };
    input.feed(&fresh[..gap]).await;
    input.feed(&body).await;
    // The ninth quiet frame fences the synchronous publication on the eighth.
    input.feed(&marked::<9>(if linked { 70 } else { 60 })).await;
    wait_for_frames(&service, input.count).await;
    if let Some(stream) = review.as_mut() {
        let ambient = stream.next().now_or_never().unwrap().unwrap().unwrap();
        assert_eq!(ambient.kind(), UtteranceKind::Ambient);
        assert_eq!(ambient.room_id, DESK);
        assert!(!ambient.utterance_id.is_empty());
        assert_ne!(ambient.utterance_id, first.utterance_id);
        assert_ne!(Some(&ambient.utterance_id), child.as_ref());
        assert_eq!(ambient.capture_epoch, first.capture_epoch);
        assert!(ambient.follow_up_of.is_empty() && !ambient.continues_segment);
        assert!(!ambient.uncontested_wake && ambient.wake_score == 0.);
        assert!(ambient.parakeet_shadow_text.is_empty() && ambient.parakeet_latency_ms == 0);
        exact_pcm(&ambient, &fresh[gap.saturating_sub(6)..gap], &body);
    }

    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(commands.next().now_or_never().is_none());
    if let Some(mut stream) = review {
        assert!(stream.next().now_or_never().is_none());
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let published =
        1 + usize::from(linked) + usize::from(!matches!(case, Case::CommandsOnly | Case::Revoke));
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert!(health.detail.contains(&format!(
        "utterances_published={published}; utterances_dropped=0;"
    )));
}

#[tokio::test]
async fn release_excludes_frame_24_and_only_keeps_fresh_ambient_history() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for gap in [0, 1, 5, 6, 7] {
            exercise(Case::Released(gap)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn no_receipt_or_voice_at_frame_24_keeps_the_follow_up_separate() {
    tokio::time::timeout(Duration::from_secs(5), async {
        exercise(Case::NoReceipt).await;
        exercise(Case::LastOnset).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn release_cannot_replace_ambient_opt_in_or_bridge_a_change_of_audience() {
    tokio::time::timeout(Duration::from_secs(5), async {
        exercise(Case::CommandsOnly).await;
        exercise(Case::Renew).await;
        exercise(Case::Grant).await;
        exercise(Case::Revoke).await;
        exercise(Case::Regrant).await;
    })
    .await
    .unwrap();
}
