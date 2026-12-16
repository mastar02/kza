//! Separate the first ambient read from the review calls measured by RW3.
//! Only the consent checks, transcription and insert are exercised here.
use super::*;
use crate::pipeline::review::tests::{command, request_state};

#[derive(Debug)]
struct AmbientLane(Arc<Lane>);

#[tonic::async_trait]
impl MlClient for AmbientLane {
    async fn transcribe(&self, req: TranscribeRequest) -> Result<TranscribeResponse, Status> {
        // Only the initial 800 ms ambient pass is unpadded in this mode.
        if req.mode() != SttMode::Ambient || req.pcm_f32le.len() != 12_800 * 4 {
            return self.0.transcribe(req).await;
        }
        assert!(!req.include_wake_rates);
        tokio::time::sleep(Duration::from_millis(215)).await;
        Ok(TranscribeResponse {
            text: "ensayo".into(),
            model_id: "whisper-v3-turbo".into(),
            ..Default::default()
        })
    }

    async fn synthesize(
        &self,
        _: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        unreachable!()
    }

    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        unreachable!()
    }

    async fn embed_text(
        &self,
        _: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        unreachable!()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Event {
    Append,
    LiveBefore,
    LiveAfter,
    Shutdown,
    Forget,
    Pause,
    Evict,
    Expire,
    RejectedAfterPurge,
    StatusExpiry,
    PageExpiry,
    AnnotationExpiry,
    FreshStatus,
}

async fn witness(event: Event) -> Result<bool, BrainError> {
    witness_for(event, DIRECT).await
}

pub(super) async fn witness_for(event: Event, kind: &'static str) -> Result<bool, BrainError> {
    let cpu_ms = match kind {
        DIRECT => 8000,
        TALK => 6000,
        _ => unreachable!(),
    };
    let lane = Arc::new(Lane {
        clips: vec![Clip::new(0, kind, 0)],
        cost: [215, 215, 4300, 290],
        residual: true,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), Arc::new(AmbientLane(lane.clone()))).await?;
    let review = &brain.review;
    let clear = AmbientControlStatus::default();
    let mut session = review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let grant = session.renew(&clear, brain.now()).unwrap();
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let active = || {
        let calls = lane.calls.lock().unwrap();
        let c = calls.last().unwrap();
        assert_eq!((c.stage, c.start, c.result), (CPU, at(cpu_ms), "running"));
        assert_eq!(review.lock().last_live, start);
    };
    let feed = async {
        admit(&brain, &mut session, &grant, 0, lane.clips[0]);
        sleep_until(at(8500)).await;
        active();
        let generation = review.lock().generation.clone();
        // Inject a civil-clock jump at the store boundary. In Expire the
        // incoming row is itself fresh on the advanced civil clock.
        let shift = u64::from(vault::MAX_HOURS) * 3_600_000;
        let now = brain.now() + if event == Event::Expire { shift } else { 0 };
        let u = AudioUtterance {
            utterance_id: utterance_id(1),
            audio_start_bound_unix_ms: now - 800,
            captured_at_unix_ms: now - 720,
            pcm_f32le: command().pcm_f32le.repeat(10),
            speech_ratio: 1.,
            kind: UtteranceKind::Ambient.into(),
            ..command()
        };
        assert!(review.private_source_allowed(&u, now, &generation, 0, None));
        let text = brain.transcribe(&u, SttMode::Ambient).await.unwrap().text;
        sleep_until(at(9000)).await;
        active();
        if event == Event::Evict {
            review
                .lock()
                .window
                .as_mut()
                .unwrap()
                .archive
                .as_mut()
                .unwrap()
                .cap_at_current_usage();
        }
        if event == Event::LiveBefore {
            review.activity();
        }
        assert_eq!(u.pcm_f32le.len(), 12_800 * 4);
        let rejected = matches!(
            event,
            Event::RejectedAfterPurge
                | Event::StatusExpiry
                | Event::PageExpiry
                | Event::AnnotationExpiry
                | Event::FreshStatus
        );
        let checked = brain.now()
            + if event == Event::Expire || rejected {
                shift
            } else {
                0
            };
        let saved = match event {
            Event::FreshStatus | Event::StatusExpiry => {
                let fresh = event == Event::FreshStatus;
                let status = review
                    .status(if fresh { brain.now() } else { checked })
                    .await;
                assert_eq!(status.saved_requests, u32::from(fresh && kind == DIRECT));
                assert_eq!(status.saved_segments, u32::from(fresh && kind == TALK));
                false
            }
            Event::PageExpiry => {
                let body = json!({"view":"private_review", "revision":generation, "room_id":u.room_id, "before":0});
                review.transcript_page(&body.to_string(), checked).unwrap();
                false
            }
            Event::AnnotationExpiry => {
                review.annotate(&u, "fixture", false, checked);
                false
            }
            _ => review.speech(
                &u,
                checked,
                &generation,
                Speech {
                    text: &text,
                    vector: &[],
                    model: "",
                    control: 0,
                    interrupted: false,
                    reliable: false,
                },
                None,
            ),
        };
        assert_eq!(saved, !rejected);
        assert_eq!(
            review.lock().last_live,
            if saved { Instant::now() } else { start }
        );
        match event {
            Event::LiveAfter => review.activity(),
            Event::Shutdown => brain.shutdown(),
            Event::Forget => review.forget(&utterance_id(0)),
            Event::Pause => {
                let paused = review
                    .configure(request_state(false, ""), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(!paused.enabled);
                assert_ne!(paused.revision, generation);
                assert_eq!(
                    (
                        paused.saved_requests,
                        paused.saved_segments,
                        paused.comparison_completed
                    ),
                    (0, 0, 0)
                );
                assert!(review.lock().window.is_none());
            }
            _ => {}
        }
        sleep_until(at(12400)).await;
        if matches!(
            event,
            Event::Evict
                | Event::Forget
                | Event::Expire
                | Event::RejectedAfterPurge
                | Event::StatusExpiry
                | Event::PageExpiry
                | Event::AnnotationExpiry
        ) {
            // Check directly, before querying status could purge a stale row.
            let mut status = CommandReviewStatus::default();
            review
                .lock()
                .window
                .as_ref()
                .unwrap()
                .summarize(&mut status);
            assert_eq!(status.saved_requests, 0);
            assert_eq!(status.saved_segments, u32::from(saved));
            assert_eq!(status.comparison_completed, 0);
            assert_eq!(status.archive_evicted, u32::from(event == Event::Evict));
        }
        brain.shutdown();
    };
    tokio::join!(biased; feed, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    let mut cpu = calls.iter().filter(|c| c.stage == CPU);
    let call = cpu.next().unwrap();
    assert!(cpu.next().is_none());
    assert!(matches!(call.result, "done" | "dropped"));
    if call.result == "done" {
        assert_eq!(call.end, call.due);
    } else if event != Event::Pause {
        assert_eq!(call.end, at(9000));
    }
    Ok(call.result == "dropped")
}

#[tokio::test(start_paused = true)]
async fn rw7_interruptions_still_win_before_and_after_the_store() -> Result<(), BrainError> {
    for event in [
        Event::Append,
        Event::LiveBefore,
        Event::LiveAfter,
        Event::Pause,
        Event::Forget,
        Event::Evict,
        Event::Expire,
    ] {
        for candidate in [false, true] {
            let (dropped, shifted) = trial(candidate, witness(event)).await;
            assert_eq!(dropped?, !candidate || event != Event::Append, "{event:?}");
            let append = matches!(
                event,
                Event::Append | Event::LiveBefore | Event::LiveAfter | Event::Pause | Event::Forget
            );
            assert_eq!(shifted, usize::from(candidate && append), "{event:?}");
        }
    }
    Ok(())
}

pub(super) async fn rejected() -> Result<bool, BrainError> {
    let mut cancelled = [false; 2];
    for (slot, candidate) in cancelled.iter_mut().zip([false, true]) {
        let (dropped, shifted) = trial(candidate, witness(Event::RejectedAfterPurge)).await;
        assert_eq!(shifted, 0);
        *slot = dropped?;
    }
    assert_eq!(cancelled[0], cancelled[1]);
    Ok(cancelled[0])
}

#[tokio::test(start_paused = true)]
async fn rw7_failed_append_cannot_retain_a_purged_result() -> Result<(), BrainError> {
    let cancelled = rejected().await?;
    assert!(cancelled, "expiry must cancel even when the append fails");
    eprintln!(
        "RW7={}",
        json!({"rejected_after_purge_interrupts_both":cancelled})
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw8_expiry_cancels_an_outstanding_read_but_fresh_status_does_not() -> Result<(), BrainError>
{
    for event in [
        Event::FreshStatus,
        Event::PageExpiry,
        Event::StatusExpiry,
        Event::AnnotationExpiry,
    ] {
        assert_eq!(
            witness(event).await?,
            event != Event::FreshStatus,
            "{event:?}"
        );
    }
    Ok(())
}
