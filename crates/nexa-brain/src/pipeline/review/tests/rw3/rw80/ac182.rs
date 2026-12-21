//! AC182. Drive a real review worker with a single synthetic RW80 pair.
//! Only the ML replies vary. The worker owns preparation and completion.
use super::*;

// One-based start and number of consecutive strong votes.
const PEAK_VOTES: (u32, u32) = (9, 4);

#[derive(Debug)]
struct Views {
    lane: Arc<Lane>,
    neutral_votes: (u32, u32),
}

#[tonic::async_trait]
impl MlClient for Views {
    async fn transcribe(&self, req: TranscribeRequest) -> Result<TranscribeResponse, Status> {
        let trial = req.mode() == SttMode::SignalTrial;
        let mut reply = Measured(self.lane.clone(), History::Clean)
            .transcribe(req)
            .await?;
        if trial {
            let ordinal = self
                .lane
                .calls
                .lock()
                .unwrap()
                .iter()
                .filter(|c| c.stage == SIGNAL)
                .count();
            // One-based votes on the same 24 frames. Other-neutral has no
            // leading context, peak has its own valid but different interval,
            // and hp100 is quiet. None may set or replace the neutral anchor.
            let (first, count) = match ordinal {
                1 => self.neutral_votes,
                2 => (1, 3),
                3 => PEAK_VOTES,
                4 => (0, 0),
                _ => panic!("unexpected signal trial"),
            };
            let last = if count == 0 { 0 } else { first + count - 1 };
            reply.wake_replay.as_mut().unwrap().trial_voice = Some(v1::TrialVoice {
                recipe: "silero80-v1".into(),
                frames: Some(24),
                voiced: Some(count),
                strong: Some(count),
                longest: Some(count),
                bounds: Some(v1::TrialVoiceBounds {
                    first: Some(first),
                    last: Some(last),
                    first_strong: Some(first),
                    last_strong: Some(last),
                }),
            });
        }
        Ok(reply)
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

async fn contrasts(neutral_votes: (u32, u32)) -> Result<Value, BrainError> {
    let lane = Arc::new(Lane {
        clips: vec![REQUEST],
        cost: [215, 215, rw19::CPU_MS, rw19::SIGNAL_MS],
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(
        dir.path(),
        Arc::new(Views {
            lane: lane.clone(),
            neutral_votes,
        }),
    )
    .await?;
    let mut session = brain
        .review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(Duration::from_secs(10)).await;
    let mut live = [512; REQUEST_FRAMES];
    live[3..6].fill(3072);
    attempt_with_levels(&brain, &mut session, 0, live);
    let q = json!({
        "view":"private_review", "room_id":ROOMS[REQUEST.room], "before":0,
        "revision":brain.review.lock().generation, "quality_reasons":true,
        "channel_timing":true, "trial_voice":true, "turn_signals":true,
        "voice_bounds":true, "signal_bands":true, "acoustic_only":true,
        "command_origin":true, "phase_contrast":true,
    })
    .to_string();
    let read = || brain.review.transcript_page(&q, brain.now());
    let check = async {
        // Allow the normal idle delay, both readings, all four trials
        // and spare scheduling cycles. Never advance past an in-flight RPC.
        tokio::time::sleep(Duration::from_secs(45)).await;
        let raw = read().unwrap();
        assert!(!raw.contains("ensayo") && !raw.contains("pcm_f32le"));
        let page: Value = serde_json::from_str(&raw).unwrap();
        let rows = page["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row["pair_available"], true);
        let views = row["trial_coverage"].as_array().unwrap();
        assert_eq!(views.len(), 4);
        let neutral = match neutral_votes.1 {
            0 => "quiet",
            1..=2 => "brief",
            _ => "sustained",
        };
        for (v, signal) in views
            .iter()
            .zip([neutral, "sustained", "sustained", "quiet"])
        {
            assert_eq!(v["trial_state"], "done");
            assert_eq!(v["trial_signal"], signal);
        }
        // Reading this projection must not enqueue a new pass. Leave the
        // worker live and idle, then verify the same snapshot again.
        tokio::time::sleep(IDLE + MIN_GAP).await;
        assert_eq!(
            serde_json::from_str::<Value>(&read().unwrap()).unwrap(),
            page
        );
        // A pending pause must already close this exact same projection.
        let _pause = brain.review.register_change().unwrap();
        assert_eq!(read().unwrap_err().code(), tonic::Code::FailedPrecondition);
        brain.shutdown();
        row["phase_contrast"].clone()
    };
    let (observed, ()) = tokio::join!(biased; check, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    assert_eq!(calls.len(), 6);
    assert!(calls.iter().all(|c| c.row == 0 && c.result == "done"));
    assert_eq!(
        [0, 1, CPU, SIGNAL].map(|s| calls.iter().filter(|c| c.stage == s).count()),
        [0, 1, 1, 4]
    );
    Ok(observed)
}

#[tokio::test(start_paused = true)]
async fn ac182_worker_uses_one_anchor_without_extra_calls() -> Result<(), BrainError> {
    // The live channel is six times louder in frames 4..=6. Peak scales
    // every sample equally. The peer is flat, and hp100 only responds at
    // the three steps (frames 1, 4 and 7).
    let common = contrasts((4, 3)).await?;
    // Change only neutral's votes to peak's own valid interval 9..=12.
    // If peak indexed itself these two results would agree.
    let shifted = contrasts(PEAK_VOTES).await?;
    assert_ne!(common[2], shifted[2]);
    assert_eq!(
        common,
        json!([
            ["under_eight", "under_eight"],
            ["under_two", "under_two"],
            ["under_eight", "under_eight"],
            ["under_eight", "under_four"]
        ])
    );
    assert_eq!(
        shifted,
        json!([
            ["below", "under_two"],
            ["under_two", "under_two"],
            ["below", "under_two"],
            ["inner_floor", "both_floor"]
        ])
    );
    // Two neutral votes cannot borrow a sustained interval from peak.
    assert_eq!(contrasts((4, 2)).await?, json!([null, null, null, null]));
    assert_eq!(contrasts((0, 0)).await?, json!([null, null, null, null]));
    Ok(())
}
