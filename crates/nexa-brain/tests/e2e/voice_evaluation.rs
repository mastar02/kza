//! Synthetic captures enter through the audio UDS. Give Brain working endpoints
//! and command-shaped transcripts, including when no private archive exists.
use super::*;
use std::sync::atomic::Ordering;

#[path = "voice_evaluation_pair.rs"]
mod paired;

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

async fn setup() -> Result<(Harness, MockServer, MockServer, Events)> {
    setup_with_home(true).await
}

async fn setup_with_home(home: bool) -> Result<(Harness, MockServer, MockServer, Events)> {
    setup_review(home, true).await
}

async fn setup_review(
    home: bool,
    rehearsal: bool,
) -> Result<(Harness, MockServer, MockServer, Events)> {
    let ha = MockServer::start().await;
    let llm = MockServer::start().await;
    let mut h = Harness::start(
        |cfg| {
            cfg.core.audio.voice_evaluation_only = rehearsal;
            cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                room_id: "living".into(),
                verifier_model: "stt/second".into(),
            });
            cfg.core.memory.ambient_enabled = true;
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = format!("{}/v1", llm.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/v1", llm.uri());
            cfg.core.llm.cloud_consent = true;
        },
        home,
    )
    .await?;
    h.ambient_ready.store(true, Ordering::SeqCst);
    let events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::ConversationsRead, P::HomeRead, P::DiagnosticsRead],
            )),
        })
        .await?
        .into_inner();
    Ok((h, ha, llm, events))
}

fn reviewer() -> v1::ActorContext {
    actor(
        Role::Operator,
        &[
            P::AdminManage,
            P::VoicesRead,
            P::VoicesReview,
            P::ConversationsRead,
            P::AmbientControl,
        ],
    )
}

async fn status(h: &mut Harness) -> Result<v1::CommandReviewStatus> {
    Ok(h.client
        .get_command_review(v1::ActorRequest {
            actor: Some(reviewer()),
        })
        .await?
        .into_inner())
}

async fn rows(h: &mut Harness, revision: &str) -> Result<Value> {
    let page = h
        .client
        .query_voice_captures(v1::VoiceCaptureQueryRequest {
            actor: Some(reviewer()),
            query_json:
                json!({"view":"private_review","revision":revision,"room_id":"living","before":0})
                    .to_string(),
        })
        .await?
        .into_inner();
    Ok(serde_json::from_str::<Value>(&page.payload_json)?["rows"].take())
}

async fn rejected(events: &mut Events, id: &str) -> Result {
    // Do not skip a wake, TTS event or transcript accidentally published first.
    let item = tokio::time::timeout(Duration::from_secs(6), events.message())
        .await??
        .ok_or("event stream closed")?;
    assert_eq!(item.kind(), Event::Turn);
    assert_eq!(item.conversation_id, id);
    assert_eq!(
        serde_json::from_str::<Value>(&item.payload_json)?,
        json!({"admitted":false, "reason":"voice_evaluation_only"})
    );
    Ok(())
}

async fn quiet(mut h: Harness, ha: MockServer, llm: MockServer, mut events: Events) -> Result {
    h.clock.advance(150);
    h.brain.poll_household().await?;
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::ConversationsRead, P::DiagnosticsRead],
            )),
            ..Default::default()
        })
        .await?
        .into_inner();
    assert_eq!(
        serde_json::from_str::<Value>(&history.payload_json)?,
        json!([])
    );
    let health = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
    for counter in [
        "voice_admitted=0",
        "voice_failed=0",
        "multi_rate_admitted=0",
    ] {
        assert!(health.split("; ").any(|field| field == counter), "{health}");
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(150), events.message())
            .await
            .is_err()
    );
    assert!(h.modes.try_recv().is_err());
    assert!(h.queries.try_recv().is_err());
    assert!(h.observations.try_recv().is_err());
    assert_eq!(h.identity_queries.load(Ordering::SeqCst), 0);
    assert!(h.spoken.try_recv().is_err());
    assert!(h.played.try_recv().is_err());
    assert!(h.cancelled.try_recv().is_err());
    h.stop().await?;
    for mock in [ha, llm] {
        assert!(
            mock.received_requests()
                .await
                .ok_or("recording disabled")?
                .is_empty()
        );
    }
    Ok(())
}

async fn ambient(h: &Harness, id: &str, text: &str) -> Result {
    h.capture_clip(
        text,
        v1::AudioUtterance {
            room_id: "living".into(),
            utterance_id: id.into(),
            kind: Kind::Ambient.into(),
            capture_epoch: 3,
            speech_ratio: 0.94,
            ..Default::default()
        },
    )
    .await
}

#[tokio::test]
async fn no_consent_legacy_or_guest_mode_never_falls_back_to_real_commands_or_memory() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    for id in ["off", "legacy", "guest"] {
        if id == "legacy" {
            let expected_revision = status(&mut h).await?.revision;
            let legacy = h
                .client
                .set_command_review(v1::SetCommandReviewRequest {
                    actor: Some(reviewer()),
                    enabled: Some(true),
                    consent_confirmed: true,
                    conversation_consent_confirmed: false,
                    expected_revision,
                })
                .await?
                .into_inner();
            assert!(legacy.enabled && !legacy.private_mode);
            assert_eq!(legacy.voice_evaluation_only, Some(true));
        }
        if id == "guest" {
            private_review::private_mode(&mut h, true).await?;
            private_review::private_mode(&mut h, false).await?;
        }
        h.clock.advance(4);
        ambient(&h, &format!("ambient-{id}"), "Nexa, apagá la luz").await?;
        h.utterance(id, "Nexa, prendé la luz", Kind::Command)
            .await?;
        rejected(&mut events, id).await?;
        let view = status(&mut h).await?;
        assert_eq!(view.voice_evaluation_only, Some(true));
        assert_eq!(
            (view.saved_requests, view.saved_segments, view.retained),
            (0, 0, 0)
        );
        assert!(h.modes.try_recv().is_err());
    }
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn valid_attempts_reach_only_private_transcription_and_pure_preview() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    // The fixture includes 2,001 ms of pre-roll. A boundary crossing cannot run STT.
    h.clock.advance(2);
    h.utterance("boundary", "Nexa, prendé la luz", Kind::Command)
        .await?;
    rejected(&mut events, "boundary").await?;
    assert_eq!(status(&mut h).await?.saved_requests, 0);
    assert!(h.modes.try_recv().is_err());
    h.clock.advance(1);
    let cases = [
        ("direct", Kind::Command, "Nexa, prendé la luz"),
        (
            "recovered",
            Kind::RecoveredCommand,
            "Nexa, apagá el escritorio",
        ),
        ("secondary", Kind::MultiRateWake, "Nexa, prendé el aire"),
        ("follow_up", Kind::FollowUp, "Apagala"),
        ("timer", Kind::Command, "Nexa, poné un timer de dos minutos"),
        (
            "intercom",
            Kind::Command,
            "Nexa, anunciá en el living: «Llegó el café»",
        ),
        (
            "state",
            Kind::Command,
            "Nexa, ¿cómo está la luz del escritorio?",
        ),
        (
            "llm",
            Kind::Command,
            "Nexa, contame una historia sobre la luna",
        ),
        (
            "compound",
            Kind::Command,
            "Nexa, apagá la luz y prendé el escritorio",
        ),
    ];
    for (i, (id, kind, text)) in cases.iter().copied().enumerate() {
        h.clock.advance(1);
        h.capture_from("living", id, text, kind, 0.99, text).await?;
        rejected(&mut events, id).await?;
        assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
        let row = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let mut page = rows(&mut h, &revision).await?;
                if page[0]["text"] == text {
                    assert_eq!(page.as_array().map(Vec::len), Some(i + 1));
                    break Result::<Value>::Ok(page[0].take());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await??;
        assert_eq!(row["admitted"], false);
        assert_eq!(row["evaluation"]["primary_status"], "ok");
        if i < 4 {
            assert_eq!(row["evaluation"]["origin"], id);
        }
        if id == "direct" {
            assert_eq!(row["evaluation"]["first"]["intent"], "light_on");
            assert_eq!(row["evaluation"]["first"]["target"], "living");
        }
    }
    let view = status(&mut h).await?;
    assert_eq!(view.saved_requests as usize, cases.len());
    assert_eq!(view.retained, 0);
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn synthetic_signal_trials_stay_on_the_authorized_page_and_never_grant_a_turn() -> Result {
    use nexa_household::Clock;
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    h.clock.advance(3);
    let now = u64::try_from(h.clock.now())?;
    let energy = 4_096_u64.pow(2) * 1280;
    h.capture
        .send(Ok(v1::AudioUtterance {
            utterance_id: "synthetic-view".into(),
            room_id: "living".into(),
            capture_epoch: 1,
            captured_at_unix_ms: now,
            audio_start_bound_unix_ms: now - 80,
            kind: Kind::Command.into(),
            sample_rate: 16_000,
            pcm_f32le: 0.125_f32.to_le_bytes().repeat(1280),
            wake_score: 0.98,
            rms: 0.125,
            channels: Some(v1::ChannelComparison {
                live_channel: Some(0),
                voice_frames: 1,
                background_frames: 0,
                energy: vec![energy; 2],
                voice_energy: vec![energy; 2],
                background_energy: vec![0; 2],
                clipped_samples: vec![0; 2],
                zero_frames: vec![0; 2],
            }),
            ..Default::default()
        }))
        .await?;
    rejected(&mut events, "synthetic-view").await?;
    for expected in [
        SttMode::Command,
        SttMode::Ambient,
        SttMode::Review,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
    ] {
        let seen = tokio::time::timeout(Duration::from_secs(9), h.modes.recv()).await?;
        assert_eq!(seen, Some(expected));
    }
    let result = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let page = rows(&mut h, &revision).await?;
            if ["neutral", "peak", "hp100"].iter().all(|key| {
                matches!(
                    page[0]["signal_trials"][key]["status"].as_str(),
                    Some("done" | "unavailable")
                )
            }) {
                break Result::<Value>::Ok(page);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    let row = &result[0];
    assert_eq!(row["admitted"], false);
    assert_eq!(row["text"], "Una frase sin nombre");
    for (profile, intent) in [
        ("neutral", "light_on"),
        ("peak", "light_off"),
        ("hp100", "room_on"),
    ] {
        assert_eq!(row["signal_trials"][profile]["status"], "done", "{profile}");
        assert_eq!(
            row["signal_trials"][profile]["guess"]["intent"], intent,
            "{profile}"
        );
    }
    assert!(h.tail.requests.lock().await.is_empty());
    private_review::private_mode(&mut h, false).await?;
    assert!(rows(&mut h, &revision).await.is_err());
    assert_eq!(status(&mut h).await?.saved_requests, 0);
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn private_conversations_and_secondary_reads_stay_in_the_archive() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(3);
    h.utterance("three", "__private__", Kind::Command).await?;
    rejected(&mut events, "three").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    ambient(&h, "speech", "un tramo de prueba").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Ambient);
    let view = tokio::time::timeout(Duration::from_secs(18), async {
        loop {
            let current = status(&mut h).await?;
            if current.comparison_completed == 2 {
                break Result::<v1::CommandReviewStatus>::Ok(current);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await??;
    assert_eq!(
        (view.saved_requests, view.saved_segments, view.rechecked),
        (1, 1, 2)
    );
    for mode in [
        SttMode::Ambient,
        SttMode::Ambient,
        SttMode::Review,
        SttMode::Review,
    ] {
        assert_eq!(receive(&mut h.modes).await?, mode);
    }
    let page = rows(&mut h, &view.revision).await?;
    assert_eq!(page[0]["kind"], "conversation");
    assert!(page[0]["evaluation"].get("primary_status").is_none());
    assert_eq!(page[0]["text"], "un tramo de prueba");
    assert_eq!(page[1]["admitted"], false);
    let evaluation = &page[1]["evaluation"];
    assert_eq!(evaluation["first"]["named"], false);
    assert_eq!(evaluation["second"]["intent"], "yellow");
    assert_eq!(evaluation["third"]["intent"], "light_off");
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn pausing_cancels_pending_reads_and_reconnect_cannot_redeliver() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    h.clock.advance(4);
    h.utterance("blocked", "__stall_transcription__", Kind::Command)
        .await?;
    rejected(&mut events, "blocked").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    ambient(&h, "old-talk", "__stall_transcription__").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Ambient);
    ambient(&h, "queued-talk", "Nexa, apagá la luz").await?;
    for id in ["queued", "full"] {
        h.utterance(id, "Nexa, prendé la luz", Kind::Command)
            .await?;
        rejected(&mut events, id).await?;
    }
    let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
    assert!(detail.split("; ").any(|f| f == "queue_full=1"), "{detail}");
    let page = rows(&mut h, &revision).await?;
    assert_eq!(page[0]["evaluation"]["primary_status"], "skipped");
    for index in [1, 2] {
        assert_eq!(page[index]["evaluation"]["primary_status"], "pending");
        assert_eq!(page[index]["admitted"], false);
    }
    assert!(h.modes.try_recv().is_err());
    private_review::private_mode(&mut h, false).await?;
    assert!(rows(&mut h, &revision).await.is_err());
    h.utterance("guest", "Nexa, prendé la luz", Kind::Command)
        .await?;
    rejected(&mut events, "guest").await?;
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(4);
    h.interrupt_and_stall_audio().await?;
    // The same opaque ID must be refused across reconnect, consent and room.
    h.capture_from(
        "hall",
        "queued",
        "Nexa, apagá la luz",
        Kind::Command,
        0.99,
        "",
    )
    .await?;
    h.utterance("fresh", "Nexa, apagá la luz", Kind::Command)
        .await?;
    rejected(&mut events, "fresh").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
    assert!(
        detail.split("; ").any(|f| f == "duplicate_captures=1"),
        "{detail}"
    );
    let view = status(&mut h).await?;
    assert_ne!(view.revision, revision);
    assert_eq!((view.saved_requests, view.saved_segments), (1, 0));
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn transcription_timeout_can_never_produce_a_public_failure_receipt() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(3);
    h.utterance("timeout", "__stall_transcription__", Kind::Command)
        .await?;
    rejected(&mut events, "timeout").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let revision = status(&mut h).await?.revision;
    let reading = rows(&mut h, &revision).await?;
    assert_eq!(reading[0]["evaluation"]["primary_status"], "pending");
    tokio::time::sleep(Duration::from_secs(11)).await;
    let reading = rows(&mut h, &revision).await?;
    assert_eq!(reading[0]["evaluation"]["primary_status"], "timeout");
    assert!(reading[0]["text"].is_null() && reading[0]["evaluation"]["first"].is_null());
    // A secondary read may already be scheduled. Revoke it before checking
    // that a new primary can use the lane vacated by the timed-out first pass.
    private_review::private_mode(&mut h, false).await?;
    while let Ok(mode) = h.modes.try_recv() {
        assert_ne!(mode, SttMode::Command);
    }
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(3);
    h.utterance("recovered", "Nexa, prendé la luz", Kind::Command)
        .await?;
    rejected(&mut events, "recovered").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn private_first_read_distinguishes_blank_success_from_rpc_failure() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(3);
    let revision = status(&mut h).await?.revision;
    h.capture_scripted(
        v1::AudioUtterance {
            room_id: "living".into(),
            utterance_id: "blank".into(),
            kind: Kind::Command.into(),
            wake_score: 0.99,
            ..Default::default()
        },
        1280,
        vec![v1::TranscribeResponse {
            text: "  ".into(),
            ..Default::default()
        }],
    )
    .await?;
    rejected(&mut events, "blank").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    // An exhausted synthetic script returns a gRPC unavailable status.
    h.utterance("error", "Nexa, apagá la luz", Kind::Command)
        .await?;
    rejected(&mut events, "error").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let page = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let page = rows(&mut h, &revision).await?;
            if page[0]["evaluation"]["primary_status"] != "pending" {
                break Result::<Value>::Ok(page);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    assert_eq!(page[0]["evaluation"]["primary_status"], "failed");
    assert_eq!(page[1]["evaluation"]["primary_status"], "empty");
    for i in [0, 1] {
        assert!(page[i]["text"].is_null() && page[i]["evaluation"]["first"].is_null());
        assert_eq!(page[i]["admitted"], false);
    }
    assert!(!page.to_string().contains("synthetic command inference"));
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn rehearsal_erasure_removes_the_target_and_cancels_pending_primary_reads() -> Result {
    let (mut h, ha, llm, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(3);
    let revision = status(&mut h).await?.revision;
    h.utterance("erase", "__stall_transcription__", Kind::Command)
        .await?;
    rejected(&mut events, "erase").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    h.utterance("waiting", "Nexa, apagá la luz", Kind::Command)
        .await?;
    rejected(&mut events, "waiting").await?;
    h.client
        .mutate_memory_item(v1::MemoryMutationRequest {
            actor: Some(reviewer()),
            operation: "erase_conversation".into(),
            target_id: "erase".into(),
            payload_json: String::new(),
        })
        .await?;
    let fence = tokio::time::timeout(Duration::from_secs(3), events.message())
        .await??
        .ok_or("event stream closed")?;
    assert_eq!(fence.kind(), Event::ErasureFence);
    assert_eq!(fence.conversation_id, "erase");
    assert_eq!(
        serde_json::from_str::<Value>(&fence.payload_json)?,
        json!({"erasure_id":"erased"})
    );
    let page = rows(&mut h, &revision).await?;
    assert_eq!(page.as_array().map(Vec::len), Some(1));
    assert_eq!(page[0]["evaluation"]["primary_status"], "cancelled");
    assert!(page[0]["text"].is_null());
    assert!(h.modes.try_recv().is_err());
    h.utterance("erase", "Nexa, prendé la luz", Kind::Command)
        .await?;
    h.utterance("barrier", "Nexa, ¿qué hora es?", Kind::Command)
        .await?;
    rejected(&mut events, "barrier").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let page = rows(&mut h, &revision).await?;
    assert_eq!(page.as_array().map(Vec::len), Some(2));
    assert_eq!(page[1]["evaluation"]["primary_status"], "cancelled");
    assert!(page[1]["text"].is_null());
    quiet(h, ha, llm, events).await
}
