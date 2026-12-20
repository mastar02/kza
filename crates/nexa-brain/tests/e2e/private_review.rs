//! A deliberately command-shaped second transcript must never route, invoke
//! an action or populate the profile/memory service.
use super::*;
use std::sync::atomic::Ordering;

fn operator() -> v1::ActorContext {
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
            actor: Some(operator()),
        })
        .await?
        .into_inner())
}

pub(super) async fn private_mode(h: &mut Harness, enable: bool) -> Result {
    let expected_revision = status(h).await?.revision;
    let changed = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: Some(operator()),
            enabled: Some(enable),
            consent_confirmed: enable,
            conversation_consent_confirmed: enable,
            expected_revision,
        })
        .await?
        .into_inner();
    assert!(changed.private_mode && changed.enabled == enable);
    Ok(())
}

fn query(revision: &str, room: &str) -> v1::VoiceCaptureQueryRequest {
    v1::VoiceCaptureQueryRequest {
        actor: Some(operator()),
        query_json: json!({"view":"private_review","revision":revision,"room_id":room,"before":0})
            .to_string(),
    }
}

// Parallel UDS fixtures have independent Brain instances in one process.
// Respect the two global workers in control/memory.rs. Coordinate the
// readers, never retry a denial or alter the service's resource limit.
pub(super) async fn fetch(
    h: &mut Harness,
    request: v1::VoiceCaptureQueryRequest,
) -> std::result::Result<v1::VoiceCaptureQueryResponse, Box<tonic::Status>> {
    static READERS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
    let _slot = READERS
        .acquire()
        .await
        .map_err(|_| tonic::Status::internal("test readers closed"))?;
    Ok(h.client.query_voice_captures(request).await?.into_inner())
}

async fn acoustic_query(
    h: &mut Harness,
    revision: &str,
    live: &Value,
    talk: &Value,
) -> Result<v1::VoiceCaptureQueryRequest> {
    let mut v: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests-v2/voice_lab/acoustic_only_wire.json"
    )))?;
    let mut request = query(revision, "living");
    v["request"]["revision"] = json!(revision);
    request.query_json = v["request"].to_string();

    for permission in [
        P::AdminManage,
        P::ConversationsRead,
        P::VoicesRead,
        P::VoicesReview,
    ] {
        let mut denied = request.clone();
        denied
            .actor
            .as_mut()
            .ok_or("missing actor")?
            .permissions
            .retain(|p| *p != permission as i32);
        assert_eq!(
            fetch(h, denied).await.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );
    }
    // Both rooms have real rows in this synthetic archive. Changing the filter
    // on the same connection must not reuse another room's previous result.
    let command = &live["rows"][0];
    let conversation = &talk["rows"][0];
    assert_ne!(command["index"], conversation["index"]);
    let absent = json!({"trial_state":"absent","trial_signal":"none","trial_margin":"unknown"});
    for _ in 0..2 {
        for (room, kind, full) in [
            ("living", "command", command),
            ("escritorio", "conversation", conversation),
        ] {
            let mut scoped = request.clone();
            v["request"]["room_id"] = json!(room);
            scoped.query_json = v["request"].to_string();
            let reply = fetch(h, scoped).await?;
            let body: Value = serde_json::from_str(&reply.payload_json)?;
            // Reject even a duplicate key carrying text before a safe value.
            assert_eq!(reply.payload_json, body.to_string());
            let index = full["index"]
                .as_u64()
                .filter(|n| *n > 0)
                .ok_or("invalid index")?;
            let at = full["at_ms"].as_u64().ok_or("missing capture time")?;
            let expires = body["rows"][0]["expires_at"]
                .as_u64()
                .ok_or("missing deadline")?;
            // The monotonic deadline still advances while the test wall clock is fixed.
            assert!(expires > at / 1000 && expires <= at / 1000 + 86_400);
            assert_eq!(
                body,
                json!({"rows":[{
                    "room_id":room,"kind":kind,"index":index,"at_ms":at,
                    "expires_at":expires,"older":false,"channel_contrast":"missing",
                    "rounding_contrast":"missing",
                    "pair_available":false,"trial_coverage":[absent,absent,absent,absent]
                }]})
            );
        }
    }
    Ok(request)
}

pub(super) async fn assert_closed(h: &mut Harness, revision: &str) {
    assert_eq!(
        fetch(h, query(revision, "living"))
            .await
            .err()
            .map(|e| e.code()),
        Some(Code::FailedPrecondition)
    );
}

pub(super) async fn page(h: &mut Harness, revision: &str, room: &str) -> Result<Value> {
    let doc = fetch(h, query(revision, room)).await?;
    Ok(serde_json::from_str(&doc.payload_json)?)
}

#[tokio::test]
async fn local_speech_attempts_anonymous_conversations_and_guest_pause_across_uds() -> Result {
    let ha = MockServer::start().await;
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.memory.ambient_enabled = true;
            cfg.ha_controls.entities.insert(
                "light.grupo_living".into(),
                vec!["turn_on".into(), "rgb_color".into()],
            );
        },
        true,
    )
    .await?;
    h.ambient_ready.store(true, Ordering::SeqCst);
    let initial = status(&mut h).await?;
    let enable = v1::SetCommandReviewRequest {
        actor: Some(operator()),
        enabled: Some(true),
        consent_confirmed: true,
        conversation_consent_confirmed: true,
        expected_revision: initial.revision.clone(),
    };
    let admin = Some(actor(Role::Operator, &[P::AdminManage]));
    assert_eq!(
        h.client
            .set_command_review(v1::SetCommandReviewRequest {
                actor: admin.clone(),
                ..enable.clone()
            })
            .await
            .err()
            .map(|e| e.code()),
        Some(Code::PermissionDenied)
    );
    let no_ambient = actor(
        Role::Operator,
        &[
            P::AdminManage,
            P::VoicesRead,
            P::VoicesReview,
            P::ConversationsRead,
        ],
    );
    assert_eq!(
        h.client
            .set_command_review(v1::SetCommandReviewRequest {
                actor: Some(no_ambient),
                ..enable.clone()
            })
            .await
            .err()
            .map(|e| e.code()),
        Some(Code::PermissionDenied)
    );
    let active = h
        .client
        .set_command_review(enable.clone())
        .await?
        .into_inner();
    assert!(active.enabled && active.private_mode);
    // A direct call before shutdown must not arm the next process or
    // revoke the current consent window.
    h.brain.finish_clean_shutdown().await;
    let still_active = status(&mut h).await?;
    assert!(still_active.enabled && still_active.revision == active.revision);
    h.clock.advance(3);
    let request = query(&active.revision, "living");
    assert_eq!(
        fetch(
            &mut h,
            v1::VoiceCaptureQueryRequest {
                actor: Some(actor(
                    Role::Operator,
                    &[P::VoicesRead, P::VoicesReview, P::AdminManage]
                )),
                ..request.clone()
            }
        )
        .await
        .err()
        .map(|e| e.code()),
        Some(Code::PermissionDenied)
    );
    assert_eq!(
        fetch(&mut h, query(&active.revision, "unknown"))
            .await
            .err()
            .map(|e| e.code()),
        Some(Code::InvalidArgument)
    );
    let denied = v1::AudioUtterance {
        room_id: "living".into(),
        utterance_id: "weak-private".into(),
        kind: Kind::Command.into(),
        wake_score: 0.49,
        uncontested_wake: true,
        ..Default::default()
    };
    h.capture_clip("__private__", denied).await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let ambient = |id: &str| v1::AudioUtterance {
        room_id: "escritorio".into(),
        utterance_id: id.into(),
        kind: Kind::Ambient.into(),
        capture_epoch: 3,
        speech_ratio: 0.94,
        ..Default::default()
    };
    h.capture_clip("un tramo de prueba", ambient("private-talk"))
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Ambient);
    h.capture_clip(
        "seguimiento fuera de ventana",
        v1::AudioUtterance {
            room_id: "hall".into(),
            utterance_id: "unclaimed".into(),
            kind: Kind::FollowUp.into(),
            ..Default::default()
        },
    )
    .await?;
    let checked = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let current = status(&mut h).await?;
            if current.rechecked == 3 && current.comparison_completed == 3 {
                break Ok::<_, Box<dyn std::error::Error + Send + Sync>>(current);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await??;
    assert_eq!(
        (
            checked.saved_requests,
            checked.saved_segments,
            checked.retained
        ),
        (2, 1, 0)
    );
    assert_eq!((checked.archive_sessions, checked.voice_uncertain), (1, 0));
    assert_eq!(checked.recheck_changed, 1);
    assert_eq!(checked.comparison_changed, 1);
    assert_eq!(checked.comparison_failed, 0);
    assert_eq!(checked.possible_wake_misses, 0);
    for _ in 0..3 {
        assert_eq!(receive(&mut h.modes).await?, SttMode::Ambient);
    }
    for _ in 0..3 {
        assert_eq!(receive(&mut h.modes).await?, SttMode::Review);
    }
    assert!(h.modes.try_recv().is_err());
    let live = page(&mut h, &active.revision, "living").await?;
    assert_eq!(live["rows"][0]["text"], "Una frase sin nombre");
    assert_eq!(live["rows"][0]["alternative"], "Nexa, poné la luz amarilla");
    assert_eq!(live["rows"][0]["admitted"], false);
    let evaluation = &live["rows"][0]["evaluation"];
    assert_eq!(evaluation["text"], "Nexa, apagá la luz");
    assert_eq!(evaluation["status"], "done");
    assert_eq!(evaluation["changed"], true);
    assert_eq!(evaluation["first"]["named"], false);
    assert_eq!(evaluation["second"]["intent"], "yellow");
    assert_eq!(evaluation["third"]["intent"], "light_off");
    assert_eq!(evaluation["third"]["target"], "living");
    let talk = page(&mut h, &active.revision, "escritorio").await?;
    assert_eq!(talk["rows"][0]["voice"], 1);
    assert_eq!(talk["rows"][0]["text"], "un tramo de prueba");
    assert!(!talk.to_string().contains("amarilla"));
    let acoustic = acoustic_query(&mut h, &active.revision, &live, &talk).await?;
    assert_eq!(status(&mut h).await?, checked);
    assert!(h.modes.try_recv().is_err());
    h.clock.advance(2);
    h.capture_clip("sin etiqueta de prueba", ambient("encoder-down"))
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Ambient);
    let unknown = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let current = status(&mut h).await?;
            if current.saved_segments == 2 {
                break Ok::<_, Box<dyn std::error::Error + Send + Sync>>(current);
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await??;
    assert_eq!((unknown.archive_sessions, unknown.voice_uncertain), (1, 1));
    let updated = page(&mut h, &active.revision, "escritorio").await?;
    assert_eq!(updated["rows"][0]["text"], "sin etiqueta de prueba");
    assert!(updated["rows"][0]["voice"].is_null());
    assert_eq!(updated["rows"][0]["session"], updated["rows"][1]["session"]);
    let skipped = page(&mut h, &active.revision, "hall").await?;
    assert!(skipped["rows"][0]["text"].is_null());
    assert_eq!(
        skipped["rows"][0]["alternative"],
        "seguimiento fuera de ventana"
    );
    assert!(h.observations.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    assert!(
        ha.received_requests()
            .await
            .ok_or("missing requests")?
            .iter()
            .all(|r| r.method.as_str() != "POST")
    );
    let paused = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: admin,
            enabled: Some(false),
            ..Default::default()
        })
        .await?
        .into_inner();
    assert!(!paused.enabled && paused.private_mode && !paused.persistence_failed);
    assert_eq!(
        fetch(&mut h, acoustic).await.err().map(|s| s.code()),
        Some(Code::FailedPrecondition)
    );
    assert_eq!(paused.comparison_completed, 0);
    assert_eq!(paused.comparison_changed, 0);
    assert_eq!(paused.possible_wake_misses, 0);
    assert_eq!(
        (
            paused.saved_requests,
            paused.saved_segments,
            paused.retained
        ),
        (0, 0, 0)
    );
    assert_eq!(
        fetch(&mut h, request).await.err().map(|e| e.code()),
        Some(Code::FailedPrecondition)
    );
    assert!(h.client.set_command_review(enable.clone()).await.is_err());
    assert!(
        h.client
            .set_command_review(v1::SetCommandReviewRequest {
                conversation_consent_confirmed: false,
                expected_revision: paused.revision.clone(),
                ..enable.clone()
            })
            .await
            .is_err()
    );
    h.capture_clip("tramo en visitas", ambient("guest-talk"))
        .await?;
    // A following command is an ordering barrier in the same subscription.
    // During guest mode it remains live but leaves no review copy.
    h.capture_clip(
        "__private__",
        v1::AudioUtterance {
            room_id: "escritorio".into(),
            utterance_id: "guest-command".into(),
            kind: Kind::Command.into(),
            wake_score: 0.49,
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let guests = status(&mut h).await?;
    assert_eq!(
        (
            guests.saved_requests,
            guests.saved_segments,
            guests.retained
        ),
        (0, 0, 0)
    );
    assert!(h.observations.try_recv().is_err());
    let resumed = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            expected_revision: paused.revision,
            ..enable
        })
        .await?
        .into_inner();
    assert!(resumed.enabled && resumed.private_mode);
    assert_eq!(
        page(&mut h, &resumed.revision, "escritorio").await?["rows"],
        json!([])
    );
    Ok(())
}

#[tokio::test]
async fn private_and_guest_chat_require_a_name_and_skip_legacy_identity() -> Result {
    // The switch is cached once per process. Re-exec exactly this case
    // with isolated environment, never mutate another test's diagnostics.
    const FLAG: &str = "NEXA_DEBUG_VOICE_TRANSCRIPTS";
    if std::env::var(FLAG).as_deref() != Ok("1") {
        let exe = std::env::current_exe()?;
        let result = tokio::task::spawn_blocking(move || {
            std::process::Command::new(exe)
                .env(FLAG, "1")
                .args(["--exact", "private_review::private_and_guest_chat_require_a_name_and_skip_legacy_identity", "--test-threads=1"])
                .output()
        }).await??;
        assert!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "{result:?}"
        );
        return Ok(());
    }
    // Count events on this single-threaded runtime without reading fields.
    use std::sync::{Arc, atomic::AtomicUsize};
    use tracing_subscriber::{Layer, prelude::*};
    struct DebugEvents(Arc<AtomicUsize>);
    impl<S: tracing::Subscriber> Layer<S> for DebugEvents {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if event.metadata().fields().field("debug_voice").is_some() {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    let logs = Arc::new(AtomicUsize::new(0));
    let subscriber = tracing_subscriber::registry().with(DebugEvents(logs.clone()));
    let _scope = tracing::subscriber::set_default(subscriber);
    let mut h = Harness::start(
        |cfg| {
            cfg.core.memory.enabled = true;
            cfg.core.memory.ambient_enabled = true;
        },
        false,
    )
    .await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner();
    h.ambient_ready.store(true, Ordering::SeqCst);
    let identity_queries = h.identity_queries.clone();
    let mut lookups = 0;
    let mut logged = 0;
    for mode in ["legacy", "private", "guests"] {
        if mode != "legacy" {
            private_mode(&mut h, mode == "private").await?;
        }
        for (tag, phrase) in [
            ("ambient", "El mantel amarillo queda en el escritorio."),
            ("shadow", "El mantel amarillo queda en el escritorio."),
            ("mention", "Ayer Nexa hablaba de los trenes."),
            ("addressed", "¡Nexa! Contame algo sobre trenes."),
            ("followup", "Contame algo más sobre los trenes."),
            ("time", "¿Qué hora es?"),
            ("state", "¿Cómo está la luz del escritorio?"),
            ("weak-state", "¿Cómo está la luz del escritorio?"),
            ("switch", "Prendé la luz del escritorio."),
            ("indirect", "Está oscuro."),
            ("request", "¿Podrías prenderme la luz del escritorio?"),
        ] {
            let id = format!("{mode}-{tag}");
            let (kind, score) = match tag {
                "followup" => (Kind::FollowUp, 0.0),
                "weak-state" => (Kind::Command, 0.596),
                "shadow" => (Kind::Command, 0.70),
                _ => (Kind::Command, 0.95),
            };
            h.clock.advance(if tag == "followup" { 1 } else { 10 });
            h.capture_clip(
                phrase,
                v1::AudioUtterance {
                    utterance_id: id.clone(),
                    room_id: "escritorio".into(),
                    kind: kind.into(),
                    wake_score: score,
                    parakeet_shadow_text: if tag == "shadow" {
                        phrase.into()
                    } else {
                        String::new()
                    },
                    uncontested_wake: true,
                    ..Default::default()
                },
            )
            .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            let allowed = mode == "legacy"
                || !matches!(
                    tag,
                    "ambient" | "shadow" | "mention" | "switch" | "indirect" | "request"
                );
            if tag == "weak-state" {
                assert_eq!(turn["reason"], "acoustic_state_query", "{id} {turn}");
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            }
            assert_eq!(turn["admitted"], allowed, "{id} {turn}");
            if allowed {
                let _ = receive(&mut h.spoken).await?;
                h.playback().await?;
                loop {
                    let tts: Value = serde_json::from_str(
                        &event(&mut events, Event::Tts, &id).await?.payload_json,
                    )?;
                    if tts["status"] == "completed" {
                        break;
                    }
                }
            } else {
                assert_eq!(turn["reason"], "unverified_wake");
                assert_eq!(turn["wake_gate"], "missing_initial_name");
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
                assert!(h.spoken.try_recv().is_err());
            }
            // Only the old free-form path consults profiles. The last
            // request of each mode completes playback after the rejected
            // clips. Cumulative counters also catch late calls on shutdown.
            if mode == "legacy"
                && matches!(
                    tag,
                    "ambient"
                        | "shadow"
                        | "mention"
                        | "addressed"
                        | "followup"
                        | "indirect"
                        | "request"
                )
            {
                lookups += 1;
            }
            assert_eq!(
                identity_queries.load(Ordering::SeqCst),
                lookups,
                "{id} {turn}"
            );
            let count = logs.load(Ordering::SeqCst);
            if mode == "legacy" && tag != "weak-state" {
                assert!(count > logged, "{id}");
                logged = count;
            } else {
                assert_eq!(count, logged, "{id}");
            }
        }
        let info = status(&mut h).await?;
        assert_eq!(info.saved_requests > 0, mode == "private", "{mode}");
    }
    h.stop().await?;
    assert_eq!(identity_queries.load(Ordering::SeqCst), lookups);
    assert_eq!(logs.load(Ordering::SeqCst), logged);
    Ok(())
}
