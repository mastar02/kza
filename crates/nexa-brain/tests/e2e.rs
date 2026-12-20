#[path = "e2e/bright_limits.rs"]
mod bright_limits;
#[path = "e2e/ft119.rs"]
mod ft119;
#[path = "e2e/light_color.rs"]
mod light_color;
#[path = "e2e/light_followup.rs"]
mod light_followup;
#[path = "e2e/playback_stop.rs"]
mod playback_stop;
#[path = "e2e/pre_release.rs"]
mod pre_release;
#[path = "e2e/private_review.rs"]
mod private_review;
#[path = "e2e/resilience.rs"]
mod resilience;
#[path = "e2e/room_lighting.rs"]
mod room_lighting;
#[path = "e2e/spoken_contract.rs"]
mod spoken_contract;
mod support;
#[path = "e2e/voice_admission.rs"]
mod voice_admission;
#[path = "e2e/voice_evaluation.rs"]
mod voice_evaluation;

use std::{os::unix::fs::PermissionsExt, time::Duration};

use nexa_brain::control::ACTOR_METADATA;
use nexa_proto::v1::{
    self as v1, LiveEventKind as Event, Permission as P, Role, SttMode, UtteranceKind as Kind,
};
use prost::Message;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tonic::{Code, Request, metadata::MetadataValue};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

use support::{Harness, Result, actor, event, receive};

#[tokio::test]
async fn command_compound_security_and_control_permissions() -> Result {
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .and(header("authorization", "Bearer ha-test-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id": "light.grupo_living", "state": "off", "attributes": {}
        })))
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .and(header("authorization", "Bearer ha-test-token"))
        .and(body_json(json!({"entity_id": "light.grupo_living"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_off"))
        .and(body_json(json!({"entity_id": "light.grupo_living"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&ha)
        .await;
    let mut h = Harness::start(|cfg| cfg.core.home_assistant.url = ha.uri(), true).await?;
    let permissions = actor(
        Role::Operator,
        &[
            P::HomeRead,
            P::ConversationsRead,
            P::DiagnosticsRead,
            P::AdminManage,
        ],
    );
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(permissions.clone()),
        })
        .await?
        .into_inner();

    h.utterance("action", "Nexa, prendé la luz", Kind::Command)
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    let chunks = h.playback().await?;
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].pcm_f32le, 0.25_f32.to_le_bytes());
    assert_eq!(chunks[0].barge_in_token, chunks[1].barge_in_token);
    let routed = event(&mut events, Event::Turn, "action").await?;
    assert_eq!(
        serde_json::from_str::<Value>(&routed.payload_json)?["path"],
        "PATH_TYPE_FAST_DOMOTICS"
    );
    let _ = event(&mut events, Event::Tts, "action").await?;

    h.utterance(
        "compound",
        "Apagá la luz y cerrá la puerta con llave",
        Kind::Command,
    )
    .await?;
    let response = receive(&mut h.spoken).await?;
    assert!(response.contains("Mandé la orden."), "{response}");
    assert!(response.contains("cerraduras"), "{response}");
    let _ = h.playback().await?;
    let compound = event(&mut events, Event::Turn, "compound").await?;
    assert_eq!(
        serde_json::from_str::<Value>(&compound.payload_json)?["path"],
        "PATH_TYPE_COMPOUND"
    );

    h.utterance("alarm", "Activá la alarma de seguridad", Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("cerraduras"));
    let _ = h.playback().await?;

    let write = v1::HomeActionRequest {
        request_id: "missing".into(),
        entity_id: "light.grupo_living".into(),
        operation: "turn_on".into(),
        ..v1::HomeActionRequest::default()
    };
    let failure = h
        .client
        .execute_home_action(write.clone())
        .await
        .err()
        .ok_or("missing actor was allowed")?;
    assert_eq!(failure.code(), Code::Unauthenticated);
    let failure = h
        .client
        .execute_home_action(v1::HomeActionRequest {
            actor: Some(permissions.clone()),
            ..write.clone()
        })
        .await
        .err()
        .ok_or("missing HomeControl was allowed")?;
    assert_eq!(failure.code(), Code::PermissionDenied);
    let failure = h
        .client
        .execute_home_action(v1::HomeActionRequest {
            actor: Some(actor(Role::Evaluator, &[P::EvaluationRead, P::HomeControl])),
            ..write
        })
        .await
        .err()
        .ok_or("evaluator claimed HomeControl")?;
    assert_eq!(failure.code(), Code::PermissionDenied);
    assert_eq!(
        h.client
            .get_cloud_consent(v1::Empty {})
            .await
            .err()
            .ok_or("missing metadata was allowed")?
            .code(),
        Code::Unauthenticated
    );

    h.client
        .mutate_memory_item(v1::MemoryMutationRequest {
            actor: Some(permissions.clone()),
            operation: "erase_conversation".into(),
            target_id: "action".into(),
            payload_json: String::new(),
        })
        .await?;
    let _ = event(&mut events, Event::ErasureFence, "action").await?;
    let conversations = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(permissions),
            ..v1::ListConversationsRequest::default()
        })
        .await?
        .into_inner();
    assert!(!conversations.payload_json.contains("\"action\""));

    let posts = ha
        .received_requests()
        .await
        .ok_or("wiremock recording disabled")?
        .into_iter()
        .filter(|request| request.method == wiremock::http::Method::POST)
        .collect::<Vec<_>>();
    assert_eq!(posts.len(), 2, "{posts:?}");
    let socket = h.config.core.paths.runtime_dir.join("brain.sock");
    assert_eq!(
        std::fs::metadata(&socket)?.permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        std::fs::metadata(&h.config.core.paths.runtime_dir)?
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    drop(events);
    h.stop().await
}

#[tokio::test]
async fn startup_honors_persisted_cloud_withdrawal_in_either_layout() -> Result {
    for marker in [
        "cloud-consent-withdrawn",
        "household/cloud-consent-withdrawn",
    ] {
        let data = tempfile::tempdir()?;
        std::fs::create_dir(data.path().join("household"))?;
        std::fs::write(data.path().join(marker), "123")?;
        let mut h = Harness::start(
            |cfg| {
                cfg.core.paths.data_dir = data.path().into();
                cfg.core.llm.cloud_consent = true;
            },
            false,
        )
        .await?;
        let mut request = Request::new(v1::Empty {});
        request.metadata_mut().insert_bin(
            ACTOR_METADATA,
            MetadataValue::from_bytes(
                &actor(Role::Operator, &[P::DiagnosticsRead]).encode_to_vec(),
            ),
        );
        let status = h.client.get_cloud_consent(request).await?.into_inner();
        assert!(status.withdrawn_latched && !status.consent_granted);
        assert_eq!(status.updated_at_unix_ms, 123);
        h.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn streaming_barge_in_and_irreversible_cloud_withdrawal() -> Result {
    exercise_stream_interruption(true).await
}

#[tokio::test]
async fn a_native_continuation_can_interrupt_the_current_stream_with_the_right_parent() -> Result {
    exercise_stream_interruption(false).await
}

async fn exercise_stream_interruption(rejected_intervening_wake: bool) -> Result {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let addr = listener.local_addr()?;
    let cloud = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&cloud)
        .await;
    let (disconnected, closed) = tokio::sync::oneshot::channel();
    let (retried, tried) = tokio::sync::oneshot::channel();
    let backend = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await?;
        // Read the complete POST body so the next read reflects cancellation.
        read_http_request(&mut socket).await?;
        socket.write_all(concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Esta oración llega antes de que termine el modelo.\"}}]}\n\n"
        ).as_bytes()).await?;
        let mut byte = [0];
        let result = socket.read(&mut byte).await;
        assert!(matches!(result, Ok(0)) || result.is_err());
        let _ = disconnected.send(());
        let (mut socket, _) = listener.accept().await?;
        read_http_request(&mut socket).await?;
        socket.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await?;
        let _ = retried.send(());
        Ok::<_, std::io::Error>(())
    });
    let mut h = Harness::start(
        |cfg| {
            cfg.core.llm.fast_router_url = format!("http://{addr}/v1");
            cfg.core.llm.cloud_gateway_url = format!("{}/v1", cloud.uri());
            cfg.core.llm.cloud_consent = true;
        },
        false,
    )
    .await?;
    let operator = actor(
        Role::Operator,
        &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
    );
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator.clone()),
        })
        .await?
        .into_inner();

    h.utterance("stream", "Por qué es azul el cielo", Kind::Command)
        .await?;
    let query = receive(&mut h.queries).await?;
    assert!(query.include_shared && query.owner_user_id.is_empty());
    let first = receive(&mut h.played).await?;
    assert!(!first.is_final);
    assert!(
        receive(&mut h.spoken)
            .await?
            .contains("antes de que termine")
    );
    if rejected_intervening_wake {
        // A false wake during a streaming reply must not steal the zone or leak text.
        h.utterance_with_evidence("noise", "prendé la luz", Kind::Command, 0.55, "")
            .await?;
        let missed = event(&mut events, Event::Turn, "noise").await?;
        let outcome: Value = serde_json::from_str(&missed.payload_json)?;
        assert_eq!(outcome["admitted"], false);
        assert_eq!(outcome["reason"], "unverified_wake");
        assert!(outcome["transcript"].is_null() && outcome["normalized"].is_null());
        assert!(h.cancelled.try_recv().is_err());
        for (id, kind, text) in [
            (
                "busy-question",
                Kind::Command,
                "Cómo está la luz del escritorio",
            ),
            (
                "busy-recovered",
                Kind::RecoveredCommand,
                "Nexa, prendé la luz del living",
            ),
        ] {
            h.utterance_with_evidence(id, text, kind, 0.81, "").await?;
            let payload: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
            assert_eq!(payload["admitted"], false, "{id}");
            assert_eq!(payload["reason"], "busy_recovery", "{id}");
            assert!(payload["transcript"].is_null() && payload["normalized"].is_null());
            assert!(h.cancelled.try_recv().is_err());
        }
        let conversations = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(operator.clone()),
                ..Default::default()
            })
            .await?
            .into_inner();
        assert!(!conversations.payload_json.contains("noise"));
        assert!(conversations.payload_json.contains("stream"));
        let health = h.client.get_health(v1::Empty {}).await?.into_inner();
        assert!(health.detail.contains("unverified_wake=1"));
        // A continuation of a rejected detection cannot steal the still
        // speaking turn. A fresh, verified wake can interrupt immediately.
        h.utterance("stale", "Qué hora es", Kind::FollowUp).await?;
        wait_for_expired_followup(&mut h).await?;
        assert!(h.cancelled.try_recv().is_err());
        h.utterance("barge", "Nexa, qué hora es", Kind::Command)
            .await?;
    } else {
        h.utterance("barge", "Qué hora es", Kind::FollowUp).await?;
    }
    let barge: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, "barge").await?.payload_json)?;
    assert_eq!(barge["admitted"], true);
    let cancelled = receive(&mut h.cancelled).await?;
    assert_eq!(cancelled.barge_in_token, first.barge_in_token);
    tokio::time::timeout(Duration::from_secs(5), closed).await??;
    let after = h.playback().await?;
    assert!(
        after
            .iter()
            .all(|chunk| chunk.barge_in_token != first.barge_in_token)
    );
    assert!(receive(&mut h.spoken).await?.contains("Son las"));

    let withdrawn = h
        .client
        .withdraw_cloud_consent(v1::WithdrawCloudConsentRequest {
            actor: Some(operator.clone()),
        })
        .await?
        .into_inner();
    assert!(!withdrawn.consent_granted && withdrawn.withdrawn_latched);
    assert!(
        event(&mut events, Event::Cooldown, "")
            .await?
            .payload_json
            .contains("cloud_consent_withdrawn")
    );
    let mut request = Request::new(v1::Empty {});
    request.metadata_mut().insert_bin(
        ACTOR_METADATA,
        MetadataValue::from_bytes(&operator.encode_to_vec()),
    );
    assert_eq!(
        h.client.get_cloud_consent(request).await?.into_inner(),
        withdrawn
    );
    h.utterance(
        "after-withdrawal",
        "Contame por qué existe el arcoíris",
        Kind::Command,
    )
    .await?;
    tokio::time::timeout(Duration::from_secs(5), tried).await??;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "No pude responder en este momento."
    );
    let _ = h.playback().await?;
    assert!(
        cloud
            .received_requests()
            .await
            .ok_or("wiremock recording disabled")?
            .is_empty()
    );
    assert!(
        h.config
            .core
            .paths
            .data_dir
            .join("household/cloud-consent-withdrawn")
            .is_file()
    );
    backend.await??;
    drop(events);
    h.stop().await
}

async fn read_http_request(socket: &mut tokio::net::TcpStream) -> std::io::Result<()> {
    let mut header = Vec::new();
    while !header.ends_with(b"\r\n\r\n") {
        header.push(socket.read_u8().await?);
        if header.len() > 8192 {
            return Err(std::io::Error::other("oversized fixture header"));
        }
    }
    let headers = String::from_utf8_lossy(&header);
    if headers.lines().next() != Some("POST /v1/chat/completions HTTP/1.1") {
        return Err(std::io::Error::other(
            "unexpected request line in chat fixture",
        ));
    }
    let length = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, length)| length.trim().parse::<usize>().ok())
        .ok_or_else(|| std::io::Error::other("missing content-length"))?;
    let mut body = vec![0; length.min(8192)];
    if body.len() != length {
        return Err(std::io::Error::other("oversized fixture body"));
    }
    socket.read_exact(&mut body).await?;
    Ok(())
}

#[tokio::test]
async fn household_worker_reminders_routines_timers_with_no_ambient_control() -> Result {
    let mut h = Harness::start(|_| {}, false).await?;
    let operator = actor(
        Role::Operator,
        &[
            P::TasksRead,
            P::TasksWrite,
            P::HomeRead,
            P::HomeControl,
            P::RoutinesManage,
            P::ConversationsRead,
        ],
    );
    let mut person = actor(Role::Home, &[P::TasksRead, P::TasksWrite, P::TasksPersonal]);
    person.user_id = "private-owner".into();
    let due = u64::try_from(nexa_household::Clock::now(&*h.clock))? + 120_000;
    let private = h.client.mutate_reminder(v1::ReminderMutationRequest {
        operation: "create".into(), actor: Some(person.clone()),
        payload_json: json!({"personal": true, "title": "pagar patente", "room": "living", "due_at_unix_ms": due }).to_string(), ..v1::ReminderMutationRequest::default()
    }).await?.into_inner();
    let shared = h
        .client
        .mutate_reminder(v1::ReminderMutationRequest {
            operation: "create".into(),
            actor: Some(operator.clone()),
            payload_json:
                json!({"title": "regar plantas", "room": "living", "due_at_unix_ms": due})
                    .to_string(),
            ..v1::ReminderMutationRequest::default()
        })
        .await?
        .into_inner();
    let list = h
        .client
        .list_reminders(v1::ListRemindersRequest {
            actor: Some(operator.clone()),
            ..v1::ListRemindersRequest::default()
        })
        .await?
        .into_inner();
    assert_eq!(list.reminders, [shared]);

    h.utterance("ambient", "una conversación ambiental", Kind::Ambient)
        .await?;
    // This fixture's GetAmbientControl is unimplemented.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), h.modes.recv())
            .await
            .is_err()
    );
    assert!(h.observations.try_recv().is_err());

    h.utterance("read-reminders", "Qué recordatorios tengo", Kind::Command)
        .await?;
    let read = receive(&mut h.spoken).await?;
    assert!(
        read.contains("regar plantas") && !read.contains("pagar patente"),
        "{read}"
    );
    let _ = h.playback().await?;
    h.utterance(
        "cancel-private",
        "Cancelá el recordatorio pagar patente",
        Kind::Command,
    )
    .await?;
    assert!(receive(&mut h.spoken).await?.contains("No encontré"));
    let _ = h.playback().await?;
    let reminders = h
        .client
        .list_reminders(v1::ListRemindersRequest {
            actor: Some(person),
            include_personal: true,
            ..v1::ListRemindersRequest::default()
        })
        .await?
        .into_inner();
    assert!(reminders.reminders.contains(&private));
    h.utterance(
        "cancel-shared",
        "Cancelá el recordatorio regar plantas",
        Kind::Command,
    )
    .await?;
    assert!(receive(&mut h.spoken).await?.contains("Cancelé"));
    let _ = h.playback().await?;

    let spec = json!({"name": "saludo", "enabled": true, "steps": [{"kind": "announce", "room": "living", "message": "Rutina en ejecución."}]}).to_string();
    let preview = h
        .client
        .preview_routine(v1::PreviewRoutineRequest {
            spec_json: spec.clone(),
            actor: Some(operator.clone()),
        })
        .await?
        .into_inner();
    assert!(preview.valid);
    let routine = h
        .client
        .upsert_routine(v1::UpsertRoutineRequest {
            spec_json: spec.clone(),
            actor: Some(operator.clone()),
            ..v1::UpsertRoutineRequest::default()
        })
        .await?
        .into_inner();
    let updated = h
        .client
        .upsert_routine(v1::UpsertRoutineRequest {
            spec_json: spec,
            expected_revision: routine.revision,
            routine_id: routine.routine_id.clone(),
            actor: Some(operator.clone()),
        })
        .await?
        .into_inner();
    assert!(updated.revision > routine.revision);
    let listed = h
        .client
        .list_routines(v1::ListRoutinesRequest {
            actor: Some(operator.clone()),
            enabled_only: Some(true),
        })
        .await?
        .into_inner();
    assert_eq!(listed.routines[0].routine_id, routine.routine_id);
    let run = v1::ExecuteRoutineRequest {
        routine_id: routine.routine_id.clone(),
        request_id: "execute-saludo".into(),
        actor: Some(operator.clone()),
    };
    let started = h.client.execute_routine(run.clone()).await?.into_inner();
    assert_eq!(started.status, "running");
    // The poll clock is independent of the Tokio timer and can be driven explicitly.
    h.brain.poll_household().await?;
    assert_eq!(receive(&mut h.spoken).await?, "Rutina en ejecución.");
    let _ = h.playback().await?;
    h.brain.poll_household().await?;
    let finished = h.client.execute_routine(run).await?.into_inner();
    assert_eq!(finished.run_id, started.run_id);
    assert_eq!(finished.status, "succeeded");
    h.client
        .delete_routine(v1::DeleteRoutineRequest {
            routine_id: routine.routine_id.clone(),
            expected_revision: updated.revision,
            actor: Some(operator.clone()),
        })
        .await?;
    assert_eq!(
        h.client
            .get_routine(v1::GetRoutineRequest {
                routine_id: routine.routine_id,
                actor: Some(operator.clone())
            })
            .await
            .err()
            .ok_or("deleted routine visible")?
            .code(),
        Code::NotFound
    );

    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator),
        })
        .await?
        .into_inner();
    h.utterance(
        "start-timer",
        "Poné un timer de dos segundos",
        Kind::Command,
    )
    .await?;
    assert!(receive(&mut h.spoken).await?.contains("2 segundos"));
    let _ = h.playback().await?;
    loop {
        let event = event(&mut events, Event::Tts, "start-timer").await?;
        if event.payload_json.contains("completed") {
            break;
        }
    }
    h.clock.advance(3);
    h.brain.poll_household().await?;
    assert!(
        event(&mut events, Event::Alert, "")
            .await?
            .payload_json
            .contains("timer_due")
    );
    assert!(
        receive(&mut h.spoken)
            .await?
            .contains("Terminó el temporizador")
    );
    let _ = h.playback().await?;
    assert!(h.dir.path().join("data/household/household.db").is_file());
    drop(events);
    h.stop().await
}

#[tokio::test]
async fn local_llm_home_router_executes_allowlisted_action_and_denies_security_domains() -> Result {
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .and(header("authorization", "Bearer ha-test-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id": "light.grupo_living", "state": "off", "attributes": {}
        })))
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .and(header("authorization", "Bearer ha-test-token"))
        .and(body_json(json!({"entity_id": "light.grupo_living"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&ha)
        .await;

    let llm = MockServer::start().await;
    let ok_payload = serde_json::to_string(&json!({
        "action": {"entity_id": "light.grupo_living", "operation": "turn_on", "params": {}},
        "confidence": 0.91,
        // Real effect receipts must override even a verbatim model echo.
        "reply": "Tengo poca luz acá"
    }))?;
    let ok_sse = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {"content": ok_payload}}]})
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_string_contains("tengo poca luz"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(ok_sse),
        )
        .expect(1)
        .mount(&llm)
        .await;

    let denied_payload = serde_json::to_string(&json!({
        "action": {"entity_id": "lock.puerta_entrada", "operation": "turn_on", "params": {}},
        "confidence": 0.99,
        "reply": "Abriendo."
    }))?;
    let denied_sse = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {"content": denied_payload}}]})
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_string_contains("dejame entrar"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(denied_sse),
        )
        .expect(1)
        .mount(&llm)
        .await;

    let query_payload = serde_json::to_string(&json!({
        "action": {"entity_id": "light.grupo_living", "operation": "turn_on", "params": {}},
        "confidence": 0.95,
        "reply": "La luz del living está apagada."
    }))?;
    let query_sse = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {"content": query_payload}}]})
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_string_contains("encendida la luz"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(query_sse),
        )
        .expect(0)
        .mount(&llm)
        .await;

    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = format!("{}/v1", llm.uri());
        },
        true,
    )
    .await?;

    // An actionable inferred request must pass the same acoustic check
    // before asking the model. No call or effect for a late correction.
    h.tail
        .answer("continued-light", v1::CommandTailState::Continued)
        .await;
    let mut acoustic_events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner();
    h.utterance("continued-light", "Tengo poca luz acá", Kind::Command)
        .await?;
    let blocked: Value = serde_json::from_str(
        &event(&mut acoustic_events, Event::Turn, "continued-light")
            .await?
            .payload_json,
    )?;
    assert_eq!(blocked["reason"], "speech_continued");
    assert_eq!(blocked["admitted"], false);
    assert!(h.spoken.try_recv().is_err());
    h.utterance("natural-light", "Tengo poca luz acá", Kind::Command)
        .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    let _ = h.playback().await?;

    h.utterance("sneaky-lock", "Dejame entrar por favor", Kind::Command)
        .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "No puedo ejecutar esa acción por voz."
    );
    let _ = h.playback().await?;

    let checked = h
        .tail
        .requests
        .lock()
        .await
        .iter()
        .map(|r| r.utterance_id.clone())
        .collect::<Vec<_>>();
    assert_eq!(checked, ["continued-light", "natural-light"]);
    // A previous POST and a confident LLM answer do not establish device state.
    // This harness has no running HA sync.
    h.utterance("state-query", "¿Está encendida la luz?", Kind::Command)
        .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "No tengo un estado reciente de ese dispositivo."
    );
    let _ = h.playback().await?;

    let conversations = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..v1::ListConversationsRequest::default()
        })
        .await?
        .into_inner();
    let turns: Value = serde_json::from_str(&conversations.payload_json)?;
    let light_turn = turns
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|item| item["conversation_id"] == "natural-light")
        })
        .ok_or("natural-light turn missing in conversations")?;
    assert_eq!(light_turn["routing"]["transcript"], "Tengo poca luz acá");
    assert_eq!(
        light_turn["routing"]["executed_entity"],
        "light.grupo_living"
    );
    assert_eq!(light_turn["routing"]["executed_operation"], "turn_on");
    assert_eq!(light_turn["routing"]["executed_status"], "accepted");
    assert_eq!(light_turn["routing"]["reply"], "Mandé la orden.");

    h.stop().await
}

async fn suggested_living_actions(
    suggestions: &[(&str, &str, f32)],
) -> Result<(Harness, MockServer, MockServer)> {
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .and(header("authorization", "Bearer ha-test-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id": "light.grupo_living", "state": "off", "attributes": {"supported_color_modes": ["brightness"]}
        })))
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&ha)
        .await;
    let llm = MockServer::start().await;
    for &(needle, op, confidence) in suggestions {
        let params = if op == "brightness" {
            json!({"brightness_pct": 40})
        } else if op == "rgb_color" {
            json!({"rgb_color":[255,255,0]})
        } else {
            json!({})
        };
        let action = json!({
            "action": {"entity_id": "light.grupo_living", "operation": op, "params": params},
            "confidence": confidence,
            "reply": "Listo."
        });
        let chunk = json!({"choices": [{"delta": {"content": action.to_string()}}]});
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_string_contains(format!(
                "utterance: nexa, {needle}"
            )))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .mount(&llm)
            .await;
    }
    let h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.ha_controls
                .entities
                .entry("light.grupo_living".into())
                .or_default()
                .push("brightness".into());
            if suggestions.iter().any(|(_, op, _)| *op == "rgb_color") {
                cfg.ha_controls
                    .entities
                    .entry("light.grupo_living".into())
                    .or_default()
                    .push("rgb_color".into());
            }
            cfg.core.llm.fast_router_url = format!("{}/v1", llm.uri());
        },
        true,
    )
    .await?;
    Ok((h, ha, llm))
}

#[tokio::test]
async fn a_local_echo_is_not_an_answer_or_a_new_wake() -> Result {
    let (mut h, ha, llm) = suggested_living_actions(&[]).await?;
    for (id, words, response, expected) in [
        (
            "json-echo",
            "contame algo sobre trenes",
            json!({
                "action": null, "confidence": 0.0, "reply": "¿Nexa, contáme algo sobre trenes?"
            })
            .to_string(),
            "No entendí la pregunta. ¿Podés decirla de otra forma?",
        ),
        (
            "plain-echo",
            "contame algo sobre barcos",
            "Contame algo sobre barcos.".to_string(),
            "No entendí la pregunta. ¿Podés decirla de otra forma?",
        ),
        (
            "real-answer",
            "contame algo sobre plantas",
            json!({
                "action": null, "confidence": 0.0, "reply": "Muchas plantas buscan la luz."
            })
            .to_string(),
            "Muchas plantas buscan la luz.",
        ),
    ] {
        let chunk = json!({"choices": [{"delta": {"content": response}}]});
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_string_contains(format!(
                "utterance: nexa, {words}"
            )))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .expect(1)
            .mount(&llm)
            .await;
        h.utterance(id, &format!("Nexa, {words}"), Kind::Command)
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, expected, "{id}");
        h.playback().await?;
        let history = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                ..Default::default()
            })
            .await?
            .into_inner();
        let rows: Vec<Value> = serde_json::from_str(&history.payload_json)?;
        let row = rows
            .iter()
            .find(|r| r["conversation_id"] == id)
            .ok_or("missing turn")?;
        assert_eq!(row["routing"]["reply"], expected);
        h.clock.advance(2);
    }
    h.stop().await?;
    assert!(
        ha.received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .all(|r| r.method.as_str() != "POST")
    );
    Ok(())
}

#[tokio::test]
async fn a_chunked_echo_is_held_through_punctuation_before_speech() -> Result {
    let llm = MockServer::start().await;
    let mut stream = String::new();
    for part in [
        "Nexa, contame un cuento",
        " sobre las estrellas.",
        " ¿Podés?",
    ] {
        let chunk = json!({"choices": [{"delta": {"content": part}}]});
        stream.push_str(&format!("data: {chunk}\n\n"));
    }
    stream.push_str("data: [DONE]\n\n");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(stream),
        )
        .expect(1)
        .mount(&llm)
        .await;
    let mut h = Harness::start(
        |cfg| cfg.core.llm.fast_router_url = format!("{}/v1", llm.uri()),
        false,
    )
    .await?;
    h.utterance(
        "stream-echo",
        "Nexa, contame un cuento sobre las estrellas. ¿Podés?",
        Kind::Command,
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "No entendí la pregunta. ¿Podés decirla de otra forma?"
    );
    h.playback().await?;
    assert!(h.spoken.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn a_model_cannot_invent_or_reverse_an_authorized_action() -> Result {
    let cases = [
        ("dame una receta de pan", "turn_on", 0.99),
        ("repetí la frase apagá el escritorio", "turn_off", 0.99),
        (
            "guardá un recordatorio para apagar el escritorio",
            "turn_off",
            0.99,
        ),
        (
            "quiero que prendas el velador de la cocina",
            "turn_on",
            0.99,
        ),
        ("tengo calor", "turn_on", 0.99),
        (
            "¿podés por favor encender la luz de la cocina?",
            "turn_on",
            0.99,
        ),
        ("¿podés por favor poner la luz al 50%?", "brightness", 0.99),
        ("¿podés por favor apagar el escritorio?", "turn_off", 0.99),
        ("¿podés por favor apagar la luz?", "turn_on", 0.99),
        (
            "¿podés por favor encender la luz del living?",
            "turn_on",
            1.2,
        ),
        ("¿podés por favor encender la luz?", "turn_on", 0.99),
    ];
    let (mut h, ha, llm) = suggested_living_actions(&cases).await?;
    for (n, (phrase, _, _)) in cases.iter().enumerate() {
        h.clock.advance(10);
        h.capture_from(
            "living",
            &format!("proposal-{n}"),
            &format!("Nexa, {phrase}"),
            Kind::Command,
            0.78,
            "",
        )
        .await?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(
            llm.received_requests().await.unwrap().len(),
            n + 1,
            "{phrase}"
        );
        let requests = ha.received_requests().await.unwrap();
        let posts: Vec<_> = requests
            .iter()
            .filter(|r| r.method.as_str() == "POST")
            .collect();
        if n + 1 == cases.len() {
            assert_eq!(posts.len(), 1);
            assert_eq!(posts[0].url.path(), "/api/services/light/turn_on");
            assert_eq!(
                posts[0].body_json::<Value>()?,
                json!({"entity_id": "light.grupo_living"})
            );
            assert_eq!(reply, "Mandé la orden.");
        } else {
            assert!(posts.is_empty(), "{phrase}");
            assert!(reply.starts_with("No "), "{phrase}: {reply}");
        }
    }
    h.stop().await
}

#[tokio::test]
async fn a_model_needs_a_recent_clear_command_even_for_an_exact_light_match() -> Result {
    let (mut h, ha, llm) = suggested_living_actions(&[]).await?;
    let clock = h.clock.clone();
    let action = json!({
        "action": {"entity_id":"light.grupo_living","operation":"brightness","params":{"brightness_pct":40}},
        "confidence": 0.95, "reply": "Listo."
    });
    let chunk = json!({"choices": [{"delta": {"content": action.to_string()}}]});
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &wiremock::Request| {
            if String::from_utf8_lossy(&req.body).contains("del living al 40%") {
                clock.advance(10);
            } else if String::from_utf8_lossy(&req.body)
                .contains("utterance: nexa, ¿podés por favor poner la luz al 40%?")
            {
                clock.advance(9);
            }
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n"))
        })
        .expect(3)
        .mount(&llm)
        .await;
    let exact = "Nexa, ¿podés por favor poner la luz al 40%?";
    for (id, phrase, shadow) in [
        ("disputed", exact, "Nexa, apagá el aire"),
        (
            "expired",
            "Nexa, ¿podés por favor poner la luz del living al 40%?",
            "",
        ),
        ("exact", exact, ""),
    ] {
        h.capture_from("living", id, phrase, Kind::Command, 0.78, shadow)
            .await?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        let requests = ha.received_requests().await.unwrap();
        let mut posts = requests.iter().filter(|r| r.method.as_str() == "POST");
        if id == "exact" {
            let request = posts.next().unwrap();
            assert_eq!(request.url.path(), "/api/services/light/turn_on");
            assert_eq!(
                request.body_json::<Value>()?,
                json!({"entity_id":"light.grupo_living","brightness_pct":40})
            );
            assert_eq!(reply, "Mandé la orden.");
        } else {
            assert_eq!(reply, "No hice cambios en la casa.", "{id}");
        }
        assert!(posts.next().is_none(), "{id}");
    }
    h.stop().await
}

#[tokio::test]
async fn a_model_cannot_turn_a_negative_room_request_into_a_light_command() -> Result {
    let (mut h, ha, llm) = suggested_living_actions(&[
        ("no apagues el escritorio", "turn_on", 0.99),
        ("no prendas la luz", "turn_on", 0.99),
        ("no quiero que se oscurezca el escritorio", "turn_on", 0.99),
        ("está oscuro", "turn_off", 0.99),
        ("hay poca luz", "turn_on", 0.99),
    ])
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
    for (i, text) in [
        "Nexa, no apagues el escritorio.",
        "Nexa, no prendas la luz.",
        "Nexa, no enciendas las luces del living, por favor.",
        "Nexa, no me apagués la luz.",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("negative-{i}");
        h.capture_from("living", &id, text, Kind::Command, 0.78, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{text} {turn}");
        assert_eq!(turn["reason"], "non_immediate:negation", "{text} {turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        let response = receive(&mut h.spoken)
            .await
            .map_err(|err| format!("{id} {turn} {err}"))?;
        h.playback().await?;
        assert!(
            llm.received_requests().await.unwrap().is_empty(),
            "{text} {turn}"
        );
        assert_eq!(response, "No hice cambios en la casa.");
    }
    h.capture_from(
        "living",
        "no-negative-window",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    // An indirect remark can still reach the conversational model. An
    // unsafe suggestion must be vetoed there independently of local parsing.
    h.capture_from(
        "living",
        "veto",
        "Nexa, no quiero que se oscurezca el escritorio.",
        Kind::Command,
        0.78,
        "",
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, "veto").await?.payload_json)?;
    assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM", "{turn}");
    let response = receive(&mut h.spoken)
        .await
        .map_err(|err| format!("veto {turn} {err}"))?;
    h.playback().await?;
    assert_eq!(llm.received_requests().await.unwrap().len(), 1);
    let posts = ha
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .count();
    assert_eq!(posts, 0, "a negative request authorized a model suggestion");
    assert_eq!(response, "No hice cambios en la casa.");

    for (id, phrase, reply) in [
        (
            "wrong-way",
            "Nexa, está oscuro.",
            "No puedo ejecutar esa acción por voz.",
        ),
        ("indirect", "Nexa, hay poca luz.", "Mandé la orden."),
    ] {
        h.clock.advance(1);
        h.capture_from("living", id, phrase, Kind::Command, 0.78, "")
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, reply, "{id}");
        h.playback().await?;
    }
    let requests = ha.received_requests().await.unwrap();
    let mut posts = requests.iter().filter(|r| r.method.as_str() == "POST");
    let on = posts.next().unwrap();
    assert_eq!(on.url.path(), "/api/services/light/turn_on");
    assert_eq!(
        on.body_json::<Value>()?,
        json!({"entity_id": "light.grupo_living"})
    );
    assert!(posts.next().is_none());
    h.stop().await
}

#[tokio::test]
async fn cross_room_light_without_mic_resolves_to_allowlisted_group_entity() -> Result {
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_bano"))
        .and(header("authorization", "Bearer ha-test-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id": "light.grupo_bano",
            "state": "off",
            "attributes": {"entity_id": ["light.bano_2"]},
        })))
        .mount(&ha)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.bano_2"))
        .and(header("authorization", "Bearer ha-test-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id": "light.bano_2",
            "state": "off",
            "attributes": {},
        })))
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .and(header("authorization", "Bearer ha-test-token"))
        .and(body_json(json!({"entity_id": "light.bano_2"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&ha)
        .await;

    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.ha_controls
                .entities
                .insert("light.grupo_bano".into(), vec!["turn_on".into()]);
            cfg.ha_controls
                .entities
                .insert("light.bano_2".into(), vec!["turn_on".into()]);
            cfg.ha_controls
                .groups
                .insert("light.grupo_bano".into(), vec!["light.bano_2".into()]);
        },
        true,
    )
    .await?;

    // Utterance comes from "living" mic while requesting "bano" (a room with no mic in rooms.toml).
    h.utterance("cross-bano", "Nexa, prendé la luz del baño", Kind::Command)
        .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    let _ = h.playback().await?;
    h.stop().await
}

#[tokio::test]
async fn voice_sends_spoken_kelvin_but_never_rounds_an_unverified_setpoint() -> Result {
    let ha = MockServer::start().await;
    for (id, attrs) in [
        (
            "light.grupo_living",
            json!({
                "supported_color_modes":["color_temp"],
                "min_color_temp_kelvin":2000, "max_color_temp_kelvin":6535
            }),
        ),
        (
            "climate.aire_living",
            json!({
                "hvac_modes":["off","cool","heat"], "min_temp":7, "max_temp":35,
                "supported_features":1
            }),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{id}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "entity_id":id, "state":"off", "attributes":attrs
            })))
            .mount(&ha)
            .await;
    }
    Mock::given(method("GET"))
        .and(path("/api/config"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"unit_system":{"temperature":"°C"}})),
        )
        .mount(&ha)
        .await;
    for (route, body) in [
        (
            "light/turn_on",
            json!({"entity_id":"light.grupo_living","color_temp_kelvin":2700,"brightness_pct":40}),
        ),
        (
            "climate/set_temperature",
            json!({"entity_id":"climate.aire_living","temperature":22.0}),
        ),
    ] {
        Mock::given(method("POST"))
            .and(path(format!("/api/services/{route}")))
            .and(body_json(body))
            .and(header("authorization", "Bearer ha-test-token"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.rooms.rooms[0].default_climate = Some("climate.aire_living".into());
            cfg.ha_controls
                .entities
                .insert("climate.aire_living".into(), vec!["set_temperature".into()]);
            cfg.ha_controls.entities.insert(
                "light.grupo_living".into(),
                vec!["color_temp_kelvin".into(), "brightness".into()],
            );
        },
        true,
    )
    .await?;
    for (id, text, expected, posts) in [
        (
            "fraction",
            "Nexa, poné el aire a veintidós coma cinco grados",
            "No envié la orden. Para este aire, pedime grados enteros.",
            0,
        ),
        (
            "integer",
            "Next up, pone el aire del living a 22 grados.",
            "Mandé la orden.",
            1,
        ),
        (
            "kelvin",
            "Nexa, encendé la luz del living en dos mil setecientos kelvin al 40%",
            "Mandé la orden.",
            2,
        ),
        (
            "unsupported",
            "Nexa, poné la luz del living en siete mil kelvin",
            "No pude verificar que el dispositivo admita ese ajuste.",
            2,
        ),
    ] {
        h.utterance_with_evidence(id, text, Kind::Command, 0.65, "")
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, expected, "{id}");
        h.playback().await?;
        let requests = ha.received_requests().await.ok_or("mock log")?;
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.method == wiremock::http::Method::POST)
                .count(),
            posts,
            "{id}"
        );
    }
    h.stop().await
}

#[tokio::test]
async fn voice_controls_brightness_climate_and_reviewed_local_scenes_without_guessing() -> Result {
    let ha = MockServer::start().await;
    for (id, state, attrs) in [
        (
            "light.grupo_living",
            "on",
            json!({"supported_color_modes":["brightness"]}),
        ),
        (
            "climate.aire_living",
            "off",
            json!({
                "hvac_modes":["off","cool","heat"],"min_temp":16,"max_temp":30,
                "target_temp_step":0.5,"supported_features":1
            }),
        ),
        (
            "scene.living_lectura",
            "unknown",
            json!({"entity_id":["light.grupo_living"]}),
        ),
        (
            "scene.living_manana",
            "unknown",
            json!({"entity_id":["light.grupo_living"]}),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{id}")))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"entity_id":id,"state":state,"attributes":attrs})),
            )
            .mount(&ha)
            .await;
    }
    Mock::given(method("GET"))
        .and(path("/api/config"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"unit_system":{"temperature":"°C"}})),
        )
        .mount(&ha)
        .await;
    for (service, body) in [
        (
            "light/turn_on",
            json!({"entity_id":"light.grupo_living","brightness_pct":40}),
        ),
        (
            "climate/set_temperature",
            json!({"entity_id":"climate.aire_living","temperature":22.5}),
        ),
        (
            "climate/set_hvac_mode",
            json!({"entity_id":"climate.aire_living","hvac_mode":"cool"}),
        ),
        (
            "climate/set_hvac_mode",
            json!({"entity_id":"climate.aire_living","hvac_mode":"off"}),
        ),
        (
            "light/turn_on",
            json!({"entity_id":"light.grupo_living","brightness_pct":80}),
        ),
        (
            "light/turn_on",
            json!({"entity_id":"light.grupo_living","brightness_pct":60}),
        ),
    ] {
        let calls = if body["brightness_pct"] == 60 { 2 } else { 1 };
        Mock::given(method("POST"))
            .and(path(format!("/api/services/{service}")))
            .and(body_json(body))
            .and(header("authorization", "Bearer ha-test-token"))
            .respond_with(ResponseTemplate::new(200))
            .expect(calls)
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.rooms.rooms[0].default_climate = Some("climate.aire_living".into());
            let controls = &mut cfg.ha_controls;
            controls
                .entities
                .insert("light.grupo_living".into(), vec!["brightness".into()]);
            controls.entities.insert(
                "climate.aire_living".into(),
                vec!["set_temperature".into(), "set_hvac_mode".into()],
            );
            controls
                .entities
                .insert("scene.living_lectura".into(), vec!["activate_scene".into()]);
            controls
                .entities
                .insert("scene.living_manana".into(), vec!["activate_scene".into()]);
            controls.scenes.insert(
                "scene.living_manana".into(),
                vec![nexa_config::SceneEffectConfig {
                    entity_id: "light.grupo_living".into(),
                    operation: "brightness".into(),
                    brightness_pct: Some(60),
                    brightness: None,
                    color_temp_kelvin: None,
                }],
            );
            controls.scenes.insert(
                "scene.living_lectura".into(),
                vec![nexa_config::SceneEffectConfig {
                    entity_id: "light.grupo_living".into(),
                    operation: "brightness".into(),
                    brightness_pct: Some(80),
                    brightness: None,
                    color_temp_kelvin: None,
                }],
            );
        },
        true,
    )
    .await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[
                    P::HomeRead,
                    P::ConversationsRead,
                    P::DiagnosticsRead,
                    P::AdminManage,
                ],
            )),
        })
        .await?
        .into_inner();
    let catalog = h
        .client
        .get_home_catalog(v1::GetHomeCatalogRequest {
            actor: Some(actor(Role::Home, &[P::HomeRead, P::HomeControl])),
        })
        .await?
        .into_inner();
    let example = catalog
        .entities
        .iter()
        .find(|e| e.entity_id == "scene.living_manana")
        .and_then(|e| e.voice_example.as_deref())
        .ok_or("missing scoped example")?;
    assert_eq!(example, "Nexa, activá la escena matutina del living");
    let read_only = h
        .client
        .get_home_catalog(v1::GetHomeCatalogRequest {
            actor: Some(actor(Role::Home, &[P::HomeRead])),
        })
        .await?
        .into_inner();
    assert!(read_only.entities.iter().all(|e| e.voice_example.is_none()));
    for (id, command, expected) in [
        ("morning", example, "Mandé la orden."),
        ("morning-recovered", example, "Mandé la orden."),
        ("brightness", "Nexa, poné la luz al 40%", "Mandé la orden."),
        (
            "setpoint",
            "Nexa, poné el aire a 22,5 grados",
            "Mandé la orden.",
        ),
        ("ask-mode", "Nexa, prendé el aire", "¿En qué modo?"),
        ("cool", "Nexa, prendé el aire en frío", "Mandé la orden."),
        ("off", "Nexa, apagá el aire", "Mandé la orden."),
        (
            "reading",
            "Nexa, activá la escena lectura",
            "Mandé la orden.",
        ),
        (
            "other",
            "Nexa, activá la escena lectura de la cocina",
            "No identifiqué la escena.",
        ),
    ] {
        if id == "morning-recovered" {
            h.capture_from("hall", id, command, Kind::RecoveredCommand, 0.71, "")
                .await?;
        } else {
            h.utterance(id, command, Kind::Command).await?;
        }
        let turn = event(&mut events, Event::Turn, id).await?;
        let route: Value = serde_json::from_str(&turn.payload_json)?;
        assert_eq!(route["path"], "PATH_TYPE_FAST_DOMOTICS", "{id}: {route}");
        let reply = receive(&mut h.spoken).await?;
        assert!(reply.starts_with(expected), "{command}: {reply}");
        h.playback().await?;
    }
    assert_eq!(
        ha.received_requests()
            .await
            .ok_or("mock log")?
            .iter()
            .filter(|r| r.method == wiremock::http::Method::POST)
            .count(),
        7
    );
    h.stop().await
}

#[tokio::test]
async fn an_interruption_stops_the_reply_but_keeps_the_dispatched_action_in_its_turn() -> Result {
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id":"light.grupo_living","state":"off","attributes":{}
        })))
        .mount(&ha)
        .await;
    let dispatched = std::sync::Arc::new(tokio::sync::Notify::new());
    let notify = dispatched.clone();
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .respond_with(move |_: &wiremock::Request| {
            notify.notify_one();
            ResponseTemplate::new(200).set_delay(Duration::from_millis(700))
        })
        .expect(1)
        .mount(&ha)
        .await;
    let mut h = Harness::start(|cfg| cfg.core.home_assistant.url = ha.uri(), true).await?;
    h.utterance("interrupted", "Nexa, prendé la luz", Kind::Command)
        .await?;
    tokio::time::timeout(Duration::from_secs(3), dispatched.notified()).await?;
    h.utterance("interrupt", "Nexa, qué hora es", Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    h.playback().await?;
    let permissions = actor(Role::Operator, &[P::ConversationsRead, P::DiagnosticsRead]);
    let history = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let history = h
                .client
                .list_ha_actions(v1::ListHaActionsRequest {
                    limit: 10,
                    actor: Some(permissions.clone()),
                })
                .await?
                .into_inner();
            if !history.receipts.is_empty() {
                return Ok::<_, tonic::Status>(history);
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await??;
    assert_eq!(history.receipts.len(), 1);
    assert_eq!(history.receipts[0].status, "accepted");
    let conversations = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(permissions),
            ..Default::default()
        })
        .await?
        .into_inner();
    let turns: Value = serde_json::from_str(&conversations.payload_json)?;
    let turn = turns
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|item| item["conversation_id"] == "interrupted")
        })
        .ok_or("turn missing")?;
    let routing = &turn["routing"];
    assert_eq!(routing["playback_status"], "cancelled");
    assert_eq!(routing["executed_status"], "accepted");
    assert_eq!(routing["actions"].as_array().map(Vec::len), Some(1));
    assert_eq!(routing["actions"][0]["entity_id"], "light.grupo_living");
    assert!(h.spoken.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn disconnected_panel_can_recover_a_command_from_the_history_without_repeating_it() -> Result
{
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id":"light.grupo_living","state":"off","attributes":{}
        })))
        .mount(&ha)
        .await;
    let dispatched = std::sync::Arc::new(tokio::sync::Notify::new());
    let notify = dispatched.clone();
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .respond_with(move |_: &wiremock::Request| {
            notify.notify_one();
            ResponseTemplate::new(200).set_delay(Duration::from_millis(400))
        })
        .expect(1)
        .mount(&ha)
        .await;
    let mut h = Harness::start(|cfg| cfg.core.home_assistant.url = ha.uri(), true).await?;
    let permissions = actor(
        Role::Operator,
        &[P::HomeControl, P::HomeRead, P::DiagnosticsRead],
    );
    let action = v1::HomeActionRequest {
        request_id: "detached".into(),
        entity_id: "light.grupo_living".into(),
        operation: "turn_on".into(),
        actor: Some(permissions.clone()),
        ..Default::default()
    };
    let mut panel = h.client.clone();
    let original = action.clone();
    let task = tokio::spawn(async move { panel.execute_home_action(original).await });
    tokio::time::timeout(Duration::from_secs(3), dispatched.notified()).await?;
    task.abort();
    let lookup = v1::GetHomeActionReceiptRequest {
        request_id: "detached".into(),
        actor: Some(permissions.clone()),
    };
    let pending = h
        .client
        .get_home_action_receipt(lookup.clone())
        .await?
        .into_inner();
    assert_eq!(pending.status, "in_progress");
    let history = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let history = h
                .client
                .list_ha_actions(v1::ListHaActionsRequest {
                    limit: 10,
                    actor: Some(permissions.clone()),
                })
                .await?
                .into_inner();
            if !history.receipts.is_empty() {
                break Ok::<_, tonic::Status>(history);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    assert_eq!(history.receipts.len(), 1);
    let completed = h.client.get_home_action_receipt(lookup).await?.into_inner();
    assert_eq!(completed.status, "accepted");
    assert_eq!(completed, history.receipts[0]);
    assert_eq!(completed.effects[0].entity_id, "light.grupo_living");
    assert!(completed.completed_at_unix_ms > 0);
    h.clock.advance(10);
    assert_eq!(
        h.client.execute_home_action(action).await?.into_inner(),
        completed
    );
    h.stop().await
}

#[tokio::test]
async fn state_questions_use_fresh_authorized_observations_without_llm_or_service_calls() -> Result
{
    use std::sync::{
        Arc,
        atomic::{AtomicU16, Ordering},
    };

    let ha = MockServer::start().await;
    let code = Arc::new(AtomicU16::new(200));
    let snapshot_code = code.clone();
    Mock::given(method("GET"))
        .and(path("/api/states"))
        .and(header("authorization", "Bearer ha-test-token"))
        .respond_with(move |_: &wiremock::Request| {
            ResponseTemplate::new(snapshot_code.load(Ordering::SeqCst)).set_body_json(json!([
                {"entity_id":"light.grupo_living","state":"on","attributes":{"brightness":128}},
                {"entity_id":"climate.aire_living","state":"cool","attributes":{"temperature":22.5,"current_temperature":24.0,"hvac_modes":["off","cool","heat"]}},
                {"entity_id":"light.escritorio","state":"on","attributes":{}}
            ]))
        })
        .mount(&ha)
        .await;
    let llm = MockServer::start().await;
    for server in [&ha, &llm] {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(server)
            .await;
    }
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.core.llm.fast_router_url = format!("{}/v1", llm.uri());
        cfg.ha_controls.entities.insert(
            "climate.aire_living".into(),
            vec!["set_temperature".into(), "set_hvac_mode".into()],
        );
    })
    .await?;

    for denied in [false, true] {
        if denied {
            code.store(403, Ordering::SeqCst);
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let view = h
                    .client
                    .get_home_catalog(v1::GetHomeCatalogRequest {
                        actor: Some(actor(Role::Home, &[P::HomeRead])),
                    })
                    .await?
                    .into_inner();
                if (!denied && !view.stale) || (denied && view.sync_issue == "forbidden") {
                    if !denied {
                        let controls = h
                            .client
                            .get_home_catalog(v1::GetHomeCatalogRequest {
                                actor: Some(actor(Role::Home, &[P::HomeRead, P::HomeControl])),
                            })
                            .await?
                            .into_inner();
                        let hint = |id| {
                            controls
                                .entities
                                .iter()
                                .find(|e| e.entity_id == id)
                                .and_then(|e| e.voice_example.as_deref())
                        };
                        assert_eq!(
                            hint("light.grupo_living"),
                            Some("Nexa, prendé la luz del living")
                        );
                        assert_eq!(
                            hint("climate.aire_living"),
                            Some("Nexa, prendé el aire del living en frío")
                        );
                        assert_eq!(hint("light.escritorio"), None);
                    }
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Ok::<_, tonic::Status>(())
        })
        .await??;
        if denied {
            for (id, text) in [
                ("denied-read", "Nexa, ¿cómo está el aire?"),
                ("denied-order", "Nexa, apagá la luz"),
            ] {
                h.utterance(id, text, Kind::Command).await?;
                assert_eq!(
                    receive(&mut h.spoken).await?,
                    "Home Assistant me denegó el acceso."
                );
                h.playback().await?;
            }
        } else {
            for (id, text, expected) in [
                (
                    "read-light",
                    "Nexa, ¿está encendida la luz?",
                    "La luz está encendida al 50 por ciento.",
                ),
                (
                    "read-split-wake",
                    "Next up, está prendida a la luz del living.",
                    "La luz está encendida al 50 por ciento.",
                ),
                (
                    "read-air",
                    "Nexa, ¿cómo está el aire de la sala?",
                    "El aire está en modo frío, a 22,5 grados. El ambiente está a 24 grados.",
                ),
                (
                    "read-ambient",
                    "¿Qué temperatura hay en el living?",
                    "Hay 24 grados en ese ambiente.",
                ),
                (
                    "unknown-source",
                    "¿Está encendida la luz del patio?",
                    "¿Qué dispositivo y qué habitación querés consultar?",
                ),
                (
                    "unreviewed",
                    "¿Está encendida la luz del escritorio?",
                    "No tengo ese dispositivo configurado en esa habitación.",
                ),
            ] {
                h.utterance(id, text, Kind::Command).await?;
                assert_eq!(receive(&mut h.spoken).await?, expected, "{text}");
                h.playback().await?;
            }
        }
    }
    h.stop().await
}

#[tokio::test]
async fn stalled_speech_does_not_starve_another_room_or_run_a_backlog_after_recovery() -> Result {
    let mut h = Harness::start(|_| {}, false).await?;
    h.utterance("stalled", "__stall_transcription__", Kind::Command)
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    h.utterance("queued", "__stall_transcription__", Kind::Command)
        .await?;
    for i in 0..20 {
        h.utterance(&format!("noise-{i}"), "Nexa, qué hora es", Kind::Command)
            .await?;
    }
    h.capture_from(
        "hall",
        "unaffected",
        "Nexa, qué hora es",
        Kind::Command,
        0.99,
        "",
    )
    .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    assert!(
        h.playback()
            .await?
            .iter()
            .all(|chunk| chunk.zone_id == "zone_hall")
    );
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health.detail.contains("queue_full=20;"),
        "{}",
        health.detail
    );

    tokio::time::timeout(Duration::from_secs(13), async {
        loop {
            let health = h.client.get_health(v1::Empty {}).await?.into_inner();
            if health.detail.contains("voice_failed=2;") {
                return Ok::<_, tonic::Status>(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await??;
    assert!(h.spoken.try_recv().is_err());
    h.utterance("recovered", "Nexa, qué hora es", Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    assert!(
        h.playback()
            .await?
            .iter()
            .all(|chunk| chunk.zone_id == "zone_living")
    );
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(health.detail.contains("voice_admitted=2;"));
    h.stop().await
}

#[tokio::test]
async fn stalled_resubscription_degrades_health_then_recovers_without_replaying_audio() -> Result {
    let mut h = Harness::start(|_| {}, false).await?;
    h.utterance("before-cut", "Nexa, qué hora es", Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    h.playback().await?;
    h.interrupt_and_stall_audio().await?;
    let mut saw_offline = false;
    tokio::time::timeout(Duration::from_secs(9), async {
        loop {
            let health = h.client.get_health(v1::Empty {}).await?.into_inner();
            if health.detail.contains("voice_stream=offline") {
                assert_eq!(health.state(), v1::HealthState::Degraded);
                saw_offline = true;
            }
            if health.detail.contains("voice_stream=connected")
                && health.detail.contains("stream_losses=1")
            {
                assert_eq!(health.state(), v1::HealthState::Ok);
                assert!(health.detail.contains("subscribe_failures=1"));
                assert!(health.detail.contains("voice_admitted=1;"));
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        Ok::<_, tonic::Status>(())
    })
    .await??;
    assert!(saw_offline);
    assert!(h.spoken.try_recv().is_err());
    h.utterance("after-cut", "Nexa, qué hora es", Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    h.playback().await?;
    assert!(
        h.client
            .get_health(v1::Empty {})
            .await?
            .into_inner()
            .detail
            .contains("voice_admitted=2;")
    );
    h.stop().await
}

#[tokio::test]
async fn a_recovered_order_uses_its_explicit_room_and_never_arms_implicit_followup() -> Result {
    let ha = MockServer::start().await;
    let llm = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&llm)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(
                json!({"entity_id":"light.grupo_living","state":"off","attributes":{}}),
            ),
        )
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .and(body_json(json!({"entity_id":"light.grupo_living"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&ha)
        .await;
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = llm.uri();
            cfg.core.audio.wake_threshold = 0.4;
        },
        true,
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
    for (id, text, score, shadow) in [
        ("below", "Nexa, prendé la luz del living", 0.399, ""),
        ("alias", "Next up, prendé la luz del living", 0.93, ""),
        ("model", "Nexa, hacé algo con la luz del living", 0.77, ""),
        ("absent", "prendé la luz del living", 0.99, ""),
        (
            "conflict",
            "Nexa, prendé la luz del living",
            0.88,
            "otra cosa",
        ),
        (
            "deferred",
            "Nexa, prendé la luz del living más tarde",
            0.86,
            "",
        ),
        ("ambient", "Nexa, contame un cuento", 0.81, ""),
    ] {
        h.capture_from("hall", id, text, Kind::RecoveredCommand, score, shadow)
            .await?;
        let out: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(out["admitted"], false, "{id}");
        assert_eq!(out["reason"], "unverified_recovery", "{id}");
        assert!(out["transcript"].is_null() && out["normalized"].is_null());
    }
    assert!(h.spoken.try_recv().is_err());
    // A legitimate earlier wake left a follow-up window. The restricted
    // clarification must close it even before the next recovered order.
    h.capture_from(
        "hall",
        "ordinary",
        "Nexa, qué hora es",
        Kind::Command,
        0.87,
        "",
    )
    .await?;
    receive(&mut h.spoken).await?;
    h.playback().await?;
    h.capture_from(
        "hall",
        "repeat",
        "Nexa, prendé la luz",
        Kind::RecoveredCommand,
        0.7,
        "",
    )
    .await?;
    assert!(receive(&mut h.spoken).await?.contains("habitación"));
    h.playback().await?;
    h.capture_from(
        "hall",
        "recovered",
        "Nexa, prendé la luz del living",
        Kind::RecoveredCommand,
        0.71,
        "",
    )
    .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    h.capture_from("hall", "follow", "Apagala", Kind::FollowUp, 0.0, "Apagala")
        .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.spoken.try_recv().is_err());
    assert_eq!(
        ha.received_requests()
            .await
            .ok_or("mock disabled")?
            .iter()
            .filter(|r| r.method == wiremock::http::Method::POST)
            .count(),
        1
    );
    h.stop().await
}

async fn wait_for_expired_followup(h: &mut Harness) -> Result {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let view = h.client.get_health(v1::Empty {}).await?.into_inner();
            if view
                .detail
                .split("; ")
                .any(|item| item == "expired_followups=1")
            {
                return Ok::<(), tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    Ok(())
}

#[tokio::test]
async fn a_clear_question_missing_the_wake_spelling_can_only_read_fresh_explicit_state() -> Result {
    let ha = MockServer::start().await;
    let llm = MockServer::start().await;
    for server in [&ha, &llm] {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(server)
            .await;
    }
    Mock::given(method("GET"))
        .and(path("/api/states"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {"entity_id":"light.grupo_living","state":"on","attributes":{"brightness":128}},
            {"entity_id":"light.grupo_cocina","state":"off","attributes":{}},
            {"entity_id":"light.grupo_hall","state":"off","attributes":{}},
            {"entity_id":"light.escritorio","state":"off","attributes":{}}
        ])))
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.llm.fast_router_url = llm.uri();
        cfg.core.audio.wake_threshold = 0.4;
        for id in ["light.escritorio", "light.grupo_cocina", "light.grupo_hall"] {
            cfg.ha_controls
                .entities
                .insert(id.into(), vec!["turn_on".into()]);
        }
    })
    .await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let view = h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead])),
                })
                .await?
                .into_inner();
            if !view.stale {
                return Ok::<(), tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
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
    for (id, text, score, shadow) in [
        // This microphone is in the living room.
        ("other-room", "Cómo está la luz del escritorio", 0.599, ""),
        ("no-mark", "Está prendida la luz del escritorio.", 0.89, ""),
        (
            "polar-weak",
            "¿Está apagada la luz del escritorio?",
            0.59,
            "",
        ),
        ("polar-no-room", "¿Está encendida la luz?", 0.8, ""),
        (
            "polar-instruction",
            "¿Está encendida la luz del escritorio? Apagala.",
            0.8,
            "",
        ),
        ("missing", "Cómo está la luz", 0.71, ""),
        (
            "conflict",
            "Cómo está la luz del escritorio",
            0.7,
            "desacuerdo",
        ),
        ("change", "Prendé la luz del escritorio", 0.91, ""),
        (
            "two",
            "Cómo está la luz del escritorio y prendé la del living",
            0.71,
            "",
        ),
    ] {
        h.utterance_with_evidence(id, text, Kind::Command, score, shadow)
            .await?;
        let out: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(out["admitted"], false, "{id}");
        assert_eq!(out["reason"], "unverified_wake", "{id}");
    }
    assert!(h.spoken.try_recv().is_err());
    // The lower floor is only for the exact question in the winning room.
    let local = "¿Cómo está la luz del escritorio?";
    for (id, text, kind, score, shadow) in [
        ("low", local, Kind::Command, 0.549, ""),
        ("lost", local, Kind::RecoveredCommand, 0.596, ""),
        ("disagree", local, Kind::Command, 0.596, "otra frase"),
        ("fragment", local, Kind::Command, 0.596, "..."),
        (
            "order",
            "Prendé la luz del escritorio",
            Kind::Command,
            0.59,
            "",
        ),
    ] {
        h.capture_from("escritorio", id, text, kind, score, shadow)
            .await?;
        let out: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(out["admitted"], false, "{id}");
        assert!(out["transcript"].is_null() && out["normalized"].is_null());
    }
    assert!(h.spoken.try_recv().is_err());
    for (id, room, text, score) in [
        (
            "floor",
            "escritorio",
            "Como esta la luz del escritorio.",
            0.55,
        ),
        ("hall", "hall", "Cómo está la luz en el hall", 0.56),
        ("living", "living", "Cómo está la luz de el living", 0.57),
        ("kitchen", "cocina", "¿Cómo está la luz de la cocina?", 0.58),
        ("direct", "escritorio", local, 0.596),
    ] {
        h.capture_from(room, id, text, Kind::Command, score, "")
            .await?;
        let out: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(out["admitted"], true, "{id}");
        assert_eq!(out["reason"], "acoustic_state_query");
        assert!(out["transcript"].is_null() && out["normalized"].is_null());
        let expected = if room == "living" {
            "La luz está encendida al 50 por ciento."
        } else {
            "La luz está apagada."
        };
        assert_eq!(receive(&mut h.spoken).await?, expected, "{id}");
        h.playback().await?;
    }
    // No continuation is authorized. This is dropped before STT or a turn event.
    h.capture_from(
        "escritorio",
        "after-local",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.spoken.try_recv().is_err());
    for (id, text) in [
        ("read", "¿Cómo está la luz del escritorio?"),
        ("polar", "¿Está prendida la luz del escritorio?"),
        ("reverse", "¿La luz del escritorio está encendida?"),
    ] {
        h.utterance_with_evidence(id, text, Kind::Command, 0.60, "")
            .await?;
        let out: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(out["admitted"], true, "{out:?}");
        assert_eq!(out["reason"], "acoustic_state_query");
        assert!(out["transcript"].is_null() && out["normalized"].is_null());
        assert_eq!(receive(&mut h.spoken).await?, "La luz está apagada.");
        h.playback().await?;
    }
    let conversations = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
            ..Default::default()
        })
        .await?
        .into_inner();
    assert!(!conversations.payload_json.contains("acoustic_state_query"));
    assert!(!conversations.payload_json.contains("La luz está apagada"));
    h.utterance_with_evidence(
        "peer",
        "Nexa, ¿cómo está la luz del living?",
        Kind::RecoveredCommand,
        0.75,
        "",
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "La luz está encendida al 50 por ciento."
    );
    h.playback().await?;
    h.stop().await
}

#[tokio::test]
async fn a_confirmed_light_names_the_destination_even_when_another_room_heard_it() -> Result {
    let ha = MockServer::start().await;
    // A subsequent state observation can match an already satisfied order.
    // Do not attribute the cause to Nexa or use the microphone's location.
    let light = json!({"entity_id":"light.escritorio","state":"off","attributes":{}});
    Mock::given(method("GET"))
        .and(path("/api/states"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([light])))
        .mount(&ha)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.escritorio"))
        .respond_with(ResponseTemplate::new(200).set_body_json(light))
        .mount(&ha)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_off"))
        .and(body_json(json!({"entity_id":"light.escritorio"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.ha_controls
            .entities
            .insert("light.escritorio".into(), vec!["turn_off".into()]);
    })
    .await?;
    // Explicitly address Nexa below the score-only threshold, without a shadow.
    h.capture_from(
        "living",
        "explicit-office",
        "Nexa, apagá la luz del escritorio",
        Kind::Command,
        0.83,
        "",
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz apagada en el escritorio."
    );
    h.playback().await?;
    h.stop().await
}
