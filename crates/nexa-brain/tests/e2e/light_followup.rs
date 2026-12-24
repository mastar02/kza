//! Exercise the real audio subscription, admission, routing, HA and playback
//! receipts. Both state reads and service calls are confined to Wiremock.
use super::*;
#[path = "light_followup/abrupt.rs"]
mod abrupt;
#[path = "light_followup/addressed_controls.rs"]
mod addressed_controls;
#[path = "light_followup/authority.rs"]
mod authority;
#[path = "light_followup/prohibitions.rs"]
mod prohibitions;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

async fn setup() -> Result<(Harness, MockServer, Events)> {
    setup_with(true, true).await
}

async fn setup_with(reflect: bool, allow_on: bool) -> Result<(Harness, MockServer, Events)> {
    setup_with_delay(reflect, allow_on, Duration::ZERO).await
}

async fn setup_with_delay(
    reflect: bool,
    allow_on: bool,
    delay: Duration,
) -> Result<(Harness, MockServer, Events)> {
    let ha = MockServer::start().await;
    let on = Arc::new(AtomicBool::new(!reflect));
    for (url, list) in [
        ("/api/states", true),
        ("/api/states/light.escritorio", false),
    ] {
        let on = on.clone();
        Mock::given(method("GET"))
            .and(path(url))
            .respond_with(move |_: &wiremock::Request| {
                let state = if on.load(Ordering::SeqCst) {
                    "on"
                } else {
                    "off"
                };
                let light = json!({"entity_id":"light.escritorio","state":state,"attributes":{
                    "supported_color_modes":["brightness"],"brightness":128
                }});
                ResponseTemplate::new(200).set_body_json(if list { json!([light]) } else { light })
            })
            .mount(&ha)
            .await;
    }
    for (name, next) in [("turn_on", true), ("turn_off", false)] {
        let on = on.clone();
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{name}")))
            .and(body_json(json!({"entity_id":"light.escritorio"})))
            .respond_with(move |_: &wiremock::Request| {
                if reflect {
                    on.store(next, Ordering::SeqCst);
                }
                ResponseTemplate::new(200)
                    .set_body_json(json!([]))
                    .set_delay(delay)
            })
            .mount(&ha)
            .await;
    }
    let dimmer = on.clone();
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .and(body_json(
            json!({"entity_id":"light.escritorio","brightness_pct":50}),
        ))
        .respond_with(move |_: &wiremock::Request| {
            dimmer.store(true, Ordering::SeqCst);
            ResponseTemplate::new(200).set_body_json(json!([]))
        })
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.core.audio.wake_threshold = 0.40;
        let mut permitted = vec!["turn_off".into(), "brightness".into()];
        if allow_on {
            permitted.push("turn_on".into());
        }
        cfg.ha_controls
            .entities
            .insert("light.escritorio".into(), permitted);
    })
    .await?;
    let events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner();
    Ok((h, ha, events))
}

async fn completed(h: &mut Harness, events: &mut Events, id: &str, reply: &str) -> Result {
    assert_eq!(receive(&mut h.spoken).await?, reply);
    h.playback().await?;
    loop {
        let out: Value = serde_json::from_str(&event(events, Event::Tts, id).await?.payload_json)?;
        let notice = match reply {
            "No entendí bien. Repetí mi nombre y el pedido."
            | "Repetí mi nombre y el pedido con la habitación." => Some(reply),
            _ => None,
        };
        assert_eq!(out["text"].as_str(), notice, "{id}");
        if out["status"] == "completed" {
            return Ok(());
        }
        assert_eq!(out["status"], "started");
    }
}

async fn prime(h: &mut Harness, events: &mut Events, id: &str) -> Result {
    h.capture_from(
        "escritorio",
        id,
        "Nexa, apagá la luz",
        Kind::Command,
        0.81,
        "",
    )
    .await?;
    completed(h, events, id, "Luz apagada en el escritorio.").await
}

#[tokio::test]
async fn ambiguous_source_consumes_but_cannot_borrow_a_previous_switch_permit() -> Result {
    for private in [true, false] {
        // The health assertion checks an exact count of one expired capture.
        let (mut h, ha, mut events) = setup().await?;
        private_review::private_mode(&mut h, true).await?;
        if !private {
            private_review::private_mode(&mut h, false).await?;
        }
        let parent = format!("parent-{private}");
        prime(&mut h, &mut events, &parent).await?;
        h.clock.advance(1);
        let id = format!("tied-{private}");
        let text = "Prendé la luz";
        h.capture_clip(
            text,
            v1::AudioUtterance {
                room_id: "escritorio".into(),
                utterance_id: id.clone(),
                follow_up_of: parent,
                kind: Kind::Command.into(),
                wake_score: 0.98,
                ambiguous_source: true,
                parakeet_shadow_text: text.into(),
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{id} {turn}");
        assert_eq!(turn["reason"], "unverified_light_followup", "{id} {turn}");
        h.capture_from(
            "escritorio",
            &format!("after-{private}"),
            text,
            Kind::FollowUp,
            0.0,
            "",
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        assert!(h.spoken.try_recv().is_err());
        assert!(h.queries.try_recv().is_err());
        h.stop().await?;
        assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    }
    Ok(())
}

async fn posts(ha: &MockServer) -> Vec<String> {
    ha.received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| r.url.path().to_string())
        .collect()
}

#[tokio::test]
async fn clock_and_light_state_are_local_queries_without_action_or_model_calls() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (i, (text, is_time)) in [
        ("Nexa, decime la hora", true),
        ("Nexa, qué hora tenemos", true),
        ("Nexa, ¿me podés decir qué hora es?", true),
        ("Nexa, cómo está la luz", false),
        ("Nexa, ¿cómo está la luz del escritorio?", false),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("local-query-{i}");
        h.capture_from("escritorio", &id, text, Kind::Command, 0.79, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert!(h.queries.try_recv().is_err(), "{text} {turn}");
        assert_eq!(turn["admitted"], true, "{text} {turn}");
        if is_time {
            assert!(
                spoken.starts_with("Son las ") || spoken.starts_with("Es la "),
                "{text} {spoken}"
            );
            assert_eq!(turn["path"], "PATH_TYPE_FAST_TIME", "{text} {turn}");
        } else {
            assert_eq!(spoken, "La luz está apagada.", "{text} {turn}");
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{text} {turn}");
            assert_eq!(turn["reason"], "local_home_state_query", "{text} {turn}");
        }
        assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
    }
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn private_and_guest_actions_need_an_initial_name_or_a_verified_continuation() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let mut expected = Vec::new();
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (i, text) in [
            "Prendé la luz",
            "Apagá la luz del escritorio.",
            "Poné la luz al 50%.",
            "Nexus, prende la luz",
            "Prendé la luz, Nexa",
            "Bueno, Nexa, prendé la luz.",
            "Ayer le dije a Nexa, prendé la luz",
            "¿Podrías prenderme la luz del escritorio?",
            "Está oscuro.",
            "Prendé la luz y apagá la del living.",
            "Poné un temporizador de dos minutos.",
        ]
        .into_iter()
        .enumerate()
        {
            for (j, other) in ["", text].into_iter().enumerate() {
                h.clock.advance(10);
                let id = format!("unnamed-{private}-{i}-{j}");
                h.capture_from("escritorio", &id, text, Kind::Command, 0.98, other)
                    .await?;
                let turn: Value = serde_json::from_str(
                    &event(&mut events, Event::Turn, &id).await?.payload_json,
                )?;
                if turn["admitted"] == true {
                    let _ = receive(&mut h.spoken).await?;
                    h.playback().await?;
                }
                assert_eq!(posts(&ha).await, expected, "{text} {turn}");
                assert_eq!(turn["admitted"], false, "{text} {turn}");
                assert_eq!(turn["wake_gate"], "missing_initial_name", "{text} {turn}");
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            }
        }
        assert!(h.spoken.try_recv().is_err());
        assert!(h.queries.try_recv().is_err());
        // Explicit split name, verified first action and the one-use
        // continuation remain independent of the private review setting.
        let split = format!("split-{private}");
        h.capture_from(
            "escritorio",
            &split,
            "Next up, prendé la luz del escritorio.",
            Kind::Command,
            0.81,
            "",
        )
        .await?;
        completed(
            &mut h,
            &mut events,
            &split,
            "Luz encendida en el escritorio.",
        )
        .await?;
        expected.push("/api/services/light/turn_on");
        for (i, (kind, score, other)) in [
            (Kind::Command, 0.98, ""),
            (Kind::Command, 0.98, "Prendé la luz"),
            (Kind::FollowUp, 0.0, ""),
        ]
        .into_iter()
        .enumerate()
        {
            let id = format!("permit-{private}-{i}");
            prime(&mut h, &mut events, &format!("parent-{id}")).await?;
            h.clock.advance(1);
            h.capture_from("escritorio", &id, "Prendé la luz", kind, score, other)
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["reason"], "confirmed_light_followup", "{id} {turn}");
            completed(&mut h, &mut events, &id, "Luz encendida en el escritorio.").await?;
            expected.extend([
                "/api/services/light/turn_off",
                "/api/services/light/turn_on",
            ]);
            h.clock.advance(1);
            let next = format!("chained-{id}");
            h.capture_from("escritorio", &next, "Apagá la luz", Kind::Command, 0.98, "")
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &next).await?.payload_json)?;
            assert_eq!(turn["admitted"], false, "{next} {turn}");
            assert_eq!(posts(&ha).await, expected);
        }
    }
    h.stop().await?;
    assert_eq!(posts(&ha).await, expected);
    Ok(())
}

#[tokio::test]
async fn private_read_only_queries_do_not_lend_an_unnamed_voice_a_control_window() -> Result {
    for private in [true, false] {
        let (mut h, ha, mut events) = setup().await?;
        private_review::private_mode(&mut h, true).await?;
        if !private {
            private_review::private_mode(&mut h, false).await?;
        }
        h.capture_from(
            "escritorio",
            "state",
            "¿Cómo está la luz del escritorio?",
            Kind::Command,
            0.98,
            "",
        )
        .await?;
        completed(&mut h, &mut events, "state", "La luz está apagada.").await?;
        h.clock.advance(1);
        h.capture_from(
            "escritorio",
            "after-state",
            "Prendé la luz",
            Kind::FollowUp,
            0.0,
            "",
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
        h.stop().await?;
        assert!(posts(&ha).await.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn a_barge_in_preserves_the_action_but_never_opens_the_light_window() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    *h.next_stop.lock().await = Some(support::PlaybackStop::BargeIn);
    h.capture_from(
        "escritorio",
        "cut",
        "Nexa, apagá la luz",
        Kind::Command,
        0.81,
        "",
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz apagada en el escritorio."
    );
    let first = receive(&mut h.played).await?;
    let cancel = receive(&mut h.cancelled).await?;
    assert_eq!(cancel.barge_in_token, first.barge_in_token);
    assert_eq!(cancel.zone_id, "zone_escritorio");
    for status in ["started", "cancelled"] {
        let msg = event(&mut events, Event::Tts, "cut").await?;
        assert_eq!(
            serde_json::from_str::<Value>(&msg.payload_json)?["status"],
            status
        );
    }

    h.clock.advance(1);
    let rejected = attempt(&mut h, &mut events, "silent", Kind::Command, 0.596, "").await?;
    assert_eq!(rejected["admitted"], false);
    h.capture_from(
        "escritorio",
        "independent",
        "Nexa, ¿cómo está la luz del escritorio?",
        Kind::Command,
        0.99,
        "",
    )
    .await?;
    completed(&mut h, &mut events, "independent", "La luz está apagada.").await?;
    let turns = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Value = serde_json::from_str(&turns.payload_json)?;
    let row = rows
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["conversation_id"] == "cut"))
        .ok_or("missing action")?;
    let routing = &row["routing"];
    assert_eq!(routing["actions"].as_array().map(Vec::len), Some(1));
    assert_eq!(routing["executed_status"], "confirmed");
    assert_eq!(routing["playback_status"], "cancelled");
    assert_ne!(routing["status"], "failed");
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health.detail.contains("voice_failed=0;"),
        "{}",
        health.detail
    );
    assert!(h.cancelled.try_recv().is_err());
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}

#[tokio::test]
async fn one_short_switch_after_confirmation_on_either_capture_path() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, kind, score, text) in [
        ("fresh-wake", Kind::Command, 0.596, "Prendé la luz."),
        (
            "room-wake",
            Kind::Command,
            0.42,
            "Prendé la luz del escritorio",
        ),
        ("native", Kind::FollowUp, 0.0, "Encendé la luz"),
    ] {
        prime(&mut h, &mut events, &format!("open-{id}")).await?;
        h.clock.advance(1);
        h.capture_from("escritorio", id, text, kind, score, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{id}: {turn:?}");
        assert_eq!(turn["reason"], "confirmed_light_followup");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        completed(&mut h, &mut events, id, "Luz encendida en el escritorio.").await?;
        h.clock.advance(1);
        let chained = format!("chained-{id}");
        h.capture_from(
            "escritorio",
            &chained,
            "Apagá la luz",
            Kind::Command,
            0.65,
            "",
        )
        .await?;
        let rejected: Value = serde_json::from_str(
            &event(&mut events, Event::Turn, &chained)
                .await?
                .payload_json,
        )?;
        assert_eq!(rejected["admitted"], false, "{id}: {rejected:?}");
        assert!(h.spoken.try_recv().is_err());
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
    assert!(
        conversations
            .payload_json
            .contains("confirmed_light_followup")
    );
    assert!(conversations.payload_json.contains("executed_status"));
    assert!(
        !conversations
            .payload_json
            .contains("Prendé la luz del escritorio")
    );
    assert!(!conversations.payload_json.contains("Encendé la luz"));
    h.stop().await?;
    assert_eq!(
        posts(&ha).await,
        [
            "/api/services/light/turn_off",
            "/api/services/light/turn_on"
        ]
        .repeat(3)
    );
    Ok(())
}

#[tokio::test]
async fn a_light_continuation_cannot_cross_rooms_or_route_ambiguous_speech() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let cases = [
        ("weak-stt", "__weak_light__", Kind::Command, 0.8, "", 1),
        (
            "alias",
            "Next up, encendé la luz del escritorio",
            Kind::FollowUp,
            0.0,
            "",
            1,
        ),
        (
            "foreign",
            "Prendé la luz del living",
            Kind::Command,
            0.65,
            "",
            1,
        ),
        (
            "follow-foreign",
            "Prendé la luz del living",
            Kind::FollowUp,
            0.0,
            "",
            1,
        ),
        ("unclear", "¿Prendé la luz?", Kind::Command, 0.81, "", 1),
        (
            "shadow",
            "Prendé la luz",
            Kind::Command,
            0.65,
            "apagá la luz",
            1,
        ),
        ("elapsed", "Prendé la luz", Kind::Command, 0.66, "", 8),
        ("weak", "Prendé la luz", Kind::Command, 0.19, "", 1),
        (
            "reserve",
            "Prendé la luz",
            Kind::RecoveredCommand,
            0.75,
            "",
            1,
        ),
        (
            "other",
            "Prendé el aire en frío",
            Kind::FollowUp,
            0.0,
            "",
            1,
        ),
    ];
    for (id, text, kind, score, shadow, delay) in cases {
        prime(&mut h, &mut events, &format!("open-{id}")).await?;
        h.clock.advance(delay);
        h.capture_from("escritorio", id, text, kind, score, shadow)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{id}: {turn:?}");
        let again = attempt(
            &mut h,
            &mut events,
            &format!("after-{id}"),
            Kind::Command,
            0.62,
            "",
        )
        .await?;
        assert_eq!(again["admitted"], false);
        assert_eq!(again["reason"], "unverified_wake");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(h.spoken.try_recv().is_err());
    }
    h.stop().await?;
    assert_eq!(
        posts(&ha).await,
        vec!["/api/services/light/turn_off"; cases.len()]
    );
    Ok(())
}

#[tokio::test]
async fn an_unbound_desk_consumes_the_followup_without_operating_the_lamp() -> Result {
    for (kind, score) in [(Kind::Command, 0.42), (Kind::FollowUp, 0.0)] {
        let (mut h, ha, mut events) = setup().await?;
        prime(&mut h, &mut events, "open-room").await?;
        h.clock.advance(1);
        h.capture_from(
            "escritorio",
            "room",
            "Prendé el escritorio",
            kind,
            score,
            "",
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "room").await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{kind:?}: {turn}");
        assert_eq!(turn["reason"], "unverified_light_followup");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        h.clock.advance(1);
        h.capture_from(
            "escritorio",
            "after",
            "Prendé la luz",
            Kind::FollowUp,
            0.0,
            "",
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        assert!(h.queries.try_recv().is_err());
        assert!(h.spoken.try_recv().is_err());
        let history = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(
                    Role::Operator,
                    &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
                )),
                ..Default::default()
            })
            .await?
            .into_inner()
            .payload_json;
        assert!(history.contains("executed_status"));
        let lower = history.to_lowercase();
        assert!(!lower.contains("prendé el escritorio"));
        assert!(!lower.contains("prende el escritorio"));
        h.stop().await?;
        assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    }
    Ok(())
}

#[tokio::test]
async fn explicit_light_switches_reach_the_same_office_entity_without_a_secondary_recognizer()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (index, phrase) in [
        "Nexa, apagá la luz del escritorio.",
        "Nexa, apagá la luz.",
        "Nexa. Apagá la luz del escritorio.",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("office-off-{index}");
        h.capture_from("escritorio", &id, phrase, Kind::Command, 0.55, "")
            .await?;
        completed(&mut h, &mut events, &id, "Luz apagada en el escritorio.").await?;
        h.clock.advance(1);
    }
    // The same room has a permitted lamp, but no configured Cosmos plan.
    // The direct request after three lamp confirmations must ask for a target.
    h.capture_from(
        "escritorio",
        "unbound",
        "Nexa, apagá el escritorio.",
        Kind::Command,
        0.55,
        "",
    )
    .await?;
    completed(
        &mut h,
        &mut events,
        "unbound",
        "¿A qué dispositivo te referís?",
    )
    .await?;
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(posts(&ha).await, vec!["/api/services/light/turn_off"; 3]);
    Ok(())
}

#[tokio::test]
async fn a_weak_named_fragment_gets_one_local_prompt_without_sending_remembering_or_guessing()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, kind, score) in [
        ("fragment", Kind::Command, 0.55),
        ("second", Kind::FollowUp, 0.0),
    ] {
        if kind == Kind::FollowUp {
            prime(&mut h, &mut events, "before-fragment").await?;
            h.clock.advance(1);
        }
        h.capture_from("escritorio", id, "__weak_fragment__", kind, score, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{id}: {turn:?}");
        assert_eq!(turn["reason"], "weak_named_fragment");
        assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
        completed(
            &mut h,
            &mut events,
            id,
            "No entendí bien. Repetí mi nombre y el pedido.",
        )
        .await?;
        h.clock.advance(1);
        let next = format!("after-{id}");
        h.capture_from(
            "escritorio",
            &next,
            "Prendé la luz",
            Kind::Command,
            0.55,
            "",
        )
        .await?;
        let rejected: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &next).await?.payload_json)?;
        assert_eq!(rejected["admitted"], false);
        assert!(h.queries.try_recv().is_err());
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
    assert!(!conversations.payload_json.contains("weak_named_fragment"));
    assert!(!conversations.payload_json.contains("ejemplo"));
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}

async fn attempt(
    h: &mut Harness,
    events: &mut Events,
    id: &str,
    kind: Kind,
    score: f32,
    shadow: &str,
) -> Result<Value> {
    h.capture_from("escritorio", id, "Prendé la luz", kind, score, shadow)
        .await?;
    Ok(serde_json::from_str(
        &event(events, Event::Turn, id).await?.payload_json,
    )?)
}

#[tokio::test]
async fn expired_or_replaced_context_never_blocks_an_independent_command() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, delay, score, shadow) in [
        ("strong-after-expiry", 180, 0.99, ""),
        ("matching-after-expiry", 180, 0.62, "prendé la luz"),
        ("strong-fresh", 1, 0.98, ""),
        ("matching-fresh", 1, 0.62, "prendé la luz"),
    ] {
        prime(&mut h, &mut events, &format!("open-{id}")).await?;
        h.clock.advance(delay);
        let out = attempt(&mut h, &mut events, id, Kind::Command, score, shadow).await?;
        assert_eq!(out["admitted"], true, "{id}: {out:?}");
        assert_ne!(out["reason"], "confirmed_light_followup");
        completed(&mut h, &mut events, id, "Luz encendida en el escritorio.").await?;
        h.clock.advance(1);
    }
    h.stop().await?;
    assert_eq!(
        posts(&ha).await,
        [
            "/api/services/light/turn_off",
            "/api/services/light/turn_on"
        ]
        .repeat(4)
    );
    Ok(())
}

#[tokio::test]
async fn an_order_heard_elsewhere_never_lends_its_room_to_a_weak_wake() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for id in ["foreign-weak", "foreign-time"] {
        let first = format!("before-{id}");
        h.capture_from(
            "living",
            &first,
            "Nexa, apagá la luz del escritorio",
            Kind::Command,
            0.75,
            "",
        )
        .await?;
        completed(&mut h, &mut events, &first, "Luz apagada en el escritorio.").await?;
        h.clock.advance(1);
        if id == "foreign-weak" {
            h.capture_from("living", id, "Prendé la luz", Kind::Command, 0.64, "")
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
            assert_eq!(turn["admitted"], false);
        } else {
            h.capture_from("living", id, "Qué hora es", Kind::FollowUp, 0.0, "")
                .await?;
            assert!(receive(&mut h.spoken).await?.contains("Son las"));
            h.playback().await?;
        }
    }
    h.stop().await?;
    assert_eq!(posts(&ha).await, vec!["/api/services/light/turn_off"; 2]);
    Ok(())
}

#[tokio::test]
async fn accepted_without_observation_does_not_authorize_a_second_switch() -> Result {
    let (mut h, ha, mut events) = setup_with(false, true).await?;
    h.capture_from(
        "escritorio",
        "accepted",
        "Nexa, apagá la luz",
        Kind::Command,
        0.77,
        "",
    )
    .await?;
    completed(&mut h, &mut events, "accepted", "Mandé la orden.").await?;
    h.clock.advance(1);
    let turn = attempt(
        &mut h,
        &mut events,
        "after-accepted",
        Kind::Command,
        0.66,
        "",
    )
    .await?;
    assert_eq!(turn["admitted"], false, "{turn:?}");
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}

#[tokio::test]
async fn the_second_action_still_needs_its_own_grant() -> Result {
    let (mut h, ha, mut events) = setup_with(true, false).await?;
    prime(&mut h, &mut events, "only-off").await?;
    h.clock.advance(1);
    let turn = attempt(&mut h, &mut events, "denied", Kind::Command, 0.75, "").await?;
    assert_eq!(turn["admitted"], true);
    completed(&mut h, &mut events, "denied", "No pude enviar la orden.").await?;
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}

#[tokio::test]
async fn a_voice_disconnect_between_commands_clears_the_confirmation() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    prime(&mut h, &mut events, "before-disconnect").await?;
    h.interrupt_and_stall_audio().await?;
    tokio::time::timeout(Duration::from_secs(9), async {
        loop {
            let health = h.client.get_health(v1::Empty {}).await?.into_inner();
            if health.detail.contains("voice_stream=connected")
                && health.detail.contains("stream_losses=1")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        Ok::<_, tonic::Status>(())
    })
    .await??;
    h.clock.advance(5);
    let turn = attempt(
        &mut h,
        &mut events,
        "after-reconnect",
        Kind::Command,
        0.61,
        "",
    )
    .await?;
    assert_eq!(turn["admitted"], false);
    assert_eq!(turn["reason"], "unverified_wake");
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}

#[tokio::test]
async fn a_brightness_slot_on_turn_on_preserves_the_general_followup() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.capture_from(
        "escritorio",
        "brightness",
        "Nexa, prendé la luz al 50%",
        Kind::Command,
        0.75,
        "",
    )
    .await?;
    completed(
        &mut h,
        &mut events,
        "brightness",
        "En el escritorio, la luz está al 50 por ciento.",
    )
    .await?;
    h.clock.advance(1);
    h.capture_from(
        "escritorio",
        "ordinary",
        "Apagá la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "ordinary")
            .await?
            .payload_json,
    )?;
    assert_eq!(turn["admitted"], true);
    assert_ne!(turn["reason"], "confirmed_light_followup");
    completed(
        &mut h,
        &mut events,
        "ordinary",
        "Luz apagada en el escritorio.",
    )
    .await?;
    h.stop().await?;
    assert_eq!(
        posts(&ha).await,
        [
            "/api/services/light/turn_on",
            "/api/services/light/turn_off"
        ]
    );
    Ok(())
}

const VOSEO_READ: &str = "Nexa, ¿me decís si quedó prendida la luz del escritorio?";

async fn queue_voiced_query(h: &Harness) -> Result {
    h.capture_clip(
        VOSEO_READ,
        v1::AudioUtterance {
            utterance_id: "direct-query".into(),
            room_id: "escritorio".into(),
            kind: Kind::Command.into(),
            wake_score: 0.8,
            uncontested_wake: true,
            ..Default::default()
        },
    )
    .await
}

#[tokio::test]
async fn voseo_read_cannot_bridge_a_stream_loss_during_recognition() -> Result {
    for disconnect in [false, true] {
        let (mut h, ha, mut events) = setup().await?;
        // The mock reports the STT mode before taking this lock. Do not
        // let the answer race the subscription's disconnect handler.
        let blocked = h.hold_transcription().await;
        queue_voiced_query(&h).await?;
        assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
        if disconnect {
            h.interrupt_and_stall_audio().await?;
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let d = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
                    if d.split("; ").any(|s| s == "stream_losses=1") {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                Ok::<_, tonic::Status>(())
            })
            .await??;
        }
        drop(blocked);
        let turn: Value = serde_json::from_str(
            &event(&mut events, Event::Turn, "direct-query")
                .await?
                .payload_json,
        )?;
        assert_eq!(turn["admitted"], !disconnect);
        if disconnect {
            assert_eq!(turn["reason"], "unverified_light_state");
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        } else {
            assert_eq!(turn["reason"], "named_local_read");
            completed(&mut h, &mut events, "direct-query", "La luz está apagada.").await?;
        }
        assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
        let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
        let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
        h.stop().await?;
        assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
        assert!(posts(&ha).await.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn voseo_read_consumes_a_confirmed_switch_and_grants_no_next_command() -> Result {
    // A failed follow-up could itself consume the opportunity. Exercise
    // each parent as the first attempt in a fresh session.
    for (private, parent) in [
        (false, "switch"),
        (true, "switch"),
        (false, "direct-query"),
        (true, "direct-query"),
    ] {
        let (mut h, ha, mut events) = setup().await?;
        if private {
            private_review::private_mode(&mut h, true).await?;
        }
        prime(&mut h, &mut events, "switch").await?;
        h.clock.advance(1);
        queue_voiced_query(&h).await?;
        let turn: Value = serde_json::from_str(
            &event(&mut events, Event::Turn, "direct-query")
                .await?
                .payload_json,
        )?;
        assert_eq!(turn["reason"], "named_local_read");
        completed(&mut h, &mut events, "direct-query", "La luz está apagada.").await?;
        h.clock.advance(1);
        h.capture_clip(
            "Prendé la luz",
            v1::AudioUtterance {
                room_id: "escritorio".into(),
                utterance_id: "after-query".into(),
                follow_up_of: parent.into(),
                kind: Kind::FollowUp.into(),
                ..Default::default()
            },
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        let again = attempt(&mut h, &mut events, "no-name", Kind::Command, 0.61, "").await?;
        assert_eq!(again["admitted"], false);
        assert_eq!(again["reason"], "unverified_wake");
        h.stop().await?;
        assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    }
    Ok(())
}

#[tokio::test]
async fn a_state_followup_after_a_switch_is_read_locally_and_spends_the_opportunity() -> Result {
    status_spends_the_light_window(Kind::FollowUp, 0.0).await
}

#[tokio::test]
async fn a_local_light_question_below_the_general_floor_also_closes_a_confirmed_window() -> Result {
    status_spends_the_light_window(Kind::Command, 0.596).await
}

async fn status_spends_the_light_window(kind: Kind, score: f32) -> Result {
    let (mut h, ha, mut events) = setup().await?;
    prime(&mut h, &mut events, "before-status").await?;
    h.clock.advance(1);
    h.capture_from(
        "escritorio",
        "status",
        "¿Cómo está la luz del escritorio?",
        kind,
        score,
        "",
    )
    .await?;
    if kind == Kind::Command {
        let turn: Value = serde_json::from_str(
            &event(&mut events, Event::Turn, "status")
                .await?
                .payload_json,
        )?;
        assert_eq!(turn["reason"], "acoustic_state_query");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    completed(&mut h, &mut events, "status", "La luz está apagada.").await?;
    h.clock.advance(1);
    let again = attempt(&mut h, &mut events, "after-status", Kind::Command, 0.61, "").await?;
    assert_eq!(again["admitted"], false);
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}

#[tokio::test]
async fn a_disputed_fragment_never_requests_a_repeat_or_reaches_a_model() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.capture_from(
        "escritorio",
        "disputed",
        "__weak_fragment__",
        Kind::Command,
        0.55,
        "otra frase",
    )
    .await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "disputed")
            .await?
            .payload_json,
    )?;
    assert_eq!(turn["reason"], "fragment_vetoed");
    assert_eq!(turn["admitted"], false);
    assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
    assert!(h.spoken.try_recv().is_err());
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn command_review_compares_only_on_device_never_reissues_a_home_order_and_pauses() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let admin = Some(actor(Role::Operator, &[P::AdminManage]));
    let read = v1::ActorRequest {
        actor: admin.clone(),
    };
    let initial = h
        .client
        .get_command_review(read.clone())
        .await?
        .into_inner();
    assert!(!initial.enabled);
    let enable = v1::SetCommandReviewRequest {
        actor: admin.clone(),
        enabled: Some(true),
        consent_confirmed: true,
        conversation_consent_confirmed: false,
        expected_revision: initial.revision,
    };
    for forbidden in [
        Some(actor(Role::Home, &[P::HomeControl])),
        Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        Some(actor(Role::Evaluator, &[P::AdminManage])),
    ] {
        assert!(
            h.client
                .get_command_review(v1::ActorRequest {
                    actor: forbidden.clone()
                })
                .await
                .is_err()
        );
        assert!(
            h.client
                .set_command_review(v1::SetCommandReviewRequest {
                    actor: forbidden,
                    ..enable.clone()
                })
                .await
                .is_err()
        );
    }
    prime(&mut h, &mut events, "before").await?;
    assert_eq!(
        h.client
            .get_command_review(read.clone())
            .await?
            .into_inner()
            .retained,
        0
    );
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let status = h
        .client
        .set_command_review(enable.clone())
        .await?
        .into_inner();
    assert!(status.enabled && !status.persistence_failed);
    h.clock.advance(3);
    prime(&mut h, &mut events, "opted-in").await?;
    assert_eq!(
        h.client
            .get_command_review(read.clone())
            .await?
            .into_inner()
            .retained,
        1
    );
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let measured = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let status = h
                .client
                .get_command_review(read.clone())
                .await?
                .into_inner();
            if status.compared == 1 {
                break Ok::<_, tonic::Status>(status);
            }
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
    })
    .await??;
    assert_eq!(
        (measured.errors, measured.matches_160, measured.matches_320),
        (0, 1, 1)
    );
    for _ in 0..2 {
        assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    }
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"; 2]);
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    assert!(h.queries.try_recv().is_err() && h.observations.try_recv().is_err());
    h.clock.advance(1);
    h.capture_from(
        "escritorio",
        "private",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    completed(
        &mut h,
        &mut events,
        "private",
        "Luz encendida en el escritorio.",
    )
    .await?;
    assert_eq!(
        h.client
            .get_command_review(read.clone())
            .await?
            .into_inner()
            .retained,
        1
    );
    h.client
        .mutate_memory_item(v1::MemoryMutationRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::ConversationsRead, P::AdminManage],
            )),
            operation: "erase_conversation".into(),
            target_id: "opted-in".into(),
            payload_json: String::new(),
        })
        .await?;
    let erased = h
        .client
        .get_command_review(read.clone())
        .await?
        .into_inner();
    assert!(erased.enabled);
    assert_eq!((erased.retained, erased.compared), (0, 0));
    h.clock.advance(3);
    prime(&mut h, &mut events, "new-after-erasure").await?;
    assert_eq!(
        h.client
            .get_command_review(read.clone())
            .await?
            .into_inner()
            .retained,
        1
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
    assert!(!paused.enabled && !paused.persistence_failed);
    assert_eq!(
        (
            paused.retained,
            paused.compared,
            paused.matches_160,
            paused.matches_320
        ),
        (0, 0, 0, 0)
    );
    assert!(h.client.set_command_review(enable).await.is_err());
    h.clock.advance(3);
    prime(&mut h, &mut events, "visitors").await?;
    assert_eq!(
        h.client
            .get_command_review(read)
            .await?
            .into_inner()
            .retained,
        0
    );
    h.stop().await
}

#[tokio::test]
async fn command_review_only_rereads_status_for_the_same_target_and_never_repeats_an_action()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    let actor = Some(actor(Role::Operator, &[P::AdminManage]));
    let read = v1::ActorRequest {
        actor: actor.clone(),
    };
    let initial = h
        .client
        .get_command_review(read.clone())
        .await?
        .into_inner();
    h.client
        .set_command_review(v1::SetCommandReviewRequest {
            actor,
            enabled: Some(true),
            expected_revision: initial.revision,
            consent_confirmed: true,
            conversation_consent_confirmed: false,
        })
        .await?;
    h.clock.advance(3);
    // Synchronize the simulated state before asking a status question.
    prime(&mut h, &mut events, "seed-status").await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    for (id, reply) in [
        ("__unclear_status__", "La luz está apagada."),
        (
            "__wrong_room__",
            "¿Qué dispositivo y qué habitación querés consultar?",
        ),
        (
            "__another_order__",
            "¿Qué dispositivo y qué habitación querés consultar?",
        ),
    ] {
        h.clock.advance(1);
        h.capture_from("escritorio", id, id, Kind::Command, 0.83, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["reason"], "acoustic_state_query", "{id}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        completed(&mut h, &mut events, id, reply).await?;
        for _ in 0..2 {
            assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
        }
    }
    assert_eq!(
        h.client
            .get_command_review(read)
            .await?
            .into_inner()
            .retained,
        1
    );
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn ambiguous_local_lights_prompt_once_without_llm_history_or_home_calls() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, phrase, reason, reply) in [
        (
            "missing-place",
            "Next up, prendé la luz.",
            "ask_explicit_room",
            "Repetí mi nombre y el pedido con la habitación.",
        ),
        (
            "missing-status",
            "Next up, ¿cómo está la luz?",
            "ask_explicit_room",
            "Repetí mi nombre y el pedido con la habitación.",
        ),
        (
            "faint-verb",
            "__unclear_light__",
            "weak_named_fragment",
            "No entendí bien. Repetí mi nombre y el pedido.",
        ),
        (
            "clipped-room",
            "__clipped_room__",
            "weak_named_fragment",
            "No entendí bien. Repetí mi nombre y el pedido.",
        ),
        (
            "faint-direction",
            "__unclear_direction__",
            "weak_named_fragment",
            "No entendí bien. Repetí mi nombre y el pedido.",
        ),
    ] {
        h.clock.advance(1);
        h.capture_from("escritorio", id, phrase, Kind::Command, 0.63, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["reason"], reason, "{id}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        completed(&mut h, &mut events, id, reply).await?;
    }
    let rows = h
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
        serde_json::from_str::<Value>(&rows.payload_json)?,
        json!([])
    );
    assert!(posts(&ha).await.is_empty());
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

async fn enable_comparison(h: &mut Harness) -> Result<v1::ActorRequest> {
    let read = v1::ActorRequest {
        actor: Some(actor(Role::Operator, &[P::AdminManage])),
    };
    let revision = h
        .client
        .get_command_review(read.clone())
        .await?
        .into_inner()
        .revision;
    h.client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: read.actor.clone(),
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: false,
            expected_revision: revision,
        })
        .await?;
    h.clock.advance(3);
    Ok(read)
}

fn solo(id: &str, score: f32) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: score,
        uncontested_wake: true,
        ..Default::default()
    }
}

#[tokio::test]
async fn split_name_local_switch_requires_an_uncontested_direct_wake_and_never_opens_a_window()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    let read = enable_comparison(&mut h).await?;
    for (id, request, reply) in [
        (
            "solo-on",
            "Next up, prendé la luz.",
            "Luz encendida en el escritorio.",
        ),
        (
            "solo-off",
            "Next up, ¡apagá la luz!",
            "Luz apagada en el escritorio.",
        ),
        (
            "solo-plural",
            "Next up, encendé las luces",
            "Luz encendida en el escritorio.",
        ),
    ] {
        h.clock.advance(1);
        h.capture_clip(request, solo(id, 0.667)).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["reason"], "uncontested_local_light", "{turn:?}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        completed(&mut h, &mut events, id, reply).await?;
        h.clock.advance(1);
        let next = attempt(
            &mut h,
            &mut events,
            &format!("{id}-chain"),
            Kind::Command,
            0.65,
            "",
        )
        .await?;
        assert_eq!(next["admitted"], false);
    }
    h.capture_from(
        "escritorio",
        "native-chain",
        "Apagá la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let view = h.client.get_health(v1::Empty {}).await?.into_inner();
            if view.detail.contains("expired_followups=1") {
                return Ok::<(), tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    assert_eq!(
        h.client
            .get_command_review(read)
            .await?
            .into_inner()
            .retained,
        0
    );
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        posts(&ha).await,
        [
            "/api/services/light/turn_on",
            "/api/services/light/turn_off",
            "/api/services/light/turn_on"
        ]
    );
    Ok(())
}

#[tokio::test]
async fn split_name_is_not_general_permission_to_use_the_microphone_room() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, request, score, shadow) in [
        ("competition", "Next up, prendé la luz.", 0.91, ""),
        ("competing-plural", "Next up, apagá las luces.", 0.95, ""),
        ("weak-wake", "Next up, prendé la luz.", 0.599, ""),
        ("weak-speech", "__split_weak__", 0.89, ""),
        ("statement", "Next up, ¿prendé la luz?", 0.90, ""),
        ("negation", "Next up, no prendé la luz.", 0.91, ""),
        ("extra", "Next up, prendé la luz y el aire.", 0.92, ""),
        ("dispute", "Next up, prendé la luz.", 0.93, "apagá el aire"),
        ("state", "Next up, ¿cómo está la luz?", 0.94, ""),
        ("brightness", "Next up, prendé la luz al 50%.", 0.95, ""),
        ("other-domain", "Next up, apagá el aire.", 0.96, ""),
    ] {
        let mut clip = solo(id, score);
        clip.uncontested_wake = !id.starts_with("compet");
        clip.parakeet_shadow_text = shadow.into();
        h.clock.advance(1);
        h.capture_clip(request, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if id.starts_with("compet") {
            assert_eq!(turn["reason"], "ask_explicit_room");
        }
        if turn["reason"] == "ask_explicit_room" {
            completed(
                &mut h,
                &mut events,
                id,
                "Repetí mi nombre y el pedido con la habitación.",
            )
            .await?;
        } else {
            assert_eq!(turn["admitted"], false, "{id}: {turn:?}");
        }
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn split_name_review_requires_the_light_and_its_room_and_an_observed_effect() -> Result {
    for reflect in [true, false] {
        let (mut h, ha, mut events) = setup_with(reflect, true).await?;
        let read = enable_comparison(&mut h).await?;
        let id = "explicit-alias";
        h.capture_from(
            "escritorio",
            id,
            "Next up, apagá la luz del escritorio.",
            Kind::Command,
            0.76,
            "",
        )
        .await?;
        completed(
            &mut h,
            &mut events,
            id,
            if reflect {
                "Luz apagada en el escritorio."
            } else {
                "Mandé la orden."
            },
        )
        .await?;
        assert_eq!(
            h.client
                .get_command_review(read.clone())
                .await?
                .into_inner()
                .retained,
            u32::from(reflect)
        );
        if reflect {
            h.clock.advance(1);
            let follow =
                attempt(&mut h, &mut events, "after-alias", Kind::Command, 0.65, "").await?;
            assert_eq!(follow["admitted"], false);
            h.clock.advance(1);
            h.capture_from(
                "escritorio",
                "weak-explicit",
                "__split_weak_explicit__",
                Kind::Command,
                0.89,
                "",
            )
            .await?;
            completed(
                &mut h,
                &mut events,
                "weak-explicit",
                "Luz encendida en el escritorio.",
            )
            .await?;
            assert_eq!(
                h.client
                    .get_command_review(read.clone())
                    .await?
                    .into_inner()
                    .retained,
                1
            );
            h.clock.advance(1);
            h.capture_from(
                "escritorio",
                "explicit-on",
                "Next up, prendé la luz del escritorio.",
                Kind::Command,
                0.565,
                "",
            )
            .await?;
            completed(
                &mut h,
                &mut events,
                "explicit-on",
                "Luz encendida en el escritorio.",
            )
            .await?;
            assert_eq!(
                h.client
                    .get_command_review(read.clone())
                    .await?
                    .into_inner()
                    .retained,
                2
            );
        }
        assert!(h.queries.try_recv().is_err());
        h.stop().await?;
        assert_eq!(posts(&ha).await.len(), if reflect { 3 } else { 1 });
    }
    Ok(())
}

#[tokio::test]
async fn split_name_review_checks_the_target_and_the_current_consent_after_confirmation() -> Result
{
    let (mut h, ha, mut events) = setup_with_delay(true, true, Duration::from_millis(520)).await?;
    let read = enable_comparison(&mut h).await?;
    h.capture_from(
        "living",
        "other-mic",
        "Next up, prendé la luz del escritorio.",
        Kind::Command,
        0.79,
        "",
    )
    .await?;
    completed(
        &mut h,
        &mut events,
        "other-mic",
        "Luz encendida en el escritorio.",
    )
    .await?;
    assert_eq!(
        h.client
            .get_command_review(read.clone())
            .await?
            .into_inner()
            .retained,
        1
    );
    h.clock.advance(1);
    h.capture_from(
        "escritorio",
        "pause-mid-action",
        "Next up, apagá la luz del escritorio.",
        Kind::Command,
        0.84,
        "",
    )
    .await?;
    tokio::time::timeout(Duration::from_secs(3), async {
        while posts(&ha).await.len() < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await?;
    assert_eq!(
        h.client
            .get_command_review(read.clone())
            .await?
            .into_inner()
            .retained,
        1
    );
    let paused = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: read.actor.clone(),
            enabled: Some(false),
            ..Default::default()
        })
        .await?
        .into_inner();
    assert_eq!(paused.retained, 0);
    enable_comparison(&mut h).await?;
    completed(
        &mut h,
        &mut events,
        "pause-mid-action",
        "Luz apagada en el escritorio.",
    )
    .await?;
    assert_eq!(
        h.client
            .get_command_review(read)
            .await?
            .into_inner()
            .retained,
        0
    );
    h.stop().await?;
    assert_eq!(
        posts(&ha).await,
        [
            "/api/services/light/turn_on",
            "/api/services/light/turn_off"
        ]
    );
    Ok(())
}

#[tokio::test]
async fn exclaimed_name_does_not_turn_a_followup_into_a_new_direct_command() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    prime(&mut h, &mut events, "confirmed").await?;
    h.clock.advance(1);
    h.capture_clip(
        "¡Nexa! ¡Prendé la luz!",
        v1::AudioUtterance {
            utterance_id: "continuation".into(),
            room_id: "escritorio".into(),
            kind: Kind::FollowUp.into(),
            uncontested_wake: true,
            wake_score: 0.85,
            ..Default::default()
        },
    )
    .await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "continuation")
            .await?
            .payload_json,
    )?;
    assert!(turn["path"].is_string(), "{turn}");
    assert_ne!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{turn}");
    h.stop().await?;
    assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    Ok(())
}
