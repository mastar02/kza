//! Exercise the real audio subscription, admission, routing, HA and playback
//! receipts. Both state reads and service calls are confined to Wiremock.
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

async fn setup() -> Result<(Harness, MockServer, Events)> {
    let ha = MockServer::start().await;
    let on = Arc::new(AtomicBool::new(false));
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
                let light = json!({"entity_id":"light.escritorio","state":state,"attributes":{}});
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
                on.store(next, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.ha_controls.entities.insert(
            "light.escritorio".into(),
            vec!["turn_on".into(), "turn_off".into()],
        );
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
async fn one_short_switch_after_confirmation_on_either_capture_path() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, kind, score, text) in [
        ("fresh-wake", Kind::Command, 0.596, "Prendé la luz."),
        ("room-wake", Kind::Command, 0.42, "Prendé el escritorio"),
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
    assert!(!conversations.payload_json.contains("Prendé el escritorio"));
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
async fn explicit_light_switches_reach_the_same_office_entity_without_a_secondary_recognizer()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (index, phrase) in [
        "Nexa, apagá la luz del escritorio.",
        "Nexa, apagá la luz.",
        "Nexa, apagá el escritorio.",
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
