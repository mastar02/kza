//! Both user interfaces use the same ordered, idempotent room plan.
//! All state and service calls are intercepted by a private mock server.
#[path = "room_lighting/cancel_off.rs"]
mod cancel_off;

#[path = "room_lighting/ambiguous_source.rs"]
mod ambiguous_source;
#[path = "room_lighting/direct_wishes.rs"]
mod direct_wishes;
#[path = "room_lighting/four_groups.rs"]
mod four_groups;
#[path = "room_lighting/function_grid.rs"]
mod function_grid;
#[path = "room_lighting/local_off.rs"]
mod local_off;
#[path = "room_lighting/multi_rate_queries.rs"]
mod multi_rate_queries;
#[path = "room_lighting/multi_rate_switches.rs"]
mod multi_rate_switches;
#[path = "room_lighting/off_request.rs"]
mod off_request;
#[path = "room_lighting/paired_room.rs"]
mod paired_room;
#[path = "room_lighting/punctuation.rs"]
mod punctuation;
#[path = "room_lighting/stream_end.rs"]
mod stream_end;
#[path = "room_lighting/unsafe_fallback.rs"]
mod unsafe_fallback;
#[path = "room_lighting/voice_disagreement.rs"]
mod voice_disagreement;

#[path = "room_lighting/followup_rooms.rs"]
mod followup_rooms;

use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

const ROOM: &str = "nexa_room.escritorio";
const LIGHT: &str = "light.grupo_escritorio";
const LAMP: &str = "light.fixture";
const STEADY: &str = "light.already_off";
const EFFECT: &str = "switch.escritorio_cosmos";

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Healthy,
    PartiallyOff,
    ForeignMember,
    OfflineEffect,
    RefuseEffect,
}

async fn setup(mode: Mode) -> Result<(Harness, MockServer)> {
    setup_with_verifier(mode, false).await
}

async fn setup_with_verifier(mode: Mode, enabled: bool) -> Result<(Harness, MockServer)> {
    setup_with_refresh(mode, enabled, 1).await
}

async fn setup_with_refresh(
    mode: Mode,
    enabled: bool,
    refresh_s: u64,
) -> Result<(Harness, MockServer)> {
    setup_fixture(mode, enabled, refresh_s, false).await
}

async fn setup_fixture(
    mode: Mode,
    enabled: bool,
    refresh_s: u64,
    capture_model_posts: bool,
) -> Result<(Harness, MockServer)> {
    setup_with_policy(mode, enabled, refresh_s, capture_model_posts, |_| {}).await
}

async fn setup_with_policy(
    mode: Mode,
    enabled: bool,
    refresh_s: u64,
    capture_model_posts: bool,
    change: impl FnOnce(&mut nexa_config::LoadedBundle),
) -> Result<(Harness, MockServer)> {
    setup_with_audio(
        mode,
        enabled,
        refresh_s,
        capture_model_posts,
        change,
        |audio| Arc::new(audio),
    )
    .await
}

async fn setup_with_audio(
    mode: Mode,
    enabled: bool,
    refresh_s: u64,
    capture_model_posts: bool,
    change: impl FnOnce(&mut nexa_config::LoadedBundle),
    client: impl FnOnce(nexa_brain::clients::UdsAudio) -> Arc<dyn nexa_brain::clients::AudioClient>,
) -> Result<(Harness, MockServer)> {
    let ha = MockServer::start().await;
    let second = (mode == Mode::PartiallyOff).then_some(STEADY);
    let lamp = Arc::new(AtomicBool::new(second.is_some()));
    let effect = Arc::new(AtomicBool::new(false));
    for id in ["", LIGHT, LAMP, EFFECT].into_iter().chain(second) {
        let lamp = lamp.clone();
        let effect = effect.clone();
        let endpoint = if id.is_empty() {
            "/api/states".into()
        } else {
            format!("/api/states/{id}")
        };
        let response = move |_: &wiremock::Request| {
            let state = |v: &AtomicBool| {
                if v.load(Ordering::SeqCst) {
                    "on"
                } else {
                    "off"
                }
            };
            let member = if mode == Mode::ForeignMember {
                "light.other"
            } else {
                LAMP
            };
            let status = if mode == Mode::OfflineEffect {
                "unavailable"
            } else {
                state(&effect)
            };
            let members = [member].into_iter().chain(second).collect::<Vec<_>>();
            let mut rows = vec![
                json!({"entity_id":LIGHT,"state":state(&lamp),"attributes":{"entity_id":members}}),
                json!({"entity_id":LAMP,"state":state(&lamp),"attributes":{}}),
                json!({"entity_id":EFFECT,"state":status,"attributes":{}}),
            ];
            if capture_model_posts {
                rows.push(json!({
                    "entity_id":"weather.fixture","state":"sunny",
                    "attributes":{"temperature":21,"humidity":55}
                }));
            }
            if let Some(id) = second {
                rows.push(json!({"entity_id":id,"state":"off","attributes":{}}));
            }
            let body = if id.is_empty() {
                json!(rows)
            } else if let Some(row) = rows.into_iter().find(|r| r["entity_id"] == id) {
                row
            } else {
                return ResponseTemplate::new(404);
            };
            ResponseTemplate::new(200).set_body_json(body)
        };
        Mock::given(method("GET"))
            .and(path(endpoint))
            .respond_with(response)
            .mount(&ha)
            .await;
    }
    for (id, domain, active) in [(LAMP, "light", lamp), (EFFECT, "switch", effect)] {
        for (op, desired) in [("turn_on", true), ("turn_off", false)] {
            let active = active.clone();
            Mock::given(method("POST"))
                .and(path(format!("/api/services/{domain}/{op}")))
                .and(body_json(json!({"entity_id":id})))
                .respond_with(move |_: &wiremock::Request| {
                    if id == EFFECT && mode == Mode::RefuseEffect {
                        return ResponseTemplate::new(400);
                    }
                    active.store(desired, Ordering::SeqCst);
                    ResponseTemplate::new(200).set_body_json(json!([]))
                })
                .mount(&ha)
                .await;
        }
    }
    if let Some(id) = second {
        Mock::given(method("POST"))
            .and(path("/api/services/light/turn_off"))
            .and(body_json(json!({"entity_id":id})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&ha)
            .await;
    }
    let configure = |cfg: &mut nexa_config::LoadedBundle| {
        cfg.core.home_assistant.url = ha.uri();
        if capture_model_posts {
            cfg.core.home_assistant.weather_entity = "weather.fixture".into();
            cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        }
        cfg.core.home_assistant.full_refresh_interval_s = refresh_s;
        cfg.core.audio.wake_threshold = 0.4;
        if enabled {
            cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                room_id: "escritorio".into(),
                verifier_model: "stt/verifier".into(),
            });
        }
        for room in &mut cfg.rooms.rooms {
            if room.room_id == "escritorio" {
                room.default_light = Some(LIGHT.into());
            }
        }
        let grants = &mut cfg.ha_controls;
        for id in [LIGHT, LAMP, EFFECT].into_iter().chain(second) {
            grants
                .entities
                .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        grants.groups.insert(
            LIGHT.into(),
            [LAMP]
                .into_iter()
                .chain(second)
                .map(str::to_owned)
                .collect(),
        );
        grants.room_lighting.insert(
            "escritorio".into(),
            nexa_config::RoomLightingConfig {
                light_group: LIGHT.into(),
                cosmos_switch: EFFECT.into(),
            },
        );
        change(cfg);
    };
    let mut h = Harness::start_options(configure, true, Vec::new(), true, 1, client).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            if !catalog(&mut h).await?.stale {
                return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await??;
    Ok((h, ha))
}

async fn catalog(h: &mut Harness) -> Result<v1::HomeCatalogSnapshot> {
    Ok(h.client
        .get_home_catalog(v1::GetHomeCatalogRequest {
            actor: Some(actor(Role::Home, &[P::HomeRead, P::HomeControl])),
        })
        .await?
        .into_inner())
}
fn panel(id: &str, op: &str) -> v1::HomeActionRequest {
    v1::HomeActionRequest {
        actor: Some(actor(Role::Home, &[P::HomeControl])),
        entity_id: ROOM.into(),
        operation: op.into(),
        request_id: id.into(),
        ..Default::default()
    }
}
async fn sent(ha: &MockServer) -> Vec<String> {
    ha.received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| r.url.path().trim_start_matches("/api/services/").to_owned())
        .collect()
}

#[tokio::test]
async fn whole_room_and_plain_light_are_distinct_and_a_retry_never_reissues_either_step() -> Result
{
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let read_only = h
        .client
        .get_home_catalog(v1::GetHomeCatalogRequest {
            actor: Some(actor(Role::Home, &[P::HomeRead])),
        })
        .await?
        .into_inner();
    assert!(!read_only.entities.iter().any(|e| e.entity_id == ROOM));
    let catalog_before = catalog(&mut h).await?;
    let group = catalog_before
        .entities
        .iter()
        .find(|e| e.entity_id == ROOM)
        .ok_or("configured room control missing")?;
    assert!(group.available);
    assert_eq!(
        group.voice_example.as_deref(),
        Some("Nexa, prendé el escritorio")
    );
    assert_eq!(group.capabilities, ["turn_on", "turn_off"]);
    assert!(
        catalog_before
            .rooms
            .iter()
            .any(|r| r.room_id == "escritorio"
                && r.entity_ids.contains(&ROOM.to_owned())
                && r.default_light == LIGHT)
    );
    for (id, text, reply) in [
        (
            "lamp-on",
            "Nexa, prendé la luz.",
            "Luz encendida en el escritorio.",
        ),
        (
            "room-on",
            "Nexa, prendé el escritorio.",
            "Luces encendidas y Cosmos activado en el escritorio.",
        ),
        (
            "room-off",
            "Next up, apagá el escritorio.",
            "Cosmos detenido y luces apagadas en el escritorio.",
        ),
    ] {
        h.clock.advance(10);
        let secondary = if id == "room-on" { text } else { "" };
        h.capture_from("escritorio", id, text, Kind::Command, 0.72, secondary)
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, reply, "{text}");
        h.playback().await?;
        let rows = catalog(&mut h).await?;
        let state = rows
            .entities
            .iter()
            .find(|e| e.entity_id == ROOM)
            .ok_or("configured room control missing")?;
        assert_eq!(
            state.state,
            match id {
                "lamp-on" => "mixed",
                "room-on" => "on",
                _ => "off",
            }
        );
    }
    assert_eq!(
        sent(&ha).await,
        [
            "light/turn_on",
            "light/turn_on",
            "switch/turn_on",
            "switch/turn_off",
            "light/turn_off"
        ]
    );
    for op in ["turn_on", "turn_off"] {
        let req = panel(&format!("panel-{op}"), op);
        let done = h
            .client
            .execute_home_action(req.clone())
            .await?
            .into_inner();
        assert_eq!(done.status, "confirmed");
        assert_eq!(done.effects.len(), 2);
        assert_eq!(
            done.effects[0].entity_id,
            if op == "turn_on" { LAMP } else { EFFECT }
        );
        assert_eq!(h.client.execute_home_action(req).await?.into_inner(), done);
    }
    assert_eq!(
        &sent(&ha).await[5..],
        [
            "light/turn_on",
            "switch/turn_on",
            "switch/turn_off",
            "light/turn_off"
        ]
    );
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn room_lighting_fails_closed_before_dispatch_and_reports_partial_receipts() -> Result {
    for mode in [Mode::ForeignMember, Mode::OfflineEffect, Mode::RefuseEffect] {
        let (mut h, ha) = setup(mode).await?;
        let available = catalog(&mut h)
            .await?
            .entities
            .iter()
            .find(|e| e.entity_id == ROOM)
            .ok_or("configured room control missing")?
            .available;
        assert_eq!(available, mode == Mode::RefuseEffect);
        let mut denied = panel("no-grant", "turn_on");
        denied.actor = Some(actor(Role::Home, &[P::HomeRead]));
        assert_eq!(
            h.client
                .execute_home_action(denied)
                .await
                .unwrap_err()
                .code(),
            Code::PermissionDenied
        );
        let mut foreign = panel("unconfigured", "turn_on");
        foreign.entity_id = "nexa_room.living".into();
        assert_eq!(
            h.client
                .execute_home_action(foreign)
                .await
                .unwrap_err()
                .code(),
            Code::PermissionDenied
        );
        let mut invalid = panel("dimmer", "brightness");
        invalid.params.insert("brightness_pct".into(), "42".into());
        assert_eq!(
            h.client
                .execute_home_action(invalid)
                .await
                .unwrap_err()
                .code(),
            Code::PermissionDenied
        );
        let receipt = h
            .client
            .execute_home_action(panel("go", "turn_on"))
            .await?
            .into_inner();
        if mode == Mode::RefuseEffect {
            assert_eq!(receipt.status, "partial");
            assert_eq!(receipt.effects[1].status, "rejected");
            let stop = h
                .client
                .execute_home_action(panel("stop", "turn_off"))
                .await?
                .into_inner();
            assert_eq!(stop.effects[1].status, "not_sent");
            assert_eq!(
                sent(&ha).await,
                ["light/turn_on", "switch/turn_on", "switch/turn_off"]
            );
        } else {
            assert_eq!(receipt.status, "not_sent");
            assert!(sent(&ha).await.is_empty());
        }
        h.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn room_lighting_rejects_weak_wakes_followups_and_compound_shortcuts() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    for (id, text, kind, score) in [
        (
            "conflict",
            "Nexa, prendé el escritorio.",
            Kind::Command,
            0.75,
        ),
        ("no-name", "Prendé el escritorio", Kind::Command, 0.96),
        ("low", "Nexa, prendé el escritorio.", Kind::Command, 0.44),
        (
            "pause-low",
            "Nexa. Prendé el escritorio.",
            Kind::Command,
            0.499,
        ),
        (
            "pause-other",
            "Nexa. Prendé el escritorio.",
            Kind::RecoveredCommand,
            0.84,
        ),
        (
            "pause-dots",
            "Nexa... Prendé el escritorio.",
            Kind::Command,
            0.84,
        ),
        (
            "pause-conflict",
            "Nexa. Prendé el escritorio.",
            Kind::Command,
            0.84,
        ),
        (
            "elision",
            "Nexa, aprendé el escritorio.",
            Kind::Command,
            0.80,
        ),
        (
            "two",
            "Nexa, prendé el escritorio y apagá la luz del living",
            Kind::Command,
            0.87,
        ),
        (
            "other-mic",
            "Nexa, prendé el escritorio.",
            Kind::RecoveredCommand,
            0.84,
        ),
    ] {
        h.clock.advance(10);
        let shadow = if id.ends_with("conflict") {
            "Nexa, apagá el escritorio."
        } else {
            ""
        };
        h.capture_from("escritorio", id, text, kind, score, shadow)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if id == "elision" {
            assert_eq!(turn["admitted"], true, "{turn:?}");
        }
        if turn["admitted"] == true {
            assert_eq!(turn["reason"], "weak_named_fragment", "{id}: {turn:?}");
            assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
            let expected = if id == "elision" {
                "No hice cambios. Repetí mi nombre, decí «encendé» y nombrá la habitación."
            } else {
                "No entendí bien. Repetí mi nombre y el pedido."
            };
            assert_eq!(receive(&mut h.spoken).await?, expected, "{id}");
            h.playback().await?;
            let notice: Value =
                serde_json::from_str(&event(&mut events, Event::Tts, id).await?.payload_json)?;
            assert_eq!(notice["text"], expected, "{id}");
        }
    }
    assert!(sent(&ha).await.is_empty());
    assert!(h.queries.try_recv().is_err());
    let recent = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    assert!(!recent.payload_json.contains("elision"));
    h.stop().await
}

#[tokio::test]
async fn explicit_room_verbs_keep_the_order_of_both_effects() -> Result {
    verify_room_verbs("Nexa,").await
}

#[tokio::test]
async fn polite_room_and_light_instructions_preserve_the_intended_scope_and_order() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    for (i, (text, expected)) in [
        (
            "Nexa, prendé el escritorio, por favor.",
            "Luces encendidas y Cosmos activado en el escritorio.",
        ),
        (
            "Nexa, apagame el escritorio, porfa!",
            "Cosmos detenido y luces apagadas en el escritorio.",
        ),
        (
            "Nexa, encendeme la luz, por favor.",
            "Luz encendida en el escritorio.",
        ),
        (
            "Nexa, apagame la luz, porfa.",
            "Luz apagada en el escritorio.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(10);
        h.capture_from(
            "escritorio",
            &format!("polite-{i}"),
            text,
            Kind::Command,
            0.81,
            "",
        )
        .await?;
        assert_eq!(receive(&mut h.spoken).await?, expected, "{text}");
        h.playback().await?;
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        sent(&ha).await,
        [
            "light/turn_on",
            "switch/turn_on",
            "switch/turn_off",
            "light/turn_off",
            "light/turn_on",
            "light/turn_off"
        ]
    );
    Ok(())
}

#[tokio::test]
async fn learning_is_not_an_order_even_when_both_recognizers_agree() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    for (i, (text, whole)) in [
        ("Nexa, aprende la luz", false),
        ("Nexa, aprende el escritorio", true),
        ("Nexa, aprendé la luz del escritorio.", false),
        ("Nexa, aprender el escritorio.", true),
        ("Nexa, a aprender la luz.", false),
        ("Nexa, aprender a luz.", false),
    ]
    .into_iter()
    .enumerate()
    {
        for (j, other) in ["", text].into_iter().enumerate() {
            let id = format!("learning-{i}-{j}");
            h.clock.advance(10);
            h.capture_from("escritorio", &id, text, Kind::Command, 0.97, other)
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], true, "{text} {turn}");
            let expected = if whole {
                "No hice cambios. Repetí mi nombre, decí «encendé» y nombrá la habitación."
            } else {
                "No entendí bien. Repetí mi nombre y el pedido."
            };
            let response = receive(&mut h.spoken).await?;
            h.playback().await?;
            assert_eq!(sent(&ha).await, Vec::<String>::new(), "{text} {turn}");
            assert_eq!(response, expected, "{text} {turn}");
            assert_eq!(turn["reason"], "weak_named_fragment");
            assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
        }
    }
    h.capture_from(
        "escritorio",
        "no-window",
        "prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_different_name_and_contradictory_verb_never_authorize_the_room() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    let near_name = "Nexus, prende la luz";
    let learning = "Nexa, aprende la luz";
    let command = "Nexa, prende la luz";
    for (i, (text, score, other)) in [
        (near_name, 0.72, ""),
        (near_name, 0.99, ""),
        (near_name, 0.99, near_name),
        (near_name, 0.99, command),
        (command, 0.99, near_name),
        (learning, 0.99, command),
        (command, 0.99, learning),
        ("Nexa, no prendas la luz.", 0.99, command),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("ambiguous-{i}");
        h.capture_from("escritorio", &id, text, Kind::Command, score, other)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{text} {other} {turn}");
        assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
    }
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_single_period_after_the_name_keeps_the_explicit_room_and_order_of_effects() -> Result {
    verify_room_verbs("Nexa.").await
}

async fn verify_room_verbs(prefix: &str) -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    for (i, verb) in ["prendé", "prende", "encendé", "enciende"]
        .into_iter()
        .enumerate()
    {
        for (command, expected) in [
            (verb, "Luces encendidas y Cosmos activado en el escritorio."),
            (
                "apagá",
                "Cosmos detenido y luces apagadas en el escritorio.",
            ),
        ] {
            h.clock.advance(10);
            h.capture_from(
                "escritorio",
                &format!("{i}-{command}"),
                &format!("{prefix} {command} el escritorio."),
                Kind::Command,
                0.73,
                "",
            )
            .await?;
            assert_eq!(receive(&mut h.spoken).await?, expected, "{command}");
            h.playback().await?;
        }
    }
    h.stop().await?;
    assert_eq!(
        sent(&ha).await,
        [
            "light/turn_on",
            "switch/turn_on",
            "switch/turn_off",
            "light/turn_off"
        ]
        .repeat(4)
    );
    Ok(())
}

async fn room_events(h: &mut Harness) -> Result<tonic::Streaming<v1::LiveRuntimeEvent>> {
    Ok(h.client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner())
}

#[tokio::test]
async fn exclaimed_name_keeps_local_light_separate_from_the_two_step_plan() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    for (i, (request, score, reply)) in [
        (
            "¡Nexa! ¡Prendé la luz!",
            0.60,
            "Luz encendida en el escritorio.",
        ),
        (
            "Nexa! Apagá la luz del escritorio.",
            0.60,
            "Luz apagada en el escritorio.",
        ),
        (
            "¡Nexa! Prendé el escritorio.",
            0.50,
            "Luces encendidas y Cosmos activado en el escritorio.",
        ),
        (
            "Nexa! ¡Apagá el escritorio!",
            0.50,
            "Cosmos detenido y luces apagadas en el escritorio.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(60);
        let id = format!("exclaimed-{i}");
        h.capture_clip(
            request,
            v1::AudioUtterance {
                utterance_id: id.clone(),
                room_id: "escritorio".into(),
                kind: Kind::Command.into(),
                uncontested_wake: true,
                wake_score: score,
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{request}");
        assert_eq!(turn["reason"], "exclaimed_light_switch", "{request}");
        assert_eq!(turn["transcript"], request, "{request}");
        assert_eq!(receive(&mut h.spoken).await?, reply, "{request}");
        h.playback().await?;
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        sent(&ha).await,
        [
            "light/turn_on",
            "light/turn_off",
            "light/turn_on",
            "switch/turn_on",
            "switch/turn_off",
            "light/turn_off",
        ]
    );
    Ok(())
}

#[tokio::test]
async fn exclaimed_name_never_bypasses_admission_or_repairs_an_ambiguous_request() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    let light = "¡Nexa! Prendé la luz.";
    let room = "¡Nexa! Prendé el escritorio.";
    for (i, (text, kind, score, alone, secondary)) in [
        (light, Kind::Command, 0.599, true, ""),
        (room, Kind::Command, 0.499, true, ""),
        (light, Kind::Command, 0.85, false, ""),
        (room, Kind::Command, 0.85, false, ""),
        (light, Kind::Command, 0.85, true, "Nexa, apagá la luz."),
        (room, Kind::Command, 0.85, true, room),
        (light, Kind::Command, 0.85, true, "…"),
        (room, Kind::RecoveredCommand, 0.85, true, ""),
        ("__weak_exclamation__", Kind::Command, 0.85, true, ""),
        ("¡Nexa! ¿Prendé la luz?", Kind::Command, 0.85, true, ""),
        ("¡Nexa! No prendé la luz.", Kind::Command, 0.85, true, ""),
        (
            "¡Nexa! Prendé la luz mañana.",
            Kind::Command,
            0.85,
            true,
            "",
        ),
        (
            "¡Nexa! Prendé la luz del living.",
            Kind::Command,
            0.85,
            true,
            "",
        ),
        (
            "¡Nexa! Prendé el escritorio y apagá la luz.",
            Kind::Command,
            0.85,
            true,
            "",
        ),
        (
            "Nexa!! Prendé el escritorio.",
            Kind::Command,
            0.85,
            true,
            "",
        ),
        ("¡Dexa! Prendé la luz.", Kind::Command, 0.85, true, ""),
        ("¡Alexa! Prendé la luz.", Kind::Command, 0.85, true, ""),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(60);
        let id = format!("declined-{i}");
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: id.clone(),
                room_id: "escritorio".into(),
                kind: kind.into(),
                uncontested_wake: alone,
                wake_score: score,
                parakeet_shadow_text: secondary.into(),
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert!(turn["path"].is_string(), "{text}: {turn}");
        assert_ne!(turn["reason"], "exclaimed_light_switch", "{text}: {turn}");
        assert_ne!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{text}: {turn}");
    }
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

fn multi_rate_clip(h: &Harness, id: &str, second: &str) -> v1::AudioUtterance {
    use nexa_household::Clock;
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind: Kind::MultiRateWake.into(),
        uncontested_wake: true,
        wake_score: 0.73,
        parakeet_shadow_text: second.into(),
        audio_start_bound_unix_ms: h.clock.now() as u64 - 2_050,
        capture_epoch: 7,
        ..Default::default()
    }
}

#[tokio::test]
async fn turning_off_a_partially_lit_group_rereads_the_unchanged_leaf_before_answering() -> Result {
    // No WS and no periodic refresh. The first member changes and the
    // second was already off, so it cannot supply a transition.
    let (mut h, ha) = setup_with_refresh(Mode::PartiallyOff, false, 60).await?;
    let before = catalog(&mut h).await?;
    for (id, expected) in [(LIGHT, "on"), (LAMP, "on"), (STEADY, "off")] {
        assert!(
            before
                .entities
                .iter()
                .any(|e| e.entity_id == id && e.state == expected)
        );
    }
    for (id, request, reply) in [
        ("off", "Nexa, apagá la luz", "Luz apagada en el escritorio."),
        (
            "query",
            "Nexa, ¿cómo está la luz del escritorio?",
            "La luz está apagada.",
        ),
    ] {
        h.clock.advance(1);
        h.capture_from("escritorio", id, request, Kind::Command, 0.86, "")
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, reply);
        h.playback().await?;
    }
    let after = catalog(&mut h).await?;
    for id in [LIGHT, LAMP, STEADY] {
        assert!(
            after
                .entities
                .iter()
                .any(|e| e.entity_id == id && e.state == "off")
        );
    }
    assert_eq!(sent(&ha).await, ["light/turn_off", "light/turn_off"]);
    let requests = ha.received_requests().await.ok_or("trace")?;
    let last = requests
        .iter()
        .rposition(|r| r.method.as_str() == "POST")
        .ok_or("POST")?;
    let mut reads = requests[last + 1..]
        .iter()
        .map(|r| r.url.path())
        .collect::<Vec<_>>();
    reads.sort();
    assert_eq!(
        reads,
        [
            format!("/api/states/{STEADY}"),
            format!("/api/states/{LAMP}")
        ]
    );
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn a_group_state_question_immediately_after_each_confirmed_switch_uses_the_new_leaves()
-> Result {
    // No WS and no periodic refresh during the 20 switch/query pairs.
    // The HA group and member are distinct keys with no HA timestamps.
    let (mut h, ha) = setup_with_refresh(Mode::Healthy, true, 60).await?;
    let mut events = room_events(&mut h).await?;
    let mut expected_posts = Vec::new();
    for i in 0..20 {
        let (verb, state, adjective, post) = if i % 2 == 0 {
            ("prendé", "on", "encendida", "light/turn_on")
        } else {
            ("apagá", "off", "apagada", "light/turn_off")
        };
        h.clock.advance(60);
        let id = format!("switch-{i}");
        let command = format!("Nexa, {verb} la luz del escritorio.");
        h.capture_clip(&command, multi_rate_clip(&h, &id, &command))
            .await?;
        let reply = receive(&mut h.spoken).await?;
        assert_eq!(reply, format!("Luz {adjective} en el escritorio."), "{id}");
        h.playback().await?;
        expected_posts.push(post);
        h.clock.advance(1);
        let query = format!("query-{i}");
        h.capture_clip(
            "Nexa, ¿cómo está la luz del escritorio?",
            multi_rate_clip(&h, &query, "Nexa como esta la luz del escritorio"),
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &query).await?.payload_json)?;
        assert_eq!(turn["reason"], "verified_multi_rate_query");
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        let view = catalog(&mut h).await?;
        let row = |id: &str| {
            view.entities
                .iter()
                .find(|e| e.entity_id == id)
                .map(|e| e.state.as_str())
        };
        assert_eq!(row(LAMP), Some(state), "{id} leaf");
        assert_eq!(
            row(LIGHT),
            Some(state),
            "{id} query={spoken} parent={:?} leaf={:?}",
            row(LIGHT),
            row(LAMP)
        );
        assert_eq!(spoken, format!("La luz está {adjective}."), "{id}");
        assert_eq!(sent(&ha).await, expected_posts, "{id}");
    }
    assert!(
        !ha.received_requests()
            .await
            .ok_or("trace")?
            .iter()
            .any(|r| { r.url.path() == format!("/api/states/{LIGHT}") })
    );
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn multi_rate_wake_keeps_named_actions_local_and_distinguishes_a_room_from_its_light()
-> Result {
    let (mut h, ha) = setup_with_verifier(Mode::Healthy, true).await?;
    let mut events = room_events(&mut h).await?;
    for (i, (request, second, expected)) in [
        (
            "Nexa, prendé el escritorio.",
            "Nexa prende el escritorio",
            "Luces encendidas y Cosmos activado en el escritorio.",
        ),
        (
            "Nexa apagá el escritorio.",
            "nexa apaga el escritorio.",
            "Cosmos detenido y luces apagadas en el escritorio.",
        ),
        (
            "Nexa, prendé la luz.",
            "Nexa prende la luz",
            "Luz encendida en el escritorio.",
        ),
        (
            "Nexa, apagá la luz del escritorio.",
            "Nexa apaga la luz del escritorio",
            "Luz apagada en el escritorio.",
        ),
        (
            "Nexa, ¿cómo está la luz del escritorio?",
            "Nexa como esta la luz del escritorio",
            "apagada",
        ),
        ("Nexa, ¿qué hora es?", "nexa que hora es", ""),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(60);
        let id = format!("verified-{i}");
        let mut clip = multi_rate_clip(&h, &id, second);
        if i == 2 {
            clip.wake_score = 0.60;
        }
        if i == 1 || i == 3 {
            clip.uncontested_wake = false;
            clip.wake_score = 0.55;
        }
        h.capture_clip(request, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{request}: {turn}");
        assert_eq!(
            turn["reason"],
            if i >= 4 {
                "verified_multi_rate_query"
            } else {
                "verified_multi_rate_wake"
            },
            "{request}: {turn}"
        );
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        let reply = receive(&mut h.spoken).await?;
        assert!(
            !reply.is_empty() && reply.contains(expected),
            "{request}: {reply}"
        );
        h.playback().await?;
    }
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health
            .detail
            .contains("multi_rate_admitted=6; multi_rate_rejected=0; multi_rate_disagreement=0")
    );
    h.stop().await?;
    assert_eq!(
        sent(&ha).await,
        [
            "light/turn_on",
            "switch/turn_on",
            "switch/turn_off",
            "light/turn_off",
            "light/turn_on",
            "light/turn_off"
        ]
    );
    Ok(())
}

#[tokio::test]
async fn a_continuing_secondary_light_request_cannot_interrupt_with_a_room_prompt() -> Result {
    let (mut h, ha) = setup_with_verifier(Mode::Healthy, true).await?;
    let mut events = room_events(&mut h).await?;
    for (id, state) in [
        ("continued", v1::CommandTailState::Continued),
        ("unknown", v1::CommandTailState::Unspecified),
    ] {
        let mut clip = multi_rate_clip(&h, id, "Nexa, apaga la luz.");
        clip.wake_score = 0.556;
        h.tail.answer(id, state).await;
        h.capture_clip("Nexa apagá la luz.", clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{turn}");
        let reason = if state == v1::CommandTailState::Continued {
            "speech_continued"
        } else {
            "speech_tail_unavailable"
        };
        assert_eq!(turn["reason"], reason);
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    assert_eq!(h.tail.requests.lock().await.len(), 2);
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn multi_rate_wake_never_guesses_a_destination_or_opens_a_follow_up() -> Result {
    let (mut h, ha) = setup_with_verifier(Mode::Healthy, true).await?;
    let mut events = room_events(&mut h).await?;
    for (i, (solo, score)) in [(false, 0.99), (true, 0.599)].into_iter().enumerate() {
        h.clock.advance(60);
        let id = format!("ambiguous-{i}");
        let mut clip = multi_rate_clip(&h, &id, "Nexa prende la luz");
        clip.uncontested_wake = solo;
        clip.wake_score = score;
        h.capture_clip("Nexa, prendé la luz.", clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{turn}");
        assert_ne!(turn["reason"], "verified_multi_rate_wake");
        let reply = receive(&mut h.spoken).await?;
        assert!(
            reply.contains("habitación") || reply.contains("sala"),
            "{reply}"
        );
        h.playback().await?;
        h.capture_clip(
            "prendé la luz",
            v1::AudioUtterance {
                utterance_id: format!("no-parent-{i}"),
                room_id: "escritorio".into(),
                kind: Kind::FollowUp.into(),
                capture_epoch: 7,
                follow_up_of: id,
                ..Default::default()
            },
        )
        .await?;
    }
    // A direct status query as a barrier on the same room worker. If a
    // follow-up started playback it would arrive before this clock reply.
    let id = "status-barrier";
    h.capture_clip(
        "Nexa, ¿qué hora es?",
        multi_rate_clip(&h, id, "nexa que hora es"),
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(turn["reason"], "verified_multi_rate_query");
    let reply = receive(&mut h.spoken).await?;
    assert!(!reply.to_lowercase().contains("luz"), "{reply}");
    h.playback().await?;
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn multi_rate_wake_rejects_missing_untrusted_or_nonlocal_evidence_without_reply() -> Result {
    let text = "Nexa, prendé el escritorio.";
    for enabled in [false, true] {
        let (mut h, ha) = setup_with_verifier(Mode::Healthy, enabled).await?;
        let mut events = room_events(&mut h).await?;
        for (i, (primary, other)) in [
            (text, ""),
            (text, "Nexa apaga el escritorio"),
            (text, "Nexa, ¿prendé el escritorio?"),
            (text, "Prendé el escritorio"),
            ("Next up, prendé el escritorio.", ""),
            ("Nexa, aprendé el escritorio.", ""),
            ("Nexa, prendé la luz de la cocina.", ""),
            ("Nexa, no prendas la luz del escritorio.", ""),
            ("Nexa, ¿prendé el escritorio?", ""),
            ("Nexa, prendé el escritorio y apagá la luz.", ""),
            ("Dije Nexa, prendé el escritorio.", ""),
            ("Prendé la luz del escritorio.", ""),
            ("Nexa, encendé el aire del escritorio.", ""),
            ("Nexa, ¿cómo está la luz de la cocina?", ""),
            ("Nexa, contame un cuento.", ""),
            ("Nexa, poné un temporizador de tres minutos.", ""),
            ("Nexa, apagá el escritorio mañana.", ""),
            ("Nexa, apaga el escritorio", ""),
            (text, ""),
            (text, ""),
            (text, ""),
            (text, ""),
            (text, ""),
            (text, ""),
        ]
        .into_iter()
        .enumerate()
        {
            if !enabled && i > 0 {
                break;
            }
            h.clock.advance(60);
            let id = format!("denied-{i}");
            let mut clip = multi_rate_clip(
                &h,
                &id,
                if !enabled || other.is_empty() && i > 0 {
                    primary
                } else {
                    other
                },
            );
            if enabled {
                match i {
                    17 => clip.room_id = "hall".into(),
                    18 => clip.audio_start_bound_unix_ms = 0,
                    19 => clip.audio_start_bound_unix_ms -= 5000,
                    20 => clip.follow_up_of = "old-command".into(),
                    21 => clip.wake_score = 0.5499,
                    22 => clip.continues_segment = true,
                    23 => clip.audio_start_bound_unix_ms += 4000,
                    _ => (),
                }
            }
            h.capture_clip(primary, clip).await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], false, "{i}: {turn}");
            assert_eq!(
                turn["reason"],
                if !enabled || i == 17 {
                    "multi_rate_not_configured"
                } else {
                    "unverified_multi_rate_wake"
                },
                "{i}: {turn}"
            );
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        }
        let health = h.client.get_health(v1::Empty {}).await?.into_inner();
        let rejected = if enabled { 24 } else { 1 };
        let disagreement = if enabled { 2 } else { 0 };
        assert!(health.detail.contains(&format!("multi_rate_admitted=0; multi_rate_rejected={rejected}; multi_rate_disagreement={disagreement}")), "{}",health.detail);
        assert!(h.spoken.try_recv().is_err());
        h.stop().await?;
        assert!(sent(&ha).await.is_empty());
    }
    Ok(())
}
