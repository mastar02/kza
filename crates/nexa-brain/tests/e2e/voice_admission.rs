//! Synthetic transcripts through the real voice and HA paths. No state stream:
//! an HTTP success here is only an accepted request, never a confirmed effect.
use super::*;
#[path = "voice_admission/ambiguous_source.rs"]
mod ambiguous_source;
#[path = "voice_admission/cancel_guard.rs"]
mod cancel_guard;
#[path = "voice_admission/command_tail.rs"]
mod command_tail;
#[path = "voice_admission/compound_evidence.rs"]
mod compound_evidence;
#[path = "voice_admission/light_repair.rs"]
mod light_repair;
#[path = "voice_admission/modal_pair.rs"]
mod modal_pair;
#[path = "voice_admission/recipient.rs"]
mod recipient;

const LIVING: &str = "light.grupo_living";
const HALL: &str = "light.pasillo";
const READING: &str = "scene.living_lectura";

async fn setup() -> Result<(Harness, MockServer, tonic::Streaming<v1::LiveRuntimeEvent>)> {
    setup_with_scene(READING).await
}

async fn setup_with_scene(
    reviewed: &str,
) -> Result<(Harness, MockServer, tonic::Streaming<v1::LiveRuntimeEvent>)> {
    let ha = MockServer::start().await;
    for id in [LIVING, HALL] {
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{id}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "entity_id": id, "state": "off",
                "attributes": {"supported_color_modes": ["brightness"]}
            })))
            .mount(&ha)
            .await;
    }
    for operation in ["turn_on", "turn_off"] {
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{operation}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&ha)
            .await;
    }
    Mock::given(method("GET"))
        .and(path(format!("/api/states/{reviewed}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id": reviewed, "state": "unknown", "attributes": {"entity_id": [LIVING]}
        })))
        .mount(&ha)
        .await;
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.ha_controls
                .entities
                .insert(reviewed.into(), vec!["activate_scene".into()]);
            cfg.ha_controls.scenes.insert(
                reviewed.into(),
                vec![nexa_config::SceneEffectConfig {
                    entity_id: LIVING.into(),
                    operation: "brightness".into(),
                    brightness_pct: Some(70),
                    brightness: None,
                    color_temp_kelvin: None,
                }],
            );
            for (room, id) in [("living", LIVING), ("hall", HALL)] {
                if let Some(r) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == room) {
                    r.default_light = Some(id.into());
                }
                cfg.ha_controls.entities.insert(
                    id.into(),
                    vec!["turn_on".into(), "turn_off".into(), "brightness".into()],
                );
            }
        },
        true,
    )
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

async fn posts(ha: &MockServer) -> Result<Vec<Value>> {
    ha.received_requests()
        .await
        .ok_or("recording disabled")?
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| Ok(json!([r.url.path(), r.body_json::<Value>()?])))
        .collect()
}

#[tokio::test]
async fn clipped_intro_vetoes_exact_agreement_before_any_admission() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let id = "truncated-quote";
    let text = "Nexa, encendé la luz";
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: id.into(),
            room_id: "living".into(),
            capture_epoch: 1,
            kind: Kind::Command.into(),
            rms: 0.08,
            uncontested_wake: true,
            wake_score: 0.98,
            leading_speech_cut: true,
            parakeet_shadow_text: text.into(),
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.001,
            compression_ratio: 1.2,
            ..Default::default()
        }],
    )
    .await?;
    let routed: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(routed["admitted"], false);
    assert_eq!(routed["reason"], "preceding_speech_cut");
    assert!(routed["transcript"].is_null() && routed["normalized"].is_null());
    h.utterance("after-quote", "Apagá la luz", Kind::FollowUp)
        .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_matching_shadow_cannot_promote_a_rejected_primary() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: "rejected".into(),
            room_id: "living".into(),
            capture_epoch: 1,
            kind: Kind::Command.into(),
            rms: 0.08,
            uncontested_wake: true,
            wake_score: 0.98,
            parakeet_shadow_text: "Nexa encende la luz".into(),
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: "Nexa, encendé la luz.".into(),
            avg_logprob: -1.90,
            no_speech_prob: 0.91,
            compression_ratio: 4.5,
            ..Default::default()
        }],
    )
    .await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "rejected")
            .await?
            .payload_json,
    )?;
    assert_eq!(turn["admitted"], false, "{turn}");
    assert_eq!(turn["reason"], "high_compression", "{turn}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn directed_intercom_with_an_unknown_room_never_plays_the_message_locally() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    for (id, text) in [
        (
            "unknown-room",
            "Nexa, anunciá en el garaje: «Llegó el café»",
        ),
        (
            "two-rooms",
            "Nexa, anunciá en el hall y el living: «Llegó el café»",
        ),
        (
            "unknown-room-polite",
            "Nexa, por favor, avisá en el garaje que llegó el café",
        ),
    ] {
        h.clock.advance(1);
        h.capture_from("living", id, text, Kind::Command, 0.98, text)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD", "{turn}");
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(spoken, "¿En qué habitación?", "{id}");
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_compound_intercom_cannot_send_an_earlier_action_without_a_verified_message() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    for (id, text) in [
        (
            "last",
            "Nexa, apagá la luz del living y anunciá en el garaje: «Llegó el café»",
        ),
        (
            "first",
            "Nexa, anunciá en el living: «Llegó el café» y apagá la luz",
        ),
        (
            "trailing-room",
            "Nexa, anunciá «Llegó el café» en el garaje",
        ),
    ] {
        h.clock.advance(1);
        h.capture_from("living", id, text, Kind::Command, 0.98, text)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert!(posts(&ha).await?.is_empty(), "{turn} {spoken}");
        assert_eq!(spoken, "Pedime el aviso por separado.", "{id} {turn}");
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn standalone_intercom_keeps_the_original_quoted_message_and_never_executes_it() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    let text = "¡NEXA!  ANUNCIÁ en el living: «CAFÉ listo y apagá la luz»";
    let shadow = "Nexa, anunciá en el living: «café listo y apagá la luz»";
    h.capture_from("living", "literal", text, Kind::Command, 0.98, shadow)
        .await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "literal")
            .await?
            .payload_json,
    )?;
    assert_eq!(turn["admitted"], true, "{turn}");
    assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD", "{turn}");
    for expected in ["CAFÉ listo y apagá la luz", "Aviso enviado."] {
        assert_eq!(receive(&mut h.spoken).await?, expected);
        assert!(
            h.playback()
                .await?
                .iter()
                .all(|chunk| chunk.zone_id == "zone_living")
        );
    }
    h.clock.advance(2);
    let text = "Nexa, por favor, avisá en la cocina que llegó el café";
    h.capture_from("living", "directed", text, Kind::Command, 0.98, text)
        .await?;
    for (expected, zone) in [
        ("llegó el café", "zone_cocina"),
        ("Aviso enviado.", "zone_living"),
    ] {
        assert_eq!(receive(&mut h.spoken).await?, expected);
        assert!(
            h.playback()
                .await?
                .iter()
                .all(|chunk| chunk.zone_id == zone)
        );
    }
    // A name inside a complete quoted message is content. It does not
    // change either the recipient or the action requested by the speaker.
    h.clock.advance(10);
    let text = "Nexa, anunciá en la cocina: «Volvió Alexa»";
    h.capture_from("living", "literal-name", text, Kind::Command, 0.98, text)
        .await?;
    for (expected, zone) in [
        ("Volvió Alexa", "zone_cocina"),
        ("Aviso enviado.", "zone_living"),
    ] {
        assert_eq!(receive(&mut h.spoken).await?, expected);
        assert!(
            h.playback()
                .await?
                .iter()
                .all(|chunk| chunk.zone_id == zone)
        );
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn household_mutations_need_consistent_values_and_cannot_be_authorized_by_a_shadow() -> Result
{
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    for (id, primary, other) in [
        (
            "duration",
            "Nexa, poné timer de dos minutos",
            "Nexa, poné timer de tres minutos",
        ),
        (
            "object",
            "Nexa, agregá leche a la lista",
            "Nexa, agregá pan a la lista",
        ),
        (
            "negative",
            "Nexa, poné timer de dos minutos",
            "Nexa, no pongas timer de dos minutos",
        ),
        (
            "indirect",
            "Nexa, poné timer de dos minutos",
            "Nexa, explicame cómo es un temporizador",
        ),
        (
            "compound",
            "Nexa, poné un temporizador de 5 minutos y apagá la luz del living",
            "Nexa, poné un temporizador de 9 minutos y apagá la luz del living",
        ),
        (
            "two-tasks",
            "Nexa, poné un temporizador de 5 minutos y agregá leche a la lista",
            "Nexa, poné un temporizador de 5 minutos y agregá arroz a la lista",
        ),
        (
            "message",
            "Nexa, anunciá en la sala: «Está listo»",
            "Nexa, anunciá en la sala: «Está lejos»",
        ),
        (
            "destination",
            "Nexa, anunciá en la sala: «Está listo»",
            "Nexa, anunciá en el hall: «Está listo»",
        ),
        (
            "message-tail",
            "Nexa, anunciá en la sala: «CAFÉ frío» en la cocina",
            "Nexa, anunciá en la sala: «CAFÉ frío» en el hall",
        ),
    ] {
        h.clock.advance(1);
        h.capture_from("living", id, primary, Kind::Command, 0.98, other)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if turn["admitted"] == true {
            let reply = receive(&mut h.spoken).await?;
            h.playback().await?;
            panic!("{id} admitted {turn} and answered {reply}");
        }
        assert_eq!(turn["reason"], "conflicting_action_evidence", "{id} {turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    }
    h.capture_from(
        "living",
        "timer-ok",
        "Nexa, poné un timer de dos minutos.",
        Kind::Command,
        0.98,
        "Nexa pone un timer de dos minutos",
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Temporizador de 120 segundos iniciado."
    );
    h.playback().await?;
    assert!(posts(&ha).await?.is_empty());
    h.stop().await
}

async fn climate_setup() -> Result<(Harness, MockServer)> {
    let ha = MockServer::start().await;
    let id = "climate.aire_living";
    Mock::given(method("GET"))
        .and(path(format!("/api/states/{id}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id":id,"state":"off","attributes":{
                "hvac_modes":["off","cool","heat"],"min_temp":16,"max_temp":30,
                "target_temp_step":0.5,"supported_features":1
            }
        })))
        .mount(&ha)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/config"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"unit_system":{"temperature":"°C"}})),
        )
        .mount(&ha)
        .await;
    let mode = "/api/services/climate/set_hvac_mode";
    let setpoint = "/api/services/climate/set_temperature";
    let cold = json!({"entity_id":id,"hvac_mode":"cool"});
    let accepted = json!({"entity_id":id,"temperature":22.0});
    let rejected = json!({"entity_id":id,"temperature":23.0});
    for (service, body, status) in [
        (mode, &cold, 200),
        (setpoint, &accepted, 200),
        (setpoint, &rejected, 400),
    ] {
        Mock::given(method("POST"))
            .and(path(service))
            .and(body_json(body))
            .respond_with(ResponseTemplate::new(status))
            .mount(&ha)
            .await;
    }
    let h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            if let Some(living) = cfg
                .rooms
                .rooms
                .iter_mut()
                .find(|room| room.room_id == "living")
            {
                living.default_climate = Some(id.into());
            } else {
                return;
            }
            cfg.ha_controls.entities.insert(
                id.into(),
                vec!["set_temperature".into(), "set_hvac_mode".into()],
            );
        },
        true,
    )
    .await?;
    Ok((h, ha))
}

#[tokio::test]
async fn a_climate_mode_and_setpoint_keep_the_requested_order_even_when_ha_refuses_one() -> Result {
    let (mut h, ha) = climate_setup().await?;
    let id = "climate.aire_living";
    let mode = "/api/services/climate/set_hvac_mode";
    let setpoint = "/api/services/climate/set_temperature";
    let cold = json!({"entity_id":id,"hvac_mode":"cool"});
    let accepted = json!({"entity_id":id,"temperature":22.0});
    let rejected = json!({"entity_id":id,"temperature":23.0});
    for (name, text, expected) in [
        (
            "mode-first",
            "Nexa, poné el aire en modo frío y poné el aire a 22 grados",
            "Mandé la orden. Mandé la orden.",
        ),
        (
            "setpoint-first",
            "Nexa, poné el aire a 23 grados y poné el aire en modo frío",
            "No pude enviar la orden. Mandé la orden.",
        ),
    ] {
        h.utterance(name, text, Kind::Command).await?;
        let spoken = receive(&mut h.spoken).await?;
        assert_eq!(spoken, expected, "{name} {:?}", posts(&ha).await?);
        h.playback().await?;
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [
            json!([mode, cold]),
            json!([setpoint, accepted]),
            json!([setpoint, rejected]),
            json!([mode, cold]),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn unavailable_home_and_a_security_refusal_survive_a_compound_admission_failure() -> Result {
    let mut offline = Harness::start(|_| {}, false).await?;
    offline
        .utterance(
            "offline",
            "Nexa, prendé la luz del living y apagá la luz del hall",
            Kind::Command,
        )
        .await?;
    let reply = receive(&mut offline.spoken).await?;
    offline.playback().await?;
    assert!(
        reply.contains("Home Assistant") && reply.contains("No hice cambios"),
        "{reply}"
    );
    assert!(!reply.contains("Repetí"), "{reply}");
    assert!(offline.queries.try_recv().is_err());
    offline.stop().await?;

    let (mut h, ha, mut events) = setup().await?;
    for (i, text) in [
        "Nexa, prendé la luz y apagá la luz de la cocina y cerrá la puerta con llave",
        "Nexa, cerrá la puerta con llave y prendé la luz y activá la escena lectura",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("security-{i}");
        h.utterance(&id, text, Kind::Command).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert!(posts(&ha).await?.is_empty(), "{turn}");
        assert_eq!(reply.matches("cerraduras").count(), 1, "{reply} {turn}");
        assert!(reply.contains("No hice cambios"), "{reply} {turn}");
        assert!(h.queries.try_recv().is_err());
    }
    h.stop().await
}

#[tokio::test]
async fn one_capture_is_consumed_once_even_if_resent_from_another_room() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let request = "Nexa, prendé la luz";
    let expected = json!(["/api/services/light/turn_on", {"entity_id": LIVING}]);
    h.capture_from("living", "first", request, Kind::Command, 0.8, "")
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    event(&mut events, Event::Tts, "first").await?;
    assert_eq!(posts(&ha).await?, std::slice::from_ref(&expected));

    for (i, (room, text)) in [
        ("living", request),
        ("hall", "Nexa, apagá la luz del living"),
    ]
    .into_iter()
    .enumerate()
    {
        h.capture_from(room, "first", text, Kind::Command, 0.8, "")
            .await?;
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
                if detail
                    .split("; ")
                    .any(|field| field == format!("duplicate_captures={}", i + 1))
                    || posts(&ha).await?.len() > 1
                {
                    return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await??;
        assert_eq!(posts(&ha).await?, std::slice::from_ref(&expected));
        assert!(h.modes.try_recv().is_err());
        assert!(h.spoken.try_recv().is_err());
    }

    // A genuinely new capture of the exact same words must still work.
    h.capture_from("living", "second", request, Kind::Command, 0.8, "")
        .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    assert_eq!(posts(&ha).await?, [expected.clone(), expected]);
    h.stop().await
}

#[tokio::test]
async fn contradictory_transcripts_never_send_or_authorize_a_followup() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let primary = "Nexa, prendé la luz.";
    let dim = "Nexa, poné la luz al 40 por ciento";
    let both = "Nexa, prendé la luz del living y apagá la luz del hall";
    for (i, (text, other)) in [
        (primary, "Nexa, apagá la luz."),
        (primary, "Nexa, no prendas la luz."),
        (primary, "Nexa, prendé la luz del hall."),
        (primary, "Nexa, encendé el aire en frío."),
        (primary, "Nexa, ¿prendé la luz?"),
        (primary, "Nexa, «prendé la luz»."),
        (primary, "Nexa, prendé la luz mañana."),
        (primary, "Nexa, prendé la luz al 40%."),
        (dim, "Nexa, poné la luz al 70 por ciento."),
        (
            both,
            "Nexa, prendé la luz del living y prendé la luz del hall.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("conflicting-{i}");
        h.capture_from("living", &id, text, Kind::Command, 0.94, other)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{text} / {other}: {turn}");
        assert_eq!(
            turn["reason"], "conflicting_action_evidence",
            "{text} / {other}: {turn}"
        );
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(posts(&ha).await?.is_empty());
    }
    h.capture_from(
        "living",
        "not-armed",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn equivalent_light_transcripts_preserve_authorized_direct_actions() -> Result {
    let (mut h, ha, _) = setup().await?;
    for (i, other) in [
        "Nexa prende la luz",
        "Nexa, encendé la luz del living.",
        "Nexa, prendé las luces de la sala.",
    ]
    .into_iter()
    .enumerate()
    {
        h.capture_from(
            "living",
            &format!("same-{i}"),
            "Nexa, prendé la luz.",
            Kind::Command,
            0.78,
            other,
        )
        .await?;
        assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.", "{other}");
        h.playback().await?;
    }
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        vec![json!(["/api/services/light/turn_on", {"entity_id": LIVING}]); 3]
    );
    Ok(())
}

#[tokio::test]
async fn repeated_targets_collapse_without_reordering_distinct_operations() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.utterance(
        "same",
        "Nexa, prendé la luz y encendé la luz del living",
        Kind::Command,
    )
    .await?;
    let spoken = receive(&mut h.spoken).await?;
    h.playback().await?;
    let first = json!(["/api/services/light/turn_on", {"entity_id": LIVING}]);
    assert_eq!(posts(&ha).await?, std::slice::from_ref(&first));
    assert_eq!(spoken, "Mandé la orden.");
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, "same").await?.payload_json)?;
    assert_eq!(turn["reason"], "duplicate_effect_collapsed");
    h.utterance(
        "distinct",
        "Nexa, apagá la luz del hall y prendé la luz del living",
        Kind::Command,
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Mandé la orden. Mandé la orden."
    );
    h.playback().await?;
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [
            first.clone(),
            json!(["/api/services/light/turn_off", {"entity_id": HALL}]),
            first,
        ]
    );
    Ok(())
}

#[tokio::test]
async fn conflicting_effects_need_clarification_before_any_part_is_sent() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (i, text) in [
        "Nexa, poné la luz al 40% y poné la luz al 70%",
        "Nexa, activá la escena lectura y apagá la luz del living",
        "Nexa, prendé la luz y activá la escena lectura",
        "Nexa, apagá la luz y poné la luz del living al 50%",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("overlap-{i}");
        h.utterance(&id, text, Kind::Command).await?;
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert!(posts(&ha).await?.is_empty(), "{text}: {spoken}");
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(
            turn["reason"], "overlapping_device_effects",
            "{text}: {turn}"
        );
        assert!(spoken.contains("mismo dispositivo"), "{text}: {spoken}");
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn a_denied_compound_target_cannot_leave_an_earlier_effect_or_followup() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.utterance(
        "outside",
        "Nexa, prendé la luz y apagá la luz de la cocina",
        Kind::Command,
    )
    .await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "outside")
            .await?
            .payload_json,
    )?;
    assert_eq!(turn["reason"], "unverified_device_effects");
    assert!(
        receive(&mut h.spoken)
            .await?
            .starts_with("No pude verificar")
    );
    h.playback().await?;
    h.utterance("later", "Apagá la luz", Kind::FollowUp).await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(
        ha.received_requests()
            .await
            .ok_or("recording disabled")?
            .is_empty()
    );
    Ok(())
}
#[tokio::test]
async fn an_unnamed_scene_gets_a_local_prompt_but_never_the_only_reviewed_scene() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let prompt = "¿Qué escena querés activar? Decí mi nombre y después pedime activar la escena con su nombre y la habitación.";
    for (i, text) in [
        "Nexa, activá una escena.",
        "Nexa, activá la escena.",
        "Nexa, poné una escena del living.",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("which-scene-{i}");
        h.capture_from("living", &id, text, Kind::Command, 0.87, "")
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{text} {turn}");
        assert_eq!(turn["reason"], "missing_scene_name", "{text} {turn}");
        assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
        assert_eq!(receive(&mut h.spoken).await?, prompt);
        h.playback().await?;
        let tts: Value =
            serde_json::from_str(&event(&mut events, Event::Tts, &id).await?.payload_json)?;
        assert_eq!(tts["text"], prompt);
    }
    h.capture_from(
        "living",
        "no-scene-window",
        "activá la escena lectura",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    assert!(posts(&ha).await?.is_empty());
    h.utterance(
        "named-scene",
        "Nexa, activá la escena lectura",
        Kind::Command,
    )
    .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [json!(["/api/services/light/turn_on", {"entity_id": LIVING, "brightness_pct":70}])]
    );
    Ok(())
}
