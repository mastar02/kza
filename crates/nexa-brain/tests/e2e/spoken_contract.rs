//! Ordinary single-wake commands with a live, simulated HA state feed. A
//! successful HTTP response alone is insufficient for a spoken confirmation.
use super::*;
#[path = "spoken_contract/rgb_feedback.rs"]
mod rgb_feedback;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU8, Ordering},
};

const DESK: &str = "escritorio";
const LIGHT: &str = "light.grupo_escritorio";
const LAMP: &str = "light.fixture";
const AIR: &str = "climate.aire_escritorio";
const READING: &str = "scene.escritorio_lectura";
const WEATHER: &str = "weather.fixture";
const HOME: &str = "PATH_TYPE_FAST_DOMOTICS";
const REJECTED: &str = "PATH_TYPE_REJECTED";

#[derive(Clone, Copy, PartialEq)]
enum Feedback {
    Requested,
    StillCooling,
    SceneAtHalf,
    FortyWithStalePercent,
    HalfWithRequestedPercent,
    PercentOnly(u8),
    CorruptLevel,
    FloatLevel,
}

async fn office(feedback: Feedback) -> Result<(Harness, MockServer)> {
    let ha = MockServer::start().await;
    let level = Arc::new(AtomicU8::new(0));
    let cooling = Arc::new(AtomicBool::new(false));
    let brightness = level.clone();
    let mode = cooling.clone();
    Mock::given(method("GET"))
        .respond_with(move |r: &wiremock::Request| {
            let value = brightness.load(Ordering::SeqCst);
            let power = if value == 0 { "off" } else { "on" };
            let mut attrs = json!({"supported_color_modes":["brightness"],"brightness":value});
            if value != 0 {
                match feedback {
                    Feedback::FortyWithStalePercent => attrs["brightness_pct"] = json!(70),
                    Feedback::HalfWithRequestedPercent => attrs["brightness_pct"] = json!(40),
                    Feedback::PercentOnly(pct) => {
                        attrs =
                            json!({"supported_color_modes":["brightness"],"brightness_pct":pct});
                    }
                    Feedback::CorruptLevel | Feedback::FloatLevel => {
                        attrs["brightness"] = if feedback == Feedback::FloatLevel {
                            json!(102.0)
                        } else {
                            json!(256)
                        };
                        attrs["brightness_pct"] = json!(40);
                    }
                    _ => (),
                }
            }
            let mut group = attrs.clone();
            group["entity_id"] = json!([LAMP]);
            let air = if mode.load(Ordering::SeqCst) {
                "cool"
            } else {
                "off"
            };
            let states = [
                json!({"entity_id":LIGHT,"state":power,"attributes":group}),
                json!({"entity_id":LAMP,"state":power,"attributes":attrs}),
                json!({"entity_id":READING,"state":"unknown","attributes":{"entity_id":[LAMP]}}),
                json!({"entity_id":WEATHER,"state":"sunny",
                    "attributes":{"temperature":21,"humidity":55}}),
                json!({"entity_id":AIR,"state":air,"attributes":{
                    "hvac_modes":["off","cool","heat"],"temperature":22.5,"current_temperature":24,
                    "min_temp":16,"max_temp":30,"target_temp_step":0.5,"supported_features":1
                }}),
            ];
            let row = match r.url.path() {
                "/api/states" => json!(states),
                "/api/config" => json!({"unit_system":{"temperature":"°C"}}),
                endpoint => {
                    let id = endpoint.strip_prefix("/api/states/");
                    let Some(row) = states.into_iter().find(|v| id == v["entity_id"].as_str())
                    else {
                        return ResponseTemplate::new(404);
                    };
                    row
                }
            };
            ResponseTemplate::new(200).set_body_json(row)
        })
        .mount(&ha)
        .await;
    for (pct, raw) in [(40, 102), (80, 204)] {
        let level = level.clone();
        let observed = match (pct, feedback) {
            (80, Feedback::SceneAtHalf) | (40, Feedback::HalfWithRequestedPercent) => 128,
            _ => raw,
        };
        Mock::given(method("POST"))
            .and(path("/api/services/light/turn_on"))
            .and(body_json(json!({"entity_id":LAMP,"brightness_pct":pct})))
            .respond_with(move |_: &wiremock::Request| {
                level.store(observed, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    for (mode, active) in [("cool", true), ("off", false)] {
        let cooling = cooling.clone();
        Mock::given(method("POST"))
            .and(path("/api/services/climate/set_hvac_mode"))
            .and(body_json(json!({"entity_id":AIR,"hvac_mode":mode})))
            .respond_with(move |_: &wiremock::Request| {
                if active || feedback != Feedback::StillCooling {
                    cooling.store(active, Ordering::SeqCst);
                }
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.weather_entity = WEATHER.into();
        cfg.core.home_assistant.full_refresh_interval_s = 60;
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.llm.cloud_consent = false;
        for room in &mut cfg.rooms.rooms {
            if room.room_id == DESK {
                room.default_light = Some(LIGHT.into());
                room.default_climate = Some(AIR.into());
            }
        }
        let policy = &mut cfg.ha_controls;
        *policy = Default::default();
        for (id, op) in [
            (LIGHT, "brightness"),
            (LAMP, "brightness"),
            (AIR, "set_hvac_mode"),
            (READING, "activate_scene"),
        ] {
            policy.entities.insert(id.into(), vec![op.into()]);
        }
        policy.groups.insert(LIGHT.into(), vec![LAMP.into()]);
        policy.scenes.insert(
            READING.into(),
            vec![nexa_config::SceneEffectConfig {
                entity_id: LAMP.into(),
                operation: "brightness".into(),
                brightness_pct: Some(80),
                brightness: None,
                color_temp_kelvin: None,
            }],
        );
    })
    .await?;
    ready(&mut h).await?;
    Ok((h, ha))
}

async fn ready(h: &mut Harness) -> Result {
    private_review::private_mode(h, true).await?;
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
                return Ok::<_, tonic::Status>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    Ok(())
}

async fn posts(ha: &MockServer) -> Result<Vec<Value>> {
    ha.received_requests()
        .await
        .ok_or("missing request log")?
        .into_iter()
        .filter(|r| r.method == "POST")
        .map(|r| Ok(json!([r.url.path(), r.body_json::<Value>()?])))
        .collect()
}

#[derive(Clone, Copy)]
enum Change {
    Forty,
    Reading,
    Cool,
    ClimateOff,
}

impl Change {
    fn post(self) -> Value {
        match self {
            Self::Cool => {
                json!(["/api/services/climate/set_hvac_mode",{"entity_id":AIR,"hvac_mode":"cool"}])
            }
            Self::ClimateOff => {
                json!(["/api/services/climate/set_hvac_mode",{"entity_id":AIR,"hvac_mode":"off"}])
            }
            Self::Forty => {
                json!(["/api/services/light/turn_on",{"entity_id":LAMP,"brightness_pct":40}])
            }
            Self::Reading => {
                json!(["/api/services/light/turn_on",{"entity_id":LAMP,"brightness_pct":80}])
            }
        }
    }
    fn verify(self, r: &v1::HomeActionReceipt, status: &str) {
        let (root, operation, leaf, effect) = match self {
            Self::Forty => (LIGHT, "brightness", LAMP, "brightness"),
            Self::Reading => (READING, "activate_scene", LAMP, "brightness"),
            Self::Cool | Self::ClimateOff => (AIR, "set_hvac_mode", AIR, "set_hvac_mode"),
        };
        assert_eq!(r.entity_id, root);
        assert_eq!(r.operation, operation);
        assert_eq!(r.status, status);
        assert_eq!(r.effects.len(), 1);
        assert_eq!(r.effects[0].entity_id, leaf);
        assert_eq!(r.effects[0].operation, effect);
        assert_eq!(r.effects[0].status, status);
    }
}

type Step<'a> = (&'a str, &'a str, &'a str, &'a str, Option<Change>);

async fn run(steps: &[Step<'_>]) -> Result {
    run_with(Feedback::Requested, steps).await
}

// Require an actual post-dispatch observation. A stale copy of the initial
// state and a missing HA connection could otherwise produce the same reply.
async fn verify_reread(ha: &MockServer, entity: &str) -> Result {
    let requests = ha.received_requests().await.ok_or("missing request log")?;
    let last = requests
        .iter()
        .rposition(|r| r.method == "POST")
        .ok_or("no dispatch")?;
    let target = format!("/api/states/{entity}");
    assert!(
        requests[last + 1..]
            .iter()
            .any(|r| r.method == "GET" && r.url.path() == target)
    );
    Ok(())
}

async fn subscribe(h: &mut Harness) -> Result<tonic::Streaming<v1::LiveRuntimeEvent>> {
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

/// Every sequence starts with the lights and climate off. Each mutation
/// must add its own receipt. Subsequent queries must preserve that history.
async fn run_with(feedback: Feedback, steps: &[Step<'_>]) -> Result {
    let (mut h, ha) = office(feedback).await?;
    let mut events = subscribe(&mut h).await?;
    let mut history: Vec<v1::HomeActionReceipt> = Vec::new();
    let mut sent = vec![];
    for (i, &(source, text, path, answer_or_reason, change)) in steps.iter().enumerate() {
        h.clock.advance(60);
        let id = format!("spoken-{i}");
        h.capture_clip(
            text,
            v1::AudioUtterance {
                room_id: source.into(),
                utterance_id: id.clone(),
                kind: Kind::Command.into(),
                uncontested_wake: true,
                wake_score: 0.84,
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["path"], path, "{text} {turn}");
        if path == REJECTED {
            assert_eq!(turn["admitted"], false, "{text} {turn}");
            assert_eq!(turn["reason"], answer_or_reason, "{text} {turn}");
        } else {
            assert_eq!(turn["admitted"], true, "{text} {turn}");
            assert_eq!(
                receive(&mut h.spoken).await?,
                answer_or_reason,
                "{text} {turn}"
            );
            h.playback().await?;
            loop {
                let playback: Value =
                    serde_json::from_str(&event(&mut events, Event::Tts, &id).await?.payload_json)?;
                if playback["status"] != "started" {
                    assert_eq!(playback["status"], "completed", "{text}");
                    break;
                }
            }
            assert!(h.spoken.is_empty(), "extra reply for {text}");
        }
        let receipts = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 10,
            })
            .await?
            .into_inner()
            .receipts;
        let added = receipts
            .strip_suffix(history.as_slice())
            .ok_or("prior receipt changed")?;
        match (change, added) {
            (Some(action), [r]) => {
                assert!(
                    !r.request_id.is_empty()
                        && history.iter().all(|old| old.request_id != r.request_id)
                );
                if matches!(
                    (feedback, action),
                    (Feedback::StillCooling, Change::ClimateOff)
                        | (Feedback::SceneAtHalf, Change::Reading)
                        | (
                            Feedback::HalfWithRequestedPercent
                                | Feedback::PercentOnly(_)
                                | Feedback::CorruptLevel
                                | Feedback::FloatLevel,
                            Change::Forty
                        )
                ) {
                    action.verify(r, "accepted");
                    verify_reread(&ha, &r.effects[0].entity_id).await?;
                } else {
                    action.verify(r, "confirmed");
                }
                sent.push(action.post());
            }
            (None, []) => {}
            _ => return Err(format!("unexpected receipt count for {text}").into()),
        }
        history = receipts;
        assert_eq!(posts(&ha).await?, sent, "{text}");
        assert!(h.queries.try_recv().is_err(), "{text}");
    }
    let expected = match feedback {
        Feedback::FortyWithStalePercent => Some(Some(40)),
        Feedback::HalfWithRequestedPercent => Some(Some(50)),
        Feedback::PercentOnly(pct) => Some(Some(u32::from(pct))),
        Feedback::CorruptLevel | Feedback::FloatLevel => Some(None),
        _ => None,
    };
    if let Some(level) = expected {
        check_levels(&mut h, &[(LIGHT, level), (LAMP, level)]).await?;
    }
    drop(events);
    h.stop().await?;
    assert_eq!(posts(&ha).await?, sent);
    Ok(())
}

async fn check_levels(h: &mut Harness, expected: &[(&str, Option<u32>)]) -> Result {
    let view = h
        .client
        .get_home_catalog(v1::GetHomeCatalogRequest {
            actor: Some(actor(Role::Home, &[P::HomeRead])),
        })
        .await?
        .into_inner();
    assert!(!view.stale);
    for &(id, level) in expected {
        let row = view
            .entities
            .iter()
            .find(|e| e.entity_id == id)
            .ok_or("missing light")?;
        assert!(row.available && row.state == "on", "{id}");
        assert_eq!(row.brightness_pct, level, "{id}");
    }
    Ok(())
}

// F53. The action receipt and the answer to a later, independent state
// question must agree with the same post-dispatch native observation.
async fn compare_level(feedback: Feedback, answer: &str, observed: &str) -> Result {
    run_with(
        feedback,
        &[
            (
                DESK,
                "Nexa, poné la luz al 40 por ciento.",
                HOME,
                answer,
                Some(Change::Forty),
            ),
            (
                "hall",
                "Nexa, ¿cómo está la luz del escritorio?",
                HOME,
                observed,
                None,
            ),
        ],
    )
    .await
}

#[tokio::test]
async fn f53_confirmed_level_overrides_a_stale_percentage_in_voice_and_panel() -> Result {
    compare_level(
        Feedback::FortyWithStalePercent,
        "En el escritorio, la luz está al 40 por ciento.",
        "La luz está encendida al 40 por ciento.",
    )
    .await
}

#[tokio::test]
async fn f53_echoed_request_cannot_hide_a_different_native_level() -> Result {
    compare_level(
        Feedback::HalfWithRequestedPercent,
        "Mandé la orden.",
        "La luz está encendida al 50 por ciento.",
    )
    .await
}

#[tokio::test]
async fn f53_bad_native_level_cannot_promote_the_echoed_percentage() -> Result {
    compare_level(
        Feedback::CorruptLevel,
        "Mandé la orden.",
        "La luz está encendida.",
    )
    .await
}

#[tokio::test]
async fn f53_float_is_not_a_native_byte_even_when_integral() -> Result {
    compare_level(
        Feedback::FloatLevel,
        "Mandé la orden.",
        "La luz está encendida.",
    )
    .await
}

#[tokio::test]
async fn f53_matching_percentage_alone_can_answer_but_cannot_confirm() -> Result {
    compare_level(
        Feedback::PercentOnly(40),
        "Mandé la orden.",
        "La luz está encendida al 40 por ciento.",
    )
    .await
}

#[tokio::test]
async fn f53_percentage_only_is_displayable_but_does_not_confirm_the_action() -> Result {
    compare_level(
        Feedback::PercentOnly(60),
        "Mandé la orden.",
        "La luz está encendida al 60 por ciento.",
    )
    .await
}

#[tokio::test]
async fn percentage_is_confirmed_then_visible_from_another_room() -> Result {
    for text in [
        "Nexa, poné la luz al 40 por ciento.",
        "Nexa, poné la luz al cuarenta por ciento.",
    ] {
        run(&[
            (
                DESK,
                text,
                HOME,
                "En el escritorio, la luz está al 40 por ciento.",
                Some(Change::Forty),
            ),
            (
                "hall",
                "Nexa, ¿cómo está la luz del escritorio?",
                HOME,
                "La luz está encendida al 40 por ciento.",
                None,
            ),
        ])
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn direct_clock_weather_and_room_temperature_have_different_sources() -> Result {
    // The harness starts at 1_800_000_000_000 ms, 05:00 in Montevideo.
    run(&[
        (
            DESK,
            "Nexa, ¿qué hora es?",
            "PATH_TYPE_FAST_TIME",
            "Son las 5:01.",
            None,
        ),
        (
            DESK,
            "Nexa, ¿qué temperatura hace?",
            "PATH_TYPE_FAST_WEATHER",
            "Hay 21 grados, soleado, 55 por ciento de humedad.",
            None,
        ),
        (
            "living",
            "Nexa, ¿qué temperatura hay en el escritorio?",
            HOME,
            "Hay 24 grados en ese ambiente.",
            None,
        ),
    ])
    .await
}

#[tokio::test]
async fn climate_asks_for_a_mode_then_confirms_only_an_explicit_setting() -> Result {
    run(&[
        (
            DESK,
            "Nexa, prendé el aire.",
            HOME,
            "¿En qué modo? Decí mi nombre y después «prendé el aire en frío».",
            None,
        ),
        (
            DESK,
            "Nexa, prendé el aire en frío.",
            HOME,
            "El aire del escritorio está en modo frío.",
            Some(Change::Cool),
        ),
        (
            DESK,
            "Nexa, no apagues el aire.",
            REJECTED,
            "non_immediate:negation",
            None,
        ),
        (
            "hall",
            "Nexa, ¿cómo está el aire del escritorio?",
            HOME,
            "El aire está en modo frío, a 22,5 grados. El ambiente está a 24 grados.",
            None,
        ),
        (
            DESK,
            "Nexa, apagá el aire.",
            HOME,
            "El aire del escritorio está apagado.",
            Some(Change::ClimateOff),
        ),
        (
            DESK,
            "Nexa, ¿cómo está el aire?",
            HOME,
            "El aire está apagado.",
            None,
        ),
    ])
    .await
}

#[tokio::test]
async fn named_scene_changes_only_its_reviewed_leaf() -> Result {
    run(&[
        (
            "hall",
            "Nexa, activá la escena lectura del escritorio.",
            HOME,
            "Escena confirmada.",
            Some(Change::Reading),
        ),
        (
            DESK,
            "Nexa, ¿cómo está la luz?",
            HOME,
            "La luz está encendida al 80 por ciento.",
            None,
        ),
    ])
    .await
}

#[tokio::test]
async fn negation_and_an_unconfigured_destination_never_default_to_the_office() -> Result {
    run(&[
        (
            DESK,
            "Nexa, prendé el aire del hall.",
            HOME,
            "No tengo un aire configurado para esa habitación.",
            None,
        ),
        (
            DESK,
            "Nexa, no pongas la luz al 40 por ciento.",
            REJECTED,
            "non_immediate:negation",
            None,
        ),
    ])
    .await
}

#[tokio::test]
async fn accepted_off_does_not_claim_or_retry_a_shutdown_while_cooling_continues() -> Result {
    let observed = "El aire está en modo frío, a 22,5 grados. El ambiente está a 24 grados.";
    run_with(
        Feedback::StillCooling,
        &[
            (
                DESK,
                "Nexa, prendé el aire en frío.",
                HOME,
                "El aire del escritorio está en modo frío.",
                Some(Change::Cool),
            ),
            (
                DESK,
                "Nexa, apagá el aire.",
                HOME,
                "Mandé la orden.",
                Some(Change::ClimateOff),
            ),
            (DESK, "Nexa, ¿cómo está el aire?", HOME, observed, None),
            (
                "hall",
                "Nexa, ¿cómo está el aire del escritorio?",
                HOME,
                observed,
                None,
            ),
        ],
    )
    .await
}

#[tokio::test]
async fn a_lit_lamp_at_the_wrong_level_cannot_confirm_a_scene() -> Result {
    run_with(
        Feedback::SceneAtHalf,
        &[
            (
                "hall",
                "Nexa, activá la escena lectura del escritorio.",
                HOME,
                "Mandé la orden.",
                Some(Change::Reading),
            ),
            (
                DESK,
                "Nexa, ¿cómo está la luz?",
                HOME,
                "La luz está encendida al 50 por ciento.",
                None,
            ),
        ],
    )
    .await
}
