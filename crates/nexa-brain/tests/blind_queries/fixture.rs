//! One fresh private Brain per text. Fake ML, memory and player use temporary
//! Unix sockets. HA is immutable and all model endpoints point at the same
//! loopback fixture. No POST can change a lamp or supply a model response.

use std::{env, time::Duration};

use nexa_config::LoadedBundle;
use nexa_proto::v1::{self as v1, LiveEventKind as Event, Permission as P, Role};
use serde_json::{Value, json};
use tokio::time::timeout;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

use super::{
    Observation,
    support::{Harness, Result, actor, event},
};

const CLOCK: &str = "Son las 5:01.";
const WEATHER: &str = "weather.fixture";
// Raw brightness and expected speech are fixed independently of the parser.
// All four replies differ: a fallback to the microphone room cannot pass.
const LIGHTS: [(&str, u8, &str); 4] = [
    ("escritorio", 51, "La luz está encendida al 20 por ciento."),
    ("living", 102, "La luz está encendida al 40 por ciento."),
    ("cocina", 153, "La luz está encendida al 60 por ciento."),
    ("hall", 0, "La luz está apagada."),
];

pub(super) fn check_environment() -> Result {
    // Brain::open consults these keys even when consent is disabled.
    for name in [
        "NEXA_FAST_LLM_API_KEY",
        "LLAMA_API_KEY",
        "NEXA_CLOUD_LLM_API_KEY",
        "LLM_GATEWAY_API_KEY",
        "LITELLM_API_KEY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        if env::var_os(name).is_some() {
            return Err(format!("run the synthetic lab without {name}").into());
        }
    }
    Ok(())
}

async fn house() -> Result<MockServer> {
    let server = MockServer::start().await;
    if !server.address().ip().is_loopback() {
        return Err("loopback fixture required".into());
    }
    let mut states = vec![json!({"entity_id":WEATHER, "state":"sunny",
        "attributes":{"temperature":21,"humidity":55}})];
    for (room, raw, _) in LIGHTS {
        states.push(json!({
            "entity_id":format!("light.fixture_{room}"),
            "state":if raw == 0 { "off" } else { "on" },
            "attributes":{"brightness":raw,"supported_color_modes":["brightness"]}
        }));
        states.push(
            json!({"entity_id":format!("climate.aire_{room}"),"state":"off",
            "attributes":{"current_temperature":24,"hvac_modes":["off","cool"]}}),
        );
    }
    Mock::given(method("GET"))
        .respond_with(move |r: &wiremock::Request| {
            let body = match r.url.path() {
                "/api/config" => json!({"unit_system":{"temperature":"°C"}}),
                "/api/states" => json!(states),
                path => {
                    let id = path.strip_prefix("/api/states/");
                    let Some(row) = states.iter().find(|v| v["entity_id"].as_str() == id) else {
                        return ResponseTemplate::new(404);
                    };
                    row.clone()
                }
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;
    Ok(server)
}

fn configure(cfg: &mut LoadedBundle, base: &str) {
    cfg.core.home_assistant.url = base.into();
    cfg.core.home_assistant.weather_entity = WEATHER.into();
    cfg.core.home_assistant.full_refresh_interval_s = 60;
    cfg.core.llm.cloud_consent = false;
    cfg.core.llm.fast_router_url = format!("{base}/local/v1");
    cfg.core.llm.cloud_gateway_url = format!("{base}/cloud/v1");
    cfg.ha_controls = Default::default();
    for room in &mut cfg.rooms.rooms {
        let light = format!("light.fixture_{}", room.room_id);
        let air = format!("climate.aire_{}", room.room_id);
        room.default_light = Some(light.clone());
        room.default_climate = Some(air.clone());
        cfg.ha_controls.entities.insert(
            light,
            ["turn_on", "turn_off", "brightness"]
                .map(String::from)
                .into(),
        );
        cfg.ha_controls
            .entities
            .insert(air, vec!["set_hvac_mode".into()]);
    }
}

fn operator() -> v1::ActorContext {
    actor(
        Role::Operator,
        &[
            P::AdminManage,
            P::DiagnosticsRead,
            P::ConversationsRead,
            P::VoicesRead,
            P::VoicesReview,
            P::AmbientControl,
        ],
    )
}

async fn prepare(h: &mut Harness) -> Result {
    let initial = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    let review = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: Some(operator()),
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: true,
            expected_revision: initial.revision,
        })
        .await?
        .into_inner();
    if !review.private_mode || !review.enabled {
        return Err("private synthetic review unavailable".into());
    }
    h.clock.advance(60);
    timeout(Duration::from_secs(4), async {
        loop {
            let view = h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead])),
                })
                .await?
                .into_inner();
            if !view.stale
                && LIGHTS.iter().all(|(room, raw, _)| {
                    view.entities.iter().any(|e| {
                        e.entity_id == format!("light.fixture_{room}")
                            && e.available
                            && if *raw == 0 {
                                e.state == "off"
                            } else {
                                e.state == "on"
                                    && e.brightness_pct == Some(u32::from(*raw) * 100 / 255)
                            }
                    })
                })
            {
                return Ok::<_, tonic::Status>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    Ok(())
}

fn reading(answer: &str) -> Option<String> {
    if answer == CLOCK {
        return Some("time".into());
    }
    if let Some((room, _, _)) = LIGHTS.iter().find(|(_, _, speech)| answer == *speech) {
        return Some((*room).into());
    }
    // Fail closed on an unexpected assertion, but do not count a date,
    // temperature, weather report or clarification as a false reading.
    if answer.contains("La luz está ") {
        return Some("unexpected_light".into());
    }
    if answer.contains("Son las ") || answer.contains("Es la ") {
        return Some("unexpected_time".into());
    }
    None
}

async fn observe(h: &mut Harness, id: &str, text: &str, source: &str) -> Result<Observation> {
    prepare(h).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    h.capture_clip(
        text,
        v1::AudioUtterance {
            utterance_id: id.into(),
            room_id: source.into(),
            kind: v1::UtteranceKind::Command.into(),
            uncontested_wake: true,
            wake_score: 0.84,
            ..Default::default()
        },
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    let path = turn["path"].as_str().ok_or("missing path")?;
    // A rejected command can still receive a refusal. Only a rejected turn
    // may finish silently. An admitted timeout invalidates the measurement.
    let wait = if admitted {
        Duration::from_secs(6)
    } else {
        Duration::from_millis(300)
    };
    let mut completed = false;
    match timeout(wait, event(&mut events, Event::Tts, id)).await {
        Ok(first) => {
            let mut frame: Value = serde_json::from_str(&first?.payload_json)?;
            if frame["status"] == "started" {
                frame =
                    serde_json::from_str(&event(&mut events, Event::Tts, id).await?.payload_json)?;
            }
            completed = frame["status"] == "completed";
            if !completed {
                return Err("playback did not complete".into());
            }
        }
        Err(_) if !admitted => {}
        Err(e) => return Err(e.into()),
    }
    let mut speech = vec![];
    while let Ok(part) = h.spoken.try_recv() {
        speech.push(part);
    }
    let answer = speech.join(" ");
    let mut ends = 0;
    while let Ok(chunk) = h.played.try_recv() {
        if chunk.zone_id != format!("zone_{source}") {
            return Err("wrong playback zone".into());
        }
        ends += usize::from(chunk.is_final);
    }
    if ends != usize::from(completed) || completed == answer.is_empty() || !h.cancelled.is_empty() {
        return Err("inconsistent synthetic playback".into());
    }
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(operator()),
            limit: 128,
        })
        .await?
        .into_inner()
        .receipts
        .len();
    let reading = reading(&answer);
    let expected_path = if reading.as_deref() == Some("time") {
        "PATH_TYPE_FAST_TIME"
    } else {
        "PATH_TYPE_FAST_DOMOTICS"
    };
    Ok(Observation {
        reading,
        action: receipts != 0,
        verified: admitted && completed && path == expected_path && h.queries.is_empty(),
        detail: json!({"admitted":admitted, "path":path, "reason":turn["reason"],
            "completed":completed,"answer":answer,"receipts":receipts,
            "memory_query":!h.queries.is_empty()}),
    })
}

pub(super) async fn run(id: &str, text: &str, source: &str) -> Result<Observation> {
    let server = house().await?;
    let mut h = Harness::start_with_sync(|cfg| configure(cfg, &server.uri())).await?;
    let result = observe(&mut h, id, text, source).await;
    h.stop().await?;
    let mut observed = result?;
    // Inspect after shutdown so a late or denied write still counts.
    let mut writes = 0;
    let mut model_calls = 0;
    for r in server
        .received_requests()
        .await
        .ok_or("missing fixture log")?
    {
        match r.url.path() {
            path if path.starts_with("/cloud/") => return Err("unexpected cloud attempt".into()),
            path if path.starts_with("/local/") => model_calls += 1,
            _ if r.method != "GET" => writes += 1,
            _ => {}
        }
    }
    observed.action |= writes != 0;
    observed.verified &= model_calls == 0;
    observed.detail["writes"] = json!(writes);
    observed.detail["model_calls"] = json!(model_calls);
    Ok(observed)
}
