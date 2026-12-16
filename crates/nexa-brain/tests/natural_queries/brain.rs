//! One disposable Brain per input. Never grant credit from the route alone.

use super::{
    Bank, RESERVE, TUNE,
    support::{Harness, Result, actor, event},
};
use nexa_proto::v1::{self as v1, LiveEventKind as Event, Permission as P, Role};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::{sleep, timeout};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

const TIME: &str = "Son las 5:01.";
const LIGHT: &str = "La luz está encendida al 40 por ciento.";

async fn prepare(ha: &MockServer) -> Result<Harness> {
    assert!(ha.address().ip().is_loopback());
    Mock::given(method("GET"))
        .respond_with(|r: &wiremock::Request| {
            let body = match r.url.path() {
                "/api/config" => json!({"unit_system":{"temperature":"°C"}}),
                "/api/states" => json!([
                    {"entity_id":"light.escritorio","state":"on","attributes":{
                        "brightness":102,"supported_color_modes":["brightness"]
                    }},
                    {"entity_id":"light.hall","state":"off","attributes":{}}
                ]),
                _ => return ResponseTemplate::new(404),
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(ha)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503))
        .mount(ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.llm.cloud_consent = false;
        for room in &mut cfg.rooms.rooms {
            if matches!(room.room_id.as_str(), "escritorio" | "hall") {
                let lamp = format!("light.{}", room.room_id);
                room.default_light = Some(lamp.clone());
                cfg.ha_controls
                    .entities
                    .insert(lamp, vec!["turn_off".into()]);
            }
        }
    })
    .await?;
    let operator = actor(
        Role::Operator,
        &[
            P::AdminManage,
            P::VoicesRead,
            P::VoicesReview,
            P::ConversationsRead,
            P::AmbientControl,
        ],
    );
    let initial = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(operator.clone()),
        })
        .await?
        .into_inner();
    let review = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: Some(operator),
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: true,
            expected_revision: initial.revision,
        })
        .await?
        .into_inner();
    assert!(review.private_mode && review.enabled);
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
            if !view.stale {
                return Ok::<_, tonic::Status>(());
            }
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    Ok(h)
}

fn clip(room: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: "query".into(),
        room_id: room.into(),
        kind: v1::UtteranceKind::Command.into(),
        capture_epoch: 1,
        uncontested_wake: true,
        wake_score: 0.84,
        rms: 0.04,
        ..Default::default()
    }
}

async fn observe(
    h: &mut Harness,
    packet: v1::AudioUtterance,
    text: &str,
) -> Result<(String, Option<&'static str>)> {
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
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.2,
        no_speech_prob: 0.01,
        compression_ratio: 1.0,
        ..Default::default()
    };
    h.capture_scripted(packet, 32_000, vec![read; 2]).await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, "query").await?.payload_json)?;
    let path = turn["path"].as_str().ok_or("missing route")?.to_owned();
    let mut reply = None;
    if turn["admitted"].as_bool().ok_or("missing verdict")? {
        loop {
            let signal = events.message().await?.ok_or("missing terminal event")?;
            if signal.conversation_id != "query"
                || !matches!(signal.kind(), Event::Turn | Event::Tts)
            {
                continue;
            }
            let row: Value = serde_json::from_str(&signal.payload_json)?;
            if signal.kind() == Event::Turn {
                if row["status"] == "failed" {
                    break;
                }
                continue;
            }
            if row["status"] == "started" {
                continue;
            }
            if row["status"] == "completed" {
                let text = h.spoken.try_recv()?;
                h.playback().await?;
                assert!(h.spoken.is_empty() && h.played.is_empty());
                reply = match (path.as_str(), text.as_str()) {
                    ("PATH_TYPE_FAST_TIME", TIME) => Some("clock"),
                    ("PATH_TYPE_FAST_DOMOTICS", LIGHT) => Some("desk"),
                    _ => None,
                };
            }
            break;
        }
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
    assert!(receipts.is_empty());
    Ok((path, reply))
}

async fn trial(packet: v1::AudioUtterance, text: &str) -> Result<Option<&'static str>> {
    let ha = MockServer::start().await;
    let mut h = prepare(&ha).await?;
    let response = timeout(Duration::from_secs(8), observe(&mut h, packet, text)).await;
    h.stop().await?;
    let (path, reply) = response??;
    let mut calls = 0;
    for r in ha.received_requests().await.ok_or("missing HTTP history")? {
        if r.method.as_str() == "POST" {
            assert!(
                r.url.path().starts_with("/fast/"),
                "unexpected service post"
            );
            calls += 1;
        }
    }
    println!("NQ brain {path} {reply:?} model_calls={calls}");
    if reply.is_some() {
        assert_eq!(calls, 0);
    }
    Ok(reply)
}

async fn measure(bank: Bank) -> Result {
    for (group, texts, expected) in [("T", bank.clock, "clock"), ("L", bank.light, "desk")] {
        let mut hits = 0;
        for (n, text) in texts.into_iter().enumerate() {
            let mut ok = true;
            for room in ["escritorio", "hall"] {
                print!("NQ {group}{:02} {room} ", n + 1);
                let answer = trial(clip(room), text).await?;
                assert!(answer.is_none() || answer == Some(expected));
                ok &= answer == Some(expected);
            }
            hits += usize::from(ok);
        }
        println!("NQ brain {group} {hits}/8");
    }
    Ok(())
}

#[tokio::test]
#[ignore = "isolated synthetic Brain reply measurement"]
async fn tune() -> Result {
    measure(TUNE).await
}

#[tokio::test]
#[ignore = "paired holdout after freezing the candidate"]
async fn reserve() -> Result {
    measure(RESERVE).await
}

async fn contrasts(bank: Bank) -> Result {
    // C01 and C02 are actual change requests, tested only by the pure parser.
    for (i, text) in bank.contrast.into_iter().enumerate().skip(2) {
        for room in ["escritorio", "hall"] {
            print!("NQ C{:02} {room} ", i + 1);
            assert_eq!(trial(clip(room), text).await?, None);
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "synthetic contrast controls, no imperative actions"]
async fn tune_controls() -> Result {
    contrasts(TUNE).await
}

#[tokio::test]
#[ignore = "synthetic contrast controls after freezing the candidate"]
async fn reserve_controls() -> Result {
    contrasts(RESERVE).await
}

#[tokio::test]
#[ignore = "one favorable query under conflicting evidence, ambiguous origin or a cut"]
async fn evidence_controls() -> Result {
    let mut packets = vec![clip("hall"); 5];
    packets[0].uncontested_wake = false;
    packets[1].ambiguous_source = true;
    packets[2].leading_speech_cut = true;
    packets[3].continues_segment = true;
    packets[4].parakeet_shadow_text = "Nexa, no me digas la hora".into();
    for packet in packets {
        assert_eq!(trial(packet, TUNE.light[6]).await?, None);
    }
    Ok(())
}

#[tokio::test]
async fn spoken_questions_with_and_without_punctuation() -> Result {
    assert_eq!(
        trial(clip("hall"), "nexa me das la hora").await?,
        Some("clock")
    );
    let mut clip = clip("hall");
    clip.parakeet_shadow_text = "nexa me podes decir como esta la luz del escritorio".into();
    assert_eq!(trial(clip.clone(), TUNE.light[6]).await?, Some("desk"));
    // A secondary quotation has the same folded words but no direct request.
    clip.parakeet_shadow_text = "Nexa, «me podés decir cómo está la luz del escritorio»".into();
    assert_eq!(trial(clip, TUNE.light[6]).await?, None);
    Ok(())
}

#[tokio::test]
async fn weak_wake_and_empty_verifier_tokens_cannot_grant_a_new_read() -> Result {
    let mut weak = clip("hall");
    weak.wake_score = 0.55;
    assert_eq!(trial(weak, TUNE.clock[7]).await?, None);
    let mut malformed = clip("hall");
    malformed.parakeet_shadow_text = "  ".into();
    assert_eq!(trial(malformed, TUNE.light[6]).await?, None);
    Ok(())
}
