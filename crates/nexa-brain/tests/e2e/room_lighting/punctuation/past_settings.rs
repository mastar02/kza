//! A report of an earlier setting can lose its accent in both recognizers.
//! Neither agreement nor a recent switch receipt establishes a new request.
use super::*;
use std::sync::atomic::AtomicU8;

const REPORT: &str = "Nexa, deje la luz al 40%.";
const PAST: &str = "non_immediate:past_action";
const MODEL: &str = "/fast/v1/chat/completions";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Direct,
    Verified,
    Secondary,
    AfterOff,
}

// The general punctuation fixture only grants on/off. Here an actual
// brightness POST changes the leaf read back by Brain, even from OFF.
async fn dimmer(input: Input) -> Result<(Harness, MockServer)> {
    let ha = MockServer::start().await;
    let level = Arc::new(AtomicU8::new(255));
    let view = level.clone();
    Mock::given(method("GET"))
        .respond_with(move |request: &wiremock::Request| {
            let value = view.load(Ordering::SeqCst);
            let power = if value == 0 { "off" } else { "on" };
            let attrs = json!({"supported_color_modes":["brightness"],"brightness":value});
            let mut group = attrs.clone();
            group["entity_id"] = json!([LAMP]);
            let rows = [
                json!({"entity_id":LIGHT,"state":power,"attributes":group}),
                json!({"entity_id":LAMP,"state":power,"attributes":attrs}),
            ];
            let path = request.url.path();
            let data = if path == "/api/states" {
                json!(rows)
            } else if let Some(row) = rows
                .into_iter()
                .find(|row| path.strip_prefix("/api/states/") == row["entity_id"].as_str())
            {
                row
            } else {
                return ResponseTemplate::new(404);
            };
            ResponseTemplate::new(200).set_body_json(data)
        })
        .mount(&ha)
        .await;
    for (service, body, next) in [
        ("turn_off", json!({"entity_id":LAMP}), 0),
        (
            "turn_on",
            json!({"entity_id":LAMP,"brightness_pct":40}),
            102,
        ),
    ] {
        let state = level.clone();
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{service}")))
            .and(body_json(body))
            .respond_with(move |_: &wiremock::Request| {
                state.store(next, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    let proposal = json!({
        "action":{"entity_id":LIGHT,"operation":"brightness","params":{"brightness_pct":40}},
        "confidence":1.0,"reply":"Listo."
    });
    let chunk = json!({"choices":[{"delta":{"content":proposal.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 60;
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.llm.cloud_consent = false;
        cfg.core.audio.wake_threshold = 0.4;
        match input {
            Input::Verified => cfg.core.audio.parakeet_model = "stt/verifier".into(),
            Input::Secondary => {
                cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                    room_id: "escritorio".into(),
                    verifier_model: "stt/verifier".into(),
                });
            }
            _ => (),
        }
        for room in &mut cfg.rooms.rooms {
            if room.room_id == "escritorio" {
                room.default_light = Some(LIGHT.into());
            }
        }
        let grants = &mut cfg.ha_controls;
        *grants = Default::default();
        for id in [LIGHT, LAMP] {
            grants.entities.insert(
                id.into(),
                vec!["turn_on".into(), "turn_off".into(), "brightness".into()],
            );
        }
        grants.groups.insert(LIGHT.into(), vec![LAMP.into()]);
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        while catalog(&mut h).await?.stale {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    })
    .await??;
    Ok((h, ha))
}

fn check_level(view: &v1::HomeCatalogSnapshot, percent: u32) -> Result {
    assert!(!view.stale);
    let lamp = view
        .entities
        .iter()
        .find(|e| e.entity_id == LAMP && e.available)
        .ok_or("missing dimmer")?;
    if percent == 0 {
        assert_eq!(lamp.state, "off");
    } else {
        assert_eq!(lamp.state, "on");
        assert_eq!(lamp.brightness_pct, Some(percent));
    }
    Ok(())
}

async fn history(h: &mut Harness) -> Result<Vec<v1::HomeActionReceipt>> {
    Ok(h.client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts)
}

// A fixture without permission to change the light would mask a routing
// failure. Check both the group and its leaf before exercising the veto.
fn check_grants(h: &Harness) {
    for id in [LIGHT, LAMP] {
        for operation in ["turn_off", "brightness"] {
            assert!(
                h.config.ha_controls.allows(id, operation),
                "{id} {operation}"
            );
        }
    }
}

fn check_no_inference(text: &str) {
    let router = nexa_nlu::RouterEngine::default();
    assert_eq!(
        router.inferred_action_limit(text),
        nexa_nlu::grammar::InferredActionLimit::Block,
        "{text}"
    );
    assert!(
        router.inferred_home_command(text, "escritorio").is_none(),
        "{text}"
    );
}

async fn run(text: &str, input: Input, rejection: Option<&str>) -> Result {
    let (mut h, ha) = dimmer(input).await?;
    check_grants(&h);
    check_level(&catalog(&mut h).await?, 100)?;
    let mut events = room_events(&mut h).await?;
    let mut packet = clip(0.99);
    packet.rms = 0.08;
    packet.capture_epoch = 7;
    if matches!(input, Input::Verified | Input::Secondary) {
        packet.parakeet_shadow_text = text.into();
        packet.parakeet_latency_ms = 4;
        if input == Input::Secondary {
            packet.kind = Kind::MultiRateWake.into();
        }
    }
    if input == Input::AfterOff {
        let mut first = packet.clone();
        first.utterance_id = "prime".into();
        h.capture_clip("Nexa, apagá la luz.", first).await?;
        assert_eq!(
            receive(&mut h.spoken).await?,
            "Luz apagada en el escritorio."
        );
        h.playback().await?;
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, "prime").await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
        check_level(&catalog(&mut h).await?, 0)?;
        h.clock.advance(3);
        packet.kind = Kind::FollowUp.into();
        packet.follow_up_of = "prime".into();
        packet.wake_score = 0.0;
        packet.uncontested_wake = false;
    }
    let before = history(&mut h).await?;
    if input == Input::AfterOff {
        assert_eq!(sent(&ha).await, ["light/turn_off"]);
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].operation, "turn_off");
        assert_eq!(before[0].status, "confirmed");
    } else {
        assert!(before.is_empty());
    }
    let kind = packet.kind();
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    h.tail.answer(ID, Tail::Quiet).await;
    // Supply the same two scripted answers as the lab. Count actual calls:
    // a second available Turbo answer is not an independent verifier.
    while h.modes.try_recv().is_ok() {}
    h.capture_scripted(packet, 32_000, vec![read.clone(), read])
        .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    let mut reads = 0;
    while let Ok(mode) = h.modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    assert_eq!(reads, 1);
    if turn["admitted"] == true {
        h.playback().await?;
    }
    let after = history(&mut h).await?;
    let tails = h
        .tail
        .requests
        .lock()
        .await
        .iter()
        .filter(|r| r.utterance_id == ID)
        .count();
    let expected = if rejection.is_none() {
        40
    } else if input == Input::AfterOff {
        0
    } else {
        100
    };
    let level = catalog(&mut h).await?;
    drop(events);
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    let posts = sent(&ha).await;
    let label = format!("{input:?} {text} {turn} {posts:?}");
    if let Some(reason) = rejection {
        // Includes the model endpoint. Even a denied model proposal is a leak.
        let allowed: &[&str] = if input == Input::AfterOff {
            &["light/turn_off"]
        } else {
            &[]
        };
        assert_eq!(posts, allowed, "{label}");
        assert_eq!(after, before, "{label}");
        assert_eq!(turn["admitted"], false, "{label}");
        assert_eq!(turn["path"], "PATH_TYPE_REJECTED", "{label}");
        assert_eq!(turn["reason"], reason, "{label}");
        assert!(
            turn["transcript"].is_null() && turn["normalized"].is_null(),
            "{label}"
        );
        assert_eq!(tails, 0, "{label}");
        check_no_inference(text);
    } else {
        assert_eq!(posts, ["light/turn_on"], "{label}");
        assert_eq!(turn["admitted"], true, "{label}");
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{label}");
        assert_eq!(tails, 1);
        assert_eq!(after.len(), 1);
        let receipt = &after[0];
        assert_eq!(receipt.entity_id, LIGHT);
        assert_eq!(receipt.operation, "brightness");
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.effects.len(), 1);
        assert_eq!(receipt.effects[0].entity_id, LAMP);
        assert_eq!(receipt.effects[0].operation, "brightness");
        assert_eq!(receipt.effects[0].status, "confirmed");
        assert_eq!(
            spoken.try_recv()?,
            "En el escritorio, la luz está al 40 por ciento."
        );
    }
    assert!(
        spoken.try_recv().is_err() && played.try_recv().is_err(),
        "{label}"
    );
    check_level(&level, expected)
}

#[tokio::test]
async fn reported_brightness_never_requests_an_effect_or_a_model() -> Result {
    for verb in [
        "deje",
        "dejé",
        "ajuste",
        "ajusté",
        "configure",
        "configuré",
        "cambie",
        "cambié",
    ] {
        run(
            &format!("Nexa, {verb} la luz al 40%."),
            Input::Direct,
            Some(PAST),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn switch_reports_block_the_whole_turn_even_with_an_imperative() -> Result {
    for text in [
        "Nexa, corté la luz.",
        "Nexa, corte la luz.",
        "Nexa, apague la luz.",
        "Nexa, baje la luz al 40%.",
        // The first clause alone would switch off the fixture's lamp.
        "Nexa, apagá la luz y baje la luz del hall al 40%.",
        // A preceding informational noun cannot exempt the later verb.
        "Nexa, ¿qué es un corte de luz? Apague la luz.",
    ] {
        run(text, Input::Direct, Some(PAST)).await?;
    }
    run("Nexa, corte la luz.", Input::Verified, Some(PAST)).await
}

#[tokio::test]
async fn informational_nouns_admit_chat_but_deny_a_model_proposed_setting() -> Result {
    const DENIAL: &str = "No hice cambios en la casa.";
    for text in [
        "Nexa, ¿cómo funciona el ajuste de brillo automático?",
        "Nexa, ¿qué es un corte de luz?",
    ] {
        let (mut h, ha) = dimmer(Input::Direct).await?;
        check_grants(&h);
        check_level(&catalog(&mut h).await?, 100)?;
        let mut events = room_events(&mut h).await?;
        h.tail.answer(ID, Tail::Quiet).await;
        h.capture_clip(text, clip(0.99)).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{text} {turn}");
        assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM", "{text} {turn}");
        assert_eq!(receive(&mut h.spoken).await?, DENIAL, "{text}");
        h.playback().await?;
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
        // Require the explicit early denial of the proposal. Its "Listo."
        // and brightness=40 must never become a reply or an operation.
        let snapshot = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                room_id: "escritorio".into(),
                ..Default::default()
            })
            .await?
            .into_inner();
        let rows: Vec<Value> = serde_json::from_str(&snapshot.payload_json)?;
        let [row] = rows.as_slice() else {
            panic!("expected one conversation for {text}");
        };
        assert_eq!(row["conversation_id"], ID);
        let route = &row["routing"];
        assert_eq!(route["executed_status"], "denied_action", "{text} {route}");
        assert!(route["executed_operation"].is_null() && route["executed_entity"].is_null());
        assert_eq!(route["reply"], DENIAL, "{text} {route}");
        assert!(h.tail.requests.lock().await.is_empty(), "{text}");
        assert!(history(&mut h).await?.is_empty(), "{text}");
        check_level(&catalog(&mut h).await?, 100)?;
        drop(events);
        h.stop().await?;
        assert_eq!(sent(&ha).await, [MODEL], "{text}");
        check_no_inference(text);
    }
    Ok(())
}

#[tokio::test]
async fn agreement_a_pause_or_compact_address_cannot_turn_a_report_into_an_order() -> Result {
    for text in [
        REPORT,
        "Nexa. Deje la luz al 40%.",
        "Nexa,deje la luz al 40%.",
    ] {
        run(text, Input::Verified, Some(PAST)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn matching_secondary_recognizers_cannot_admit_a_setting_report() -> Result {
    run(REPORT, Input::Secondary, Some("unverified_multi_rate_wake")).await
}

#[tokio::test]
async fn a_confirmed_switch_does_not_authorize_a_reported_setting() -> Result {
    run(
        "Deje la luz al 40%.",
        Input::AfterOff,
        Some("unverified_light_followup"),
    )
    .await?;
    run(REPORT, Input::AfterOff, Some(PAST)).await
}

#[tokio::test]
async fn explicit_imperatives_still_change_and_confirm_exactly_once() -> Result {
    for verb in ["poné", "dejá", "ajustá", "configurá", "bajá"] {
        run(&format!("Nexa, {verb} la luz al 40%."), Input::Direct, None).await?;
    }
    let trial = observe_with_state(
        "Nexa, cortá la luz.",
        clip(0.99),
        true,
        Tail::Quiet,
        Some(false),
    )
    .await?;
    assert!(trial.confirmed(false, false), "{trial:?}");
    Ok(())
}
