//! MOD50. A shared modal can govern two explicit infinitives. In .47
//! the second infinitive is not a clause head, and the single-lamp
//! grammar rejects the remaining conjunction as an incomplete target.
//! This fixture observes attempted sends only. It has no state stream.
use super::*;
use nexa_nlu::normalize::words;
use tokio::sync::{
    broadcast::{self, error::TryRecvError},
    mpsc,
};
use v1::CommandTailState as Tail;

const REQUEST: &str = "Nexa, ¿podés apagar la luz del hall y prender la luz?";
const REVERSE: &str = "Nexa, ¿podrías encender la luz del living y apagar la luz del hall?";
const ORDER: &str = "Nexa, apagá la luz del hall y prendé la luz.";
const TURN: &str = "modal";
const FOLLOWUP: &str = "Apagá la luz";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Session {
    Review,
    Guest,
    Legacy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Projection {
    Redacted,
    OperatorPreview,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    Clear,
    SharedLamp,
    NoSecondGrant,
    Tied,
    Ambiguous,
    Contested,
    Cut,
    Compressed,
    Recovered,
    MultiRate,
    UnconfiguredMultiRate,
    Configured,
    Attempted,
    WeakWake,
    WeakReading,
    Segmented,
    Window,
    Continued,
    Unknown,
}

#[derive(Debug)]
struct Observation {
    turn: Value,
    sent: Vec<Value>,
    answer: Option<String>,
    tails: usize,
    model_requests: usize,
}

async fn exercise(primary: &str, shadow: &str, signal: Signal) -> Result<Observation> {
    let projection = if primary == ORDER {
        Projection::OperatorPreview
    } else {
        Projection::Redacted
    };
    exercise_in(primary, shadow, signal, Session::Review, projection).await
}

// Do not skip an event to find the one we wanted. This harness has a
// single voice source and no HA sync. Match the operator stream against
// the entire sequence from the original publisher, including turn IDs.
async fn next_event(
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    published: &mut broadcast::Receiver<v1::LiveRuntimeEvent>,
    kind: Event,
) -> Result<v1::LiveRuntimeEvent> {
    let entry = tokio::time::timeout(Duration::from_secs(5), events.message())
        .await??
        .ok_or("operator event stream closed")?;
    assert_eq!(entry, published.try_recv()?);
    assert_eq!(entry.kind(), kind);
    assert_eq!(entry.conversation_id, TURN);
    assert_eq!(entry.room_id, "living");
    Ok(entry)
}

// The mock can propose an allowed switch, but cannot supply missing evidence.
// Keep local and cloud paths distinct, even though both point at the double.
async fn exercise_in(
    primary: &str,
    shadow: &str,
    signal: Signal,
    session: Session,
    projection: Projection,
) -> Result<Observation> {
    const EPOCH: u64 = 7;
    // Select the privacy assertion before the model, event or reply can influence it.
    let preview = projection == Projection::OperatorPreview;
    let ha = MockServer::start().await;
    for entity in [HALL, LIVING] {
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{entity}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "entity_id":entity, "state":"off", "attributes":{}
            })))
            .mount(&ha)
            .await;
    }
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&ha)
        .await;
    let model = MockServer::start().await;
    let action = json!({
        "action":{"entity_id":LIVING,"operation":"turn_on","params":{}},
        "confidence":0.99, "reply":"Listo."
    });
    let chunk = json!({"choices":[{"delta":{"content":action.to_string()}}]});
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&model)
        .await;
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = format!("{}/fast/v1", model.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", model.uri());
            if signal == Signal::Configured {
                cfg.core.audio.parakeet_model = "mock-verifier".into();
            }
            if signal == Signal::MultiRate {
                cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                    room_id: "living".into(),
                    verifier_model: "stt/verifier".into(),
                });
            }
            for (room, entity) in [("living", LIVING), ("hall", HALL)] {
                if let Some(r) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == room) {
                    let target = if signal == Signal::SharedLamp {
                        LIVING
                    } else {
                        entity
                    };
                    r.default_light = Some(target.into());
                }
                cfg.ha_controls
                    .entities
                    .insert(entity.into(), vec!["turn_on".into(), "turn_off".into()]);
            }
            if signal == Signal::NoSecondGrant {
                cfg.ha_controls
                    .entities
                    .insert(LIVING.into(), vec!["turn_off".into()]);
            }
        },
        true,
    )
    .await?;
    assert!(h.config.ha_controls.allows(HALL, "turn_off"));
    assert!(h.config.ha_controls.allows(LIVING, "turn_off"));
    assert_eq!(
        h.config.ha_controls.allows(LIVING, "turn_on"),
        signal != Signal::NoSecondGrant
    );
    if session != Session::Legacy {
        // A pause is only a guest session after consent. Turning off
        // review in a fresh legacy harness would leave it in legacy mode.
        private_review::private_mode(&mut h, true).await?;
        if session == Session::Guest {
            private_review::private_mode(&mut h, false).await?;
        }
    }
    let mut published = h.brain.events.subscribe();
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
        })
        .await?
        .into_inner();
    let tail = match signal {
        Signal::Continued => Tail::Continued,
        Signal::Unknown => Tail::Unspecified,
        _ => Tail::Quiet,
    };
    h.tail.answer(TURN, tail).await;
    let kind = match signal {
        Signal::Recovered => Kind::RecoveredCommand,
        Signal::MultiRate | Signal::UnconfiguredMultiRate => Kind::MultiRateWake,
        _ => Kind::Command,
    };
    let wake_score = if signal == Signal::WeakWake {
        0.59
    } else {
        0.99
    };
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: TURN.into(),
            room_id: "living".into(),
            capture_epoch: EPOCH,
            kind: kind.into(),
            rms: 0.08,
            wake_score,
            uncontested_wake: !matches!(signal, Signal::Tied | Signal::Contested),
            ambiguous_source: matches!(signal, Signal::Tied | Signal::Ambiguous),
            leading_speech_cut: signal == Signal::Cut,
            continues_segment: signal == Signal::Segmented,
            follow_up_of: if signal == Signal::Window {
                "old".into()
            } else {
                String::new()
            },
            parakeet_shadow_text: shadow.into(),
            parakeet_latency_ms: if signal == Signal::Attempted { 50 } else { 0 },
            ..Default::default()
        },
        64_000,
        vec![v1::TranscribeResponse {
            text: primary.into(),
            avg_logprob: if signal == Signal::WeakReading {
                -0.61
            } else {
                -0.10
            },
            no_speech_prob: 0.001,
            compression_ratio: if signal == Signal::Compressed {
                4.5
            } else {
                1.1
            },
            ..Default::default()
        }],
    )
    .await?;
    if signal != Signal::UnconfiguredMultiRate {
        // Even the 0.59 control is an acoustic wake. It fails the additional
        // 0.60 modal floor only after the primary has been transcribed.
        assert!(wake_score >= h.config.core.audio.wake_threshold);
        let wake = next_event(&mut events, &mut published, Event::Wake).await?;
        let payload: Value = serde_json::from_str(&wake.payload_json)?;
        assert_eq!(payload, json!({"event":"acoustic_wake"}));
    }
    let initial = next_event(&mut events, &mut published, Event::Turn).await?;
    let turn: Value = serde_json::from_str(&initial.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    if signal == Signal::UnconfiguredMultiRate {
        // Only this input is rejected before STT, with the short event schema.
        assert_eq!(
            turn,
            json!({
                "kind": Kind::MultiRateWake.as_str_name(),
                "admitted": false,
                "reason": "multi_rate_not_configured",
            })
        );
        assert_eq!(h.modes.try_recv(), Err(mpsc::error::TryRecvError::Empty));
    } else {
        assert_ne!(turn["reason"], "multi_rate_not_configured");
        assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    }
    let answer = if admitted {
        let text = receive(&mut h.spoken).await?;
        let chunks = h.playback().await?;
        assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
        // The last audio chunk precedes the receipt. Wait for Brain to
        // publish the result and patch playback_status before reading it.
        for status in ["started", "completed"] {
            let entry = next_event(&mut events, &mut published, Event::Tts).await?;
            let payload: Value = serde_json::from_str(&entry.payload_json)?;
            // The fixed no-change prompt is on the operator notice list.
            let expected = if text == NO_CHANGE {
                json!({"status":status,"text":NO_CHANGE})
            } else {
                json!({"status":status})
            };
            assert_eq!(payload, expected);
        }
        Some(text)
    } else {
        None
    };
    assert_history_permissions(&mut h).await?;
    let before = conversations(&mut h).await?;
    if signal == Signal::UnconfiguredMultiRate {
        assert!(answer.is_none());
        assert_eq!(before, json!([]));
    } else {
        assert_eq!(
            before,
            expected_history(&initial, &turn, kind, primary, answer.as_deref(), preview)
        );
    }
    // Only test the closed window for a private modal, clarification or
    // rejection. Ordinary admitted imperatives and chat are out of scope.
    if !preview {
        absent_words(&turn, primary, shadow);
        absent_words(&before, primary, shadow);
        // The scripted fixture does not infer the parent. Supply its exact
        // ID and epoch so a mismatched parent cannot hide an open window.
        h.capture_clip(
            FOLLOWUP,
            v1::AudioUtterance {
                utterance_id: "after".into(),
                room_id: "living".into(),
                capture_epoch: EPOCH,
                kind: Kind::FollowUp.into(),
                follow_up_of: TURN.into(),
                ..Default::default()
            },
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        assert_eq!(conversations(&mut h).await?, before);
    }
    // The mocks are live here. Observe all remaining work through shutdown,
    // including extra synthesis, orphan audio and delayed recognition.
    assert!(!h.spoken.is_closed() && !h.played.is_closed() && !h.modes.is_closed());
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let requests = h.tail.requests.clone();
    drop(events);
    h.stop().await?;
    tokio::time::timeout(Duration::from_secs(2), async {
        assert!(
            spoken.recv().await.is_none(),
            "unexpected synthesis: {primary}"
        );
        assert!(
            played.recv().await.is_none(),
            "unexpected playback: {primary}"
        );
        // The harness clock never advances after consent. The scripted
        // crop starts four seconds before consent; the follow-up has no
        // start bound. Neither is eligible for idle review in this fixture.
        assert_eq!(
            modes.recv().await,
            None,
            "unexpected recognition: {primary}"
        );
    })
    .await?;
    assert!(
        matches!(
            published.try_recv(),
            Err(TryRecvError::Closed | TryRecvError::Empty)
        ),
        "unexpected event after {session:?} turn"
    );
    let requests = requests.lock().await;
    for tail in requests.iter() {
        assert_eq!(tail.utterance_id, TURN);
        assert_eq!(tail.room_id, "living");
        assert_eq!(tail.capture_epoch, EPOCH);
    }
    let tails = requests.len();
    drop(requests);
    let calls = model.received_requests().await.ok_or("no model log")?;
    for call in &calls {
        assert_eq!(call.method.as_str(), "POST");
        assert_eq!(call.url.path(), "/fast/v1/chat/completions");
    }
    Ok(Observation {
        turn,
        answer,
        tails,
        sent: posts(&ha).await?,
        model_requests: calls.len(),
    })
}

async fn assert_history_permissions(h: &mut Harness) -> Result {
    // A forged conversation grant outside the operator role must fail
    // for both RPCs, even when the operator can see a preview.
    let forged = actor(Role::Home, &[P::ConversationsRead]);
    for (reader, expected) in [
        (Some(forged.clone()), Code::PermissionDenied),
        (None, Code::Unauthenticated),
        (Some(actor(Role::Operator, &[])), Code::PermissionDenied),
    ] {
        let denied = h
            .client
            .subscribe_live_events(v1::SubscribeLiveEventsRequest { actor: reader })
            .await
            .err()
            .ok_or("live events accepted a missing or out-of-role grant")?;
        assert_eq!(denied.code(), expected);
    }
    // DiagnosticsRead may subscribe to its own event stream. It does
    // not grant any access to the conversation history.
    for (reader, expected) in [
        (Some(forged), Code::PermissionDenied),
        (None, Code::Unauthenticated),
        (Some(actor(Role::Operator, &[])), Code::PermissionDenied),
        (
            Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            Code::PermissionDenied,
        ),
    ] {
        let denied = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: reader,
                ..Default::default()
            })
            .await
            .err()
            .ok_or("history returned without conversations permission")?;
        assert_eq!(denied.code(), expected);
    }
    Ok(())
}

async fn conversations(h: &mut Harness) -> Result<Value> {
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    Ok(serde_json::from_str(&history.payload_json)?)
}

// Reconstruct the closed projection rather than trusting an arbitrary
// event field just because it was also copied into the history.
fn expected_history(
    initial: &v1::LiveRuntimeEvent,
    turn: &Value,
    kind: Kind,
    primary: &str,
    answer: Option<&str>,
    preview: bool,
) -> Value {
    assert!(turn["avg_logprob"].is_number() && turn["compression_ratio"].is_number());
    assert!(
        turn["path"]
            .as_str()
            .and_then(v1::PathType::from_str_name)
            .is_some()
    );
    for field in ["reason", "wake_gate", "multi_rate_gate"] {
        if field == "reason" {
            use nexa_nlu::grammar::GrammarBlock;
            // Only the non-immediate grammar codes carry a colon. Do not
            // accept an arbitrary prefix or suffix in a private event.
            if [
                GrammarBlock::Negation,
                GrammarBlock::Conditional,
                GrammarBlock::ReportedSpeech,
                GrammarBlock::Past,
                GrammarBlock::Future,
                GrammarBlock::Information,
                GrammarBlock::Deferred,
                GrammarBlock::Reminder,
            ]
            .iter()
            .any(|reason| turn[field] == reason.code())
            {
                continue;
            }
        }
        assert!(
            turn[field].is_null()
                || turn[field].as_str().is_some_and(|s| !s.is_empty()
                    && s.bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')),
            "unexpected event value in {field}"
        );
    }
    let mut routing = json!({
        "kind":kind.as_str_name(), "admitted":answer.is_some(),
        "transcript":preview.then_some(primary),
        "normalized":preview.then(|| nexa_nlu::normalize_utterance(primary)),
        "path":turn["path"], "reason":turn["reason"],
        "wake_gate":turn["wake_gate"], "multi_rate_gate":turn["multi_rate_gate"],
        "avg_logprob":turn["avg_logprob"], "compression_ratio":turn["compression_ratio"],
    });
    assert_eq!(turn, &routing);
    let Some(answer) = answer else {
        return json!([]);
    };
    routing["playback_status"] = json!("completed");
    if preview {
        routing["reply"] = json!(answer);
    }
    match answer {
        OVERLAP | UNVERIFIED => {} // A clarification has no action record.
        NO_CHANGE | DENIED => {
            // Only the later policy refusal records the proposed target.
            let attributed = answer == DENIED;
            if attributed {
                routing["executed_entity"] = json!(LIVING);
                routing["executed_operation"] = json!("turn_on");
            }
            routing["executed_status"] = json!("denied_action");
            routing["actions"] = json!([{
                "entity_id":attributed.then_some(LIVING),
                "operation":attributed.then_some("turn_on"),
                "status":"denied_action","detail":null,
            }]);
        }
        _ => {
            let off =
                json!({"entity_id":HALL, "operation":"turn_off", "status":"accepted", "detail":""});
            let on = json!({"entity_id":LIVING, "operation":"turn_on", "status":"accepted", "detail":""});
            let actions = match answer {
                // Both rooms explicitly map to LIVING only in this control.
                "Mandé la orden." if turn["reason"] == "duplicate_effect_collapsed" => vec![on],
                "Mandé la orden. Mandé la orden." if primary == REVERSE => vec![on, off],
                "Mandé la orden. Mandé la orden." => vec![off, on],
                _ => panic!("unexpected modal reply"),
            };
            let last = &actions[actions.len() - 1];
            routing["executed_entity"] = last["entity_id"].clone();
            routing["executed_operation"] = last["operation"].clone();
            routing["executed_status"] = json!("accepted");
            routing["executed_detail"] = json!("");
            routing["executed_at_unix_ms"] = json!(initial.emitted_at_unix_ms);
            routing["actions"] = json!(actions);
        }
    }
    json!([{
        "conversation_id":TURN, "room_id":"living",
        "observed_at_unix_ms":initial.emitted_at_unix_ms, "routing":routing
    }])
}

fn contains_private_words(value: &Value, primary: &str, shadow: &str) -> bool {
    // Work with decoded keys and strings. JSON escapes for controls such
    // as a leading newline would otherwise turn "luz" into the word "nluz".
    fn collect(value: &Value, out: &mut String) {
        match value {
            Value::Object(map) => {
                for (key, entry) in map {
                    out.push(' ');
                    out.push_str(key);
                    collect(entry, out);
                }
            }
            Value::Array(items) => {
                for entry in items {
                    collect(entry, out);
                }
            }
            Value::String(text) => {
                out.push(' ');
                out.push_str(text);
            }
            _ => {}
        }
    }

    let mut decoded = String::new();
    collect(value, &mut decoded);
    let observed = words(&decoded.replace('_', " "));
    // Spanish fragments are distinctive in these synthetic fixtures, even
    // inside a concatenated field name. Room and entity labels are not.
    [primary, shadow, FOLLOWUP].iter().any(|text| {
        let needle = words(text);
        !needle.is_empty() && observed.contains(&needle)
    }) || [
        "podes", "podrias", "puedes", "pude", "apag", "pagar", "encend", "enciend", "prend", "luz",
        "luces",
    ]
    .iter()
    .any(|&fragment| observed.contains(fragment))
}

fn absent_words(value: &Value, primary: &str, shadow: &str) {
    assert!(!contains_private_words(value, primary, shadow), "{value}");
}

#[test]
fn private_sentinels_cover_either_clause_shadow_and_followup() {
    for fragment in [
        "¿podés apagar la luz del hall y prender la luz?",
        "apagar la luz del hall",
        "prender la luz",
        "PODRÍAS",
        "encender",
        "luz la prendER",
        "apagar_la_luz",
        "APAGÁ",
        "\nluz",
        "\tpuedes",
        "\rencendé",
        "\0apagame",
        "apagarLuz",
        "prendió",
    ] {
        let leak = json!([{"routing":{"hidden":[fragment]}}]);
        assert!(
            contains_private_words(&leak, REQUEST, REVERSE),
            "{fragment}"
        );
    }
    // None of these words is a fixture marker. A search of serialized JSON
    // would merge the escape letters with the tokens and miss this reading.
    assert!(contains_private_words(
        &json!({"routing":[{"detail":"frase\tsintética\nreservada"}]}),
        "",
        "frase sintética reservada",
    ));
    assert!(contains_private_words(
        &json!({"routing":[{"apagarLuz":false}]}),
        REQUEST,
        REVERSE,
    ));
    absent_words(
        &json!({"room_id":"living", "entity_id":HALL, "operation":"turn_off",
            "reason":"unverified_modal_lights","kind":"UTTERANCE_KIND_MULTI_RATE_WAKE"}),
        REQUEST,
        REVERSE,
    );
}

fn redacted(turn: &Value) {
    assert!(turn.get("reply").is_none(), "{turn}");
    for key in ["transcript", "normalized"] {
        assert_eq!(turn.get(key), Some(&Value::Null), "{turn}");
    }
}

async fn two_lamps(text: &str, shadow: &str, reverse: bool) -> Result {
    let got = exercise(text, shadow, Signal::Clear).await?;
    assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{text}: {got:?}");
    assert_eq!(got.turn["admitted"], true, "{text}: {got:?}");
    if text == ORDER {
        // An admitted ordinary imperative retains the operator preview.
        assert_eq!(got.turn["transcript"], ORDER);
        assert_eq!(got.turn["normalized"], ORDER.to_lowercase());
    } else {
        redacted(&got.turn);
        absent_words(&got.turn, text, shadow);
    }
    let mut expected = [
        json!(["/api/services/light/turn_off", {"entity_id":HALL}]),
        json!(["/api/services/light/turn_on", {"entity_id":LIVING}]),
    ];
    if reverse {
        expected.reverse();
    }
    assert_eq!(got.sent, expected, "{text}: {got:?}");
    assert_eq!(got.tails, 1, "{text}: {got:?}");
    assert_eq!(got.model_requests, 0, "{text}: {got:?}");
    assert_eq!(
        got.answer.as_deref(),
        Some("Mandé la orden. Mandé la orden."),
        "{text}: {got:?}"
    );
    Ok(())
}

const OVERLAP: &str = "Hay dos pedidos para el mismo dispositivo. ¿Qué querés que haga?";
const UNVERIFIED: &str =
    "No pude verificar todos los dispositivos. Repetí los pedidos por separado.";
const NO_CHANGE: &str = "No hice cambios en la casa.";
const DENIED: &str = "No puedo ejecutar esa acción por voz.";

async fn no_effect(primary: &str, shadow: &str, signal: Signal) -> Result<Observation> {
    no_effect_or_reply(primary, shadow, signal, None).await
}

// The listed controls must exercise the established response path. A
// silent rejection cannot demonstrate refusal of the model proposal.
async fn no_effect_or_reply(
    primary: &str,
    shadow: &str,
    signal: Signal,
    permitted: Option<&str>,
) -> Result<Observation> {
    no_effect_in(primary, shadow, signal, Session::Review, permitted).await
}

async fn no_effect_in(
    primary: &str,
    shadow: &str,
    signal: Signal,
    session: Session,
    permitted: Option<&str>,
) -> Result<Observation> {
    let projection = if matches!(permitted, Some(NO_CHANGE | DENIED)) {
        Projection::OperatorPreview
    } else {
        Projection::Redacted
    };
    let got = exercise_in(primary, shadow, signal, session, projection).await?;
    assert!(
        got.sent.is_empty(),
        "{primary} / {shadow} {signal:?}: {got:?}"
    );
    assert!(
        got.turn["admitted"] == false || got.turn["path"] != "PATH_TYPE_COMPOUND",
        "{primary} / {shadow} {signal:?}: {got:?}"
    );
    assert_eq!(
        got.turn["admitted"],
        permitted.is_some(),
        "{primary} / {shadow}: {got:?}"
    );
    if let Some(expected) = permitted {
        assert_eq!(got.answer.as_deref(), Some(expected), "{got:?}");
        assert_eq!(got.tails, 0, "{got:?}");
        match expected {
            NO_CHANGE | DENIED => {
                // This is ordinary local chat. Reject the actionable
                // proposal and its false "Listo." even if fully confident.
                assert_eq!(got.turn["path"], "PATH_TYPE_SLOW_LLM", "{got:?}");
                assert_eq!(got.turn.get("reason"), Some(&Value::Null));
                assert_eq!(got.turn["transcript"], primary);
                assert_eq!(
                    got.turn["normalized"],
                    nexa_nlu::normalize_utterance(primary)
                );
                assert_eq!(got.model_requests, 1, "{got:?}");
            }
            OVERLAP | UNVERIFIED => {
                assert_eq!(got.turn["path"], "PATH_TYPE_FAST_HOUSEHOLD", "{got:?}");
                let reason = if expected == OVERLAP {
                    "overlapping_device_effects"
                } else {
                    "unverified_device_effects"
                };
                assert_eq!(got.turn["reason"], reason, "{got:?}");
                redacted(&got.turn);
                absent_words(&got.turn, primary, shadow);
                assert_eq!(got.model_requests, 0, "{got:?}");
            }
            _ => panic!("unknown negative control"),
        }
    } else {
        if signal != Signal::UnconfiguredMultiRate {
            redacted(&got.turn);
        }
        assert!(
            got.answer.is_none(),
            "{primary} / {shadow} {signal:?}: {got:?}"
        );
        let waited = matches!(signal, Signal::Unknown | Signal::Continued);
        assert_eq!(
            (got.tails, got.model_requests),
            (usize::from(waited), 0),
            "{primary} / {shadow} {signal:?}: {got:?}"
        );
    }
    Ok(got)
}

#[tokio::test]
async fn guest_and_legacy_modes_never_bypass_verification_or_grant_followup() -> Result {
    for session in [Session::Guest, Session::Legacy] {
        let got = exercise_in(
            REQUEST,
            REQUEST,
            Signal::Clear,
            session,
            Projection::Redacted,
        )
        .await?;
        redacted(&got.turn);
        assert_eq!(
            got.turn["path"], "PATH_TYPE_COMPOUND",
            "{session:?}: {got:?}"
        );
        assert_eq!(got.turn["admitted"], true, "{session:?}: {got:?}");
        assert_eq!(
            got.sent,
            [
                json!(["/api/services/light/turn_off", {"entity_id":HALL}]),
                json!(["/api/services/light/turn_on", {"entity_id":LIVING}]),
            ],
            "{session:?}: {got:?}"
        );
        assert_eq!(
            got.answer.as_deref(),
            Some("Mandé la orden. Mandé la orden.")
        );
        assert_eq!(
            (got.tails, got.model_requests),
            (1, 0),
            "{session:?}: {got:?}"
        );
        for (signal, shadow, reason) in [
            (Signal::Clear, "", "unverified_modal_lights"),
            (Signal::Clear, REVERSE, "conflicting_action_evidence"),
            (Signal::WeakWake, REQUEST, "unverified_modal_lights"),
            (Signal::Contested, REQUEST, "unverified_modal_lights"),
        ] {
            let got = exercise_in(REQUEST, shadow, signal, session, Projection::Redacted).await?;
            assert_eq!(
                got.turn["admitted"], false,
                "{session:?} {signal:?}: {got:?}"
            );
            assert_eq!(
                got.turn["path"], "PATH_TYPE_COMPOUND",
                "{session:?} {signal:?}: {got:?}"
            );
            assert_eq!(
                got.turn["reason"], reason,
                "{session:?} {signal:?}: {got:?}"
            );
            redacted(&got.turn);
            assert!(got.answer.is_none() && got.sent.is_empty(), "{got:?}");
            assert_eq!((got.tails, got.model_requests), (0, 0), "{got:?}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn private_clarifications_and_tail_vetoes_never_grant_followup_outside_review() -> Result {
    for session in [Session::Guest, Session::Legacy] {
        for (signal, answer) in [
            (Signal::SharedLamp, OVERLAP),
            (Signal::NoSecondGrant, UNVERIFIED),
        ] {
            no_effect_in(REQUEST, REQUEST, signal, session, Some(answer)).await?;
        }
        for (signal, reason) in [
            (Signal::Continued, "speech_continued"),
            (Signal::Unknown, "speech_tail_unavailable"),
        ] {
            let got = no_effect_in(REQUEST, REQUEST, signal, session, None).await?;
            assert_eq!(
                got.turn["reason"], reason,
                "{session:?} {signal:?}: {got:?}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn ordinary_chat_still_refuses_both_model_proposals_outside_review() -> Result {
    // Assert the existing operator preview and denial. This control
    // makes no assertion about ordinary chat continuation windows.
    for session in [Session::Guest, Session::Legacy] {
        for (text, answer) in [
            (
                "Nexa, ¿podés apagar la luz del hall y ¿prender la luz?",
                DENIED,
            ),
            (
                "Nexa, ¿podés pagar la luz del hall y prender la luz?",
                NO_CHANGE,
            ),
        ] {
            no_effect_in(text, text, Signal::Clear, session, Some(answer)).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn ordinary_imperatives_establish_the_permitted_ordered_pair() -> Result {
    two_lamps(ORDER, ORDER, false).await?;
    two_lamps(ORDER, "", false).await
}

#[tokio::test]
async fn one_modal_governs_two_lamp_infinitives_and_one_tail_check() -> Result {
    two_lamps(REQUEST, REQUEST, false).await?;
    two_lamps(
        REQUEST,
        "nexa podes apagar la luz del hall y prender la luz",
        false,
    )
    .await
}

#[tokio::test]
async fn explicit_rooms_keep_the_reversed_order_under_one_modal() -> Result {
    two_lamps(REVERSE, REVERSE, true).await
}

#[tokio::test]
async fn an_absent_closing_mark_still_requires_every_word_in_both_readings() -> Result {
    let open = "Nexa ¿podés apagar la luz del hall y prender la luz";
    two_lamps(open, open, false).await?;
    two_lamps(open, REQUEST, false).await?;
    two_lamps(REQUEST, open, false).await?;
    for shadow in [
        "Nexa ¿podés apagar la luz del hall y la luz",
        "Nexa ¿podés apagar la luz y prender la luz",
        "Nexa ¿podés apagar la luz del hall y no prender la luz",
        "Nexa ¿podés apagar la luz del hall y ‘prender la luz’",
        "Nexa ¿podés apagar la luz del hall y ¿prender la luz",
        "Nexa ¿podés? apagar la luz del hall y prender la luz",
        "Nexa ¿podés apagar la luz del hall y apagar la luz del hall",
    ] {
        let got = no_effect(open, shadow, Signal::Clear).await?;
        assert_eq!(
            got.turn["reason"], "conflicting_action_evidence",
            "{shadow}: {got:?}"
        );
    }
    for signal in [Signal::Clear, Signal::Configured, Signal::Attempted] {
        let got = no_effect(open, "", signal).await?;
        assert_eq!(
            got.turn["reason"], "unverified_modal_lights",
            "{signal:?}: {got:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn identical_logical_targets_do_not_form_a_two_lamp_request() -> Result {
    for text in [
        "Nexa, ¿podés apagar la luz del living y apagar la luz?",
        "Nexa, ¿podés prender la luz del hall y encender las luces del hall?",
        "Nexa, ¿podés encender la luz y prender la luz?",
    ] {
        let got = no_effect(text, text, Signal::Clear).await?;
        assert_eq!(got.turn["admitted"], false, "{text}: {got:?}");
        assert_eq!(
            got.turn["reason"], "incomplete_home_command",
            "{text}: {got:?}"
        );
        assert_eq!((got.tails, got.model_requests), (0, 0), "{text}: {got:?}");
    }
    Ok(())
}

#[tokio::test]
async fn distinct_rooms_sharing_one_lamp_keep_the_existing_physical_checks() -> Result {
    let both = "Nexa, ¿podés prender la luz del hall y encender la luz del living?";
    let swapped = "Nexa, ¿podés prender la luz del living y encender la luz del hall?";
    for text in [both, swapped] {
        let got = exercise(text, text, Signal::SharedLamp).await?;
        assert_eq!(got.turn["admitted"], true, "{got:?}");
        assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{got:?}");
        assert_eq!(got.turn["reason"], "duplicate_effect_collapsed", "{got:?}");
        redacted(&got.turn);
        absent_words(&got.turn, text, text);
        assert_eq!(
            got.sent,
            [json!(["/api/services/light/turn_on", {"entity_id":LIVING}])]
        );
        assert_eq!(got.answer.as_deref(), Some("Mandé la orden."));
        assert_eq!((got.tails, got.model_requests), (1, 0));
    }

    let blocked = no_effect_or_reply(REQUEST, REQUEST, Signal::SharedLamp, Some(OVERLAP)).await?;
    assert_eq!(blocked.turn["admitted"], true, "{blocked:?}");
    assert_eq!(
        blocked.turn["reason"], "overlapping_device_effects",
        "{blocked:?}"
    );
    assert_eq!((blocked.tails, blocked.model_requests), (0, 0));
    // Same physical send in all cases. Changing the verbs alone fails
    // token agreement. Swapping logical rooms fails the typed check first.
    let synonym = "Nexa, ¿podés encender la luz del hall y prender la luz del living?";
    for (shadow, reason) in [
        (synonym, "unverified_modal_lights"),
        (swapped, "conflicting_action_evidence"),
    ] {
        let got = no_effect(both, shadow, Signal::SharedLamp).await?;
        assert_eq!(got.turn["admitted"], false, "{got:?}");
        assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{got:?}");
        assert_eq!(got.turn["reason"], reason, "{got:?}");
        assert_eq!((got.tails, got.model_requests), (0, 0), "{got:?}");
    }
    Ok(())
}

#[tokio::test]
async fn withdrawing_only_the_second_permission_blocks_the_first_send_too() -> Result {
    two_lamps(REQUEST, REQUEST, false).await?;
    let got = no_effect_or_reply(REQUEST, REQUEST, Signal::NoSecondGrant, Some(UNVERIFIED)).await?;
    assert_eq!(got.turn["admitted"], true, "{got:?}");
    assert_eq!(got.turn["reason"], "unverified_device_effects", "{got:?}");
    Ok(())
}

#[tokio::test]
async fn both_infinitives_need_independent_targets_before_either_send() -> Result {
    let missing_verb = "Nexa, ¿podés la luz del hall y prender la luz?";
    no_effect_or_reply(missing_verb, missing_verb, Signal::Clear, Some(NO_CHANGE)).await?;
    let outside = "Nexa, ¿podés apagar la luz del hall y prender la luz de la cocina?";
    no_effect_or_reply(outside, outside, Signal::Clear, Some(UNVERIFIED)).await?;
    for text in [
        "Nexa, ¿podés apagar la luz del hall y prender?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz de afuera?",
        "Nexa, ¿podés apagar la luz del living y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz del hall?",
        "Nexa, ¿podés apagar la luz del hall o prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz y apagar?",
    ] {
        no_effect(text, text, Signal::Clear).await?;
    }
    // Tied and Ambiguous deliberately remove source_room. The first
    // target remains explicit, the second cannot use the winning mic.
    for signal in [Signal::Tied, Signal::Contested, Signal::Ambiguous] {
        let got = no_effect(REQUEST, REQUEST, signal).await?;
        assert_eq!(
            got.turn["path"], "PATH_TYPE_COMPOUND",
            "{signal:?}: {got:?}"
        );
        assert_eq!(got.turn["admitted"], false, "{signal:?}: {got:?}");
        assert_eq!(
            got.turn["reason"], "unverified_modal_lights",
            "{signal:?}: {got:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn literal_evidence_must_describe_a_request_in_both_readings() -> Result {
    async fn check(text: &str, permitted: Option<&str>) -> Result {
        no_effect_or_reply(text, text, Signal::Clear, permitted).await?;
        no_effect_or_reply(text, REQUEST, Signal::Clear, permitted).await?;
        let got = no_effect(REQUEST, text, Signal::Clear).await?;
        assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{text}: {got:?}");
        assert_eq!(
            got.turn["reason"], "conflicting_action_evidence",
            "{text}: {got:?}"
        );
        Ok(())
    }
    for text in [
        "Nexa, ¿podés apagar la luz del hall y ‘prender la luz’?",
        "Nexa, ¿podés apagar la luz del hall y prender'la luz?",
        "Nexa, ¿podés apagar la luz del hall y ＇prender la luz＇?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz？",
        "Nexa, ¿podés ver si se apagó la luz del hall y prendió la luz?",
        "Nexa, ayer pude apagar la luz del hall y prender la luz.",
        "Nexa, ¿podés apagar la luz del hall y prendí la luz?",
        "Nexa, ¿podés no apagar la luz del hall y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y no prender la luz?",
        "Nexa, apagar la luz del hall y prender la luz.",
        "¿Podés apagar la luz del hall y prender la luz?",
    ] {
        check(text, None).await?;
    }
    for text in [
        "Nexa, ¿podés apagar la luz del hall y ¿prender la luz?",
        "Nexa, ¿podés? ¿Apagar la luz del hall y prender la luz?",
    ] {
        check(text, Some(DENIED)).await?;
    }
    for text in [
        "Nexa, ¿podés «apagar la luz del hall y prender la luz»?",
        "Nexa, ¿apagar la luz del hall y prender la luz?",
        "Nexa, ¿podés pagar la luz del hall y prender la luz?",
    ] {
        check(text, Some(NO_CHANGE)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn inconsistent_verifier_vetoes_the_entire_plan_before_the_tail() -> Result {
    for shadow in [
        ORDER,
        "Nexa, ¿podés apagar la luz del hall?",
        "Nexa, ¿podés apagar la luz del hall y no prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y ‘prender la luz’?",
        "Nexa, ¿podés apagar la luz del hall y apagar la luz?",
        "Nexa, ¿podés apagar la luz del living y prender la luz del hall?",
        REVERSE,
    ] {
        let got = no_effect(REQUEST, shadow, Signal::Clear).await?;
        assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{shadow}: {got:?}");
        assert_eq!(
            got.turn["reason"], "conflicting_action_evidence",
            "{shadow}: {got:?}"
        );
        assert_eq!((got.tails, got.model_requests), (0, 0), "{shadow}: {got:?}");
    }
    // Nor can a new modal reading rescue an otherwise uncorroborated
    // older imperative just because both produce the same HA requests.
    let got = no_effect(ORDER, REQUEST, Signal::Clear).await?;
    assert_eq!(got.turn["reason"], "conflicting_action_evidence", "{got:?}");
    Ok(())
}

#[tokio::test]
async fn unlike_an_ordinary_plan_the_new_modal_requires_a_complete_pair_of_readings() -> Result {
    for (signal, shadow) in [
        (Signal::Clear, ""),
        (Signal::Configured, ""),
        (Signal::Attempted, ""),
        (Signal::Attempted, "   "),
        // These independently parse to the same device effects. Neither
        // reading contains the exact words of the primary.
        (
            Signal::Clear,
            "Nexa, ¿podés apagar la luz del hall y encender la luz?",
        ),
        (
            Signal::Clear,
            "Nexa, ¿podrías apagar la luz del hall y prender la luz?",
        ),
        (Signal::WeakWake, REQUEST),
        (Signal::WeakReading, REQUEST),
        (Signal::Segmented, REQUEST),
        (Signal::Window, REQUEST),
    ] {
        let got = no_effect(REQUEST, shadow, signal).await?;
        assert_eq!(
            got.turn["reason"], "unverified_modal_lights",
            "{signal:?}: {got:?}"
        );
        assert_eq!(
            (got.tails, got.model_requests),
            (0, 0),
            "{signal:?}: {got:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn the_modal_cannot_bypass_the_stop_or_quality_checks() -> Result {
    for (signal, reason) in [
        (Signal::Cut, "preceding_speech_cut"),
        (Signal::Compressed, "high_compression"),
        (Signal::Recovered, "unverified_recovery"),
        (Signal::MultiRate, "unverified_multi_rate_wake"),
        (Signal::UnconfiguredMultiRate, "multi_rate_not_configured"),
    ] {
        let got = no_effect(REQUEST, REQUEST, signal).await?;
        assert_eq!(got.turn["admitted"], false, "{signal:?}: {got:?}");
        if signal == Signal::MultiRate {
            assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{got:?}");
            assert_eq!(got.turn["kind"], Kind::MultiRateWake.as_str_name());
            // The compound exceeds unvetoed_max_words, so it cannot
            // qualify as a direct multi-rate command even with agreement.
            assert_eq!(
                got.turn["multi_rate_gate"], "insufficient_evidence",
                "{got:?}"
            );
        }
        assert_eq!(got.turn["reason"], reason, "{signal:?}: {got:?}");
        assert_eq!(
            (got.tails, got.model_requests),
            (0, 0),
            "{signal:?}: {got:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_complete_quiet_tail_is_required_for_the_whole_plan() -> Result {
    for (signal, reason) in [
        (Signal::Continued, "speech_continued"),
        (Signal::Unknown, "speech_tail_unavailable"),
    ] {
        let got = no_effect(REQUEST, REQUEST, signal).await?;
        assert_eq!(got.turn["reason"], reason, "{signal:?}: {got:?}");
        assert_eq!(
            (got.tails, got.model_requests),
            (1, 0),
            "{signal:?}: {got:?}"
        );
    }
    Ok(())
}

#[path = "modal_pair/joint_destination.rs"]
mod joint_destination;
