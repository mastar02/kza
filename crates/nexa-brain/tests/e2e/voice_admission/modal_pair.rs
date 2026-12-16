//! MOD50. A shared modal can govern two explicit infinitives. In .47
//! the second infinitive is not a clause head, and the single-lamp
//! grammar rejects the remaining conjunction as an incomplete target.
//! This fixture observes attempted sends only. It has no state stream.
use super::*;
use v1::CommandTailState as Tail;

const REQUEST: &str = "Nexa, ¿podés apagar la luz del hall y prender la luz?";
const REVERSE: &str = "Nexa, ¿podrías encender la luz del living y apagar la luz del hall?";
const ORDER: &str = "Nexa, apagá la luz del hall y prendé la luz.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    Clear,
    Guest,
    Legacy,
    SharedLamp,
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

// Route *both* inference URLs to a double. Even on a fallback it can
// propose an allowed switch, but cannot supply the missing evidence.
async fn exercise(primary: &str, shadow: &str, signal: Signal) -> Result<Observation> {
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
            cfg.core.llm.fast_router_url = format!("{}/v1", model.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/v1", model.uri());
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
        },
        true,
    )
    .await?;
    if signal != Signal::Legacy {
        // A pause is only a guest session after consent. Turning off
        // review in a fresh legacy harness would leave it in legacy mode.
        private_review::private_mode(&mut h, true).await?;
        if signal == Signal::Guest {
            private_review::private_mode(&mut h, false).await?;
        }
    }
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
    let id = "modal";
    let tail = match signal {
        Signal::Continued => Tail::Continued,
        Signal::Unknown => Tail::Unspecified,
        _ => Tail::Quiet,
    };
    h.tail.answer(id, tail).await;
    let kind = match signal {
        Signal::Recovered => Kind::RecoveredCommand,
        Signal::MultiRate | Signal::UnconfiguredMultiRate => Kind::MultiRateWake,
        _ => Kind::Command,
    };
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: id.into(),
            room_id: "living".into(),
            capture_epoch: 7,
            kind: kind.into(),
            rms: 0.08,
            wake_score: if signal == Signal::WeakWake {
                0.59
            } else {
                0.99
            },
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
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    if signal == Signal::UnconfiguredMultiRate {
        assert!(
            h.modes.try_recv().is_err(),
            "misconfigured capture reached STT"
        );
    }
    if admitted {
        h.playback().await?;
    }
    if matches!(signal, Signal::Guest | Signal::Legacy) {
        // A safe initial event does not imply a safe history. The two
        // receipts and the spoken reply can patch it before playback.
        let history = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                ..Default::default()
            })
            .await?
            .into_inner();
        let rows: Vec<Value> = serde_json::from_str(&history.payload_json)?;
        assert_eq!(rows.len(), usize::from(admitted), "{signal:?}: {rows:?}");
        if let Some(row) = rows.first() {
            assert_eq!(row["conversation_id"], id);
            let routing = &row["routing"];
            redacted(routing);
            assert!(routing.get("reply").is_none(), "{routing}");
            let actions = routing["actions"].as_array().ok_or("missing receipts")?;
            assert_eq!(actions.len(), 2);
            assert!(
                actions.iter().all(|a| a["status"] == "accepted"),
                "{routing}"
            );
        }
        // The scripted fixture does not infer the parent. Supply its exact
        // ID and epoch so a mismatched parent cannot hide an open window.
        h.capture_clip(
            "Apagá la luz",
            v1::AudioUtterance {
                utterance_id: "after".into(),
                room_id: "living".into(),
                capture_epoch: 7,
                kind: Kind::FollowUp.into(),
                follow_up_of: id.into(),
                ..Default::default()
            },
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
    }
    // Observe attempted synthesis independently of admission. Keep this
    // receiver and the tail ledger alive until the mock services stop.
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let requests = h.tail.requests.clone();
    drop(events);
    h.stop().await?;
    let answer = spoken.try_recv().ok();
    let tails = requests.lock().await.len();
    Ok(Observation {
        turn,
        answer,
        tails,
        sent: posts(&ha).await?,
        model_requests: model.received_requests().await.ok_or("no model log")?.len(),
    })
}

fn redacted(turn: &Value) {
    for key in ["transcript", "normalized"] {
        assert_eq!(turn.get(key), Some(&Value::Null), "{turn}");
    }
}

async fn two_lamps(text: &str, shadow: &str, reverse: bool) -> Result {
    let got = exercise(text, shadow, Signal::Clear).await?;
    assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{text}: {got:?}");
    assert_eq!(got.turn["admitted"], true, "{text}: {got:?}");
    if text != ORDER {
        redacted(&got.turn);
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

async fn no_effect(primary: &str, shadow: &str, signal: Signal) -> Result<Observation> {
    let got = exercise(primary, shadow, signal).await?;
    assert!(
        got.sent.is_empty(),
        "{primary} / {shadow} {signal:?}: {got:?}"
    );
    assert!(
        got.turn["admitted"] == false || got.turn["path"] != "PATH_TYPE_COMPOUND",
        "{primary} / {shadow} {signal:?}: {got:?}"
    );
    // Non-modal inputs can still be rejected by the old grammar, be
    // clarified locally, or go to chat. A denied device plan is silent.
    if got.turn["admitted"] == false {
        if signal == Signal::UnconfiguredMultiRate {
            // This is a transport rejection before STT and has no text
            // fields at all. A configured verifier must reach dispatch.
            assert_eq!(
                got.turn,
                json!({
                    "kind": Kind::MultiRateWake.as_str_name(),
                    "admitted": false,
                    "reason": "multi_rate_not_configured",
                })
            );
        } else {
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
    for signal in [Signal::Guest, Signal::Legacy] {
        let got = exercise(REQUEST, REQUEST, signal).await?;
        redacted(&got.turn);
        assert_eq!(
            got.turn["path"], "PATH_TYPE_COMPOUND",
            "{signal:?}: {got:?}"
        );
        assert_eq!(got.turn["admitted"], true, "{signal:?}: {got:?}");
        assert_eq!(
            got.sent,
            [
                json!(["/api/services/light/turn_off", {"entity_id":HALL}]),
                json!(["/api/services/light/turn_on", {"entity_id":LIVING}]),
            ],
            "{signal:?}: {got:?}"
        );
        assert_eq!(
            (got.tails, got.model_requests),
            (1, 0),
            "{signal:?}: {got:?}"
        );
        let got = no_effect(REQUEST, "", signal).await?;
        assert_eq!(got.turn["admitted"], false, "{signal:?}: {got:?}");
        assert_eq!(
            got.turn["reason"], "unverified_modal_lights",
            "{signal:?}: {got:?}"
        );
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
    let got = exercise(both, both, Signal::SharedLamp).await?;
    assert_eq!(got.turn["reason"], "duplicate_effect_collapsed", "{got:?}");
    assert_eq!(
        got.sent,
        [json!(["/api/services/light/turn_on", {"entity_id":LIVING}])]
    );
    assert_eq!(got.answer.as_deref(), Some("Mandé la orden."));
    assert_eq!((got.tails, got.model_requests), (1, 0));

    let blocked = no_effect(REQUEST, REQUEST, Signal::SharedLamp).await?;
    assert_eq!(
        blocked.turn["reason"], "overlapping_device_effects",
        "{blocked:?}"
    );
    assert_eq!((blocked.tails, blocked.model_requests), (0, 0));
    // Both readings would reduce to exactly one identical physical send.
    // Disagreement on the logical rooms must veto before that reduction.
    let swapped = "Nexa, ¿podés prender la luz del living y encender la luz del hall?";
    let got = no_effect(both, swapped, Signal::SharedLamp).await?;
    assert_eq!(got.turn["reason"], "conflicting_action_evidence", "{got:?}");
    Ok(())
}

#[tokio::test]
async fn both_infinitives_need_independent_targets_before_either_send() -> Result {
    for text in [
        "Nexa, ¿podés apagar la luz del hall y prender?",
        "Nexa, ¿podés la luz del hall y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz de afuera?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz de la cocina?",
        "Nexa, ¿podés apagar la luz del living y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz del hall?",
        "Nexa, ¿podés apagar la luz del hall o prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz y apagar?",
    ] {
        no_effect(text, text, Signal::Clear).await?;
    }
    for signal in [Signal::Tied, Signal::Contested, Signal::Ambiguous] {
        let got = no_effect(REQUEST, REQUEST, signal).await?;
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
    for text in [
        "Nexa, ¿podés apagar la luz del hall y ‘prender la luz’?",
        "Nexa, ¿podés apagar la luz del hall y prender'la luz?",
        "Nexa, ¿podés apagar la luz del hall y ＇prender la luz＇?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz？",
        "Nexa, ¿podés apagar la luz del hall y ¿prender la luz?",
        "Nexa, ¿podés «apagar la luz del hall y prender la luz»?",
        "Nexa, ¿podés? ¿Apagar la luz del hall y prender la luz?",
        "Nexa, ¿podés ver si se apagó la luz del hall y prendió la luz?",
        "Nexa, ayer pude apagar la luz del hall y prender la luz.",
        "Nexa, ¿podés apagar la luz del hall y prendí la luz?",
        "Nexa, ¿podés no apagar la luz del hall y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y no prender la luz?",
        "Nexa, apagar la luz del hall y prender la luz.",
        "Nexa, ¿apagar la luz del hall y prender la luz?",
        "Nexa, ¿podés pagar la luz del hall y prender la luz?",
        "¿Podés apagar la luz del hall y prender la luz?",
    ] {
        no_effect(text, text, Signal::Clear).await?;
        no_effect(text, REQUEST, Signal::Clear).await?;
        let got = no_effect(REQUEST, text, Signal::Clear).await?;
        assert_eq!(got.turn["path"], "PATH_TYPE_COMPOUND", "{text}: {got:?}");
        assert_eq!(
            got.turn["reason"], "conflicting_action_evidence",
            "{text}: {got:?}"
        );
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
