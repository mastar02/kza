//! HF74. Isolate ASR punctuation on the literal beneficiary request.
//! Each positive starts in a fresh house with the lamp in the opposite
//! state, Cosmos on and a model willing to propose the opposite operation.
use super::*;
use Suggestion::{Off, On};

async fn beneficiaries(question: bool) -> Result {
    let mut mismatches = std::collections::BTreeMap::<_, Vec<_>>::new();
    let mut total = 0;
    for (verb, target, offer) in [
        ("encender", true, Off),
        ("prender", true, Off),
        ("apagar", false, On),
    ] {
        let operation = if target { "turn_on" } else { "turn_off" };
        let initial = transitions::Initial::parse(if target { "off_on" } else { "on_on" })?;
        for modal in ["podés", "podes"] {
            let core = format!("me {modal} {verb} la luz");
            let forms = if question {
                [
                    format!("Nexa, ¿{core}?"),
                    format!("Nexa, {core}?"),
                    format!("nexa {core}?"),
                ]
            } else {
                [
                    format!("Nexa, {core}."),
                    format!("Nexa, {core}"),
                    format!("nexa {core}"),
                ]
            };
            for text in forms {
                total += 1;
                let row =
                    transitions::run(initial, direct(&text), Some(offer), &Dispatches::default())
                        .await?;
                assert!(row["failure"].is_null(), "{text} {row}");
                assert_eq!(row["missing_read"], false, "{text} {row}");
                assert_eq!(row["reads_requested"], 1, "{text} {row}");
                let before = &row["transition"]["before"];
                let after = &row["transition"]["after"];
                assert_eq!(before["light_on"], !target);
                assert_eq!(before["cosmos"], true);
                if row["reason"] != "local_light_courtesy" {
                    assert_eq!(row["posts"], json!([]), "{text} {row}");
                    assert_eq!(row["receipts"], json!([]), "{text} {row}");
                    assert_eq!(after, before, "{text} {row}");
                    assert_ne!(row["reply"], "Listo.", "{text} {row}");
                    let signature = format!(
                        "path={} reason={} admitted={} llm_calls={} tail_checked={}",
                        row["path"],
                        row["reason"],
                        row["admitted"],
                        row["llm_calls"],
                        row["tail_checked"]
                    );
                    mismatches.entry(signature).or_default().push(text);
                    continue;
                }
                assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS", "{text} {row}");
                assert_eq!(row["llm_calls"], 0, "{text} {row}");
                assert_eq!(row["tail_checked"], true, "{text} {row}");
                assert_eq!(
                    row["posts"],
                    json!([{
                        "path":format!("light/{operation}"), "body":{"entity_id":LAMP}
                    }]),
                    "{text} {row}"
                );
                assert_eq!(row["confirmed"], true, "{text} {row}");
                assert_eq!(row["receipts"].as_array().map(Vec::len), Some(1));
                assert_eq!(row["receipts"][0]["operation"], operation);
                assert_eq!(
                    row["receipts"][0]["effects"],
                    json!([{"entity_id":LAMP,"operation":operation,"status":"confirmed"}]),
                    "{text} {row}"
                );
                let mut expected = before.clone();
                expected["light_on"] = json!(target);
                assert_eq!(after, &expected, "{text} {row}");
                assert_eq!(row["playback"], "completed", "{text} {row}");
            }
        }
    }
    assert_eq!(total, 18);
    assert!(
        mismatches.is_empty(),
        "{} of {total} missing beneficiary switches {mismatches:?}",
        mismatches.values().map(Vec::len).sum::<usize>()
    );
    Ok(())
}

#[tokio::test]
async fn literal_beneficiary_questions_switch_only_the_local_lamp() -> Result {
    beneficiaries(true).await
}

#[tokio::test]
async fn literal_beneficiary_without_question_marks_keeps_the_same_switch() -> Result {
    beneficiaries(false).await
}

#[tokio::test]
async fn address_person_and_capability_are_not_interchangeable() -> Result {
    for (text, proposal) in [
        ("Me podés encender la luz.", On),
        ("Alexa, me podés apagar la luz.", Off),
        ("Me podés encender la luz, Nexa.", On),
        ("Nexa, me podés apagar la luz, Nexa.", Off),
        ("Nexa, ¿me podés encender la luz, Nexa?", On),
        ("nexa me podes apagar la luz nexa", Off),
        ("Nexa, Juan, me podés prender la luz.", On),
        ("Nexa, ¿sos capaz de apagar la luz?", Off),
        ("Nexa, ¿cómo me podés encender la luz?", On),
        ("Nexa, ¿me podés apagar la luz con la voz?", Off),
        ("Nexa, me puedo encender la luz.", On),
        ("Nexa, me puede apagar la luz.", Off),
        ("Nexa, él me puede prender la luz.", On),
        ("Nexa, me pudiste apagar la luz.", Off),
        ("Nexa, me podías encender la luz.", On),
        ("Nexa, le podés apagar la luz.", Off),
        ("Nexa, te podés prender la luz.", On),
        ("Nexa, nos podes apagar la luz.", Off),
    ] {
        no_switch(direct(text), proposal).await?;
    }
    Ok(())
}

#[tokio::test]
async fn no_repair_of_fragments_quotations_denials_or_retractions() -> Result {
    for (text, proposal) in [
        ("Nexa, me podés apagar la.", Off),
        ("Nexa, me podés encender luz.", On),
        ("Nexa, me podés. Apagar la luz.", Off),
        ("Nexa, me podés prender la luz? No.", On),
        ("Nexa, si digo me podés apagar la luz.", Off),
        ("Nexa, me podés encender la luz...", On),
        ("Nexa, ¿me podés apagar la luz.", Off),
        ("Nexa, «me podés encender la luz».", On),
        ("Nexa, la frase es me podés apagar la luz.", Off),
        ("Nexa, repetí me podés prender la luz.", On),
        ("Nexa, Ana dijo que me podés apagar la luz.", Off),
        ("Nexa, me podés encender la luz. Era un ejemplo.", On),
        ("Nexa, no me podés apagar la luz.", Off),
        ("Nexa, me podés no encender la luz.", On),
        ("Nexa, me podés apagar la luz. Mejor no.", Off),
        ("Nexa, me podés prender la luz. Cancelá.", On),
        ("Nexa, me podés apagar la luz y encenderla.", Off),
        ("Nexa, me podés encender la luz si querés.", On),
    ] {
        no_switch(direct(text), proposal).await?;
    }
    Ok(())
}

#[tokio::test]
async fn no_extra_targets_or_qualifiers_without_question_marks() -> Result {
    for (text, proposal) in [
        ("Nexa, me podés apagar las luces.", Off),
        ("Nexa, me podés encender el escritorio.", On),
        ("Nexa, me podés apagar la luz del living.", Off),
        ("Nexa, me podés encender la luz del escritorio.", On),
        ("Nexa, me podés apagar la luz de la otra sala.", Off),
        ("Nexa, me podés prender la luz mañana.", On),
        ("Nexa, me podés apagar la luz ahora.", Off),
        ("Nexa, me podés encender la luz, por favor.", On),
    ] {
        no_switch(direct(text), proposal).await?;
    }
    Ok(())
}

// Run these vetoes against both the known working question and the
// punctuation variant. Only the evidence under test differs from direct().
#[tokio::test]
async fn a_clear_address_still_requires_a_solo_primary_and_a_quiet_tail() -> Result {
    for text in [
        "Nexa, me podés encender la luz?",
        "Nexa, me podés encender la luz.",
    ] {
        for clip in [
            Clip {
                score: 0.60_f32.next_down(),
                ..direct(text)
            },
            Clip {
                solo: false,
                ..direct(text)
            },
            Clip {
                leading_speech_cut: true,
                ..direct(text)
            },
            Clip {
                command_tail: Tail::Unknown,
                ..direct(text)
            },
            Clip {
                command_tail: Tail::Continued,
                ..direct(text)
            },
            Clip {
                shadow: text.into(),
                ..direct(text)
            },
            Clip {
                shadow: "Nexa, me podés apagar la luz.".into(),
                ..direct(text)
            },
            Clip {
                kind: 5,
                shadow: text.into(),
                ..direct(text)
            },
        ] {
            no_switch(clip, On).await?;
        }
    }
    Ok(())
}

// Clip intentionally has no fields for these delivery facts. Exercise
// them in the real subscription without extending the lab file protocol.
#[derive(Clone, Copy, Debug)]
enum Delivery {
    TiedDespiteSolo,
    Split,
    LinkedCommand,
    OrphanFollowUp,
    ShadowLatency,
    ConfiguredShadow,
}

async fn blocked_delivery(text: &str, delivery: Delivery) -> Result {
    use Delivery::*;
    const ID: &str = "guard-beneficiary";
    let state = fixture(false, false);
    let original = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .snapshot();
    let server = serve_home(Some(On), state.clone()).await;
    let mut h = Harness::start_with_sync(|cfg| {
        configure(cfg, &server);
        if matches!(delivery, ConfiguredShadow) {
            cfg.core.audio.parakeet_model = "stt/verifier".into();
        }
    })
    .await?;
    prepare(&mut h).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    let mut packet = v1::AudioUtterance {
        utterance_id: ID.into(),
        room_id: ROOM.into(),
        capture_epoch: 1,
        kind: v1::UtteranceKind::Command.into(),
        rms: 0.04,
        wake_score: 0.60,
        uncontested_wake: true,
        ..Default::default()
    };
    match delivery {
        TiedDespiteSolo => packet.ambiguous_source = true,
        Split => packet.continues_segment = true,
        LinkedCommand => packet.follow_up_of = "parent".into(),
        OrphanFollowUp => {
            packet.follow_up_of = "parent".into();
            packet.kind = v1::UtteranceKind::FollowUp.into();
            packet.wake_score = 0.0;
            packet.uncontested_wake = false;
        }
        ShadowLatency => packet.parakeet_latency_ms = 1,
        ConfiguredShadow => (),
    }
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.1,
        compression_ratio: 1.0,
        no_speech_prob: 0.001,
        ..Default::default()
    };
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    h.capture_scripted(packet, 42_000, vec![read; 2]).await?;
    if matches!(delivery, OrphanFollowUp) {
        // There is no TURN on a pre-STT skip. Require the actual counter.
        timeout(Duration::from_secs(5), async {
            loop {
                let status = h.client.get_health(v1::Empty {}).await?.into_inner();
                if status
                    .detail
                    .split("; ")
                    .any(|v| v == "expired_followups=1")
                {
                    return Ok::<_, tonic::Status>(());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await??;
        assert!(matches!(
            h.modes.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        assert!(h.tail.requests.lock().await.is_empty());
    } else {
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
        assert!(turn["code"].is_null(), "{delivery:?} {turn}");
        assert_ne!(
            turn["reason"], "local_light_courtesy",
            "{delivery:?} {turn}"
        );
        if turn["admitted"].as_bool().ok_or("missing verdict")? {
            h.playback().await?;
        } else if let Ok(reply) = timeout(
            Duration::from_millis(250),
            event(&mut events, Event::Tts, ID),
        )
        .await
        {
            reply?;
            h.playback().await?;
        }
        let reads = std::iter::from_fn(|| h.modes.try_recv().ok())
            .filter(|m| *m == SttMode::Command)
            .count();
        assert!((1..=2).contains(&reads), "{delivery:?} {turn}");
    }
    // Include a late message in the check even if it arrives after
    // playback returns. "Listo." is the exact mock model proposal.
    let mut speech = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(operator()),
            limit: 128,
        })
        .await?
        .into_inner()
        .receipts;
    h.stop().await?;
    let spoken = std::iter::from_fn(|| speech.try_recv().ok()).collect::<Vec<_>>();
    assert!(!spoken.join(" ").contains("Listo."), "{delivery:?} {text}");
    assert!(matches!(
        speech.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
    ));
    assert_eq!(
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot(),
        original,
        "{delivery:?} {text}"
    );
    assert!(receipts.is_empty(), "{delivery:?} {text}");
    let mut proposals = 0;
    for request in server.received_requests().await.ok_or("missing mock log")? {
        assert!(request.url.query().is_none(), "{delivery:?}");
        if request.method == "POST" {
            assert_eq!(
                request.url.path(),
                "/local/v1/chat/completions",
                "{delivery:?} {text}"
            );
            assert!(!matches!(delivery, OrphanFollowUp));
            proposals += 1;
        } else {
            assert_eq!(request.method.as_str(), "GET");
            let path = request.url.path();
            assert!(
                matches!(path, "/api/states" | "/api/config" | "/api/websocket")
                    || path
                        .strip_prefix("/api/states/")
                        .is_some_and(|id| matches!(id, GROUP | LAMP | COSMOS | AIR | WEATHER)),
                "{delivery:?} {path}"
            );
        }
    }
    assert!(proposals <= 1, "{delivery:?} {text}");
    Ok(())
}

#[tokio::test]
async fn beneficiary_is_never_reconstructed_across_sources_or_turns() -> Result {
    use Delivery::*;
    for text in [
        "Nexa, me podés encender la luz?",
        "Nexa, me podés encender la luz.",
    ] {
        for delivery in [
            TiedDespiteSolo,
            Split,
            LinkedCommand,
            OrphanFollowUp,
            ShadowLatency,
            ConfiguredShadow,
        ] {
            blocked_delivery(text, delivery).await?;
        }
    }
    Ok(())
}
