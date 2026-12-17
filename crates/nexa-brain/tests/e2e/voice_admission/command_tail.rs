//! A late correction can start after the STT crop. The synthetic UDS server
//! answers only for that turn. Its decision cannot substitute for a permission.
use super::*;
use v1::CommandTailState as Tail;

async fn verdict(events: &mut tonic::Streaming<v1::LiveRuntimeEvent>, id: &str) -> Result<Value> {
    Ok(serde_json::from_str(
        &event(events, Event::Turn, id).await?.payload_json,
    )?)
}

async fn vetoed(
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
    reason: &str,
) -> Result {
    let route = verdict(events, id).await?;
    assert_eq!(route["admitted"], false, "{id}");
    assert_eq!(route["reason"], reason, "{id}");
    assert!(route["transcript"].is_null() && route["normalized"].is_null());
    Ok(())
}

#[tokio::test]
async fn a_late_correction_precedes_every_effect_and_never_opens_a_followup() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, text) in [
        ("simple", "Nexa, prendé la luz"),
        (
            "both",
            "Nexa, apagá la luz del hall y prendé la luz del living",
        ),
        ("timer", "Nexa, poné timer de dos minutos"),
        ("item", "Nexa, agregá leche a la lista"),
    ] {
        h.tail.answer(id, Tail::Continued).await;
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: id.to_owned(),
                room_id: "living".into(),
                capture_epoch: 37,
                kind: Kind::Command.into(),
                wake_score: 0.98,
                parakeet_shadow_text: text.to_owned(),
                ..Default::default()
            },
        )
        .await?;
        vetoed(&mut events, id, "speech_continued").await?;
        let calls = std::mem::take(&mut *h.tail.requests.lock().await);
        assert_eq!(
            calls,
            [v1::WaitForCommandTailRequest {
                utterance_id: id.into(),
                room_id: "living".into(),
                capture_epoch: 37,
            }]
        );
    }
    h.capture_from(
        "living",
        "after-veto",
        "Apagá la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    assert!(h.tail.requests.lock().await.is_empty());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_continuing_domestic_fragment_cannot_enter_a_dialogue_or_request_a_room() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, text, tied) in [
        ("ambiguous", "Nexa apagá la luz.", true),
        ("broken", "Nexa, a para el escritorio.", false),
        ("other-room", "Nexa, a para la cocina.", false),
    ] {
        h.tail.answer(id, Tail::Continued).await;
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: id.into(),
                room_id: "living".into(),
                kind: Kind::Command.into(),
                wake_score: 0.98,
                uncontested_wake: !tied,
                ambiguous_source: tied,
                ..Default::default()
            },
        )
        .await?;
        vetoed(&mut events, id, "speech_continued").await?;
    }
    assert_eq!(h.tail.requests.lock().await.len(), 3);
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn ordinary_chat_mentions_do_not_wait_for_the_tail_or_authorize_model_actions() -> Result {
    let cases = [
        "qué es la luz",
        "dame una receta de cocina",
        "explicame cómo encender el aire",
        "quién prendió el escritorio",
        "¿cómo funciona una lámpara?",
        "contame algo sobre la música del salón",
        "me gusta la música",
        "hablame de la cocina",
        "vivo en la cocina",
    ]
    .map(|phrase| (phrase, "turn_on", 0.99));
    // The model proposes the same real-looking effect to every question.
    let (mut h, ha, llm) = suggested_living_actions(&cases).await?;
    for (n, (phrase, _, _)) in cases.iter().enumerate() {
        h.clock.advance(10);
        let id = format!("chat-{n}");
        h.capture_from(
            "living",
            &id,
            &format!("Nexa, {phrase}"),
            Kind::Command,
            0.98,
            "",
        )
        .await?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert!(h.tail.requests.lock().await.is_empty(), "{phrase}");
        assert!(reply.starts_with("No "), "{phrase} {reply}");
        assert_eq!(
            llm.received_requests()
                .await
                .ok_or("missing model requests")?
                .len(),
            n + 1,
            "{phrase}"
        );
        assert!(posts(&ha).await?.is_empty(), "{phrase}");
    }
    h.stop().await
}

#[tokio::test]
async fn a_repeat_notice_and_split_verbs_still_require_the_end_of_speech() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, text, score, state, expected) in [
        (
            "weak",
            "__weak_fragment__",
            0.55,
            Tail::Continued,
            "speech_continued",
        ),
        (
            "split",
            "Nexa, enc endé la luz del hall.",
            0.98,
            Tail::Continued,
            "speech_continued",
        ),
        (
            "unknown",
            "Nexa, a para la sala de estar.",
            0.98,
            Tail::Unspecified,
            "speech_tail_unavailable",
        ),
    ] {
        h.clock.advance(10);
        h.tail.answer(id, state).await;
        h.capture_from("living", id, text, Kind::Command, score, "")
            .await?;
        vetoed(&mut events, id, expected).await?;
        let calls = std::mem::take(&mut *h.tail.requests.lock().await);
        assert_eq!(calls.len(), 1, "{id}");
        assert_eq!(calls[0].utterance_id, id);
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_quiet_reply_check_is_never_an_action_permit() -> Result {
    // Room fragments stop at the local repeat. The split verb still reaches
    // the model with a reply-only check. Only the intact request can act.
    let broken = "enc endé la luz";
    let request = "¿podés por favor encender la luz?";
    let split = "a para el escritorio";
    let infinitive = "a apagar el escritorio";
    let cases = [split, infinitive, broken, request].map(|phrase| (phrase, "turn_on", 0.99));
    let (mut h, ha, llm) = suggested_living_actions(&cases).await?;
    for (id, phrase, expected_model_calls) in [
        ("split", split, 0),
        ("infinitive", infinitive, 0),
        ("fragment", broken, 1),
        ("action", request, 2),
    ] {
        h.clock.advance(10);
        h.tail.answer(id, Tail::Quiet).await;
        h.capture_from(
            "living",
            id,
            &format!("Nexa, {phrase}"),
            Kind::Command,
            0.98,
            "",
        )
        .await?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        let calls = std::mem::take(&mut *h.tail.requests.lock().await);
        assert_eq!(calls.len(), 1, "{id}");
        assert_eq!(calls[0].utterance_id, id);
        assert_eq!(
            llm.received_requests()
                .await
                .ok_or("missing model requests")?
                .len(),
            expected_model_calls,
            "{id}"
        );
        if matches!(id, "split" | "infinitive") {
            assert_eq!(reply, "No entendí bien. Repetí mi nombre y el pedido.");
            assert!(posts(&ha).await?.is_empty());
        } else if id == "fragment" {
            assert_eq!(reply, "No puedo ejecutar esa acción por voz.");
            assert!(posts(&ha).await?.is_empty());
        } else {
            assert_eq!(reply, "Mandé la orden.");
            assert_eq!(
                posts(&ha).await?,
                [json!(["/api/services/light/turn_on", {"entity_id": LIVING}])]
            );
        }
    }
    h.stop().await
}

#[tokio::test]
async fn room_prompt_checks_once_while_status_and_refusals_never_depend_on_the_tail() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, text, expected) in [
        ("state", "Nexa, ¿cómo está la luz?", None),
        (
            "negative",
            "Nexa, no prendas la luz",
            Some("No hice cambios en la casa."),
        ),
        (
            "security",
            "Nexa, cerrá la puerta con llave",
            Some("No controlo cerraduras ni alarmas de seguridad por voz."),
        ),
    ] {
        h.clock.advance(10);
        h.tail.answer(id, Tail::Unspecified).await;
        h.utterance(id, text, Kind::Command).await?;
        let turn = verdict(&mut events, id).await?;
        assert!(h.tail.requests.lock().await.is_empty(), "{id} {turn}");
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        if let Some(expected) = expected {
            assert_eq!(reply, expected, "{id}");
        } else {
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        }
    }
    h.clock.advance(10);
    let reply = h.tail.hold("room").await;
    h.capture_clip(
        "Nexa, apagá la luz",
        v1::AudioUtterance {
            utterance_id: "room".into(),
            room_id: "living".into(),
            kind: Kind::Command.into(),
            wake_score: 0.98,
            ambiguous_source: true,
            ..Default::default()
        },
    )
    .await?;
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.tail.requests.lock().await.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    assert!(h.spoken.try_recv().is_err());
    reply
        .send(Ok(v1::CommandTailResult {
            state: Tail::Quiet.into(),
        }))
        .map_err(|_| "room prompt ended before clearance")?;
    assert_eq!(
        verdict(&mut events, "room").await?["reason"],
        "ask_explicit_room"
    );
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Repetí mi nombre y el pedido con la habitación."
    );
    h.playback().await?;
    assert_eq!(h.tail.requests.lock().await.len(), 1);
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn unknown_disconnected_or_future_versions_do_not_certify_quiet() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, reply) in [
        ("unknown", Ok(v1::CommandTailResult::default())),
        ("future", Ok(v1::CommandTailResult { state: 88 })),
        ("transport", Err(tonic::Status::unavailable("test"))),
        ("old", Err(tonic::Status::unimplemented("test"))),
    ] {
        assert!(h.tail.hold(id).await.send(reply).is_ok());
        h.utterance(id, "Nexa, apagá la luz", Kind::Command).await?;
        vetoed(&mut events, id, "speech_tail_unavailable").await?;
    }
    assert_eq!(h.tail.requests.lock().await.len(), 4);
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn silence_is_never_required_for_time_queries_or_rejected_clips() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.tail.answer("time", Tail::Continued).await;
    h.utterance("time", "Nexa, ¿qué hora es?", Kind::Command)
        .await?;
    assert_eq!(verdict(&mut events, "time").await?["admitted"], true);
    receive(&mut h.spoken).await?;
    h.playback().await?;
    h.capture_clip(
        "Nexa, prendé la luz",
        v1::AudioUtterance {
            utterance_id: "cut".into(),
            room_id: "living".into(),
            kind: Kind::Command.into(),
            wake_score: 0.98,
            leading_speech_cut: true,
            ..Default::default()
        },
    )
    .await?;
    vetoed(&mut events, "cut", "preceding_speech_cut").await?;
    assert!(h.tail.requests.lock().await.is_empty());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_compound_waits_once_and_cannot_act_while_pending() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let reply = h.tail.hold("held").await;
    h.utterance(
        "held",
        "Nexa, apagá la luz del hall y prendé la luz del living",
        Kind::Command,
    )
    .await?;
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.tail.requests.lock().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    assert!(posts(&ha).await?.is_empty());
    assert!(h.spoken.try_recv().is_err());
    reply
        .send(Ok(v1::CommandTailResult {
            state: Tail::Quiet.into(),
        }))
        .map_err(|_| "tail request ended before the answer")?;
    assert_eq!(verdict(&mut events, "held").await?["admitted"], true);
    receive(&mut h.spoken).await?;
    h.playback().await?;
    assert_eq!(h.tail.requests.lock().await.len(), 1);
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [
            json!(["/api/services/light/turn_off", {"entity_id": HALL}]),
            json!(["/api/services/light/turn_on", {"entity_id": LIVING}]),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn late_silence_cannot_refresh_the_original_command() -> Result {
    let (h, ha, mut events) = setup().await?;
    let reply = h.tail.hold("stale").await;
    h.utterance("stale", "Nexa, apagá la luz", Kind::Command)
        .await?;
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.tail.requests.lock().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    h.clock.advance(11);
    reply
        .send(Ok(v1::CommandTailResult {
            state: Tail::Quiet.into(),
        }))
        .map_err(|_| "lost pending request")?;
    vetoed(&mut events, "stale", "speech_tail_expired").await?;
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_stalled_transport_has_a_deadline_and_no_late_effect() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let pending = h.tail.hold("stalled").await;
    h.utterance("stalled", "Nexa, apagá la luz", Kind::Command)
        .await?;
    vetoed(&mut events, "stalled", "speech_tail_unavailable").await?;
    assert_eq!(h.tail.requests.lock().await.len(), 1);
    drop(pending);
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}
