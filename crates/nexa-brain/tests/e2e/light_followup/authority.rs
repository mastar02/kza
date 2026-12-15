//! Private and guest control never treats a wake score, a quoted name,
//! another assistant's name or speculative ASR as a direct request.
use super::*;

async fn refused(
    h: &mut Harness,
    events: &mut Events,
    id: &str,
    text: &str,
    shadow: &str,
    kind: Kind,
) -> Result {
    let score = if kind == Kind::Command { 0.98 } else { 0.0 };
    h.capture_from("escritorio", id, text, kind, score, shadow)
        .await?;
    let turn: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    if turn["admitted"] == true {
        let _ = receive(&mut h.spoken).await?;
        h.playback().await?;
    }
    assert_eq!(turn["admitted"], false, "{id} {text:?} {shadow:?} {turn}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
    assert!(
        h.queries.try_recv().is_err() && h.spoken.try_recv().is_err(),
        "{id} {turn}"
    );
    Ok(())
}

async fn ring_timer(h: &mut Harness, events: &mut Events, id: &str) -> Result {
    h.capture_from(
        "escritorio",
        id,
        "Nexa, poné un timer de dos segundos",
        Kind::Command,
        0.86,
        "",
    )
    .await?;
    completed(h, events, id, "Temporizador de 2 segundos iniciado.").await?;
    h.clock.advance(3);
    h.brain.poll_household().await?;
    assert!(
        receive(&mut h.spoken)
            .await?
            .contains("Terminó el temporizador")
    );
    h.playback().await?;
    Ok(())
}

#[tokio::test]
async fn protected_ring_stop_requires_a_direct_uncut_command_and_does_not_reopen_listening()
-> Result {
    for guest in [false, true] {
        let (mut h, ha, mut events) = setup().await?;
        private_review::private_mode(&mut h, true).await?;
        if guest {
            private_review::private_mode(&mut h, false).await?;
        }
        ring_timer(&mut h, &mut events, "start").await?;
        refused(
            &mut h,
            &mut events,
            "continuation",
            "Nexa, listo",
            "Nexa, listo",
            Kind::FollowUp,
        )
        .await?;
        for (i, (text, shadow)) in [
            ("Listo", ""),
            ("Listo", "Nexa, listo"),
            ("Alexa, listo", "Alexa, listo"),
            ("Nexa, ¿listo?", ""),
            ("Nexa, «listo»", ""),
            ("Nexa, listo", "Alexa, listo"),
            ("Nexa, listo", "Nexa, no, listo"),
            ("Nexa, listo", "Nexa, ¿listo?"),
        ]
        .into_iter()
        .enumerate()
        {
            refused(
                &mut h,
                &mut events,
                &format!("unverified-{i}"),
                text,
                shadow,
                Kind::Command,
            )
            .await?;
        }
        let text = "Nexa, listo.";
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: "cut".into(),
                room_id: "escritorio".into(),
                kind: Kind::Command.into(),
                wake_score: 0.98,
                leading_speech_cut: true,
                parakeet_shadow_text: text.into(),
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "cut").await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{turn}");
        assert_eq!(turn["reason"], "preceding_speech_cut");
        let shadow = if guest { "Nexa listo" } else { "" };
        h.capture_from("escritorio", "direct", text, Kind::Command, 0.86, shadow)
            .await?;
        completed(&mut h, &mut events, "direct", "Detuve el timbre.").await?;
        h.clock.advance(1);
        h.capture_from(
            "escritorio",
            "after",
            "Apagá la luz",
            Kind::FollowUp,
            0.0,
            "",
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
        h.stop().await?;
        assert!(posts(&ha).await.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn legacy_ring_stop_still_accepts_listo_without_a_name() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    ring_timer(&mut h, &mut events, "start").await?;
    h.capture_from("escritorio", "legacy", "Listo", Kind::Command, 0.86, "")
        .await?;
    completed(&mut h, &mut events, "legacy", "Detuve el timbre.").await?;
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_failed_or_unobserved_dimmer_never_arms_an_unnamed_switch() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    // 30% has no handler (404). 40% is accepted but the lamp stays at 50%.
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .and(body_json(
            json!({"entity_id":"light.escritorio","brightness_pct":40}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&ha)
        .await;
    let mut expected = Vec::new();
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (pct, reply) in [(30, "No pude enviar la orden."), (40, "Mandé la orden.")] {
            h.clock.advance(20);
            let id = format!("dimmer-{private}-{pct}");
            h.capture_from(
                "escritorio",
                &id,
                &format!("Nexa, prendé la luz al {pct}%"),
                Kind::Command,
                0.86,
                "",
            )
            .await?;
            completed(&mut h, &mut events, &id, reply).await?;
            expected.push("/api/services/light/turn_on");
            h.clock.advance(1);
            let after = format!("after-{id}");
            h.capture_from(
                "escritorio",
                &after,
                "Apagá la luz",
                Kind::FollowUp,
                0.0,
                "",
            )
            .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &after).await?.payload_json)?;
            if turn["admitted"] == true {
                let _ = receive(&mut h.spoken).await?;
                h.playback().await?;
            }
            assert_eq!(posts(&ha).await, expected, "{id}");
            assert_eq!(turn["admitted"], false, "{id} {turn}");
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
        }
    }
    h.stop().await
}

#[tokio::test]
async fn a_private_dimmer_needs_complete_playback_a_later_capture_and_a_short_literal_followup()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    let mut expected = Vec::new();
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for scenario in [
            "cut",
            "early",
            "expired",
            "new-wake",
            "different",
            "short-adjustment",
            "quoted",
            "other-room",
        ] {
            h.clock.advance(20);
            let id = format!("dimmer-{private}-{scenario}");
            if scenario == "cut" {
                *h.next_stop.lock().await = Some(support::PlaybackStop::BargeIn);
            }
            h.capture_from(
                "escritorio",
                &id,
                "Nexa, prendé la luz al 50%",
                Kind::Command,
                0.86,
                "",
            )
            .await?;
            let reply = "En el escritorio, la luz está al 50 por ciento.";
            if scenario == "cut" {
                assert_eq!(receive(&mut h.spoken).await?, reply);
                let first = receive(&mut h.played).await?;
                assert_eq!(
                    receive(&mut h.cancelled).await?.barge_in_token,
                    first.barge_in_token
                );
                for status in ["started", "cancelled"] {
                    let msg = event(&mut events, Event::Tts, &id).await?;
                    assert_eq!(
                        serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                        status
                    );
                }
            } else {
                completed(&mut h, &mut events, &id, reply).await?;
            }
            expected.push("/api/services/light/turn_on");
            h.clock.advance(match scenario {
                "early" => 0,
                "expired" => 8,
                _ => 1,
            });
            let kind = if scenario == "new-wake" {
                Kind::Command
            } else {
                Kind::FollowUp
            };
            let text = match scenario {
                "quoted" => "«Apagá la luz»",
                "other-room" => "Apagá la luz del living",
                "different" => "Poné la luz al 30%",
                "short-adjustment" => "Subila al 50",
                _ => "Apagá la luz",
            };
            let result = refused(&mut h, &mut events, &format!("after-{id}"), text, "", kind).await;
            assert_eq!(posts(&ha).await, expected, "{id}");
            result?;
        }
    }
    h.stop().await
}

#[tokio::test]
async fn an_exact_name_after_another_turn_accepts_spoken_pauses_but_not_quotes_or_a_second_addressee()
-> Result {
    let (mut h, ha, mut events) = setup().await?;
    let mut expected = Vec::new();
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (i, name) in [
            "Nexa… ",
            "NEXA; ",
            "Nexa - ",
            "Nexa— ",
            "Nexa? ",
            "Nexa. ",
            "Nexa, Nexa, ",
            "Nexa…",
            "Nexa—",
            "Nexa–",
            "Nexa?",
        ]
        .into_iter()
        .enumerate()
        {
            let id = format!("pause-{private}-{i}");
            h.clock.advance(1);
            h.capture_from(
                "escritorio",
                &id,
                &format!("{name}prendé la luz"),
                Kind::Command,
                0.86,
                "",
            )
            .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], true, "{name} {turn}");
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{name} {turn}");
            completed(&mut h, &mut events, &id, "Luz encendida en el escritorio.").await?;
            expected.push("/api/services/light/turn_on");
            assert_eq!(posts(&ha).await, expected, "{id}");
        }
        for (i, text) in [
            "Nexa… «prendé la luz»",
            "Nexa; Alexa, prendé la luz",
            "Nexa, por favor, Alexa, prendé la luz.",
            "Nexa, che, «prendé la luz».",
            "Nexa— Neza, prendé la luz",
            "Nexa? Siri, prendé la luz",
            "Nexa—«prendé la luz»",
            "Nexa?Alexa, prendé la luz",
            "Nesa…prendé la luz",
            "«Nexa? prendé la luz»",
            "Nexa - “prendé la luz”",
            "Nesa… prendé la luz",
            "Nexa.",
            "Nexa?",
            "Nexa…",
            "¡Nexa!",
            "Nexa, Nexa.",
        ]
        .into_iter()
        .enumerate()
        {
            h.clock.advance(1);
            let id = format!("unsafe-{private}-{i}");
            refused(&mut h, &mut events, &id, text, "", Kind::Command).await?;
            assert_eq!(posts(&ha).await, expected, "{id}");
        }
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn protected_wake_diagnostics_distinguish_a_veto_a_split_and_an_unverified_followup() -> Result
{
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    for (id, text, shadow, kind) in [
        (
            "conflicting_address",
            "Nexa, prendé la luz",
            "Alexa, prendé la luz",
            Kind::Command,
        ),
        (
            "unverified_split_name",
            "Next up, qué recordatorios tengo",
            "",
            Kind::Command,
        ),
        ("unverified_followup", "Apagá la luz", "", Kind::FollowUp),
    ] {
        if kind == Kind::FollowUp {
            h.capture_from(
                "escritorio",
                "safe-clock",
                "Nexa, qué hora es",
                Kind::Command,
                0.89,
                "",
            )
            .await?;
            let _ = receive(&mut h.spoken).await?;
            h.playback().await?;
        }
        h.clock.advance(1);
        let score = if kind == Kind::Command { 0.94 } else { 0.0 };
        h.capture_from("escritorio", id, text, kind, score, shadow)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{turn}");
        assert_eq!(turn["wake_gate"], id, "{turn}");
        assert!(turn["normalized"].is_null() && turn["transcript"].is_null());
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn courtesy_cannot_hide_a_different_addressee_for_a_light() -> Result {
    check_courtesy_tail(
        "Nexa, prendé la luz",
        &[" Alexa, por favor", ", Alexa, por favor", " Google porfa."],
        "Luz encendida en el escritorio.",
        true,
    )
    .await
}

#[tokio::test]
async fn private_effects_cannot_ignore_a_foreign_recipient_at_the_end() -> Result {
    let commands = [
        "Nexa, activá el no molestar Alexa, por favor",
        "Nexa, cancelá el temporizador Siri!",
        "Nexa, pausá el temporizador Alexa, porfa.",
        "Nexa, ejecutá la rutina buenas noches Google",
        "Nexa, apagá la luz en diez minutos Siri.",
        "Nexa, apagá la luz, Siri!",
        "Nexa, prendé la luz Alexa por favor porfa",
    ];
    for guest in [false, true] {
        let (mut h, ha, mut events) = setup().await?;
        private_review::private_mode(&mut h, true).await?;
        if guest {
            private_review::private_mode(&mut h, false).await?;
        }
        for (i, text) in commands.iter().enumerate() {
            for (j, other) in ["", *text].iter().enumerate() {
                let id = format!("foreign-control-{guest}-{i}-{j}");
                h.clock.advance(10);
                refused(&mut h, &mut events, &id, text, other, Kind::Command).await?;
            }
        }
        h.clock.advance(10);
        refused(
            &mut h,
            &mut events,
            "other-timer",
            "Nexa, cancelá el temporizador",
            commands[1],
            Kind::Command,
        )
        .await?;
        h.stop().await?;
        assert!(posts(&ha).await.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn courtesy_cannot_hide_a_different_addressee_for_a_timer() -> Result {
    check_courtesy_tail(
        "Nexa, poné un temporizador de cinco minutos",
        &[
            " Alexa",
            " Alexa, por favor",
            ", Alexa, por favor",
            " Google, por favor, porfa",
            " Siri porfa.",
        ],
        "Temporizador de 300 segundos iniciado.",
        false,
    )
    .await
}

async fn check_courtesy_tail(command: &str, endings: &[&str], reply: &str, light: bool) -> Result {
    // A timer named "temporizador" remains active after the positive
    // control. Each mode needs its own household and its own active names.
    for guest in [false, true] {
        let (mut h, ha, mut events) = setup().await?;
        private_review::private_mode(&mut h, true).await?;
        if guest {
            private_review::private_mode(&mut h, false).await?;
        }
        for (i, ending) in endings.iter().enumerate() {
            let foreign = format!("{command}{ending}");
            for (j, (primary, other)) in [
                (foreign.as_str(), ""),
                (&foreign, &foreign),
                (command, &foreign),
            ]
            .into_iter()
            .enumerate()
            {
                h.clock.advance(10);
                let id = format!("tail-{guest}-{i}-{j}");
                h.capture_from("escritorio", &id, primary, Kind::Command, 0.98, other)
                    .await?;
                let turn: Value = serde_json::from_str(
                    &event(&mut events, Event::Turn, &id).await?.payload_json,
                )?;
                if turn["admitted"] == true {
                    let spoken = receive(&mut h.spoken).await?;
                    h.playback().await?;
                    panic!(
                        "{id} {primary:?} {other:?} answered {spoken:?}, sent {:?}",
                        posts(&ha).await
                    );
                }
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
                assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
                assert!(posts(&ha).await.is_empty(), "{id}");
            }
        }
        let id = format!("courtesy-{guest}");
        let text = format!("{command}, por favor.");
        h.clock.advance(10);
        h.capture_from("escritorio", &id, &text, Kind::Command, 0.98, &text)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{id} {turn}");
        completed(&mut h, &mut events, &id, reply).await?;
        h.stop().await?;
        if light {
            assert_eq!(posts(&ha).await, ["/api/services/light/turn_on"]);
        } else {
            assert!(posts(&ha).await.is_empty());
        }
    }
    Ok(())
}

#[tokio::test]
async fn aliases_cannot_direct_a_private_switch_or_get_authority_from_a_shadow() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (i, name) in [
            "Nesa",
            "Neza",
            "Alexa",
            "Kaza",
            "Casa",
            "Necks",
            "Nexia",
            "Nexta",
            "Nexo",
            "Neska",
            "Nexca",
            "Nexus",
            "Next",
            "Siri",
            "Google",
            "",
            "Nexa, Alexa",
            "Nexa, Neza",
            "Nexa, Nexa, Alexa",
            "Nexa, che, Nexa, Google",
            "Nexa, Nexa, por favor, Casa",
            "Alexa, Nexa",
        ]
        .into_iter()
        .enumerate()
        {
            let text = format!("{name}, encendé la luz.");
            for (j, shadow) in ["", &text, "Nexa, encendé la luz."].into_iter().enumerate() {
                h.clock.advance(10);
                let id = format!("alias-{private}-{i}-{j}");
                let result = refused(&mut h, &mut events, &id, &text, shadow, Kind::Command).await;
                assert!(posts(&ha).await.is_empty(), "{id} {text}");
                result?;
            }
        }
        for (i, (text, shadow)) in [
            ("   ", ""),
            ("«Nexa, encendé la luz»", ""),
            ("\"Nexa, prendé la luz.\"", "Nexa, prendé la luz."),
            ("Nexa, «prendé la luz».", ""),
            ("Nexa, prendé la luz Alexa", ""),
            ("Nexa, prendé la luz, Alexa", ""),
            ("Nexa, prendé la luz, Alexa.", ""),
            ("Nexa, prendé la luz", "Nexa, prendé la luz, Neza."),
            ("Nexa, Nexa, «prendé la luz»", ""),
            ("Nexa, prendé la luz.", "Alexa, encendé la luz."),
            ("Nexa, prendé la luz.", "«Nexa, prendé la luz.»"),
            ("Nexa, prendé la luz.", "Nexa, no la prendas."),
            ("Alexa, está oscuro", ""),
            ("Neza, poné un temporizador de dos minutos", ""),
            ("Nesa, encendé la luz y apagá la del living", ""),
        ]
        .into_iter()
        .enumerate()
        {
            h.clock.advance(10);
            let id = format!("quoted-{private}-{i}");
            refused(&mut h, &mut events, &id, text, shadow, Kind::Command).await?;
            assert!(posts(&ha).await.is_empty(), "{id} {text}");
        }
    }
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn reminders_need_a_direct_private_request_even_after_a_safe_query() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let due = u64::try_from(nexa_household::Clock::now(&*h.clock))? + 3_600_000;
    h.client
        .mutate_reminder(v1::ReminderMutationRequest {
            operation: "create".into(),
            actor: Some(actor(Role::Operator, &[P::TasksRead, P::TasksWrite])),
            payload_json: json!({
                "title": "regar plantas", "room": "escritorio", "due_at_unix_ms": due,
            })
            .to_string(),
            ..Default::default()
        })
        .await?;
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (i, text) in [
            "Qué recordatorios tengo",
            "Alexa, qué recordatorios tengo",
            "«Nexa, qué recordatorios tengo»",
            "Next up, qué recordatorios tengo",
            "Qué recordatorios tengo y qué temporizadores tengo",
            "¿Qué hay en la lista de compras?",
            "¿Cuáles son mis rutinas?",
        ]
        .into_iter()
        .enumerate()
        {
            h.clock.advance(10);
            let id = format!("sensitive-{private}-{i}");
            refused(&mut h, &mut events, &id, text, text, Kind::Command).await?;
        }
        let id = format!("direct-{private}");
        h.capture_from(
            "escritorio",
            &id,
            "Nexa, qué recordatorios tengo",
            Kind::Command,
            0.86,
            "",
        )
        .await?;
        assert!(receive(&mut h.spoken).await?.contains("regar plantas"));
        h.playback().await?;
        for (i, text) in [
            "Qué recordatorios tengo",
            "Alexa, prendé la luz",
            "Prendé la luz",
        ]
        .into_iter()
        .enumerate()
        {
            h.clock.advance(10);
            let id = format!("clock-{private}-{i}");
            h.capture_from(
                "escritorio",
                &id,
                "Nexa, qué hora es",
                Kind::Command,
                0.81,
                "",
            )
            .await?;
            let time = receive(&mut h.spoken).await?;
            assert!(
                time.starts_with("Son las ") || time.starts_with("Es la "),
                "{time}"
            );
            h.playback().await?;
            h.clock.advance(1);
            refused(
                &mut h,
                &mut events,
                &format!("after-{id}"),
                text,
                "",
                Kind::FollowUp,
            )
            .await?;
        }
    }
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn another_assistant_cannot_consume_a_light_permit_to_act_or_chain_another_turn() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let mut expected = Vec::new();
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (i, kind) in [Kind::Command, Kind::FollowUp].into_iter().enumerate() {
            let id = format!("after-light-{private}-{i}");
            prime(&mut h, &mut events, &format!("parent-{id}")).await?;
            expected.push("/api/services/light/turn_off");
            h.clock.advance(1);
            refused(&mut h, &mut events, &id, "Alexa, prendé la luz", "", kind).await?;
            h.clock.advance(1);
            refused(
                &mut h,
                &mut events,
                &format!("again-{id}"),
                "Prendé la luz",
                "",
                Kind::Command,
            )
            .await?;
            assert_eq!(posts(&ha).await, expected);
        }
    }
    h.stop().await?;
    assert_eq!(posts(&ha).await, expected);
    Ok(())
}

#[tokio::test]
async fn private_state_queries_use_local_evidence_and_light_adjustments_keep_their_followup()
-> Result {
    for private in [true, false] {
        let (mut h, ha, mut events) = setup().await?;
        private_review::private_mode(&mut h, true).await?;
        if !private {
            private_review::private_mode(&mut h, false).await?;
        }
        for (i, (kind, score)) in [
            (Kind::FollowUp, 0.0),
            (Kind::Command, 0.596),
            (Kind::Command, 0.98),
        ]
        .into_iter()
        .enumerate()
        {
            let id = format!("local-{i}");
            prime(&mut h, &mut events, &format!("before-{id}")).await?;
            h.clock.advance(1);
            h.capture_from(
                "escritorio",
                &id,
                "¿Cómo está la luz del escritorio?",
                kind,
                score,
                "",
            )
            .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], true, "{turn}");
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{turn}");
            completed(&mut h, &mut events, &id, "La luz está apagada.").await?;
            h.clock.advance(1);
            refused(
                &mut h,
                &mut events,
                &format!("after-{id}"),
                "Prendé la luz",
                "",
                Kind::Command,
            )
            .await?;
        }
        h.clock.advance(10);
        h.capture_from(
            "escritorio",
            "adjust",
            "Nexa, prendé la luz al 50%",
            Kind::Command,
            0.82,
            "",
        )
        .await?;
        completed(
            &mut h,
            &mut events,
            "adjust",
            "En el escritorio, la luz está al 50 por ciento.",
        )
        .await?;
        h.clock.advance(1);
        h.capture_from(
            "escritorio",
            "adjust-again",
            "Apagá la luz",
            Kind::FollowUp,
            0.0,
            "",
        )
        .await?;
        let turn: Value = serde_json::from_str(
            &event(&mut events, Event::Turn, "adjust-again")
                .await?
                .payload_json,
        )?;
        assert_eq!(turn["reason"], "confirmed_light_followup");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        completed(
            &mut h,
            &mut events,
            "adjust-again",
            "Luz apagada en el escritorio.",
        )
        .await?;
        assert_eq!(
            posts(&ha).await,
            [
                "/api/services/light/turn_off",
                "/api/services/light/turn_off",
                "/api/services/light/turn_off",
                "/api/services/light/turn_on",
                "/api/services/light/turn_off",
            ]
        );
        assert!(h.queries.try_recv().is_err());
        h.stop().await?;
    }
    Ok(())
}
