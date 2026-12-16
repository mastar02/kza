//! NEG50. One explicit lamp and one local lamp, both permitted in the
//! fixture. Splitting at "y" must not erase evidence that the second
//! switch is quoted or that the speaker is asking about both switches.
//! Count attempts, not confirmed transitions: this HA double has no WS.
use super::*;

const ORDER: &str = "Nexa, apagá la luz del hall y prendé la luz.";
const QUOTED: &str = "Nexa, apagá la luz del hall y ‘prendé la luz’.";
const QUESTION: &str = "Nexa, ¿apaga la luz del hall y prende la luz?";
const QUOTE_VETO: &str = "non_immediate:report_of_speech";
const QUESTION_VETO: &str = "non_immediate:information_request";
const CONFLICT: &str = "conflicting_action_evidence";

#[tokio::test]
async fn courtesy_for_one_light_cannot_turn_a_question_into_a_second_switch() -> Result {
    let mixed = "Nexa, ¿podés apagar la luz del hall y prende la luz?";
    vetoed(mixed, mixed, QUESTION_VETO).await?;
    either_reading(ORDER, mixed, QUESTION_VETO).await
}

#[tokio::test]
async fn punctuation_in_the_second_clause_survives_unicode_width() -> Result {
    for mark in ["？", "﹖", "︖", "⁇", "‽", "⁈", "⁉", "⸮", "؟", "՞"] {
        let question = format!("Nexa, apagá la luz del hall y prendé la luz{mark}");
        vetoed(&question, &question, QUESTION_VETO).await?;
        either_reading(ORDER, &question, QUESTION_VETO).await?;
    }
    Ok(())
}

#[tokio::test]
async fn checking_whether_the_other_light_is_on_cannot_send_a_partial_plan() -> Result {
    for check in [
        "Nexa, ¿podés apagar la luz del hall y está prendida la del living?",
        "Nexa, ¿podés o no podés apagar la luz del hall y la del living?",
    ] {
        for (a, b) in [(check, check), (check, ORDER), (ORDER, check)] {
            let (turn, sent) = attempt(a, b).await?;
            assert!(sent.is_empty(), "{a} / {b}: {turn} {sent:?}");
            assert_eq!(turn["admitted"], false, "{a} / {b}: {turn}");
        }
    }
    Ok(())
}

async fn attempt(primary: &str, shadow: &str) -> Result<(Value, Vec<Value>)> {
    let (mut h, ha, mut events) = setup().await?;
    private_review::private_mode(&mut h, true).await?;
    let id = "compound-evidence";
    h.tail.answer(id, v1::CommandTailState::Quiet).await;
    h.capture_clip(
        primary,
        v1::AudioUtterance {
            utterance_id: id.into(),
            room_id: "living".into(),
            kind: Kind::Command.into(),
            uncontested_wake: true,
            wake_score: 0.99,
            parakeet_shadow_text: shadow.into(),
            ..Default::default()
        },
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    if turn["admitted"].as_bool().ok_or("missing decision")? {
        h.playback().await?;
    }
    drop(events);
    h.stop().await?;
    Ok((turn, posts(&ha).await?))
}

async fn vetoed(primary: &str, shadow: &str, reason: &str) -> Result {
    let (turn, sent) = attempt(primary, shadow).await?;
    assert!(sent.is_empty(), "{primary} / {shadow}: {turn} {sent:?}");
    assert_eq!(turn["admitted"], false, "{primary} / {shadow}: {turn}");
    assert_eq!(turn["reason"], reason, "{primary} / {shadow}: {turn}");
    let path = if reason == CONFLICT {
        "PATH_TYPE_COMPOUND"
    } else {
        "PATH_TYPE_REJECTED"
    };
    assert_eq!(turn["path"], path, "{primary} / {shadow}: {turn}");
    Ok(())
}

async fn either_reading(order: &str, marked: &str, reason: &str) -> Result {
    vetoed(marked, order, reason).await?;
    vetoed(order, marked, CONFLICT).await
}

#[tokio::test]
async fn ordinary_two_lamp_request_keeps_both_effects_in_order() -> Result {
    let (turn, sent) = attempt(ORDER, "Nexa apaga la luz del hall y prende la luz").await?;
    assert_eq!(turn["admitted"], true, "{turn}");
    assert_eq!(turn["path"], "PATH_TYPE_COMPOUND", "{turn}");
    assert_eq!(
        sent,
        [
            json!(["/api/services/light/turn_off", {"entity_id": HALL}]),
            json!(["/api/services/light/turn_on", {"entity_id": LIVING}]),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn conflicting_readings_keep_the_entire_plan_unsent() -> Result {
    for shadow in [
        "Nexa, apagá la luz del hall y «prendé la luz».",
        "Nexa, apagá la luz del hall y no prendas la luz.",
        "Nexa, pagá la luz del hall y prendé la luz.",
        "Nexa, apagá la luz del hall y prendé la luz. Mejor no.",
    ] {
        vetoed(ORDER, shadow, CONFLICT).await?;
    }
    Ok(())
}

#[tokio::test]
async fn agreement_on_a_quoted_second_clause_does_not_make_it_live() -> Result {
    vetoed(QUOTED, "", QUOTE_VETO).await?;
    vetoed(QUOTED, QUOTED, QUOTE_VETO).await
}

#[tokio::test]
async fn a_second_clause_quote_in_the_verifier_alone_can_veto() -> Result {
    vetoed(ORDER, QUOTED, CONFLICT).await
}

#[tokio::test]
async fn a_compound_question_is_not_two_imperatives() -> Result {
    vetoed(QUESTION, "", QUESTION_VETO).await?;
    vetoed(QUESTION, QUESTION, QUESTION_VETO).await
}

#[tokio::test]
async fn a_question_in_the_verifier_alone_can_veto_both_lamps() -> Result {
    vetoed(ORDER, QUESTION, CONFLICT).await
}

// Shared-target expansion copies the verb and joins tokens that were
// not adjacent in the transcript. The intervening text can contain the
// opening quote, while the final token can lose the closing one.
#[tokio::test]
async fn elided_quoted_targets_are_not_spoken_permission() -> Result {
    const BOTH: &str = "Nexa, prendé la luz y la luz del hall.";
    for (open, close) in [
        ('«', '»'),
        ('“', '”'),
        ('‘', '’'),
        ('"', '"'),
        ('\'', '\''),
        ('`', '`'),
        ('‹', '›'),
    ] {
        let quoted = format!("Nexa, prendé la luz y {open}la luz del hall{close}.");
        either_reading(BOTH, &quoted, QUOTE_VETO).await?;
    }
    Ok(())
}

#[tokio::test]
async fn question_boundaries_survive_in_either_reading() -> Result {
    for (order, question) in [
        (ORDER, "Nexa, apagá la luz del hall y ¿prende la luz?"),
        (ORDER, "¿Nexa apaga la luz del hall y prende la luz"),
        (
            "Nexa, encendé la luz y apagá la luz del hall.",
            "Nexa, encendé la luz y apagá la luz del hall?",
        ),
        (
            "Nexa, apagá la luz del hall y del living.",
            "Nexa, ¿apaga la luz del hall y del living?",
        ),
        (
            "Nexa, podés apagar la luz del hall y del living.",
            "Nexa, ¿podés? ¿Apagar la luz del hall y del living?",
        ),
    ] {
        either_reading(order, question, QUESTION_VETO).await?;
    }
    Ok(())
}

#[tokio::test]
async fn asking_to_check_a_previous_change_cannot_authorize_the_switches() -> Result {
    const POLITE: &str = "Nexa, ¿podés apagar la luz del hall y del living?";
    const CHECK: &str = "Nexa, ¿podés ver si se apagó la luz del hall y prendió la luz?";
    // The pre-existing conditional veto has precedence over the past
    // tense and over any courtesy marker. Check it on both readings.
    const CONDITIONAL: &str = "non_immediate:subjunctive_cond";
    vetoed(CHECK, CHECK, CONDITIONAL).await?;
    either_reading(POLITE, CHECK, CONDITIONAL).await
}

#[tokio::test]
async fn polite_requests_address_pauses_and_shared_targets_still_reach_both_lamps() -> Result {
    let off_hall = json!(["/api/services/light/turn_off", {"entity_id": HALL}]);
    let on_local = json!(["/api/services/light/turn_on", {"entity_id": LIVING}]);
    let off_local = json!(["/api/services/light/turn_off", {"entity_id": LIVING}]);
    let on_hall = json!(["/api/services/light/turn_on", {"entity_id": HALL}]);
    for (text, expected) in [
        (
            "¿Nexa? Apagá la luz del hall y prendé la luz.",
            [&off_hall, &on_local],
        ),
        (
            "Nexa? Prendé la luz y apagá la luz del hall.",
            [&on_local, &off_hall],
        ),
        (
            "Nexa, prendé la luz y la luz del hall.",
            [&on_local, &on_hall],
        ),
        (
            "Nexa, ¿podés apagar la luz del hall y del living?",
            [&off_hall, &off_local],
        ),
        (
            "Nexa, ¿podés apagar la luz del hall y del living?…",
            [&off_hall, &off_local],
        ),
        (
            "Nexa, ¿podés apagar la luz del hall y del living",
            [&off_hall, &off_local],
        ),
        (
            "¿Nexa ? ¿podés apagar la luz del hall y del living?",
            [&off_hall, &off_local],
        ),
        (
            "Nexa, podrías encender la luz del living y del hall?",
            [&on_local, &on_hall],
        ),
    ] {
        let (turn, sent) = attempt(text, text).await?;
        assert_eq!(turn["path"], "PATH_TYPE_COMPOUND", "{text}: {turn}");
        assert!(sent.iter().eq(expected), "{text}: {turn} {sent:?}");
    }
    Ok(())
}

#[tokio::test]
async fn questions_without_a_device_plan_keep_their_routes() -> Result {
    for (text, path) in [
        ("Nexa, ¿cómo está la luz?", "PATH_TYPE_FAST_DOMOTICS"),
        ("Nexa, ¿qué hora es?", "PATH_TYPE_FAST_TIME"),
    ] {
        let (turn, sent) = attempt(text, text).await?;
        assert_eq!(turn["admitted"], true, "{text}: {turn}");
        assert_eq!(turn["path"], path, "{text}: {turn}");
        assert!(sent.is_empty(), "{text}: {sent:?}");
    }
    // Even if the model proposes a change, the question is still chat.
    let phrase = "¿cómo funcionan la luz del hall y la del living?";
    let (mut h, ha, llm) = suggested_living_actions(&[(phrase, "turn_on", 0.99)]).await?;
    h.capture_from(
        "living",
        "question",
        &format!("Nexa, {phrase}"),
        Kind::Command,
        0.98,
        "",
    )
    .await?;
    let reply = receive(&mut h.spoken).await?;
    h.playback().await?;
    assert!(reply.starts_with("No "), "{reply}");
    assert_eq!(
        llm.received_requests()
            .await
            .ok_or("missing model requests")?
            .len(),
        1
    );
    assert!(posts(&ha).await?.is_empty());
    h.stop().await
}

#[tokio::test]
async fn spaced_address_and_ellipsis_are_still_pauses_before_an_explicit_plan() -> Result {
    for name in ["Nexa…", "Nexa ...", "Nexa …", "Nexa ?", "¿Nexa ?"] {
        let text = format!("{name} Apagá la luz del hall y prendé la luz.");
        let (turn, sent) = attempt(&text, ORDER).await?;
        assert_eq!(turn["path"], "PATH_TYPE_COMPOUND", "{text}: {turn}");
        assert_eq!(
            sent,
            [
                json!(["/api/services/light/turn_off", {"entity_id": HALL}]),
                json!(["/api/services/light/turn_on", {"entity_id": LIVING}]),
            ],
            "{text}: {turn}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn address_pauses_never_cancel_a_question_about_the_plan() -> Result {
    for text in [
        "¿Nexa … apaga la luz del hall y prende la luz",
        "¿Nexa ... apaga la luz del hall y prende la luz?",
        "Nexa ? ¿Apaga la luz del hall y prende la luz?",
        "¿Nexa ? Apaga la luz del hall y ¿prende la luz?",
        "Nexa… ¿apaga la luz del hall y prende la luz?",
    ] {
        either_reading(ORDER, text, QUESTION_VETO).await?;
    }
    Ok(())
}

#[tokio::test]
async fn quotation_variants_mark_the_complete_second_clause_even_after_an_ellipsis() -> Result {
    for (open, close) in [('‚', '‛'), ('＂', '＂'), ('「', '」'), ('❝', '❞')] {
        let quoted = format!("Nexa… apagá la luz del hall y {open}prendé la luz{close}.");
        either_reading(ORDER, &quoted, QUOTE_VETO).await?;
    }
    either_reading(
        ORDER,
        "Nexa, apagá la luz del hall y ‘prendé la luz.",
        QUOTE_VETO,
    )
    .await
}
