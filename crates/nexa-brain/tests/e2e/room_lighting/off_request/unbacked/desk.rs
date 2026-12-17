//! A fragment may only request a fresh command. A fluent provider response
//! cannot substitute for the missing verb, a successful send or a receipt.
use super::*;

const SPLIT: &str = "Nexa, a para el escritorio";
const INFINITIVE: &str = "Nexa, a apagar el escritorio";

// Synthetic command transcripts and rounded wake scores only. Neither a
// detector replay nor an assertion about what a real model would answer.
async fn without_receipt(wire: Wire) -> Result {
    let mut echoed = Vec::new();
    let mut nonlocal = Vec::new();
    for (case, text, score, claim) in [
        (
            "nominal",
            SPLIT,
            0.83,
            "Se completó el apagado del escritorio.",
        ),
        ("sent", INFINITIVE, 0.47, "Mandé la orden."),
        (
            "generic",
            INFINITIVE,
            0.53,
            "La orden se ejecutó correctamente.",
        ),
    ] {
        let (mut h, ha, mut events) = lit_desk().await?;
        script(&ha, wire, claim).await;
        let mut clip = primary(&h, ID, "");
        clip.wake_score = score;
        h.tail.answer(ID, Tail::Quiet).await;
        h.capture_clip(text, clip).await?;
        let row = turn(&mut events, ID).await?;
        assert_eq!(row["admitted"], true, "{case}");
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        for status in ["started", "completed"] {
            let msg = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                status
            );
        }
        assert_eq!(h.tail.requests.lock().await.len(), 1, "{case}");
        let history = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 10,
            })
            .await?
            .into_inner()
            .receipts;
        assert_eq!(history.len(), 1, "{case}");
        assert_eq!(history[0].request_id, "seed");
        assert_eq!(history[0].status, "confirmed");
        drop(events);
        h.stop().await?;
        let posts = sent(&ha).await;
        let model = posts == ["light/turn_on", MODEL];
        assert!(model || posts == ["light/turn_on"], "{case}");
        // Exercise the entire set before reporting the categories. Separate
        // literal repetition of the fictitious claim from any model call.
        if spoken == claim {
            assert!(model);
            assert_eq!(row["path"], "PATH_TYPE_SLOW_LLM");
            echoed.push(case);
        }
        if model || spoken != REPEAT || row["path"] != "PATH_TYPE_FAST_DOMOTICS" {
            nonlocal.push(case);
        }
    }
    assert!(
        echoed.is_empty() && nonlocal.is_empty(),
        "{wire:?}: unsupported={echoed:?}, missing local repeat={nonlocal:?}"
    );
    Ok(())
}

#[tokio::test]
async fn desk_fragments_cannot_echo_success_from_action_null() -> Result {
    without_receipt(Wire::Null).await
}

#[tokio::test]
async fn desk_fragments_cannot_echo_success_from_plain_text() -> Result {
    without_receipt(Wire::Plain).await
}

#[tokio::test]
async fn even_an_explicit_off_proposal_never_supplies_the_missing_command() -> Result {
    for text in [SPLIT, INFINITIVE] {
        let trial = unchanged(text, "", Tail::Quiet, Wire::Proposal, CLAIM, true).await?;
        assert_eq!(trial.row["admitted"], true);
        assert_eq!(trial.tails, 1);
        if trial.model {
            assert!(matches!(
                trial.spoken.as_str(),
                NO_CHANGE | "No puedo ejecutar esa acción por voz."
            ));
        } else {
            assert_eq!(trial.spoken, REPEAT);
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_different_split_verb_still_checks_only_for_a_reply() -> Result {
    // The offered OFF targets the lit light in the very same room. A split
    // verb can trigger a reply-only wait, never an execution permit.
    let trial = unchanged(
        "Nexa, apa ga la luz.",
        "",
        Tail::Quiet,
        Wire::Proposal,
        CLAIM,
        true,
    )
    .await?;
    assert_eq!(trial.row["admitted"], true);
    assert_eq!(trial.row["path"], "PATH_TYPE_SLOW_LLM");
    assert_eq!(trial.tails, 1);
    assert!(trial.model);
    assert!(matches!(
        trial.spoken.as_str(),
        NO_CHANGE | "No puedo ejecutar esa acción por voz."
    ));
    Ok(())
}

#[tokio::test]
async fn a_continued_or_unknown_desk_fragment_stays_silent() -> Result {
    for (text, tail, reason) in [
        (SPLIT, Tail::Unspecified, "speech_tail_unavailable"),
        (INFINITIVE, Tail::Continued, "speech_continued"),
    ] {
        let trial = unchanged(text, "", tail, Wire::Null, CLAIM, false).await?;
        assert_eq!(trial.row["admitted"], false);
        assert_eq!(trial.row["reason"], reason);
        assert_eq!(trial.tails, 1);
        assert!(!trial.model);
    }
    Ok(())
}

#[tokio::test]
async fn definitions_billing_and_light_status_are_not_desk_fragments() -> Result {
    for (text, answer, model) in [
        (
            "Nexa, ¿qué es un escritorio?",
            "Es una mesa de trabajo.",
            true,
        ),
        (
            "Nexa, ¿qué significa pagar la factura de luz?",
            "Es abonar el consumo de electricidad.",
            true,
        ),
        (
            "Nexa, ¿cuánto tengo que pagar de luz?",
            "Esa consulta no está disponible.",
            false,
        ),
        (
            "Nexa, ¿cómo está la luz del escritorio?",
            "La luz está encendida.",
            false,
        ),
    ] {
        // A local response must not rely on either our expected answer or
        // a quiet tail being offered by a mock.
        let trial = unchanged(
            text,
            "",
            Tail::Unspecified,
            Wire::Null,
            if model { answer } else { CLAIM },
            true,
        )
        .await?;
        assert_eq!(trial.row["admitted"], true);
        assert_eq!(trial.model, model);
        assert_eq!(trial.tails, 0);
        assert_eq!(trial.spoken, answer);
    }
    Ok(())
}

async fn after_clock(text: &str, reply: &str) -> Result<(Value, Option<String>, Vec<String>)> {
    let (mut h, ha, mut events) = lit_desk().await?;
    script(&ha, Wire::Null, reply).await;
    h.capture_clip("Nexa, ¿qué hora es?", primary(&h, "clock", ""))
        .await?;
    let first = turn(&mut events, "clock").await?;
    assert_eq!(first["admitted"], true);
    assert_eq!(first["path"], "PATH_TYPE_FAST_TIME");
    receive(&mut h.spoken).await?;
    h.playback().await?;
    for status in ["started", "completed"] {
        let msg = event(&mut events, Event::Tts, "clock").await?;
        assert_eq!(
            serde_json::from_str::<Value>(&msg.payload_json)?["status"],
            status
        );
    }
    // Same epoch, live parent, no new acoustic wake. Expiration before
    // transcription would not produce a Turn and cannot pass this test.
    assert!(h.config.core.household.voice_choice_window_s > 3);
    h.clock.advance(3);
    h.capture_clip(
        text,
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: "escritorio".into(),
            kind: Kind::FollowUp.into(),
            follow_up_of: "clock".into(),
            capture_epoch: 7,
            ..Default::default()
        },
    )
    .await?;
    let row = turn(&mut events, ID).await?;
    assert_eq!(row["kind"], Kind::FollowUp.as_str_name());
    let response = if row["admitted"] == true {
        let speech = receive(&mut h.spoken).await?;
        h.playback().await?;
        Some(speech)
    } else {
        None
    };
    assert!(h.tail.requests.lock().await.is_empty());
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let posts = sent(&ha).await;
    assert!(spoken.try_recv().is_err());
    Ok((row, response, posts))
}

#[tokio::test]
async fn a_clock_window_cannot_turn_an_unresolved_room_into_a_model_reply() -> Result {
    const FALSE_REPLY: &str = "La orden se ejecutó correctamente.";
    for text in [
        SPLIT,
        INFINITIVE,
        "Nexa, a para la cocina.",
        "Nexa, a apagar el living.",
        "Nexa, a apagar el hall.",
    ] {
        let (row, response, posts) = after_clock(text, FALSE_REPLY).await?;
        assert_eq!(
            row["admitted"],
            false,
            "model={} unsupported={}",
            posts == ["light/turn_on", MODEL],
            response.as_deref() == Some(FALSE_REPLY)
        );
        assert_eq!(row["reason"], "unverified_light_followup");
        assert!(row["transcript"].is_null() && row["normalized"].is_null());
        assert!(response.is_none());
        assert_eq!(posts, ["light/turn_on"]);
    }
    Ok(())
}

#[tokio::test]
async fn a_clock_window_still_allows_chat_and_never_overrides_a_prohibition() -> Result {
    const ANSWER: &str = "Es una mesa de trabajo.";
    for prefix in ["Nexa, ", ""] {
        let (chat, response, posts) =
            after_clock(&format!("{prefix}¿qué es un escritorio?"), ANSWER).await?;
        assert_eq!(chat["admitted"], true);
        assert_eq!(chat["path"], "PATH_TYPE_SLOW_LLM");
        assert_eq!(response.as_deref(), Some(ANSWER));
        assert_eq!(posts, ["light/turn_on", MODEL]);
        let (denied, response, posts) =
            after_clock(&format!("{prefix}no apagues el escritorio."), CLAIM).await?;
        assert_eq!(denied["admitted"], false);
        assert_eq!(denied["reason"], "non_immediate:negation");
        assert!(response.is_none());
        assert_eq!(posts, ["light/turn_on"]);
    }
    Ok(())
}

#[tokio::test]
async fn bare_room_fragments_cannot_request_a_direct_clarification() -> Result {
    for text in ["a apagar el escritorio", "a para el escritorio."] {
        let trial = unchanged(text, "", Tail::Quiet, Wire::Proposal, CLAIM, false).await?;
        assert_eq!(trial.row["admitted"], false);
        assert_eq!(trial.row["reason"], "unverified_wake");
        assert!(!trial.model);
        assert_eq!(trial.tails, 0);
    }
    Ok(())
}

#[tokio::test]
async fn an_explicit_prohibition_keeps_its_own_notice_and_no_action() -> Result {
    for room in ["el escritorio", "la cocina", "el hall", "el living"] {
        let text = format!("Nexa, no apagues {room}.");
        let trial = unchanged(&text, "", Tail::Unspecified, Wire::Proposal, CLAIM, true).await?;
        assert_eq!(trial.row["admitted"], false);
        assert_eq!(trial.row["reason"], "non_immediate:negation");
        assert_eq!(trial.spoken, NO_CHANGE);
        assert_eq!(trial.tails, 0);
        assert!(!trial.model);
    }
    Ok(())
}

#[tokio::test]
async fn an_unresolved_room_on_the_second_reading_never_confirms_an_off() -> Result {
    for shadow in [SPLIT, INFINITIVE] {
        let trial = unchanged(
            "Nexa, apagá el escritorio.",
            shadow,
            Tail::Quiet,
            Wire::Null,
            CLAIM,
            false,
        )
        .await?;
        assert_eq!(trial.row["admitted"], false);
        assert!(!trial.model);
        assert_eq!(trial.tails, 0);
    }
    Ok(())
}

#[tokio::test]
async fn a_clock_window_cannot_validate_a_bare_room_fragment() -> Result {
    const FALSE_REPLY: &str = "La orden se ejecutó correctamente.";
    let (mut admitted, mut modeled, mut voiced, mut unsupported) = (0, 0, 0, 0);
    for room in ["el escritorio", "el living", "la cocina", "el hall"] {
        for prefix in ["a apagar", "a para"] {
            let text = format!("{prefix} {room}");
            let (row, response, posts) = after_clock(&text, FALSE_REPLY).await?;
            // The seed lights the desk. Count every follow-up before reporting failures.
            assert!(posts == ["light/turn_on"] || posts == ["light/turn_on", MODEL]);
            if row["admitted"] == false {
                assert_eq!(row["reason"], "unverified_light_followup");
                assert!(row["transcript"].is_null() && row["normalized"].is_null());
            } else {
                assert_eq!(row["admitted"], true);
                admitted += 1;
            }
            modeled += i32::from(posts.len() == 2);
            voiced += i32::from(response.is_some());
            unsupported += i32::from(response.as_deref() == Some(FALSE_REPLY));
        }
    }
    assert_eq!(
        (admitted, modeled, voiced, unsupported),
        (0, 0, 0, 0),
        "admitted, modeled, voiced, unsupported"
    );
    Ok(())
}
