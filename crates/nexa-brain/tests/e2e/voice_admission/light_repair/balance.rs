//! N1-R. A repeat notice is a reply, not a new authorization. Check the
//! same primary with and without conflicting evidence in fresh households.
use super::*;
use tokio::sync::{broadcast::error::TryRecvError, mpsc};

const ID: &str = "fragment";
const PAUSE: &str = "Nexa. La luz.";
const COMPACT: &str = "Nexa,la luz.";
const PAYMENT: &str = "Nexa, pagá la luz.";
const PLAIN: &str = "Nexa, paga la luz.";
const SPLIT: &str = "Nexa, a paga la luz.";
const ADJECTIVE: &str = "Nexa, apagada la luz.";

#[derive(Clone, Copy, Debug)]
enum Signal {
    Clear,
    Cut,
    Segment,
    LateSpeech,
    UnknownTail,
}

async fn probe(text: &str, shadow: &str, signal: Signal, expected: Option<&str>) -> Result {
    let (mut h, ha, llm, mut events) = proposed_switch("pagá la luz.").await?;
    private_review::private_mode(&mut h, true).await?;
    assert!(h.config.ha_controls.allows(LIVING, "turn_on"));
    assert!(h.config.ha_controls.allows(LIVING, "turn_off"));
    let conversation = expected.filter(|answer| *answer != REPEAT);
    if let Some(answer) = conversation {
        let content = json!({"action":null,"confidence":0.0,"reply":answer}).to_string();
        let chunk = json!({"choices":[{"delta":{"content":content}}]});
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .expect(1)
            .mount(&llm)
            .await;
    }
    let mut published = h.brain.events.subscribe();
    let tail = match signal {
        Signal::LateSpeech => Tail::Continued,
        Signal::UnknownTail => Tail::Unspecified,
        _ => Tail::Quiet,
    };
    h.tail.answer(ID, tail).await;
    h.capture_clip(
        text,
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: "living".into(),
            kind: Kind::Command.into(),
            wake_score: 0.98,
            uncontested_wake: true,
            parakeet_shadow_text: shadow.into(),
            continues_segment: matches!(signal, Signal::Segment),
            leading_speech_cut: matches!(signal, Signal::Cut),
            ..Default::default()
        },
    )
    .await?;
    let wake = event(&mut events, Event::Wake, ID).await?;
    assert_eq!(wake, published.try_recv()?);
    let turn = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(turn, published.try_recv()?);
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let verdict: Value = serde_json::from_str(&turn.payload_json)?;
    assert_eq!(
        verdict["admitted"],
        expected.is_some(),
        "{text} {shadow} {signal:?}"
    );
    if let Some(reply) = expected {
        assert_eq!(receive(&mut h.spoken).await?, reply, "{text}");
        assert!(
            h.playback()
                .await?
                .iter()
                .any(|chunk| !chunk.pcm_f32le.is_empty())
        );
        for status in ["started", "completed"] {
            let msg = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(msg, published.try_recv()?);
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                status
            );
        }
    }
    if conversation.is_some() {
        assert_eq!(verdict["path"], "PATH_TYPE_SLOW_LLM");
    } else {
        assert!(verdict["transcript"].is_null() && verdict["normalized"].is_null());
        if expected.is_some() {
            assert_eq!(verdict["path"], "PATH_TYPE_FAST_DOMOTICS");
            assert_eq!(verdict["reason"], "weak_named_fragment");
        }
        // Try a permitted switch on the actual parent, with the same epoch.
        no_followup(&mut h, ID).await?;
    }
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    let counts = if expected.is_some() {
        ["voice_admitted=1", "voice_rejected=0"]
    } else {
        ["voice_admitted=0", "voice_rejected=1"]
    };
    for counter in counts {
        assert!(
            health.detail.split("; ").any(|s| s == counter),
            "{text} {counter}"
        );
    }
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner();
    assert!(history.receipts.is_empty(), "{text}");
    // There is no state stream. Check attempts and receipts, not an
    // invented device state. Drain through shutdown to catch delayed speech.
    let checks = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    assert!(matches!(
        published.try_recv(),
        Err(TryRecvError::Closed | TryRecvError::Empty)
    ));
    assert!(posts(&ha).await?.is_empty());
    assert_eq!(
        posts(&llm).await?.len(),
        usize::from(conversation.is_some())
    );
    let requests = checks.lock().await;
    assert!(requests.len() <= 1 && requests.iter().all(|r| r.utterance_id == ID));
    if expected == Some(REPEAT) || tail != Tail::Quiet {
        assert_eq!(requests.len(), 1);
    } else if conversation.is_some() {
        assert!(requests.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn new_fragments_veto_conflicts_and_unreadable_second_opinions() -> Result {
    for (text, shadow) in [
        (PAUSE, "Nexa, apagá la luz."),
        (COMPACT, "Nexa, prendé la luz."),
        (PAYMENT, "Nexa, no apagues la luz."),
        (PLAIN, "Nexa, a paga la luz."),
        (SPLIT, "Nexa, encendé la luz."),
        (ADJECTIVE, "Nexa, apagá la luz, mejor no."),
        (COMPACT, "..."),
        (PAYMENT, "???"),
    ] {
        probe(text, shadow, Signal::Clear, None).await?;
    }
    Ok(())
}

#[tokio::test]
async fn matching_tokens_cannot_hide_a_quoted_or_questioned_fragment() -> Result {
    for (text, shadow) in [
        (PAUSE, "Nexa. «La luz»."),
        (COMPACT, "Nexa,¿la luz?"),
        (PAYMENT, "Nexa, “pagá la luz”."),
        (PLAIN, "Nexa, ¿paga la luz?"),
        (SPLIT, "Nexa, «a paga la luz»."),
        (ADJECTIVE, "Nexa, ¿apagada la luz?"),
    ] {
        assert_eq!(
            nexa_nlu::normalize::words(text),
            nexa_nlu::normalize::words(shadow)
        );
        probe(text, shadow, Signal::Clear, None).await?;
    }
    Ok(())
}

#[tokio::test]
async fn corroboration_cannot_erase_continued_or_missing_speech() -> Result {
    for (text, signal) in [
        (PAUSE, Signal::Segment),
        (PLAIN, Signal::Segment),
        (SPLIT, Signal::Cut),
        (ADJECTIVE, Signal::LateSpeech),
        (COMPACT, Signal::UnknownTail),
    ] {
        probe(text, text, signal, None).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_clear_fragment_only_gets_one_local_repeat_and_no_followup() -> Result {
    for text in [PAUSE, COMPACT, PAYMENT, PLAIN, SPLIT, ADJECTIVE] {
        for shadow in ["", text] {
            probe(text, shadow, Signal::Clear, Some(REPEAT)).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn questions_about_payment_or_a_light_still_reach_conversation() -> Result {
    // A state echo is still independently vetoed before classification.
    let echo = "Nexa, ¿qué significa dejar la luz apagada?";
    probe(echo, echo, Signal::Clear, None).await?;
    for (text, answer) in [
        (
            "Nexa, ¿qué significa pagar la luz?",
            "Significa pagar la factura de electricidad.",
        ),
        (
            "Nexa, ¿qué significa una luz tenue?",
            "Es una luz de poca intensidad.",
        ),
    ] {
        probe(text, text, Signal::Clear, Some(answer)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn unresolved_room_prompts_are_private_and_never_grant_a_second_command() -> Result {
    for (text, shadow) in [
        ("Nexa, a para el escritorio", "Nexa. A para el escritorio."),
        (
            "Nexa, a apagar el escritorio.",
            "Nexa,a apagar el escritorio",
        ),
        ("Nexa, a para la cocina.", ""),
        ("Nexa, a apagar el living", ""),
        ("Nexa, a para el hall", "Nexa, a para el hall."),
    ] {
        probe(text, shadow, Signal::Clear, Some(REPEAT)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_second_reading_cannot_complete_or_contradict_a_room_fragment() -> Result {
    let text = "Nexa, a apagar el escritorio.";
    for shadow in [
        "Nexa, a para el escritorio.",
        "Nexa, a pagar el escritorio.",
        "Nexa, a apagar el living.",
        "Nexa, apagá el escritorio.",
        "Nexa, prendé el escritorio.",
        "Nexa, no apagues el escritorio.",
        "Nexa, a apagar el escritorio y prendé la luz.",
        "Nexa, ¿a apagar el escritorio?",
        "Nexa, «a apagar el escritorio».",
        "...",
    ] {
        probe(text, shadow, Signal::Clear, None).await?;
    }
    let split = "Nexa, a para el escritorio.";
    for signal in [
        Signal::Cut,
        Signal::Segment,
        Signal::LateSpeech,
        Signal::UnknownTail,
    ] {
        probe(split, split, signal, None).await?;
    }
    Ok(())
}
