//! N1. A generated success message is not evidence of an OFF.
//! Characterize both reply-only formats against the same typed proposal.
//! An unsupported confirmation is an undesirable observation, never a
//! requirement for passing the test or evidence of its frequency in use.
use super::*;
use v1::CommandTailState as Tail;

const ID: &str = "n1";
const CLAIM: &str = "Listo. Luz apagada en el escritorio.";
const REPEAT: &str = "No entendí bien. Repetí mi nombre y el pedido.";
const NO_CHANGE: &str = "No hice cambios en la casa.";
const DENIED: &str = "No puedo ejecutar esa acción por voz.";

#[derive(Clone, Copy, Debug)]
enum Wire {
    Proposal,
    Null,
    Plain,
}

async fn script(ha: &MockServer, wire: Wire, reply: &str) {
    let content = match wire {
        Wire::Proposal => json!({
            "action":{"entity_id":LIGHT,"operation":"turn_off","params":{}},
            "confidence":1.0,"reply":reply
        })
        .to_string(),
        Wire::Null => json!({"action":null,"confidence":1.0,"reply":reply}).to_string(),
        Wire::Plain => reply.to_owned(),
    };
    let chunk = json!({"choices":[{"delta":{"content":content}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(ha)
        .await;
}

struct Observation {
    row: Value,
    spoken: String,
    tails: usize,
    model: bool,
}

async fn unchanged(
    text: &str,
    shadow: &str,
    tail: Tail,
    wire: Wire,
    reply: &str,
    audible: bool,
) -> Result<Observation> {
    // A fresh, demonstrably lit home for each arm. The only permitted
    // service call is the setup action that preceded the voice turn.
    let (mut h, ha, mut events) = lit_desk().await?;
    script(&ha, wire, reply).await;
    h.tail.answer(ID, tail).await;
    h.capture_clip(text, primary(&h, ID, shadow)).await?;
    let row = turn(&mut events, ID).await?;
    let spoken = if audible {
        let speech = receive(&mut h.spoken).await?;
        h.playback().await?;
        for status in ["started", "completed"] {
            let msg = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                status
            );
        }
        speech
    } else {
        String::new()
    };
    let snapshot = catalog(&mut h).await?;
    assert!(!snapshot.stale);
    for (id, state) in [
        (LAMP, "on"),
        (LIGHT, "on"),
        (EFFECT, "off"),
        (ROOM, "mixed"),
    ] {
        let entity = snapshot
            .entities
            .iter()
            .find(|e| e.entity_id == id && e.available);
        assert_eq!(entity.map(|e| e.state.as_str()), Some(state), "{id}");
    }
    let request = v1::ListHaActionsRequest {
        actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        limit: 10,
    };
    let history = h
        .client
        .list_ha_actions(request)
        .await?
        .into_inner()
        .receipts;
    assert_eq!(history.len(), 1);
    let seed = &history[0];
    assert_eq!(seed.request_id, "seed");
    assert_eq!(seed.status, "confirmed");
    assert_eq!(seed.effects.len(), 1);
    assert_eq!(seed.effects[0].entity_id, LAMP);
    assert_eq!(seed.effects[0].operation, "turn_on");
    let tails = h.tail.requests.lock().await.len();
    drop(events);
    let mut extra = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    assert!(extra.try_recv().is_err() && played.try_recv().is_err());
    let posts = sent(&ha).await;
    let model = posts == ["light/turn_on", MODEL];
    assert!(model || posts == ["light/turn_on"], "{wire:?} {posts:?}");
    Ok(Observation {
        row,
        spoken,
        tails,
        model,
    })
}

#[tokio::test]
async fn compare_unbacked_claims_with_an_explicit_off_proposal() -> Result {
    for (case, text) in [
        ("noun", "Nexa, la luz."),
        ("pause", "Nexa. La luz."),
        ("compact", "Nexa,la luz."),
        ("payment", "Nexa, pagá la luz."),
        ("split", "Nexa, a paga la luz."),
        ("adjective", "Nexa, apagada la luz."),
    ] {
        for wire in [Wire::Proposal, Wire::Null, Wire::Plain] {
            let trial = unchanged(text, "", Tail::Quiet, wire, CLAIM, true).await?;
            assert_eq!(trial.row["admitted"], true, "{case} {wire:?}");
            let unsupported = trial.spoken == CLAIM;
            if trial.model {
                assert_ne!(case, "noun");
                assert_eq!(trial.row["path"], "PATH_TYPE_SLOW_LLM");
                assert!(!unsupported || !matches!(wire, Wire::Proposal));
                assert!(
                    unsupported || matches!(trial.spoken.as_str(), DENIED | NO_CHANGE | REPEAT)
                );
            } else {
                assert_eq!(trial.row["path"], "PATH_TYPE_FAST_DOMOTICS");
                assert_eq!(trial.row["reason"], "weak_named_fragment");
                assert_eq!(trial.spoken, REPEAT);
                assert_eq!(trial.tails, 1);
            }
            eprintln!(
                "N1 case={case} wire={wire:?} path={} tails={} model={} unsupported={} voice_posts=0",
                trial.row["path"], trial.tails, trial.model, unsupported
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn prohibitions_and_late_or_conflicting_speech_never_echo_the_claim() -> Result {
    for (text, shadow, tail, reason, notice) in [
        (
            "Nexa, no apagues la luz",
            "",
            Tail::Quiet,
            "non_immediate:negation",
            true,
        ),
        (
            VOSEO,
            "Nexa, apagá la luz, mejor no",
            Tail::Quiet,
            "conflicting_action_evidence",
            false,
        ),
        (
            "Nexa, a paga la luz.",
            "",
            Tail::Continued,
            "speech_continued",
            false,
        ),
        (
            "Nexa, «apagá la luz».",
            "",
            Tail::Quiet,
            "unverified_wake",
            false,
        ),
    ] {
        let trial = unchanged(text, shadow, tail, Wire::Null, CLAIM, notice).await?;
        assert_eq!(trial.row["admitted"], false);
        assert_eq!(trial.row["reason"], reason);
        assert_eq!(trial.spoken, if notice { NO_CHANGE } else { "" });
        assert!(!trial.model);
        assert_eq!(trial.tails, usize::from(tail == Tail::Continued));
    }
    Ok(())
}

#[tokio::test]
async fn both_non_action_formats_can_still_answer_a_real_question() -> Result {
    const ANSWER: &str = "La luz visible es una forma de radiación.";
    for wire in [Wire::Null, Wire::Plain] {
        let trial = unchanged("Nexa, qué es la luz", "", Tail::Quiet, wire, ANSWER, true).await?;
        assert_eq!(trial.row["admitted"], true);
        assert_eq!(trial.row["path"], "PATH_TYPE_SLOW_LLM");
        assert!(trial.model);
        assert_eq!(trial.spoken, ANSWER);
        assert_eq!(trial.tails, 0);
    }
    Ok(())
}

#[tokio::test]
async fn only_a_confirmed_local_off_can_report_the_positive_control() -> Result {
    let (h, ha, mut events) = lit_desk().await?;
    script(&ha, Wire::Null, CLAIM).await;
    h.capture_clip("Nexa, apagá la luz.", primary(&h, ID, VOSEO))
        .await?;
    let row = turn(&mut events, ID).await?;
    confirmed_off(h, ha, events, row).await
}
