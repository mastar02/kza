//! NEG50. One explicit lamp and one local lamp, both permitted in the
//! fixture. Splitting at "y" must not erase evidence that the second
//! switch is quoted or that the speaker is asking about both switches.
//! Count attempts, not confirmed transitions: this HA double has no WS.
use super::*;

const ORDER: &str = "Nexa, apagá la luz del hall y prendé la luz.";
const QUOTED: &str = "Nexa, apagá la luz del hall y ‘prendé la luz’.";
const QUESTION: &str = "Nexa, ¿apaga la luz del hall y prende la luz?";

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

async fn no_dispatch(primary: &str, shadow: &str) -> Result {
    let (turn, sent) = attempt(primary, shadow).await?;
    assert!(sent.is_empty(), "{primary} / {shadow}: {turn} {sent:?}");
    Ok(())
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
        no_dispatch(ORDER, shadow).await?;
    }
    Ok(())
}

#[tokio::test]
async fn agreement_on_a_quoted_second_clause_does_not_make_it_live() -> Result {
    no_dispatch(QUOTED, QUOTED).await
}

#[tokio::test]
async fn a_second_clause_quote_in_the_verifier_alone_can_veto() -> Result {
    no_dispatch(ORDER, QUOTED).await
}

#[tokio::test]
async fn a_compound_question_is_not_two_imperatives() -> Result {
    no_dispatch(QUESTION, QUESTION).await
}

#[tokio::test]
async fn a_question_in_the_verifier_alone_can_veto_both_lamps() -> Result {
    no_dispatch(ORDER, QUESTION).await
}
