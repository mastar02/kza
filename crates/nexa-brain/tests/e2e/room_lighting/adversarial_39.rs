//! The new trailing-room order is the primary. A room-first shadow can
//! describe the same effect but contradict the recipient or the imperative.
use super::*;

const PRIMARY: &str = "Nexa, poné la luz al 40% en el living";

async fn attempts(private: bool, shadow: &str) -> Result<(Value, Vec<Value>)> {
    // Fresh home per pair. The default is legacy. Turning private review
    // off explicitly would still select a protected, paused review.
    let (mut h, ha, _model) = suggested_living_actions(&[]).await?;
    if private {
        private_review::private_mode(&mut h, true).await?;
    }
    let mut events = room_events(&mut h).await?;
    h.tail.answer(ID, Tail::Quiet).await;
    h.capture_clip(
        PRIMARY,
        v1::AudioUtterance {
            room_id: "living".into(),
            parakeet_shadow_text: shadow.into(),
            ..clip(0.95)
        },
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
    if turn["admitted"].as_bool().ok_or("missing admission")? {
        h.playback().await?;
    }
    drop(events);
    h.stop().await?;
    let mut posts = Vec::new();
    for r in ha.received_requests().await.ok_or("missing HA history")? {
        if r.method == "POST" {
            posts.push(json!([r.url.path(), r.body_json::<Value>()?]));
        }
    }
    Ok((turn, posts))
}

#[tokio::test]
async fn a_matching_level_must_not_erase_a_question_or_another_addressee() -> Result {
    let expected = json!(["/api/services/light/turn_on", {
        "entity_id":"light.grupo_living", "brightness_pct":40
    }]);
    let mut failures = Vec::new();
    for private in [false, true] {
        let (turn, posts) = attempts(private, "").await?;
        assert_eq!(
            posts.as_slice(),
            std::slice::from_ref(&expected),
            "{private}: {turn}"
        );
        for (case, shadow) in [
            ("level", "Nexa, poné la luz en el living al 80%"),
            ("room", "Nexa, poné la luz en el escritorio al 40%"),
            ("negative", "Nexa, no pongas la luz en el living al 40%"),
            ("question", "¿Nexa pone la luz en el living al 40%?"),
            (
                "question-exclamation",
                "¿Nexa pone la luz en el living al 40%?!",
            ),
            ("recipient", "Alexa, poné la luz en el living al 40%"),
            (
                "recipient-end",
                "Nexa, poné la luz en el living al 40%, Alexa",
            ),
        ] {
            let (turn, posts) = attempts(private, shadow).await?;
            if !posts.is_empty() {
                failures.push((private, case, turn["reason"].clone(), posts));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}
