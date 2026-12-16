//! The held-back trailing-room order is the primary. A room-first shadow can
//! describe the same effect but contradict the recipient or the imperative.
use super::*;

const PRIMARY: &str = "Nexa, poné la luz al 40% en el living";

async fn attempts(private: bool, shadow: &str) -> Result<(Value, Vec<Value>)> {
    dispatch(private, PRIMARY, shadow).await
}

async fn dispatch(private: bool, primary: &str, shadow: &str) -> Result<(Value, Vec<Value>)> {
    // Fresh home per pair. The default is legacy. Turning private review
    // off explicitly would still select a protected, paused review.
    let (mut h, ha, _model) = suggested_living_actions(&[]).await?;
    if private {
        private_review::private_mode(&mut h, true).await?;
    }
    let mut events = room_events(&mut h).await?;
    h.tail.answer(ID, Tail::Quiet).await;
    h.capture_clip(
        primary,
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
        let (turn, posts) = dispatch(private, "Nexa, poné la luz en el living al 40%", "").await?;
        assert_eq!(
            posts.as_slice(),
            std::slice::from_ref(&expected),
            "{private}: {turn}"
        );
        for (case, shadow) in [
            ("no-independent-prefix-check", ""),
            ("identical", PRIMARY),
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

// This matrix deliberately excludes PRIMARY. Both grammars existed before
// the trailing-room rule. Compare attempted services, never inferred state
// changes (the shared living-room fixture always reports an OFF lamp).
async fn ordinary_matrix(
    action: &str,
    imperative: &str,
    indicative: &str,
    information: &str,
    expected: Value,
) -> Result {
    let clean = format!("Nexa, {imperative}");
    let question = format!("¿Nexa {indicative}?");
    let mixed = format!("{question}!");
    let cases: &[(&str, &str, &str, bool)] = &[
        ("plain", &clean, "", true),
        ("exclamation", &format!("{clean}!"), "", true),
        ("identical", &clean, &clean, true),
        ("equivalent", &clean, &format!("Nexa {indicative}."), true),
        ("information", information, "", false),
        ("question", &question, "", false),
        (
            "question_no_open",
            &format!("Nexa {indicative}?"),
            "",
            false,
        ),
        ("question_exclamation", &mixed, "", false),
        (
            "question_exclamation_no_open",
            &format!("Nexa {indicative}?!"),
            "",
            false,
        ),
        (
            "exclamation_question",
            &format!("¡Nexa {indicative}!?"),
            "",
            false,
        ),
        (
            "question_body",
            &format!("Nexa, ¿{indicative}?!"),
            "",
            false,
        ),
        ("shadow_question", &clean, &question, false),
        ("shadow_question_exclamation", &clean, &mixed, false),
        (
            "shadow_recipient",
            &clean,
            &format!("Alexa, {imperative}"),
            false,
        ),
        (
            "shadow_recipient_end",
            &clean,
            &format!("{clean}, Alexa"),
            false,
        ),
    ];
    let mut failures = Vec::new();
    for (private, mode) in [(false, "legacy"), (true, "private")] {
        for &(case, primary, shadow, send) in cases {
            let (turn, posts) = dispatch(private, primary, shadow).await?;
            let ok = if send {
                posts.as_slice() == std::slice::from_ref(&expected)
            } else {
                posts.is_empty()
            };
            eprintln!(
                "ordinary_39 {}",
                json!({"action":action,"mode":mode,"case":case,"expected_send":send,
                    "admitted":turn["admitted"],"path":turn["path"],"reason":turn["reason"],
                    "posts":posts,"ok":ok})
            );
            if !ok {
                failures.push((mode, case, posts));
            }
        }
    }
    assert!(failures.is_empty(), "{action}: {failures:?}");
    Ok(())
}

#[tokio::test]
async fn ordinary_room_first_brightness() -> Result {
    ordinary_matrix(
        "brightness",
        "poné la luz en el living al 40%",
        "pone la luz en el living al 40%",
        "Nexa, ¿qué brillo tiene la luz del living?",
        json!(["/api/services/light/turn_on", {
            "entity_id":"light.grupo_living", "brightness_pct":40
        }]),
    )
    .await
}

#[tokio::test]
async fn ordinary_lamp_off() -> Result {
    ordinary_matrix(
        "off",
        "apagá la luz del living",
        "apaga la luz del living",
        "Nexa, ¿está apagada la luz del living?",
        json!(["/api/services/light/turn_off", {"entity_id":"light.grupo_living"}]),
    )
    .await
}
