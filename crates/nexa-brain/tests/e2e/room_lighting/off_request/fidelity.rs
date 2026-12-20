//! FT56-D. Compare the same published words in a fresh, private room.
//! No previous voice turn, acoustic interpretation or model supplies a route.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Goal {
    Time,
    Weather,
    State,
    Off,
}

const REQUESTS: [(Goal, &str); 4] = [
    (Goal::Time, "¿qué hora es?"),
    (Goal::Weather, "¿qué temperatura hace?"),
    (Goal::State, "¿cómo está la luz?"),
    (Goal::Off, "apagá la luz."),
];

fn variants(goal: Goal, body: &str) -> Vec<(&'static str, String)> {
    let outer = match body.strip_prefix('¿') {
        Some(question) => format!("¿Nexa, {question}"),
        None => format!("¡Nexa, {}!", body.trim_end_matches('.')),
    };
    let mut forms = vec![
        ("outer", outer),
        ("ellipsis", format!("Nexa… {body}")),
        ("dots", format!("Nexa... {body}")),
        ("call", format!("Nexa? {body}")),
    ];
    // With both signs on the name, only these two already resolve on
    // the ordinary route. A new prefix must never supply a missing intent.
    if matches!(goal, Goal::Time | Goal::Weather) {
        forms.push(("marked_call", format!("¿Nexa? {body}")));
    }
    forms
}

async fn probe(first: &str, second: Option<&str>, expected: Option<Goal>) -> Result<bool> {
    let (mut h, ha, mut events) = lit_desk().await?;
    let mut clip = match second {
        None => primary(&h, "probe", ""),
        Some(other) => multi_rate_clip(&h, "probe", other),
    };
    clip.wake_score = 0.91;
    clip.rms = 0.08;
    let kind = clip.kind();
    h.capture_scripted(
        clip,
        40_960,
        vec![v1::TranscribeResponse {
            text: first.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = turn(&mut events, "probe").await?;
    assert_eq!(row["kind"], kind.as_str_name());
    let admitted = row["admitted"].as_bool().ok_or("missing verdict")?;
    if admitted {
        let Some(goal) = expected else {
            return Err(format!("unexpected admission: {first} / {second:?}").into());
        };
        assert_eq!(row["multi_rate_gate"], json!(second.map(|_| "matched")));
        if second.is_some() {
            let reason = if goal == Goal::Off {
                "verified_multi_rate_wake"
            } else {
                "verified_multi_rate_query"
            };
            assert_eq!(row["reason"], reason);
        }
        let (path, reply) = match goal {
            Goal::Off => {
                confirmed_off(h, ha, events, row).await?;
                return Ok(true);
            }
            Goal::State => ("PATH_TYPE_FAST_DOMOTICS", "La luz está encendida."),
            Goal::Weather => (
                "PATH_TYPE_FAST_WEATHER",
                "Hay 21 grados, soleado, 55 por ciento de humedad.",
            ),
            Goal::Time => ("PATH_TYPE_FAST_TIME", "Son las 5:00."),
        };
        assert_eq!(row["path"], path);
        assert_eq!(receive(&mut h.spoken).await?, reply);
        h.playback().await?;
    } else {
        assert_eq!(row["reason"], "unverified_multi_rate_wake");
        if expected.is_some() {
            // Only this specific failure counts as a pattern miss.
            assert_eq!(row["multi_rate_gate"], "outside_pattern");
        }
    }

    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(history.len(), 1);
    assert_eq!(history[0].request_id, "seed");
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    assert!(h.queries.try_recv().is_err());
    drop(events);
    h.stop().await?;
    // Includes all model calls and Cosmos. Only the panel seed may appear.
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    Ok(admitted)
}

#[tokio::test]
async fn ordinary_routes_and_two_reader_references_are_grounded() -> Result {
    for (goal, body) in REQUESTS {
        let standard = format!("Nexa, {body}");
        assert!(probe(&standard, Some(&standard), Some(goal)).await?);
        for (form, text) in variants(goal, body) {
            assert!(probe(&text, None, Some(goal)).await?, "{goal:?} {form}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_vocative_pause_in_either_or_both_readings_keeps_the_direct_route() -> Result {
    let mut missed = Vec::new();
    for (goal, body) in REQUESTS {
        let standard = format!("Nexa, {body}");
        for (form, text) in variants(goal, body) {
            for (side, a, b) in [
                ("both", &text, &text),
                ("first", &text, &standard),
                ("second", &standard, &text),
            ] {
                if !probe(a, Some(b), Some(goal)).await? {
                    missed.push((goal, form, side));
                }
            }
        }
    }
    assert!(missed.is_empty(), "{} denied: {missed:?}", missed.len());
    Ok(())
}

#[tokio::test]
async fn punctuation_cannot_erase_a_question_quote_or_conflict_in_either_reading() -> Result {
    for (plain, protected) in [
        (VOSEO, "¿Nexa, apagá la luz?"),
        ("Nexa, prendé la luz.", "¿Nexa, prendé la luz?"),
        // A modal question can address Nexa first. An opening question
        // mark over the entire utterance may only qualify for a local read.
        ("Nexa, ¿podés apagar la luz?", "¿Nexa, podés apagar la luz?"),
        (VOSEO, "Nexa… ¿apagá la luz?"),
        (VOSEO, "Nexa... «apagá la luz»."),
        (VOSEO, "¡Nexa, apagá la luz."),
        (VOSEO, "¡Nexa, apagá la luz?"),
        ("Nexa, ¿qué hora es?", "¿Nexa, qué hora es."),
        ("Nexa, ¿cómo está la luz?", "Nexa? «Cómo está la luz»."),
    ] {
        for (a, b) in [
            (protected, protected),
            (protected, plain),
            (plain, protected),
        ] {
            assert!(!probe(a, Some(b), None).await?, "{a} / {b}");
        }
    }
    for (first, other) in [
        ("Nexa… apagá la luz.", "Nexa… no apagues la luz."),
        ("Nexa... apagá la luz.", "Nexa... apagá la luz, mejor no."),
        ("Nexa? Apagá la luz.", "Nexa? Prendé la luz."),
        ("Nexa… apagá la luz.", "Nexa… apagá la luz del living."),
        ("Nexa? Apagá la luz.", "Nexa? Alexa, apagá la luz."),
        ("Nexa? ¿Qué hora es?", "Alexa, ¿qué hora es?"),
    ] {
        assert!(!probe(first, Some(other), None).await?, "{first} / {other}");
    }
    for veto in [
        "Nexa… no apagues la luz.",
        "Nexa... apagá la luz, mejor no.",
        "Nexa? Alexa, apagá la luz.",
        "¿Nexa? ¿Apagá la luz?",
        "¿Nexa, qué hora es",
        "¡Nexa, apagá la luz",
    ] {
        assert!(!probe(veto, Some(veto), None).await?, "{veto}");
    }
    Ok(())
}

#[tokio::test]
async fn a_pause_does_not_override_acoustic_or_scope_checks() -> Result {
    for phrase in ["Nexa… apagá la luz.", "¿Nexa, qué hora es?"] {
        for kind in ["contested", "uncertain", "low", "cut", "old"] {
            let (mut h, ha, mut events) = lit_desk().await?;
            let mut clip = multi_rate_clip(&h, "limited", phrase);
            clip.rms = 0.08;
            match kind {
                "contested" => clip.uncontested_wake = false,
                "uncertain" => clip.ambiguous_source = true,
                "low" => clip.wake_score = 0.59,
                "cut" => clip.leading_speech_cut = true,
                "old" => clip.audio_start_bound_unix_ms -= 2_500,
                _ => unreachable!(),
            }
            h.capture_clip(phrase, clip).await?;
            let row = turn(&mut events, "limited").await?;
            assert_eq!(row["admitted"], false, "{kind} {phrase}: {row}");
            assert_ne!(row["multi_rate_gate"], "matched", "{kind} {phrase}");
            drop(events);
            assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
            h.stop().await?;
            assert_eq!(sent(&ha).await, ["light/turn_on"]);
        }
    }
    Ok(())
}
