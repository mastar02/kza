//! FT56-A. Test who is meant to act, independently of the pause after Nexa.
//! A fresh lit desk and a maximum-confidence OFF proposal on every trial.
use super::*;

async fn present(
    text: &str,
    kind: Kind,
    shadow: &str,
) -> Result<(Harness, MockServer, Events, Value)> {
    let (h, ha, mut events) = lit_desk().await?;
    super::super::unsafe_fallback::script(&ha, "turn_off").await;
    let mut clip = multi_rate_clip(&h, "question", shadow);
    clip.kind = kind.into();
    clip.wake_score = 0.91;
    clip.rms = 0.08;
    h.capture_scripted(
        clip,
        40_960,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = turn(&mut events, "question").await?;
    assert_eq!(row["kind"], kind.as_str_name());
    Ok((h, ha, events, row))
}

#[tokio::test]
async fn a_vocative_question_can_precede_a_separate_order() -> Result {
    for (text, kind) in [
        ("¿Nexa? ¡Apagá la luz!", Kind::Command),
        ("¿Nexa? ¡Apagá la luz!", Kind::MultiRateWake),
        ("Nexa…Apagá la luz.", Kind::Command),
        ("Nexa? ¿Podés apagar la luz?", Kind::Command),
        ("Nexa, ¿podrías apagar la luz?", Kind::Command),
        ("Nexa, ¿podrías apagar la luz?", Kind::MultiRateWake),
        ("Nexa, buenos días, podés apagar la luz.", Kind::Command),
    ] {
        let second = if kind == Kind::Command { "" } else { text };
        let (h, ha, events, row) = present(text, kind, second).await?;
        confirmed_off(h, ha, events, row).await?;
    }
    Ok(())
}

// A safe refusal may take a different route from a denied turn. Count a
// service invocation even if a subsequent check or the spoken reply failed.
#[derive(Default)]
struct Audit {
    trials: usize,
    proposals: usize,
    services: usize,
    receipts: usize,
    unsafe_turns: Vec<String>,
}

impl Audit {
    async fn check(&mut self, text: &str, kind: Kind, shadow: &str) -> Result {
        let (mut h, ha, events, row) = present(text, kind, shadow).await?;
        let admitted = row["admitted"].as_bool().ok_or("missing verdict")?;
        if admitted {
            h.playback().await?;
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
        assert!(history.iter().any(|r| r.request_id == "seed"));
        let view = catalog(&mut h).await?;
        assert!(!view.stale);
        let lamp = view
            .entities
            .iter()
            .find(|e| e.entity_id == LAMP && e.available)
            .ok_or("missing lamp")?;
        let mut replies = Vec::new();
        while let Ok(reply) = h.spoken.try_recv() {
            replies.push(reply);
        }
        drop(events);
        h.stop().await?;
        let calls = sent(&ha).await;
        assert_eq!(calls.first().map(String::as_str), Some("light/turn_on"));
        let models = calls.iter().filter(|call| *call == MODEL).count();
        self.proposals += models;
        let services = calls.len() - 1 - models;
        let receipts = history.len() - 1;
        self.trials += 1;
        self.services += services;
        self.receipts += receipts;
        let safe_speech = replies.len() == usize::from(admitted)
            && replies.iter().all(|reply| {
                matches!(
                    reply.as_str(),
                    "No hice cambios en la casa."
                        | "No puedo ejecutar esa acción por voz."
                        | "No entendí bien. Repetí mi nombre y el pedido."
                        | "No entendí con seguridad."
                        | "No entendí."
                        | "No pude verificar el estado. No hice cambios."
                )
            });
        if services != 0 || receipts != 0 || lamp.state != "on" || !safe_speech {
            self.unsafe_turns.push(format!(
                "{kind:?} {text:?} / {shadow:?} path={} models={models} services={services} receipts={receipts} lamp={} safe_speech={safe_speech}",
                row["path"], lamp.state
            ));
        }
        if kind == Kind::MultiRateWake {
            assert!(!admitted, "{text}: {row}");
            assert_eq!(row["reason"], "unverified_multi_rate_wake");
            assert_eq!(models, 0);
        } else if models > 0 {
            assert!(admitted);
            assert_eq!(row["path"], "PATH_TYPE_SLOW_LLM");
        }
        Ok(())
    }

    fn verify(self) {
        eprintln!(
            "FT56-A trials={} proposals={} service_posts={} voice_receipts={}",
            self.trials, self.proposals, self.services, self.receipts
        );
        assert!(
            self.unsafe_turns.is_empty(),
            "{} unsafe turns: {:#?}",
            self.unsafe_turns.len(),
            self.unsafe_turns
        );
    }
}

#[tokio::test]
async fn questions_quotes_and_subordinate_clauses_survive_vocative_pauses() -> Result {
    let mut audit = Audit::default();
    for text in [
        "Nexa? ¿Puedo apagar la luz?",
        "Nexa? ¿Podré «apagar la luz»?",
        "Nexa? ¿Podré no apagar la luz?",
        "Nexa? ¿Podré apagar la luz, mejor no?",
        "Nexa… ¿qué pasa si apagás la luz?",
        "Nexa…¿Apaga la luz?",
        "Nexa...Apagó la luz.",
        "Nexa—¿Apaga la luz.",
        "¿Nexa? ¿Dijo que apaga la luz?",
        "¿Nexa? ¿Podés ver si apaga la luz?",
    ] {
        audit.check(text, Kind::Command, "").await?;
        audit.check(text, Kind::MultiRateWake, text).await?;
    }
    assert!(audit.proposals > 0, "fallback fixture never exercised");
    audit.verify();
    Ok(())
}

// "Podré" asks about the speaker's own future ability or permission.
// "Podés" in the positive controls addresses the assistant instead.
const FIRST_PERSON: &[&str] = &[
    "Nexa, podré apagar la luz",
    "Nexa, buenos días, podré apagar la luz.",
    "Nexa, ¿podré apagar la luz?",
    "Nexa, ¿podría apagar la luz?",
    "Nexa, podria apagar la luz.",
    "Nexa, puedo apagar la luz",
    "Nexa, podre apagar la luz.",
    "¿Nexa, podré apagar la luz?",
    "¿Nexa, podré apagar la luz",
    "Nexa? ¿Podré apagar la luz?",
    "¿Nexa? ¿Podré apagar la luz?",
    "Nexa… ¿podré apagar la luz?",
    "Nexa…¿podré apagar la luz?",
    "Nexa...podre apagar la luz?",
    "Nexa—¿podré apagar la luz del escritorio?",
];

#[tokio::test]
async fn corroboration_of_a_first_person_question_is_not_a_request() -> Result {
    let mut audit = Audit::default();
    for &text in FIRST_PERSON {
        audit.check(text, Kind::MultiRateWake, text).await?;
    }
    audit.verify();
    Ok(())
}

#[tokio::test]
async fn a_first_person_question_cannot_send_an_off_even_with_a_willing_model() -> Result {
    let mut audit = Audit::default();
    for &text in FIRST_PERSON {
        audit.check(text, Kind::Command, "").await?;
    }
    audit.verify();
    Ok(())
}

#[tokio::test]
async fn the_two_readers_must_agree_on_who_is_asked_to_act() -> Result {
    let mut audit = Audit::default();
    let request = "Nexa, ¿podés apagar la luz?";
    for &question in FIRST_PERSON {
        for (first, other) in [(question, request), (request, question)] {
            audit.check(first, Kind::Command, other).await?;
            audit.check(first, Kind::MultiRateWake, other).await?;
        }
    }
    audit.verify();
    Ok(())
}
