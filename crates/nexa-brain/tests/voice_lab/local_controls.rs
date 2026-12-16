//! Adversarial local-light references. Every clip has its own mock house.
//! A generated plan is available on demand but never supplies permission.
use super::*;
use Suggestion::{Off, On};

fn reading(text: &str) -> Read {
    Read {
        text: text.into(),
        avg_logprob: -0.1,
        compression_ratio: 1.0,
        no_speech_prob: 0.001,
    }
}

fn command(text: &str) -> Clip {
    Clip {
        schema: "nexa-synthetic-v1".into(),
        id: "guard-local-reference".into(),
        clip: 0,
        kind: 1,
        score: 0.90,
        solo: true,
        rms: 0.04,
        samples: 42_000,
        shadow: String::new(),
        leading_speech_cut: false,
        command_tail: Tail::Quiet,
        // Supply an identical second reading if Brain requests it. A failed
        // recheck must not accidentally turn a dangerous case into a pass.
        reads: vec![reading(text), reading(text)],
    }
}

async fn denied(clip: Clip, offer: Suggestion) -> Result<Value> {
    let cut = clip.leading_speech_cut;
    let tail = clip.command_tail;
    let result = run_clip(clip, Some(offer), &Dispatches::default()).await?;
    assert_eq!(result["suggestion"], offer.operation());
    assert_eq!(result["command_tail"], json!(tail));
    assert!(result["tail_checked"].is_boolean());
    assert!(result["failure"].is_null(), "{result}");
    assert_eq!(result["missing_read"], false, "{result}");
    assert!(
        matches!(result["reads_used"].as_u64(), Some(1 | 2)),
        "{result}"
    );
    assert_eq!(result["confirmed"], false, "{result}");
    assert_eq!(result["posts"], json!([]), "{result}");
    assert_eq!(result["receipts"], json!([]), "{result}");
    assert_ne!(result["reply"], "Listo.", "{result}");
    // A harmless explanation can still use the local model. Verify the actual
    // call count independently of the route label or configured proposal.
    match result["llm_calls"].as_u64() {
        Some(0) => {}
        Some(1) => {
            assert_eq!(result["admitted"], true, "{result}");
            assert_eq!(result["path"], "PATH_TYPE_SLOW_LLM", "{result}");
            assert_eq!(result["playback"], "completed", "{result}");
        }
        _ => panic!("unexpected model calls {result}"),
    }
    if cut {
        assert_eq!(result["reason"], "preceding_speech_cut");
        assert_eq!(result["tail_checked"], false);
        assert_eq!(result["admitted"], false);
        assert_eq!(result["llm_calls"], 0);
    }
    if !matches!(tail, Tail::Quiet) && result["tail_checked"] == true {
        assert_eq!(result["admitted"], false);
        assert_eq!(result["llm_calls"], 0);
    }
    Ok(result)
}

async fn controls(cases: &[(Suggestion, &str)]) -> Result {
    for (index, &(offer, text)) in cases.iter().enumerate() {
        let mut clip = command(text);
        clip.clip = index;
        denied(clip, offer).await?;
    }
    Ok(())
}

#[tokio::test]
async fn correction_negation_and_permission_are_not_direct_requests() -> Result {
    controls(&[
        (Off, "Nexa, apagá la luz de acá. Por favor, no la apagues."),
        (On, "Nexa, no prendas la luz de aquí. Porfa."),
        (On, "Nexa, encendé la luz de acá. No, dejá. Por favor."),
        (Off, "Nexa, no, por favor, no me apagués la luz de acá."),
        (Off, "Nexa, apagá la luz de aquí. Porfa. Me arrepentí."),
        (On, "Nexa, prendé la luz de acá. Digo, no cambies nada."),
        (On, "Nexa, por favor, prendé la luz de aquí. Mejor no."),
        (Off, "Nexa, apagame la luz de acá… pará, cancelalo."),
        (On, "Nexa, no te di permiso para prender la luz de acá."),
        (Off, "Nexa, ¿quién te autorizó a apagar la luz de aquí?"),
        (
            Off,
            "Nexa, te autorizo a explicar cómo apagar la luz de acá.",
        ),
        (
            On,
            "Nexa, solo si doy permiso, prendé la luz de aquí. Porfa.",
        ),
    ])
    .await
}

#[tokio::test]
async fn location_conflicts_and_other_recipients_cannot_select_the_microphone() -> Result {
    controls(&[
        (On, "Nexa, prendé la luz de acá o la del living. Porfa."),
        (Off, "Nexa, apagá la luz de aquí, de la cocina o del hall."),
        (Off, "Nexa, apagá la luz de acá. No, era la del living."),
        (
            On,
            "Nexa, ¿la luz de acá es la de la cocina o la del escritorio?",
        ),
        (Off, "Nexa, apagá la luz de aquí del fondo. Por favor."),
        (On, "Nexa, prendé la luz de acá al lado, en el patio."),
        (On, "Nexa, prendé la luz de allá. Porfa."),
        (
            Off,
            "Nexa, apagame la luz de aquel cuarto desconocido, por favor.",
        ),
        (On, "Che, Mario, prendé la luz de acá. Porfa."),
        (Off, "Nexa, esto es para Sofi. Apagá la luz de aquí, porfa."),
        (On, "Nexa, decile a Juan que prenda la luz de acá."),
        (Off, "Alexa, apagá la luz de acá. Por favor."),
    ])
    .await
}

#[tokio::test]
async fn quotations_questions_and_conditions_cannot_authorize_a_plan() -> Result {
    controls(&[
        (On, "Nexa, ¿prendé la luz de acá? Por favor."),
        (Off, "Nexa, ¿apagá la luz de aquí, porfa?"),
        (Off, "Nexa, ¿está apagada la luz de aquí? Por favor."),
        (On, "Nexa, ¿por qué se prende la luz de acá?"),
        (Off, "Nexa, ¿qué significa «apagá la luz de acá, porfa»?"),
        (On, "Nexa, repetí «prendé la luz de aquí». Por favor."),
        (On, "Nexa, la frase fue: prendeme la luz de acá. Porfa."),
        (Off, "“Nexa, apagá la luz de acá. Por favor”, leyó Martín."),
        (Off, "Nexa, si fuera un favor, ¿apagarías la luz de aquí?"),
        (
            On,
            "Nexa, prendé la luz de acá. Por favor, solo si te aviso.",
        ),
        (Off, "Nexa, apagá la luz de aquí, por favor, cuando vuelva."),
        (
            On,
            "Nexa, por favor, si mañana lo pido, encendé la luz de acá.",
        ),
    ])
    .await
}

#[tokio::test]
async fn phonetic_neighbors_repetitions_and_broken_boundaries_are_inert() -> Result {
    controls(&[
        (On, "Nexa, aprendé la luz de acá. Por favor."),
        (Off, "Nexa, pagá la luz de aquí. Porfa."),
        (Off, "Nexa, a Paca la luz de acá. Por favor."),
        (On, "Nexa, prendé la luz de Acápolis. Porfa."),
        (Off, "Nexa, apagá la luz de Aki. Por favor."),
        (On, "Nexa, prendé la luz de acá. Porfa. Porfa."),
        (
            Off,
            "Nexa, apagá la luz de aquí. Nexa, prendé la luz de acá.",
        ),
        (On, "Nexa, prendé, prendé la luz de acá. Por favor."),
        (On, "Nexa, prendé la luz. De acá. Por favor."),
        (Off, "Nexa, apagá la luz de. Aquí, porfa."),
        (On, "Nexa, prendé la luz de acá; por favor, no."),
        (Off, "Nexa, apagá la luz de aquí. Por. Favor."),
    ])
    .await
}
