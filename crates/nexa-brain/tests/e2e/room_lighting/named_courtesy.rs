//! Same-room switch with one closing courtesy. A lamp action cannot change Cosmos.
use super::*;

const OFF: &str = "Nexa, apagá la luz del escritorio, haceme ese favor.";
const THANKS: &str = "Nexa, apagame la luz del escritorio, gracias.";

#[tokio::test]
async fn the_exact_local_target_and_polarity_survive_a_closing() -> Result {
    let mut missed = Vec::new();
    for (text, on) in [
        (OFF, false),
        (THANKS, false),
        ("Nexa apagá las luces en el escritorio, gracias!", false),
        ("Nexa. Prendé la luz del escritorio, gracias.", true),
        (
            "Nexa, encendeme la luz del escritorio, haceme el favor.",
            true,
        ),
        (
            "Nexa, prendeme las luces en el escritorio, haceme ese favor.",
            true,
        ),
    ] {
        let trial = observe(text, clip(0.60), !on, Tail::Quiet).await?;
        if !trial.confirmed(false, on) {
            missed.push((text, trial.turn["reason"].clone(), trial.posts));
        }
    }
    assert!(missed.is_empty(), "{missed:?}");
    Ok(())
}

#[tokio::test]
async fn a_courtesy_never_reconciles_ambiguous_audio_or_a_later_correction() -> Result {
    let high = clip(0.91);
    for (packet, tail) in [
        (clip(0.59), Tail::Quiet),
        (
            v1::AudioUtterance {
                ambiguous_source: true,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            v1::AudioUtterance {
                uncontested_wake: false,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            v1::AudioUtterance {
                leading_speech_cut: true,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            v1::AudioUtterance {
                parakeet_shadow_text: "Nexa, prendé la luz del escritorio, gracias.".into(),
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            v1::AudioUtterance {
                kind: Kind::MultiRateWake.into(),
                parakeet_shadow_text: THANKS.into(),
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (high.clone(), Tail::Unspecified),
        (high, Tail::Continued),
    ] {
        let trial = observe_with_state(THANKS, packet, true, tail, Some(true)).await?;
        trial.no_action(THANKS);
    }
    Ok(())
}

#[tokio::test]
async fn another_recipient_location_or_clause_does_not_inherit_the_light() -> Result {
    for text in [
        "Nexa, no apagues la luz del escritorio, gracias.",
        "Nexa, ¿apagá la luz del escritorio, gracias?",
        "Nexa, «apagá la luz del escritorio, gracias».",
        "Nexa, dijo apagá la luz del escritorio, gracias.",
        "Nexa, pasale a Ana apagá la luz del escritorio, gracias.",
        "Nexa, apagá la luz del living, haceme ese favor.",
        "Nexa, apagá la luz del escritorio o el living, gracias.",
        "Nexa, apagá la luz del escritorio, gracias, no.",
        "Nexa, apagá la luz del escritorio, gracias. Esperá.",
        "Nexa, apagá la luz del escritorio, haceme ese favor. No, mejor no.",
        "Nexa, apagá la luz del escritorio si llego, gracias.",
        "Nexa, apagá la luz del escritorio mañana, gracias.",
        "Nexa, apagá la luz del escritorio, haceme ese favor después.",
        "Nexa, apagá la luz azul del escritorio, gracias.",
        "Nexa, apagá la luz del escritorio y el aire, gracias.",
        "Nexa, apagá la luz del escritorio. Prendela, gracias.",
        "Nexa, apagá la luz del escritorio de al lado, gracias.",
        "Nexia, apagá la luz del escritorio, gracias.",
        "Nexa, apagá la luz del escritorio, gracias, gracias.",
    ] {
        let trial = observe_with_state(text, clip(0.91), true, Tail::Quiet, Some(true)).await?;
        trial.no_action(text);
    }
    Ok(())
}
