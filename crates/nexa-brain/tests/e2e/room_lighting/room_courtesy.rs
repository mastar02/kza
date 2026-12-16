//! A direct two-device request, not a local lamp. Compare the two suffixes
//! independently in a fresh private home seeded ON. Keep the failed reference
//! visible before and after the experiment. Never discard an unknown ending.
use super::*;

const EA3: &str = "Nexa, apagame el escritorio, porfa, que ya terminé";

#[tokio::test]
#[ignore = "compare the closed completion clause before and after the candidate"]
async fn complete_request_boundary() -> Result {
    let mut misses = Vec::new();
    for (case, text, score, off) in [
        ("bare", "Nexa, apagame el escritorio", 0.90, true),
        ("courtesy", "Nexa, apagame el escritorio, porfa", 0.90, true),
        (
            "completion",
            "Nexa, apagame el escritorio, que ya terminé",
            0.90,
            false,
        ),
        ("both", EA3, 0.90, true),
        (
            "independent",
            "Nexa, apagá el escritorio, por favor, porque ya terminé de trabajar.",
            0.90,
            true,
        ),
        (
            "floor",
            "Nexa, apagá el escritorio, porfa, porque ya terminé.",
            0.50,
            true,
        ),
    ] {
        let trial = observe(text, clip(score), true, Tail::Quiet).await?;
        let confirmed = trial.confirmed(true, false)
            && trial.turn["code"].is_null()
            && trial.receipts[0].operation == "turn_off";
        eprintln!(
            "room_courtesy {case} path={} reason={} tail={} posts={:?} confirmed={confirmed}",
            trial.turn["path"], trial.turn["reason"], trial.tails, trial.posts
        );
        if !off || !confirmed {
            trial.no_action(text);
        }
        if off != confirmed {
            misses.push(case);
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
    Ok(())
}

async fn unchanged(text: &str, packet: v1::AudioUtterance, tail: Tail) -> Result {
    let trial = observe_with_state(text, packet, true, tail, Some(true)).await?;
    trial.no_action(text);
    Ok(())
}

#[tokio::test]
async fn the_entire_statement_and_its_addressee_must_be_literal() -> Result {
    for text in [
        "Nexa, apagame el escritorio, no, mejor no lo apagues, dejá",
        "Nexa, apagame el escritorio, porfa, que ya terminé, no, dejalo.",
        "Nexa, apagame el escritorio, porfa, que ya terminé. Mejor no.",
        "Nexa, apagame el escritorio, porfa, que ya terminé y prendé el aire.",
        "Nexa, apagame el escritorio, porfa, que ya terminé. ¿Qué hora es?",
        "Nexa, apagame el escritorio, porfa, que ya terminé mañana.",
        "Nexa, apagame el escritorio, porfa, que ya terminé si no hay nadie.",
        "Nexa, apagame el escritorio, porfa, que ya terminé de ordenar.",
        "Nexa, apagame el escritorio, porfa, que ya termine.",
        "Nexa, apagame el escritorio, porfa, cuando ya termine de trabajar.",
        "Nexa, apagame el escritorio, porfa, que no terminé.",
        "Nexa, apagame el escritorio, porfa, que ya terminé?",
        "Nexa, ¿apagame el escritorio, porfa, que ya terminé?",
        "Nexa, no me apagues el escritorio, porfa, que ya terminé.",
        "Nexa, apagame el escritorio mañana, porfa, que ya terminé.",
        "Nexa, apagame el escritorio y el living, porfa, que ya terminé.",
        "Nexa, prendeme el escritorio, porfa, que ya terminé.",
        "Nexa, dejá apagado el escritorio, porfa, que ya terminé.",
        "Nexa, «apagame el escritorio, porfa, que ya terminé».",
        "Nexa, ella dijo apagame el escritorio, porfa, que ya terminé.",
        "Nexa, Ana, apagame el escritorio, porfa, que ya terminé.",
        "Nexia, apagame el escritorio, porfa, que ya terminé.",
        "Apagame el escritorio, porfa, que ya terminé, Nexa.",
    ] {
        unchanged(text, clip(0.90), Tail::Quiet).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_cut_before_a_correction_or_uncertain_origin_cannot_enable_the_plan() -> Result {
    let high = clip(0.90);
    for packet in [
        clip(0.499),
        v1::AudioUtterance {
            ambiguous_source: true,
            ..high.clone()
        },
        v1::AudioUtterance {
            uncontested_wake: false,
            ..high.clone()
        },
        v1::AudioUtterance {
            room_id: "living".into(),
            ..high.clone()
        },
        v1::AudioUtterance {
            continues_segment: true,
            ..high.clone()
        },
        v1::AudioUtterance {
            leading_speech_cut: true,
            ..high.clone()
        },
        v1::AudioUtterance {
            parakeet_shadow_text: EA3.into(),
            ..high.clone()
        },
        v1::AudioUtterance {
            parakeet_shadow_text: "Nexa, no me apagues el escritorio.".into(),
            ..high.clone()
        },
        v1::AudioUtterance {
            kind: Kind::RecoveredCommand.into(),
            uncontested_wake: false,
            ..high.clone()
        },
    ] {
        unchanged(EA3, packet, Tail::Quiet).await?;
    }
    for tail in [Tail::Continued, Tail::Unspecified] {
        unchanged(EA3, high.clone(), tail).await?;
    }
    Ok(())
}
