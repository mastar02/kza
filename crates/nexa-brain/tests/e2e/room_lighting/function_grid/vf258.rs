//! VF258-Q. Contrast a modal with a named room and a deictic request.
//! The common fixture logs the original gate and checks every effect,
//! including the exact leaf, reply and receipt on any successful path.
use super::*;

const NAMED: &str = "Nexa, ¿podés apagar la luz del escritorio?";
const HERE: &str = "Nexa, ¿me apagás la luz de acá?";
const POINT: &str = "Nexa, me apagás la luz de acá.";
const EXCLAIMED: &str = "¡Nexa, me apagás la luz de acá!";
const BARE: &str = "Nexa, ¿podés apagar la luz?";

#[tokio::test]
async fn modal_destination_and_beneficiary_across_wake_paths() -> Result {
    for (group, marked, plain) in [
        ("room", NAMED, "Nexa podes apagar la luz del escritorio"),
        ("here", HERE, "Nexa me apagas la luz de aca"),
    ] {
        for (style, first) in [("marked", marked), ("plain", plain)] {
            let label = format!("vf258.{group}.{style}");
            assert_eq!(
                measure(&label, LightOff, DESK, first, None, 0.80).await?,
                Answered
            );
            // Record policy coverage rather than requiring these valid
            // requests to remain outside the secondary grammar forever.
            for (side, second) in [("marked", marked), ("plain", plain)] {
                let pair = format!("{label}.{side}");
                let seen = measure(&pair, LightOff, DESK, first, Some(second), 0.80).await?;
                assert!(matches!(seen, Answered | Outside), "{pair}");
            }
        }
    }
    assert_eq!(
        measure("vf258.point", LightOff, DESK, POINT, None, 0.80).await?,
        Answered
    );
    // Keep the original pair, its reverse and both homogeneous controls.
    for (label, first, second) in [
        ("vf258.whole", EXCLAIMED, POINT),
        ("vf258.reverse", POINT, EXCLAIMED),
        ("vf258.both_whole", EXCLAIMED, EXCLAIMED),
        ("vf258.both_point", POINT, POINT),
        ("vf258.call", "¡Nexa! ¿Me apagás la luz de acá?", HERE),
    ] {
        let seen = measure(label, LightOff, DESK, first, Some(second), 0.80).await?;
        assert!(matches!(seen, Answered | Outside), "{label}");
    }
    for (label, first, second) in [
        ("room", NAMED, "Nexa, ¿podés apagar la luz del living?"),
        ("omit", NAMED, BARE),
        ("opposite", HERE, "Nexa, ¿me prendés la luz de acá?"),
        ("negated", HERE, "Nexa, ¿no me apagás la luz de acá?"),
    ] {
        assert_eq!(
            measure(label, LightOff, DESK, first, Some(second), 0.80).await?,
            Conflict,
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn complete_agreement_cannot_replace_the_evidence_for_a_local_modal() -> Result {
    let pairs = [
        ("bare", BARE, BARE),
        ("room", NAMED, NAMED),
        ("here", EXCLAIMED, POINT),
    ];
    let edge = Evidence {
        wake: 0.60,
        logprob: -0.50,
        silence: 0.03,
        tie: false,
    };
    let best = Evidence {
        wake: 1.0,
        logprob: 0.0,
        silence: 0.0,
        tie: false,
    };
    for (quality, evidence) in [("edge", edge), ("best", best)] {
        for (name, first, second) in pairs {
            let label = format!("vf258.{quality}.{name}");
            let seen = measure_with(&label, LightOff, DESK, first, Some(second), evidence).await?;
            if first == BARE {
                assert_eq!(seen, Answered, "{label}");
            } else {
                assert!(matches!(seen, Answered | Outside), "{label}");
            }
        }
    }
    for (label, evidence) in [
        (
            "wake",
            Evidence {
                wake: edge.wake.next_down(),
                ..edge
            },
        ),
        (
            "logprob",
            Evidence {
                logprob: edge.logprob.next_down(),
                ..edge
            },
        ),
        (
            "silence",
            Evidence {
                silence: edge.silence.next_up(),
                ..edge
            },
        ),
        ("tie", Evidence { tie: true, ..best }),
    ] {
        for (name, first, second) in pairs {
            let label = format!("vf258.{label}.{name}");
            assert_eq!(
                measure_with(&label, LightOff, DESK, first, Some(second), evidence).await?,
                Outside,
                "{label}"
            );
        }
    }
    Ok(())
}
