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
            // Record the current secondary grammar. A future extension
            // needs new agreement and destination checks before promotion.
            for (side, second) in [("marked", marked), ("plain", plain)] {
                let pair = format!("{label}.{side}");
                let seen = measure(&pair, LightOff, DESK, first, Some(second), 0.80).await?;
                assert_eq!(seen, Outside, "{pair}");
            }
        }
    }
    assert_eq!(
        measure("vf258.point", LightOff, DESK, POINT, None, 0.80).await?,
        Answered
    );
    // A named destination may differ from the room of the wake.
    assert_eq!(
        measure("vf258.remote", LightOff, "living", NAMED, None, 0.80).await?,
        Answered
    );
    assert_eq!(
        measure(
            "vf258.remote_dual",
            LightOff,
            "living",
            NAMED,
            Some(NAMED),
            0.80
        )
        .await?,
        Outside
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
        assert_eq!(seen, Outside, "{label}");
    }
    for (label, first, second) in [
        ("room", NAMED, "Nexa, ¿podés apagar la luz del living?"),
        ("omit", NAMED, BARE),
        ("opposite", HERE, "Nexa, ¿me prendés la luz de acá?"),
        ("negated", HERE, "Nexa, ¿no me apagás la luz de acá?"),
    ] {
        for (order, left, right) in [("a", first, second), ("b", second, first)] {
            let tag = format!("vf258.{order}.{label}");
            assert_eq!(
                measure(&tag, LightOff, DESK, left, Some(right), 0.80).await?,
                Conflict,
                "{tag}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn evidence_bounds_for_the_bare_modal_and_excluded_variants() -> Result {
    let pairs = [
        ("bare", BARE, BARE),
        ("room", NAMED, NAMED),
        ("here", EXCLAIMED, POINT),
    ];
    let edge = Evidence {
        wake: 0.60,
        logprob: -0.50,
        silence: 0.03,
        uncontested: true,
        ambiguous: false,
    };
    let best = Evidence {
        wake: 1.0,
        logprob: 0.0,
        silence: 0.0,
        ..edge
    };
    for (quality, evidence) in [("edge", edge), ("best", best)] {
        for (name, first, second) in pairs {
            let label = format!("vf258.{quality}.{name}");
            let seen = measure_with(&label, LightOff, DESK, first, Some(second), evidence).await?;
            if first == BARE {
                assert_eq!(seen, Answered, "{label}");
            } else {
                assert_eq!(seen, Outside, "{label}");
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
        (
            "contested",
            Evidence {
                uncontested: false,
                ..best
            },
        ),
        (
            "ambiguous",
            Evidence {
                ambiguous: true,
                ..best
            },
        ),
        (
            "tie",
            Evidence {
                uncontested: false,
                ambiguous: true,
                ..best
            },
        ),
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
