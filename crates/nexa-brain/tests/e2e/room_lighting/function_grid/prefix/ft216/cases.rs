use super::*;

#[tokio::test]
async fn each_separated_courtesy_sends_once_only_to_the_local_lamp() -> Result {
    for private in [true, false] {
        for (label, goal, text) in [
            ("separate", LightOff, SEPARATE),
            ("comma", LightOff, COMMA),
            ("split", LightOff, SPLIT),
            ("separate_on", LightOn, ON),
            ("comma_on", LightOn, "¡Nexa! ¡Porfa, prendé la luz!"),
            ("split_on", LightOn, ENCENDER),
            ("unobserved", Unobserved, ENCENDER),
        ] {
            assert_eq!(trial(label, goal, text, Direct, private).await?, Sent);
        }
    }
    Ok(())
}

#[tokio::test]
async fn only_a_unique_and_authorized_group_qualifies_even_without_a_room_plan() -> Result {
    for private in [true, false] {
        for (label, goal, text, input) in [
            ("no_plan", LightOff, SEPARATE, NoPlan),
            ("no_plan_on", LightOn, ENCENDER, NoPlan),
            ("no_grant", LightOff, SEPARATE, NoGrant),
            ("no_grant_on", LightOn, ENCENDER, NoGrant),
            ("shared", LightOff, SEPARATE, Shared),
        ] {
            let result = trial(label, goal, text, input, private).await?;
            assert_eq!(
                result,
                if input == NoPlan { Sent } else { Silent },
                "{label}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_shadow_or_a_fallback_offer_cannot_supply_authority() -> Result {
    for private in [true, false] {
        for (label, goal, text, input) in [
            ("agree", LightOff, SEPARATE, Shadow(SEPARATE)),
            ("agree_on", LightOn, ENCENDER, Shadow(ENCENDER)),
            ("opposite", LightOff, COMMA, Shadow("Nexa, prendé la luz")),
            (
                "other_room",
                LightOff,
                SEPARATE,
                Shadow("Nexa, apagá la luz del living"),
            ),
            (
                "shadow_no",
                LightOn,
                ON,
                Shadow("Nexa, por fa no prendas la luz"),
            ),
            (
                "shadow_cancel",
                LightOff,
                SPLIT,
                Shadow("Nexa, por fa apágame la luz. Cancelá."),
            ),
            ("missing", LightOn, ON, Missing),
            ("weak", LightOff, SEPARATE, Below),
            ("tie", LightOff, SPLIT, Tie),
            (
                "explicit",
                LightOff,
                "Nexa, por fa apágame la luz del living",
                OtherText,
            ),
            (
                "explicit_exclaimed",
                LightOff,
                "¡Nexa! ¡Porfa! ¡Apágame la luz de la cocina!",
                OtherText,
            ),
            (
                "bang_shadow",
                LightOn,
                "Nexa, por fa prendé la luz!",
                Shadow("Nexa, apagá la luz"),
            ),
            (
                "plural_no_grant",
                LightOff,
                "Nexa, por fa apagá las luces…",
                NoGrant,
            ),
        ] {
            assert_eq!(
                trial(label, goal, text, input, private).await?,
                Silent,
                "{label}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_second_reading_of_an_exclaimed_switch_never_triggers_a_generated_reply() -> Result {
    for private in [true, false] {
        for (text, goal, plain) in [
            ("¡Nexa! ¡Apagá la luz!", LightOff, "Nexa, apagá la luz"),
            ("¡Nexa! ¡Prendé la luz!", LightOn, "Nexa, prendé la luz"),
        ] {
            for shadow in [text, plain] {
                assert_eq!(
                    trial("exclaimed", goal, text, Shadow(shadow), private).await?,
                    Silent
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn vetoed_captures_disclose_no_text_and_never_call_the_model() -> Result {
    for private in [true, false] {
        for (label, goal, text, input) in [
            ("cut", LightOff, COMMA, Cut),
            ("continued", LightOff, SEPARATE, Continued),
            ("unknown", LightOn, ENCENDER, Unknown),
            ("secondary", LightOff, COMMA, Secondary),
            (
                "shadow_rival",
                LightOff,
                SPLIT,
                Shadow("Nexa, por fa Alexa, apágame la luz"),
            ),
            (
                "shadow_quote",
                LightOff,
                SPLIT,
                Shadow("Nexa, por fa «apágame la luz»"),
            ),
            (
                "rival",
                LightOff,
                "Nexa, por fa, Alexa, apágame la luz",
                OtherText,
            ),
            (
                "quote",
                LightOff,
                "¡Nexa! ¡Porfa! «¡Apágame la luz!»",
                OtherText,
            ),
            (
                "negated",
                LightOff,
                "¡Nexa! ¡Porfa, no me apagues la luz!",
                OtherText,
            ),
            (
                "refused",
                LightOff,
                "¡Nexa! ¡Porfa, apágame la luz! No lo hagas.",
                OtherText,
            ),
            (
                "unfinished",
                LightOff,
                "¡Nexa! ¡Porfa, apágame la luz! ¡Perdón!",
                OtherText,
            ),
            (
                "ellipsis",
                LightOn,
                "Nexa, por fa prendé la luz... digo...",
                OtherText,
            ),
        ] {
            assert_eq!(trial(label, goal, text, input, private).await?, Silent);
        }
        assert_eq!(
            trial(
                "ordinary_cancel",
                LightOff,
                "Nexa, apagá la luz. Cancelá.",
                Withdrawal,
                private
            )
            .await?,
            LocalWithdrawal
        );
    }
    Ok(())
}

// The entire instruction and its explicit withdrawal are in a single
// primary reading. Even a bare acknowledgement from a model with no
// proposed action would be ambiguous, so require the local response.
#[tokio::test]
async fn explicit_withdrawals_after_a_separated_courtesy_stay_local() -> Result {
    let mut escaped = Vec::new();
    for private in [true, false] {
        for (label, goal, text) in [
            (
                "separate_better_not",
                LightOff,
                "¡Nexa! ¡Porfa! ¡Apágame la luz! Mejor no.",
            ),
            (
                "comma_cancel",
                LightOn,
                "¡Nexa! ¡Porfa, prendé la luz! Cancelá.",
            ),
            (
                "split_cancel",
                LightOff,
                "Nexa, por fa apágame la luz. Cancelá.",
            ),
            (
                "split_better_not",
                LightOff,
                "Nexa, por fa apágame la luz. Mejor no.",
            ),
            (
                "separate_cancel_bang",
                LightOff,
                "¡Nexa! ¡Porfa! ¡Apágame la luz! ¡Cancelá!",
            ),
            (
                "split_better_ellipsis",
                LightOn,
                "Nexa, por fa prendé la luz... Mejor no.",
            ),
            (
                "repair_off",
                LightOff,
                "Nexa, apagá la luz, perdón, cancelá.",
            ),
            (
                "repair_after_period",
                LightOff,
                "Nexa, apagá la luz. Perdón, mejor no.",
            ),
            (
                "repair_exclaimed",
                LightOff,
                "Nexa, apagá la luz. ¡Perdón! Cancelá.",
            ),
            (
                "both_exclaimed",
                LightOff,
                "Nexa, apagá la luz. ¡Perdón! ¡Cancelá!",
            ),
            (
                "repair_split",
                LightOff,
                "¡Nexa! ¡Porfa! ¡Apágame la luz! Perdón. ¡Cancelá!",
            ),
            (
                "repair_on",
                LightOn,
                "Nexa, por fa prendé la luz. Digo, cancelá.",
            ),
        ] {
            let outcome = trial(label, goal, text, Withdrawal, private).await?;
            if outcome != LocalWithdrawal {
                escaped.push((label, private, outcome));
            }
        }
    }
    assert!(escaped.is_empty(), "{escaped:?}");
    Ok(())
}

#[tokio::test]
async fn a_question_quote_replacement_or_joined_suffix_is_not_a_local_withdrawal() -> Result {
    for (label, text) in [
        ("question", "Nexa, apagá la luz. ¡Perdón! ¿Cancelá?"),
        ("quote", "Nexa, «apagá la luz». ¡Perdón! Cancelá."),
        ("replacement", "Nexa, apagá la luz. ¡Perdón! La del living."),
        ("joined", "Nexa, apagá la luz¡Perdón! Cancelá."),
        (
            "unbalanced",
            "Nexa, por fa apagá la luz. ¡Perdón, ¡Cancelá!",
        ),
    ] {
        // Offer a switch even for an unrelated turn. A full replacement
        // asks for a fresh request without consulting the model.
        let outcome = trial(label, LightOff, text, OtherText, false).await?;
        if label == "replacement" {
            assert_eq!(outcome, LocalRepair);
        } else {
            assert!(matches!(outcome, Silent | Model), "{label}: {outcome:?}");
        }
    }
    Ok(())
}
