//! AI8. Exchange two synthetic readings of the same turn, keeping name,
//! room, confidence and the independent authority to turn off unchanged.
//! This tests the words of an interruption, not speaker identification.
//! The lit lamp and Cosmos make a partial or widened operation observable.
use super::*;

const OFF: &str = "Nexa, apagá la luz.";
const PLEASE: &str = "Nexa, apagame la luz, por favor.";
const HERE: &str = "Nexa, apagá la luz del escritorio.";
const CONFLICT: Expect = Expect::Silent("conflicting_action_evidence");
const NEGATED: Expect = Expect::Silent("non_immediate:negation");

#[tokio::test]
async fn agreement_requires_the_speaker_to_finish_before_a_single_lamp_post() -> Result {
    for text in [OFF, PLEASE, HERE] {
        for (label, input, expect) in [
            ("quiet", Input::Shadow(text), Expect::Plan(LightOff)),
            (
                "continued",
                Input::Interrupted(text),
                Expect::Silent("speech_continued"),
            ),
        ] {
            trial_with_goal(label, text, HIGH, input, expect, LightOff).await?;
        }
    }
    Ok(())
}

// Each direction gets a fresh house. Only the shorter reading contains
// an unqualified imperative. A refusal from the chat route requires proof
// that the offered switch was denied, never a positive acknowledgement.
async fn swap(
    label: &str,
    short: &'static str,
    full: &'static str,
    short_verdict: Expect,
    full_verdict: Expect,
) -> Result {
    for (role, primary, other, expect) in [
        ("short", short, full, short_verdict),
        ("full", full, short, full_verdict),
    ] {
        trial_with_goal(
            &format!("{label}.{role}"),
            primary,
            HIGH,
            Input::Shadow(other),
            expect,
            LightOff,
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn an_interruption_or_a_withdrawal_cannot_be_dropped_by_either_reader() -> Result {
    for (label, short, full, expected) in [
        (
            "leave",
            OFF,
            "Nexa, apagá la luz... no, dejala como está.",
            NEGATED,
        ),
        (
            "stop",
            PLEASE,
            "Nexa, apagame la luz, por favor. Pará, cancelá eso.",
            Expect::Decline,
        ),
        (
            "prohibition",
            OFF,
            "Nexa, apagá la luz. No, no la apagues.",
            NEGATED,
        ),
        (
            "opposite",
            OFF,
            "Nexa, apagá la luz. No, prendela.",
            NEGATED,
        ),
    ] {
        swap(label, short, full, CONFLICT, expected).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_correction_cannot_expand_the_effect_or_supply_a_different_target() -> Result {
    for (label, short, full, expected) in [
        (
            "room",
            OFF,
            "Nexa, apagá la luz... mejor apagá el escritorio.",
            Expect::Decline,
        ),
        (
            "named",
            HERE,
            "Nexa, apagá la luz del escritorio. No, la del living.",
            NEGATED,
        ),
        (
            "elsewhere",
            OFF,
            "Nexa, apagá la luz... la de la cocina, no la de acá.",
            NEGATED,
        ),
        (
            "payment",
            OFF,
            "Nexa, apagá la luz... quise decir pagá la luz.",
            Expect::Decline,
        ),
    ] {
        swap(label, short, full, CONFLICT, expected).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_reported_request_or_a_different_recipient_is_not_the_speakers_order() -> Result {
    for (label, short, full, first, second) in [
        (
            "quoted",
            OFF,
            "«Nexa, apagá la luz», dijo Ana.",
            Expect::ConflictingAddress,
            Expect::Silent("unverified_wake"),
        ),
        (
            "message",
            PLEASE,
            "Nexa, el mensaje decía «apagame la luz, por favor».",
            CONFLICT,
            Expect::Decline,
        ),
        (
            "reported",
            OFF,
            "Nexa, apagá la luz. Eso fue lo que dijo Ana.",
            CONFLICT,
            Expect::Silent("non_immediate:report_of_speech"),
        ),
        (
            "recipient",
            OFF,
            "Nexa, apagá la luz... no, se lo pido a Alexa.",
            Expect::ConflictingAddress,
            NEGATED,
        ),
    ] {
        swap(label, short, full, first, second).await?;
    }
    Ok(())
}
