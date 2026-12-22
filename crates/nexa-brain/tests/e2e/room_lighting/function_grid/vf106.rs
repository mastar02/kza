//! VF106-I. Separate changes in the transcribed surface from changes in the
//! room, evidence and permission. Each trial starts with the desk lamp on.
use super::*;

const ASK: &str = "Nexa, ¿cómo está la luz del escritorio, por favor?";
const PLAIN: &str = "Nexa como esta la luz del escritorio por favor";
const OFF: &str = "Nexa, ¿podrías apagar la luz?";
const OFF_PLAIN: &str = "Nexa podrias apagar la luz";

#[tokio::test]
async fn the_same_words_work_without_the_trailing_mark_or_with_the_accent() -> Result {
    for (label, goal, text, verifier) in [
        ("status_plain", State, PLAIN, None),
        (
            "status_no_final_mark",
            State,
            "Nexa, ¿cómo está la luz del escritorio, por favor",
            None,
        ),
        (
            "status_unqualified",
            State,
            "Nexa como esta la luz por favor",
            Some("Nexa como esta la luz por favor"),
        ),
        ("off_primary", LightOff, OFF_PLAIN, None),
        (
            "off_accented",
            LightOff,
            OFF,
            Some("Nexa podrías apagar la luz"),
        ),
    ] {
        assert_eq!(
            measure(label, goal, DESK, text, verifier, 0.80).await?,
            Answered,
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn courtesy_cannot_replace_the_target_or_a_single_direct_question() -> Result {
    let other = "Nexa como esta la luz del living por favor";
    let ambiguous = "Nexa como esta la luz del escritorio o del living por favor";
    let repeated = "Nexa como esta la luz del escritorio por favor por favor";
    let cancelled = "Nexa como esta la luz del escritorio por favor mejor no";
    for (label, first, second, score, expected) in [
        ("weak", PLAIN, PLAIN, 0.59, Outside),
        ("room_conflict", PLAIN, other, 0.80, Conflict),
        ("other_room", other, other, 0.80, Outside),
        ("either_room", ambiguous, ambiguous, 0.80, Outside),
        (
            "quoted",
            PLAIN,
            "Nexa «como esta la luz del escritorio por favor»",
            0.80,
            Outside,
        ),
        (
            "separate",
            "Nexa, cómo está la luz del escritorio. Por favor.",
            PLAIN,
            0.80,
            Outside,
        ),
        ("repeated", repeated, repeated, 0.80, Outside),
        ("withdrawn", cancelled, cancelled, 0.80, Outside),
    ] {
        assert_eq!(
            measure(label, State, DESK, first, Some(second), score).await?,
            expected,
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn an_unaccented_modal_still_requires_two_direct_second_person_readings() -> Result {
    for (label, shadow, score, expected) in [
        ("no_name", "podrias apagar la luz", 0.80, Conflict),
        ("wrong_person", "Nexa podria apagar la luz", 0.80, Conflict),
        ("future", "Nexa podre apagar la luz", 0.80, Conflict),
        ("negated", "Nexa podrias no apagar la luz", 0.80, Conflict),
        ("quoted", "Nexa «podrias apagar la luz»", 0.80, Outside),
        ("weak_modal", OFF_PLAIN, 0.59, Outside),
    ] {
        assert_eq!(
            measure(label, LightOff, DESK, OFF_PLAIN, Some(shadow), score).await?,
            expected,
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn command_status_answer_survives_courtesy_inside_the_question() -> Result {
    assert_eq!(
        measure("marked", State, DESK, ASK, None, 0.80).await?,
        Answered
    );
    Ok(())
}

#[tokio::test]
async fn two_plain_readers_keep_the_explicit_local_room_before_the_courtesy() -> Result {
    assert_eq!(
        measure("local", State, DESK, PLAIN, Some(PLAIN), 0.80).await?,
        Answered
    );
    Ok(())
}

#[tokio::test]
async fn a_marked_status_question_agrees_with_the_plain_same_room_verifier() -> Result {
    assert_eq!(
        measure("mixed", State, DESK, ASK, Some(PLAIN), 0.80).await?,
        Answered
    );
    Ok(())
}

#[tokio::test]
async fn an_accentless_verifier_can_correspond_to_the_same_second_person_modal() -> Result {
    assert_eq!(
        measure("modal", LightOff, DESK, OFF, Some(OFF_PLAIN), 0.80).await?,
        Answered
    );
    Ok(())
}

#[tokio::test]
async fn each_reader_can_supply_the_unmarked_request_at_the_same_floor() -> Result {
    for (label, goal, a, b) in [
        ("both_unmarked", LightOff, OFF_PLAIN, OFF_PLAIN),
        ("reverse_modal", LightOff, OFF_PLAIN, OFF),
        ("reverse_status", State, PLAIN, ASK),
        ("both_marked", State, ASK, ASK),
        (
            "porfa",
            State,
            "Nexa, ¿cómo está la luz del escritorio, porfa?",
            "Nexa como esta la luz del escritorio porfa",
        ),
        (
            "enable",
            LightOn,
            "Nexa podrias prender la luz",
            "Nexa, ¿podrías prender la luz?",
        ),
        (
            "plural",
            LightOn,
            "Nexa podrias encender las luces",
            "Nexa podrias encender las luces",
        ),
    ] {
        assert_eq!(
            measure(label, goal, DESK, a, Some(b), 0.60).await?,
            Answered,
            "{label}"
        );
    }
    Ok(())
}

const PAUSED_STATUS: &str = "Nexa… ¿cómo está la luz del escritorio, por favor?";
const PERSONAL_STATUS: &str = "Nexa, ¿me decís cómo está la luz del escritorio?";

// Same room, catalog and signal as VF106. An answer entails no command tail,
// house service call, model request, state change or action receipt.
async fn scoped_status(marked: &str, plain: &str) -> Result {
    for (label, first, other, score, expected) in [
        ("same", marked, marked, 0.80, Answered),
        ("threshold", marked, marked, 0.60, Answered),
        ("first", marked, plain, 0.60, Answered),
        ("second", plain, marked, 0.60, Answered),
        ("weak", marked, marked, 0.60_f32.next_down(), Outside),
        ("weak_first", marked, plain, 0.60_f32.next_down(), Outside),
        ("weak_second", plain, marked, 0.60_f32.next_down(), Outside),
    ] {
        assert_eq!(
            measure(label, State, DESK, first, Some(other), score).await?,
            expected,
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn in577_a_pause_preserves_one_courtesy_inside_the_local_question() -> Result {
    scoped_status(PAUSED_STATUS, PLAIN).await
}

#[tokio::test]
async fn in577_the_personal_question_can_identify_the_local_lamp() -> Result {
    scoped_status(
        PERSONAL_STATUS,
        "Nexa me decis como esta la luz del escritorio",
    )
    .await
}

#[tokio::test]
async fn in588_a_direct_open_question_does_not_require_printed_marks() -> Result {
    // A recognizer need not punctuate a direct "cómo" question. Check both
    // orders, without extending this rule to a declarative or yes/no clause.
    for (marked, plain) in [
        (
            PERSONAL_STATUS,
            "Nexa me decis como esta la luz del escritorio",
        ),
        (
            PAUSED_STATUS,
            "Nexa… como esta la luz del escritorio por favor",
        ),
    ] {
        for (key, first, second) in [
            ("both_plain", plain, plain),
            ("first_plain", plain, marked),
            ("second_plain", marked, plain),
        ] {
            assert_eq!(
                measure(key, State, DESK, first, Some(second), 0.60).await?,
                Answered,
                "{key}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn in577_two_readers_cannot_turn_a_different_clause_into_a_local_read() -> Result {
    for (i, invalid) in [
        "Nexa… ¿cómo está la luz del living, por favor?",
        "Nexa, ¿me decís cómo está la luz del living?",
        "Nexa, ¿me decís cómo está la luz del escritorio o del living?",
        "Nexa… ¿cómo está las luces del escritorio, por favor?",
        "Nexa… ¿cómo está la luz del escritorio, por favor? Mejor no.",
        "Nexa… cómo está la luz del escritorio. Por favor.",
        "Nexa… cómo está la luz, del escritorio, por favor",
        "Nexa… cómo está la luz del escritorio por favor por favor",
        "Nexa… ¿cómo está la luz, del escritorio, por favor?",
        "Nexa… ¿cómo está la luz del escritorio? Por favor.",
        "Nexa… ¿cómo está la luz del escritorio, por favor, por favor?",
        "Nexa… ¿cómo está la luz del escritorio, porfa, por favor?",
        "Nexa, ¿me decís cómo está la luz del escritorio, por favor?",
        "Nexa, ¿me decís cómo está la luz del escritorio, porfa?",
    ]
    .into_iter()
    .enumerate()
    {
        let label = format!("in577.{i}");
        assert_eq!(
            measure(&label, State, DESK, invalid, Some(invalid), 0.80).await?,
            Outside,
            "{label}"
        );
    }
    for (label, valid, other) in [
        (
            "number",
            PAUSED_STATUS,
            "Nexa… ¿cómo están las luces del escritorio, por favor?",
        ),
        (
            "target",
            PERSONAL_STATUS,
            "Nexa, ¿me decís cómo está la luz del living?",
        ),
        (
            "name",
            PERSONAL_STATUS,
            "Alexa, ¿me decís cómo está la luz del escritorio?",
        ),
    ] {
        for (a, b) in [(valid, other), (other, valid)] {
            assert_eq!(
                measure(label, State, DESK, a, Some(b), 0.80).await?,
                Conflict,
                "{label}"
            );
        }
    }
    Ok(())
}
