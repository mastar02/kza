//! VF141-I. Keep the words of an already supported local switch intact.
//! Only the punctuation of the address or the enclosing exclamation changes.
use super::{Goal, Result, probe};

const PAIRS: [(&str, &str, &str); 3] = [
    (
        "terminal",
        "Nexa, apagá la luz por favor.",
        "Nexa… apagá la luz por favor.",
    ),
    (
        "opening",
        "Nexa, por favor, apagá la luz.",
        "Nexa… por favor, apagá la luz.",
    ),
    ("clitic", "Nexa, apagame la luz.", "¡Nexa, apagame la luz!"),
];

#[tokio::test]
async fn ordinary_pair_and_single_primary_ground_each_polite_off() -> Result {
    for (form, plain, marked) in PAIRS {
        assert!(probe(plain, Some(plain), Some(Goal::Off)).await?, "{form}");
        assert!(probe(marked, None, Some(Goal::Off)).await?, "{form}");
    }
    Ok(())
}

#[tokio::test]
async fn marking_the_address_in_either_reader_preserves_one_local_off() -> Result {
    let mut missed = Vec::new();
    for (form, plain, marked) in PAIRS {
        for (side, a, b) in [
            ("both", marked, marked),
            ("first", marked, plain),
            ("second", plain, marked),
        ] {
            if !probe(a, Some(b), Some(Goal::Off)).await? {
                missed.push((form, side));
            }
        }
    }
    assert!(missed.is_empty(), "{} denied: {missed:?}", missed.len());
    Ok(())
}

#[tokio::test]
async fn a_marked_polite_pair_never_repairs_a_question_quote_retraction_or_target() -> Result {
    for (request, veto) in [
        ("¡Nexa, apagame la luz!", "¿Nexa, apagame la luz?"),
        ("¡Nexa, apagame la luz!", "Nexa… «apagame la luz»."),
        ("¡Nexa, apagame la luz!", "Nexa… apagame la luz, me dijo."),
        ("¡Nexa, apagame la luz!", "Nexa… apagame la luz del living."),
        (
            "Nexa… apagá la luz por favor.",
            "Nexa… apagá la luz por favor. Mejor no.",
        ),
        (
            "Nexa… apagá la luz por favor.",
            "Nexa… apagá la luz por favor?",
        ),
        (
            "Nexa… apagá la luz por favor.",
            "Nexa… apagá la luz por favor, mejor no.",
        ),
        (
            "Nexa… por favor, apagá la luz.",
            "Nexa… por favor, no, apagá la luz.",
        ),
        (
            "Nexa… por favor, apagá la luz.",
            "Nexa… por favor, apagá la luz, mejor no.",
        ),
        (
            "Nexa… por favor, apagá la luz.",
            "Nexa… por favor, apagá, la luz.",
        ),
        (
            "Nexa… por favor, apagá la luz.",
            "Nexa… ¿por favor, apagá la luz?",
        ),
        (
            "Nexa… por favor, apagá la luz.",
            "Nexa… por, favor, apagá la luz.",
        ),
        (
            "Nexa… por favor, apagá la luz.",
            "Nexa… por favor, apagá la luz, por favor.",
        ),
        ("Nexa, apagá la luz.", "Nexa… apagá, la luz."),
        ("Nexa, apagá la luz.", "Nexa… no, apagá la luz."),
    ] {
        for (a, b) in [(veto, veto), (veto, request), (request, veto)] {
            assert!(!probe(a, Some(b), None).await?);
        }
    }
    let on = "Nexa… por favor, prendé la luz.";
    let off = "Nexa… por favor, apagá la luz.";
    for (a, b) in [(on, off), (off, on)] {
        assert!(!probe(a, Some(b), None).await?);
    }
    Ok(())
}
