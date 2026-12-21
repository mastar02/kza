//! PA189. Change only the space after the comma in a fresh local OFF.
use super::*;
use v1::CommandTailState as Tail;

const SPACED: &str = "Nexa, apagá la luz.";
const COMPACT: &str = "Nexa,apagá la luz.";
const VETO_PROBES: [(&str, &str, Option<&str>); 5] = [
    ("command", COMPACT, None),
    ("spaced", SPACED, Some(SPACED)),
    ("primary", COMPACT, Some(SPACED)),
    ("verifier", SPACED, Some(COMPACT)),
    ("compact", COMPACT, Some(COMPACT)),
];

#[tokio::test]
async fn each_command_and_the_spaced_pair_turn_off_only_the_desk_lamp() -> Result {
    for (first, second) in [(SPACED, None), (COMPACT, None), (SPACED, Some(SPACED))] {
        assert!(probe(first, second, Some(Goal::Off)).await?);
    }
    Ok(())
}

#[tokio::test]
async fn the_same_pair_keeps_one_confirmed_off_without_the_space_in_either_reader() -> Result {
    let mut missed = vec![];
    for (side, first, second) in [
        ("primary", COMPACT, SPACED),
        ("verifier", SPACED, COMPACT),
        ("both", COMPACT, COMPACT),
    ] {
        if !probe(first, Some(second), Some(Goal::Off)).await? {
            missed.push(side);
        }
    }
    assert!(missed.is_empty(), "outside_pattern: {missed:?}");
    Ok(())
}

#[tokio::test]
async fn compact_pairs_cannot_supply_an_order_or_override_a_disagreement() -> Result {
    let question = "Nexa,apagá la luz?";
    let negation = "Nexa,no apagues la luz.";
    let quote = "Nexa,«apagá la luz».";
    let other_room = "Nexa,apagá la luz del living.";
    let alias = "Nexia,apagá la luz.";
    let rival = "Nexa,Alexa, apagá la luz.";
    for (first, second, gate) in [
        (COMPACT, question, "outside_pattern"),
        ("Nexa,¿apagá la luz?", COMPACT, "outside_pattern"),
        (question, question, "outside_pattern"),
        (other_room, other_room, "outside_pattern"),
        (negation, negation, "insufficient_evidence"),
        (negation, COMPACT, "tokens_disagree"),
        (COMPACT, "Nexa,apagá la luz, mejor no.", "tokens_disagree"),
        (COMPACT, "Nexa,prendé la luz.", "tokens_disagree"),
        (COMPACT, other_room, "tokens_disagree"),
        (quote, quote, "missing_name"),
        (alias, alias, "missing_name"),
        (rival, rival, "missing_name"),
        // Folding alone would make this a corroborated name.
        ("Néxa,apagá la luz.", COMPACT, "missing_name"),
        (COMPACT, "Néxa,apagá la luz.", "outside_pattern"),
    ] {
        // The ordinary spaced control must hit the same gate. A shared
        // outside_pattern code alone cannot distinguish two syntax vetoes.
        let a = first.replacen(',', ", ", 1);
        let b = second.replacen(',', ", ", 1);
        for (one, two) in [(a.as_str(), b.as_str()), (first, second)] {
            let (h, ha, events, row) = capture_probe(one, Some(two), false, Tail::Quiet).await?;
            assert_eq!(row["admitted"], false, "{one} / {two}");
            assert_eq!(row["reason"], "unverified_multi_rate_wake", "{one} / {two}");
            assert_eq!(row["multi_rate_gate"], gate, "{one} / {two}");
            assert!(h.tail.requests.lock().await.is_empty());
            check_unchanged(h, ha, events).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_cut_vetoes_the_compact_switch_before_the_tail_check() -> Result {
    for (mode, first, second) in VETO_PROBES {
        let (h, ha, events, row) = capture_probe(first, second, true, Tail::Quiet).await?;
        assert_eq!(row["admitted"], false, "{mode}");
        assert_eq!(row["reason"], "preceding_speech_cut", "{mode}");
        assert!(h.tail.requests.lock().await.is_empty());
        check_unchanged(h, ha, events).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_compact_switch_still_requires_the_same_quiet_tail() -> Result {
    // A pattern miss is not evidence that the end-of-speech veto ran.
    let mut missed = vec![];
    for (tail, reason) in [
        (Tail::Unspecified, "speech_tail_unavailable"),
        (Tail::Continued, "speech_continued"),
    ] {
        for (mode, first, second) in VETO_PROBES {
            let (h, ha, events, row) = capture_probe(first, second, false, tail).await?;
            assert_eq!(row["admitted"], false);
            let queries = h.tail.requests.lock().await.clone();
            if row["reason"] != reason {
                missed.push((
                    tail,
                    mode,
                    row["reason"].clone(),
                    row["multi_rate_gate"].clone(),
                    queries.len(),
                ));
            } else {
                assert_eq!(row["multi_rate_gate"], json!(second.map(|_| "matched")));
                assert_eq!(
                    queries,
                    [v1::WaitForCommandTailRequest {
                        utterance_id: "probe".into(),
                        room_id: "escritorio".into(),
                        capture_epoch: 7,
                    }]
                );
            }
            check_unchanged(h, ha, events).await?;
        }
    }
    assert!(missed.is_empty(), "tail not reached: {missed:?}");
    Ok(())
}
