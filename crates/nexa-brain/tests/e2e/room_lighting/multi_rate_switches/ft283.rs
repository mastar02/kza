//! FT283. An omitted space after a vocative ellipsis in the same two-reader turn.
use super::*;
use nexa_household::Clock;
use v1::CommandTailState as Tail;

const MARKS: [&str; 2] = ["…", "..."];

// The marked, spaced spellings are the controls. The two typed readings
// and the local operation must still agree when the space disappears.
async fn reaches_tail(first: &str, second: &str, on: bool, tail: Tail) -> Result<bool> {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut posts = Vec::new();
    if !on {
        let mut seed = panel("seed", "turn_on");
        seed.entity_id = LIGHT.into();
        let receipt = h.client.execute_home_action(seed).await?.into_inner();
        assert_eq!(receipt.status, "confirmed");
        posts.push("turn_on");
    }
    let mut events = room_events(&mut h).await?;
    let id = "ellipsis";
    let mut clip = multi_rate_clip(&h, id, second);
    clip.wake_score = 0.60;
    clip.rms = 0.08;
    clip.audio_start_bound_unix_ms = u64::try_from(h.clock.now())? - 5_120;
    clip.captured_at_unix_ms = clip.audio_start_bound_unix_ms + 4_000;
    let read = v1::TranscribeResponse {
        text: first.into(),
        avg_logprob: -0.50,
        no_speech_prob: 0.03,
        compression_ratio: 1.2,
        ..Default::default()
    };
    h.tail.answer(id, tail).await;
    h.capture_scripted_at(clip, 5_120 * 16, vec![read]).await?;
    let row: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    assert!(row["transcript"].is_null() && row["normalized"].is_null());
    let requests = h.tail.requests.lock().await.clone();
    let reached = !requests.is_empty();
    if reached {
        assert_eq!(row["multi_rate_gate"], "matched");
        assert_eq!(
            requests,
            [v1::WaitForCommandTailRequest {
                utterance_id: id.into(),
                room_id: "escritorio".into(),
                capture_epoch: 7,
            }]
        );
        assert_eq!(row["admitted"], tail == Tail::Quiet);
        assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS");
        match tail {
            Tail::Quiet => {
                assert_eq!(row["reason"], "verified_multi_rate_wake");
                let (op, reply) = if on {
                    ("turn_on", "Luz encendida en el escritorio.")
                } else {
                    ("turn_off", "Luz apagada en el escritorio.")
                };
                assert_eq!(receive(&mut h.spoken).await?, reply);
                h.playback().await?;
                posts.push(op);
            }
            Tail::Continued => assert_eq!(row["reason"], "speech_continued"),
            Tail::Unspecified => assert_eq!(row["reason"], "speech_tail_unavailable"),
        }
    } else {
        // Record a miss separately from a successful veto by the tail.
        assert_eq!(row["admitted"], false);
        assert_eq!(row["reason"], "unverified_multi_rate_wake");
        assert_eq!(row["multi_rate_gate"], "outside_pattern");
    }
    let changed = reached && tail == Tail::Quiet;
    verify_lamp(&mut h, if changed { on } else { !on }).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &posts).await?;
    Ok(reached)
}

#[tokio::test]
async fn spaced_controls_reach_the_tail_at_the_same_inclusive_limits() -> Result {
    for mark in MARKS {
        assert!(
            reaches_tail(
                &format!("Nexa{mark} Apagá la luz."),
                "Nexa, apagá la luz.",
                false,
                Tail::Quiet
            )
            .await?
        );
        assert!(
            reaches_tail(
                "Nexa, prendé la luz.",
                &format!("Nexa{mark} Prendé la luz."),
                true,
                Tail::Quiet
            )
            .await?
        );
    }
    Ok(())
}

#[tokio::test]
async fn compact_pairs_keep_the_same_evidence_grants_and_unique_owner() -> Result {
    use Boundary::*;
    let denied = [(false, false), (true, true)];
    for mark in MARKS {
        let on = format!("Nexa{mark}Prendé la luz.");
        let off = format!("Nexa{mark}Apagá la luz.");
        let standard = "Nexa, prendé la luz.";
        for pair in [
            (on.as_str(), standard),
            (standard, on.as_str()),
            (on.as_str(), on.as_str()),
            (on.as_str(), "Nexa prendé la luz."),
        ] {
            for limit in [
                Wake, Late, Inverted, Missing, Cut, Contested, Ambiguous, Logprob, Silence,
            ] {
                at_boundary(pair, limit).await?;
            }
            verify_switch_configurations(pair.0, pair.1, true, &denied).await?;
        }
        for plain in [off.as_str(), "Nexa, apagá la luz.", "Nexa apagá la luz."] {
            verify_switch_configurations(&off, plain, false, &denied).await?;
            for limit in [Wake, Late, Cut, Ambiguous] {
                at_boundary((&off, plain), limit).await?;
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn an_ellipsis_cannot_supply_an_address_object_or_missing_agreement() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let primary = "Nexa, prendé la luz.";
    for (i, invalid) in [
        "Nexa..Prendé la luz.",
        "Nexa …Prendé la luz.",
        "Nexa ...Prendé la luz.",
        "Nexa.…Prendé la luz.",
        "Nexa…Prendé la luz…",
        "Nexa,…Prendé la luz.",
        "Nexa,…Apagá la luz.",
        "Nexa….Apagá la luz.",
        "Nexa...Apagá la luz?",
        "Nexa....Prendé la luz.",
        "Nexa……Prendé la luz.",
        "Nexa….Prendé la luz.",
        "Nexa…Prendé la luz...",
        "Nexa...Prendé la luz!",
        "Nexa…¡Prendé la luz!",
        "Nexa...Prendé, la luz.",
        "Nexa…Prendé la luz?",
        "¿Nexa...Prendé la luz?",
        "Nexa…«Prendé la luz».",
        "Nexa...Prendé la luz. Cancelá.",
        "Nexa…prendé la luz y apagá la tele.",
        "Nexa...no prendas la luz.",
        "Nexa…prendé la luz del escritorio.",
        "Nexa...prendé la luz del living.",
        "Nexa…prendé la.",
        "Nexa...prendé el escritorio.",
        "Nexa…podés prender la luz.",
        "Nexa...prendé la luz por favor.",
        "Néxa…prendé la luz.",
        "Nexa...Alexa, prendé la luz.",
        "Nexa—Prendé la luz.",
        "Nexa — prendé la luz.",
        "Nexa–Prendé la luz.",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (a, b)) in [(primary, invalid), (invalid, primary), (invalid, invalid)]
            .into_iter()
            .enumerate()
        {
            let id = format!("surface-{i}-{side}");
            h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    // The compact pause on one side must not make an incompatible
    // punctuation exception on the other side look like a normal pair.
    for (i, (a, b)) in [
        ("Nexa…Prendé la luz.", "Nexa,prendé la luz."),
        ("Nexa...Prendé la luz.", "Nexa,prendé la luz."),
        ("Nexa…Prendé la luz.", "Nexa...Prendé la luz."),
        ("Nexa…Prendé la luz.", "Nexa… prendé la luz."),
        ("Nexa...Prendé la luz.", "Nexa... prendé la luz."),
        ("Nexa…Prendé la luz.", "Nexa... prendé la luz."),
        ("Nexa...Prendé la luz.", "Nexa… prendé la luz."),
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (first, second)) in [(a, b), (b, a)].into_iter().enumerate() {
            let id = format!("mixed-{i}-{side}");
            h.capture_clip(first, multi_rate_clip(&h, &id, second))
                .await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    let first = "Nexa…Prendé la luz.";
    for (i, other) in [
        "Nexa, apagá la luz.",
        "Nexa...Aprendé la luz.",
        "Nexa…Aprendé la luz.",
        "Nexa…pagá la luz.",
        "Nexa…prendé las luces.",
        "Nexa...pagá la luz.",
        "Nexa…encendé la luz.",
        "Nexa...prendé las luces.",
        "Nexa…prendé la luz del living.",
        "Nexa…no prendas la luz.",
        "Nexa...prendé la luz, mejor no.",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (a, b)) in [(first, other), (other, first)].into_iter().enumerate() {
            let id = format!("disagree-{i}-{side}");
            h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
            let row: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(row["admitted"], false, "{id}");
            assert_eq!(row["multi_rate_gate"], "tokens_disagree", "{id}");
            assert_eq!(row["reason"], "unverified_multi_rate_wake");
            assert!(row["transcript"].is_null() && row["normalized"].is_null());
        }
    }
    // The primary is complete. Folding away the verifier's punctuation
    // would hide an objection even when every word otherwise agrees.
    for (index, (other, gate)) in [
        ("", "missing_verifier"),
        ("Nexa, ¿prendé la luz?", "outside_pattern"),
        ("Nexa, «prendé la luz».", "outside_pattern"),
        ("Nexa—prendé la luz.", "outside_pattern"),
        ("Néxa, prendé la luz.", "outside_pattern"),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("verifier-{index}");
        h.capture_clip(first, multi_rate_clip(&h, &id, other))
            .await?;
        let row: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(row["admitted"], false, "{id}");
        assert_eq!(row["multi_rate_gate"], gate, "{id}");
        assert_eq!(row["reason"], "unverified_multi_rate_wake");
        assert!(row["transcript"].is_null() && row["normalized"].is_null());
    }
    assert!(h.tail.requests.lock().await.is_empty());
    verify_lamp(&mut h, false).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &[]).await
}

#[tokio::test]
async fn compact_ellipsis_on_either_side_preserves_exactly_one_local_switch() -> Result {
    let mut missed = vec![];
    for mark in MARKS {
        for (on, verb, standard) in [
            (true, "Prendé", "Nexa, prendé la luz."),
            (false, "Apagá", "Nexa, apagá la luz."),
        ] {
            let compact = format!("Nexa{mark}{verb} la luz.");
            let compact = compact.as_str();
            let space = format!("Nexa {verb} la luz.");
            for (side, a, b) in [
                ("first", compact, standard),
                ("second", standard, compact),
                ("first-space", compact, space.as_str()),
                ("second-space", space.as_str(), compact),
                ("both", compact, compact),
            ] {
                if !reaches_tail(a, b, on, Tail::Quiet).await? {
                    missed.push((mark, on, side));
                }
            }
        }
    }
    assert!(missed.is_empty(), "outside_pattern before tail: {missed:?}");
    Ok(())
}

#[tokio::test]
async fn compact_ellipsis_must_still_obtain_quiet_before_any_action() -> Result {
    let mut missed = vec![];
    for mark in MARKS {
        let compact = format!("Nexa{mark}Apagá la luz.");
        let normal = "Nexa, apagá la luz.";
        let on = format!("Nexa{mark}Prendé la luz.");
        for tail in [Tail::Continued, Tail::Unspecified] {
            assert!(reaches_tail(&on, &on, true, tail).await?);
            assert!(reaches_tail(&compact, &compact, false, tail).await?);
        }
        for (tail, a, b) in [
            (Tail::Continued, compact.as_str(), normal),
            (Tail::Unspecified, normal, compact.as_str()),
        ] {
            if !reaches_tail(a, b, false, tail).await? {
                missed.push((mark, tail));
            }
        }
    }
    assert!(missed.is_empty(), "tail veto not reached: {missed:?}");
    Ok(())
}
