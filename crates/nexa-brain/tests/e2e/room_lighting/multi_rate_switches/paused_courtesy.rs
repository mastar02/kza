//! VF142. Only the vocative pause may differ from an ordinary corroborated switch.
use super::*;

#[path = "ft283.rs"]
mod ft283;

const CLITIC: (&str, &str) = ("Nexa… prendeme la luz.", "Nexa préndeme la luz");
const POLITE: (&str, &str) = (
    "Nexa, prendé las luces, por favor.",
    "Nexa... prende las luces por favor",
);
const BOTH: (&str, &str) = (
    "Nexa… por favor, préndeme la luz.",
    "Nexa... por favor prendeme la luz.",
);
const OFF: (&str, &str) = (
    "Nexa, apagame las luces, porfa.",
    "Nexa… apágame las luces porfa",
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundary {
    Inclusive,
    Wake,
    HighWake,
    InvalidWake,
    LowCompression,
    HighCompression,
    InvalidCompression,
    MinCompression,
    UpperLimits,
    Logprob,
    Silence,
    Late,
    Missing,
    Inverted,
    Cut,
    Contested,
    Ambiguous,
    Zero,
    Negative,
    NonFinite,
    Infinite,
    ExcessRms,
}

async fn at_boundary((primary, second): (&str, &str), boundary: Boundary) -> Result {
    use Boundary::*;
    use nexa_household::Clock;

    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let id = format!("limit-{boundary:?}");
    // As in FT57-L, keep the 64-frame crop fixed and place the wake at
    // the inclusive 4 s boundary. capture_scripted would reset both clocks.
    let start = u64::try_from(h.clock.now())? - 5_120;
    let mut clip = multi_rate_clip(&h, &id, second);
    clip.captured_at_unix_ms = start + 4_000;
    clip.audio_start_bound_unix_ms = start;
    clip.wake_score = 0.60;
    clip.rms = 0.08;
    let mut read = v1::TranscribeResponse {
        text: primary.into(),
        avg_logprob: -0.50,
        no_speech_prob: 0.03,
        compression_ratio: 1.2,
        ..Default::default()
    };
    match boundary {
        Inclusive => {}
        Wake => clip.wake_score = clip.wake_score.next_down(),
        HighWake => clip.wake_score = 1.0_f32.next_up(),
        InvalidWake => clip.wake_score = f32::NAN,
        LowCompression => read.compression_ratio = 0.1_f32.next_down(),
        HighCompression => read.compression_ratio = 2.0_f32.next_up(),
        InvalidCompression => read.compression_ratio = f32::NAN,
        MinCompression => read.compression_ratio = 0.1,
        UpperLimits => {
            clip.wake_score = 1.0;
            read.compression_ratio = 2.0;
            clip.rms = 1.0;
        }
        Logprob => read.avg_logprob = read.avg_logprob.next_down(),
        Silence => read.no_speech_prob = read.no_speech_prob.next_up(),
        Late => clip.captured_at_unix_ms += 1,
        Missing => clip.audio_start_bound_unix_ms = 0,
        Inverted => clip.audio_start_bound_unix_ms = clip.captured_at_unix_ms + 1,
        Cut => clip.leading_speech_cut = true,
        Contested => clip.uncontested_wake = false,
        Ambiguous => clip.ambiguous_source = true,
        Zero => clip.rms = 0.0,
        Negative => clip.rms = -0.1,
        NonFinite => clip.rms = f32::NAN,
        Infinite => clip.rms = f32::INFINITY,
        ExcessRms => clip.rms = 1.0_f32.next_up(),
    }
    h.capture_scripted_at(clip, 5_120 * 16, vec![read]).await?;
    let accepted = matches!(boundary, Inclusive | MinCompression | UpperLimits);
    verify_turn(&mut events, &id, accepted).await?;
    assert_eq!(
        h.tail.requests.lock().await.len(),
        usize::from(accepted),
        "{id}"
    );
    let expected: &[&str] = if accepted {
        assert_eq!(
            receive(&mut h.spoken).await?,
            "Luz encendida en el escritorio."
        );
        h.playback().await?;
        verify_lamp(&mut h, true).await?;
        &["turn_on"]
    } else {
        &[]
    };
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, expected).await
}

#[tokio::test]
async fn ordinary_readings_reach_the_same_inclusive_limits() -> Result {
    at_boundary(("Nexa, prendeme la luz.", CLITIC.1), Boundary::Inclusive).await?;
    at_boundary(
        (POLITE.0, "Nexa, prende las luces por favor"),
        Boundary::Inclusive,
    )
    .await
}

#[tokio::test]
async fn primary_pause_keeps_the_clitic_at_the_inclusive_limits() -> Result {
    at_boundary(CLITIC, Boundary::Inclusive).await
}

#[tokio::test]
async fn verifier_pause_keeps_the_terminal_courtesy_at_the_inclusive_limits() -> Result {
    at_boundary(POLITE, Boundary::Inclusive).await
}

#[tokio::test]
async fn a_pause_on_either_side_cannot_relax_any_boundary() -> Result {
    use Boundary::*;
    for boundary in [
        Wake, Logprob, Silence, Late, Missing, Inverted, Cut, Contested, Ambiguous, Zero, Negative,
        NonFinite, Infinite, ExcessRms,
    ] {
        at_boundary(CLITIC, boundary).await?;
        at_boundary(POLITE, boundary).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_same_grants_and_words_work_with_commas_without_a_room_plan() -> Result {
    let allowed = [(true, false)];
    verify_switch_configurations(ON, "Nexa, por favor prendeme la luz.", true, &allowed).await?;
    verify_switch_configurations(OFF.0, "Nexa, apágame las luces porfa", false, &allowed).await
}

#[tokio::test]
async fn paired_pauses_allow_one_local_on_with_the_requested_grant() -> Result {
    verify_switch_configurations(BOTH.0, BOTH.1, true, &[(true, false)]).await
}

#[tokio::test]
async fn paused_off_uses_the_off_grant_on_the_seeded_group() -> Result {
    verify_switch_configurations(OFF.0, OFF.1, false, &[(true, false)]).await
}

#[tokio::test]
async fn neither_operation_can_borrow_the_opposite_grant_or_a_shared_destination() -> Result {
    let denied = [(false, false), (true, true)];
    verify_switch_configurations(BOTH.0, BOTH.1, true, &denied).await?;
    verify_switch_configurations(OFF.0, OFF.1, false, &denied).await
}

#[tokio::test]
async fn a_pause_cannot_hide_a_different_or_broken_reading() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    // The first readings have distinct words even when the local device
    // would be the same. The last ones collide after folding punctuation.
    for (i, other) in [
        "Nexa... por favor apagame la luz.",
        "Nexa... por favor encendeme la luz.",
        "Nexa... por favor prendeme las luces.",
        "Nexa... por favor prendeme la luz del escritorio.",
        "Nexa... por favor prendeme la luz del living.",
        "Nexa... porfa prendeme la luz.",
        "Nexa... por favor. Prendeme la luz.",
        "Nexa... por favor prendeme, la luz.",
        "Nexa... por favor «prendeme la luz».",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (first, second)) in [(BOTH.0, other), (other, BOTH.1)].into_iter().enumerate() {
            let id = format!("conflict-{i}-{side}");
            h.capture_clip(first, multi_rate_clip(&h, &id, second))
                .await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &[]).await
}

// VF144. A pause never changes the evidence required by the common gate.
#[tokio::test]
async fn vf144_ordinary_and_paused_clitics_share_the_same_evidence_limits() -> Result {
    use Boundary::*;
    let ordinary = ("Nexa, prendeme la luz.", CLITIC.1);
    for boundary in [
        HighWake,
        InvalidWake,
        LowCompression,
        HighCompression,
        InvalidCompression,
        MinCompression,
        UpperLimits,
    ] {
        at_boundary(ordinary, boundary).await?;
        at_boundary(CLITIC, boundary).await?;
    }
    for boundary in [Zero, Negative, NonFinite, Infinite, ExcessRms] {
        at_boundary(ordinary, boundary).await?;
    }
    Ok(())
}

#[tokio::test]
async fn vf144_modal_words_and_malformed_commas_are_not_paused_imperatives() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    for (on, ordinary, modal, verb) in [
        (true, ASK_ON, "Nexa… podés prender la luz.", "prendé"),
        (false, ASK_OFF, "Nexa… podés apagar la luz.", "apagá"),
    ] {
        // Only the misplaced comma differs. Folding the words hides the error.
        let imperative = format!("Nexa… {verb} la luz, por favor.");
        let broken = format!("Nexa… {verb}, la luz, por favor.");
        let (imperative, broken) = (imperative.as_str(), broken.as_str());
        let before = h.tail.requests.lock().await.len();
        for (i, (a, b, gate)) in [
            (modal, "", "missing_verifier"),
            (modal, modal, "outside_pattern"),
            (modal, ordinary, "outside_pattern"),
            (ordinary, modal, "outside_pattern"),
            (modal, imperative, "tokens_disagree"),
            (imperative, modal, "tokens_disagree"),
            (broken, broken, "outside_pattern"),
            (broken, imperative, "outside_pattern"),
            (imperative, broken, "outside_pattern"),
        ]
        .into_iter()
        .enumerate()
        {
            let id = format!("vf144-{on}-{i}");
            h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
            let row: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(row["admitted"], false, "{id}");
            assert_eq!(row["reason"], "unverified_multi_rate_wake", "{id}");
            assert_eq!(row["multi_rate_gate"], gate, "{id}");
            assert!(row["transcript"].is_null() && row["normalized"].is_null());
        }
        assert_eq!(h.tail.requests.lock().await.len(), before);
        verify_lamp(&mut h, !on).await?;
        assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
        // With the same authorization and both ordinary surfaces, the modal is valid.
        let id = format!("ordinary-{on}");
        h.capture_clip(ordinary, multi_rate_clip(&h, &id, ordinary))
            .await?;
        verify_turn(&mut events, &id, true).await?;
        assert_eq!(h.tail.requests.lock().await.len(), before + 1);
        let reply = if on {
            "Luz encendida en el escritorio."
        } else {
            "Luz apagada en el escritorio."
        };
        assert_eq!(receive(&mut h.spoken).await?, reply);
        h.playback().await?;
        verify_lamp(&mut h, on).await?;
        h.clock.advance(12);
    }
    h.stop().await?;
    verify_posts(&ha, &["turn_on", "turn_off"]).await
}

#[tokio::test]
async fn vf144_same_paused_imperatives_need_the_operation_grant_and_unique_owner() -> Result {
    // Positive controls for both comma mutations, with opposite-only and shared controls.
    for (on, verb) in [(true, "prendé"), (false, "apagá")] {
        let text = format!("Nexa… {verb} la luz, por favor.");
        verify_switch_policy(&text, &text, on).await?;
    }
    Ok(())
}

#[tokio::test]
async fn pa189_adjacent_comma_preserves_one_local_on_and_the_same_limits() -> Result {
    use Boundary::*;
    let compact = "Nexa,prendé la luz.";
    let spaced = "Nexa, prendé la luz.";
    at_boundary((spaced, spaced), Inclusive).await?;
    for pair in [(compact, spaced), (spaced, compact)] {
        for limit in [Inclusive, Cut, Contested, Ambiguous] {
            at_boundary(pair, limit).await?;
        }
    }
    let plain = "Nexa prende la luz";
    for pair in [(compact, plain), (plain, compact)] {
        at_boundary(pair, Inclusive).await?;
    }
    at_boundary(
        ("Nexa,encendé las luces.", "Nexa encende las luces"),
        Inclusive,
    )
    .await?;
    for limit in [
        Inclusive, Wake, Late, Logprob, Silence, Cut, Contested, Ambiguous,
    ] {
        at_boundary((compact, compact), limit).await?;
    }
    Ok(())
}

#[tokio::test]
async fn pa189_compact_switch_requires_the_grant_and_unique_room_before_admission() -> Result {
    for (on, compact, spaced) in [
        (true, "Nexa,prendé la luz.", "Nexa, prende la luz."),
        (false, "Nexa,apagá la luz.", "Nexa, apaga la luz."),
    ] {
        verify_switch_policy(compact, spaced, on).await?;
        verify_switch_policy(spaced, compact, on).await?;
        verify_switch_policy(compact, compact, on).await?;
    }
    verify_switch_policy("Nexa apaga la luz", "Nexa,apagá la luz.", false).await
}

#[tokio::test]
async fn pa189_adjacent_comma_is_not_a_general_wake_boundary() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    for (index, (compact, other)) in [
        (
            "Nexa,apagá la luz del escritorio.",
            "Nexa, apagá la luz del escritorio.",
        ),
        ("Nexa,prendé el escritorio.", "Nexa, prendé el escritorio."),
        ("Nexa,poné la luz amarilla.", "Nexa, poné la luz amarilla."),
        ("Nexa,¿qué hora es?", "Nexa, ¿qué hora es?"),
        ("Nexa,¿cómo está la luz?", "Nexa, ¿cómo está la luz?"),
        ("Nexa,prendé la luz?", "Nexa, prendé la luz."),
        ("Nexa,podés apagar la luz.", "Nexa, podés apagar la luz."),
        (
            "Nexa,apagá la luz, por favor.",
            "Nexa, apagá la luz, por favor.",
        ),
        ("Nexa,apagá la.", "Nexa, apagá la."),
        ("Nexa,prendé luz.", "Nexa, prendé luz."),
        ("Nexa,prendé, la luz.", "Nexa, prendé la luz."),
        ("Nexa,,apagá la luz.", "Nexa, apagá la luz."),
        ("Nexa.prendé la luz.", "Nexa, prendé la luz."),
        ("Nexa,prendé la luz!", "Nexa, prendé la luz."),
        ("Nexa,apagá la luz...", "Nexa, apagá la luz."),
        (
            "Nexa,apagá la luz y prendé la tele.",
            "Nexa, apagá la luz y prendé la tele.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (a, b)) in [(compact, other), (other, compact), (compact, compact)]
            .into_iter()
            .enumerate()
        {
            let id = format!("pa189-{index}-{side}");
            h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    // These two spellings are valid separately. Neither may license
    // the other reader to combine the new boundary with a different pause.
    let compact = "Nexa,prendé la luz.";
    let paused = "Nexa… prendé la luz.";
    for (id, a, b) in [("first", compact, paused), ("second", paused, compact)] {
        h.capture_clip(a, multi_rate_clip(&h, id, b)).await?;
        verify_turn(&mut events, id, false).await?;
    }
    // One ULP below 0.60 the ordinary pair can ask for the room.
    // A compact boundary on either side must stop before the quiet-tail RPC.
    let spaced = "Nexa, prendé la luz.";
    for (id, primary, second) in [
        ("primary", compact, spaced),
        ("verifier", spaced, compact),
        ("ordinary", spaced, spaced),
    ] {
        let mut clip = multi_rate_clip(&h, id, second);
        clip.wake_score = 0.60_f32.next_down();
        h.capture_clip(primary, clip).await?;
        let row: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert!(row["transcript"].is_null() && row["normalized"].is_null());
        if id == "ordinary" {
            assert_eq!(row["admitted"], true);
            assert_eq!(row["multi_rate_gate"], "matched");
            assert_eq!(row["reason"], "ask_explicit_room");
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Repetí mi nombre y el pedido con la habitación."
            );
            h.playback().await?;
        } else {
            assert_eq!(row["admitted"], false, "{id}");
            assert_eq!(row["multi_rate_gate"], "outside_pattern", "{id}");
            assert_eq!(row["reason"], "unverified_multi_rate_wake", "{id}");
            assert!(h.spoken.try_recv().is_err(), "{id}");
            assert!(h.queries.try_recv().is_err(), "{id}");
            assert!(h.tail.requests.lock().await.is_empty(), "{id}");
        }
    }
    let requests = h.tail.requests.lock().await.clone();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].utterance_id, "ordinary");
    verify_lamp(&mut h, false).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &[]).await
}
