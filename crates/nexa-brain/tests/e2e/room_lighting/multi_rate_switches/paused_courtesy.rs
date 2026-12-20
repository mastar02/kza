//! VF142. Only the vocative pause may differ from an ordinary corroborated switch.
use super::*;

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
    }
    h.capture_scripted_at(clip, 5_120 * 16, vec![read]).await?;
    let accepted = boundary == Inclusive;
    verify_turn(&mut events, &id, accepted).await?;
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
        NonFinite, Infinite,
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
