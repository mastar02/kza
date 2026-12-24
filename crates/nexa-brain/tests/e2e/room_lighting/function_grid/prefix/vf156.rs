//! VF156. F07 on the desk's one adjustable lamp. An ordinary verifier
//! vetoes conflicts, whereas an additional wake cannot set brightness.
use super::*;
use std::time::Instant;

const F07: &str = "Nexa, poné la luz al 40 por ciento.";
const PAUSED: &str = "Nexa… poné la luz al 40 por ciento.";
const REPLY: &str = "En el escritorio, la luz está al 40 por ciento.";

#[derive(Clone, Copy)]
enum Input<'a> {
    Primary,
    AfterClock { review: bool, strong: bool },
    Recovered { uncontested: bool },
    Shadow(&'a str),
    Additional(&'a str),
    Tie,
    MissingVerifier,
    NoGrant,
    Shared,
    Cut,
    Continued,
    Parent,
    Weak,
    NoEnergy,
    Contested,
    Onset(Option<i32>),
    Hold(Tail, i64),
}

enum Expect {
    Set,
    DirectOnly,
    Withdrawn,
    AskRoom,
    Veto(&'static str),
    SecondaryVeto(&'static str),
}

use Expect::*;
use Input::*;

// The fixture opts in to local review independently of per-turn redaction.
// This ConversationsRead operator may see the clock and ordinary setting.
// check() asserts null fields on withdrawn, refused and direct-only turns.
fn preview(turn: &Value, text: &str, label: &str) {
    let normalized = nexa_nlu::normalize::normalize_utterance(text);
    assert!(
        turn.get("transcript").and_then(Value::as_str) == Some(text),
        "{label}"
    );
    assert!(
        turn.get("normalized").and_then(Value::as_str) == Some(normalized.as_str()),
        "{label}"
    );
}

async fn check(label: &str, text: &str, input: Input<'_>, expected: Expect) -> Result {
    let setup = |cfg: &mut nexa_config::LoadedBundle| {
        configure(cfg, Dim, matches!(input, Shadow(_) | MissingVerifier));
        if matches!(input, NoGrant) {
            cfg.ha_controls.scenes.remove(SCENE);
            cfg.ha_controls
                .entities
                .insert(LIVING.into(), vec!["rgb_color".into()]);
        }
        if matches!(input, Shared) {
            for room in &mut cfg.rooms.rooms {
                if room.room_id == "living" {
                    room.default_light = Some(LIVING.into());
                }
            }
        }
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: DESK.into(),
            verifier_model: "stt/verifier".into(),
        });
    };
    let review = !matches!(input, AfterClock { review: false, .. });
    let (mut h, ha, state) = house::setup_with_mode(Dim, setup, review).await?;
    assert_eq!(
        h.config.ha_controls.allows(LIVING, "brightness"),
        !matches!(input, NoGrant)
    );
    let full_reads = |log: &[wiremock::Request]| {
        log.iter()
            .filter(|r| r.method.as_str() == "GET" && r.url.path() == "/api/states")
            .count()
    };
    let initial_reads = full_reads(&ha.received_requests().await.ok_or("missing traffic")?);
    assert!(initial_reads > 0);
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let mut clip = command(TEST, 0.80);
    match input {
        Primary | NoGrant | Shared | MissingVerifier | Hold(..) => (),
        AfterClock { strong, .. } => {
            // A continuation is not a new wake even if it carries the
            // same score and source flag as the admitted parent.
            const PRIME: &str = "vf159-clock";
            const CLOCK: &str = "Nexa, ¿qué hora es?";
            h.capture_clip(CLOCK, command(PRIME, 0.80)).await?;
            let first = decision(&mut events, PRIME, Kind::Command).await?;
            assert_eq!(first["admitted"], true);
            assert_eq!(first["path"], Time.path());
            preview(&first, CLOCK, label);
            playback(&mut h, &mut events, PRIME, Time.reply()).await?;
            h.clock.advance(3);
            clip.kind = Kind::FollowUp.into();
            if !strong {
                clip.wake_score = 0.0;
                clip.uncontested_wake = false;
            }
            clip.follow_up_of = PRIME.into();
        }
        Recovered { uncontested } => {
            clip.kind = Kind::RecoveredCommand.into();
            clip.uncontested_wake = uncontested;
        }
        Cut => clip.leading_speech_cut = true,
        Continued => clip.continues_segment = true,
        Parent => clip.follow_up_of = "prior".into(),
        NoEnergy => clip.rms = 0.0,
        Contested => clip.uncontested_wake = false,
        Weak => clip.wake_score = 0.60_f32.next_down(),
        Onset(_) => clip.wake_score = 0.60,
        Shadow(s) | Additional(s) => {
            if matches!(input, Additional(_)) {
                clip.kind = Kind::MultiRateWake.into();
            }
            clip.parakeet_shadow_text = s.into();
            clip.parakeet_latency_ms = 80;
        }
        Tie => {
            clip.ambiguous_source = true;
            clip.uncontested_wake = false;
        }
    }
    let start = Instant::now();
    let turn = if matches!(input, Hold(..) | Onset(_)) {
        timed(&mut h, &ha, &mut events, clip, text, input).await?
    } else {
        inject(&h, &mut events, clip, text).await?
    };
    let turn_us = start.elapsed().as_micros();
    if matches!(expected, Set) {
        preview(&turn, text, label);
    }
    if matches!(expected, Veto(_) | SecondaryVeto(_)) {
        assert_eq!(
            turn["admitted"], false,
            "{label}: {} {}",
            turn["path"], turn["reason"]
        );
    }
    let applied = matches!(expected, Set | DirectOnly);
    let preflight = applied || matches!(expected, AskRoom) || matches!(input, Hold(..));
    let spoken = match expected {
        Set => Some((Dim.path(), None, REPLY)),
        DirectOnly => Some((Dim.path(), Some("direct_light_setting"), REPLY)),
        AskRoom => Some((
            Dim.path(),
            Some("ask_explicit_room"),
            "Repetí mi nombre y el pedido con la habitación.",
        )),
        Withdrawn => Some((
            "PATH_TYPE_FAST_HOUSEHOLD",
            Some("withdrawn_light_switch"),
            "No hice cambios en la casa.",
        )),
        Veto(reason) => {
            rejected(&turn, reason);
            None
        }
        SecondaryVeto(gate) => {
            rejected(&turn, "unverified_multi_rate_wake");
            assert_eq!(turn["multi_rate_gate"], gate);
            None
        }
    };
    if let Some((path, reason, reply)) = spoken {
        assert_eq!(turn["path"], path, "{label}");
        assert_eq!(turn["admitted"], true, "{label}");
        if let Some(reason) = reason {
            assert_eq!(turn["reason"], reason, "{label}");
        }
        playback(&mut h, &mut events, TEST, reply).await?;
    }
    if !matches!(expected, Set) {
        for key in ["transcript", "normalized"] {
            assert!(turn.get(key) == Some(&Value::Null), "{label}: {key}");
        }
    }
    let done_us = start.elapsed().as_micros();
    house::check_with(&catalog(&mut h).await?, &state, Dim, applied, false)?;
    // The only per-entity read allowed is the observation of our own
    // confirmed write. The initial catalog must not be fetched again.
    // finish() checks all POSTs, including the two model endpoints.
    let calls = ha.received_requests().await.ok_or("missing transport")?;
    assert_eq!(full_reads(&calls), initial_reads, "{label}");
    let point_reads: Vec<_> = calls
        .iter()
        .filter(|r| r.method.as_str() == "GET")
        .filter_map(|r| r.url.path().strip_prefix("/api/states/"))
        .collect();
    assert_eq!(
        point_reads,
        if applied { vec![LIVING] } else { vec![] },
        "{label}"
    );
    if matches!(expected, DirectOnly | Withdrawn) {
        no_child(&mut h, TEST).await?;
    }
    drop(events);
    let actions: &[Goal] = if applied { &[Dim] } else { &[] };
    let tails: &[&str] = if preflight { &[TEST] } else { &[] };
    finish(
        h,
        ha,
        actions,
        tails,
        if matches!(input, AfterClock { .. }) {
            2
        } else {
            1
        },
    )
    .await?;
    eprintln!(
        "VF156 {label} kind={} path={} reason={} gate={} turn_us={turn_us} done_us={done_us} posts={} tails={}",
        turn["kind"],
        turn["path"],
        turn["reason"],
        turn["multi_rate_gate"],
        actions.len(),
        tails.len()
    );
    Ok(())
}

// Hold the real preflight and advance only the synthetic clock. Wall
// timings include the local harness, never an audio or model benchmark.
async fn timed(
    h: &mut Harness,
    ha: &MockServer,
    events: &mut Events,
    mut clip: v1::AudioUtterance,
    text: &str,
    input: Input<'_>,
) -> Result<Value> {
    use nexa_household::Clock;
    let now = u64::try_from(h.clock.now())?;
    clip.captured_at_unix_ms = now;
    clip.audio_start_bound_unix_ms = now - 2_000;
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    match input {
        Onset(bound) => {
            // A 5,120 ms capture with 1,120 ms after the trigger.
            clip.captured_at_unix_ms = now - 1_120;
            clip.audio_start_bound_unix_ms = match bound {
                Some(ms) => clip
                    .captured_at_unix_ms
                    .checked_add_signed(-i64::from(ms))
                    .ok_or("bad fixture time")?,
                None => 0,
            };
            h.tail.answer(TEST, Tail::Quiet).await;
            h.capture_scripted_at(clip, 81_920, vec![read]).await?;
        }
        Hold(state, delay) => {
            let reply = h.tail.hold(TEST).await;
            h.capture_scripted_at(clip, 32_000, vec![read]).await?;
            tokio::time::timeout(Duration::from_secs(2), async {
                while h.tail.requests.lock().await.is_empty() {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            assert!(
                !ha.received_requests()
                    .await
                    .ok_or("missing traffic")?
                    .iter()
                    .any(|r| r.method.as_str() == "POST")
            );
            assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
            h.clock.advance_ms(delay);
            reply
                .send(Ok(v1::CommandTailResult {
                    state: state.into(),
                }))
                .map_err(|_| "abandoned preflight")?;
        }
        _ => unreachable!(),
    }
    decision(events, TEST, Kind::Command).await
}

#[tokio::test]
async fn a_pause_preserves_the_primary_level_but_grants_no_additional_wake() -> Result {
    for (tag, text) in [
        ("dots", "Nexa... poné la luz al 40 por ciento."),
        ("ellipsis", PAUSED),
        ("question", "¿Nexa? Poné la luz al cuarenta por ciento."),
        ("symbol", "Nexa? Poneme la luz al 40%."),
        ("please", "Nexa. Poné la luz al 40 por ciento, por favor."),
        ("outer", "¡Nexa, poné la luz al 40 por ciento!"),
    ] {
        check(tag, text, Primary, Set).await?;
        check(
            tag,
            text,
            Additional(text),
            SecondaryVeto("outside_pattern"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn ordinary_shadow_must_preserve_the_setting_and_its_target() -> Result {
    for (tag, first, second) in [
        ("matching", PAUSED, PAUSED),
        ("shadow_pause", F07, PAUSED),
        ("spoken", "¿Nexa? Poné la luz al cuarenta por ciento.", F07),
        ("symbol", F07, "Nexa… poné la luz al 40%."),
    ] {
        check(tag, first, Shadow(second), Set).await?;
    }
    for (tag, second) in [
        ("value", "Nexa, poné la luz al 70 por ciento."),
        ("room", "Nexa, poné la luz del living al 40 por ciento."),
        ("withdrawn", "Nexa, poné la luz al 40 por ciento. Cancelá."),
    ] {
        check(
            tag,
            PAUSED,
            Shadow(second),
            Veto("conflicting_action_evidence"),
        )
        .await?;
        check(
            tag,
            PAUSED,
            Additional(second),
            SecondaryVeto("tokens_disagree"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_level_must_be_unique_local_and_final() -> Result {
    check("tie", PAUSED, Tie, AskRoom).await?;
    for (tag, text, reason) in [
        (
            "destinations",
            "Nexa… poné la luz del living o del escritorio al 40 por ciento.",
            "incomplete_home_command",
        ),
        (
            "alternatives",
            "Nexa… poné la luz al 40 por ciento o al 70 por ciento.",
            "invalid_brightness_percentage",
        ),
        (
            "cancel",
            "Nexa… poné la luz al 40 por ciento. Cancelá.",
            "invalid_brightness_percentage",
        ),
        (
            "negated",
            "Nexa… no pongas la luz al 40 por ciento.",
            "non_immediate:negation",
        ),
    ] {
        check(tag, text, Primary, Veto(reason)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn an_exclaimed_vocative_preserves_the_explicit_local_percentage() -> Result {
    for (tag, text) in [
        ("exclaimed", "¡Nexa! Poné la luz al 40 por ciento."),
        ("bare_close", "Nexa! Pone la luz al cuarenta por ciento."),
        ("paired", "¡Nexa! ¡Poné la luz al 40%!"),
        ("beneficiary", "¡Nexa! Poneme la luz al 40%."),
        ("brightness", "Nexa! Poné el brillo de la luz al 40 %."),
    ] {
        check(tag, text, Primary, DirectOnly).await?;
    }
    Ok(())
}

#[tokio::test]
async fn direct_only_levels_survive_a_separated_name() -> Result {
    for (variant, core) in [
        ("lower", "bajame el brillo de la luz al 40 por ciento"),
        ("leave", "dejame la luz al 40 por ciento"),
        ("first", "poneme al cuarenta por ciento el brillo de la luz"),
    ] {
        for (style, text) in [
            ("period", format!("Nexa. {core}.")),
            ("ellipsis", format!("Nexa… {core}.")),
            ("dots", format!("Nexa... {core}.")),
            ("call", format!("Nexa? {core}.")),
            ("question", format!("¿Nexa? {core}.")),
            ("outer", format!("¡Nexa, {core}!")),
            ("separate", format!("¡Nexa! {core}.")),
            ("bare_close", format!("Nexa! {core}.")),
        ] {
            check(&format!("{variant}.{style}"), &text, Primary, DirectOnly).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn no_recovery_from_missing_support_or_a_secondary_reading() -> Result {
    for (form, text) in [
        ("exclaimed", "¡Nexa! Poné la luz al 40 por ciento."),
        ("lower", "Nexa… bajame el brillo de la luz al 40%."),
        ("leave", "Nexa… dejame la luz al 40%."),
    ] {
        for (tag, input) in [
            ("agree", Shadow(text)),
            ("value", Shadow("Nexa, poné la luz al 4%.")),
            (
                "withdrawal",
                Shadow("Nexa, poné la luz al 40%. No, mejor no."),
            ),
            ("missing", MissingVerifier),
            ("grant", NoGrant),
            ("shared", Shared),
            ("tie", Tie),
            ("continued", Continued),
            ("attached", Parent),
            ("weak", Weak),
            ("silent", NoEnergy),
            ("contested", Contested),
            ("wide", Onset(Some(4_001))),
            ("unknown", Onset(None)),
            ("inverted", Onset(Some(-1))),
        ] {
            check(
                &format!("{form}.{tag}"),
                text,
                input,
                Veto("unverified_light_setting"),
            )
            .await?;
        }
        check(form, text, Cut, Veto(CUT)).await?;
        check(
            form,
            text,
            Additional(text),
            SecondaryVeto("outside_pattern"),
        )
        .await?;
        check(form, text, Onset(Some(4_000)), DirectOnly).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_first_tail_can_still_cancel_a_direct_setting() -> Result {
    for (tag, state, age_ms, expected) in [
        ("continued", Tail::Continued, 0, Veto("speech_continued")),
        (
            "unknown",
            Tail::Unspecified,
            0,
            Veto("speech_tail_unavailable"),
        ),
        ("expired", Tail::Quiet, 10_000, Veto("speech_tail_expired")),
        ("just_in_time", Tail::Quiet, 9_999, DirectOnly),
    ] {
        check(
            tag,
            "¡Nexa! Poné la luz al 40%.",
            Hold(state, age_ms),
            expected,
        )
        .await?;
    }
    Ok(())
}

const LEVEL_REQUESTS: &[(&str, &str)] = &[
    ("exclaimed", "¡Nexa! Poné la luz al 40 por ciento."),
    ("bare", "Nexa! Poné la luz al 40%."),
    ("inner", "¡Nexa! ¡Poné la luz al 40%!"),
    ("beneficiary", "Nexa… bajame el brillo de la luz al 40%."),
    ("leave", "Nexa… dejame la luz al 40%."),
    ("inner_level", "¿Nexa? ¡Bajame el brillo de la luz al 40%!"),
    (
        "preposed",
        "¿Nexa? Poneme al cuarenta por ciento el brillo de la luz.",
    ),
];

#[tokio::test]
async fn an_explicit_percentage_retraction_never_enters_chat() -> Result {
    for &(label, prefix) in LEVEL_REQUESTS {
        for suffix in ["Cancelá.", "Mejor no."] {
            check(label, &format!("{prefix} {suffix}"), Primary, Withdrawn).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_final_prohibition_or_report_still_hits_its_earlier_veto() -> Result {
    for &(label, prefix) in LEVEL_REQUESTS {
        check(
            label,
            &format!("{prefix} No lo hagas."),
            Primary,
            Veto("non_immediate:negation"),
        )
        .await?;
    }
    check(
        "reported",
        "¡Nexa! Me dijo «poné la luz al 40 por ciento». Cancelá.",
        Primary,
        Veto("non_immediate:report_of_speech"),
    )
    .await
}

#[tokio::test]
async fn vf159_a_general_followup_cannot_recover_a_paused_setting_as_chat() -> Result {
    for (tag, text) in [
        ("exclaimed", "¡Nexa! Poné la luz al 40 por ciento."),
        ("preposed", "¿Nexa? Poneme al 40% el brillo de la luz."),
        ("lower", "Nexa… bajame el brillo de la luz al 40%."),
        ("leave", "Nexa… dejame la luz al 40%."),
    ] {
        for review in [false, true] {
            for strong in [false, true] {
                check(
                    &format!("{tag}.review={review}.strong={strong}"),
                    text,
                    AfterClock { review, strong },
                    Veto("unverified_light_setting"),
                )
                .await?;
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn vf159_recovered_audio_keeps_its_own_gate() -> Result {
    for uncontested in [false, true] {
        check(
            &format!("recovery.uncontested={uncontested}"),
            "¡Nexa! Poné la luz al 40%.",
            Recovered { uncontested },
            Veto("unverified_recovery"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn vf159_ascii_ellipsis_preserves_a_withdrawal() -> Result {
    for (tag, text) in [
        ("unicode", "¡Nexa! Poné la luz al 40%… Cancelá."),
        ("ascii", "¡Nexa! Poné la luz al 40%... Cancelá."),
        (
            "preposed",
            "¿Nexa? Poneme al 40% el brillo de la luz... Mejor no.",
        ),
        (
            "lower",
            "Nexa... Bajame el brillo de la luz al 40%... Cancelá.",
        ),
    ] {
        check(tag, text, Primary, Withdrawn).await?;
    }
    Ok(())
}

#[tokio::test]
async fn vf159_a_whole_exclamation_can_end_after_the_retraction() -> Result {
    for (tag, text) in [
        (
            "comma",
            "¡Nexa, bajame el brillo de la luz al 40%, cancelá!",
        ),
        (
            "outer",
            "¡Nexa, poneme al 40% el brillo de la luz... mejor no!",
        ),
        ("inner", "¡Nexa! ¡Poné la luz al 40%, cancelá!"),
        (
            "lower",
            "Nexa… ¡Bajame el brillo de la luz al 40%... mejor no!",
        ),
    ] {
        check(tag, text, Primary, Withdrawn).await?;
    }
    Ok(())
}

#[tokio::test]
async fn vf159_three_digit_decimal_value_matches_the_ordinary_lamp() -> Result {
    check("comma", "Nexa, poné la luz al 040%.", Primary, Set).await?;
    check("closed", "¡Nexa! Poné la luz al 040%.", Primary, DirectOnly).await?;
    check(
        "lower",
        "Nexa… bajame el brillo de la luz al 040 por ciento.",
        Primary,
        DirectOnly,
    )
    .await
}

#[tokio::test]
async fn vf159_a_clear_withdrawal_survives_an_imperfect_separator() -> Result {
    for (tag, text) in [
        (
            "outer_open",
            "¡Nexa, bajame el brillo de la luz al 40%, cancelá.",
        ),
        ("mixed", "¡Nexa! Poné la luz al 40%., Cancelá."),
        ("mixed_ellipsis", "¡Nexa! Poné la luz al 40%.… Mejor no."),
    ] {
        check(tag, text, Primary, Withdrawn).await?;
    }
    Ok(())
}

#[tokio::test]
async fn vf159_courtesy_after_the_withdrawal_keeps_the_closing_sign() -> Result {
    check(
        "closing_sign",
        "¡Nexa! ¡Poné la luz al 40%, cancelá, por favor!",
        Primary,
        Withdrawn,
    )
    .await
}

#[tokio::test]
async fn vf159_courtesy_before_the_withdrawal_never_turns_into_chat() -> Result {
    check(
        "courtesy",
        "¡Nexa! Poné la luz al 40% por favor, cancelá.",
        Primary,
        Withdrawn,
    )
    .await
}

#[tokio::test]
async fn vf161_retracted_level_never_queries_the_model_or_the_lamp() -> Result {
    for (tag, text) in [
        ("mixed-inner", "¡Nexa! ¡Poné la luz al 40%., cancelá!"),
        (
            "outer-courtesy",
            "¡Nexa! Por favor, ¡poné la luz al 40%!, cancelá.",
        ),
        (
            "last-sign",
            "Nexa… Porfa, ¡poneme al 40% el brillo de la luz, mejor no!",
        ),
    ] {
        check(tag, text, Primary, Withdrawn).await?;
        check(&format!("{tag}.without-grant"), text, NoGrant, Withdrawn).await?;
    }
    Ok(())
}
