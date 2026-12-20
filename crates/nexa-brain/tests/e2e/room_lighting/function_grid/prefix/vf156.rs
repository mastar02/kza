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
    Shadow(&'a str),
    Additional(&'a str),
    Tie,
}

enum Expect {
    Set,
    AskRoom,
    Veto(&'static str),
    SecondaryVeto(&'static str),
}

use Expect::*;
use Input::*;

async fn check(label: &str, text: &str, input: Input<'_>, expected: Expect) -> Result {
    let (mut h, ha, state) = house::setup_with(Dim, |cfg| {
        configure(cfg, Dim, matches!(input, Shadow(_)));
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: DESK.into(),
            verifier_model: "stt/verifier".into(),
        });
    })
    .await?;
    assert!(h.config.ha_controls.allows(LIVING, "brightness"));
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let mut clip = command(TEST, 0.80);
    match input {
        Primary => (),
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
    let turn = inject(&h, &mut events, clip, text).await?;
    let turn_us = start.elapsed().as_micros();
    let applied = matches!(expected, Set);
    let audible = applied || matches!(expected, AskRoom);
    if audible {
        assert_eq!(turn["path"], Dim.path(), "{label}");
        assert_eq!(turn["admitted"], true, "{label}");
        let reply = if applied {
            REPLY
        } else {
            assert_eq!(turn["reason"], "ask_explicit_room");
            "Repetí mi nombre y el pedido con la habitación."
        };
        playback(&mut h, &mut events, TEST, reply).await?;
    } else {
        match expected {
            Veto(reason) => rejected(&turn, reason),
            SecondaryVeto(gate) => {
                rejected(&turn, "unverified_multi_rate_wake");
                assert_eq!(turn["multi_rate_gate"], gate);
            }
            _ => unreachable!(),
        }
    }
    let done_us = start.elapsed().as_micros();
    house::check_with(&catalog(&mut h).await?, &state, Dim, applied, false)?;
    // The only per-entity read allowed is the observation of our own
    // confirmed write. Both model URLs point at this same mock.
    let calls = ha.received_requests().await.ok_or("missing transport")?;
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
    drop(events);
    let actions: &[Goal] = if applied { &[Dim] } else { &[] };
    let tails: &[&str] = if audible { &[TEST] } else { &[] };
    finish(h, ha, actions, tails, 1).await?;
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
        check(tag, text, Primary, Set).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_two_direct_only_levels_survive_a_separated_name() -> Result {
    for (variant, core) in [
        ("lower", "bajame el brillo de la luz al 40 por ciento"),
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
            check(&format!("{variant}.{style}"), &text, Primary, Set).await?;
        }
    }
    Ok(())
}
