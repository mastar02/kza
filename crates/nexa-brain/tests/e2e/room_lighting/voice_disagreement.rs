//! BA19. Both recognizers are scripted. The acoustic competition is fixed:
//! only the certainty of the elected room changes between source conditions.
//! A request to repeat the room must never turn into permission to act.
use super::*;
use tokio::sync::mpsc;
use v1::CommandTailState as Tail;

const ID: &str = "dual-off";
const OFF: &str = "Nexa, apagá la luz.";
const POLITE: &str = "Nexa, apagá la luz, por favor.";
const GROUP: &str = "Nexa, apagá la luz del escritorio.";
const DESK: &str = "Nexa, apagá el escritorio.";
const CONFLICT: &str = "conflicting_action_evidence";

#[derive(Clone, Copy)]
enum Expect {
    Light,
    Room,
    Ask,
    Silent(&'static str),
}

async fn state(h: &mut Harness, lamp: bool, cosmos: bool) -> Result {
    let view = catalog(h).await?;
    assert!(!view.stale);
    let power = |on| if on { "on" } else { "off" };
    for (id, value) in [
        (LAMP, power(lamp)),
        (LIGHT, power(lamp)),
        (EFFECT, power(cosmos)),
        (ROOM, if lamp == cosmos { power(lamp) } else { "mixed" }),
    ] {
        let mut matches = view.entities.iter().filter(|e| e.entity_id == id);
        let row = matches.next().ok_or("missing entity")?;
        assert!(matches.next().is_none() && row.available, "{id}");
        assert_eq!(row.state, value, "{id}");
    }
    Ok(())
}

async fn trial(
    primary: &str,
    shadow: &str,
    tied: bool,
    initially_on: bool,
    tail: Tail,
    expected: Expect,
) -> Result {
    // Start a fresh house per pair. The independent panel seed is the only
    // non-voice action. Both local model URLs point at this same POST ledger.
    let (mut h, ha) = setup_with_policy(Mode::Healthy, false, 60, true, |cfg| {
        cfg.core.audio.parakeet_model = "stt/verifier".into();
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let seed = if initially_on { "turn_on" } else { "turn_off" };
    let seeded = h
        .client
        .execute_home_action(panel("seed", seed))
        .await?
        .into_inner();
    assert_eq!(seeded.status, "confirmed");
    let mut paths = if initially_on {
        vec!["light/turn_on", "switch/turn_on"]
    } else {
        vec!["switch/turn_off", "light/turn_off"]
    };
    assert_eq!(sent(&ha).await, paths);
    state(&mut h, initially_on, initially_on).await?;
    let mut events = room_events(&mut h).await?;
    h.tail.answer(ID, tail).await;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: "escritorio".into(),
            kind: Kind::Command.into(),
            wake_score: 0.95,
            rms: 0.08,
            uncontested_wake: false,
            ambiguous_source: tied,
            capture_epoch: 7,
            parakeet_shadow_text: shadow.into(),
            parakeet_latency_ms: 80,
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: primary.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = event(&mut events, Event::Turn, ID).await?;
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let reply = match expected {
        Expect::Light => Some("Luz apagada en el escritorio."),
        Expect::Room => Some("Cosmos detenido y luces apagadas en el escritorio."),
        Expect::Ask => Some("Repetí mi nombre y el pedido con la habitación."),
        Expect::Silent(_) => None,
    };
    if turn["admitted"] == true {
        h.playback().await?;
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
        if tied {
            // Use the actual parent, epoch and a fresh capture within 8 s.
            // A tie may permit a reply but cannot arm an unnamed continuation.
            h.clock.advance(3);
            h.capture_clip(
                "Prendé la luz",
                v1::AudioUtterance {
                    room_id: "escritorio".into(),
                    utterance_id: "after".into(),
                    kind: Kind::FollowUp.into(),
                    capture_epoch: 7,
                    follow_up_of: ID.into(),
                    ..Default::default()
                },
            )
            .await?;
            wait_for_expired_followup(&mut h).await?;
        }
    }
    let mut history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(history.iter().filter(|r| r.request_id == "seed").count(), 1);
    history.retain(|r| r.request_id != "seed");
    let group = matches!(expected, Expect::Light | Expect::Room);
    let whole = matches!(expected, Expect::Room);
    state(&mut h, initially_on && !group, initially_on && !whole).await?;
    let tails = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;

    let leaves: &[&str] = match expected {
        Expect::Light => &[LAMP],
        Expect::Room => &[EFFECT, LAMP],
        _ => &[],
    };
    if whole {
        paths.push("switch/turn_off");
    }
    if group {
        paths.push("light/turn_off");
    }
    assert_eq!(sent(&ha).await, paths, "{turn}");
    assert_eq!(history.len(), usize::from(group), "{turn}");
    if let [receipt] = history.as_slice() {
        assert_eq!(receipt.entity_id, if whole { ROOM } else { LIGHT });
        assert_eq!(receipt.operation, "turn_off");
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.effects.len(), leaves.len());
        for (effect, &id) in receipt.effects.iter().zip(leaves) {
            assert_eq!(effect.entity_id, id);
            assert_eq!(effect.operation, "turn_off");
            assert_eq!(effect.status, "confirmed");
        }
    }
    assert_eq!(
        turn["admitted"],
        reply.is_some(),
        "{primary} / {shadow}: {turn}"
    );
    if let Expect::Silent(reason) = expected {
        assert_eq!(turn["reason"], reason, "{primary} / {shadow}: {turn}");
    } else {
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        if matches!(expected, Expect::Ask) {
            assert_eq!(turn["reason"], "ask_explicit_room");
        }
    }
    if !group {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    let waited = reply.is_some() || tail == Tail::Continued;
    let tails = tails.lock().await;
    assert_eq!(tails.len(), usize::from(waited), "{turn}");
    assert!(
        tails
            .iter()
            .all(|r| r.utterance_id == ID && r.room_id == "escritorio")
    );
    assert_eq!(spoken.try_recv().ok().as_deref(), reply, "{turn}");
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    Ok(())
}

#[tokio::test]
async fn same_off_effect_survives_courtesy_on_a_resolved_source() -> Result {
    for initially_on in [true, false] {
        trial(OFF, POLITE, false, initially_on, Tail::Quiet, Expect::Light).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_tie_preserves_explicit_group_and_room_but_never_combines_them() -> Result {
    let polite_group = "Nexa, apagá la luz del escritorio, por favor.";
    trial(GROUP, polite_group, true, true, Tail::Quiet, Expect::Light).await?;
    trial(DESK, DESK, true, true, Tail::Quiet, Expect::Room).await?;
    for (primary, shadow, reason) in [
        (GROUP, DESK, CONFLICT),
        (DESK, GROUP, "unverified_room_lighting"),
        (GROUP, OFF, CONFLICT),
        (OFF, GROUP, CONFLICT),
    ] {
        trial(
            primary,
            shadow,
            true,
            true,
            Tail::Quiet,
            Expect::Silent(reason),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_winner_cannot_override_a_payment_prohibition_or_other_recipient() -> Result {
    for tied in [false, true] {
        for (shadow, reason) in [
            ("Nexa, encendé la luz.", CONFLICT),
            ("Nexa, no apagues la luz.", CONFLICT),
            ("Nexa, pagá la luz.", CONFLICT),
            ("Nexa, a paga la luz.", CONFLICT),
            ("Nexa, ¿apagá la luz?", CONFLICT),
            ("Nexa, apagá la luz, Alexa, por favor.", "unverified_wake"),
        ] {
            trial(OFF, shadow, tied, true, Tail::Quiet, Expect::Silent(reason)).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_verifier_cannot_supply_a_missing_name_or_turn_payment_into_off() -> Result {
    for (primary, reason) in [
        ("Apagá la luz.", "unverified_wake"),
        ("Nexa, pagá la luz.", "unverified_clarification"),
        ("Nexa, a paga la luz.", "unverified_clarification"),
    ] {
        trial(
            primary,
            OFF,
            true,
            true,
            Tail::Quiet,
            Expect::Silent(reason),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_tied_request_with_identical_readings_still_requires_a_quiet_tail() -> Result {
    trial(OFF, OFF, true, true, Tail::Quiet, Expect::Ask).await?;
    trial(
        OFF,
        OFF,
        true,
        true,
        Tail::Continued,
        Expect::Silent("speech_continued"),
    )
    .await
}

#[tokio::test]
async fn courtesy_alone_should_not_silence_a_request_for_the_missing_room() -> Result {
    // A response-only differential. The primary is unchanged, the verifier
    // adds only a terminal courtesy. No room, verb or target may be supplied.
    trial(OFF, POLITE, true, true, Tail::Quiet, Expect::Ask).await
}

#[tokio::test]
async fn a_courtesy_in_either_reading_can_only_ask_on_a_quiet_ending() -> Result {
    for (primary, shadow) in [
        (POLITE, OFF),
        ("Nexa, prendé la luz.", "Nexa, prendé la luz, por favor."),
        ("Nexa, encendé la luz.", "Nexa, encendé la luz porfa."),
    ] {
        trial(primary, shadow, true, false, Tail::Quiet, Expect::Ask).await?;
        trial(
            primary,
            shadow,
            true,
            false,
            Tail::Continued,
            Expect::Silent("speech_continued"),
        )
        .await?;
    }
    Ok(())
}
