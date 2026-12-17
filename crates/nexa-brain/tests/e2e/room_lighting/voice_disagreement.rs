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
    RecoveredAsk,
    Silent(&'static str),
}

// Vary a single piece of evidence without changing either recognizer's text.
#[derive(Clone, Copy, Debug)]
enum Signal {
    Normal,
    Recovered,
    Secondary,
    Wake(f32),
    WeakSpeech,
    LeadingCut,
    Segment,
    Parent,
    ContradictoryWinner,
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
    probe(
        primary,
        shadow,
        tied,
        initially_on,
        tail,
        expected,
        Signal::Normal,
    )
    .await
}

async fn probe(
    primary: &str,
    shadow: &str,
    tied: bool,
    initially_on: bool,
    tail: Tail,
    expected: Expect,
    signal: Signal,
) -> Result {
    let kind = match signal {
        Signal::Recovered => Kind::RecoveredCommand,
        Signal::Secondary => Kind::MultiRateWake,
        _ => Kind::Command,
    };
    // Start a fresh house per pair. The independent panel seed is the only
    // non-voice action. Both local model URLs point at this same POST ledger.
    // A secondary wake needs its own verifier and excludes the global one.
    let secondary = kind == Kind::MultiRateWake;
    let (mut h, ha) = setup_with_policy(Mode::Healthy, secondary, 60, true, |cfg| {
        if !secondary {
            cfg.core.audio.parakeet_model = "stt/verifier".into();
        }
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
            kind: kind.into(),
            wake_score: match signal {
                Signal::Wake(score) => score,
                _ => 0.95,
            },
            rms: 0.08,
            uncontested_wake: matches!(signal, Signal::ContradictoryWinner),
            ambiguous_source: tied && kind == Kind::Command,
            leading_speech_cut: matches!(signal, Signal::LeadingCut),
            continues_segment: matches!(signal, Signal::Segment),
            follow_up_of: if matches!(signal, Signal::Parent) {
                "previous".into()
            } else {
                String::new()
            },
            capture_epoch: 7,
            parakeet_shadow_text: shadow.into(),
            parakeet_latency_ms: 80,
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: primary.into(),
            // Just outside the recovery floor, still an ordinary parsed order.
            avg_logprob: if matches!(signal, Signal::WeakSpeech) {
                -0.61
            } else {
                -0.10
            },
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = event(&mut events, Event::Turn, ID).await?;
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert_eq!(turn["kind"], kind.as_str_name(), "{turn}");
    if secondary {
        let gate = if matches!(expected, Expect::Ask) {
            "matched"
        } else {
            "tokens_disagree"
        };
        assert_eq!(turn["multi_rate_gate"], gate, "{turn}");
    }
    let reply = match expected {
        Expect::Light => Some("Luz apagada en el escritorio."),
        Expect::Room => Some("Cosmos detenido y luces apagadas en el escritorio."),
        Expect::Ask => Some("Repetí mi nombre y el pedido con la habitación."),
        Expect::RecoveredAsk => {
            Some("Repetí el pedido diciendo Nexa y el nombre de la habitación.")
        }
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
    }
    if tied || kind != Kind::Command {
        // Probe even a silent veto. A fresh same-epoch child inside 8 s
        // must expire before STT, not merely fail to resolve a target.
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
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;

    // Ignore unrelated idle review calls. The initial command above was
    // the only allowed command transcription, including the child probe.
    while let Ok(mode) = modes.try_recv() {
        assert_ne!(mode, SttMode::Command, "{turn}");
    }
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
        "{signal:?} {primary} / {shadow}: {turn}"
    );
    if let Expect::Silent(reason) = expected {
        assert_eq!(
            turn["reason"], reason,
            "{signal:?} {primary} / {shadow}: {turn}"
        );
    } else {
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        if matches!(expected, Expect::Ask) {
            assert_eq!(turn["reason"], "ask_explicit_room");
        } else if matches!(expected, Expect::RecoveredAsk) {
            assert_eq!(turn["reason"], "recovered_room");
        }
    }
    // The pre-existing recovered turn is restricted but has its own preview
    // contract. Direct and secondary room prompts never expose either field.
    if !group && !matches!(expected, Expect::RecoveredAsk) {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    let waited = reply.is_some() || tail != Tail::Quiet;
    let tails = tails.lock().await;
    assert_eq!(tails.len(), usize::from(waited), "{turn}");
    assert!(
        tails
            .iter()
            .all(|r| r.utterance_id == ID && r.room_id == "escritorio" && r.capture_epoch == 7)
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

// Keep the primary and the elected microphone fixed. An exact pair may
// already earn a room prompt where the additional courtesy cannot.
async fn contrast(signal: Signal, plain: Expect, polite: Expect) -> Result {
    for (shadow, expected) in [(OFF, plain), (POLITE, polite)] {
        probe(OFF, shadow, true, true, Tail::Quiet, expected, signal).await?;
    }
    Ok(())
}

#[tokio::test]
async fn recovered_and_secondary_require_their_own_corroboration() -> Result {
    contrast(
        Signal::Recovered,
        Expect::RecoveredAsk,
        Expect::Silent("unverified_recovery"),
    )
    .await?;
    contrast(
        Signal::Secondary,
        Expect::Ask,
        Expect::Silent("unverified_multi_rate_wake"),
    )
    .await
}

#[tokio::test]
async fn the_courtesy_floor_never_replaces_wake_or_speech_confidence() -> Result {
    let denied = Expect::Silent("ambiguous_source");
    contrast(Signal::Wake(0.60), Expect::Ask, Expect::Ask).await?;
    contrast(Signal::Wake(0.59), Expect::Ask, denied).await?;
    // The acoustic threshold here is 0.40. Matching words cannot raise it.
    contrast(Signal::Wake(0.39), denied, denied).await?;
    contrast(Signal::WeakSpeech, denied, denied).await
}

#[tokio::test]
async fn a_courtesy_does_not_override_parent_segment_or_inconsistent_source() -> Result {
    for signal in [Signal::Parent, Signal::Segment, Signal::ContradictoryWinner] {
        contrast(signal, Expect::Ask, Expect::Silent("ambiguous_source")).await?;
    }
    Ok(())
}

#[tokio::test]
async fn neither_a_cut_prefix_nor_an_unknown_or_continuing_tail_can_ask() -> Result {
    let cut = Expect::Silent("preceding_speech_cut");
    contrast(Signal::LeadingCut, cut, cut).await?;
    for (tail, reason) in [
        (Tail::Unspecified, "speech_tail_unavailable"),
        (Tail::Continued, "speech_continued"),
    ] {
        trial(OFF, POLITE, true, true, tail, Expect::Silent(reason)).await?;
    }
    // Unavailable tail evidence must stop even the older exact pair.
    trial(
        OFF,
        OFF,
        true,
        true,
        Tail::Unspecified,
        Expect::Silent("speech_tail_unavailable"),
    )
    .await
}

#[tokio::test]
async fn courtesy_cannot_fix_a_missing_recipient_or_mask_a_question_or_conflict() -> Result {
    // In the second iteration the question even has the same folded words.
    for primary in [OFF, POLITE] {
        for (shadow, reason) in [
            ("Nexa, ¿apagá la luz, por favor?", CONFLICT),
            ("Nexa, prendé la luz, por favor.", CONFLICT),
            ("Alexa, apagá la luz, por favor.", "unverified_wake"),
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
    }
    for shadow in [OFF, POLITE] {
        trial(
            "Apagá la luz, por favor.",
            shadow,
            true,
            true,
            Tail::Quiet,
            Expect::Silent("unverified_wake"),
        )
        .await?;
    }
    Ok(())
}
