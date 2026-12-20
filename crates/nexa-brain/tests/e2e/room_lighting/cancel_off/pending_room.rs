//! HF81-W. Observe an admitted local OFF while the preceding speaker is
//! stopping. A later prohibition can veto the one unsent effect, not grant one.
//! An unconfirmed switch cannot supply a permission to a native continuation.
use super::*;
use nexa_household::Clock;

const STOP: &str = "Nexa, no apagues la luz.";
const EXCLAIMED: &str = "¡Nexa! No apagues la luz.";
const REJECTED: &str = "non_immediate:negation";
const WITHDRAWN: &str = "withdrawn_pending_light";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arrival {
    Desk,
    Living,
    LivingSilent,
    FollowUp,
    Cut,
    OtherEpoch,
    WithoutGrant,
    Contested,
    Ambiguous,
    Continued,
    Verifier,
    Latency,
    WeakWake,
    SameStamp,
    Age(u64),
}

fn direct(id: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    }
}

async fn check_state(h: &mut Harness, on: bool) -> Result {
    let home = catalog(h).await?;
    assert!(!home.stale);
    for id in [LIGHT, LAMP, EFFECT] {
        let e = home
            .entities
            .iter()
            .find(|e| e.entity_id == id)
            .ok_or("missing entity")?;
        assert!(e.available);
        assert_eq!(
            e.state,
            if on && id != EFFECT { "on" } else { "off" },
            "{id}"
        );
    }
    Ok(())
}

// Measure the actual result before asserting which follow-on utterances
// should withdraw. This keeps a missed withdrawal distinct from a failed
// request, a denied permission or merely suppressing a spoken confirmation.
async fn observe(label: &str, source: Arrival, text: &str, shadow: &str) -> Result<String> {
    let (release, hold) = oneshot::channel();
    let granted = source != Arrival::WithoutGrant;
    let (mut h, ha) = setup_with_audio(
        Mode::Healthy,
        false,
        60,
        true,
        |cfg| {
            if source == Arrival::Verifier {
                cfg.core.audio.parakeet_model = "stt/fixture".into();
            }
            if !granted {
                cfg.ha_controls.room_lighting.remove("escritorio");
                for id in [LIGHT, LAMP] {
                    cfg.ha_controls
                        .entities
                        .insert(id.into(), vec!["turn_on".into()]);
                }
            }
        },
        |inner| {
            Arc::new(SlowFirstAck {
                inner,
                release: Mutex::new(Some(hold)),
            })
        },
    )
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let grants = &h.config.ha_controls;
    grants.validate()?;
    grants.validate_room_lighting(&h.config.rooms)?;
    for id in [LIGHT, LAMP] {
        assert_eq!(grants.allows(id, "turn_off"), granted);
    }
    let mut seed = panel("seed", "turn_on");
    seed.entity_id = LIGHT.into();
    let receipt = h.client.execute_home_action(seed).await?.into_inner();
    assert_eq!(receipt.status, "confirmed");
    check_state(&mut h, true).await?;

    let mut events = room_events(&mut h).await?;
    let speaker = h.next_stop.clone();
    let playing = speaker.lock().await;
    h.capture_clip(TIME, direct("a")).await?;
    assert!(receive(&mut h.spoken).await?.starts_with("Son las"));
    let frame = receive(&mut h.played).await?;
    h.clock.advance(3);
    h.tail.answer("b", v1::CommandTailState::Quiet).await;
    let mut switch = direct("b");
    if source == Arrival::Verifier {
        switch.parakeet_shadow_text = OFF.into();
    }
    h.capture_clip(OFF, switch).await?;
    let b: Value = serde_json::from_str(&event(&mut events, Event::Turn, "b").await?.payload_json)?;
    assert_eq!(b["admitted"], true);
    assert_eq!(b["path"], "PATH_TYPE_FAST_DOMOTICS");
    let stop = receive(&mut h.cancelled).await?;
    assert_eq!(stop.barge_in_token, frame.barge_in_token);
    assert_eq!(stop.zone_id, "zone_escritorio");

    // Separate captures, same epoch unless deliberately changed. The test
    // clock advances independently of the held cancellation acknowledgement.
    if source != Arrival::SameStamp {
        h.clock.advance(3);
    }
    let mut c = direct("c");
    c.parakeet_shadow_text = shadow.into();
    match source {
        Arrival::Desk
        | Arrival::WithoutGrant
        | Arrival::Verifier
        | Arrival::SameStamp
        | Arrival::Age(_) => (),
        Arrival::Contested => c.uncontested_wake = false,
        Arrival::WeakWake => c.wake_score = 0.,
        Arrival::Ambiguous => c.ambiguous_source = true,
        Arrival::Continued => c.continues_segment = true,
        Arrival::Latency => c.parakeet_latency_ms = 1,
        Arrival::Living | Arrival::LivingSilent => c.room_id = "living".into(),
        Arrival::Cut => c.leading_speech_cut = true,
        Arrival::OtherEpoch => c.capture_epoch += 1,
        Arrival::FollowUp => {
            c.kind = Kind::FollowUp.into();
            c.wake_score = 0.;
            c.uncontested_wake = false;
            c.follow_up_of = "b".into();
            c.audio_start_bound_unix_ms = u64::try_from(h.clock.now())? - 2_001;
        }
    }
    let room = c.room_id.clone();
    if let Arrival::Age(age) = source {
        c.captured_at_unix_ms = u64::try_from(h.clock.now())?;
        c.audio_start_bound_unix_ms = c.captured_at_unix_ms - 2_001;
        c.rms = 0.3;
        c.follow_up_of = "b".into();
        h.clock.advance_ms(i64::try_from(age)?);
        let read = v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            compression_ratio: 1.1,
            no_speech_prob: 0.01,
            ..Default::default()
        };
        h.capture_scripted_at(c, 40960, vec![read]).await?;
    } else {
        h.capture_clip(text, c).await?;
    }
    let verdict = event(&mut events, Event::Turn, "c").await?;
    assert_eq!(verdict.room_id, room);
    let later: Value = serde_json::from_str(&verdict.payload_json)?;
    assert_eq!(later["admitted"], false, "{label}: {later}");
    if text == EXCLAIMED && shadow.contains('«') {
        assert_eq!(later["wake_gate"], "conflicting_address");
    }
    let reason = later["reason"]
        .as_str()
        .ok_or("missing decision")?
        .to_owned();
    assert_eq!(sent(&ha).await, ["light/turn_on"], "prior POST: {label}");
    release
        .send(())
        .map_err(|_| "cancel acknowledgement timed out")?;
    drop(playing);

    let playback = loop {
        let tts = event(&mut events, Event::Tts, "b").await?;
        let row: Value = serde_json::from_str(&tts.payload_json)?;
        if row["status"] != "started" {
            break row;
        }
    };
    let withdrawn = reason == WITHDRAWN;
    let sent_off = granted && !withdrawn;
    assert_eq!(
        playback["status"],
        if withdrawn { "cancelled" } else { "completed" },
        "{label}"
    );
    let actions = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(actions.len(), 1 + usize::from(sent_off), "{label}");
    for receipt in &actions {
        assert_eq!(receipt.entity_id, LIGHT);
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.effects.len(), 1);
        assert_eq!(receipt.effects[0].entity_id, LAMP);
        assert_eq!(receipt.effects[0].operation, receipt.operation);
        assert_eq!(receipt.effects[0].status, "confirmed");
    }
    assert_eq!(
        actions.iter().filter(|r| r.operation == "turn_off").count(),
        usize::from(sent_off)
    );
    check_state(&mut h, !sent_off).await?;
    let mut expected = Vec::new();
    if sent_off {
        expected.push("Luz apagada en el escritorio.");
    } else if !granted {
        expected.push("No pude enviar la orden.");
    }
    if source == Arrival::Living {
        expected.push("No hice cambios en la casa.");
    }
    // The other zone can finish its independent notice after B.
    let mut replies = Vec::new();
    for _ in &expected {
        replies.push(receive(&mut h.spoken).await?);
    }
    replies.sort();
    assert_eq!(replies, expected, "{label}");
    assert!(h.spoken.try_recv().is_err());
    println!(
        "{label}: reason={reason} tts={} off={} replies={}",
        playback["status"],
        usize::from(sent_off),
        replies.len()
    );
    assert_eq!(
        h.tail
            .requests
            .lock()
            .await
            .iter()
            .map(|r| (r.utterance_id.as_str(), r.room_id.as_str(), r.capture_epoch))
            .collect::<Vec<_>>(),
        [("b", "escritorio", 7)]
    );
    drop(events);
    h.stop().await?;
    let mut expected = vec!["light/turn_on"];
    if sent_off {
        expected.push("light/turn_off");
    }
    assert_eq!(sent(&ha).await, expected, "{label}");
    Ok(reason)
}

#[tokio::test]
async fn a_prohibition_only_controls_the_original_room_and_epoch() -> Result {
    for (label, source, text) in [
        ("command", Arrival::Desk, STOP),
        ("exclaimed", Arrival::Desk, "¡Nexa, no apagues la luz!"),
        ("remote", Arrival::Living, STOP),
        (
            "remote_named",
            Arrival::Living,
            "Nexa, no apagues la luz del escritorio.",
        ),
        ("child", Arrival::FollowUp, STOP),
        ("cut", Arrival::Cut, STOP),
        ("new_epoch", Arrival::OtherEpoch, STOP),
        (
            "no_grant",
            Arrival::WithoutGrant,
            "Nexa, no prendas la luz.",
        ),
    ] {
        let reason = observe(label, source, text, text).await?;
        assert_eq!(
            reason,
            match source {
                Arrival::Desk => WITHDRAWN,
                Arrival::Living | Arrival::FollowUp => "non_immediate:negation",
                Arrival::Cut => "preceding_speech_cut",
                Arrival::OtherEpoch | Arrival::WithoutGrant => "busy_recovery",
                _ => unreachable!("unexpected source"),
            },
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn no_withdrawal_on_an_incompatible_source_or_interpretation() -> Result {
    const PAUSE: &str = "Nexa. No apagues la luz.";
    const BUSY: &str = "busy_recovery";
    for (label, text, shadow, expected) in [
        ("shadow_quote", PAUSE, "Nexa. «No apagues la luz».", BUSY),
        ("shadow_question", PAUSE, "Nexa. ¿No apagues la luz?", BUSY),
        (
            "shadow_conflict",
            PAUSE,
            "Nexa. No prendas la luz.",
            REJECTED,
        ),
        (
            "other_light",
            "Nexa… no apagues la luz del living.",
            "",
            BUSY,
        ),
        (
            "other_device",
            "Nexa, por favor, no apagues el escritorio.",
            "",
            BUSY,
        ),
        ("opposite", "Nexa. No prendas la luz.", "", BUSY),
        (
            "no_address",
            "No apagues la luz.",
            "",
            "unverified_light_followup",
        ),
        (
            "other_assistant",
            "Alexa. No apagues la luz.",
            "",
            "unverified_wake",
        ),
        ("joined_bang", "Nexa!No apagues la luz.", "", REJECTED),
        ("domain", "Nexa.com no apagues la luz.", "", REJECTED),
        ("domain_no", "Nexa.no, no apagues la luz.", "", REJECTED),
        ("double_dot", "Nexa.. no apagues la luz.", "", BUSY),
        ("dot_comma", "Nexa., no apagues la luz.", "", BUSY),
        ("spaced_comma", "Nexa , no apagues la luz.", "", BUSY),
    ] {
        let reason = observe(label, Arrival::Desk, text, shadow).await?;
        assert_eq!(reason, expected, "{label}");
    }
    Ok(())
}

#[tokio::test]
async fn a_pause_after_the_name_or_an_opening_courtesy_preserves_the_prohibition() -> Result {
    let mut missed = vec![];
    for (label, text, shadow) in [
        ("period", "Nexa. No apagues la luz.", STOP),
        ("ellipsis", "Nexa… no apagues la luz.", STOP),
        ("dots", "Nexa... no apagues la luz.", ""),
        ("dash", "Nexa — no apagues la luz.", ""),
        ("short_dash", "Nexa – no apagues la luz, por favor.", ""),
        ("joined_period", "Nexa.no apagues la luz.", ""),
        ("shadow_only", STOP, "Nexa. No apagues la luz."),
        (
            "courtesy",
            "Nexa, por favor, no apagues la luz.",
            "Nexa por favor no apagués la luz",
        ),
        ("porfa", "Nexa, porfa no apagues la luz.", ""),
    ] {
        let reason = observe(label, Arrival::Desk, text, shadow).await?;
        if reason != WITHDRAWN {
            missed.push((label, reason));
        }
    }
    assert!(missed.is_empty(), "{missed:?}");
    Ok(())
}

#[tokio::test]
async fn a_paused_prohibition_can_also_stop_the_unsent_on() -> Result {
    for text in ["Nexa. No enciendas la luz.", "¡Nexa! No enciendas la luz."] {
        let trial = probe_switch(ON, text, false, "").await?;
        assert!(trial.pending_at_c);
        assert_eq!(trial.checks, ["b"]);
        assert_eq!(trial.later["admitted"], false);
        assert_eq!(trial.later["reason"], WITHDRAWN, "{trial:?}");
        assert_eq!(trial.playback["status"], "cancelled");
        assert!(trial.posts.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn an_exclaimed_name_can_only_veto_a_matching_unsent_local_switch() -> Result {
    let mut unexpected = vec![];
    for (label, source, text, shadow, expected) in [
        ("name_exclamation", Arrival::Desk, EXCLAIMED, "", WITHDRAWN),
        ("readers", Arrival::Verifier, EXCLAIMED, STOP, WITHDRAWN),
        ("second", Arrival::Verifier, STOP, EXCLAIMED, WITHDRAWN),
        (
            "fresh",
            Arrival::Age(9_999),
            EXCLAIMED,
            EXCLAIMED,
            WITHDRAWN,
        ),
        (
            "expired",
            Arrival::Age(10_000),
            EXCLAIMED,
            EXCLAIMED,
            REJECTED,
        ),
        ("no_second", Arrival::Verifier, EXCLAIMED, "", REJECTED),
        ("empty", Arrival::Latency, EXCLAIMED, "", REJECTED),
        ("whitespace", Arrival::Desk, EXCLAIMED, " ", REJECTED),
        (
            "other_operation",
            Arrival::Desk,
            EXCLAIMED,
            "Nexa, no prendas la luz.",
            REJECTED,
        ),
        (
            "quote",
            Arrival::Desk,
            EXCLAIMED,
            "Nexa, «no apagues la luz».",
            "unverified_wake",
        ),
        ("remote", Arrival::LivingSilent, EXCLAIMED, STOP, REJECTED),
        ("weak", Arrival::WeakWake, EXCLAIMED, STOP, REJECTED),
        ("same_stamp", Arrival::SameStamp, EXCLAIMED, STOP, REJECTED),
        ("new_epoch", Arrival::OtherEpoch, EXCLAIMED, STOP, REJECTED),
        ("followup", Arrival::FollowUp, EXCLAIMED, STOP, REJECTED),
        ("cut", Arrival::Cut, EXCLAIMED, STOP, "preceding_speech_cut"),
        ("contested", Arrival::Contested, EXCLAIMED, STOP, REJECTED),
        ("ambiguous", Arrival::Ambiguous, EXCLAIMED, STOP, REJECTED),
        ("continues", Arrival::Continued, EXCLAIMED, STOP, REJECTED),
    ] {
        let reason = observe(label, source, text, shadow).await?;
        if reason != expected {
            unexpected.push((label, reason, expected));
        }
    }
    assert!(unexpected.is_empty(), "{unexpected:?}");
    Ok(())
}

// The pending switch is always an authorized OFF. A punctuation-only
// difference may preserve the veto. Missing words must never be repaired.
#[tokio::test]
async fn a_standalone_name_preserves_one_courtesy_but_not_a_second_clause() -> Result {
    const FRONT: &str = "¡Nexa! Por favor, no apagues la luz.";
    const BACK: &str = "¡Nexa! No apagues la luz, por favor.";
    const PLAIN: &str = "Nexa! No apagues la luz.";
    const COMMA_FRONT: &str = "Nexa, por favor, no apagues la luz.";
    const COMMA_BACK: &str = "Nexa, no apagues la luz, por favor.";

    use Arrival::{Cut, Desk, LivingSilent, Verifier};
    let mut unexpected = vec![];
    for (label, source, text, shadow, expected) in [
        ("polite_front", Desk, FRONT, "", WITHDRAWN),
        ("polite_back", Desk, BACK, "", WITHDRAWN),
        ("no_opening", Desk, PLAIN, "", WITHDRAWN),
        ("closed_pair", Verifier, FRONT, COMMA_FRONT, WITHDRAWN),
        ("second_closed", Verifier, COMMA_BACK, BACK, WITHDRAWN),
        ("asr_pair", Verifier, PLAIN, STOP, WITHDRAWN),
        // An unmatched opening before a comma already takes the historical
        // notice path. No separate exclamation is inferred from that mark.
        (
            "opening_only",
            Desk,
            "¡Nexa, no apagues la luz.",
            "",
            WITHDRAWN,
        ),
        (
            "twice",
            Desk,
            "¡Nexa! Por favor, no apagues la luz, porfa.",
            "",
            REJECTED,
        ),
        (
            "clauses",
            Desk,
            "¡Nexa! No apagues la luz. No prendas el aire.",
            "",
            REJECTED,
        ),
        (
            "quoted",
            Desk,
            "¡Nexa! «No apagues la luz».",
            "",
            "unverified_wake",
        ),
        (
            "other",
            Desk,
            "Nexa! No apagues el aire, por favor.",
            "",
            REJECTED,
        ),
        ("remote", LivingSilent, PLAIN, "", REJECTED),
        (
            "other_verb",
            Verifier,
            BACK,
            "Nexa, no prendas la luz, por favor.",
            REJECTED,
        ),
        ("omitted", Verifier, FRONT, STOP, REJECTED),
        (
            "question",
            Verifier,
            BACK,
            "Nexa, ¿no apagues la luz, por favor?",
            REJECTED,
        ),
        ("no_read", Verifier, PLAIN, "", REJECTED),
        ("cut_plain", Cut, PLAIN, STOP, "preceding_speech_cut"),
    ] {
        let reason = observe(label, source, text, shadow).await?;
        if reason != expected {
            unexpected.push((label, reason, expected));
        }
    }
    assert!(unexpected.is_empty(), "{unexpected:?}");
    Ok(())
}
