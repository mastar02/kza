//! A complete request to the speaker's own desk is a two-effect command.
//! Run each case from a fresh simulated home, including the negative cases.
use super::*;

const ON: &str = "Nexa, ¿me podés prender el escritorio?";
const OFF: &str = "Nexa, ¿me apagás el escritorio?";

macro_rules! requests {
    ($($label:ident, $goal:ident, $phrase:expr, $action:literal, $evidence:ident;)*) => {$(
        #[tokio::test]
        async fn $label() -> Result {
            trial(stringify!($label),$goal,$phrase,$action,Evidence::$evidence).await
        }
    )*};
}

requests! {
    direct_on, RoomOn, ON, true, Reference;
    direct_off, RoomOff, OFF, true, Reference;
    offer_off, RoomOff, "Nexa, ¿me podés apagar el escritorio?", true, AtFloor;
    present_on, RoomOn, "Nexa, ¿me prendés el escritorio?", true, AtFloor;
    terminal, RoomOff, "Nexa, ¿me apagás el escritorio, por favor?", true, Reference;
    separated, RoomOn, "Nexa. ¿Me podés prender el escritorio, porfa?", true, Reference;
    plain, RoomOn, "Nexa me podes prender el escritorio?", true, AtFloor;
    missing_accent, RoomOff, "Nexa, me apagas el escritorio?", true, Reference;
    synonym, RoomOn, "Nexa, ¿me podés encender el escritorio?", true, Reference;

    low, RoomOn, ON, false, BelowFloor;
    weak, RoomOff, OFF, false, LowConfidence;
    rival, RoomOn, ON, false, Contested;
    ambiguous, RoomOff, OFF, false, Ambiguous;
    missing_start, RoomOn, ON, false, Cut;
    partial, RoomOff, OFF, false, Continuation;
    parent, RoomOn, ON, false, HasParent;
    another, RoomOff, OFF, false, Attempted;
    matching, RoomOn, ON, false, Same;
    conflict, RoomOff, OFF, false, Conflicting;
    verifier, RoomOn, ON, false, MissingVerifier;
    shared, RoomOn, ON, false, Shared;

    retract, RoomOff, "Nexa, ¿me apagás el escritorio? Mejor no.", false, Reference;
    correction, RoomOn, "Nexa, ¿me podés prender el escritorio? Perdón, el living.", false, Reference;
    later, RoomOff, "Nexa, ¿me apagás el escritorio mañana?", false, Reference;
    cancelled, RoomOn, "Nexa, ¿me podés prender el escritorio, no, cancelá?", false, Reference;
    quoted, RoomOff, "Nexa, «¿me apagás el escritorio?»", false, Reference;
    example, RoomOn, "Nexa, la frase es ¿me podés prender el escritorio?", false, Reference;
    negative, RoomOff, "Nexa, ¿no me apagás el escritorio?", false, Reference;
    inside, RoomOff, "Nexa, ¿me podés no apagar el escritorio?", false, Reference;
    ability, RoomOn, "Nexa, ¿podés prender el escritorio?", false, Reference;
    past, RoomOn, "Nexa, ¿me prendiste el escritorio?", false, Reference;
    quoted_name, RoomOff, "Decile a Nexa, ¿me apagás el escritorio?", false, Reference;
    split_name, RoomOn, "Next up, ¿me podés prender el escritorio?", false, Reference;
    no_name, RoomOff, "¿Me apagás el escritorio?", false, Reference;
    other_name, RoomOff, "Alexa, ¿me apagás el escritorio?", false, Reference;
    second_name, RoomOff, "Nexa, ¿me apagás el escritorio, Alexa?", false, Reference;
    two, RoomOn, "Nexa, ¿me prendés el escritorio y el aire?", false, Reference;
    condition, RoomOff, "Nexa, ¿me apagás el escritorio si salgo?", false, Reference;
    incomplete, RoomOff, "Nexa, ¿me apagás el escritorio", false, Reference;
    punctuation, RoomOn, "Nexa, ¿me podés prender? El escritorio.", false, Reference;
    wrong_target, RoomOn, "Nexa, ¿me prendés la oficina?", false, Reference;
    ambiguous_statement, RoomOff, "Nexa, me apagás el escritorio.", false, Reference;
    unrelated, RoomOff, "Nexa, ¿me decís si apagás el escritorio?", false, Reference;
    other_beneficiary, RoomOff, "Nexa, ¿le apagás el escritorio?", false, Reference;
    compound, RoomOff, "Nexa, ¿me apagás el escritorio? ¿Qué hora es?", false, Reference;
}

// The loopback recorder catches both model requests and device POSTs.
// An exact request without its evidence must stop before either one.
use v1::CommandTailState as Tail;

fn primary(room: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        room_id: room.into(),
        utterance_id: TRIAL.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    }
}

async fn denied(
    text: &str,
    packet: v1::AudioUtterance,
    tail: Tail,
    configure: impl FnOnce(&mut nexa_config::LoadedBundle),
) -> Result {
    let (mut h, ha) = setup_with_policy(Mode::Healthy, false, 1, true, configure).await?;
    let mut events = room_events(&mut h).await?;
    h.tail.answer(TRIAL, tail).await;
    let source = packet.room_id.clone();
    h.capture_clip(text, packet).await?;
    let row = event(&mut events, Event::Turn, TRIAL).await?;
    assert_eq!(row.room_id, source);
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["admitted"], false, "{source} {text}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    let expected = match tail {
        Tail::Continued => Some("speech_continued"),
        Tail::Unspecified => Some("speech_tail_unavailable"),
        _ => None,
    };
    if let Some(reason) = expected {
        assert_eq!(turn["reason"], reason);
    }
    assert_eq!(
        h.tail.requests.lock().await.len(),
        usize::from(expected.is_some())
    );
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert!(receipts.is_empty());
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    drop(events);
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn other_microphones_do_not_inherit_the_desk() -> Result {
    for source in ["living", "cocina", "hall"] {
        for text in [ON, OFF] {
            denied(text, primary(source), Tail::Quiet, |_| {}).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn every_leaf_and_both_directions_must_be_permitted() -> Result {
    for text in [ON, OFF] {
        denied(text, primary("escritorio"), Tail::Quiet, |cfg| {
            // The loader refuses an incomplete binding before a microphone
            // can speak. Exercise each grant there, then load the valid
            // lamp-only configuration and rule out a voice fallback to it.
            let policy = &mut cfg.ha_controls;
            policy.validate().unwrap();
            for id in [LIGHT, LAMP, EFFECT] {
                for keep in ["turn_on", "turn_off"] {
                    let mut incomplete = policy.clone();
                    incomplete
                        .entities
                        .insert(id.to_owned(), vec![keep.to_owned()]);
                    assert!(incomplete.lighting_for("escritorio").is_none());
                    assert!(incomplete.validate().is_err());
                }
            }
            assert!(policy.room_lighting.remove("escritorio").is_some());
            policy.validate().unwrap();
        })
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn no_second_chance_through_chat() -> Result {
    for text in [ON, OFF] {
        for tail in [Tail::Continued, Tail::Unspecified] {
            denied(text, primary("escritorio"), tail, |_| {}).await?;
        }
        for suffix in [" No.", " Mejor no.", " Cancelá.", " Perdón, el living."] {
            denied(
                &format!("{text}{suffix}"),
                primary("escritorio"),
                Tail::Quiet,
                |_| {},
            )
            .await?;
        }
        for tag in [Kind::RecoveredCommand, Kind::MultiRateWake] {
            let mut packet = primary("escritorio");
            packet.kind = tag.into();
            denied(text, packet, Tail::Quiet, |_| {}).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_same_recording_cannot_repeat_or_authorize_a_child() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let packet = primary("escritorio");
    h.tail.answer(TRIAL, Tail::Quiet).await;
    h.capture_clip(ON, packet.clone()).await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, TRIAL).await?.payload_json)?;
    assert_eq!(turn["admitted"], true);
    assert_eq!(turn["reason"], "direct_desk_question");
    assert_eq!(receive(&mut h.spoken).await?, RoomOn.reply());
    h.playback().await?;
    let _ = event(&mut events, Event::Tts, TRIAL).await?;
    let _ = event(&mut events, Event::Tts, TRIAL).await?;
    h.capture_clip(ON, packet).await?;
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let view = h.client.get_health(v1::Empty {}).await?.into_inner();
            if view.detail.split("; ").any(|s| s == "duplicate_captures=1") {
                return Ok::<(), tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    h.clock.advance(3);
    h.capture_clip(
        OFF,
        v1::AudioUtterance {
            utterance_id: "child".into(),
            room_id: "escritorio".into(),
            follow_up_of: TRIAL.into(),
            kind: Kind::FollowUp.into(),
            capture_epoch: 7,
            ..Default::default()
        },
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(receipts.len(), 1);
    RoomOn.plan().unwrap().check_receipt(&receipts[0]);
    assert_eq!(h.tail.requests.lock().await.len(), 1);
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on", "switch/turn_on"]);
    Ok(())
}

#[tokio::test]
async fn only_confirmed_steps_can_advance_the_plan() -> Result {
    for (label, goal, text) in [
        ("second_rejected", RejectSecond, ON),
        ("second_silent", UnobservedSecond, ON),
        ("stop_rejected", RejectStop, OFF),
        ("stop_silent", UnobservedStop, OFF),
    ] {
        trial(label, goal, text, true, Evidence::Reference).await?;
    }
    Ok(())
}
