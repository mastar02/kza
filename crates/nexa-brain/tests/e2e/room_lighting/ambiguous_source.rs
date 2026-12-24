//! A microphone winner need not identify the speaker's room.
use super::*;

const ROOM_PROMPT: &str = "Repetí mi nombre y el pedido con la habitación.";

fn tied(id: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.98,
        ambiguous_source: true,
        ..Default::default()
    }
}

#[tokio::test]
async fn local_shortcuts_and_indirect_requests_cannot_restore_the_missing_room() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    for (i, text) in [
        "¡Nexa! ¡Prendé la luz!",
        "Nexa, poné la luz al 40 por ciento",
        "Nexa, poné la luz amarilla",
        "¡Nexa! ¡Poné la luz amarilla!",
        "Nexa, ¿cómo está la luz?",
        "Nexa, tengo poca luz",
        "Nexa, poné un temporizador de 5 minutos",
        "Nexa, anunciá: «Prendé la luz del living»",
        "Next up, prendé la luz",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("blocked-{i}");
        let mut clip = tied(&id);
        // Even a contradictory producer flag cannot restore a local target.
        clip.uncontested_wake = true;
        h.capture_clip(text, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["reason"], "ask_explicit_room", "{text} {turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert_eq!(receive(&mut h.spoken).await?, ROOM_PROMPT, "{text}");
        h.playback().await?;
        assert!(sent(&ha).await.is_empty(), "{text}");
        assert!(h.queries.try_recv().is_err(), "{text}");
    }
    h.stop().await
}

#[tokio::test]
async fn vetoes_precede_the_room_prompt_and_a_clock_query_keeps_its_answer() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    private_review::private_mode(&mut h, true).await?;
    let named = "Nexa, prendé la luz";
    for (id, text, shadow, cut, reason) in [
        ("quote", named, named, true, "preceding_speech_cut"),
        (
            "mismatch",
            named,
            "Nexa, apagá la luz",
            false,
            "conflicting_action_evidence",
        ),
        (
            "unnamed",
            "Prendé la luz",
            "Prendé la luz",
            false,
            "unverified_wake",
        ),
        (
            "other",
            "Alexa, prendé la luz",
            "",
            false,
            "unverified_wake",
        ),
    ] {
        let mut clip = tied(id);
        clip.parakeet_shadow_text = shadow.into();
        clip.leading_speech_cut = cut;
        h.capture_clip(text, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{id} {turn}");
        assert_eq!(turn["reason"], reason, "{id} {turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    assert!(h.spoken.try_recv().is_err());
    h.capture_clip("Nexa, no prendas la luz", tied("negation"))
        .await?;
    assert_eq!(receive(&mut h.spoken).await?, "No hice cambios en la casa.");
    h.playback().await?;
    h.capture_clip("Nexa, ¿qué hora es?", tied("time")).await?;
    let spoken = receive(&mut h.spoken).await?;
    assert!(
        spoken.starts_with("Son las ") || spoken.starts_with("Es la "),
        "{spoken}"
    );
    h.playback().await?;
    h.capture_from(
        "escritorio",
        "after-time",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    assert!(sent(&ha).await.is_empty());
    h.stop().await
}

#[tokio::test]
async fn a_tie_requires_the_room_even_for_a_clear_command_with_matching_text() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    let text = "Nexa, prendé la luz";
    for (id, shadow) in [("tied", ""), ("matching", text)] {
        let mut clip = tied(id);
        clip.parakeet_shadow_text = shadow.into();
        h.capture_clip(text, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(
            sent(&ha).await,
            Vec::<String>::new(),
            "{id}: {turn} {reply}"
        );
        assert_eq!(reply, ROOM_PROMPT);
        assert_eq!(turn["reason"], "ask_explicit_room");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    h.capture_from(
        "escritorio",
        "orphan",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(sent(&ha).await.is_empty());
    assert!(h.spoken.try_recv().is_err());
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
async fn an_explicit_destination_keeps_the_whole_room_distinct_from_its_lights() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    for (id, text, reply) in [
        (
            "room",
            "Nexa, prendé el escritorio",
            "Luces encendidas y Cosmos activado en el escritorio.",
        ),
        (
            "light",
            "Nexa, apagá la luz del escritorio",
            "Luz apagada en el escritorio.",
        ),
    ] {
        h.capture_clip(text, tied(id)).await?;
        assert_eq!(receive(&mut h.spoken).await?, reply);
        h.playback().await?;
    }
    assert_eq!(
        sent(&ha).await,
        ["light/turn_on", "switch/turn_on", "light/turn_off"]
    );
    h.clock.advance(1);
    h.capture_from(
        "escritorio",
        "not-local",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.spoken.try_recv().is_err());
    h.capture_from(
        "escritorio",
        "fresh",
        "Nexa, prendé la luz",
        Kind::Command,
        0.98,
        "",
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz encendida en el escritorio."
    );
    h.playback().await?;
    assert_eq!(
        sent(&ha).await,
        [
            "light/turn_on",
            "switch/turn_on",
            "light/turn_off",
            "light/turn_on"
        ]
    );
    h.stop().await
}

#[tokio::test]
async fn guarded_peer_off_blocks_unscoped_room_keeps_explicit_and_clear_lead() -> Result {
    let (mut h, ha) = setup(Mode::Healthy).await?;
    let mut events = room_events(&mut h).await?;
    let mut nearby = v1::AudioUtterance {
        utterance_id: "nearby-off".into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.72,
        uncontested_wake: false,
        ambiguous_source: true,
        ..Default::default()
    };
    h.capture_clip("Nexa, apagá la luz", nearby.clone()).await?;
    let turn: Value = serde_json::from_str(
        &event(&mut events, Event::Turn, "nearby-off")
            .await?
            .payload_json,
    )?;
    assert_eq!(turn["reason"], "ask_explicit_room");
    assert_eq!(receive(&mut h.spoken).await?, ROOM_PROMPT);
    h.playback().await?;
    assert!(sent(&ha).await.is_empty());

    nearby.utterance_id = "nearby-explicit".into();
    h.capture_clip("Nexa, apagá la luz del escritorio", nearby)
        .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz apagada en el escritorio."
    );
    h.playback().await?;
    assert_eq!(sent(&ha).await, ["light/turn_off"]);

    h.clock.advance(2);
    let weaker = v1::AudioUtterance {
        utterance_id: "weaker-off".into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.72,
        uncontested_wake: false,
        ambiguous_source: false,
        ..Default::default()
    };
    h.capture_clip("Nexa, apagá la luz", weaker).await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz apagada en el escritorio."
    );
    h.playback().await?;
    assert_eq!(sent(&ha).await, ["light/turn_off", "light/turn_off"]);
    h.stop().await
}
