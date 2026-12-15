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
