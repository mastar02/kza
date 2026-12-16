//! Two independently addressed readings, same explicit local room and operation.
//! Start off, then alternate the **whole** plan so every leaf has to change.
use super::*;

const ON: &str = "Nexa, porfa, prendé el escritorio.";
const OFF: &str = "Nexa, apagame el escritorio, por favor.";

#[tokio::test]
async fn two_local_requests_change_both_leaves_in_order() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let mut expected = vec![];
    for (i, (text, other)) in [
        (ON, "Nexa porfa prende el escritorio."),
        (OFF, "Nexa apagame el escritorio por favor."),
        (
            "Nexa, por favor encendé el escritorio.",
            "Nexa, por favor, encende el escritorio.",
        ),
        (
            "Nexa porfa apagá el escritorio",
            "Nexa, porfa, apaga el escritorio!",
        ),
        (
            "Nexa, prendeme el escritorio, porfa.",
            "Nexa prendeme el escritorio porfa.",
        ),
        (
            "Nexa, por favor, apagame el escritorio.",
            "Nexa por favor apagame el escritorio.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(60);
        let id = format!("paired-room-{i}");
        let mut clip = multi_rate_clip(&h, &id, other);
        clip.wake_score = 0.60;
        h.capture_clip(text, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{i}: {turn}");
        assert_eq!(turn["multi_rate_gate"], "matched", "{i}: {turn}");
        assert_eq!(turn["reason"], "verified_multi_rate_wake");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        let reply = receive(&mut h.spoken).await?;
        if i % 2 == 0 {
            expected.extend(["light/turn_on", "switch/turn_on"]);
            assert_eq!(
                reply,
                "Luces encendidas y Cosmos activado en el escritorio."
            );
        } else {
            expected.extend(["switch/turn_off", "light/turn_off"]);
            assert_eq!(reply, "Cosmos detenido y luces apagadas en el escritorio.");
        }
        h.playback().await?;
        assert_eq!(sent(&ha).await, expected, "{i}");
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(sent(&ha).await, expected);
    Ok(())
}

#[tokio::test]
async fn both_courteous_forms_must_be_unambiguous_commands() -> Result {
    for (i, (a, b)) in [
        (ON, "Nexa, porfa, aprende el escritorio."),
        (ON, "Nexa, porfa, prendé el escritorio?!"),
        (ON, "Nexa, porfa, ¿prendé el escritorio?"),
        (ON, "Nexa, porfa, «prendé el escritorio»."),
        (ON, "Nexa, porfa. Prendé el escritorio."),
        (ON, "Nexa, porfa, prendé el living."),
        (ON, "Nexa, porfa, prendé la luz del escritorio."),
        (ON, "Nexa, porfa, apagá el escritorio."),
        (ON, "Nexa, porfa, no prendé el escritorio."),
        (ON, "Alexa, porfa, prendé el escritorio."),
        (ON, "Nexa, porfa, prendé el escritorio, no, mejor no."),
        (ON, "Nexa, porfa, prendé el escritorio y la cocina."),
        (ON, "Nexa, porfa, prendé el escritorio si llego."),
        (OFF, "Nexa, apagame el escritorio. Por favor."),
        (OFF, "Nexa, apagame el escritorio, ¿por favor?"),
        (OFF, "Nexa, apagame el escritorio, por favor?!"),
        (OFF, "Nexa, apagame el escritorio, por favor, mañana."),
        (OFF, "Nexa, Alexa, apagame el escritorio, por favor."),
        (OFF, "Nexa, «apagame el escritorio», por favor."),
    ]
    .into_iter()
    .enumerate()
    {
        for (j, (text, other)) in [(a, b), (b, a), (b, b)].into_iter().enumerate() {
            // The alternate target or operation can itself be a valid request.
            if j == 2
                && matches!(
                    b,
                    "Nexa, porfa, prendé la luz del escritorio."
                        | "Nexa, porfa, apagá el escritorio."
                )
            {
                continue;
            }
            deny(text, other, &format!("conflict-{i}-{j}"), |_| {}).await?;
        }
    }
    Ok(())
}

async fn deny(
    text: &str,
    other: &str,
    id: &str,
    change: impl FnOnce(&mut v1::AudioUtterance),
) -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let mut clip = multi_rate_clip(&h, id, other);
    change(&mut clip);
    h.capture_clip(text, clip).await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    assert_ne!(turn["reason"], "verified_multi_rate_wake", "{id} {turn}");
    h.stop().await?;
    assert!(sent(&ha).await.is_empty(), "{id} {turn}");
    Ok(())
}

#[tokio::test]
async fn courtesy_does_not_replace_acoustic_evidence() -> Result {
    for (i, text) in [ON, OFF].into_iter().enumerate() {
        for j in 0..6 {
            deny(text, text, &format!("acoustic-{i}-{j}"), |clip| match j {
                0 => clip.uncontested_wake = false,
                1 => clip.ambiguous_source = true,
                2 => clip.wake_score = 0.599,
                3 => clip.leading_speech_cut = true,
                4 => clip.parakeet_shadow_text.clear(),
                _ => clip.audio_start_bound_unix_ms -= 2100,
            })
            .await?;
        }
    }
    Ok(())
}
