//! A silent endpoint and two identical transcripts cannot erase a correction.
use super::*;

#[tokio::test]
async fn a_weather_explanation_must_not_hide_a_subsequent_cancellation() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.utterance(
        "positive",
        "Nexa, apagá la luz del living, hace frío.",
        Kind::Command,
    )
    .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    let sent = [json!(["/api/services/light/turn_off", {"entity_id": LIVING}])];
    assert_eq!(posts(&ha).await?, sent);
    for (id, text) in [
        (
            "cancel",
            "Nexa, prendé la luz del living, hace frío, perdón, cancelá.",
        ),
        ("negative", "Nexa, prendé la luz del living, llueve, no."),
        (
            "quote",
            "Nexa, prendé la luz del living, está lloviendo, entre comillas.",
        ),
    ] {
        h.clock.advance(12);
        h.utterance(id, text, Kind::Command).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if turn["admitted"] == true {
            receive(&mut h.spoken).await?;
            h.playback().await?;
        }
        assert_eq!(posts(&ha).await?, sent, "{id}: {turn}");
    }
    h.stop().await
}
