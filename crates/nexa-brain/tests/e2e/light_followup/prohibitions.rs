use super::*;

#[tokio::test]
async fn private_prohibitions_with_clitics_stay_local_without_admission_or_arming() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for private in [true, false] {
        private_review::private_mode(&mut h, private).await?;
        for (i, text) in [
            "Nexa, no la prendas",
            "Nexa, no me la apagues, por favor.",
            "Nexa, nunca prendas la luz",
            "Nexa, jamás apagués el escritorio.",
            "Nexa, no prendas la luz.",
            "Nexa, no la apagues ahora.",
            "Nexa, todavía no me la apagues.",
            "Nexa, no lo prendas por ahora.",
            "Nexa, tampoco prendas el escritorio ahora.",
            "Nexa, no prendas todavía.",
        ]
        .into_iter()
        .enumerate()
        {
            h.clock.advance(10);
            let id = format!("prohibition-{private}-{i}");
            h.capture_from("escritorio", &id, text, Kind::Command, 0.94, "")
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], false, "{text} {turn}");
            assert_eq!(turn["path"], "PATH_TYPE_REJECTED", "{text} {turn}");
            assert_eq!(receive(&mut h.spoken).await?, "No hice cambios en la casa.");
            h.playback().await?;
            assert!(h.queries.try_recv().is_err());
            assert!(posts(&ha).await.is_empty());
        }
    }
    h.capture_from(
        "escritorio",
        "after-prohibition",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    h.stop().await?;
    assert!(posts(&ha).await.is_empty());
    Ok(())
}
