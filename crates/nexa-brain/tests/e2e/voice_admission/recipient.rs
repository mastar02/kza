//! The simulated service log distinguishes a denied turn from an accepted
//! HTTP request. Nothing in this test confirms any physical switch.
use super::*;

const LOCAL: &str = "Nexa, apagá la luz";

#[tokio::test]
async fn an_address_to_another_assistant_does_not_send_even_one_part() -> Result {
    for mode in ["legacy", "private", "paused"] {
        let (mut h, ha, mut events) = setup().await?;
        if mode != "legacy" {
            private_review::private_mode(&mut h, true).await?;
            if mode == "paused" {
                private_review::private_mode(&mut h, false).await?;
            }
        }
        let rival = "Alexa, apagá la luz";
        let timer = "Nexa, poné un temporizador, Siri, de dos segundos";
        let lamps = "Nexa, apagá la luz del living y, Alexa, prendé la luz del hall";
        let quoted = "Nexa, podés, «apagá la luz»";
        for (i, (first, second)) in [
            (rival, ""),
            (rival, rival),
            (rival, LOCAL),
            (LOCAL, rival),
            ("Nexa, Alexa, apagá la luz", LOCAL),
            ("Nexa, por favor, Alexa, podés apagar la luz", ""),
            ("Nexa, podés, Alexa, leeme la lista de compras", ""),
            (timer, timer),
            (lamps, lamps),
            (LOCAL, quoted),
            (quoted, LOCAL),
            ("Nexa, me podés «decir qué temperatura hace»", ""),
            ("Nexa, ¿qué hora es?", "Nexa, me podés «decir qué hora es»"),
            (
                "Nexa, leeme la lista de compras",
                "Nexa, me podés «leer la lista de compras»",
            ),
            ("Nexa, leeme la lista de compras, casa, por favor", ""),
            (
                "Nexa, leeme la lista de compras",
                "Nexa, podés por «leeme la lista de compras»",
            ),
            (
                "Nexa, leeme la lista de compras",
                "Nexa, querés «leer la lista de compras»",
            ),
            (
                "Nexa, leeme la lista de compras",
                "Nexa, me podés, casa, leer la lista de compras",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            h.clock.advance(12);
            let id = format!("recipient-{mode}-{i}");
            h.capture_from("living", &id, first, Kind::Command, 0.96, second)
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], false, "{id} {turn}");
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            assert!(posts(&ha).await?.is_empty(), "{id}");
            assert!(h.spoken.is_empty() && h.queries.is_empty(), "{id}");
        }
        // A clear request in the same room must still be eligible. Check the
        // exact service, polarity, target and number of posts.
        h.clock.advance(12);
        h.capture_from("living", "local-off", LOCAL, Kind::Command, 0.96, LOCAL)
            .await?;
        let turn: Value = serde_json::from_str(
            &event(&mut events, Event::Turn, "local-off")
                .await?
                .payload_json,
        )?;
        assert_eq!(turn["admitted"], true, "{mode} {turn}");
        assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
        h.playback().await?;
        h.stop().await?;
        assert_eq!(
            posts(&ha).await?,
            vec![json!(["/api/services/light/turn_off", {"entity_id": LIVING}])],
            "{mode}"
        );
    }
    Ok(())
}
