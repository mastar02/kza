//! Compound admission must reject the whole plan before its first effect.
use super::*;

const ROOM_PROMPT: &str = "Repetí mi nombre y el pedido con la habitación.";

fn tied(room: &str, id: &str, text: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: room.into(),
        kind: Kind::Command.into(),
        wake_score: 0.98,
        ambiguous_source: true,
        parakeet_shadow_text: text.into(),
        ..Default::default()
    }
}

#[tokio::test]
async fn matching_a_global_scene_slug_does_not_verify_the_spoken_room() -> Result {
    // This reviewed global ID spells the entire request, but there is no
    // reviewed scene.living_lectura. The elected room cannot settle it.
    let (mut h, ha, _) = setup_with_scene("scene.lectura_del_living").await?;
    let text = "Nexa, activá la escena lectura del living";
    for room in ["living", "hall"] {
        h.capture_clip(text, tied(room, &format!("slug-{room}"), text))
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, ROOM_PROMPT, "{room}");
        h.playback().await?;
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn only_an_independent_typed_target_can_validate_a_model_proposal() -> Result {
    let implicit = "¿podés por favor encender la luz?";
    let wrong = "¿podés por favor encender la luz de la cocina?";
    let explicit = "¿podés por favor encender la luz del living?";
    let cases = [
        (implicit, "turn_on", 0.99),
        (wrong, "turn_on", 0.99),
        (explicit, "turn_on", 0.99),
    ];
    let (mut h, ha, llm) = suggested_living_actions(&cases).await?;
    for (id, room, phrase, expected_calls) in [
        ("implicit", "living", implicit, 0),
        ("wrong", "living", wrong, 1),
        ("explicit", "hall", explicit, 2),
    ] {
        let text = format!("Nexa, {phrase}");
        h.capture_clip(&text, tied(room, id, "")).await?;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(
            llm.received_requests()
                .await
                .ok_or("missing model requests")?
                .len(),
            expected_calls,
            "{id} {reply}"
        );
        if phrase == explicit {
            assert_eq!(reply, "Mandé la orden.");
            assert_eq!(
                posts(&ha).await?,
                [json!(["/api/services/light/turn_on", {"entity_id":LIVING}]),]
            );
        } else {
            if phrase == implicit {
                assert_eq!(reply, ROOM_PROMPT);
            }
            assert!(posts(&ha).await?.is_empty(), "{id} {reply}");
        }
        h.clock.advance(10);
    }
    h.stop().await
}

#[tokio::test]
async fn a_permitted_climate_action_still_needs_a_spoken_destination() -> Result {
    let (mut h, ha) = climate_setup().await?;
    for (i, text) in [
        "Nexa, prendé el aire",
        "Nexa, prendé el aire en frío",
        "Nexa, poné el aire a 22 grados",
        "Nexa, poné el aire en modo frío y poné el aire a 22 grados",
    ]
    .into_iter()
    .enumerate()
    {
        h.capture_clip(text, tied("living", &format!("climate-{i}"), text))
            .await?;
        assert_eq!(receive(&mut h.spoken).await?, ROOM_PROMPT, "{text}");
        h.playback().await?;
        assert!(posts(&ha).await?.is_empty(), "{text}");
    }
    let text = "Nexa, poné el aire del living a 22 grados";
    h.capture_clip(text, tied("hall", "explicit-climate", text))
        .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [
            json!(["/api/services/climate/set_temperature", {"entity_id":"climate.aire_living","temperature":22.0}]),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn check_all_parts_before_a_named_light_or_a_reviewed_scene_can_run() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (i, text) in [
        "Nexa, prendé la luz del hall y apagá la luz",
        "Nexa, prendé la luz y apagá la luz del hall",
        "Nexa, activá la escena lectura",
        "Nexa, prendé la luz del hall y activá la escena lectura",
        "Nexa, poné un temporizador de 5 minutos y apagá la luz del living",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("part-{i}");
        h.capture_clip(text, tied("living", &id, text)).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["reason"], "ask_explicit_room", "{text} {turn}");
        assert_eq!(receive(&mut h.spoken).await?, ROOM_PROMPT, "{text}");
        h.playback().await?;
        assert!(posts(&ha).await?.is_empty(), "{text} {turn}");
    }
    let unnamed = "Nexa, activá una escena.";
    h.capture_clip(unnamed, tied("living", "unnamed", unnamed))
        .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "¿Qué escena querés activar? Decí mi nombre y después pedime activar la escena con su nombre y la habitación."
    );
    h.playback().await?;
    assert!(posts(&ha).await?.is_empty());

    let scene = "Nexa, activá la escena lectura del living";
    h.capture_clip(scene, tied("hall", "named", scene)).await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    let both = "Nexa, prendé la luz del living y apagá la luz del hall";
    h.capture_clip(both, tied("hall", "both", both)).await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Mandé la orden. Mandé la orden."
    );
    h.playback().await?;
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [
            json!(["/api/services/light/turn_on",{"entity_id":LIVING,"brightness_pct":70}]),
            json!(["/api/services/light/turn_on",{"entity_id":LIVING}]),
            json!(["/api/services/light/turn_off",{"entity_id":HALL}]),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn an_implicit_target_cannot_suppress_a_security_refusal() -> Result {
    let (mut h, ha, _) = setup().await?;
    for (i, text) in [
        "Nexa, prendé la luz y apagá la luz de la cocina y cerrá la puerta con llave",
        "Nexa, cerrá la puerta con llave y prendé la luz y activá la escena lectura",
    ]
    .into_iter()
    .enumerate()
    {
        h.capture_clip(text, tied("living", &format!("refusal-{i}"), text))
            .await?;
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(spoken.matches("cerraduras").count(), 1, "{text} {spoken}");
        assert!(spoken.contains("No hice cambios"), "{text} {spoken}");
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}
