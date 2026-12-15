//! Synthetic transcripts through the real voice and HA paths. No state stream:
//! an HTTP success here is only an accepted request, never a confirmed effect.
use super::*;

const LIVING: &str = "light.grupo_living";
const HALL: &str = "light.pasillo";

async fn setup() -> Result<(Harness, MockServer, tonic::Streaming<v1::LiveRuntimeEvent>)> {
    let ha = MockServer::start().await;
    for id in [LIVING, HALL] {
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{id}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "entity_id": id, "state": "off",
                "attributes": {"supported_color_modes": ["brightness"]}
            })))
            .mount(&ha)
            .await;
    }
    for operation in ["turn_on", "turn_off"] {
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{operation}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            for (room, id) in [("living", LIVING), ("hall", HALL)] {
                if let Some(r) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == room) {
                    r.default_light = Some(id.into());
                }
                cfg.ha_controls.entities.insert(
                    id.into(),
                    vec!["turn_on".into(), "turn_off".into(), "brightness".into()],
                );
            }
        },
        true,
    )
    .await?;
    let events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner();
    Ok((h, ha, events))
}

async fn posts(ha: &MockServer) -> Result<Vec<Value>> {
    ha.received_requests()
        .await
        .ok_or("recording disabled")?
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| Ok(json!([r.url.path(), r.body_json::<Value>()?])))
        .collect()
}

#[tokio::test]
async fn one_capture_is_consumed_once_even_if_resent_from_another_room() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let request = "Nexa, prendé la luz";
    let expected = json!(["/api/services/light/turn_on", {"entity_id": LIVING}]);
    h.capture_from("living", "first", request, Kind::Command, 0.8, "")
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    event(&mut events, Event::Tts, "first").await?;
    assert_eq!(posts(&ha).await?, std::slice::from_ref(&expected));

    for (i, (room, text)) in [
        ("living", request),
        ("hall", "Nexa, apagá la luz del living"),
    ]
    .into_iter()
    .enumerate()
    {
        h.capture_from(room, "first", text, Kind::Command, 0.8, "")
            .await?;
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
                if detail
                    .split("; ")
                    .any(|field| field == format!("duplicate_captures={}", i + 1))
                    || posts(&ha).await?.len() > 1
                {
                    return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await??;
        assert_eq!(posts(&ha).await?, std::slice::from_ref(&expected));
        assert!(h.modes.try_recv().is_err());
        assert!(h.spoken.try_recv().is_err());
    }

    // A genuinely new capture of the exact same words must still work.
    h.capture_from("living", "second", request, Kind::Command, 0.8, "")
        .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    assert_eq!(posts(&ha).await?, [expected.clone(), expected]);
    h.stop().await
}

#[tokio::test]
async fn contradictory_transcripts_never_send_or_authorize_a_followup() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    let primary = "Nexa, prendé la luz.";
    let dim = "Nexa, poné la luz al 40 por ciento";
    let both = "Nexa, prendé la luz del living y apagá la luz del hall";
    for (i, (text, other)) in [
        (primary, "Nexa, apagá la luz."),
        (primary, "Nexa, no prendas la luz."),
        (primary, "Nexa, prendé la luz del hall."),
        (primary, "Nexa, encendé el aire en frío."),
        (primary, "Nexa, ¿prendé la luz?"),
        (primary, "Nexa, «prendé la luz»."),
        (primary, "Nexa, prendé la luz mañana."),
        (primary, "Nexa, prendé la luz al 40%."),
        (dim, "Nexa, poné la luz al 70 por ciento."),
        (
            both,
            "Nexa, prendé la luz del living y prendé la luz del hall.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("conflicting-{i}");
        h.capture_from("living", &id, text, Kind::Command, 0.94, other)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{text} / {other}: {turn}");
        assert_eq!(
            turn["reason"], "conflicting_action_evidence",
            "{text} / {other}: {turn}"
        );
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(posts(&ha).await?.is_empty());
    }
    h.capture_from(
        "living",
        "not-armed",
        "Prendé la luz",
        Kind::FollowUp,
        0.0,
        "",
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn equivalent_light_transcripts_preserve_authorized_direct_actions() -> Result {
    let (mut h, ha, _) = setup().await?;
    for (i, other) in [
        "Nexa prende la luz",
        "Nexa, encendé la luz del living.",
        "Nexa, prendé las luces de la sala.",
    ]
    .into_iter()
    .enumerate()
    {
        h.capture_from(
            "living",
            &format!("same-{i}"),
            "Nexa, prendé la luz.",
            Kind::Command,
            0.78,
            other,
        )
        .await?;
        assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.", "{other}");
        h.playback().await?;
    }
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        vec![json!(["/api/services/light/turn_on", {"entity_id": LIVING}]); 3]
    );
    Ok(())
}
