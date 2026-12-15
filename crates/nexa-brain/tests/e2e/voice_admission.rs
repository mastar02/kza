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
