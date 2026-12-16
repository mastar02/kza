//! The recognition script is identical in every room. Only the synthetic
//! capture identifies the source. No entity slug contains the name of a room.
use super::*;

const OFF: &str = "Nexa, apagá la luz";
const ROOMS: [(&str, &str, &str); 4] = [
    ("cocina", "light.test_c", "la cocina"),
    ("hall", "light.test_a", "el hall"),
    ("escritorio", "light.test_d", "el escritorio"),
    ("living", "light.test_b", "el living"),
];

fn direct(room: &str, id: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: room.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 1,
        ..Default::default()
    }
}

async fn four_lamps() -> Result<(Harness, MockServer, Arc<[AtomicBool; 4]>)> {
    let ha = MockServer::start().await;
    let lamps = Arc::new([const { AtomicBool::new(true) }; 4]);
    let snapshot = lamps.clone();
    Mock::given(method("GET"))
        .respond_with(move |request: &wiremock::Request| {
            let rows: Vec<_> = ROOMS
                .iter()
                .zip(snapshot.iter())
                .map(|((_, id, _), on)| {
                    let state = if on.load(Ordering::SeqCst) {
                        "on"
                    } else {
                        "off"
                    };
                    json!({"entity_id":id,"state":state,"attributes":{}})
                })
                .collect();
            let response = ResponseTemplate::new(200);
            match request.url.path() {
                "/api/states" => response.set_body_json(rows),
                p => rows
                    .into_iter()
                    .find(|r| p.strip_prefix("/api/states/") == r["entity_id"].as_str())
                    .map_or_else(|| ResponseTemplate::new(404), |r| response.set_body_json(r)),
            }
        })
        .mount(&ha)
        .await;
    for (i, (_, id, _)) in ROOMS.iter().enumerate() {
        let states = lamps.clone();
        Mock::given(method("POST"))
            .and(path("/api/services/light/turn_off"))
            .and(body_json(json!({"entity_id":id})))
            .respond_with(move |_: &wiremock::Request| {
                states[i].store(false, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.core.audio.wake_threshold = 0.4;
        cfg.ha_controls.entities.clear();
        for room in &mut cfg.rooms.rooms {
            for (key, id, _) in ROOMS {
                if room.room_id == key {
                    room.default_light = Some(id.into());
                    cfg.ha_controls
                        .entities
                        .insert(id.into(), vec!["turn_off".into()]);
                }
            }
        }
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        while catalog(&mut h).await?.stale {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    })
    .await??;
    Ok((h, ha, lamps))
}

#[tokio::test]
async fn same_literal_off_uses_only_the_source_and_interrupts_ongoing_speech() -> Result {
    let (mut h, ha, lamps) = four_lamps().await?;
    let mut events = room_events(&mut h).await?;
    for (i, (room, _, name)) in ROOMS.iter().copied().enumerate() {
        h.clock.advance(5);
        let active = format!("speak-{i}");
        let cancel = h.next_stop.clone();
        let blocked = cancel.lock().await;
        h.capture_clip("Nexa, ¿qué hora es?", direct(room, &active))
            .await?;
        let _ = event(&mut events, Event::Tts, &active).await?;
        assert!(receive(&mut h.spoken).await?.starts_with("Son las"));
        let started = receive(&mut h.played).await?;
        assert!(!started.is_final);
        h.clock.advance(3);
        let id = format!("switch-{i}");
        h.capture_clip(OFF, direct(room, &id)).await?;
        let msg = event(&mut events, Event::Turn, &id).await?;
        let turn: Value = serde_json::from_str(&msg.payload_json)?;
        assert_eq!(msg.room_id, room);
        assert_eq!(turn["admitted"], true, "{room} {turn}");
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        let stop = receive(&mut h.cancelled).await?;
        assert_eq!(stop.barge_in_token, started.barge_in_token);
        assert_eq!(stop.zone_id, format!("zone_{room}"));
        drop(blocked);
        assert_eq!(
            receive(&mut h.spoken).await?,
            format!("Luz apagada en {name}.")
        );
        for status in ["started", "completed"] {
            let msg = event(&mut events, Event::Tts, &id).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                status
            );
        }
        // A cancelled stream may leave its final frame in the mock's mailbox.
        let mut frames = Vec::new();
        while let Ok(frame) = h.played.try_recv() {
            assert_eq!(frame.zone_id, started.zone_id);
            if frame.playback_id != started.playback_id {
                frames.push(frame.is_final);
            } else {
                assert!(frame.is_final);
            }
        }
        assert_eq!(frames, [false, true]);
        for (n, lamp) in lamps.iter().enumerate() {
            assert_eq!(lamp.load(Ordering::SeqCst), n > i, "{room}, lamp {n}");
        }
    }
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(history.len(), 4);
    for (_, id, _) in ROOMS {
        let row = history
            .iter()
            .find(|r| r.entity_id == id)
            .ok_or("missing lamp")?;
        assert_eq!(row.status, "confirmed");
        assert_eq!(row.operation, "turn_off");
        assert_eq!(row.effects.len(), 1);
        assert_eq!(row.effects[0].entity_id, id);
        assert_eq!(row.effects[0].status, "confirmed");
    }
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_off"; 4]);
    Ok(())
}

#[tokio::test]
async fn same_literal_off_cannot_supply_missing_context_or_break_a_tie() -> Result {
    use v1::CommandTailState::{Continued, Quiet, Unspecified};
    let (mut h, ha, lamps) = four_lamps().await?;
    let mut events = room_events(&mut h).await?;
    for (i, (room, _, _)) in ROOMS.into_iter().enumerate() {
        for (state, reason) in [
            (None, "preceding_speech_cut"),
            (Some(Continued), "speech_continued"),
            (Some(Unspecified), "speech_tail_unavailable"),
            (Some(Quiet), "ask_explicit_room"),
        ] {
            let id = format!("control-{i}-{reason}");
            h.clock.advance(5);
            let mut clip = direct(room, &id);
            let tied = state == Some(Quiet);
            clip.ambiguous_source = tied;
            clip.uncontested_wake = !tied;
            clip.leading_speech_cut = state.is_none();
            if let Some(value) = state {
                h.tail.answer(&id, value).await;
            }
            h.capture_clip(OFF, clip).await?;
            let msg = event(&mut events, Event::Turn, &id).await?;
            let turn: Value = serde_json::from_str(&msg.payload_json)?;
            assert_eq!(turn["reason"], reason, "{room} {turn}");
            assert_eq!(turn["admitted"], tied, "{room} {turn}");
            if tied {
                assert_eq!(
                    receive(&mut h.spoken).await?,
                    "Repetí mi nombre y el pedido con la habitación."
                );
                h.playback().await?;
            }
        }
    }
    assert_eq!(h.tail.requests.lock().await.len(), 12);
    assert!(h.spoken.try_recv().is_err());
    drop(events);
    h.stop().await?;
    assert!(lamps.iter().all(|lamp| lamp.load(Ordering::SeqCst)));
    assert!(sent(&ha).await.is_empty());
    Ok(())
}
