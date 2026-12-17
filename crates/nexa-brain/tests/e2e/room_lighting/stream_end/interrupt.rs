//! AI6. A held chat delta and an independent acoustic-tail barrier let us
//! distinguish a completed admission from a candidate trying to interrupt.
use super::*;
use v1::CommandTailState as Tail;

const OFF: &str = "Nexa, apagá la luz";

fn direct(h: &Harness, id: &str, shadow: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        kind: Kind::Command.into(),
        wake_score: 0.93,
        ..multi_rate_clip(h, id, shadow)
    }
}

async fn update(events: &mut Events, kind: Event, id: &str) -> Result<Value> {
    let value = event(events, kind, id).await?;
    assert_eq!(value.room_id, "escritorio");
    Ok(serde_json::from_str(&value.payload_json)?)
}

async fn more(h: &mut Harness, socket: &mut TcpStream, text: &str) -> Result<String> {
    delta(socket, text).await?;
    assert_eq!(receive(&mut h.spoken).await?.trim(), text.trim());
    let frame = receive(&mut h.played).await?;
    assert_eq!(frame.zone_id, "zone_escritorio");
    assert!(!frame.is_final && !frame.pcm_f32le.is_empty());
    Ok(frame.playback_id)
}

async fn live_chat() -> Result {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let (mut h, ha) = setup_probe(&listener, false).await?;
    let mut events = room_events(&mut h).await?;
    let mut talking = room_events(&mut h).await?;
    question(
        &h,
        &mut events,
        &listener,
        "chat",
        "Nexa, qué es la luz",
        HomeAnswer::Chat,
    )
    .await?;
    let (mut socket, messages) = post(&listener, 120).await?;
    assert_eq!(messages.len(), 2);
    let owner = more(&mut h, &mut socket, ANSWER).await?;
    assert_eq!(
        update(&mut talking, Event::Tts, "chat").await?["status"],
        "started"
    );

    // Two different vetoes. The second delta really reaches the speaker
    // under the original token after both attempted interruptions.
    for (id, shadow, reason) in [
        (
            "rival",
            "Nexa, prendé la luz",
            "conflicting_action_evidence",
        ),
        ("continued", OFF, "speech_continued"),
    ] {
        h.clock.advance(3);
        if id == "continued" {
            h.tail.answer(id, Tail::Continued).await;
        }
        h.capture_clip(OFF, direct(&h, id, shadow)).await?;
        let rejected = update(&mut events, Event::Turn, id).await?;
        assert_eq!(rejected["admitted"], false);
        assert_eq!(rejected["reason"], reason, "{id}");
    }
    assert_eq!(
        more(&mut h, &mut socket, " El sol es una fuente de luz.").await?,
        owner
    );

    h.clock.advance(3);
    let quiet = h.tail.hold("off").await;
    // Pin the last capture observed by the simulated audio service. Its
    // normal autofill would point the duplicate at itself on re-delivery.
    let off = v1::AudioUtterance {
        follow_up_of: "continued".into(),
        ..direct(&h, "off", "")
    };
    h.capture_clip(OFF, off.clone()).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        while !h
            .tail
            .requests
            .lock()
            .await
            .iter()
            .any(|r| r.utterance_id == "off")
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .map_err(|_| "missing quiet check for off")?;
    // A replay of the same capture arrives while the first is pending.
    h.capture_clip(OFF, off).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        while !h
            .client
            .get_health(v1::Empty {})
            .await?
            .into_inner()
            .detail
            .split("; ")
            .any(|v| v == "duplicate_captures=1")
        {
            tokio::task::yield_now().await;
        }
        Result::Ok(())
    })
    .await
    .map_err(|_| "duplicate capture was not recognized")??;
    // A recognized transcript alone must not stop playback or submit a
    // command. This third frame arrives *inside* the pending Quiet RPC.
    assert_eq!(
        more(&mut h, &mut socket, " El ojo humano percibe su brillo.").await?,
        owner
    );
    assert!(h.cancelled.try_recv().is_err());
    assert_eq!(sent(&ha).await, ["light/turn_on"]); // panel setup only
    quiet
        .send(Ok(v1::CommandTailResult {
            state: Tail::Quiet.into(),
        }))
        .map_err(|_| "tail listener disappeared")?;

    let admitted = update(&mut events, Event::Turn, "off").await?;
    assert_eq!(admitted["admitted"], true);
    assert_eq!(admitted["path"], "PATH_TYPE_FAST_DOMOTICS");
    let stop = receive(&mut h.cancelled).await?;
    assert_eq!(stop.barge_in_token, owner);
    assert_eq!(stop.zone_id, "zone_escritorio");
    assert_eq!(
        update(&mut talking, Event::Tts, "chat").await?["status"],
        "cancelled"
    );
    assert!(matches!(socket.read(&mut [0]).await, Ok(0) | Err(_)));
    // A normal confirmation is already on the turn before playback.
    // Only a receipt arriving after a terminal event needs action_recorded.
    for status in ["started", "completed"] {
        assert_eq!(
            update(&mut events, Event::Tts, "off").await?["status"],
            status
        );
    }
    assert_eq!(receive(&mut h.spoken).await?, LONG);
    let frames = h.playback().await?;
    assert_eq!(frames.len(), 2);
    assert_ne!(frames[0].barge_in_token, owner);
    assert_eq!(frames[1].barge_in_token, frames[0].barge_in_token);
    assert!(!frames[0].pcm_f32le.is_empty() && frames[1].is_final);
    let tails = h.tail.requests.lock().await.clone();
    assert_eq!(
        tails
            .iter()
            .map(|r| r.utterance_id.as_str())
            .collect::<Vec<_>>(),
        ["continued", "off"]
    );
    assert!(
        tails
            .iter()
            .all(|r| r.room_id == "escritorio" && r.capture_epoch == 7)
    );

    check_conversations(&mut h).await?;

    // Verify the interrupted prefix was not committed to model history.
    h.clock.advance(10);
    question(
        &h,
        &mut events,
        &listener,
        "next",
        "Nexa, contame algo sobre trenes",
        HomeAnswer::Chat,
    )
    .await?;
    let (mut next, messages) = post(&listener, 120).await?;
    assert_eq!(messages.len(), 4);
    assert_eq!(
        messages[1],
        json!({"role":"user","content":OFF.to_lowercase()})
    );
    assert_eq!(messages[2], json!({"role":"assistant","content":LONG}));
    delta(&mut next, PROBE).await?;
    done(next).await?;
    assert_eq!(
        playback(&listener, &mut h, &mut events, "next", true).await?,
        1
    );
    assert_eq!(receive(&mut h.spoken).await?, PROBE);
    assert!(h.cancelled.try_recv().is_err());
    check_switch(&mut h).await?;
    drop((talking, events));
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on", "light/turn_off"]);
    Ok(())
}

async fn check_conversations(h: &mut Harness) -> Result {
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Vec<Value> = serde_json::from_str(&history.payload_json)?;
    assert_eq!(rows.len(), 2);
    for (id, status) in [("chat", "cancelled"), ("off", "completed")] {
        let row = rows
            .iter()
            .find(|r| r["conversation_id"] == id)
            .ok_or("missing admitted turn")?;
        let routing = &row["routing"];
        assert_eq!(routing["playback_status"], status);
        if id == "chat" {
            assert!(routing["actions"].is_null());
        } else {
            assert_eq!(routing["executed_status"], "confirmed");
            assert_eq!(routing["executed_operation"], "turn_off");
            assert_eq!(routing["executed_entity"], LIGHT);
            assert_eq!(routing["actions"].as_array().map(Vec::len), Some(1));
        }
    }

    Ok(())
}

async fn check_switch(h: &mut Harness) -> Result {
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(history.len(), 2);
    let receipt = history
        .iter()
        .find(|r| r.request_id != "seed")
        .ok_or("missing off")?;
    assert_eq!(receipt.entity_id, LIGHT);
    assert_eq!(receipt.operation, "turn_off");
    assert_eq!(receipt.status, "confirmed");
    assert_eq!(receipt.effects.len(), 1);
    assert_eq!(receipt.effects[0].entity_id, LAMP);
    assert_eq!(receipt.effects[0].status, "confirmed");
    assert_eq!(receipt.effects[0].operation, "turn_off");
    let snapshot = catalog(h).await?;
    assert!(!snapshot.stale);
    for id in [LIGHT, LAMP, EFFECT] {
        assert!(
            snapshot
                .entities
                .iter()
                .any(|e| e.entity_id == id && e.available && e.state == "off")
        );
    }
    Ok(())
}

#[tokio::test]
async fn only_the_quiet_local_switch_can_replace_a_streamed_chat() -> Result {
    tokio::time::timeout(Duration::from_secs(12), live_chat()).await?
}
