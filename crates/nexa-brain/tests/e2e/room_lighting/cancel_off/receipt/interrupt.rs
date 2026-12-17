//! AI6. The same two direct, independent requests straddle three distinct
//! boundaries. Cancelling audio is neither an undo nor a second dispatch.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    BeforeSubmit,
    AfterPost,
    DuringReply,
}

async fn observe(
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    kind: Event,
    id: &str,
) -> Result<Value> {
    let e = event(events, kind, id).await?;
    assert_eq!(e.room_id, "escritorio");
    Ok(serde_json::from_str(&e.payload_json)?)
}

async fn playing(h: &mut Harness) -> Result<String> {
    let frame = receive(&mut h.played).await?;
    assert_eq!(frame.zone_id, "zone_escritorio");
    assert!(!frame.is_final && !frame.pcm_f32le.is_empty());
    assert!(!frame.barge_in_token.is_empty());
    Ok(frame.barge_in_token)
}

async fn run(at: At) -> Result {
    tokio::time::timeout(Duration::from_secs(15), check_interruption(at))
        .await
        .map_err(|_| format!("interruption did not complete at {at:?}"))?
}

async fn check_interruption(at: At) -> Result {
    let (ack, wait) = oneshot::channel();
    let (mut h, ha) = setup_with_audio(
        Mode::Healthy,
        false,
        60,
        true,
        |_| {},
        |inner| {
            Arc::new(SlowFirstAck {
                inner,
                release: Mutex::new((at == At::BeforeSubmit).then_some(wait)),
            })
        },
    )
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let (ready, mut reached) = tokio::sync::mpsc::unbounded_channel();
    if at == At::AfterPost {
        // The normal turn_on handler still owns the device state. Only its
        // confirmation GET is held. Check the wire order after the barrier.
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{LAMP}")))
            .respond_with(move |_: &wiremock::Request| {
                held(
                    &ready,
                    ResponseTemplate::new(200).set_body_json(json!({
                        "entity_id": LAMP, "state":"on","attributes":{}
                    })),
                )
            })
            .with_priority(1)
            .up_to_n_times(1)
            .expect(1)
            .mount(&ha)
            .await;
    }
    let mut on_events = room_events(&mut h).await?;
    let mut off_events = room_events(&mut h).await?;
    let direct = |id: &str| v1::AudioUtterance {
        kind: Kind::Command.into(),
        room_id: "escritorio".into(),
        utterance_id: id.into(),
        uncontested_wake: true,
        capture_epoch: 7,
        wake_score: 0.93,
        ..Default::default()
    };
    // The mock emits the first audio frame, then waits for this lock
    // before accepting the final frame. No timing guesses about playback.
    let stop = h.next_stop.clone();
    let barrier = stop.lock().await;
    let mut old_token = None;
    if at == At::BeforeSubmit {
        // Give ON a predecessor to stop. Block that acknowledgement, not
        // the admission lane, before it can submit the ON request.
        h.capture_clip(SAME, direct("status")).await?;
        assert_eq!(receive(&mut h.spoken).await?, "La luz está apagada.");
        old_token = Some(playing(&mut h).await?);
        h.clock.advance(3);
    }
    h.capture_clip(ON, direct("on")).await?;
    let on = observe(&mut on_events, Event::Turn, "on").await?;
    assert_eq!(on["admitted"], true);
    assert_eq!(on["path"], "PATH_TYPE_FAST_DOMOTICS");
    let mut gate = None;
    match at {
        At::BeforeSubmit => {
            let stop = receive(&mut h.cancelled).await?;
            assert_eq!(stop.zone_id, "zone_escritorio");
            assert_eq!(Some(&stop.barge_in_token), old_token.as_ref());
            assert!(sent(&ha).await.is_empty());
        }
        At::AfterPost => {
            gate = Some(receive(&mut reached).await?);
            assert!(h.spoken.try_recv().is_err());
        }
        At::DuringReply => {
            assert_eq!(
                observe(&mut on_events, Event::Tts, "on").await?["status"],
                "started"
            );
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Luz encendida en el escritorio."
            );
            old_token = Some(playing(&mut h).await?);
            assert_eq!(sent(&ha).await, ["light/turn_on"]);
        }
    }

    h.clock.advance(3);
    h.capture_clip(OFF, direct("off")).await?;
    let off = observe(&mut off_events, Event::Turn, "off").await?;
    assert_eq!(off["admitted"], true);
    assert_eq!(off["path"], "PATH_TYPE_FAST_DOMOTICS");
    let cancelled = receive(&mut h.cancelled).await?;
    assert_eq!(cancelled.zone_id, "zone_escritorio");
    assert!(!cancelled.barge_in_token.is_empty());
    if at == At::BeforeSubmit {
        assert_ne!(Some(&cancelled.barge_in_token), old_token.as_ref());
        ack.send(())
            .map_err(|_| "first cancellation receiver closed")?;
    } else if at == At::DuringReply {
        assert_eq!(Some(&cancelled.barge_in_token), old_token.as_ref());
    }
    assert_eq!(
        observe(&mut on_events, Event::Tts, "on").await?["status"],
        "cancelled"
    );
    if let Some(release) = gate {
        // Closing the ON turn cannot orphan the accepted device result.
        assert!(h.spoken.try_recv().is_err());
        release.send(())?;
        assert_eq!(
            observe(&mut on_events, Event::Turn, "on").await?["status"],
            "action_recorded"
        );
    }
    drop(barrier);
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz apagada en el escritorio."
    );
    for status in ["started", "completed"] {
        assert_eq!(
            observe(&mut off_events, Event::Tts, "off").await?["status"],
            status
        );
    }
    let mut frames = vec![];
    while let Ok(frame) = h.played.try_recv() {
        assert_eq!(frame.zone_id, "zone_escritorio");
        if old_token.as_ref() == Some(&frame.barge_in_token) {
            assert!(frame.is_final && frame.pcm_f32le.is_empty());
        } else {
            assert_ne!(cancelled.barge_in_token, frame.barge_in_token);
            assert_eq!(frame.is_final, frame.pcm_f32le.is_empty());
            frames.push(frame);
        }
    }
    assert_eq!(frames.len(), 2);
    assert!(!frames[0].is_final && frames[1].is_final);
    assert_eq!(frames[0].playback_id, frames[1].playback_id);

    check_turns(&mut h, at).await?;
    assert_eq!(
        h.tail
            .requests
            .lock()
            .await
            .iter()
            .map(|r| (r.utterance_id.as_str(), r.room_id.as_str(), r.capture_epoch))
            .collect::<Vec<_>>(),
        [("on", "escritorio", 7), ("off", "escritorio", 7)]
    );
    assert!(h.spoken.try_recv().is_err() && h.cancelled.try_recv().is_err());
    drop((on_events, off_events));
    h.stop().await?;
    check_requests(&ha, at).await
}

async fn check_turns(h: &mut Harness, at: At) -> Result {
    let turns = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Vec<Value> = serde_json::from_str(&turns.payload_json)?;
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(receipts.len(), if at == At::BeforeSubmit { 1 } else { 2 });
    for (id, play, op) in [
        ("on", "cancelled", "turn_on"),
        ("off", "completed", "turn_off"),
    ] {
        let row = rows
            .iter()
            .find(|r| r["conversation_id"] == id)
            .ok_or("missing switch turn")?;
        let routing = &row["routing"];
        assert_eq!(routing["playback_status"], play);
        if at == At::BeforeSubmit && id == "on" {
            assert!(routing["actions"].is_null() && routing["executed_status"].is_null());
            assert!(
                routing["executed_operation"].is_null() && routing["executed_entity"].is_null()
            );
            assert!(receipts.iter().all(|r| r.operation != op));
            continue;
        }
        assert_eq!(routing["actions"].as_array().map(Vec::len), Some(1));
        assert_eq!(routing["actions"][0]["entity_id"], LIGHT);
        assert_eq!(routing["actions"][0]["operation"], op);
        assert_eq!(routing["actions"][0]["status"], "confirmed");
        assert_eq!(routing["executed_entity"], LIGHT);
        assert_eq!(routing["executed_operation"], op);
        assert_eq!(routing["executed_status"], "confirmed");
        let r = receipts
            .iter()
            .find(|r| r.operation == op)
            .ok_or("missing action")?;
        assert_eq!(r.entity_id, LIGHT);
        assert_eq!(r.status, "confirmed");
        assert_eq!(r.effects.len(), 1);
        assert_eq!(r.effects[0].entity_id, LAMP);
        assert_eq!(r.effects[0].operation, op);
        assert_eq!(r.effects[0].status, "confirmed");
    }
    let state = catalog(h).await?;
    assert!(!state.stale);
    for id in [LIGHT, LAMP, EFFECT] {
        assert!(
            state
                .entities
                .iter()
                .any(|e| e.entity_id == id && e.available && e.state == "off")
        );
    }
    Ok(())
}

async fn check_requests(ha: &MockServer, at: At) -> Result {
    let leaf = format!("/api/states/{LAMP}");
    let calls = ha
        .received_requests()
        .await
        .ok_or("HA recording disabled")?;
    let mut expected = vec![];
    if at != At::BeforeSubmit {
        expected.extend(["/api/services/light/turn_on", leaf.as_str()]);
    }
    expected.extend(["/api/services/light/turn_off", leaf.as_str()]);
    let mut seen = vec![];
    for call in &calls {
        if call.method.as_str() == "POST" {
            assert_eq!(call.body_json::<Value>()?, json!({"entity_id":LAMP}));
            seen.push(call.url.path());
        } else if call.url.path() == leaf.as_str() {
            assert_eq!(call.method.as_str(), "GET");
            seen.push(call.url.path());
        }
    }
    assert_eq!(seen, expected);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_off_supersedes_an_admitted_on_before_submit() -> Result {
    run(At::BeforeSubmit).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_off_preserves_the_receipt_after_an_on_post() -> Result {
    run(At::AfterPost).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_off_interrupts_the_confirmed_on_reply() -> Result {
    run(At::DuringReply).await
}
