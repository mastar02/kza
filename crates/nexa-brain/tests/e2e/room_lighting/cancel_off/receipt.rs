//! CW1-H. B gives C the speaker while it is still cancelling A. The
//! switch has not been sent at C's admission. Enqueueing it later does
//! not establish its effect. Only a question about the same lamp needs
//! to wait for the receipt. The test orders events without elapsed sleeps.

#[path = "receipt/interrupt.rs"]
mod interrupt;

use super::*;
use std::sync::mpsc::Sender;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

const SAME: &str = "Nexa, ¿cómo está la luz del escritorio?";
const ELSEWHERE: &str = "Nexa, ¿cómo está la luz del living?";
const OTHER: &str = "light.other_fixture";

// Wiremock's responder is synchronous. A one-shot release holds the HTTP
// reply on the mock side only. The timeout bounds a failed test, never
// determines whether the command or its answer is allowed to go first.
fn held(ready: &UnboundedSender<Sender<()>>, response: ResponseTemplate) -> ResponseTemplate {
    let (release, gate) = std::sync::mpsc::channel();
    if ready.send(release).is_err() || gate.recv_timeout(Duration::from_secs(3)).is_err() {
        return ResponseTemplate::new(504);
    }
    response
}

async fn controlled_ha(reject: bool) -> (MockServer, UnboundedReceiver<Sender<()>>) {
    let ha = MockServer::start().await;
    let (ready, reached) = tokio::sync::mpsc::unbounded_channel();
    let posted = Arc::new(AtomicBool::new(false));
    let sent = posted.clone();
    let failed = ready.clone();
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_off"))
        .and(body_json(json!({"entity_id":LAMP})))
        .respond_with(move |_: &wiremock::Request| {
            sent.store(true, Ordering::SeqCst);
            if reject {
                held(&failed, ResponseTemplate::new(400))
            } else {
                ResponseTemplate::new(200).set_body_json(json!([]))
            }
        })
        .mount(&ha)
        .await;
    Mock::given(method("GET"))
        .respond_with(move |r: &wiremock::Request| {
            let row = |id: &str, state: &str| json!({"entity_id":id,"state":state,"attributes":{}});
            let group = json!({"entity_id":LIGHT,"state":"on","attributes":{"entity_id":[LAMP]}});
            let response = ResponseTemplate::new(200);
            let url = r.url.path();
            if url == "/api/states" {
                return response.set_body_json(json!([
                    group,
                    row(LAMP, "on"),
                    row(EFFECT, "off"),
                    row(OTHER, "off")
                ]));
            }
            match url.strip_prefix("/api/states/") {
                Some(LIGHT) => response.set_body_json(group),
                Some(LAMP) if posted.load(Ordering::SeqCst) && !reject => {
                    // A 200 from the POST still leaves the old state in the
                    // cache. Only this post-dispatch observation changes it.
                    held(&ready, response.set_body_json(row(LAMP, "off")))
                }
                Some(LAMP) => response.set_body_json(row(LAMP, "on")),
                _ => ResponseTemplate::new(404),
            }
        })
        .mount(&ha)
        .await;
    (ha, reached)
}

async fn run(question: &str, reject: bool) -> Result {
    let (ha, mut reached) = controlled_ha(reject).await;
    let (release, hold) = oneshot::channel();
    let (mut h, models) = setup_with_audio(
        Mode::Healthy,
        false,
        60,
        true,
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            for room in &mut cfg.rooms.rooms {
                if room.room_id == "living" {
                    room.default_light = Some(OTHER.into());
                }
            }
            cfg.ha_controls
                .entities
                .insert(OTHER.into(), vec!["turn_off".into()]);
        },
        |inner| {
            Arc::new(SlowFirstAck {
                inner,
                release: Mutex::new(Some(hold)),
            })
        },
    )
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let before = catalog(&mut h).await?;
    assert!(
        before
            .entities
            .iter()
            .any(|e| e.entity_id == LIGHT && e.state == "on")
    );
    let direct = |id: &str| v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 1,
        ..Default::default()
    };
    let mut events = room_events(&mut h).await?;
    let speaker = h.next_stop.clone();
    let playing = speaker.lock().await;
    h.capture_clip(TIME, direct("a")).await?;
    event(&mut events, Event::Tts, "a").await?;
    assert!(receive(&mut h.spoken).await?.starts_with("Son las"));
    let audio = receive(&mut h.played).await?;
    h.clock.advance(4);
    h.tail.answer("b", v1::CommandTailState::Quiet).await;
    h.capture_clip(OFF, direct("b")).await?;
    h.clock.advance(4);
    h.capture_clip(question, direct("c")).await?;
    h.clock.advance(2);
    for id in ["b", "c"] {
        let msg = event(&mut events, Event::Turn, id).await?;
        let row: Value = serde_json::from_str(&msg.payload_json)?;
        assert_eq!(row["admitted"], true, "{id}: {row}");
        let path = if id == "c" && question == TIME {
            "PATH_TYPE_FAST_TIME"
        } else {
            "PATH_TYPE_FAST_DOMOTICS"
        };
        assert_eq!(row["path"], path, "{row}");
    }
    assert_eq!(
        receive(&mut h.cancelled).await?.barge_in_token,
        audio.barge_in_token
    );
    assert!(sent(&ha).await.is_empty());
    assert!(release.send(()).is_ok(), "first cancellation timed out");
    drop(playing);

    // The two branches hold either the confirmation GET or a rejected
    // POST. Do not call back into wiremock while its responder is parked.
    let mut resume = Some(receive(&mut reached).await?);
    let mut order = Vec::new();
    while !order.contains(&"recorded") || !order.contains(&"completed") {
        let msg = tokio::time::timeout(Duration::from_secs(4), events.message())
            .await??
            .ok_or("events ended")?;
        let row: Value = serde_json::from_str(&msg.payload_json)?;
        match (
            msg.conversation_id.as_str(),
            msg.kind(),
            row["status"].as_str(),
        ) {
            ("b", Event::Tts, Some("cancelled")) => order.push("cancelled"),
            ("b", Event::Turn, Some("action_recorded")) => order.push("recorded"),
            ("c", Event::Tts, Some("started")) => order.push("started"),
            ("c", Event::Tts, Some("completed")) => order.push("completed"),
            _ => continue,
        }
        if order.contains(&"cancelled")
            && (question == SAME || order.contains(&"started"))
            && let Some(release) = resume.take()
        {
            release.send(())?;
        }
    }
    let reply = receive(&mut h.spoken).await?;
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(receipts.len(), 1);
    let receipt = &receipts[0];
    assert_eq!(receipt.entity_id, LIGHT);
    assert_eq!(receipt.operation, "turn_off");
    assert_eq!(receipt.effects.len(), 1);
    assert_eq!(receipt.effects[0].entity_id, LAMP);
    assert_eq!(
        receipt.status,
        if reject { "rejected" } else { "confirmed" }
    );
    assert_eq!(receipt.effects[0].status, receipt.status);
    if reject {
        assert_eq!(receipt.detail, "400");
    }
    let checks = h.tail.requests.lock().await;
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0].utterance_id, "b");
    drop(checks);
    assert!(h.spoken.try_recv().is_err());
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_off"]);
    assert!(sent(&models).await.is_empty());
    if question == SAME {
        assert_eq!(
            order,
            ["cancelled", "recorded", "started", "completed"],
            "{reply}, receipt={}",
            receipt.status
        );
        assert_eq!(
            reply,
            if reject {
                "La luz está encendida."
            } else {
                "La luz está apagada."
            }
        );
    } else if question == TIME {
        assert!(reply.starts_with("Son las"));
    } else {
        assert_eq!(reply, "La luz está apagada.");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn same_light_waits_for_the_post_dispatch_observation() -> Result {
    run(SAME, false).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejected_switch_is_recorded_before_reporting_the_unchanged_light() -> Result {
    run(SAME, true).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_or_different_light_does_not_wait_for_the_receipt() -> Result {
    run(TIME, false).await?;
    run(ELSEWHERE, false).await
}
