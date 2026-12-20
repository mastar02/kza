//! No ONNX models, hardware, Brain or network. The production service is
//! local to a single test and is backed by Simulation.
use super::*;
use futures_util::stream;
use std::cell::RefCell;

fn case() -> Result<Case> {
    Ok(serde_json::from_value(json!({
        "id":"tune-0-000-0", "scene":"solo", "initial":"on_off", "model":"silent", "fault":"none",
    }))?)
}

fn packet(id: &str, kind: i32) -> AudioUtterance {
    AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind,
        sample_rate: 16_000,
        pcm_f32le: 0.125_f32.to_le_bytes().to_vec(),
        wake_score: 0.61,
        rms: 0.125,
        captured_at_unix_ms: 1001,
        audio_start_bound_unix_ms: 880,
        uncontested_wake: true,
        ..Default::default()
    }
}

fn answer(state: i32) -> Response<CommandTailResult> {
    Response::new(CommandTailResult { state })
}

#[tokio::test(start_paused = true)]
async fn polls_every_lookup_before_the_next_packet_and_keeps_publication_order() -> Result {
    let seen = RefCell::new(Vec::new());
    let log = &seen;
    let mut secondary = packet("second", 5);
    secondary.room_id = "living".into();
    secondary.capture_epoch = 37;
    secondary.parakeet_shadow_text = "synthetic shadow".into();
    secondary.parakeet_latency_ms = 27;
    let events = stream::iter([
        Ok(packet("first", 1)),
        Ok(secondary),
        Ok(packet("ambient", 2)),
        Ok(packet("last", 1)),
        Ok(packet("followup", 3)),
    ])
    .inspect(|item: &std::result::Result<AudioUtterance, Status>| {
        // Check the async body, not construction of a future.
        let started = match item.as_ref().map(|u| u.utterance_id.as_str()) {
            Ok("first") => 0,
            Ok("second") => 1,
            Ok("ambient" | "last") => 2,
            _ => 3,
        };
        assert_eq!(seen.borrow().len(), started);
    })
    .chain(stream::pending());
    let play = async {
        assert_eq!(seen.borrow().len(), 3);
        tokio::time::sleep(Duration::from_millis(10)).await;
        Ok(json!({"rig":true}))
    };
    let query = move |q: WaitForCommandTailRequest| async move {
        log.borrow_mut()
            .push((q.utterance_id.clone(), q.room_id, q.capture_epoch));
        match q.utterance_id.as_str() {
            "first" => {
                tokio::time::sleep(Duration::from_millis(90)).await;
                Ok(answer(1))
            }
            "second" => Ok(answer(2)),
            _ => Err(Status::unavailable("synthetic error")),
        }
    };
    let row = collect(&case()?, events, play, query).await?;
    assert_eq!(
        *seen.borrow(),
        [
            ("first".into(), "escritorio".into(), 0),
            ("second".into(), "living".into(), 37),
            ("last".into(), "escritorio".into(), 0),
        ]
    );
    assert_eq!(row["schema"], "nexa-synthetic-ft68-tails-v1");
    assert_eq!(row["audio"], json!({"rig":true}));
    assert_eq!(row["ambient"], 1);
    assert_eq!(row["followup"], 1);
    let cmds = row["commands"].as_array().ok_or("commands")?;
    assert_eq!(cmds.len(), 3);
    let finish = cmds[0]["ended_us"].as_u64().ok_or("missing finish")?;
    assert!(finish >= 90_000);
    assert_eq!(
        cmds[0],
        json!({
            "id":"first","room":"escritorio","kind":1,"capture_epoch":0,
            "rate":16000,"captured_ms":1001,"bound_ms":880,
            "pcm_sha256":sha(&0.125_f32.to_le_bytes()),"samples":1,
            "wake":0.61_f32,"rms":0.125_f32,"solo":true,"ambiguous":false,
            "leading_speech_cut":false,"continues":false,"parent":"",
            "shadow_sha256":sha(b""),"shadow_ms":0,
            "received_us":0,"started_us":0,"ended_us":finish,"state":1,"error":null
        })
    );
    assert_eq!(cmds[1]["id"], "second");
    assert_eq!(cmds[1]["state"], 2);
    assert_eq!(cmds[1]["ended_us"], 0);
    assert_eq!(cmds[1]["shadow_sha256"], sha(b"synthetic shadow"));
    assert_eq!(cmds[1]["shadow_ms"], 27);
    assert!(cmds[2]["state"].is_null());
    assert_eq!(cmds[2]["error"], 14);
    assert_eq!(row["elapsed_us"], finish);
    assert!(!row.to_string().contains("synthetic shadow"));
    assert!(!row.to_string().contains("synthetic error"));
    Ok(())
}

#[tokio::test]
async fn last_poll_of_feed_can_publish_without_extending_capture_or_reopening_the_reader() -> Result
{
    let service = array::service();
    let subscribers = async || -> Result<Option<u32>> {
        Ok(service
            .get_microphones(Request::new(v1::Empty {}))
            .await?
            .into_inner()
            .command_subscribers)
    };
    let feed = async {
        assert_eq!(subscribers().await?, Some(1));
        for kind in [1, 2, 3] {
            assert!(service.publish_utterance(packet("synthetic", kind))?);
        }
        Ok(json!({"at_eof":true}))
    };
    let row = listen(&case()?, &service, feed).await?;
    assert_eq!(subscribers().await?, Some(0));
    assert_eq!(row["ambient"], 1);
    assert_eq!(row["followup"], 1);
    let cmds = row["commands"].as_array().ok_or("commands")?;
    assert_eq!(cmds.len(), 1);
    // No live monitor exists. The real RPC must preserve missing evidence.
    assert_eq!(cmds[0]["state"], 0);
    assert!(cmds[0]["error"].is_null());
    for name in ["received_us", "started_us", "ended_us"] {
        assert!(
            cmds[0][name].as_u64().ok_or("time")? <= row["elapsed_us"].as_u64().ok_or("elapsed")?
        );
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn stalled_lookup_expires_without_a_second_attempt_or_a_fabricated_state() -> Result {
    let requests = std::cell::Cell::new(0);
    let then = Instant::now();
    let events = stream::iter([Ok(packet("one", 1))]).chain(stream::pending());
    let result = collect(&case()?, events, ready(Ok(json!({}))), |_| {
        requests.set(requests.get() + 1);
        std::future::pending()
    })
    .await;
    assert!(result.is_err());
    assert_eq!(requests.get(), 1);
    assert!(then.elapsed() >= BUDGET);
    Ok(())
}

#[tokio::test]
async fn unknown_kinds_broken_streams_and_invalid_tail_replies_fail_closed() -> Result {
    for event in [
        Ok(packet("zero", 0)),
        Ok(packet("recovery", 4)),
        Ok(packet("new", 6)),
        Err(Status::data_loss("lost broadcast")),
    ] {
        let events = stream::iter([event]).chain(stream::pending());
        let result = collect(
            &case()?,
            events,
            ready(Ok(Value::Null)),
            |_| -> std::future::Ready<Reply> { panic!("unexpected probe") },
        )
        .await;
        assert!(result.is_err());
    }
    let events = stream::iter([Ok(packet("order", 1))]).chain(stream::pending());
    let invalid = collect(&case()?, events, ready(Ok(Value::Null)), |_| {
        ready(Ok(answer(3)))
    })
    .await;
    assert!(invalid.is_err());
    Ok(())
}
