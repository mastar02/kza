//! WN10. Only the transcript page can opt in, after all six prior flags.
use super::*;
use nexa_proto::v1::{LiteralProbe, WakeRates};
use tonic::Code;

fn request(rev: &str) -> Value {
    let mut q = exchange()["request"].take();
    q["revision"] = json!(rev);
    q["voice_bounds"] = json!(true);
    q["signal_bands"] = json!(true);
    q["literal_probe"] = json!(true);
    q
}

#[tokio::test(start_paused = true)]
async fn explicit_private_chain_cannot_be_mixed_with_either_acoustic_projection() {
    let (_dir, r) = opened(true).await;
    let q = request(&r.status(AT).await.revision);
    let invalid = |s: String| {
        assert_eq!(
            r.transcript_page(&s, AT).unwrap_err().code(),
            Code::InvalidArgument
        );
    };
    assert!(r.transcript_page(&q.to_string(), AT).is_ok());
    for name in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
    ] {
        let mut bad = q.clone();
        bad.as_object_mut().unwrap().remove(name).unwrap();
        invalid(bad.to_string());
    }
    for field in [
        Value::Null,
        json!(false),
        json!(1),
        json!("true"),
        json!({}),
        json!([]),
    ] {
        let mut bad = q.clone();
        bad["literal_probe"] = field;
        invalid(bad.to_string());
    }
    invalid(format!(
        r#"{},"literal_probe":true}}"#,
        q.to_string().trim_end_matches('}')
    ));
    let mut positional = vec![
        q["view"].clone(),
        q["room_id"].clone(),
        q["revision"].clone(),
        json!(0),
    ];
    positional.extend(vec![json!(true); 9]);
    invalid(json!(positional).to_string());
    for (acoustic, origin) in [(true, false), (true, true), (false, true)] {
        let mut bad = q.clone();
        if acoustic {
            bad["acoustic_only"] = json!(true);
        }
        if origin {
            bad["command_origin"] = json!(true);
        }
        invalid(bad.to_string());
    }
}

#[tokio::test(start_paused = true)]
async fn private_comparison_only_survives_until_pause_and_never_reaches_legacy_or_status() {
    let (_dir, r) = opened(true).await;
    let mut u = turn();
    u.pcm_f32le = 0.0625_f32.to_le_bytes().repeat(5120);
    u.channels = None;
    r.attempt(&u, AT);
    {
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Err(archive::Failure::Operation));
        let (ticket, input) = a.comparison(20_000).unwrap();
        assert_eq!(ticket, id);
        assert!(input.include_literal_probe && input.include_wake_rates);
        let mut reply = replay();
        reply.model_id = "whisper-large-v3-int8-cpu".into();
        let w = reply.wake_replay.as_mut().unwrap();
        w.rates = Some(WakeRates {
            recipe: "oww-tempo-v1".into(),
            peak_11: Some(0.0),
            frame_11: 1,
            peak_12: Some(1.0),
            frame_12: 2,
        });
        w.literal_probe = Some(LiteralProbe {
            recipe: "char-es-wn9-v1".into(),
            samples: Some(5120),
            label: Some(2),
            band: Some(1),
        });
        a.finish_comparison(id, Ok(&reply));
    }
    let status = r.status(AT).await;
    let mut q = request(&status.revision);
    let prior = q.to_string();
    let read = |s: &str| r.transcript_page(s, AT);
    let mut full: Value = serde_json::from_str(&read(&prior).unwrap()).unwrap();
    let e = full["rows"][0]["evaluation"].as_object_mut().unwrap();
    assert_eq!(e.remove("literal_probe"), Some(json!({"label":2,"band":1})));
    let mut old = q.clone();
    old.as_object_mut()
        .unwrap()
        .remove("literal_probe")
        .unwrap();
    assert_eq!(read(&old.to_string()).unwrap(), full.to_string());
    old["acoustic_only"] = json!(true);
    assert!(!read(&old.to_string()).unwrap().contains("literal_probe"));
    old["command_origin"] = json!(true);
    assert!(!read(&old.to_string()).unwrap().contains("literal_probe"));
    assert_eq!(r.status(AT).await, status);

    let denied = |s: &str| assert_eq!(read(s).unwrap_err().code(), Code::FailedPrecondition);
    let guard = r.register_change().unwrap();
    denied(&prior);
    drop(guard);
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    q["revision"] = json!(paused.revision);
    denied(&prior);
    denied(&q.to_string());
    let resumed = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    denied(&prior);
    assert_eq!(
        read(&request(&resumed.revision).to_string()).unwrap(),
        r#"{"rows":[]}"#
    );

    let (_legacy_dir, legacy) = opened(false).await;
    let legacy_body = request(&legacy.status(AT).await.revision);
    assert_eq!(
        legacy
            .transcript_page(&legacy_body.to_string(), AT)
            .unwrap_err()
            .code(),
        Code::FailedPrecondition
    );
    let (input, _, _) = legacy.reread(&u, "es", AT).unwrap();
    assert!(!input.include_literal_probe && !input.include_wake_rates);
}
