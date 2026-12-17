//! SB1. The additional four numbers cannot affect the earlier page.
use super::*;

#[tokio::test(start_paused = true)]
async fn signal_bands_require_the_entire_private_chain_even_on_empty_pages() {
    let (_dir, r) = opened(true).await;
    let mut body = exchange()["request"].take();
    body["revision"] = json!(r.status(AT).await.revision);
    body["voice_bounds"] = json!(true);
    body["signal_bands"] = json!(true);
    let wire = body.to_string();
    let invalid = |s: String| {
        assert_eq!(
            r.transcript_page(&s, AT).unwrap_err().code(),
            tonic::Code::InvalidArgument
        )
    };
    for name in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
    ] {
        let mut hole = body.clone();
        hole.as_object_mut().unwrap().remove(name).unwrap();
        invalid(hole.to_string());
    }
    invalid(format!(
        r#"{},"signal_bands":true}}"#,
        wire.trim_end_matches('}')
    ));
    invalid(
        json!([
            "private_review",
            "living",
            body["revision"],
            0,
            true,
            true,
            true,
            true,
            true,
            true
        ])
        .to_string(),
    );
    for bad in [
        json!(false),
        Value::Null,
        json!("true"),
        json!(1),
        json!({}),
        json!([true]),
    ] {
        body["signal_bands"] = bad;
        invalid(body.to_string());
    }
    body["signal_bands"] = json!(true);
    body["view"] = json!("history");
    invalid(body.to_string());
    assert!(r.transcript_page(&wire, AT).is_ok());
    let _changing = r.register_change().unwrap();
    assert_eq!(
        r.transcript_page(&wire, AT).unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
}

#[tokio::test(start_paused = true)]
async fn signal_bands_follow_the_original_turns_deadline_and_erasure() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let mut body = exchange()["request"].take();
    let status = r.status(AT).await;
    body["revision"] = json!(status.revision);
    body["voice_bounds"] = json!(true);
    let read = |q: &Value, at| {
        serde_json::from_str::<Value>(&r.transcript_page(&q.to_string(), at).unwrap()).unwrap()
    };
    let old = read(&body, AT);
    assert!(!old.to_string().contains("bands"));
    body["signal_bands"] = json!(true);
    let mut detailed = read(&body, AT);
    for row in detailed["rows"].as_array_mut().unwrap() {
        for profile in ["neutral", "peak"] {
            let levels = &mut row["signal_trials"][profile]["levels"];
            let points = levels.as_object_mut().unwrap().remove("bands").unwrap();
            assert_eq!(points.as_array().unwrap().len(), 4);
            assert!(points[0].as_u64().unwrap() >= 99);
            assert_eq!(
                points
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|n| n.as_u64().unwrap())
                    .sum::<u64>(),
                100
            );
        }
        assert!(row["signal_trials"]["hp100"].get("levels").is_none());
    }
    assert_eq!(detailed, old);
    assert_eq!(r.status(AT).await, status);
    r.forget(&turn().utterance_id);
    let remaining = read(&body, AT);
    assert_eq!(remaining["rows"].as_array().unwrap().len(), 1);
    assert_eq!(remaining["rows"][0]["kind"], "follow_up");
    assert_eq!(read(&body, 86_352_000), json!({"rows":[]}));
}
