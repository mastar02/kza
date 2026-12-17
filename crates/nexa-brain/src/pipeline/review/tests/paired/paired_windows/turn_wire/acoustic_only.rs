//! AC9. Same synthetic turns as TS48, through an independent projection.
use super::*;

fn sample() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests-v2/voice_lab/acoustic_only_wire.json"
    )))
    .unwrap()
}

fn page(r: &Review, body: &Value) -> Value {
    serde_json::from_str(&r.transcript_page(&body.to_string(), AT).unwrap()).unwrap()
}

#[tokio::test(start_paused = true)]
async fn acoustic_only_uses_distinct_closed_rows_without_changing_the_private_page() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let mut sample = sample();
    let mut body = sample["request"].take();
    let status = r.status(AT).await;
    body["revision"] = json!(status.revision);
    let mut full = body.clone();
    full.as_object_mut()
        .unwrap()
        .remove("acoustic_only")
        .unwrap();
    let original = r.transcript_page(&full.to_string(), AT).unwrap();
    assert!(original.contains(SPOKEN));
    assert!(!original.contains("trial_coverage"));
    assert_eq!(page(&r, &body), sample["response"]);
    let mut cursor = body.clone();
    cursor["before"] = json!(2);
    let recovered = sample["response"]["rows"][1].clone();
    assert_eq!(page(&r, &cursor), json!({"rows":[recovered]}));
    cursor["room_id"] = json!("other");
    assert_eq!(page(&r, &cursor), json!({"rows":[]}));
    assert_eq!(r.status(AT).await, status);
    assert_eq!(r.transcript_page(&full.to_string(), AT).unwrap(), original);
    r.forget(&turn().utterance_id);
    let follow = &sample["response"]["rows"][0];
    assert_eq!(page(&r, &body), json!({"rows":[follow]}));
    // Single clock remaining with wall time frozen.
    tokio::time::advance(Duration::from_secs(86_400)).await;
    assert_eq!(page(&r, &body), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn acoustic_only_requires_explicit_final_flag_and_all_prior_flags() {
    let (_dir, r) = opened(true).await;
    let mut query = sample()["request"].take();
    query["revision"] = json!(r.status(AT).await.revision);
    let denied = |body: String| {
        assert_eq!(
            r.transcript_page(&body, AT).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    };
    for key in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
    ] {
        let mut bad = query.clone();
        bad.as_object_mut().unwrap().remove(key).unwrap();
        denied(bad.to_string());
    }
    for value in [
        Value::Null,
        json!(false),
        json!("true"),
        json!(1),
        json!([]),
        json!({}),
    ] {
        let mut bad = query.clone();
        bad["acoustic_only"] = value;
        denied(bad.to_string());
    }
    let raw = query.to_string();
    denied(format!(
        r#"{},"acoustic_only":true}}"#,
        raw.trim_end_matches('}')
    ));
    denied(
        json!([
            "private_review",
            "living",
            query["revision"],
            0,
            true,
            true,
            true,
            true,
            true,
            true,
            true
        ])
        .to_string(),
    );
    query["view"] = json!("history");
    denied(query.to_string());
    assert!(r.transcript_page(&raw, AT).is_ok());
    let _pending = r.register_change().unwrap();
    assert_eq!(
        r.transcript_page(&raw, AT).unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
}

#[tokio::test(start_paused = true)]
async fn acoustic_only_never_survives_guest_mode_or_a_reused_index() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let mut body = sample()["request"].take();
    body["revision"] = json!(r.status(AT).await.revision);
    let old = body.to_string();
    let denied = |raw: &str| {
        assert_eq!(
            r.transcript_page(raw, AT).unwrap_err().code(),
            tonic::Code::FailedPrecondition
        )
    };
    assert_eq!(page(&r, &body)["rows"][0]["index"], 1);
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    body["revision"] = json!(paused.revision);
    let guest = body.to_string();
    denied(&old);
    denied(&guest);
    let new = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    body["revision"] = json!(new.revision);
    assert_eq!(page(&r, &body), json!({"rows":[]}));
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    assert_eq!(page(&r, &body)["rows"][0]["index"], 1);
    denied(&old);
    denied(&guest);
    let (_other, legacy) = opened(false).await;
    body["revision"] = json!(legacy.status(AT).await.revision);
    assert_eq!(
        legacy
            .transcript_page(&body.to_string(), AT)
            .unwrap_err()
            .code(),
        tonic::Code::FailedPrecondition
    );
}
