//! AC9. Same synthetic turns as TS48, through an independent projection.
mod command_origin;
mod phase_contrast;
mod read_coverage;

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

#[tokio::test(start_paused = true)]
async fn acoustic_only_full_pages_are_scoped_text_free_and_purge_only_expired_rows() {
    let (_dir, r) = opened(true).await;
    let source = |i: u64| {
        let mut u = turn();
        if i == 0 {
            u.room_id = "other".into();
        }
        u.utterance_id = format!("acoustic-fixture-{i}");
        u.audio_start_bound_unix_ms = 11_000 + 80 * i;
        u.captured_at_unix_ms = 12_000 + 80 * i;
        u
    };
    // The only older row belongs to the other room. It must not set older
    // on a full page or be reachable by continuing the living cursor.
    for i in 0..=24 {
        r.attempt(&source(i), AT);
    }
    let mut body = sample()["request"].take();
    let status = r.status(AT).await;
    assert_eq!(status.saved_requests, 25);
    body["revision"] = json!(status.revision);
    let first = body.to_string();
    let before = r.transcript_page(&first, AT).unwrap();
    let rows = page(&r, &body)["rows"].take();
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 24);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["index"], 25 - i);
        assert_eq!(row["room_id"], "living");
        assert_eq!(row["older"], false);
    }
    body["before"] = json!(2);
    assert_eq!(page(&r, &body), json!({"rows":[]}));
    body["before"] = json!(0);
    let text = "ñ".repeat(2048); // 4096 bytes per accepted first reading.
    for i in 1..=24 {
        r.annotate(&source(i), &text, false, AT);
    }
    let mut ordinary = body.clone();
    ordinary
        .as_object_mut()
        .unwrap()
        .remove("acoustic_only")
        .unwrap();
    let full = page(&r, &ordinary);
    let full_rows = full["rows"].as_array().unwrap();
    assert_eq!(full_rows.len(), 24);
    assert!(
        full_rows
            .iter()
            .all(|row| row["text"].as_str() == Some(text.as_str()))
    );
    // Bound this fixture's serialized bytes, independent of 96 KiB of text.
    assert!(before.len() < 16 * 1024);
    assert_eq!(r.transcript_page(&first, AT).unwrap(), before);
    assert_eq!(r.status(AT).await, status);
    assert_eq!(page(&r, &ordinary), full);

    r.attempt(&source(25), AT);
    assert_eq!(r.status(AT).await.saved_requests, 26);
    let next = page(&r, &body);
    let rows = next["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 24);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["index"], 26 - i);
        assert_eq!(row["older"], i == 23);
    }
    body["before"] = json!(3);
    let remainder = page(&r, &body);
    assert_eq!(remainder["rows"].as_array().unwrap().len(), 1);
    assert_eq!(remainder["rows"][0]["index"], 2);
    assert_eq!(remainder["rows"][0]["older"], false);
    body["before"] = json!(0);
    body["room_id"] = json!("other");
    let other = page(&r, &body);
    assert_eq!(other["rows"][0]["index"], 1);

    // Its deadline is on an exact second. The other 25 rows are inside
    // the five-second safety margin, hidden but not yet expired. A wall
    // clock rewind must bring back only those rows.
    let expiry = 1000 * other["rows"][0]["expires_at"].as_u64().unwrap();
    assert_eq!(
        r.transcript_page(&first, expiry).unwrap(),
        json!({"rows":[]}).to_string()
    );
    assert_eq!(r.status(AT).await.saved_requests, 25);
    assert_eq!(page(&r, &body), json!({"rows":[]}));
    body["room_id"] = json!("living");
    assert_eq!(page(&r, &body), next);
}
