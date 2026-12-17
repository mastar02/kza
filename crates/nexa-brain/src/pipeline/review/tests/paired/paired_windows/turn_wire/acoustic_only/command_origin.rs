//! PX3 is opt-in on top of AC9, with no text or additional measurements.
use super::*;

#[tokio::test(start_paused = true)]
async fn command_origin_adds_only_the_closed_label_and_preserves_contrast_without_text() {
    let (_dir, r) = opened(true).await;
    let cases = [
        (UtteranceKind::Command, false, false, "direct"),
        (UtteranceKind::Command, false, true, "ambiguous"),
        (UtteranceKind::Command, true, false, "cut"),
        (UtteranceKind::Command, true, true, "cut"),
        (UtteranceKind::MultiRateWake, true, false, "secondary"),
        (UtteranceKind::RecoveredCommand, true, true, "not_command"),
        (UtteranceKind::FollowUp, false, false, "not_command"),
    ];
    for (index, (kind, cut, ambiguous, _)) in cases.iter().enumerate() {
        let mut u = turn();
        u.utterance_id = format!("synthetic-{index}");
        u.kind = (*kind).into();
        u.leading_speech_cut = *cut;
        u.ambiguous_source = *ambiguous;
        if index == 3 {
            u.channels = None;
        }
        r.attempt(&u, AT);
        r.annotate(&u, SPOKEN, false, AT);
    }
    let status = r.status(AT).await;
    let mut body = sample()["request"].take();
    body["revision"] = json!(status.revision);
    let old = r.transcript_page(&body.to_string(), AT).unwrap();
    assert!(!old.contains("command_origin"));
    let mut extended = body.clone();
    extended["command_origin"] = json!(true);
    let mut observed = page(&r, &extended);
    assert!(!observed.to_string().contains(SPOKEN));
    let rows = observed["rows"].as_array_mut().unwrap();
    assert_eq!(rows.len(), cases.len());
    for (i, row) in rows.iter_mut().rev().enumerate() {
        let origin = row
            .as_object_mut()
            .unwrap()
            .remove("command_origin")
            .unwrap();
        assert_eq!(origin, cases[i].3);
        assert_eq!(row["pair_available"], false);
        assert_eq!(row["trial_coverage"][1]["trial_state"], "absent");
        assert_eq!(
            row["channel_contrast"],
            if i == 3 { "missing" } else { "unclassified" }
        );
    }
    assert_eq!(observed.to_string(), old);
    assert_eq!(r.transcript_page(&body.to_string(), AT).unwrap(), old);
    assert_eq!(r.status(AT).await, status);
    tokio::time::advance(Duration::from_secs(86_400)).await;
    assert_eq!(page(&r, &extended), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn command_origin_requires_all_named_explicit_flags_and_the_original_live_revision() {
    let (_dir, r) = opened(true).await;
    let mut q = sample()["request"].take();
    q["revision"] = json!(r.status(AT).await.revision);
    q["command_origin"] = json!(true);
    let denied =
        |raw: String, code| assert_eq!(r.transcript_page(&raw, AT).unwrap_err().code(), code);
    let invalid = tonic::Code::InvalidArgument;
    for key in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
        "acoustic_only",
    ] {
        let mut bad = q.clone();
        bad.as_object_mut().unwrap().remove(key).unwrap();
        denied(bad.to_string(), invalid);
    }
    for value in [
        Value::Null,
        json!(false),
        json!(1),
        json!("true"),
        json!({}),
        json!([]),
    ] {
        let mut bad = q.clone();
        bad["command_origin"] = value;
        denied(bad.to_string(), invalid);
    }
    let original = q.to_string();
    denied(
        format!(
            r#"{},"command_\u006frigin":true}}"#,
            original.trim_end_matches('}')
        ),
        invalid,
    );
    denied(
        json!([
            "private_review",
            "living",
            q["revision"],
            0,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true
        ])
        .to_string(),
        invalid,
    );
    assert_eq!(page(&r, &q), json!({"rows":[]}));
    let expired = tonic::Code::FailedPrecondition;
    {
        let _pending = r.register_change().unwrap();
        denied(original.clone(), expired);
    }
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    q["revision"] = json!(paused.revision);
    denied(q.to_string(), expired);
    let resumed = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    denied(original, expired);
    q["revision"] = json!(resumed.revision);
    assert_eq!(page(&r, &q), json!({"rows":[]}));
}
