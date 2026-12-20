//! RW160. Synthetic private reads only. No new inference or transcript access.
use super::*;

fn request(revision: &str) -> Value {
    let mut q = sample()["request"].take();
    q["revision"] = json!(revision);
    q["command_origin"] = json!(true);
    q["read_coverage"] = json!(true);
    q
}

fn expected(second: &str, third: &str) -> Value {
    json!({"second":second,"third":third})
}

#[tokio::test(start_paused = true)]
async fn read_coverage_tracks_both_jobs_without_returning_text_or_reason() {
    let (_dir, r) = opened(true).await;
    let q = request(&r.status(AT).await.revision);
    let latest = || page(&r, &q)["rows"][0]["read_coverage"].take();
    let mut states = Vec::new();
    for (index, (second, third)) in [
        ("unavailable", "done"),
        ("done", "unavailable"),
        ("unavailable", "unavailable"),
        ("done", "done"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut u = turn();
        u.utterance_id = format!("synthetic-read-{index}");
        u.channels = None;
        r.attempt(&u, AT);
        r.annotate(&u, SPOKEN, false, AT);
        assert_eq!(latest(), expected("pending", "pending"));
        let after = Instant::now() - IDLE;
        r.lock().last_live = after;
        let next = || r.schedule(AT, "es", false, after).1.unwrap().1;
        let read = next();
        assert!(matches!(read.purpose, Purpose::Transcript));
        assert_eq!(latest(), expected("pending", "pending"));
        {
            let mut state = r.lock();
            let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
            let mut reply = replay();
            if index == 0 {
                reply.text = REJECTED.into();
                reply.no_speech_prob = 1.0;
            }
            a.finish(
                read.id,
                if index == 2 {
                    Err(archive::Failure::Timeout)
                } else {
                    Ok(&reply)
                },
            );
        }
        assert_eq!(latest(), expected(second, "pending"));
        let cpu = next();
        assert!(matches!(cpu.purpose, Purpose::Comparison));
        assert_eq!(cpu.id, read.id);
        assert_eq!(latest(), expected(second, "pending"));
        {
            let mut state = r.lock();
            let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
            let mut reply = replay();
            reply.model_id = "whisper-large-v3-int8-cpu".into();
            if index == 1 {
                reply.text.clear();
            }
            a.finish_comparison(
                cpu.id,
                if index == 2 {
                    Err(archive::Failure::Operation)
                } else {
                    Ok(&reply)
                },
            );
        }
        assert_eq!(latest(), expected(second, third));
        states.push(expected(second, third));
    }
    let status = r.status(AT).await;
    let mut old = q.clone();
    old.as_object_mut()
        .unwrap()
        .remove("read_coverage")
        .unwrap();
    let earlier = r.transcript_page(&old.to_string(), AT).unwrap();
    assert!(!earlier.contains("read_coverage"));
    let mut page = page(&r, &q);
    let encoded = page.to_string();
    for forbidden in [
        SPOKEN,
        REJECTED,
        "Control sintético",
        "synthetic-read-",
        "failure",
        "quality",
        "admitted",
    ] {
        assert!(!encoded.contains(forbidden));
    }
    let rows = page["rows"].as_array_mut().unwrap();
    assert_eq!(rows.len(), states.len());
    for (row, state) in rows.iter_mut().rev().zip(states) {
        assert_eq!(
            row.as_object_mut().unwrap().remove("read_coverage"),
            Some(state)
        );
    }
    assert_eq!(page.to_string(), earlier);
    assert_eq!(r.transcript_page(&old.to_string(), AT).unwrap(), earlier);
    assert_eq!(r.status(AT).await, status);
}

#[tokio::test(start_paused = true)]
async fn read_coverage_is_a_named_leaf_of_the_acoustic_branch() {
    let (_dir, r) = opened(true).await;
    let q = request(&r.status(AT).await.revision);
    let deny = |body: String| {
        assert_eq!(
            r.transcript_page(&body, AT).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    };
    for flag in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
        "acoustic_only",
        "command_origin",
    ] {
        let mut bad = q.clone();
        bad.as_object_mut().unwrap().remove(flag).unwrap();
        deny(bad.to_string());
    }
    for flag in ["literal_probe", "cap_levels", "spanish_pair", "unknown"] {
        let mut bad = q.clone();
        bad[flag] = json!(true);
        deny(bad.to_string());
    }
    for value in [
        Value::Null,
        json!(false),
        json!("true"),
        json!(1),
        json!([]),
        json!({}),
    ] {
        let mut bad = q.clone();
        bad["read_coverage"] = value;
        deny(bad.to_string());
    }
    deny(format!(
        r#"{},"read_\u0063overage":true}}"#,
        q.to_string().trim_end_matches('}')
    ));
    deny(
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
            true,
            true
        ])
        .to_string(),
    );
    assert_eq!(page(&r, &q), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn read_coverage_stays_scoped_to_the_cursor_revision_and_private_window() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let mut q = request(&r.status(AT).await.revision);
    let original = q.to_string();
    let mut legacy = sample()["response"].take();
    for row in legacy["rows"].as_array_mut().unwrap() {
        row["command_origin"] = json!("not_command");
        row["read_coverage"] = expected("done", "done");
    }
    assert_eq!(page(&r, &q), legacy);
    q["before"] = json!(2);
    assert_eq!(page(&r, &q), json!({"rows":[legacy["rows"][1]]}));
    q["room_id"] = json!("other");
    assert_eq!(page(&r, &q), json!({"rows":[]}));
    let deny = |body: &str| {
        assert_eq!(
            r.transcript_page(body, AT).unwrap_err().code(),
            tonic::Code::FailedPrecondition
        )
    };
    {
        let _changing = r.register_change().unwrap();
        deny(&original);
    }
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    deny(&original);
    deny(&request(&paused.revision).to_string());
    let resumed = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    // The page exposes whole seconds. Put the deadline exactly on that grid.
    let mut u = turn();
    u.audio_start_bound_unix_ms = 11_000;
    r.attempt(&u, AT);
    deny(&original);
    let current = request(&resumed.revision);
    let visible = page(&r, &current);
    assert_eq!(visible["rows"].as_array().unwrap().len(), 1);
    assert_eq!(visible["rows"][0]["index"], 1);
    let edge = 1_000 * visible["rows"][0]["expires_at"].as_u64().unwrap() - 5_000;
    let read = |now| r.transcript_page(&current.to_string(), now).unwrap();
    assert_eq!(read(edge - 1), visible.to_string());
    assert_eq!(read(edge), json!({"rows":[]}).to_string());
    assert_eq!(page(&r, &current), visible);
    tokio::time::advance(Duration::from_millis(edge - AT)).await;
    assert_eq!(page(&r, &current), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn read_coverage_returns_data_loss_for_an_internally_inconsistent_last_row() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::FollowUp, true);
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    let status = r.status(AT).await;
    let q = request(&status.revision);
    let good = page(&r, &q);
    assert_eq!(good["rows"].as_array().unwrap().len(), 2);
    assert_eq!(good["rows"][1]["kind"], "follow_up");
    {
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        a.rw161_mismatch_oldest_turn();
        // Even without the origin label, the existing trial guard rejects
        // this synthetic inconsistency. No partial page can be returned.
        assert!(a.acoustic_page(0, "living", 0, AT, false).is_none());
        assert!(a.read_coverage_page(0, "living", 0, AT).is_none());
    }
    let error = r.transcript_page(&q.to_string(), AT).unwrap_err();
    assert_eq!(error.code(), tonic::Code::DataLoss);
    assert_eq!(error.message(), "private review unavailable");
    assert_eq!(r.status(AT).await, status);
}
