//! TS48. One synthetic exchange checked by Brain, the Web route and the panel.
mod acoustic_only;
mod literal_probe;
mod signal_bands;
mod spanish_pair;
use super::*;
use nexa_proto::v1::TrialVoice;

const AT: u64 = 14_000;
const SPOKEN: &str = "Nexa, apagá el escritorio";
const REJECTED: &str = "Texto sintético descartado";

fn exchange() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateTurnSignalsWire.json"
    )))
    .unwrap()
}

fn stage_turn(r: &Arc<Review>, kind: UtteranceKind, trials: bool) {
    let mut u = turn();
    u.kind = kind.into();
    if kind == UtteranceKind::FollowUp {
        u.utterance_id = "388a983c-ccfd-4844-a823-021ef5ee4404".into();
        u.follow_up_of = "synthetic-parent".into();
        u.captured_at_unix_ms += 1000;
        u.audio_start_bound_unix_ms += 1000;
        // Keep the same energy card but select the other live input.
        // Swapping either crop across turns must change the wire fixture.
        u.channels.as_mut().unwrap().live_channel = Some(1);
        u.pcm_f32le = 0.03125f32.to_le_bytes().repeat(1280);
    } else {
        u.ambiguous_source = true;
    }
    r.attempt(&u, AT);
    r.annotate(&u, SPOKEN, false, AT);

    // Run the real scheduler and archive. Only the ML replies are synthetic.
    let after = Instant::now() - IDLE;
    r.lock().last_live = after;
    let next = || r.schedule(AT, "es", false, after).1.unwrap();
    for pass in 0..2 {
        let (_, job) = next();
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        let mut reply = replay();
        reply.text = SPOKEN.into();
        match (pass, job.purpose) {
            (0, Purpose::Transcript) => a.finish(job.id, Ok(&reply)),
            (1, Purpose::Comparison) => {
                reply.model_id = "whisper-large-v3-int8-cpu".into();
                a.finish_comparison(job.id, Ok(&reply));
            }
            _ => panic!("unexpected scheduling"),
        }
    }
    let profiles = if trials { 3 } else { 0 };
    for pass in 0..profiles {
        let (generation, mut job) = next();
        let Purpose::Signal(mut ticket) = job.purpose else {
            panic!("expected signal trial")
        };
        assert_eq!(job.input.pcm_f32le, u.pcm_f32le);
        assert!(job.input.include_trial_voice && ticket.prepare(&mut job.input));
        assert!(!ticket.pair_candidate() && r.signal_current(&generation, job.id, ticket, AT));
        let mut reply = replay();
        reply.wake_replay.as_mut().unwrap().trial_voice = Some(TrialVoice {
            recipe: "silero80-v1".into(),
            frames: Some(1),
            voiced: Some(1),
            strong: Some(1),
            longest: Some(1),
            bounds: Some(nexa_proto::v1::TrialVoiceBounds {
                first: Some(1),
                last: Some(1),
                first_strong: Some(1),
                last_strong: Some(1),
            }),
        });
        // Valid neutral, rejected peak with independent measurements, timed-out high pass.
        let response = match pass {
            0 => {
                reply.text = SPOKEN.into();
                Ok(&reply)
            }
            1 => {
                reply.text = REJECTED.into();
                reply.no_speech_prob = 1.0;
                Ok(&reply)
            }
            _ => Err(archive::Failure::Timeout),
        };
        r.finish_signal(&generation, job.id, ticket, response, AT);
    }
    assert!(r.schedule(AT, "es", false, after).1.is_none());
}

#[tokio::test(start_paused = true)]
async fn ts48_wire_real_private_page_with_and_without_turn_trials() {
    let (_dir, r) = opened(true).await;
    let wire = exchange();
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let before = r.status(AT).await;
    assert_eq!((before.saved_requests, before.archive_evicted), (2, 0));

    // The live consent revision is the only non-deterministic field.
    let mut request = wire["request"].clone();
    request["revision"] = json!(before.revision);
    let first_id = turn().utterance_id;
    for detailed in [false, true] {
        let mut body = request.clone();
        let mut expected = wire["response"].clone();
        if !detailed {
            body.as_object_mut()
                .unwrap()
                .remove("turn_signals")
                .unwrap();
            for row in expected["rows"].as_array_mut().unwrap() {
                row.as_object_mut()
                    .unwrap()
                    .remove("signal_trials")
                    .unwrap();
            }
        }
        let encoded = r.transcript_page(&body.to_string(), AT).unwrap();
        assert!(encoded.len() < 8192);
        for private in [REJECTED, "synthetic-parent", first_id.as_str(), "pcm_f32le"] {
            assert!(!encoded.contains(private));
        }
        assert_eq!(serde_json::from_str::<Value>(&encoded).unwrap(), expected);
    }
    assert_eq!(r.status(AT).await, before);

    let body = request.to_string();
    let changing = r.register_change().unwrap();
    assert_eq!(
        r.transcript_page(&body, AT).unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
    drop(changing);
    r.forget(&first_id);
    let read =
        |now| serde_json::from_str::<Value>(&r.transcript_page(&body, now).unwrap()).unwrap();
    assert_eq!(read(AT), json!({"rows":[wire["response"]["rows"][0]]}));
    assert_eq!(read(86_352_000), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn ts48_wire_no_spare_budget_hides_only_the_new_trials() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    // Cap the archive at one measured turn plus exactly one ordinary turn.
    // A missing card on this placeholder prevents any optional reservation.
    let mut ordinary = turn();
    ordinary.utterance_id = "budget-placeholder".into();
    ordinary.kind = UtteranceKind::FollowUp.into();
    ordinary.channels = None;
    r.attempt(&ordinary, AT);
    r.lock()
        .window
        .as_mut()
        .unwrap()
        .archive
        .as_mut()
        .unwrap()
        .cap_at_current_usage();
    r.forget(&ordinary.utterance_id);
    stage_turn(&r, UtteranceKind::FollowUp, false);

    let status = r.status(AT).await;
    assert_eq!((status.saved_requests, status.archive_evicted), (2, 0));
    let mut wire = exchange();
    wire["request"]["revision"] = json!(status.revision);
    let encoded = r.transcript_page(&wire["request"].to_string(), AT).unwrap();
    let newest = &mut wire["response"]["rows"][0];
    newest["index"] = json!(3);
    newest
        .as_object_mut()
        .unwrap()
        .remove("signal_trials")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&encoded).unwrap(),
        wire["response"]
    );
}

#[tokio::test(start_paused = true)]
async fn voice_bounds_require_explicit_contiguous_capabilities_and_no_pending_change() {
    let (_dir, r) = opened(true).await;
    let mut body = exchange()["request"].take();
    let rev = r.status(AT).await.revision;
    body["revision"] = json!(rev);
    body["voice_bounds"] = json!(true);
    let wire = body.to_string();
    let denied = |s: &str, code| assert_eq!(r.transcript_page(s, AT).unwrap_err().code(), code);
    let invalid = tonic::Code::InvalidArgument;
    let prefix = [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
    ];
    for missing in prefix {
        let mut altered = body.clone();
        altered.as_object_mut().unwrap().remove(missing).unwrap();
        denied(&altered.to_string(), invalid);
    }
    for bad in [
        json!(false),
        Value::Null,
        json!("true"),
        json!(1),
        json!({}),
        json!([]),
    ] {
        body["voice_bounds"] = bad;
        denied(&body.to_string(), invalid);
    }
    denied(
        &format!(r#"{},"voice_bounds":true}}"#, wire.trim_end_matches('}')),
        invalid,
    );
    denied(
        &json!([
            "private_review",
            "living",
            rev,
            0,
            true,
            true,
            true,
            true,
            true
        ])
        .to_string(),
        invalid,
    );
    assert!(r.transcript_page(&wire, AT).is_ok());
    let _changing = r.register_change().unwrap();
    denied(&wire, tonic::Code::FailedPrecondition);
}

#[tokio::test(start_paused = true)]
async fn voice_bounds_are_revoked_on_pause_and_do_not_follow_a_new_consent_revision() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    let mut body = exchange()["request"].take();
    body["voice_bounds"] = json!(true);
    body["signal_bands"] = json!(true);
    body["revision"] = json!(r.status(AT).await.revision);
    let prior = body.to_string();
    let read = |s: &str| r.transcript_page(s, AT);
    let denied = |s: &str| assert_eq!(read(s).unwrap_err().code(), tonic::Code::FailedPrecondition);
    let visible: Value = serde_json::from_str(&read(&prior).unwrap()).unwrap();
    assert!(visible["rows"][0]["signal_trials"]["neutral"]["levels"]["bands"].is_array());
    assert_eq!(
        visible["rows"][0]["signal_trials"]["neutral"]["trial_voice"]["bounds"],
        json!({"first":1,"last":1,"first_strong":1,"last_strong":1})
    );

    // Guest mode keeps the private policy but removes the entire review window.
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(paused.private_mode && !paused.enabled);
    assert_eq!(paused.saved_requests, 0);
    denied(&prior);
    body["revision"] = json!(paused.revision);
    let guest = body.to_string();
    denied(&guest);

    let reopened = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(reopened.enabled && reopened.private_mode);
    body["revision"] = json!(reopened.revision);
    let current = body.to_string();
    assert_eq!(
        serde_json::from_str::<Value>(&read(&current).unwrap()).unwrap(),
        json!({"rows":[]})
    );
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let fresh: Value = serde_json::from_str(&read(&current).unwrap()).unwrap();
    assert_eq!(fresh["rows"].as_array().unwrap().len(), 1);
    assert_eq!(fresh["rows"][0]["kind"], "follow_up");
    assert_eq!(fresh["rows"][0]["index"], visible["rows"][0]["index"]);
    denied(&prior);
    denied(&guest);
}

#[tokio::test(start_paused = true)]
async fn voice_bounds_on_recovered_and_follow_up_turns_only_extend_measured_views() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    stage_turn(&r, UtteranceKind::FollowUp, true);
    let before = r.status(AT).await;
    let mut wire = exchange();
    wire["request"]["revision"] = json!(before.revision);
    wire["request"]["voice_bounds"] = json!(true);
    let body = wire["request"].to_string();
    let read = |at| serde_json::from_str::<Value>(&r.transcript_page(&body, at).unwrap()).unwrap();
    // The older TS48 exchange includes a quality failure and a timeout.
    // Only the quality failure has a valid replay and its own measurements.
    for row in wire["response"]["rows"].as_array_mut().unwrap() {
        for profile in ["neutral", "peak"] {
            row["signal_trials"][profile]["trial_voice"]["bounds"] =
                json!({"first":1,"last":1,"first_strong":1,"last_strong":1});
        }
    }
    assert_eq!(read(AT), wire["response"]);
    assert_eq!(r.status(AT).await, before);
    r.forget(&turn().utterance_id);
    assert_eq!(read(AT), json!({"rows":[wire["response"]["rows"][0]]}));
    assert_eq!(read(86_352_000), json!({"rows":[]}));
}
