//! Synthetic turns and diagnostic codes shared with the strict Web decoder.
use super::*;
use nexa_proto::v1::{SpanishMarks, SpanishPair, SpanishPairRecipe, WakeRates};
use tonic::Code;

fn fixture() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests-v2/voice_lab/spanish_pair_wire.json"
    )))
    .unwrap()
}

fn sample() -> TranscribeResponse {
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
    let marks = |address, caution, target, action| {
        Some(SpanishMarks {
            address: Some(address),
            caution: Some(caution),
            target: Some(target),
            action: Some(action),
        })
    };
    w.spanish_pair = Some(SpanishPair {
        recipe: SpanishPairRecipe::EsRnnt160V1.into(),
        samples: Some(5120),
        plain: marks(2, 0, 2, 4),
        lead160: marks(1, 4, 3, 0),
    });
    reply
}

#[tokio::test(start_paused = true)]
async fn one_request_shows_codes_and_one_absence_on_the_original_cursor() {
    let (_dir, r) = opened(true).await;
    stage_turn(&r, UtteranceKind::RecoveredCommand, true);
    let mut u = turn();
    u.kind = UtteranceKind::FollowUp.into();
    u.utterance_id = "388a983c-ccfd-4844-a823-021ef5ee4404".into();
    u.follow_up_of = "synthetic-parent".into();
    u.captured_at_unix_ms += 1000;
    u.audio_start_bound_unix_ms += 1000;
    u.pcm_f32le = 0.03125f32.to_le_bytes().repeat(5120);
    u.channels = None;
    r.attempt(&u, AT);
    r.annotate(&u, SPOKEN, false, AT);
    {
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        let (id, second) = a.next("es").unwrap();
        assert_eq!(second.spanish_pair_recipe, 0);
        a.finish(id, Err(archive::Failure::Operation));
        let (ticket, input) = a.comparison(20_000).unwrap();
        assert_eq!(ticket, id);
        assert_eq!(input.spanish_pair_recipe(), SpanishPairRecipe::EsRnnt160V1);
        a.finish_comparison(id, Ok(&sample()));
    }
    let mut expected = fixture();
    let mut q = expected["request"].take();
    let status = r.status(AT).await;
    q["revision"] = json!(status.revision);
    let read = |body: &Value| -> Value {
        serde_json::from_str(&r.transcript_page(&body.to_string(), AT).unwrap()).unwrap()
    };
    assert_eq!(read(&q), expected["response"]);
    assert_eq!(r.status(AT).await, status);
    let mut cursor = q.clone();
    cursor["before"] = json!(2);
    assert_eq!(
        read(&cursor),
        json!({"rows":[expected["response"]["rows"][1]]})
    );
    cursor["room_id"] = json!("other");
    assert_eq!(read(&cursor), json!({"rows":[]}));
    let mut earlier = q.clone();
    earlier.as_object_mut().unwrap().remove("spanish_pair");
    assert!(read(&earlier).to_string().contains(SPOKEN));
    for k in ["acoustic_only", "literal_probe"] {
        let mut old = earlier.clone();
        old[k] = json!(true);
        assert!(!read(&old).to_string().contains("spanish_pair"));
    }
    r.forget(&u.utterance_id);
    assert_eq!(read(&q), json!({"rows":[expected["response"]["rows"][1]]}));
    tokio::time::advance(Duration::from_secs(86_400)).await;
    assert_eq!(read(&q), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn require_the_exact_private_branch_all_grants_and_the_current_generation() {
    let (_dir, r) = opened(true).await;
    let mut q = fixture()["request"].take();
    q["revision"] = json!(r.status(AT).await.revision);
    let code = |body: &str| r.transcript_page(body, AT).unwrap_err().code();
    assert!(r.transcript_page(&q.to_string(), AT).is_ok());
    for key in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
    ] {
        let mut missing = q.clone();
        missing.as_object_mut().unwrap().remove(key);
        assert_eq!(code(&missing.to_string()), Code::InvalidArgument);
    }
    for key in [
        "acoustic_only",
        "command_origin",
        "literal_probe",
        "cap_levels",
    ] {
        let mut mixed = q.clone();
        mixed[key] = json!(true);
        assert_eq!(code(&mixed.to_string()), Code::InvalidArgument);
    }
    for value in [
        Value::Null,
        json!(1),
        json!(false),
        json!("true"),
        json!([true]),
        json!({}),
    ] {
        let mut malformed = q.clone();
        malformed["spanish_pair"] = value;
        assert_eq!(code(&malformed.to_string()), Code::InvalidArgument);
    }
    let prior = q.to_string();
    let repeated = format!(r#"{},"spanish_pair":true}}"#, prior.trim_end_matches('}'));
    assert_eq!(code(&repeated), Code::InvalidArgument);
    let guard = r.register_change().unwrap();
    assert_eq!(code(&prior), Code::FailedPrecondition);
    drop(guard);
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    q["revision"] = json!(paused.revision);
    assert_eq!(code(&prior), Code::FailedPrecondition);
    assert_eq!(code(&q.to_string()), Code::FailedPrecondition);
    let resumed = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert_eq!(code(&prior), Code::FailedPrecondition);
    q["revision"] = json!(resumed.revision);
    assert_eq!(
        r.transcript_page(&q.to_string(), AT).unwrap(),
        r#"{"rows":[]}"#
    );
    let (_legacy, legacy) = opened(false).await;
    q["revision"] = json!(legacy.status(AT).await.revision);
    assert_eq!(
        legacy
            .transcript_page(&q.to_string(), AT)
            .unwrap_err()
            .code(),
        Code::FailedPrecondition
    );
}
