//! In-memory authenticated synthetic delivery through the review worker gates.

mod turn_wire;

use super::*;
use crate::pipeline::review::{IDLE, Purpose, archive};
use nexa_llm::CancellationToken;
use nexa_proto::v1::{TranscribeResponse, WakeReplay};
use serde_json::{Value, json};
use tokio::time::Instant;

const NOW: u64 = 12_101;

fn replay() -> TranscribeResponse {
    TranscribeResponse {
        text: "Control sintético".into(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: -0.2,
        compression_ratio: 1.0,
        no_speech_prob: 0.03,
        wake_replay: Some(WakeReplay {
            trial_voice: None,
            spanish_pair: None,
            literal_probe: None,
            rates: None,
            recipe: "oww-p12-v1".into(),
            primary_peak: Some(0.0),
            probe_peak: Some(1.0),
            primary_frame: 1,
            probe_frame: 11,
        }),
        ..Default::default()
    }
}

async fn stage(r: &Arc<Review>) -> (String, u64, archive::SignalTicket) {
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let fetch = offered(r, &mut session).await;
    assert!(session.accept(pair::seal(&fetch, payload()).unwrap(), &clear, NOW));
    let after = Instant::now() - IDLE;
    r.lock().last_live = after;
    let take = || r.schedule(NOW, "es", false, after).1.unwrap();
    for pass in 0..2 {
        let (_, job) = take();
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        match (pass, job.purpose) {
            (0, Purpose::Transcript) => a.finish(job.id, Err(archive::Failure::Operation)),
            (1, Purpose::Comparison) => {
                a.finish_comparison(job.id, Err(archive::Failure::Operation))
            }
            _ => panic!("unexpected scheduling"),
        }
    }
    let next = || {
        let (rev, mut job) = take();
        let Purpose::Signal(mut ticket) = job.purpose else {
            panic!("expected signal")
        };
        assert!(ticket.prepare(&mut job.input));
        assert!(r.signal_current(&rev, job.id, ticket, NOW));
        (rev, job.id, ticket)
    };
    let (generation, id, active) = next();
    assert!(!active.pair_candidate());
    r.finish_signal(&generation, id, active, Ok(&replay()), NOW);
    let other = next();
    assert!(other.2.pair_candidate());
    other
}

fn query(generation: &str) -> String {
    json!({"view":"private_review","room_id":"living","before":0,"revision":generation}).to_string()
}

#[tokio::test]
async fn trial_voice_is_opt_in_for_one_attempt_and_never_admits_text() {
    let (_dir, r) = opened(true).await;
    let (rev, id, ticket) = stage(&r).await;
    let mut request: Value = serde_json::from_str(&query(&rev)).unwrap();
    let read = |s: &str| r.transcript_page(s, NOW);
    let invalid =
        |s: String| assert_eq!(read(&s).unwrap_err().code(), tonic::Code::InvalidArgument);
    request["trial_voice"] = json!(true);
    invalid(request.to_string());
    request["quality_reasons"] = json!(true);
    invalid(request.to_string());
    request["channel_timing"] = json!(true);
    let wire = request.to_string();
    for bad in [
        json!(false),
        Value::Null,
        json!(1),
        json!("true"),
        json!({}),
        json!([true]),
    ] {
        request["trial_voice"] = bad;
        invalid(request.to_string());
    }
    invalid(format!(
        r#"{},"trial_voice":true}}"#,
        wire.trim_end_matches('}')
    ));
    invalid(json!(["private_review", "living", rev, 0, true, true, true]).to_string());
    assert!(!read(&wire).unwrap().contains("trial_voice"));
    let mut reply = replay();
    reply.no_speech_prob = 1.0;
    reply.wake_replay.as_mut().unwrap().trial_voice = Some(nexa_proto::v1::TrialVoice {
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
    let checked = r
        .measure_signal_pair(&rev, id, ticket, &reply, || NOW, &CancellationToken::new())
        .unwrap();
    r.finish_signal(&rev, id, checked, Ok(&reply), NOW);
    let encoded = read(&wire).unwrap();
    assert_eq!(encoded.matches("trial_voice").count(), 1);
    let mut extended: Value = serde_json::from_str(&wire).unwrap();
    extended["turn_signals"] = json!(true);
    assert_eq!(read(&extended.to_string()).unwrap(), encoded);
    extended["voice_bounds"] = json!(true);
    let mut enhanced: Value = serde_json::from_str(&read(&extended.to_string()).unwrap()).unwrap();
    let mut doc: Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(
        enhanced["rows"][0]["signal_trials"]["other_neutral"]["trial_voice"]
            .as_object_mut()
            .unwrap()
            .remove("bounds"),
        Some(json!({"first":1,"last":1,"first_strong":1,"last_strong":1}))
    );
    assert_eq!(enhanced, doc);
    let other = &mut doc["rows"][0]["signal_trials"]["other_neutral"];
    assert!(other["text"].is_null());
    assert!(other["channel_timing"].is_object());
    assert_eq!(
        other.as_object_mut().unwrap().remove("trial_voice"),
        Some(json!({"frames":1,"voiced":1,"strong":1,"longest":1}))
    );
    request.as_object_mut().unwrap().remove("trial_voice");
    assert_eq!(doc.to_string(), read(&request.to_string()).unwrap());
    assert!(!read(&query(&rev)).unwrap().contains("trial_voice"));
    r.forget(&turn().utterance_id);
    assert!(!read(&wire).unwrap().contains("trial_voice"));
}

#[tokio::test]
async fn channel_timing_requires_the_exact_opt_in_and_the_same_live_window() {
    let (_dir, r) = opened(true).await;
    let (rev, id, ticket) = stage(&r).await;
    let mut request: Value = serde_json::from_str(&query(&rev)).unwrap();
    let invalid = |s: String| {
        assert_eq!(
            r.transcript_page(&s, NOW).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    };
    request["channel_timing"] = json!(true);
    invalid(request.to_string());
    request["quality_reasons"] = json!(true);
    let wire = request.to_string();
    for bad in [
        json!(false),
        Value::Null,
        json!(1),
        json!("true"),
        json!({}),
        json!([true]),
    ] {
        request["channel_timing"] = bad;
        invalid(request.to_string());
    }
    invalid(format!(
        r#"{},"channel_timing":true}}"#,
        wire.trim_end_matches('}')
    ));
    invalid(json!(["private_review", "living", rev, 0, true, true]).to_string());
    let read = |s: &str| r.transcript_page(s, NOW).unwrap();
    assert!(!read(&wire).contains("channel_timing"));
    let checked = r
        .measure_signal_pair(
            &rev,
            id,
            ticket,
            &replay(),
            || NOW,
            &CancellationToken::new(),
        )
        .unwrap();
    r.finish_signal(&rev, id, checked, Ok(&replay()), NOW);
    let encoded = read(&wire);
    assert_eq!(encoded.matches("channel_timing").count(), 1);
    let mut doc: Value = serde_json::from_str(&encoded).unwrap();
    let other = &mut doc["rows"][0]["signal_trials"]["other_neutral"];
    assert!(other["paired_windows"].is_object());
    // One 80 ms frame cannot support a two-half estimate.
    assert_eq!(
        other.as_object_mut().unwrap().remove("channel_timing"),
        Some(json!({"strong_at_zero":0,"confident_halves":0,"contrast":null}))
    );
    request.as_object_mut().unwrap().remove("channel_timing");
    assert_eq!(doc.to_string(), read(&request.to_string()));
    assert!(!read(&query(&rev)).contains("channel_timing"));
    assert!(!encoded.contains(&turn().utterance_id));
    let changing = r.register_change().unwrap();
    assert!(r.transcript_page(&wire, NOW).is_err());
    drop(changing);
    r.forget(&turn().utterance_id);
    assert!(!read(&wire).contains("channel_timing"));
    r.configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(r.transcript_page(&wire, NOW).is_err());
}

#[tokio::test]
async fn optional_work_respects_busy_lock_live_voice_cancellation_and_wall_expiry() {
    let (_dir, r) = opened(true).await;
    let (rev, id, ticket) = stage(&r).await;
    let reply = replay();
    let token = CancellationToken::new();
    let measure = || r.measure_signal_pair(&rev, id, ticket, &reply, || NOW, &token);
    {
        let _held = r.lock();
        assert!(measure().is_none());
    }
    r.activity();
    assert!(measure().is_none());
    r.lock().last_live = Instant::now() - IDLE;
    assert!(
        r.measure_signal_pair(&rev, id, ticket, &reply, || u64::MAX, &token)
            .is_none()
    );
    assert!(measure().is_some());
    token.cancel();
    assert!(measure().is_none());
    // Unavailable metrics alone must not veto the actual reading.
    r.finish_signal(&rev, id, ticket, Ok(&reply), NOW);
    let page = r.transcript_page(&query(&rev), NOW).unwrap();
    let doc: Value = serde_json::from_str(&page).unwrap();
    let v = &doc["rows"][0]["signal_trials"]["other_neutral"];
    assert_eq!(v["text"], reply.text);
    assert_eq!(v["levels"]["windows"]["blocks"], 4);
    assert!(v.get("paired_windows").is_none());
}

#[tokio::test]
async fn pause_rotation_and_forget_never_accept_an_old_pair_with_the_same_index() {
    let (_dir, r) = opened(true).await;
    let (rev, id, ticket) = stage(&r).await;
    let reply = replay();
    let token = CancellationToken::new();
    let measure = || r.measure_signal_pair(&rev, id, ticket, &reply, || NOW, &token);
    let old = measure().unwrap();
    let changing = r.register_change().unwrap();
    assert!(measure().is_none());
    r.finish_signal(&rev, id, old, Ok(&reply), NOW);
    assert!(r.transcript_page(&query(&rev), NOW).is_err());
    drop(changing);
    assert!(
        !r.transcript_page(&query(&rev), NOW)
            .unwrap()
            .contains("paired_windows")
    );
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(r.lock().window.is_none());
    assert!(measure().is_none());
    r.configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    let (new, id2, current) = stage(&r).await;
    assert_eq!(id, id2);
    assert_ne!(new, rev);
    assert!(measure().is_none());
    r.finish_signal(&rev, id, old, Ok(&reply), NOW);
    assert!(
        !r.transcript_page(&query(&new), NOW)
            .unwrap()
            .contains("paired_windows")
    );
    let checked = r
        .measure_signal_pair(&new, id, current, &reply, || NOW, &token)
        .unwrap();
    r.finish_signal(&new, id, checked, Ok(&reply), NOW);
    let page = r.transcript_page(&query(&new), NOW).unwrap();
    assert_eq!(page.matches("paired_windows").count(), 1);
    assert!(!page.contains(&turn().utterance_id));
    r.forget(&turn().utterance_id);
    r.finish_signal(&new, id, checked, Ok(&reply), NOW);
    assert_eq!(r.status(NOW).await.saved_requests, 0);
    assert!(
        !r.transcript_page(&query(&new), NOW)
            .unwrap()
            .contains("paired_windows")
    );
}

#[tokio::test]
async fn changes_after_open_skip_the_scan_without_a_new_grant_or_longer_lease() {
    enum Change {
        Forget,
        Pause,
        Rotate,
        Cancel,
        Expire,
        Live,
    }
    for change in [
        Change::Forget,
        Change::Pause,
        Change::Rotate,
        Change::Cancel,
        Change::Expire,
        Change::Live,
    ] {
        let (_dir, r) = opened(true).await;
        let (generation, id, ticket) = stage(&r).await;
        let reply = replay();
        let token = CancellationToken::new();
        let mut ticks = 0;
        let mut pending = None;
        let clock = || {
            ticks += 1;
            if ticks == 2 {
                // This callback runs after opening and outside the mutex.
                // Keep the row and index fixed when isolating the epoch gate.
                match change {
                    Change::Forget => r.forget(&turn().utterance_id),
                    Change::Pause => pending = Some(r.register_change().unwrap()),
                    Change::Rotate => r.lock().generation.push('x'),
                    Change::Cancel => token.cancel(),
                    Change::Expire => return u64::MAX,
                    Change::Live => r.activity(),
                }
            }
            NOW
        };
        let result = r.measure_signal_pair(&generation, id, ticket, &reply, clock, &token);
        assert_eq!(ticks, 2);
        assert!(result.is_none());
        let now = if matches!(change, Change::Expire) {
            u64::MAX
        } else {
            NOW
        };
        r.finish_signal(&generation, id, ticket, Ok(&reply), now);
        drop(pending);
        let status = r.status(now).await;
        let doc = r.transcript_page(&query(&status.revision), now).unwrap();
        assert!(!doc.contains("paired_windows"));
        match change {
            Change::Forget | Change::Expire => assert_eq!(status.saved_requests, 0),
            Change::Pause | Change::Rotate => {
                let doc: Value = serde_json::from_str(&doc).unwrap();
                assert!(doc["rows"][0]["signal_trials"]["other_neutral"]["text"].is_null());
            }
            Change::Cancel | Change::Live => {
                let doc: Value = serde_json::from_str(&doc).unwrap();
                assert_eq!(
                    doc["rows"][0]["signal_trials"]["other_neutral"]["text"],
                    reply.text
                );
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn turn_signals_require_the_explicit_full_prefix_and_an_active_private_window() {
    let (_dir, r) = opened(true).await;
    let rev = r.status(NOW).await.revision;
    let mut request: Value = serde_json::from_str(&query(&rev)).unwrap();
    let read = |s: &str| r.transcript_page(s, NOW);
    let invalid =
        |s: String| assert_eq!(read(&s).unwrap_err().code(), tonic::Code::InvalidArgument);
    for field in ["quality_reasons", "channel_timing", "trial_voice"] {
        request[field] = json!(true);
    }
    let legacy = request.to_string();
    request["turn_signals"] = json!(true);
    let wire = request.to_string();
    for field in ["quality_reasons", "channel_timing", "trial_voice"] {
        let mut missing = request.clone();
        missing.as_object_mut().unwrap().remove(field);
        invalid(missing.to_string());
    }
    for value in [
        json!(false),
        Value::Null,
        json!(1),
        json!("true"),
        json!({}),
        json!([true]),
    ] {
        request["turn_signals"] = value;
        invalid(request.to_string());
    }
    invalid(format!(
        r#"{},"turn_signals":true}}"#,
        wire.trim_end_matches('}')
    ));
    invalid(json!(["private_review", "living", rev, 0, true, true, true, true]).to_string());
    let mut u = turn();
    u.kind = UtteranceKind::FollowUp.into();
    u.follow_up_of = "previous".into();
    r.attempt(&u, NOW);
    let prior = read(&legacy).unwrap();
    assert!(!prior.contains("signal_trials"));
    let mut doc: Value = serde_json::from_str(&read(&wire).unwrap()).unwrap();
    let row = &mut doc["rows"][0];
    assert_eq!(row["kind"], "follow_up");
    assert_eq!(row["signal_trials"]["neutral"]["status"], "pending");
    row.as_object_mut().unwrap().remove("signal_trials");
    assert_eq!(doc.to_string(), prior);
    assert_eq!(read(&legacy).unwrap(), prior);
    let changing = r.register_change().unwrap();
    assert!(read(&wire).is_err());
    drop(changing);
    r.forget(&u.utterance_id);
    assert!(!read(&wire).unwrap().contains("signal_trials"));
    r.configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(read(&wire).is_err());
    let (_dir, without_private) = opened(false).await;
    request["turn_signals"] = json!(true);
    request["revision"] = json!(without_private.status(NOW).await.revision);
    assert_eq!(
        without_private
            .transcript_page(&request.to_string(), NOW)
            .unwrap_err()
            .code(),
        tonic::Code::FailedPrecondition
    );
}
