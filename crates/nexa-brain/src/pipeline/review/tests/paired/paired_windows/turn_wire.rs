//! TS48. One synthetic exchange checked by Brain, the Web route and the panel.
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
