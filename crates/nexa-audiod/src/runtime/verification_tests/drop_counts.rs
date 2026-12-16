//! Sum the counted journal entries only. Ordinary background events, yields,
//! unrelated publications and unregistered rooms cannot invent a wake loss.
use super::*;

#[tokio::test]
async fn each_provisional_veto_has_a_distinct_closed_cause() {
    use ProvisionalVeto::*;
    for (block, cause) in [
        (Primary, "primary_active"),
        (Reserve, "reserve_active"),
        (Playback, "playback_active"),
        (PlaybackState, "playback_state_error"),
        (Echo, "echo_tail"),
        (SecondaryScore, "secondary_score_unavailable"),
        (InvalidSecondaryScore, "secondary_score_invalid"),
        (Interruption, "interruption_active"),
        (MissingStamp, "missing_frame_stamp"),
        (FollowUp, "follow_up_active"),
        (PrimaryScore, "primary_threshold_met"),
        (InvalidPrimaryScore, "primary_score_invalid"),
        (MissingProof, "missing_quiet_proof"),
        (InvalidProof, "quiet_proof_invalid"),
    ] {
        let (service, _gate, _stop) = setup();
        let log = Log::default();
        let _guard = log.listen();
        service.drop_command(ROOM, WakeDrop::Provisional(block));
        assert_eq!(counts(&service).await, (1, 0));
        log.dropped(
            "provisional",
            json!({"message":"provisional wake superseded","cause":cause}),
        );
    }
}

#[tokio::test]
async fn failed_workers_and_playback_vetoes_do_not_expose_raw_errors() {
    for (failure, cause) in [
        (ShadowFailure::WorkerJoin, "worker_join_error"),
        (ShadowFailure::ModelLock, "model_lock_error"),
    ] {
        let (service, _gate, _stop) = setup();
        let log = Log::default();
        let _guard = log.listen();
        service.drop_command(ROOM, WakeDrop::Verification(failure));
        assert_eq!(counts(&service).await, (1, 0));
        log.rejected("unavailable_or_timeout", cause);
    }
    for (failure, cause) in [
        (WakeDrop::PlaybackActive, "playback_active"),
        (WakeDrop::PlaybackState, "playback_state_error"),
    ] {
        let (service, _gate, _stop) = setup();
        let log = Log::default();
        let _guard = log.listen();
        service.drop_command(ROOM, failure);
        assert_eq!(counts(&service).await, (1, 0));
        log.dropped(
            "secondary_publication",
            json!({
                "message":"verified clip superseded before publication","cause":cause
            }),
        );
    }
}

#[tokio::test]
async fn capture_loss_and_expiry_are_per_room_and_yield_is_not_a_drop() {
    let (service, _gate, _stop) = setup();
    let other = "other";
    service
        .update_microphone(MicrophoneRoomStatus {
            room_id: other.into(),
            ..Default::default()
        })
        .unwrap();
    let log = Log::default();
    let _guard = log.listen();
    service.record_wake(ROOM, WakeEvent::Yielded);
    let mut frames = service.microphone_frames(other);
    frames.observe(crate::ambient_guard::GuardState::Strict, 0.50);
    frames.guard_blocked();
    service.drop_command(MARKER, WakeDrop::NextTurn);
    let global_only = json!({"message":"wake counter unavailable","wake_drop_unattributed":true});
    assert_eq!(log.fields(), std::slice::from_ref(&global_only));
    service.drop_command(
        ROOM,
        WakeDrop::CaptureGap {
            discarded_samples: 296,
        },
    );
    service.drop_command(other, WakeDrop::ArbitrationExpired { age_ms: 8111 });
    // PendingWake::poll currently yields on supersession and time limits.
    // Only the explicit Expired arm, if ever returned, may report this.
    service.drop_command(ROOM, WakeDrop::StandbyExpired);
    let fields = log.fields();
    assert_eq!(
        fields,
        [
            global_only,
            json!({"message":"capture samples lost; clearing partial speech","room_id":ROOM,"stage":"capture",
            "wake_dropped":true,"cause":"discontinuity","command":true,"discarded_samples":296}),
            json!({"message":"wake arbitration expired before completion","room_id":other,"stage":"arbitration",
            "wake_dropped":true,"cause":"claim_expired","age_ms":8111}),
            json!({"message":"wake reserve expired","room_id":ROOM,"stage":"standby",
            "wake_dropped":true,"cause":"reserve_expired"}),
        ]
    );
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    for mic in &snapshot.microphones {
        let marked = fields
            .iter()
            .filter(|f| f["room_id"] == mic.room_id && f["wake_dropped"] == true)
            .count();
        let counts = mic.wake.as_ref().unwrap();
        assert_eq!(counts.dropped, marked as u64);
        assert_eq!(counts.yielded, u64::from(mic.room_id == ROOM));
    }
}
