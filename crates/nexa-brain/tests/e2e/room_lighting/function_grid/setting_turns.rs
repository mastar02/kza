//! BA18-V. The direct-only settings from rioplatense must not inherit
//! authority from a general conversation or two matching secondary readings.
use super::*;

const PARENT: &str = "ba18-clock";
const TEST: &str = "ba18-turn";
const CLOCK: &str = "Nexa, ¿qué hora es?";
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

macro_rules! setting {
    ($case:ident, $goal:ident, $phrase:literal) => {
        mod $case {
            use super::*;

            #[tokio::test]
            async fn legacy_followup() -> Result {
                trial(Kind::FollowUp, $goal, $phrase).await
            }

            #[tokio::test]
            async fn matched_secondary() -> Result {
                trial(Kind::MultiRateWake, $goal, $phrase).await
            }
        }
    };
}

setting!(
    color_beneficiary,
    Yellow,
    "Nexa, cambiame la luz a amarillo."
);
setting!(
    color_here,
    Yellow,
    "Nexa, poné la luz de acá de color amarillo."
);
setting!(
    color_noun,
    Yellow,
    "Nexa, cambiá el color de la luz a amarillo."
);
setting!(
    brightness_beneficiary,
    Dim,
    "Nexa, bajame el brillo de la luz al cuarenta por ciento."
);
setting!(brightness_leave, Dim, "Nexa, dejame la luz al 40%.");
setting!(
    brightness_first,
    Dim,
    "Nexa, poneme al cuarenta por ciento el brillo de la luz."
);

#[tokio::test]
async fn general_window_accepts_a_clock_question_without_a_name_or_wake() -> Result {
    trial(Kind::FollowUp, Time, "Qué hora es").await
}

#[tokio::test]
async fn matched_secondary_accepts_the_same_clock_question() -> Result {
    trial(Kind::MultiRateWake, Time, CLOCK).await
}

// Count wakes on the actual turn stream. The name in the transcript
// must not turn a continuation into a second acoustic detection.
async fn observe(events: &mut Events, id: &str, kind: Kind) -> Result<Value> {
    let mut wakes = 0;
    let row = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let row = events
                .message()
                .await?
                .ok_or_else(|| tonic::Status::aborted("event stream ended"))?;
            if row.conversation_id != id {
                continue;
            }
            match row.kind() {
                Event::Wake => wakes += 1,
                Event::Turn => return Ok::<_, tonic::Status>(row),
                _ => panic!("unexpected event before admission"),
            }
        }
    })
    .await??;
    assert_eq!(wakes, usize::from(kind != Kind::FollowUp));
    assert_eq!(row.room_id, "living");
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    Ok(turn)
}

async fn clock_reply(h: &mut Harness, events: &mut Events, id: &str, turn: &Value) -> Result {
    assert_eq!(turn["admitted"], true);
    assert_eq!(turn["path"], Time.path());
    assert_eq!(receive(&mut h.spoken).await?, Time.reply());
    let frames = h.playback().await?;
    assert!(frames.iter().any(|c| !c.pcm_f32le.is_empty()));
    assert!(frames.iter().all(|c| c.zone_id == "zone_living"));
    for status in ["started", "completed"] {
        let tts = event(events, Event::Tts, id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&tts.payload_json)?["status"],
            status
        );
    }
    Ok(())
}

async fn open_general(h: &mut Harness, events: &mut Events) -> Result {
    h.capture_clip(
        CLOCK,
        v1::AudioUtterance {
            utterance_id: PARENT.into(),
            room_id: "living".into(),
            kind: Kind::Command.into(),
            wake_score: 0.80,
            uncontested_wake: true,
            capture_epoch: 7,
            ..Default::default()
        },
    )
    .await?;
    let turn = observe(events, PARENT, Kind::Command).await?;
    clock_reply(h, events, PARENT, &turn).await?;
    // No overlap with the two-second test clip. Keep the simulated clock
    // inside the first turn's window and the same minute.
    assert!(h.config.core.household.voice_choice_window_s > 3);
    h.clock.advance(3);
    Ok(())
}

async fn trial(kind: Kind, goal: Goal, text: &str) -> Result {
    let secondary = kind == Kind::MultiRateWake;
    // Even the read-only controls start with the same blue lamp at 100%.
    let initial = if goal == Time { Dim } else { goal };
    let (mut h, ha, state) = if secondary {
        house::setup_with(initial, |cfg| {
            cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                room_id: "living".into(),
                verifier_model: "stt/verifier".into(),
            });
        })
        .await?
    } else {
        house::setup_with_mode(initial, |_| {}, false).await?
    };
    let review = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(actor(Role::Operator, &[P::AdminManage])),
        })
        .await?
        .into_inner();
    assert!(!review.persistence_failed);
    assert_eq!(
        (review.private_mode, review.enabled),
        (secondary, secondary)
    );
    assert!(!h.config.core.audio.voice_evaluation_only);
    assert!(h.config.ha_controls.allows(LIVING, "brightness"));
    assert!(h.config.ha_controls.allows(LIVING, "rgb_color"));

    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let mut clip = v1::AudioUtterance {
        utterance_id: TEST.into(),
        room_id: "living".into(),
        kind: kind.into(),
        rms: 0.08,
        capture_epoch: 7,
        ..Default::default()
    };
    if secondary {
        clip.wake_score = 0.80;
        clip.uncontested_wake = true;
        clip.parakeet_shadow_text = text.into();
        clip.parakeet_latency_ms = 80;
    } else {
        open_general(&mut h, &mut events).await?;
        // The transcript may contain the name, but the microphone sent no wake.
        clip.follow_up_of = PARENT.into();
    }
    h.tail.answer(TEST, v1::CommandTailState::Quiet).await;
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    h.capture_scripted(clip, 32_000, vec![read]).await?;
    // An expired or mismatched continuation disappears before STT and
    // produces no Turn. Check the actual reason, not just a silent house.
    let turn = observe(&mut events, TEST, kind).await?;
    if goal == Time {
        clock_reply(&mut h, &mut events, TEST, &turn).await?;
        if secondary {
            assert_eq!(turn["reason"], "verified_multi_rate_query");
            assert_eq!(turn["multi_rate_gate"], "matched");
        }
    } else {
        assert_eq!(turn["admitted"], false);
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        let local_color = text == "Nexa, poné la luz de acá de color amarillo.";
        let path = if local_color {
            "PATH_TYPE_REJECTED"
        } else {
            "PATH_TYPE_SLOW_LLM"
        };
        assert_eq!(turn["path"], path);
        if secondary {
            assert_eq!(turn["reason"], "unverified_multi_rate_wake");
            assert_eq!(turn["multi_rate_gate"], "outside_pattern");
        } else {
            let reason = if local_color {
                "unresolved_room"
            } else {
                "unverified_light_setting"
            };
            assert_eq!(turn["reason"], reason);
            assert_eq!(turn.get("multi_rate_gate"), Some(&Value::Null));
        }
    }
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    let snapshot = catalog(&mut h).await?;
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let tails = h.tail.requests.clone();
    drop(events);
    h.stop().await?;

    let mut reads = 0;
    while let Ok(mode) = modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    assert_eq!(reads, if secondary { 1 } else { 2 });
    assert!(receipts.is_empty());
    assert!(tails.lock().await.is_empty());
    assert!(spoken.try_recv().is_err());
    assert!(played.try_recv().is_err());
    // HA and both model endpoints share this double. No POST to any of them.
    let log = ha.received_requests().await.ok_or("missing request log")?;
    assert!(!log.is_empty());
    assert!(
        log.iter()
            .all(|r| r.method.as_str() == "GET" && house::expected_transport(r))
    );
    house::check(&snapshot, &state, initial, false)
}
