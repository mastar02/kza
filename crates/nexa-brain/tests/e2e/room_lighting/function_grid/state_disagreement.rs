//! An ordinary state question can reach the local reader from SlowLlm.
//! A true but unqualified answer about the wrong lamp is misleading. Keep
//! the source in the living room (off) with the study light on throughout.
use super::*;

const STUDY: &str = "Nexa, ¿me decís cómo quedó la luz del escritorio?";
const LIVING_QUERY: &str = "Nexa, ¿me decís cómo quedó la luz del living?";
const SWITCH_OFF: &str = "Nexa, apagá la luz del escritorio.";

#[tokio::test]
async fn matching_study_reads_report_on() -> Result {
    trial(STUDY, STUDY, Some(State.reply())).await
}

#[tokio::test]
async fn different_wording_of_the_same_state_is_not_a_conflict() -> Result {
    trial(
        STUDY,
        "Nexa, ¿cómo está la luz del escritorio?",
        Some(State.reply()),
    )
    .await
}

#[tokio::test]
async fn no_second_read_keeps_the_single_engine_question() -> Result {
    trial(STUDY, "", Some(State.reply())).await
}

#[tokio::test]
async fn changing_only_the_device_is_a_conflict() -> Result {
    trial(STUDY, "Nexa, ¿cómo está el aire del escritorio?", None).await
}

#[tokio::test]
async fn quoting_an_otherwise_identical_question_does_not_confirm_it() -> Result {
    trial(
        STUDY,
        "Nexa, «¿me decís cómo quedó la luz del escritorio?»",
        None,
    )
    .await
}

#[tokio::test]
async fn a_punctuation_only_shadow_is_not_missing() -> Result {
    trial(STUDY, "…", None).await
}

#[tokio::test]
async fn matching_living_reads_report_off() -> Result {
    trial(LIVING_QUERY, LIVING_QUERY, Some("La luz está apagada.")).await
}

#[tokio::test]
async fn study_question_with_living_shadow_cannot_choose_a_lamp() -> Result {
    trial(STUDY, LIVING_QUERY, None).await
}

#[tokio::test]
async fn living_question_with_study_shadow_cannot_choose_a_lamp() -> Result {
    trial(LIVING_QUERY, STUDY, None).await
}

#[tokio::test]
async fn a_switch_shadow_does_not_corroborate_a_question_about_the_same_lamp() -> Result {
    trial(STUDY, SWITCH_OFF, None).await
}

#[tokio::test]
async fn a_question_shadow_cannot_authorize_the_switch_either() -> Result {
    trial(SWITCH_OFF, STUDY, None).await
}

async fn trial(primary: &str, shadow: &str, expected: Option<&str>) -> Result {
    let (mut h, ha, state) = house::setup_with(State, |cfg| {
        cfg.core.audio.parakeet_model = "stt/verifier".into();
    })
    .await?;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10); // Keep the whole scripted clip after synthetic consent.
    // An available quiet tail must not mask a missing transcript veto.
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: State.source().into(),
            kind: Kind::Command.into(),
            wake_score: 0.80,
            rms: 0.08,
            uncontested_wake: true,
            capture_epoch: 7,
            parakeet_shadow_text: shadow.into(),
            parakeet_latency_ms: 80,
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: primary.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(row.room_id, State.source());
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["kind"], Kind::Command.as_str_name());
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    if admitted {
        let chunks = h.playback().await?;
        assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
        assert!(chunks.iter().all(|c| c.zone_id == "zone_living"));
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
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
    drop(events);
    h.stop().await?;

    // Both model endpoints and the simulated household share this ledger.
    let requests = ha.received_requests().await.ok_or("missing request log")?;
    assert!(!requests.is_empty());
    assert!(
        requests
            .iter()
            .all(|r| r.method.as_str() == "GET" && house::expected_transport(r))
    );
    assert!(receipts.is_empty());
    house::check(&snapshot, &state, State, false)?;
    let reply = spoken.try_recv().ok();
    assert_eq!(admitted, reply.is_some());
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    if let Some(answer) = expected {
        assert!(admitted);
        assert_eq!(turn["path"], State.path());
        assert_eq!(reply.as_deref(), Some(answer));
    } else {
        // Allow the existing clarification or an explicit abstention.
        // Neither channel can select the destination or grant an action.
        assert!(
            matches!(
                reply.as_deref(),
                None | Some(
                    "¿Qué dispositivo y qué habitación querés consultar?"
                        | "No pude verificar el estado. No hice cambios."
                )
            ),
            "conflicting reads via {} ({}), study_answer={}, living_answer={}",
            turn["path"],
            turn["reason"],
            reply.as_deref() == Some(State.reply()),
            reply.as_deref() == Some("La luz está apagada.")
        );
    }
    Ok(())
}
