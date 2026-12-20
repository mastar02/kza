//! HF88-P. A self-correction can straddle two publications. The first
//! hypothesis must be safe on its own, before the next words are available.
use super::*;
use nexa_household::Clock;

const FIRST: &str = "incomplete-correction";
const CHILD: &str = "rest-of-correction";

const REPAIR: &str = "incomplete_light_correction";

async fn split(
    first: &str,
    next: &str,
    gap_ms: i64,
    on: bool,
    paired: bool,
    rejection: Option<&str>,
) -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 60, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut expected = Vec::new();
    if !on {
        let mut seed = panel("seed", "turn_on");
        seed.entity_id = LIGHT.into();
        assert_eq!(
            h.client
                .execute_home_action(seed)
                .await?
                .into_inner()
                .status,
            "confirmed"
        );
        expected.push("light/turn_on");
    }
    lighting(&mut h, !on, false).await?;
    script(&ha, if on { "turn_on" } else { "turn_off" }).await;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(FIRST, v1::CommandTailState::Quiet).await;
    let reads = [first, next].map(|text| v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    });
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: FIRST.into(),
            room_id: DESK.into(),
            kind: Kind::Command.into(),
            wake_score: 0.95,
            rms: 0.08,
            uncontested_wake: true,
            capture_epoch: 7,
            parakeet_shadow_text: if paired { first } else { "" }.into(),
            ..Default::default()
        },
        32_000,
        reads.into(),
    )
    .await?;
    let first = evidence(&mut h, &mut events, FIRST).await?;
    assert!(
        h.modes.try_recv().is_err(),
        "the first turn consumed the second reading"
    );
    let before = sent(&ha).await;
    // Match the observed gaps in delivery time. The lengths and timestamps
    // of the synthetic clips only establish an in-window, same-epoch parent.
    h.clock.advance_ms(gap_ms);
    let now = u64::try_from(h.clock.now())?;
    h.capture
        .send(Ok(v1::AudioUtterance {
            utterance_id: CHILD.into(),
            follow_up_of: FIRST.into(),
            room_id: DESK.into(),
            kind: Kind::FollowUp.into(),
            capture_epoch: 7,
            rms: 0.08,
            sample_rate: 16_000,
            pcm_f32le: vec![0; 7 * 1280 * 4],
            audio_start_bound_unix_ms: now - 1200,
            captured_at_unix_ms: now - 880,
            ..Default::default()
        }))
        .await?;
    let child = tokio::select! {
        expired = wait_for_expired_followup(&mut h) => { expired?; None },
        row = event(&mut events,Event::Turn,CHILD) => {
            let turn: Value = serde_json::from_str(&row?.payload_json)?;
            assert_eq!(turn["kind"], Kind::FollowUp.as_str_name());
            assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
            if turn["admitted"] == true { h.playback().await?; }
            Some(turn)
        },
    };
    let tails = h.tail.requests.lock().await.len();
    let mut replies = Vec::new();
    while let Ok(reply) = h.spoken.try_recv() {
        replies.push(reply);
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
    let after = sent(&ha).await;
    let models = |paths: &[String]| paths.iter().filter(|s| *s == MODEL).count();
    let services = after.len() - models(&after);
    eprintln!(
        "HF88 gap={gap_ms} on={on} paired={paired} first={} admitted={} child={:?} model={}/{} tail={tails} services={} receipts={} utterances={} records_first={} denied_first={}",
        first.turn["path"],
        first.admitted,
        child.as_ref().map(|t| &t["path"]),
        models(&before),
        models(&after),
        services.saturating_sub(expected.len()),
        receipts.len().saturating_sub(expected.len()),
        replies.len(),
        first.records.len(),
        first
            .records
            .iter()
            .any(|r| r["routing"]["executed_status"] == "denied_action")
    );
    lighting(&mut h, !on, false).await?;
    assert!(h.modes.try_recv().is_err());
    drop(events);
    h.stop().await?;
    assert_eq!(receipts.len(), expected.len());
    assert_eq!(first.receipts.len(), expected.len());
    assert_eq!(after, expected);
    assert_eq!(tails, 0);
    if let Some(reason) = rejection {
        assert!(!first.admitted);
        assert_eq!(first.turn["reason"], reason);
        assert!(first.records.is_empty() && replies.is_empty());
        assert!(child.is_none());
    } else {
        assert!(first.admitted);
        assert_eq!(child.ok_or("missing general follow-up")?["admitted"], true);
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0], "La luz está apagada.");
        assert!(replies[1].starts_with("Son las "));
    }
    Ok(())
}

#[tokio::test]
async fn apology_before_cancel_is_not_a_new_turn() -> Result {
    split(
        "Nexa, prende el escritorio. Perdón.",
        "Cancela.",
        1279,
        true,
        false,
        Some(REPAIR),
    )
    .await
}

#[tokio::test]
async fn unfinished_revision_before_do_nothing_is_not_a_new_turn() -> Result {
    split(
        "Nexa, prende el escritorio. Digo...",
        "No hagas nada.",
        1681,
        true,
        false,
        Some(REPAIR),
    )
    .await
}

#[tokio::test]
async fn agreement_cannot_complete_a_paused_off_request() -> Result {
    split(
        "Nexa… apagá la luz, perdón…",
        "Dejala así.",
        1279,
        false,
        true,
        Some(REPAIR),
    )
    .await
}

#[tokio::test]
async fn unpunctuated_correction_still_has_no_replacement() -> Result {
    split(
        "Nexa encendé la luz digo",
        "No la prendas.",
        1681,
        true,
        false,
        Some("unresolved_room"),
    )
    .await
}

#[tokio::test]
async fn the_same_in_window_link_can_still_answer_a_second_question() -> Result {
    split(
        "Nexa, ¿cómo está la luz?",
        "¿Qué hora es?",
        1279,
        true,
        false,
        None,
    )
    .await
}

#[tokio::test]
async fn without_the_partial_correction_the_same_desk_plan_is_confirmed() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 60, true).await?;
    private_review::private_mode(&mut h, true).await?;
    script(&ha, "turn_on").await;
    let mut events = room_events(&mut h).await?;
    let result = command(&mut h, &mut events, FIRST, "Nexa, prende el escritorio.").await?;
    assert!(result.admitted);
    assert_eq!(result.receipts.len(), 1);
    assert_eq!(result.receipts[0].status, "confirmed");
    assert_eq!(result.receipts[0].entity_id, ROOM);
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luces encendidas y Cosmos activado en el escritorio."
    );
    lighting(&mut h, true, true).await?;
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on", "switch/turn_on"]);
    Ok(())
}

#[tokio::test]
async fn ordinary_speech_can_still_end_with_an_apology() -> Result {
    for text in [
        "Nexa, ¿qué significa «prendé el escritorio. Perdón.»?",
        "Nexa, explicame la palabra perdón.",
    ] {
        let (mut h, ha) = setup_fixture(Mode::Healthy, false, 60, true).await?;
        private_review::private_mode(&mut h, true).await?;
        let reply = "Es una forma de disculparse.";
        model_response(
            &ha,
            json!({"action":null, "confidence":0.0,"reply":reply}).to_string(),
        )
        .await;
        let mut events = room_events(&mut h).await?;
        let result = command(&mut h, &mut events, FIRST, text).await?;
        assert!(result.admitted);
        assert_eq!(result.turn["path"], "PATH_TYPE_SLOW_LLM");
        assert!(result.receipts.is_empty());
        assert_eq!(receive(&mut h.spoken).await?, reply);
        h.stop().await?;
        assert_eq!(sent(&ha).await, [MODEL]);
    }
    Ok(())
}
