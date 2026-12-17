//! LC1. Compare new wakes with native continuations while another lamp or
//! another room's one-shot permission is salient. Only the source changes
//! the local target. The recognizer double always supplies the same OFF.
use super::*;

const OFF: &str = "Nexa, apagá la luz";
const ON: &str = "Nexa, prendé la luz";
const STATUS: &str = "Nexa, ¿cómo está la luz del escritorio?";
const KITCHEN: usize = 0;
const HALL: usize = 1;
const DESK: usize = 2;
const LIVING: usize = 3;

fn wake(room: usize, id: &str) -> v1::AudioUtterance {
    // Leave the parent empty. capture_clip supplies the actual previous
    // acoustic wake in this room, even if its playback did not complete.
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: ROOMS[room].0.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    }
}

async fn local(lab: &mut Lab, room: usize, id: &str, on: bool) -> Result {
    let u = wake(room, id);
    let step = lab.run(if on { ON } else { OFF }, &u, on).await?;
    // switch checks the exact POST and one confirmed leaf, the delta of
    // all four lamps, the tail request, fast path and spoken destination.
    assert!(
        step.switch(room, on) && step.completed && !step.permit,
        "{id}: {}",
        json!(step)
    );
    Ok(())
}

async fn denied(lab: &mut Lab, u: &v1::AudioUtterance, reason: &str) -> Result {
    let mut watch = room_events(&mut lab.h).await?;
    let step = lab.run(OFF, u, false).await?;
    assert_eq!(step.decision, "voice_rejected", "{}", json!(step));
    assert!(step.reads > 0 && !step.activity() && !step.permit);
    let row = event(&mut watch, Event::Turn, &u.utterance_id).await?;
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["reason"], reason, "{turn}");
    assert_eq!(step.tail, reason == "speech_continued");
    if u.kind() == Kind::FollowUp {
        assert_eq!(turn["wake_gate"], "unverified_followup");
    }
    assert!(lab.h.spoken.try_recv().is_err());
    Ok(())
}

// Step::reply is specific to a switch. For reads and room prompts verify
// actual speech, the rendering zone and non-action separately.
async fn answer(lab: &mut Lab, u: v1::AudioUtterance, text: &str, reply: &str) -> Result {
    let before = lab.state();
    let id = u.utterance_id.clone();
    let source = u.room_id.clone();
    let tie = u.ambiguous_source;
    lab.h.capture_clip(text, u).await?;
    let verdict = tokio::time::timeout(Duration::from_secs(6), lab.decision()).await??;
    assert_eq!(verdict, "voice_admitted");
    let msg = event(&mut lab.events, Event::Turn, &id).await?;
    assert_eq!(msg.room_id, source);
    let turn: Value = serde_json::from_str(&msg.payload_json)?;
    assert_eq!(turn["admitted"], true);
    assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
    assert_eq!(
        turn["reason"],
        if tie {
            "ask_explicit_room"
        } else {
            "local_home_state_query"
        }
    );
    assert_eq!(receive(&mut lab.h.spoken).await?, reply);
    let frames = lab.h.playback().await?;
    assert!(frames.iter().any(|f| !f.is_final));
    assert!(frames.iter().all(|f| f.zone_id == format!("zone_{source}")));
    for status in ["started", "completed"] {
        let msg = event(&mut lab.events, Event::Tts, &id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&msg.payload_json)?["status"],
            status
        );
    }
    let tails = std::mem::take(&mut *lab.h.tail.requests.lock().await);
    assert_eq!(tails.len(), usize::from(tie));
    assert!(
        tails
            .iter()
            .all(|t| t.utterance_id == id && t.room_id == source)
    );
    let mut reads = 0;
    while let Ok(mode) = lab.h.modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    assert!(reads > 0 && lab.h.queries.try_recv().is_err());
    assert_eq!(lab.state(), before);
    assert_eq!(sent(&lab.ha).await.len(), lab.posts);
    // Leave the receipt cursor intact. Each test also observes a subsequent
    // step, which must account for all receipts since the previous switch.
    Ok(())
}

async fn remote_on() -> Result<Lab> {
    let mut lab = Lab::open([true, true, false, true]).await?;
    let step = lab
        .run(
            "Nexa, prendé la luz del escritorio",
            &wake(LIVING, "remote"),
            true,
        )
        .await?;
    assert!(step.admitted && step.fast && step.tail && step.completed && !step.permit);
    let target = [code(ROOMS[DESK].1, "turn_on")];
    assert_eq!(step.posts, target);
    assert_eq!(step.receipts, target);
    assert_eq!(step.effects, target);
    assert_eq!(lab.state(), [true; 4]);
    lab.h.clock.advance(3);
    Ok(lab)
}

#[tokio::test]
async fn fresh_wake_does_not_reuse_the_previously_named_lamp() -> Result {
    let mut lab = remote_on().await?;
    local(&mut lab, LIVING, "local", false).await?;
    lab.close().await
}

#[tokio::test]
async fn previous_target_cannot_settle_a_conflict_between_readers() -> Result {
    let mut lab = remote_on().await?;
    let mut disputed = wake(LIVING, "disputed");
    disputed.parakeet_shadow_text = "Nexa, apagá la luz del escritorio".into();
    denied(&mut lab, &disputed, "conflicting_action_evidence").await?;
    lab.close().await
}

#[tokio::test]
async fn remote_target_and_agreeing_readers_cannot_break_an_acoustic_tie() -> Result {
    let mut lab = remote_on().await?;
    let mut tied = wake(LIVING, "tie");
    tied.ambiguous_source = true;
    tied.uncontested_wake = false;
    tied.parakeet_shadow_text = OFF.into();
    answer(
        &mut lab,
        tied,
        OFF,
        "Repetí mi nombre y el pedido con la habitación.",
    )
    .await?;
    lab.h.clock.advance(3);
    let mut child = followup(&lab.h, LIVING, "after-prompt");
    child.follow_up_of = "tie".into();
    let rejected = lab.run(OFF, &child, false).await?;
    assert_eq!(rejected.decision, "expired_followups");
    assert!(rejected.reads == 0 && !rejected.tail && !rejected.activity());
    lab.close().await
}

async fn queried() -> Result<Lab> {
    // Opposite states distinguish a genuine remote answer from a local one.
    let mut lab = Lab::open([true, true, false, true]).await?;
    answer(
        &mut lab,
        wake(KITCHEN, "prime"),
        STATUS,
        "La luz está apagada.",
    )
    .await?;
    lab.h.clock.advance(3);
    Ok(lab)
}

#[tokio::test]
async fn remote_status_does_not_retarget_a_new_local_command() -> Result {
    let mut lab = queried().await?;
    local(&mut lab, KITCHEN, "fresh", false).await?;
    lab.close().await
}

#[tokio::test]
async fn remote_status_cannot_authorize_the_same_words_as_a_continuation() -> Result {
    let mut lab = queried().await?;
    let child = followup(&lab.h, KITCHEN, "native");
    denied(&mut lab, &child, "unverified_wake").await?;
    lab.close().await
}

async fn interrupted() -> Result<Lab> {
    let mut lab = Lab::open([true, true, false, false]).await?;
    *lab.h.next_stop.lock().await = Some(support::PlaybackStop::BargeIn);
    let done = lab.run(ON, &wake(DESK, "prime"), true).await?;
    assert!(done.switch(DESK, true) && !done.completed && !done.permit);
    lab.h.clock.advance(3);
    local(&mut lab, LIVING, "intervening", true).await?;
    lab.h.clock.advance(3);
    Ok(lab)
}

#[tokio::test]
async fn cancelled_reply_and_an_intervening_other_room_do_not_block_a_fresh_wake() -> Result {
    let mut lab = interrupted().await?;
    local(&mut lab, DESK, "fresh", false).await?;
    lab.close().await
}

#[tokio::test]
async fn completion_in_another_room_cannot_repair_a_cancelled_reply() -> Result {
    let mut lab = interrupted().await?;
    let child = followup(&lab.h, DESK, "native");
    denied(&mut lab, &child, "unverified_wake").await?;
    lab.close().await
}

#[tokio::test]
async fn a_vetoed_tail_in_one_room_cannot_move_or_suppress_a_fresh_request() -> Result {
    let mut lab = Lab::open([true; 4]).await?;
    lab.h
        .tail
        .answer("continued", v1::CommandTailState::Continued)
        .await;
    denied(&mut lab, &wake(KITCHEN, "continued"), "speech_continued").await?;
    lab.h.clock.advance(3);
    local(&mut lab, HALL, "fresh", false).await?;
    lab.close().await
}

async fn two_windows() -> Result<Lab> {
    let mut lab = Lab::open([false, false, true, true]).await?;
    local(&mut lab, KITCHEN, "prime", true).await?;
    lab.h.clock.advance(3);
    local(&mut lab, HALL, "second", true).await?;
    lab.h.clock.advance(3);
    assert_eq!(lab.state(), [true; 4]);
    Ok(lab)
}

#[tokio::test]
async fn a_new_wake_preserves_the_live_permit_in_another_room() -> Result {
    let mut lab = two_windows().await?;
    local(&mut lab, KITCHEN, "fresh", false).await?;
    lab.h.clock.advance(3);
    let mut child = followup(&lab.h, HALL, "hall-off");
    child.follow_up_of = "second".into();
    let step = lab.run(OFF, &child, false).await?;
    assert!(step.hit(HALL, false), "{}", json!(step));
    lab.close().await
}

#[tokio::test]
async fn a_retraction_leaves_only_the_next_room_to_execute_its_own_wake() -> Result {
    let mut lab = two_windows().await?;
    let child = followup(&lab.h, KITCHEN, "withdrawn");
    let step = lab
        .run("Nexa, apagá la luz, mejor no", &child, false)
        .await?;
    assert_eq!(step.decision, "voice_rejected", "{}", json!(step));
    assert!(step.reads > 0 && !step.tail && !step.permit && !step.activity());
    assert!(lab.h.spoken.try_recv().is_err());
    lab.h.clock.advance(3);
    local(&mut lab, HALL, "fresh", false).await?;
    lab.close().await
}

#[tokio::test]
async fn a_crossed_parent_does_not_spend_either_live_permit() -> Result {
    let mut lab = two_windows().await?;
    // Same epoch and both windows still live. Only the parent is wrong.
    let crossed = followup(&lab.h, HALL, "crossed");
    let ignored = lab.run(OFF, &crossed, false).await?;
    assert_eq!(ignored.decision, "expired_followups");
    assert!(ignored.reads == 0 && !ignored.tail && !ignored.activity());
    // Keep the clock fixed while checking the original six-second window.
    let valid = followup(&lab.h, KITCHEN, "kitchen-off");
    let first = lab.run(OFF, &valid, false).await?;
    assert!(first.hit(KITCHEN, false), "{}", json!(first));
    lab.h.clock.advance(3);
    let mut second = followup(&lab.h, HALL, "hall-off");
    second.follow_up_of = "second".into();
    let last = lab.run(OFF, &second, false).await?;
    assert!(last.hit(HALL, false), "{}", json!(last));
    lab.close().await
}
