//! FT452. Separate the shared acoustic election from Brain's wire identity.
//! In particular, injecting two clear simultaneous Commands bypasses audiod.
//! capture_clip uses text fixtures. The age test instead preserves both
//! capture timestamps on the wire and scripts recognition of a zeroed clip.
//! The overlap and retained-prefix controls live in arbiter/tests/arrival.rs.
use super::*;
use v1::CommandTailState as Tail;

const DESK: usize = 2;
const HALL: usize = 1;
const OFF: &str = "Nexa, apagá la luz";
// Use canonical UUIDs as required by audiod's command-tail lookup.
const FIRST: &str = "00000000-0000-4000-8000-000000000001";
const FRESH: &str = "00000000-0000-4000-8000-000000000002";

fn command(room: usize, id: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: ROOMS[room].0.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        capture_epoch: 7,
        uncontested_wake: true,
        ..Default::default()
    }
}

async fn hall_attempt(lab: &mut Lab, id: &str, on: bool) -> Result {
    let text = if on { "Nexa, prendé la luz" } else { OFF };
    let step = lab.run(text, &command(HALL, id), on).await?;
    if id == FIRST {
        assert_eq!(step.decision, "duplicate_captures");
        assert_eq!(step.reads, 0);
        assert!(!step.tail && !step.activity());
    } else {
        assert_eq!(step.reads, 1);
        assert!(step.switch(HALL, on) && step.completed);
    }
    Ok(())
}

#[tokio::test]
async fn while_waiting_for_quiet_only_a_new_id_can_run_in_another_room() -> Result {
    for (id, desk_tail) in [
        (FIRST, Tail::Quiet),
        (FIRST, Tail::Continued),
        (FRESH, Tail::Quiet),
        (FRESH, Tail::Continued),
    ] {
        let mut lab = Lab::open([true; 4]).await?;
        let mut watch = room_events(&mut lab.h).await?;
        let desk = command(DESK, FIRST);
        let held = lab.h.tail.hold(&desk.utterance_id).await;
        let stamp = lab.h.clock.now();
        lab.h.capture_clip(OFF, desk.clone()).await?;
        // Save the first command's preflight observations before Lab::run
        // consumes the next delivery's reads and tail. No wall-clock sleeps.
        let request = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(request) = lab.h.tail.requests.lock().await.pop() {
                    break request;
                }
                tokio::task::yield_now().await;
            }
        })
        .await?;
        // The tail request is a barrier after STT. Do not discard any
        // unexpected mode or let Hall inherit a second Desk read.
        let reads = lab.h.modes.len();
        assert_eq!(reads, 1);
        assert_eq!(lab.h.modes.try_recv()?, SttMode::Command);
        assert!(lab.h.tail.requests.lock().await.is_empty());
        assert!(sent(&lab.ha).await.is_empty());
        assert_eq!(lab.h.clock.now(), stamp);
        hall_attempt(&mut lab, id, false).await?;
        let before = lab.state();
        assert_eq!(before, [true, id == FIRST, true, true]);
        held.send(Ok(v1::CommandTailResult {
            state: desk_tail.into(),
        }))
        .map_err(|_| "desk abandoned the pending tail")?;
        let completed = lab.observe(&desk, false, before).await?;
        assert!(!completed.tail && completed.reads == 0);
        let step = Step {
            reads,
            tail: request.utterance_id == desk.utterance_id
                && request.room_id == desk.room_id
                && request.capture_epoch == desk.capture_epoch,
            ..completed
        };
        let msg = event(&mut watch, Event::Turn, &desk.utterance_id).await?;
        assert_eq!(msg.room_id, desk.room_id);
        assert_eq!(msg.emitted_at_unix_ms, u64::try_from(stamp)?);
        if desk_tail == Tail::Quiet {
            assert!(step.switch(DESK, false) && step.completed);
        } else {
            // Even if Hall got Quiet, it cannot clear Desk's own tail.
            let turn: Value = serde_json::from_str(&msg.payload_json)?;
            assert!(turn["reason"] == "speech_continued");
            assert_eq!(step.decision, "voice_rejected");
            assert!(step.reads > 0 && step.tail && !step.activity());
            // A rejected capture is still consumed. Try to change Hall's
            // current lamp state, even when Hall previously got a new ID.
            hall_attempt(&mut lab, FIRST, !before[HALL]).await?;
        }
        assert_eq!(lab.h.clock.now(), stamp);
        drop(watch);
        lab.close().await?;
    }
    Ok(())
}

#[tokio::test]
async fn after_confirmation_wire_identity_is_independent_of_text_and_capture_stamp() -> Result {
    // Both captures are fresh. Age the ID reservation (Tokio time) as
    // well as the timestamp of the next capture (house clock).
    for (id, gap_ms, on) in [
        (FIRST, 0, false),
        (FRESH, 0, false),
        (FIRST, 4_000, false),
        (FRESH, 4_000, false),
        (FIRST, 4_000, true),
        (FRESH, 4_000, true),
        (FRESH, 15_001, false),
    ] {
        let mut lab = Lab::open([true, !on, true, true]).await?;
        let stamp = lab.h.clock.now();
        let desk = lab.run(OFF, &command(DESK, FIRST), false).await?;
        assert_eq!(desk.reads, 1);
        assert!(desk.switch(DESK, false) && desk.completed);
        if gap_ms > 0 {
            tokio::time::pause();
            lab.h.clock.advance_ms(gap_ms);
            tokio::time::advance(Duration::from_millis(gap_ms as u64)).await;
            tokio::time::resume();
        }
        hall_attempt(&mut lab, id, on).await?;
        assert_eq!(lab.h.clock.now(), stamp + gap_ms);
        let hall = if id == FIRST { !on } else { on };
        assert_eq!(lab.state(), [true, hall, false, true]);
        lab.close().await?;
    }
    Ok(())
}

#[tokio::test]
async fn fresh_uuid_and_quiet_cannot_refresh_an_old_primary() -> Result {
    // Inject Quiet in a fresh house to isolate Brain's check from audiod.
    // Age starts at wake. Model 16 frames through the trigger and 14 more
    // to the endpoint. Only the last row is >15 s past that endpoint.
    for age_ms in [9_999, 10_000, 15_001, 15_001 + 14 * 80] {
        let mut lab = Lab::open([true; 4]).await?;
        let mut watch = room_events(&mut lab.h).await?;
        let mut u = command(DESK, FRESH);
        lab.h.clock.advance(3);
        u.captured_at_unix_ms = u64::try_from(lab.h.clock.now())?;
        u.audio_start_bound_unix_ms = u.captured_at_unix_ms - 16 * 80;
        u.rms = 0.3;
        let read = v1::TranscribeResponse {
            text: OFF.into(),
            model_id: "whisper-v3-turbo".into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        };
        let before = lab.state();
        lab.h.tail.answer(FRESH, Tail::Quiet).await;
        lab.h.clock.advance_ms(age_ms);
        lab.h
            .capture_scripted_at(u.clone(), 30 * 1280, vec![read])
            .await?;
        let step = lab.observe(&u, false, before).await?;
        let msg = event(&mut watch, Event::Turn, FRESH).await?;
        assert_eq!(msg.room_id, u.room_id);
        assert_eq!(
            msg.emitted_at_unix_ms,
            u.captured_at_unix_ms + age_ms as u64
        );
        assert_eq!(u64::try_from(lab.h.clock.now())?, msg.emitted_at_unix_ms);
        assert_eq!(step.reads, 1);
        assert!(step.tail);
        if age_ms == 9_999 {
            assert!(step.switch(DESK, false) && step.completed);
        } else {
            let turn: Value = serde_json::from_str(&msg.payload_json)?;
            assert_eq!(turn["reason"], "speech_tail_expired");
            assert_eq!(step.decision, "voice_rejected");
            assert!(!step.activity());
        }
        drop(watch);
        lab.close().await?;
    }
    Ok(())
}
