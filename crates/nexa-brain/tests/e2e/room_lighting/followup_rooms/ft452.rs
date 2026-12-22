//! FT452. Separate the shared acoustic election from Brain's wire identity.
//! In particular, injecting two clear simultaneous Commands bypasses audiod.
//! capture_clip uses a text fixture in place of microphone samples.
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

async fn hall_attempt(lab: &mut Lab, id: &str) -> Result {
    let step = lab.run(OFF, &command(HALL, id), false).await?;
    if id == FIRST {
        assert_eq!(step.decision, "duplicate_captures");
        assert_eq!(step.reads, 0);
        assert!(!step.tail && !step.activity());
    } else {
        assert!(step.switch(HALL, false) && step.completed);
    }
    Ok(())
}

#[tokio::test]
async fn while_waiting_for_quiet_only_a_new_id_can_run_in_another_room() -> Result {
    for (id, desk_tail) in [
        (FIRST, Tail::Quiet),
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
        let mut reads = 0;
        while let Ok(mode) = lab.h.modes.try_recv() {
            reads += usize::from(mode == SttMode::Command);
        }
        assert!(sent(&lab.ha).await.is_empty());
        assert_eq!(lab.h.clock.now(), stamp);
        hall_attempt(&mut lab, id).await?;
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
        if desk_tail == Tail::Quiet {
            assert!(step.switch(DESK, false) && step.completed);
        } else {
            // Hall's earlier Quiet cannot clear the desk's own tail.
            let msg = event(&mut watch, Event::Turn, &desk.utterance_id).await?;
            let turn: Value = serde_json::from_str(&msg.payload_json)?;
            assert!(turn["reason"] == "speech_continued");
            assert_eq!(step.decision, "voice_rejected");
            assert!(step.reads > 0 && step.tail && !step.activity());
        }
        drop(watch);
        lab.close().await?;
    }
    Ok(())
}

#[tokio::test]
async fn after_confirmation_wire_identity_is_independent_of_text_and_capture_stamp() -> Result {
    // capture_clip derives both timestamps from the fixed clock. The last
    // row is a separate command well outside the acoustic overlap window.
    for (id, gap_ms) in [(FIRST, 0), (FRESH, 0), (FRESH, 4_000)] {
        let mut lab = Lab::open([true; 4]).await?;
        let stamp = lab.h.clock.now();
        let desk = lab.run(OFF, &command(DESK, FIRST), false).await?;
        assert!(desk.switch(DESK, false) && desk.completed);
        lab.h.clock.advance_ms(gap_ms);
        assert_eq!(lab.h.clock.now(), stamp + gap_ms);
        hall_attempt(&mut lab, id).await?;
        assert_eq!(lab.state(), [true, id == FIRST, false, true]);
        lab.close().await?;
    }
    Ok(())
}
