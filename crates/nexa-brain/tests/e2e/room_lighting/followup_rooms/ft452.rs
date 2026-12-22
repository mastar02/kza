//! FT452. Separate the shared acoustic election from Brain's wire identity.
//! In particular, injecting two clear simultaneous Commands bypasses audiod.
//! capture_clip uses text fixtures. The clock tests instead preserve both
//! timestamps and script recognition of a zeroed clip. These test the
//! Brain boundary, not whether audiod would still return Quiet.
//! The overlap and retained-prefix controls live in arbiter/tests/arrival.rs.
use super::*;
use tokio::time::Instant;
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

fn confirmed(step: &Step, room: usize, on: bool) {
    assert_eq!(step.decision, "voice_admitted");
    assert_eq!(step.reads, 1);
    assert!(step.tail && step.switch(room, on) && step.completed);
}

fn unchanged(lab: &Lab, step: &Step, before: [bool; 4]) {
    assert!(!step.admitted && !step.activity() && step.effects.is_empty());
    assert!(!step.reply && !step.completed);
    assert_eq!(lab.state(), before);
}

fn duplicate(lab: &Lab, step: &Step, before: [bool; 4]) {
    assert_eq!(step.decision, "duplicate_captures");
    assert_eq!(step.reads, 0);
    assert!(!step.tail);
    unchanged(lab, step, before);
}

async fn hall_attempt(lab: &mut Lab, id: &str, on: bool, replay: bool) -> Result {
    let before = lab.state();
    let text = if on { "Nexa, prendé la luz" } else { OFF };
    let step = lab.run(text, &command(HALL, id), on).await?;
    if replay {
        duplicate(lab, &step, before);
    } else {
        confirmed(&step, HALL, on);
    }
    Ok(())
}

// The mock records the request after STT and before replying. Leave it
// available to observe unless a second room is about to consume its own.
async fn waiting(lab: &Lab, u: &v1::AudioUtterance) -> Result {
    tokio::time::timeout(Duration::from_secs(2), async {
        while lab.h.tail.requests.lock().await.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    assert_eq!(
        lab.h.tail.requests.lock().await.as_slice(),
        [v1::WaitForCommandTailRequest {
            utterance_id: u.utterance_id.clone(),
            room_id: u.room_id.clone(),
            capture_epoch: u.capture_epoch,
        }]
    );
    assert_eq!(lab.h.modes.len(), 1);
    assert!(sent(&lab.ha).await.is_empty());
    Ok(())
}

fn turn(msg: &v1::LiveRuntimeEvent, admitted: bool) -> Result<Value> {
    let value: Value = serde_json::from_str(&msg.payload_json)?;
    assert!(value["admitted"] == admitted);
    assert!(value["kind"] == Kind::Command.as_str_name());
    assert!(value["path"] == "PATH_TYPE_FAST_DOMOTICS");
    // An ordinary admitted Command can have a preview. Vetoes never do.
    if !admitted {
        for field in ["transcript", "normalized"] {
            assert!(matches!(value.get(field), Some(Value::Null)));
        }
    }
    Ok(value)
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
        waiting(&lab, &desk).await?;
        let tail = lab.h.tail.requests.lock().await.pop().is_some();
        // The tail request is a barrier after STT. Do not discard any
        // unexpected mode or let Hall inherit a second Desk read.
        let reads = lab.h.modes.len();
        assert_eq!(lab.h.modes.try_recv()?, SttMode::Command);
        assert!(lab.h.tail.requests.lock().await.is_empty());
        assert_eq!(lab.h.clock.now(), stamp);
        hall_attempt(&mut lab, id, false, id == FIRST).await?;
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
            tail,
            ..completed
        };
        let msg = event(&mut watch, Event::Turn, &desk.utterance_id).await?;
        assert_eq!(msg.room_id, desk.room_id);
        assert_eq!(msg.emitted_at_unix_ms, u64::try_from(stamp)?);
        let turn = turn(&msg, desk_tail == Tail::Quiet)?;
        if desk_tail == Tail::Quiet {
            confirmed(&step, DESK, false);
        } else {
            // Even if Hall got Quiet, it cannot clear Desk's own tail.
            assert!(turn["reason"] == "speech_continued");
            assert_eq!(step.decision, "voice_rejected");
            assert_eq!(step.reads, 1);
            assert!(step.tail);
            unchanged(&lab, &step, before);
            // A rejected capture is still consumed. Try to change Hall's
            // current lamp state, even when Hall previously got a new ID.
            hall_attempt(&mut lab, FIRST, !before[HALL], true).await?;
            assert_eq!(lab.state(), before);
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
        (FIRST, 15_001, false),
        (FRESH, 15_001, false),
    ] {
        let mut lab = Lab::open([true, !on, true, true]).await?;
        let stamp = lab.h.clock.now();
        let desk = lab.run(OFF, &command(DESK, FIRST), false).await?;
        confirmed(&desk, DESK, false);
        if gap_ms > 0 {
            tokio::time::pause();
            lab.h.clock.advance_ms(gap_ms);
            tokio::time::advance(Duration::from_millis(gap_ms.try_into()?)).await;
            tokio::time::resume();
        }
        hall_attempt(&mut lab, id, on, id == FIRST).await?;
        assert_eq!(lab.h.clock.now(), stamp + gap_ms);
        let hall = if id == FIRST { !on } else { on };
        assert_eq!(lab.state(), [true, hall, false, true]);
        lab.close().await?;
    }
    Ok(())
}

fn read() -> v1::TranscribeResponse {
    v1::TranscribeResponse {
        text: OFF.into(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    }
}

// 16 frames through the trigger, 14 more until the endpoint. Stamps
// are independent of the age of the UUID reservation on Tokio's clock.
fn wire(room: usize, id: &str, wake: u64) -> v1::AudioUtterance {
    v1::AudioUtterance {
        captured_at_unix_ms: wake,
        audio_start_bound_unix_ms: wake.saturating_sub(16 * 80),
        sample_rate: 16_000,
        pcm_f32le: vec![0; 30 * 1280 * 4],
        rms: 0.3,
        ..command(room, id)
    }
}

fn recent(lab: &Lab, room: usize, id: &str) -> Result<v1::AudioUtterance> {
    Ok(wire(room, id, u64::try_from(lab.h.clock.now() - 14 * 80)?))
}

#[tokio::test]
async fn fresh_uuid_and_quiet_cannot_refresh_an_old_primary() -> Result {
    // Characterize the current post-STT veto below the separate 75 s
    // ingress limit. In the last pair the capture arrives live and the
    // house clock moves by just 1 ms after the actual tail request.
    for (age, wait) in [
        (9_999, 0),
        (10_000, 0),
        (15_001, 0),
        (15_001 + 14 * 80, 0),
        (74_999, 0),
        (9_998, 1),
        (9_999, 1),
    ] {
        let mut lab = Lab::open([true; 4]).await?;
        let mut watch = room_events(&mut lab.h).await?;
        let wake = u64::try_from(lab.h.clock.now())?;
        let u = wire(DESK, FRESH, wake);
        let before = lab.state();
        let held = lab.h.tail.hold(FRESH).await;
        lab.h.clock.advance_ms(age);
        lab.h
            .capture_synthetic_wire(u.clone(), vec![read(), read()])
            .await?;
        waiting(&lab, &u).await?;
        assert_eq!(lab.h.clock.now(), i64::try_from(wake)? + age);
        lab.h.clock.advance_ms(wait);
        held.send(Ok(v1::CommandTailResult {
            state: Tail::Quiet.into(),
        }))
        .map_err(|_| "desk abandoned the pending tail")?;
        let step = lab.observe(&u, false, before).await?;
        let msg = event(&mut watch, Event::Turn, FRESH).await?;
        assert_eq!(msg.room_id, u.room_id);
        assert_eq!(msg.emitted_at_unix_ms, wake + u64::try_from(age + wait)?);
        assert_eq!(u64::try_from(lab.h.clock.now())?, msg.emitted_at_unix_ms);
        assert_eq!(step.reads, 1);
        assert!(step.tail);
        let admitted = age + wait < 10_000;
        let turn = turn(&msg, admitted)?;
        if admitted {
            confirmed(&step, DESK, false);
        } else {
            assert!(turn["reason"] == "speech_tail_expired");
            assert_eq!(step.decision, "voice_rejected");
            unchanged(&lab, &step, before);
            // A fresh capture stamp in another room cannot reuse this ID.
            // A different ID with the same fresh stamps can use the second read.
            for id in [FRESH, FIRST] {
                let hall = recent(&lab, HALL, id)?;
                lab.h.capture.send(Ok(hall.clone())).await?;
                let retry = lab.observe(&hall, false, before).await?;
                if id == FRESH {
                    duplicate(&lab, &retry, before);
                } else {
                    confirmed(&retry, HALL, false);
                }
            }
        }
        drop(watch);
        lab.close().await?;
    }
    Ok(())
}

async fn counted(lab: &mut Lab, field: &str) -> Result {
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let health = lab.h.client.get_health(v1::Empty {}).await?.into_inner();
            if health.detail.split("; ").any(|item| item == field) {
                return Ok::<_, tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    Ok(())
}

#[tokio::test]
async fn invalid_wake_is_skipped_before_recognition_and_uuid_reservation() -> Result {
    for stamp in [None, Some(1), Some(-75_000)] {
        let mut lab = Lab::open([true; 4]).await?;
        let before = lab.state();
        let wake = match stamp {
            None => 0,
            Some(offset) => u64::try_from(lab.h.clock.now() + offset)?,
        };
        let invalid = wire(DESK, FIRST, wake);
        lab.h.capture_synthetic_wire(invalid, vec![read()]).await?;
        counted(&mut lab, "stale_captures=1").await?;
        assert!(lab.h.modes.is_empty() && lab.h.tail.requests.lock().await.is_empty());
        assert!(sent(&lab.ha).await.is_empty());
        assert_eq!(lab.state(), before);
        let valid = recent(&lab, HALL, FIRST)?;
        lab.h.capture.send(Ok(valid.clone())).await?;
        let next = lab.observe(&valid, false, before).await?;
        confirmed(&next, HALL, false);
        lab.close().await?;
    }
    Ok(())
}

// A blocking watchdog prevents virtual auto-advance during the UDS
// calls. Freeze only through admission. HA confirmation needs time to run.
async fn frozen<T>(scenario: impl Future<Output = Result<T>>) -> Result<T> {
    let (guard, stop) = std::sync::mpsc::channel::<()>();
    let watchdog = tokio::task::spawn_blocking(move || stop.recv_timeout(Duration::from_secs(8)));
    tokio::time::pause();
    let result = tokio::select! {
        outcome = scenario => outcome,
        _ = watchdog => Err("frozen UUID scenario stalled".into()),
    };
    tokio::time::resume();
    drop(guard);
    result
}

#[tokio::test]
async fn uuid_reservation_ends_at_75_seconds_without_refresh_on_duplicates() -> Result {
    let mut lab = Lab::open([true; 4]).await?;
    let desk = recent(&lab, DESK, FIRST)?;
    let start = frozen(async {
        let start = Instant::now();
        lab.h
            .capture_synthetic_wire(desk.clone(), vec![read(), read()])
            .await?;
        counted(&mut lab, "voice_admitted=1").await?;
        assert_eq!(start.elapsed(), Duration::ZERO);
        Ok(start)
    })
    .await?;
    let first = lab.observe(&desk, false, [true; 4]).await?;
    confirmed(&first, DESK, false);
    let before = lab.state();
    // All retries use the same fresh house timestamp. Only the
    // independent reservation clock crosses the expiry boundary.
    lab.h.clock.advance(76);
    let hall = recent(&lab, HALL, FIRST)?;
    // Reusing a UUID after expiry is a wire counterfactual. A second
    // admission with this ID can patch an existing history entry rather
    // than increment voice_admitted. Probe the release with a veto instead.
    let mut watch = room_events(&mut lab.h).await?;
    lab.h.tail.answer(FIRST, Tail::Continued).await;
    frozen(async {
        for (ms, count) in [
            (15_001, "duplicate_captures=1"),
            (74_999, "duplicate_captures=2"),
            (75_000, "voice_rejected=1"),
        ] {
            let offset = Duration::from_millis(ms);
            tokio::time::advance(offset - start.elapsed()).await;
            lab.h.capture.send(Ok(hall.clone())).await?;
            counted(&mut lab, count).await?;
            assert_eq!(start.elapsed(), offset);
            if ms < 75_000 {
                let outcome = lab.observe(&hall, false, before).await?;
                duplicate(&lab, &outcome, before);
            }
        }
        Ok(())
    })
    .await?;
    let last = lab.observe(&hall, false, before).await?;
    let msg = event(&mut watch, Event::Turn, FIRST).await?;
    assert_eq!(msg.room_id, hall.room_id);
    assert!(turn(&msg, false)?["reason"] == "speech_continued");
    assert_eq!(last.decision, "voice_rejected");
    assert_eq!(last.reads, 1);
    assert!(last.tail);
    unchanged(&lab, &last, before);
    drop(watch);
    lab.close().await
}
