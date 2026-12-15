use super::*;
use stubs::{Case, Check, DuringSecond, Lab};

const QUESTION: &str = "¿Cómo está la luz del living?";
const ON: &str = "La luz está encendida al 50 por ciento.";
const OFF: &str = "La luz está apagada.";
type Edit = fn(&mut Case);

#[tokio::test]
async fn unchanged_policy_rejects_the_same_unnamed_first_read() -> Check {
    let mut lab = Lab::start().await?;
    let ordinary = Case::new("baseline", QUESTION);
    lab.run(&ordinary, true, 1, None).await?;
    let candidate = Case::new("candidate", QUESTION);
    lab.run(&candidate, false, 2, Some(ON)).await?;
    // The same recording cannot answer a second time.
    lab.run(&candidate, false, 0, None).await?;
    lab.finish().await
}

#[tokio::test]
async fn exact_repetitions_use_the_spoken_room_without_opening_a_turn() -> Check {
    let mut lab = Lab::start().await?;
    for (i, (text, answer)) in [
        (QUESTION, ON),
        ("¿CÓMO ESTÁ LA LUZ DEL ESCRITORIO?", OFF),
        ("¿Cómo está la luz del hall?", OFF),
        ("¿Cómo está la luz de la cocina?", "La luz está encendida."),
    ]
    .into_iter()
    .enumerate()
    {
        let mut case = Case::new(&format!("literal-{i}"), text);
        case.u.wake_score = if i == 0 { 0.60 } else { 0.99 };
        lab.run(&case, false, 2, Some(answer)).await?;
    }
    lab.finish().await
}

#[tokio::test]
async fn a_second_decode_cannot_invent_or_retarget_an_instruction() -> Check {
    let mut lab = Lab::start().await?;
    for (i, text) in [
        "Prendé la luz del living",
        "¿Cómo está la luz del living? Apagala.",
        "¿Cómo está la luz?",
        "¿Cómo está la luz del living y del hall?",
        "¿Cómo está el aire del living?",
        "¿Cómo está la luz de la sala?",
        "Nexa, ¿cómo está la luz del living?",
        "Nesa, ¿cómo está la luz del living?",
        "Alexa, ¿cómo está la luz del living?",
        "Te pregunté cómo está la luz del living",
        "«¿Cómo está la luz del living?»",
        "No preguntes cómo está la luz del living",
        "¿Cómo está la luz del living?",
    ]
    .into_iter()
    .enumerate()
    {
        let mut case = Case::new(&format!("first-{i}"), text);
        case.second.text = format!("Nexa, {QUESTION}");
        if text == QUESTION {
            case.first.wake_replay = Some(Default::default());
        }
        lab.run(&case, false, 1, None).await?;
    }
    for (i, second) in [
        "",
        QUESTION,
        "Nexa, ¿cómo está la luz?",
        "Nexa, ¿cómo está la luz del hall?",
        "Nexa, ¿cómo está la luz del living y del hall?",
        "Nexa, ¿cómo está la luz del living? Prendela.",
        "Nexa, prendé la luz del living",
        "Nexa, ¿está apagada la luz del living?",
        "Alexa, ¿cómo está la luz del living?",
        "Nexus, ¿cómo está la luz del living?",
        "Next up, ¿cómo está la luz del living?",
        "Nexa, «¿cómo está la luz del living?»",
        "Dijo Nexa, ¿cómo está la luz del living?",
        "Nexa, no prendas la luz del living.",
    ]
    .into_iter()
    .enumerate()
    {
        let mut case = Case::new(&format!("second-{i}"), QUESTION);
        case.second.text = second.into();
        lab.run(&case, false, 2, None).await?;
    }
    lab.finish().await
}

#[tokio::test]
async fn unverified_capture_and_reservation_cannot_request_a_decode() -> Check {
    let mut lab = Lab::start().await?;
    let edits: &[Edit] = &[
        |c| c.u.kind = UtteranceKind::Ambient.into(),
        |c| c.u.kind = UtteranceKind::Command.into(),
        |c| c.u.kind = UtteranceKind::FollowUp.into(),
        |c| c.u.kind = UtteranceKind::MultiRateWake.into(),
        |c| c.u.uncontested_wake = true,
        |c| c.u.leading_speech_cut = true,
        |c| c.u.follow_up_of = "other".into(),
        |c| c.u.parakeet_shadow_text = QUESTION.into(),
        |c| c.u.wake_score = 0.599,
        |c| c.u.wake_score = f32::NAN,
        |c| c.u.rms = 0.0,
        |c| c.u.pcm_f32le.fill(0),
        |c| c.u.pcm_f32le[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
        |c| c.u.audio_start_bound_unix_ms = 0,
        |c| c.u.captured_at_unix_ms += 3_001,
        |c| c.u.captured_at_unix_ms -= 7_000,
        |c| c.lease.epoch += 1,
        |c| c.lease.id = "different".into(),
        |c| c.lease.rooms.push("cocina".into()),
        |c| c.lease.rooms[1] = "hall".into(),
        |c| c.lease.isolated_speech = false,
        |c| c.lease.cancelled.cancel(),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut case = Case::new(&format!("unverified-{i}"), QUESTION);
        edit(&mut case);
        lab.run(&case, false, 0, None).await?;
    }
    let (_ongoing, _) = lab
        .brain
        .active
        .start("living", &lab.brain.shutdown, false)
        .ok_or("mock playback unavailable")?;
    lab.run(&Case::new("busy", QUESTION), false, 0, None)
        .await?;
    lab.finish().await
}

#[tokio::test]
async fn both_live_reads_need_fresh_evidence_in_the_same_epoch() -> Check {
    let mut lab = Lab::start().await?;
    let edits: &[Edit] = &[
        |c| c.first.no_speech_prob = 0.031,
        |c| c.first.avg_logprob = -0.46,
        |c| c.first.compression_ratio = f32::NAN,
        |c| c.second.no_speech_prob = 0.031,
        |c| c.second.avg_logprob = -0.46,
        |c| c.second.compression_ratio = 2.1,
        |c| c.second.wake_replay = Some(Default::default()),
        |c| c.during = DuringSecond::Revoked,
        |c| c.during = DuringSecond::Disconnect,
        |c| c.during = DuringSecond::MoveWall(-1),
        |c| c.during = DuringSecond::MoveWall(7_000),
        |c| c.during = DuringSecond::MoveMonotonic(999),
        |c| c.during = DuringSecond::MoveMonotonic(8_000),
        |c| c.during = DuringSecond::Failed,
        |c| c.during = DuringSecond::Stalled,
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut case = Case::new(&format!("changed-{i}"), QUESTION);
        edit(&mut case);
        lab.run(&case, false, if i < 3 { 1 } else { 2 }, None)
            .await?;
    }
    // The timeout consumes its recording and releases the lane for a new one.
    lab.run(&Case::new("fresh", QUESTION), false, 2, Some(ON))
        .await?;
    lab.finish().await
}
