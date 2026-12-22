//! FT507. An acoustic parent can outlive a failed wake check. Zero PCM and
//! scripted STT isolate Brain. Crossed links are synthetic guard probes.
use super::*;

#[path = "ft507/af509.rs"]
mod af509;
#[path = "ft507/af513.rs"]
mod af513;

const DESK: usize = 2;
const FIRST: &str = "denied";
const NEXT: &str = "independent";
const BARE: &str = "Apagá la luz";
const OFF: &str = "Nexa, apagá la luz";

fn read(text: &str) -> v1::TranscribeResponse {
    v1::TranscribeResponse {
        text: text.into(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    }
}

fn packet(h: &Harness, id: &str, kind: Kind, parent: &str) -> v1::AudioUtterance {
    h.clock.advance(3);
    let end = h.clock.now() as u64;
    let wake = kind == Kind::Command;
    // Commands retain the tail. A native continuation ends eight frames
    // before delivery. Both captures begin after the previous delivery.
    let frames = if wake { 30 } else { 22 };
    let start = end - 30 * 80;
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: ROOMS[DESK].0.into(),
        capture_epoch: 7,
        kind: kind.into(),
        follow_up_of: parent.into(),
        wake_score: if wake { 0.55 } else { 0.0 },
        uncontested_wake: wake,
        rms: 0.08,
        sample_rate: 16_000,
        pcm_f32le: vec![0; frames * 1280 * 4],
        audio_start_bound_unix_ms: start,
        captured_at_unix_ms: start + if wake { 16 } else { 5 } * 80,
        ..Default::default()
    }
}

fn silent(lab: &Lab, step: &Step, decision: &str, reads: usize) {
    assert_eq!(step.decision, decision);
    assert_eq!(step.reads, reads);
    assert!(!step.tail && !step.admitted && !step.permit);
    assert!(!step.activity() && step.effects.is_empty());
    assert!(lab.h.spoken.is_empty() && lab.h.played.is_empty());
    assert!(lab.h.queries.is_empty() && lab.h.observations.is_empty());
}

async fn missing_name(watch: &mut tonic::Streaming<v1::LiveRuntimeEvent>, id: &str) -> Result {
    let wake = event(watch, Event::Wake, id).await?;
    let msg = event(watch, Event::Turn, id).await?;
    assert_eq!(wake.room_id, ROOMS[DESK].0);
    assert_eq!(msg.room_id, wake.room_id);
    let turn: Value = serde_json::from_str(&msg.payload_json)?;
    assert_eq!(turn["kind"], Kind::Command.as_str_name());
    assert_eq!(turn["admitted"], false);
    assert_eq!(turn["reason"], "unverified_wake");
    assert_eq!(turn["wake_gate"], "missing_initial_name");
    assert!(turn.get("transcript").is_some_and(Value::is_null));
    assert!(turn.get("normalized").is_some_and(Value::is_null));
    Ok(())
}

async fn rejected(first_child_read: &str) -> Result<Lab> {
    let mut lab = Lab::open([true; 4]).await?;
    // Keep the protected gate with review paused throughout all captures.
    private_review::private_mode(&mut lab.h, false).await?;
    let mut watch = room_events(&mut lab.h).await?;
    let first = packet(&lab.h, FIRST, Kind::Command, "");
    let script = vec![read(BARE), read(first_child_read), read("Prendé la luz")];
    lab.h.capture_synthetic_wire(first.clone(), script).await?;
    let step = lab.observe(&first, false, [true; 4]).await?;
    silent(&lab, &step, "voice_rejected", 1);
    missing_name(&mut watch, FIRST).await?;
    Ok(lab)
}

async fn deliver(lab: &mut Lab, u: v1::AudioUtterance, on: bool) -> Result<Step> {
    // capture_clip would fill in a missing parent. Keep the exact wire link.
    let before = lab.state();
    lab.h.capture.send(Ok(u.clone())).await?;
    lab.observe(&u, on, before).await
}

#[tokio::test]
async fn a_new_named_wake_acts_on_its_own_and_opens_only_its_own_window() -> Result {
    for parent in [FIRST, ""] {
        for mismatch in ["parent", "epoch", "room"] {
            let mut lab = rejected(OFF).await?;
            let next = packet(&lab.h, NEXT, Kind::Command, parent);
            let off = deliver(&mut lab, next, false).await?;
            assert_eq!(off.reads, 1);
            assert!(off.switch(DESK, false) && off.completed && !off.permit);
            assert_eq!(lab.counts, [1, 1, 0, 0]);

            // Check each mismatch with a live, completed switch. A refusal
            // with no window at all would not exercise the matching guards.
            let mut crossed = packet(&lab.h, "crossed", Kind::FollowUp, NEXT);
            match mismatch {
                "parent" => crossed.follow_up_of = FIRST.into(),
                "epoch" => crossed.capture_epoch += 1,
                "room" => crossed.room_id = ROOMS[3].0.into(),
                _ => unreachable!(),
            }
            let skip = deliver(&mut lab, crossed, true).await?;
            silent(&lab, &skip, "expired_followups", 0);
            let valid = packet(&lab.h, "valid", Kind::FollowUp, NEXT);
            let on = deliver(&mut lab, valid, true).await?;
            assert_eq!(on.reads, 1);
            assert!(on.hit(DESK, true));
            assert_eq!(lab.counts, [2, 1, 1, 0]);
            assert_eq!((lab.posts, lab.receipts), (2, 2));
            assert!(lab.h.queries.is_empty() && lab.h.observations.is_empty());
            lab.close().await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_rejected_wake_neither_authorizes_an_unnamed_command_nor_opens_a_followup() -> Result {
    for parent in [FIRST, ""] {
        for kind in [Kind::Command, Kind::FollowUp] {
            let wake = kind == Kind::Command;
            let mut lab = rejected(if wake { BARE } else { OFF }).await?;
            let mut next = packet(&lab.h, NEXT, kind, parent);
            if wake {
                // Corroboration cannot supply the missing name.
                next.parakeet_shadow_text = BARE.into();
            }
            let mut watch = room_events(&mut lab.h).await?;
            let step = deliver(&mut lab, next, false).await?;
            if wake {
                missing_name(&mut watch, NEXT).await?;
                silent(&lab, &step, "voice_rejected", 1);
                let probe = packet(&lab.h, "probe", Kind::FollowUp, NEXT);
                let skip = deliver(&mut lab, probe, true).await?;
                silent(&lab, &skip, "expired_followups", 0);
            } else {
                // Even a scripted named reading must remain unused.
                silent(&lab, &step, "expired_followups", 0);
            }
            drop(watch);
            assert_eq!(lab.counts, [0, 1 + usize::from(wake), 1, 0]);
            assert_eq!((lab.posts, lab.receipts), (0, 0));
            lab.close().await?;
        }
    }
    Ok(())
}
