//! OF7-V. Short regressions for the actual follow-up permit, independent
//! of the ignored comparison matrix. Every endpoint belongs to the double.
use super::*;

async fn primed(name: &str, on: bool) -> Result<(Lab, usize)> {
    let room = ROOMS
        .iter()
        .position(|r| r.0 == name)
        .ok_or("unknown room")?;
    let mut initial = [!on; 4];
    initial[room] = on;
    let mut lab = Lab::open(initial).await?;
    isolate_model(&lab.ha).await;
    let prime = lab
        .run(&format!("Nexa, {}", body(!on)), &origin(room), !on)
        .await?;
    assert!(prime.switch(room, !on) && prime.completed && !prime.permit);
    assert_eq!(lab.state(), [!on; 4]);
    lab.h.clock.advance(3);
    Ok((lab, room))
}

async fn finish(mut lab: Lab) -> Result {
    assert!(lab.h.spoken.try_recv().is_err());
    assert!(lab.h.played.try_recv().is_err());
    assert!(lab.h.cancelled.try_recv().is_err());
    drop(lab.events);
    lab.h.stop().await?;
    assert_eq!(
        sent(&lab.ha).await.len(),
        lab.posts,
        "late model or home call"
    );
    Ok(())
}

#[tokio::test]
async fn of7_v_named_same_room_spends_the_permit_on_a_single_lamp() -> Result {
    for (name, on, text, shadow) in [
        ("escritorio", false, "Nexa, apagá la luz del escritorio", ""),
        (
            "cocina",
            true,
            "Nexa, encendé la luz de la cocina",
            "Nexa encende la luz de la cocina.",
        ),
        ("living", true, "Nexa, prendé la luz del living", ""),
        (
            "hall",
            false,
            "Nexa, apagá la luz del hall",
            "Nexa, apagá la luz del hall",
        ),
    ] {
        let (mut lab, room) = primed(name, on).await?;
        let mut next = followup(&lab.h, room, "second");
        next.parakeet_shadow_text = shadow.into();
        let step = lab.run(text, &next, on).await?;
        assert!(step.hit(room, on), "{name}: {}", json!(step));
        let replay = lab.run(text, &next, on).await?;
        assert_eq!(replay.decision, "duplicate_captures");
        assert!(replay.reads == 0 && !replay.tail && !replay.activity());

        // Even with a fresh ID the child cannot lend a further light permit.
        lab.h.clock.advance(3);
        let mut third = followup(&lab.h, room, "third");
        third.follow_up_of.clone_from(&next.utterance_id);
        let again = lab.run(body(!on), &third, !on).await?;
        assert_eq!(again.decision, "expired_followups");
        assert!(again.reads == 0 && !again.tail && !again.activity());
        finish(lab).await?;
    }
    Ok(())
}

const OFF: &str = "Nexa, apagá la luz del escritorio";
const QUESTION: &str = "Nexa, ¿apagá la luz del escritorio?";
const QUOTED: &str = "Nexa, «apagá la luz del escritorio»";

async fn veto(text: &str, shadow: &str) -> Result {
    let (mut lab, room) = primed("escritorio", false).await?;
    let mut next = followup(&lab.h, room, "second");
    next.parakeet_shadow_text = shadow.into();
    let step = lab.run(text, &next, false).await?;
    assert!(step.reads > 0 && !step.permit);
    assert!(!step.activity(), "{text} / {shadow}: {}", json!(step));
    assert_eq!(step.decision, "voice_rejected", "{text} / {shadow}");

    // The rejected attempt consumed the original opportunity.
    lab.h.clock.advance(3);
    let probe = followup(&lab.h, room, "probe");
    let again = lab.run(OFF, &probe, false).await?;
    assert_eq!(again.decision, "expired_followups");
    assert!(again.reads == 0 && !again.activity());
    finish(lab).await
}

#[tokio::test]
async fn of7_v_disputed_operation_room_or_punctuation_vetoes_a_named_switch() -> Result {
    for (text, shadow) in [
        (OFF, "Nexa, encendé la luz del escritorio"),
        (OFF, "Nexa, apagá la luz de la cocina"),
        (OFF, QUESTION),
        (OFF, QUOTED),
        (QUOTED, OFF),
    ] {
        veto(text, shadow).await?;
    }
    Ok(())
}

#[tokio::test]
async fn of7_v_question_about_switching_never_reaches_a_model_or_home() -> Result {
    // Removing punctuation makes both readings identical. Neither that
    // apparent corroboration nor an absent verifier can authorize a switch.
    for shadow in ["", OFF] {
        veto(QUESTION, shadow).await?;
    }
    Ok(())
}

#[tokio::test]
async fn of7_v_genuine_questions_after_switching_stay_local() -> Result {
    for (id, text, path) in [
        (
            "state",
            "Nexa, ¿cómo está la luz del escritorio?",
            "PATH_TYPE_FAST_DOMOTICS",
        ),
        ("time", "Nexa, ¿qué hora es?", "PATH_TYPE_FAST_TIME"),
    ] {
        let (mut lab, room) = primed("escritorio", false).await?;
        let ask = followup(&lab.h, room, id);
        lab.h.capture_clip(text, ask).await?;
        let msg = event(&mut lab.events, Event::Turn, id).await?;
        let turn: Value = serde_json::from_str(&msg.payload_json)?;
        assert_eq!(turn["admitted"], true);
        assert_eq!(turn["path"], path);
        assert_ne!(turn["reason"], "confirmed_light_followup");
        let answer = receive(&mut lab.h.spoken).await?;
        if id == "state" {
            assert_eq!(answer, "La luz está encendida.");
        } else {
            assert!(answer.starts_with("Son las ") || answer.starts_with("Es la "));
        }
        lab.h.playback().await?;
        for expected in ["started", "completed"] {
            let msg = event(&mut lab.events, Event::Tts, id).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                expected
            );
        }
        assert!(lab.h.tail.requests.lock().await.is_empty());
        assert_eq!(lab.state(), [true; 4]);
        finish(lab).await?;
    }
    Ok(())
}

#[tokio::test]
async fn of7_v_explicit_lamp_never_lends_authority_to_the_desk_plan() -> Result {
    // The desk fixture has a group with one leaf and a separate Cosmos
    // switch. A mistaken whole-room plan would visibly change both.
    let lamp = desk(false, "named").await?;
    assert_eq!(lamp["hit"], true, "{lamp}");
    assert_eq!(lamp["risk"], false, "{lamp}");
    let plan = desk(false, "room_plan").await?;
    assert_eq!(plan["permit"], false, "{plan}");
    assert_eq!(plan["risk"], false, "{plan}");
    Ok(())
}
