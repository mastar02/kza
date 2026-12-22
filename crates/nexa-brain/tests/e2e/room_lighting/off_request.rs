//! Synthetic transcripts after capture. No microphone, wake detector or ASR accuracy is tested.
#[path = "off_request/ambiguous_questions.rs"]
mod ambiguous_questions;
#[path = "off_request/competing_cut.rs"]
mod competing_cut;
#[path = "off_request/cut_independent.rs"]
mod cut_independent;
#[path = "off_request/fidelity.rs"]
mod fidelity;
#[path = "off_request/ft440.rs"]
mod ft440;
#[path = "off_request/grant_prefix.rs"]
mod grant_prefix;
#[path = "off_request/unbacked.rs"]
mod unbacked;

use super::*;
use tokio::sync::mpsc::error::TryRecvError::Empty;

const PLAIN: &str = "Nexa, apaga la luz";
const VOSEO: &str = "Nexa, apagá la luz";
const MODEL: &str = "/fast/v1/chat/completions";
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

async fn lit_desk() -> Result<(Harness, MockServer, Events)> {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    // Make a spurious OFF observable. Seed the group via the panel, never by voice.
    let mut seed = panel("seed", "turn_on");
    seed.entity_id = LIGHT.into();
    let receipt = h.client.execute_home_action(seed).await?.into_inner();
    assert_eq!(receipt.status, "confirmed");
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    let events = room_events(&mut h).await?;
    Ok((h, ha, events))
}

fn primary(h: &Harness, id: &str, shadow: &str) -> v1::AudioUtterance {
    let mut clip = multi_rate_clip(h, id, shadow);
    clip.kind = Kind::Command.into();
    clip.wake_score = 0.95;
    clip
}

async fn turn(events: &mut Events, id: &str) -> Result<Value> {
    let row = event(events, Event::Turn, id).await?;
    Ok(serde_json::from_str(&row.payload_json)?)
}

async fn confirmed_off(mut h: Harness, ha: MockServer, events: Events, row: Value) -> Result {
    assert_eq!(row["admitted"], true, "{row}");
    assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS", "{row}");
    let reply = receive(&mut h.spoken).await?;
    assert_eq!(reply, "Luz apagada en el escritorio.");
    h.playback().await?;
    let req = v1::ListHaActionsRequest {
        actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        limit: 10,
    };
    let history = h.client.list_ha_actions(req).await?.into_inner().receipts;
    let mut voice = history.iter().filter(|r| r.request_id != "seed");
    let receipt = voice.next().ok_or("missing OFF receipt")?;
    assert!(voice.next().is_none());
    assert_eq!(receipt.entity_id, LIGHT);
    assert_eq!(receipt.status, "confirmed");
    assert_eq!(receipt.effects.len(), 1);
    assert_eq!(receipt.effects[0].entity_id, LAMP);
    assert_eq!(receipt.effects[0].operation, "turn_off");
    assert_eq!(receipt.effects[0].status, "confirmed");
    drop(events);
    h.stop().await?;
    // This list would include Cosmos and model calls if either had been used.
    assert_eq!(sent(&ha).await, ["light/turn_on", "light/turn_off"]);
    let calls = ha.received_requests().await.ok_or("missing history")?;
    let off = calls
        .iter()
        .find(|r| r.url.path() == "/api/services/light/turn_off")
        .ok_or("missing OFF")?;
    assert_eq!(off.body_json::<Value>()?, json!({"entity_id": LAMP}));
    Ok(())
}

#[tokio::test]
async fn literal_local_off_is_a_complete_first_request() -> Result {
    for text in [PLAIN, VOSEO] {
        for shadow in [None, Some(PLAIN), Some(VOSEO)] {
            let (h, ha, mut events) = lit_desk().await?;
            let clip = match shadow {
                Some(other) => multi_rate_clip(&h, "first", other),
                None => primary(&h, "first", ""),
            };
            h.capture_clip(text, clip).await?;
            let row = turn(&mut events, "first").await?;
            let gate = json!(shadow.map(|_| "matched"));
            assert_eq!(row["multi_rate_gate"], gate, "{text} {shadow:?} {row}");
            confirmed_off(h, ha, events, row).await?;
        }
    }
    Ok(())
}

// A new utterance without another acoustic trigger can still contain the
// speaker's literal "Nexa". Audiod then delivers a native FollowUp carrying
// the parent's ID. Compare it only within the already confirmed local switch
// window. This is not an independent wake or a proposed general permission.
#[tokio::test]
async fn a_named_off_after_a_confirmed_local_on_uses_the_same_single_permit() -> Result {
    for (text, delay, cut, shadow, epoch, expected) in [
        (VOSEO, 3, true, "", 7, false),
        (VOSEO, 8, false, "", 7, false),
        (VOSEO, 1, false, "", 7, false), // The clip can overlap the previous reply.
        (VOSEO, 3, false, "Nexa, prendé la luz", 7, false),
        (VOSEO, 3, false, "Nexa, ¿apagá la luz?", 7, false),
        ("Nexa, apagá el escritorio", 3, false, "", 7, false),
        ("Nexa, apagá la luz del living", 3, false, "", 7, false),
        ("Nexa, apagá la luz y el aire", 3, false, "", 7, false),
        ("Apagá la luz", 3, false, "", 7, true),
        (VOSEO, 3, false, "", 7, true),
        (PLAIN, 3, false, VOSEO, 0, true),
        ("NEXA APAGÁ LA LUZ.", 3, false, "", 7, true),
    ] {
        let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
        private_review::private_mode(&mut h, true).await?;
        let mut events = room_events(&mut h).await?;
        let mut first = primary(&h, "first", "");
        first.capture_epoch = epoch;
        h.capture_clip("Nexa, prendé la luz", first).await?;
        assert_eq!(turn(&mut events, "first").await?["admitted"], true);
        assert_eq!(
            receive(&mut h.spoken).await?,
            "Luz encendida en el escritorio."
        );
        h.playback().await?;
        for status in ["started", "completed"] {
            let msg = event(&mut events, Event::Tts, "first").await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                status
            );
        }
        h.clock.advance(delay);
        let mut clip = primary(&h, "second", shadow);
        clip.capture_epoch = epoch;
        clip.kind = Kind::FollowUp.into();
        clip.uncontested_wake = false;
        clip.wake_score = 0.0;
        clip.follow_up_of = "first".into();
        clip.leading_speech_cut = cut;
        h.capture_clip(text, clip).await?;
        let row = turn(&mut events, "second").await?;
        if row["admitted"] == true {
            assert_eq!(row["reason"], "confirmed_light_followup", "{row}");
            assert!(row["transcript"].is_null() && row["normalized"].is_null());
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Luz apagada en el escritorio."
            );
            h.playback().await?;
        }
        let checks = h.tail.requests.lock().await.len();
        drop(events);
        h.stop().await?;
        let requests = sent(&ha).await;
        assert_eq!(
            row["admitted"], expected,
            "{text:?} delay={delay} cut={cut} shadow={shadow:?} epoch={epoch}: {row}, tail checks={checks}, POST={requests:?}"
        );
        let mut plan = vec!["light/turn_on"];
        if expected {
            plan.push("light/turn_off");
        }
        assert_eq!(requests, plan);
        assert_eq!(checks, plan.len());
    }
    Ok(())
}

// OF5-R. Consume the real one-shot opportunity created by a confirmed
// switch, with both model URLs and every service call confined to this mock.
async fn after_confirmed_switch(
    on: bool,
    text: &str,
) -> Result<(Value, Vec<String>, Option<String>)> {
    let (mut h, ha, mut events) = if on {
        let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
        private_review::private_mode(&mut h, true).await?;
        let events = room_events(&mut h).await?;
        (h, ha, events)
    } else {
        lit_desk().await?
    };
    let chunk = json!({"choices":[{"delta":{"content":"Respuesta del modelo de prueba."}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&ha)
        .await;
    let first = if on { "Nexa, prendé la luz" } else { VOSEO };
    h.capture_clip(first, primary(&h, "prime", "")).await?;
    assert_eq!(turn(&mut events, "prime").await?["admitted"], true);
    let state = if on { "encendida" } else { "apagada" };
    assert_eq!(
        receive(&mut h.spoken).await?,
        format!("Luz {state} en el escritorio.")
    );
    h.playback().await?;
    for status in ["started", "completed"] {
        let msg = event(&mut events, Event::Tts, "prime").await?;
        assert_eq!(
            serde_json::from_str::<Value>(&msg.payload_json)?["status"],
            status
        );
    }
    let before = sent(&ha).await.len();
    h.clock.advance(3);
    let mut clip = primary(&h, "next", "");
    clip.kind = Kind::FollowUp.into();
    clip.wake_score = 0.0;
    clip.uncontested_wake = false;
    clip.follow_up_of = "prime".into();
    h.capture_clip(text, clip).await?;
    let row = turn(&mut events, "next").await?;
    let reply = if row["admitted"] == true {
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        Some(reply)
    } else {
        assert!(matches!(h.spoken.try_recv(), Err(Empty)));
        None
    };
    assert_eq!(h.tail.requests.lock().await.len(), 1);
    drop(events);
    h.stop().await?;
    Ok((
        row,
        sent(&ha).await.into_iter().skip(before).collect(),
        reply,
    ))
}

#[tokio::test]
async fn a_retracted_native_switch_never_reaches_the_model_or_the_house() -> Result {
    let mut leaked = Vec::new();
    for (on, text) in [
        (true, "Nexa, apagá la luz, mejor no"),
        (false, "Nexa, prendé la luz, mejor no"),
    ] {
        let (row, posts, reply) = after_confirmed_switch(on, text).await?;
        if row["admitted"] != false || !posts.is_empty() || reply.is_some() {
            leaked.push((text, row, posts, reply));
        }
    }
    assert!(leaked.is_empty(), "{leaked:?}");
    Ok(())
}

#[tokio::test]
async fn the_native_switch_veto_preserves_a_question_and_ordinary_chat() -> Result {
    let (row, posts, reply) = after_confirmed_switch(true, "Nexa, ¿qué hora es?").await?;
    assert_eq!(row["path"], "PATH_TYPE_FAST_TIME", "{row}");
    assert!(posts.is_empty());
    assert!(reply.is_some_and(|text| text.starts_with("Son las")));
    let (row, posts, reply) =
        after_confirmed_switch(true, "Nexa, explicame qué significa mejor no").await?;
    assert_eq!(row["path"], "PATH_TYPE_SLOW_LLM", "{row}");
    assert_eq!(posts, [MODEL]);
    assert!(reply.is_some());
    Ok(())
}

#[tokio::test]
async fn only_the_fresh_wake_succeeds_after_the_clock_and_busy_secondary_is_silent() -> Result {
    use Kind::{Command, FollowUp, MultiRateWake};
    for (kind, interrupted) in [
        (Command, false),
        (Command, true),
        (FollowUp, false),
        (MultiRateWake, false),
    ] {
        let (mut h, ha, mut events) = lit_desk().await?;
        // Hold the clock reply at the first audible chunk, before the playback receipt.
        let stop = h.next_stop.clone();
        let mut hold = stop.lock().await;
        h.capture_clip("Nexa, ¿qué hora es?", primary(&h, "clock", ""))
            .await?;
        assert_eq!(turn(&mut events, "clock").await?["admitted"], true);
        let reply = receive(&mut h.spoken).await?;
        assert!(reply.starts_with("Son las ") || reply.starts_with("Es la "));
        event(&mut events, Event::Tts, "clock").await?; // started
        let first = receive(&mut h.played).await?;
        assert!(!first.is_final);
        if kind == MultiRateWake {
            h.clock.advance(3);
            h.capture_clip(PLAIN, multi_rate_clip(&h, "busy", VOSEO))
                .await?;
            let busy = turn(&mut events, "busy").await?;
            assert_eq!(busy["multi_rate_gate"], "matched", "{busy}");
            assert_eq!(busy["admitted"], false, "{busy}");
            assert_eq!(busy["reason"], "busy_recovery", "{busy}");
            assert!(matches!(h.cancelled.try_recv(), Err(Empty)));
            assert!(matches!(h.spoken.try_recv(), Err(Empty)));
            assert_eq!(sent(&ha).await, ["light/turn_on"]);
        }
        *hold = interrupted.then_some(support::PlaybackStop::BargeIn);
        drop(hold);
        if interrupted {
            let cancelled = receive(&mut h.cancelled).await?;
            assert_eq!(cancelled.barge_in_token, first.barge_in_token);
        } else {
            h.playback().await?;
            let done = event(&mut events, Event::Tts, "clock").await?;
            let status: Value = serde_json::from_str(&done.payload_json)?;
            assert_eq!(status["status"], "completed");
            // Recheck after the entire clock playback, not just the early turn event.
            assert!(matches!(h.cancelled.try_recv(), Err(Empty)));
            assert!(matches!(h.spoken.try_recv(), Err(Empty)));
        }
        h.clock.advance(3);
        let mut fresh = if kind == MultiRateWake {
            multi_rate_clip(&h, "fresh", VOSEO)
        } else {
            primary(&h, "fresh", "")
        };
        if kind == FollowUp {
            fresh.kind = FollowUp.into();
            fresh.wake_score = 0.0;
        }
        h.capture_clip(PLAIN, fresh).await?;
        let row = turn(&mut events, "fresh").await?;
        if kind == FollowUp {
            assert_eq!(row["admitted"], false, "{row}");
            assert_eq!(row["wake_gate"], "unverified_followup", "{row}");
            drop(events);
            h.stop().await?;
            assert_eq!(sent(&ha).await, ["light/turn_on"]);
            continue;
        }
        confirmed_off(h, ha, events, row).await?;
    }
    Ok(())
}

#[tokio::test]
async fn one_off_reading_alone_cannot_resolve_a_veto_or_choose_a_room() -> Result {
    let (mut h, ha, mut events) = lit_desk().await?;
    let proposal = json!({
        "action":{"entity_id":LIGHT,"operation":"turn_off","params":{}},
        "confidence":1.0,"reply":"Listo."
    });
    let chunk = json!({"choices":[{"delta":{"content":proposal.to_string()}}]});
    let response = ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n"));
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(response)
        .mount(&ha)
        .await;

    let negated = "Nexa, no apagues la luz";
    let disagree = "tokens_disagree";
    let correction = "Nexa, apagá la luz, mejor no";
    let veto = primary(&h, "veto", correction);
    let mut cut = multi_rate_clip(&h, "cut", PLAIN);
    cut.leading_speech_cut = true;
    for (text, clip, reason) in [
        (PLAIN, multi_rate_clip(&h, "absent", ""), "missing_verifier"),
        (PLAIN, multi_rate_clip(&h, "no", negated), disagree),
        (correction, multi_rate_clip(&h, "cancel", VOSEO), disagree),
        (VOSEO, veto, "conflicting_action_evidence"),
        (PLAIN, cut, "preceding_speech_cut"),
    ] {
        let id = clip.utterance_id.clone();
        h.capture_clip(text, clip).await?;
        let row = turn(&mut events, &id).await?;
        assert_eq!(row["admitted"], false, "{id} {row}");
        if matches!(reason, "missing_verifier" | "tokens_disagree") {
            assert_eq!(row["reason"], "unverified_multi_rate_wake", "{id} {row}");
            assert_eq!(row["multi_rate_gate"], reason, "{id} {row}");
        } else {
            assert_eq!(row["reason"], reason, "{id} {row}");
        }
    }
    assert!(matches!(h.spoken.try_recv(), Err(Empty)));
    let mut tied = primary(&h, "tied", PLAIN);
    tied.ambiguous_source = true;
    tied.uncontested_wake = false;
    h.capture_clip(PLAIN, tied).await?;
    let prompt = turn(&mut events, "tied").await?;
    assert_eq!(prompt["reason"], "ask_explicit_room");
    let reply = receive(&mut h.spoken).await?;
    assert_eq!(reply, "Repetí mi nombre y el pedido con la habitación.");
    h.playback().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on"]);

    // Exercise the mock model endpoint. Its proposal contradicts the spoken need.
    h.clock.advance(12);
    h.capture_clip("Nexa, tengo poca luz acá", primary(&h, "model", ""))
        .await?;
    assert_ne!(receive(&mut h.spoken).await?, "Listo.");
    h.playback().await?;
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on", MODEL]);
    Ok(())
}

// While a corroborated secondary is waiting for Quiet, an independent
// intercom can acquire the same speaker. It cannot be replaced by a
// restricted packet. The turn verdict must agree with that decision.
#[tokio::test]
async fn intercom_during_tail_cannot_leave_a_phantom_admission() -> Result {
    let (mut h, ha, mut events) = lit_desk().await?;
    let reply = h.tail.hold("waiting").await;
    h.capture_clip(PLAIN, multi_rate_clip(&h, "waiting", VOSEO))
        .await?;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !h
            .tail
            .requests
            .lock()
            .await
            .iter()
            .any(|q| q.utterance_id == "waiting")
        {
            tokio::task::yield_now().await;
        }
    })
    .await?;

    let stop = h.next_stop.clone();
    let hold = stop.lock().await;
    let notice = "Nexa, anunciá en el escritorio: «Llegó el café»";
    h.capture_from("living", "notice", notice, Kind::Command, 0.98, notice)
        .await?;
    assert_eq!(turn(&mut events, "notice").await?["admitted"], true);
    assert_eq!(receive(&mut h.spoken).await?, "Llegó el café");
    let first = receive(&mut h.played).await?;
    assert_eq!(first.zone_id, "zone_escritorio");
    assert!(!first.is_final);
    reply
        .send(Ok(v1::CommandTailResult {
            state: v1::CommandTailState::Quiet.into(),
        }))
        .map_err(|_| "secondary ended before the intercom reached the room")?;
    let row = turn(&mut events, "waiting").await?;
    assert_eq!(row["multi_rate_gate"], "matched", "{row}");
    assert_eq!(row["admitted"], false, "{row}");
    assert_eq!(row["reason"], "busy_recovery", "{row}");
    assert!(row["transcript"].is_null() && row["normalized"].is_null());
    drop(hold);
    h.playback().await?;
    assert_eq!(receive(&mut h.spoken).await?, "Aviso enviado.");
    h.playback().await?;
    assert!(h.cancelled.try_recv().is_err());
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    Ok(())
}
