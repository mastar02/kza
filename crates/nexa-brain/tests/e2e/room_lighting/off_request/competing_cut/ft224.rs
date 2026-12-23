//! FT224-S. The election precedes recognition. Only the winning waveform
//! reaches Brain. A missing name below the acoustic exception does not prove
//! what a recognizer would have heard on the discarded channel.
#[path = "ft224/hall.rs"]
mod hall;

use super::*;
use nexa_audiod::arbiter::ArbitrationOutcome;
use std::time::Instant;

const UNNAMED: &str = "Apagá la luz";
const ASK_ROOM: &str = "Repetí mi nombre y el pedido con la habitación.";
const SEED: (&str, &str, &str) = ("turn_on", LIGHT, LAMP);
const DESK_OFF: (&str, &str, &str) = ("turn_off", LIGHT, LAMP);

async fn decision(events: &mut Events, id: &str, room: &str, redact: bool) -> Result<Value> {
    let wake = event(events, Event::Wake, id).await?;
    assert_eq!(wake.room_id, room);
    assert_eq!(
        serde_json::from_str::<Value>(&wake.payload_json)?,
        json!({"event":"acoustic_wake"})
    );
    let msg = event(events, Event::Turn, id).await?;
    assert_eq!(msg.room_id, room);
    let row: Value = serde_json::from_str(&msg.payload_json)?;
    assert_eq!(row["kind"], Kind::Command.as_str_name());
    assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS");
    // ConversationsRead can see ordinary admitted commands. Rejected wakes
    // and requests for a room must hide both forms of the utterance.
    if redact {
        // Check the closed payload after deserialization, including the actual
        // gate. A new field with a second copy of the text must fail too.
        assert_eq!(row.as_object().ok_or("missing decision")?.len(), 10);
        for key in ["transcript", "normalized", "multi_rate_gate"] {
            assert!(row.get(key).is_some_and(Value::is_null));
        }
        assert!(row["avg_logprob"].is_number() && row["compression_ratio"].is_number());
        let gate = (row["admitted"] == false).then_some("missing_initial_name");
        assert_eq!(row.get("wake_gate"), Some(&json!(gate)));
    }
    Ok(row)
}

async fn competing_turn(
    h: &mut Harness,
    events: &mut Events,
    hall_gain: f32,
    winner: &str,
    ambiguous: bool,
    text: &str,
) -> Result<String> {
    // Same floor and trigger. Both claims are active before either
    // endpoint closes. Only the sustained speech level differs.
    let level = |room: &str, i| {
        let gain = if room == "hall" { hall_gain } else { 1. };
        match i {
            53..57 => VOICE * gain,
            57 => TRIGGER,
            58..64 => BODY * gain,
            _ => Q,
        }
    };
    let pair = elect(h, &["hall", "escritorio"], level);
    let (clip, tail) = tokio::time::timeout(Duration::from_secs(5), pair).await??;
    assert_eq!(clip.room_id, winner);
    let suffix: Vec<_> = (53..72)
        .flat_map(|i| level(winner, i).to_le_bytes().repeat(FRAME_SAMPLES))
        .collect();
    assert!(clip.pcm_f32le.ends_with(&suffix));
    assert_eq!(clip.ambiguous_source, ambiguous, "hall gain {hall_gain}");
    assert!(!clip.uncontested_wake && !clip.leading_speech_cut);
    assert_eq!(clip.wake_score, 0.90);
    assert!(clip.parakeet_shadow_text.is_empty() && clip.follow_up_of.is_empty());
    let id = clip.utterance_id.clone();
    let request = wait(&clip);
    submit(h, clip, tail, text).await?;
    let row = decision(events, &id, winner, text == UNNAMED || ambiguous).await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let tails = h.tail.requests.lock().await;
    if text == VOSEO {
        assert_eq!(row["admitted"], true);
        if ambiguous {
            assert_eq!(row["reason"], "ask_explicit_room");
        }
        assert_eq!(*tails, [request]);
    } else {
        assert_eq!(text, UNNAMED);
        assert_eq!(row["admitted"], false);
        assert_eq!(row["reason"], "unverified_wake");
        assert!(tails.is_empty());
    }
    Ok(id)
}

async fn reply_in(
    h: &mut Harness,
    events: &mut Events,
    id: &str,
    room: &str,
    expected: &str,
) -> Result {
    assert_eq!(receive(&mut h.spoken).await?, expected);
    let frames = h.playback().await?;
    let zone = format!("zone_{room}");
    assert!(!frames.is_empty() && frames.iter().all(|f| f.zone_id == zone));
    // Only the fixed room clarification can be relayed as a live notice.
    for status in ["started", "completed"] {
        let tts = event(events, Event::Tts, id).await?;
        assert_eq!(tts.room_id, room);
        let payload = if expected == ASK_ROOM {
            json!({"status":status, "text":ASK_ROOM})
        } else {
            json!({"status":status})
        };
        assert_eq!(serde_json::from_str::<Value>(&tts.payload_json)?, payload);
    }
    Ok(())
}

async fn receipts(h: &mut Harness) -> Result<Vec<v1::HomeActionReceipt>> {
    Ok(h.client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts)
}

async fn finish(
    mut h: Harness,
    events: Events,
    ha: &MockServer,
    expected_tails: usize,
    // In service-call order, including the panel seed when present.
    expected: &[(&str, &str, &str)],
) -> Result {
    let actions = receipts(&mut h).await?;
    assert_eq!(actions.len(), expected.len());
    for &(operation, group, member) in expected {
        let receipt = actions
            .iter()
            .find(|r| r.operation == operation)
            .ok_or("missing light receipt")?;
        if operation == "turn_on" {
            assert_eq!(receipt.request_id, "seed");
        } else {
            assert!(receipt.request_id.starts_with("voice-"));
        }
        assert_eq!(receipt.entity_id, group);
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.effects.len(), 1);
        let effect = &receipt.effects[0];
        assert_eq!(effect.entity_id, member);
        assert_eq!(effect.operation, operation);
        assert_eq!(effect.status, "confirmed");
    }
    // The HA double also records both model proxies.
    assert_eq!(
        h.config.core.llm.fast_router_url,
        format!("{}/fast/v1", ha.uri())
    );
    assert_eq!(
        h.config.core.llm.cloud_gateway_url,
        format!("{}/cloud/v1", ha.uri())
    );
    let identity = h.identity_queries.clone();
    let mut queries = std::mem::replace(&mut h.queries, mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    // TailScript appends every request. Check again after shutdown in case
    // a second request arrived after the initial decision.
    let requests = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    assert_eq!(requests.lock().await.len(), expected_tails);
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    assert!(queries.try_recv().is_err() && modes.try_recv().is_err());
    assert_eq!(identity.load(Ordering::SeqCst), 0);

    let calls = ha.received_requests().await.ok_or("missing mock history")?;
    assert!(
        calls
            .iter()
            .any(|r| r.method.as_str() == "GET" && r.url.path() == "/api/states")
    );
    let mut writes = expected.iter();
    for call in &calls {
        let path = call.url.path();
        assert!(call.url.query().is_none());
        match call.method.as_str() {
            "GET" => {
                assert!(call.body.is_empty());
                assert!(
                    matches!(path, "/api/config" | "/api/states" | "/api/websocket")
                        || path
                            .strip_prefix("/api/states/")
                            .is_some_and(|id| expected.iter().any(|&(_, _, member)| member == id)),
                    "unexpected GET {path}"
                );
            }
            "POST" => {
                let &(op, _, member) = writes.next().ok_or("unexpected service or model POST")?;
                assert_eq!(path, format!("/api/services/light/{op}"));
                assert_eq!(call.body_json::<Value>()?, json!({"entity_id":member}));
            }
            _ => panic!("unexpected mock method"),
        }
    }
    assert!(writes.next().is_none());
    Ok(())
}

#[tokio::test]
async fn desk_only_fixture_distinguishes_wake_rejection_from_an_unavailable_hall_light() -> Result {
    for (hall_gain, winner, ambiguous, text) in [
        (0.25, "escritorio", false, VOSEO),
        // Adjacent levels around 1/sqrt(2) with the same measured floor.
        (90. / 128., "escritorio", false, VOSEO),
        (91. / 128., "escritorio", true, VOSEO),
        (91. / 128., "escritorio", true, UNNAMED),
        (1., "hall", true, VOSEO),
        (1., "hall", true, UNNAMED),
        (2., "hall", false, UNNAMED),
        (2., "hall", false, VOSEO),
    ] {
        let (mut h, ha, mut events) = lit_desk().await?;
        let id = competing_turn(&mut h, &mut events, hall_gain, winner, ambiguous, text).await?;
        if text == VOSEO {
            if ambiguous {
                reply_in(&mut h, &mut events, &id, winner, ASK_ROOM).await?;
            } else if winner == "escritorio" {
                reply_in(
                    &mut h,
                    &mut events,
                    &id,
                    winner,
                    "Luz apagada en el escritorio.",
                )
                .await?;
                finish(h, events, &ha, 1, &[SEED, DESK_OFF]).await?;
                continue;
            } else {
                // The request was admitted. No permitted hall light exists
                // in lit_desk, and the desk must not act in its place.
                assert_eq!(winner, "hall");
                let room = h
                    .config
                    .rooms
                    .rooms
                    .iter()
                    .find(|r| r.room_id == winner)
                    .ok_or("missing hall microphone")?;
                assert!(room.default_light.is_none());
                for target in ["light.hall", "light.grupo_hall"] {
                    assert!(!h.config.ha_controls.allows(target, "turn_off"));
                }
                reply_in(&mut h, &mut events, &id, winner, "No pude enviar la orden.").await?;
            }
        }
        finish(h, events, &ha, usize::from(text == VOSEO), &[SEED]).await?;
    }
    Ok(())
}

#[test]
fn a_previous_winner_blocks_a_clearer_room_through_the_trigger_boundary() {
    // The public API accepts synthetic decision instants. This isolates
    // the trigger and endpoint checks without a measured voiced prefix.
    use ArbitrationOutcome::{Won, Yielded};
    let at = |ms| Duration::from_millis(ms);
    let start = Instant::now();
    for (end, next, independent) in [
        (1120, 1500, false),
        (1120, 1501, true),
        (1520, 1520, false),
        (1520, 1521, true),
    ] {
        let arbiter = WakeArbiter::default();
        let hall = arbiter.begin("hall", start, 0.90, VOICE);
        assert_eq!(hall.finish(VOICE, start + at(end)), Won);
        let desk = arbiter.begin("escritorio", start + at(next), 0.99, BODY);
        let result = desk.finish(BODY, start + at(next + 1120));
        let expected = if independent {
            Won
        } else {
            Yielded {
                winner_room: "hall".into(),
            }
        };
        assert_eq!(result, expected, "end={end}, next={next}");
    }
}

#[tokio::test]
async fn denied_capture_consumes_its_id_but_not_the_next_rooms_request() -> Result {
    // Isolate Brain after publication. Neither a second room nor a
    // stronger score makes replaying the same opaque ID a new command.
    let (mut h, ha, mut events) = lit_desk().await?;
    h.capture_from("hall", "first", UNNAMED, Kind::Command, 0.90, "")
        .await?;
    let first = decision(&mut events, "first", "hall", true).await?;
    assert_eq!(first["admitted"], false);
    assert_eq!(first["reason"], "unverified_wake");
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert!(h.tail.requests.lock().await.is_empty());
    assert!(h.spoken.try_recv().is_err());

    h.clock.advance_ms(1501);
    let mut next = primary(&h, "first", VOSEO);
    next.sample_rate = 16_000;
    next.rms = BODY;
    next.pcm_f32le = BODY.to_le_bytes().repeat(11 * FRAME_SAMPLES);
    next.pcm_f32le.resize(19 * FRAME_SAMPLES * 4, 0);
    next.captured_at_unix_ms = u64::try_from(h.clock.now())?;
    next.audio_start_bound_unix_ms = next.captured_at_unix_ms - 4 * 80;
    h.clock.advance_ms(14 * 80);
    h.capture_synthetic_wire(next.clone(), vec![read(VOSEO)])
        .await?;
    next.utterance_id = "fresh".into();
    h.capture.send(Ok(next.clone())).await?;
    let row = decision(&mut events, "fresh", "escritorio", false).await?;
    assert_eq!(row["admitted"], true);
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health
            .detail
            .split("; ")
            .any(|s| s == "duplicate_captures=1")
    );
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert_eq!(*h.tail.requests.lock().await, [wait(&next)]);
    reply_in(
        &mut h,
        &mut events,
        "fresh",
        "escritorio",
        "Luz apagada en el escritorio.",
    )
    .await?;
    finish(h, events, &ha, 1, &[SEED, DESK_OFF]).await
}
