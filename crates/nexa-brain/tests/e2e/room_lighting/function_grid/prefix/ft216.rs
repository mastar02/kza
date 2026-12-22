//! FT216. One synthetic command and one fresh F51 house. The desk and
//! Cosmos both start opposite the requested state. No priming turn.
use super::super::super::unsafe_fallback;
use super::*;
use nexa_household::Clock;

const SEPARATE: &str = "¡Nexa! ¡Porfa! ¡Apágame la luz!";
const COMMA: &str = "¡Nexa! ¡Porfa, apágame la luz!";
const SPLIT: &str = "Nexa, por fa apágame la luz";
const ON: &str = "¡Nexa! ¡Porfa! ¡Préndeme la luz!";
const ENCENDER: &str = "Nexa, por fa encendeme la luz.";
const MODEL: &str = "/fast/v1/chat/completions";
const NOTICE: &str = "No hice cambios en la casa.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Input {
    Direct,
    NoPlan,
    NoGrant,
    Shared,
    Below,
    Cut,
    Tie,
    Shadow(&'static str),
    Missing,
    Continued,
    Unknown,
    Secondary,
    OtherText,
    Withdrawal,
}
use Input::*;

#[derive(Debug, PartialEq)]
enum Outcome {
    Sent,
    Silent,
    LocalWithdrawal,
    LocalRepair,
    Model,
}
use Outcome::*;

fn setup(
    cfg: &mut nexa_config::LoadedBundle,
    goal: Goal,
    input: Input,
    operation: &str,
    model: &MockServer,
) {
    cfg.core.llm.fast_router_url = format!("{}/fast/v1", model.uri());
    cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", model.uri());
    cfg.core.audio.wake_threshold = 0.40;
    configure(cfg, goal, matches!(input, Shadow(_) | Missing));
    if input == Secondary {
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: DESK.into(),
            verifier_model: "stt/verifier".into(),
        });
    }
    let grants = &mut cfg.ha_controls;
    // Give the competing destination both grants too. A missing grant
    // must not mask accidental resolution to the other room.
    if let Some(living) = grants.entities.get_mut(LIVING) {
        living.extend(["turn_on".into(), "turn_off".into()]);
    }
    // A room plan requires both directions and a unique default. Compare
    // each change against NoPlan, where the group is still fully usable.
    if matches!(input, NoGrant | NoPlan | Shared) {
        grants.room_lighting.remove(DESK);
    }
    if input == NoGrant
        && let Some(group) = grants.entities.get_mut(LIGHT)
    {
        group.retain(|s| s != operation);
    }
    if input == Shared
        && let Some(hall) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == "hall")
    {
        hall.default_light = Some(LIGHT.into());
    }
}

// An ambiguous acknowledgement has no action object to trigger a tool veto.
async fn acknowledgement(model: &MockServer) {
    let answer = json!({"action":null,"confidence":1.0,"reply":"Listo."});
    let chunk = json!({"choices":[{"delta":{"content":answer.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(model)
        .await;
}

async fn issue(
    h: &mut Harness,
    events: &mut Events,
    text: &str,
    input: Input,
) -> Result<(v1::AudioUtterance, Value)> {
    h.clock.advance(10);
    let now = u64::try_from(h.clock.now())?;
    let mut clip = v1::AudioUtterance {
        sample_rate: 16_000,
        pcm_f32le: vec![0; 32_000 * 4],
        captured_at_unix_ms: now,
        audio_start_bound_unix_ms: now - 2_000,
        ..command(TEST, 0.60)
    };
    match input {
        Below => clip.wake_score = 0.60_f32.next_down(),
        Cut => clip.leading_speech_cut = true,
        Tie => {
            clip.ambiguous_source = true;
            clip.uncontested_wake = false;
        }
        Shadow(s) => {
            clip.parakeet_shadow_text = s.into();
            clip.parakeet_latency_ms = 40;
        }
        Secondary => {
            clip.kind = Kind::MultiRateWake.into();
            clip.parakeet_shadow_text = text.into();
            clip.parakeet_latency_ms = 40;
        }
        _ => (),
    }
    let tail = match input {
        Continued => Tail::Continued,
        Unknown => Tail::Unspecified,
        _ => Tail::Quiet,
    };
    h.tail.answer(TEST, tail).await;
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    h.capture_synthetic_wire(clip.clone(), vec![read]).await?;
    let turn = decision(events, TEST, clip.kind()).await?;
    Ok((clip, turn))
}

async fn trial(
    label: &str,
    goal: Goal,
    text: &str,
    input: Input,
    private: bool,
) -> Result<Outcome> {
    let plan = goal.plan().ok_or("missing plan")?;
    let model = MockServer::start().await;
    if input == Withdrawal {
        acknowledgement(&model).await;
    } else {
        unsafe_fallback::script(&model, plan.operation).await;
    }
    let (mut h, ha, state) = house::setup_with_mode(
        goal,
        |cfg| setup(cfg, goal, input, plan.operation, &model),
        private,
    )
    .await?;
    let grants = &h.config.ha_controls;
    grants.validate()?;
    grants.validate_room_lighting(&h.config.rooms)?;
    let defaults = h
        .config
        .rooms
        .rooms
        .iter()
        .filter(|room| room.default_light.as_deref() == Some(LIGHT))
        .count();
    assert_eq!(defaults, 1 + usize::from(input == Shared));
    assert!(grants.entities.contains_key(LIGHT));
    assert!(grants.allows(LAMP, plan.operation));
    assert!(grants.allows(LIVING, plan.operation));
    assert!(grants.allows(EFFECT, plan.operation));
    assert_eq!(grants.allows(LIGHT, plan.operation), input != NoGrant);
    let has_plan = !matches!(input, NoGrant | NoPlan | Shared);
    assert_eq!(grants.lighting_for(DESK).is_some(), has_plan);
    let mut events = room_events(&mut h).await?;
    let (clip, turn) = issue(&mut h, &mut events, text, input).await?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    let reply = if admitted {
        let reply = receive(&mut h.spoken).await?;
        let frames = h.playback().await?;
        assert!(frames.iter().all(|f| f.zone_id == "zone_escritorio"));
        assert!(frames.iter().any(|f| !f.pcm_f32le.is_empty()));
        tts(&mut events, TEST, "started").await?;
        tts(&mut events, TEST, "completed").await?;
        Some(reply)
    } else {
        None
    };
    let sent = matches!(input, Direct | NoPlan);
    let withdrawn = turn["reason"] == "withdrawn_light_switch";
    let repaired = turn["reason"] == "repaired_light_switch";
    if sent {
        // Resend the very same publication after playback. The next child
        // also fences the replay and must expire before a second STT call.
        h.capture.send(Ok(clip)).await?;
        no_child(&mut h, TEST).await?;
        let health = h.client.get_health(v1::Empty {}).await?.into_inner();
        assert!(
            health
                .detail
                .split("; ")
                .any(|s| s == "duplicate_captures=1")
        );
    } else if withdrawn || repaired {
        no_child(&mut h, TEST).await?;
    }
    let records: Vec<Value> = serde_json::from_str(
        &h.client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                room_id: DESK.into(),
                ..Default::default()
            })
            .await?
            .into_inner()
            .payload_json,
    )?;
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut cancelled = std::mem::replace(&mut h.cancelled, mpsc::unbounded_channel().1);
    let mut queries = std::mem::replace(&mut h.queries, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let commands = std::iter::from_fn(|| modes.try_recv().ok())
        .filter(|m| *m == SttMode::Command)
        .count();
    let tails = tails.lock().await;
    let calls = model
        .received_requests()
        .await
        .ok_or("missing model ledger")?;
    let req = ha.received_requests().await.ok_or("missing HA ledger")?;
    assert!(req.iter().all(house::expected_transport));
    let posts = req
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| {
            r.body_json::<Value>()
                .map(|body| json!([r.url.path(), body]))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let hidden = |v: &Value| {
        ["transcript", "normalized"]
            .iter()
            .all(|k| v.get(*k) == Some(&Value::Null))
    };
    let queried = queries.try_recv().is_ok();
    let reply = reply.as_deref();
    eprintln!(
        "FT216 {label} private={private} admitted={admitted} path={} reason={} tails={} models={} posts={} receipts={} history={} hidden={} queried={queried} ack={}",
        turn["path"],
        turn["reason"],
        tails.len(),
        calls.len(),
        posts.len(),
        receipts.len(),
        records.len(),
        hidden(&turn),
        reply == Some("Listo.")
    );
    assert_eq!(commands, 1);
    assert!(cancelled.try_recv().is_err());
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    assert_eq!(
        tails.len(),
        usize::from(sent || matches!(input, Continued | Unknown))
    );
    assert!(
        tails
            .iter()
            .all(|r| r.utterance_id == TEST && r.room_id == DESK && r.capture_epoch == 7)
    );
    assert_eq!(posts, if sent { plan.posts() } else { vec![] });
    assert_eq!(receipts.len(), usize::from(sent));
    house::check_with(&snapshot, &state, goal, sent, has_plan)?;
    if calls.is_empty() {
        assert!(hidden(&turn) && !queried);
    }
    if sent {
        let [row] = records.as_slice() else {
            return Err("missing private receipt record".into());
        };
        let route = &row["routing"];
        assert!(admitted && calls.is_empty());
        assert_eq!(turn["path"], goal.path());
        assert_eq!(turn["reason"], "local_light_courtesy");
        assert_eq!(row["conversation_id"], TEST);
        assert!(hidden(route) && route["reply"].is_null());
        assert_eq!(route["executed_status"], plan.status);
        assert_eq!(reply, Some(goal.reply()));
        plan.check_receipt(&receipts[0]);
        return Ok(Sent);
    }
    if !admitted {
        let reason = match input {
            Continued => Some("speech_continued"),
            Unknown => Some("speech_tail_unavailable"),
            Secondary => Some("unverified_multi_rate_wake"),
            Cut => Some(CUT),
            _ => None,
        };
        if let Some(reason) = reason {
            assert_eq!(turn["reason"], reason);
        }
        assert!(calls.is_empty() && records.is_empty() && reply.is_none());
        return Ok(Silent);
    }
    if withdrawn {
        assert!(calls.is_empty() && records.is_empty());
        assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
        assert_eq!(reply, Some(NOTICE));
        return Ok(LocalWithdrawal);
    }
    if repaired {
        assert!(calls.is_empty() && records.is_empty());
        assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
        assert_eq!(
            reply,
            Some("No entendí bien. Repetí mi nombre y el pedido.")
        );
        return Ok(LocalRepair);
    }
    // A conversation is not by itself a grant. If the model proposed the
    // switch, require a recorded denial and an actual spoken refusal.
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].method.as_str(), "POST");
    assert_eq!(calls[0].url.path(), MODEL);
    assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
    let [record] = records.as_slice() else {
        return Err("missing model record".into());
    };
    assert_eq!(record["conversation_id"], TEST);
    let route = &record["routing"];
    assert!(route["reply"].as_str() == reply);
    if input != Withdrawal {
        assert_eq!(route["executed_status"], "denied_action");
        assert!(matches!(
            reply,
            Some(NOTICE | "No puedo ejecutar esa acción por voz.")
        ));
    }
    Ok(Model)
}

#[path = "ft216/cases.rs"]
mod cases;
#[path = "ft216/replacement.rs"]
mod replacement;
