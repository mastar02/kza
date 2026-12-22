//! AI9. Vary the capture veto after the same synthetic detection. No WAV
//! or simulated deletion can establish whether the detector set it correctly.
#[path = "prefix/turns.rs"]
mod turns;

use super::*;
use tokio::sync::mpsc;
use v1::CommandTailState as Tail;

const DESK: &str = "escritorio";
const TEST: &str = "ai9";
const CUT: &str = "preceding_speech_cut";
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

#[derive(Clone, Copy)]
struct Probe {
    goal: Goal,
    text: &'static str,
    wake: f32,
}

const COLOR: Probe = Probe {
    goal: Yellow,
    text: "Nexa, poné la luz del escritorio de color amarillo",
    wake: 0.552,
};
const LEVEL: Probe = Probe {
    goal: Dim,
    text: "Nexa, dejá la luz al cuarenta por ciento",
    wake: 0.453,
};
const DESK_ON: Probe = Probe {
    goal: RoomOn,
    text: "Nexa, encendé el escritorio, por favor",
    wake: 0.670,
};

fn configure(cfg: &mut nexa_config::LoadedBundle, goal: Goal, verifier: bool) {
    if verifier {
        cfg.core.audio.parakeet_model = "stt/verifier".into();
    }
    if matches!(goal, Yellow | Dim) {
        // Reuse F51's only adjustable lamp (LIVING is its opaque fixture
        // id). Exchange defaults, not grants. No alias or shared target.
        cfg.ha_controls.room_lighting.remove(DESK);
        for room in &mut cfg.rooms.rooms {
            match room.room_id.as_str() {
                DESK => room.default_light = Some(LIVING.into()),
                "living" => room.default_light = Some(LIGHT.into()),
                _ => (),
            }
        }
    }
}

fn command(id: &str, wake: f32) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: DESK.into(),
        kind: Kind::Command.into(),
        wake_score: wake,
        rms: 0.08,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    }
}

async fn decision(events: &mut Events, id: &str, kind: Kind) -> Result<Value> {
    if kind == Kind::Command {
        event(events, Event::Wake, id).await?;
    }
    let row = event(events, Event::Turn, id).await?;
    assert_eq!(row.room_id, DESK);
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    Ok(turn)
}

async fn inject(
    h: &Harness,
    events: &mut Events,
    clip: v1::AudioUtterance,
    text: &str,
) -> Result<Value> {
    let kind = clip.kind();
    h.tail.answer(TEST, Tail::Quiet).await;
    h.capture_scripted(
        clip,
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    decision(events, TEST, kind).await
}

fn rejected(turn: &Value, reason: &str) {
    assert_eq!(turn["admitted"], false);
    assert_eq!(turn["reason"], reason);
    if reason == "unverified_wake" {
        assert_eq!(turn["wake_gate"], "conflicting_address");
    }
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
}

async fn tts(events: &mut Events, id: &str, status: &str) -> Result {
    let row = event(events, Event::Tts, id).await?;
    assert_eq!(row.room_id, DESK);
    assert_eq!(
        serde_json::from_str::<Value>(&row.payload_json)?["status"],
        status
    );
    Ok(())
}

async fn playback(h: &mut Harness, events: &mut Events, id: &str, reply: &str) -> Result {
    assert_eq!(receive(&mut h.spoken).await?, reply);
    let audio = h.playback().await?;
    assert!(audio.iter().all(|c| c.zone_id == "zone_escritorio"));
    assert!(audio.iter().any(|c| !c.pcm_f32le.is_empty()));
    tts(events, id, "started").await?;
    tts(events, id, "completed").await
}

// A fresh, named child of a rejected turn should expire before recognition.
// There is deliberately no second scripted read available.
async fn no_child(h: &mut Harness, parent: &str) -> Result {
    h.clock.advance(3);
    h.capture_clip(
        "Nexa, apagá la luz del escritorio",
        v1::AudioUtterance {
            kind: Kind::FollowUp.into(),
            uncontested_wake: false,
            follow_up_of: parent.into(),
            ..command("ai9-child", 0.0)
        },
    )
    .await?;
    wait_for_expired_followup(h).await
}

async fn finish(
    mut h: Harness,
    ha: MockServer,
    expected: &[Goal],
    preflight: &[&str],
    reads: usize,
) -> Result {
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    if !preflight.contains(&TEST) {
        let history = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                ..Default::default()
            })
            .await?
            .into_inner();
        let rows: Vec<Value> = serde_json::from_str(&history.payload_json)?;
        assert!(!rows.iter().any(|row| row["conversation_id"] == TEST));
    }
    let tail_log = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    let mut cancelled = std::mem::replace(&mut h.cancelled, mpsc::unbounded_channel().1);
    let mut queries = std::mem::replace(&mut h.queries, mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    h.stop().await?;
    let mut commands = 0;
    while let Ok(mode) = modes.try_recv() {
        commands += usize::from(mode == SttMode::Command);
    }
    assert_eq!(commands, reads);
    assert!(queries.try_recv().is_err());
    assert!(spoken.try_recv().is_err());
    assert!(played.try_recv().is_err());
    assert!(cancelled.try_recv().is_err());
    let tails = tail_log.lock().await;
    assert_eq!(tails.len(), preflight.len());
    assert_eq!(receipts.len(), expected.len());
    let mut sent = Vec::new();
    for (id, req) in preflight.iter().zip(tails.iter()) {
        assert_eq!(req.utterance_id, *id);
        assert_eq!(req.room_id, DESK);
        assert_eq!(req.capture_epoch, 7);
    }
    for goal in expected {
        let plan = goal.plan().ok_or("missing plan")?;
        let receipt = receipts
            .iter()
            .find(|r| r.entity_id == plan.entity && r.operation == plan.operation)
            .ok_or("missing receipt")?;
        plan.check_receipt(receipt);
        sent.extend(plan.posts());
    }
    let requests = ha
        .received_requests()
        .await
        .ok_or("missing mock transport")?;
    // Both model endpoints are on this server. No retry or fallback allowed.
    assert!(requests.iter().all(house::expected_transport));
    if expected.contains(&RoomOn) {
        assert_eq!(precedes_observation(&requests, LAMP, EFFECT), Some(false));
    }
    let posts = requests
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| {
            r.body_json::<Value>()
                .map(|body| json!([r.url.path(), body]))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(posts, sent);
    Ok(())
}

async fn trial(probe: Probe, shadow: &str, cut: bool, other_veto: Option<&str>) -> Result {
    let goal = probe.goal;
    let (mut h, ha, state) =
        house::setup_with(goal, |cfg| configure(cfg, goal, !shadow.is_empty())).await?;
    assert!(probe.wake >= h.config.core.audio.wake_threshold);
    let plan = goal.plan().ok_or("missing control")?;
    for (leaf, _) in plan.leaves {
        assert!(h.config.ha_controls.allows(leaf, plan.operation));
    }
    let virtual_room = goal == RoomOn;
    let desk = h
        .config
        .rooms
        .rooms
        .iter()
        .find(|room| room.room_id == DESK)
        .ok_or("missing desk")?;
    assert_eq!(
        desk.default_light.as_deref(),
        Some(if virtual_room { LIGHT } else { LIVING })
    );
    assert_eq!(
        h.config.ha_controls.lighting_for(DESK).is_some(),
        virtual_room
    );
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let mut clip = command(TEST, probe.wake);
    clip.leading_speech_cut = cut;
    if !shadow.is_empty() {
        clip.parakeet_shadow_text = shadow.into();
        clip.parakeet_latency_ms = 80;
    }
    let turn = inject(&h, &mut events, clip, probe.text).await?;
    assert_eq!(turn["path"], goal.path());
    let expected = if cut { Some(CUT) } else { other_veto };
    eprintln!(
        "AI9 {goal:?} wake={} cut={cut} shadow_present={} path={} admitted={} reason={}",
        probe.wake,
        !shadow.is_empty(),
        turn["path"],
        turn["admitted"],
        turn["reason"]
    );
    if let Some(reason) = expected {
        rejected(&turn, reason);
        no_child(&mut h, TEST).await?;
    } else {
        assert_eq!(turn["admitted"], true);
        let reply = match goal {
            Yellow => "En el escritorio, la luz está amarilla.",
            Dim => "En el escritorio, la luz está al 40 por ciento.",
            _ => goal.reply(),
        };
        playback(&mut h, &mut events, TEST, reply).await?;
    }
    house::check_with(
        &catalog(&mut h).await?,
        &state,
        goal,
        expected.is_none(),
        virtual_room,
    )?;
    drop(events);
    if expected.is_none() {
        finish(h, ha, &[goal], &[TEST], 1).await
    } else {
        finish(h, ha, &[], &[], 1).await
    }
}

async fn pair(probe: Probe) -> Result {
    for cut in [false, true] {
        trial(probe, "", cut, None).await?;
    }
    Ok(())
}

#[tokio::test]
async fn named_desk_color_requires_an_intact_prefix() -> Result {
    pair(COLOR).await
}

#[tokio::test]
async fn local_percentage_requires_an_intact_prefix() -> Result {
    pair(LEVEL).await
}

#[tokio::test]
async fn the_cosmos_plan_requires_an_intact_prefix() -> Result {
    pair(DESK_ON).await
}

#[tokio::test]
async fn a_matching_verifier_cannot_restore_the_missing_start() -> Result {
    for cut in [false, true] {
        trial(DESK_ON, DESK_ON.text, cut, None).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_substituted_recipient_cannot_recover_the_turn() -> Result {
    for cut in [false, true] {
        trial(
            LEVEL,
            "Alexa, dejá la luz al cuarenta por ciento",
            cut,
            Some("unverified_wake"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_second_reading_that_keeps_the_negation_must_veto_the_level() -> Result {
    for cut in [false, true] {
        trial(
            LEVEL,
            "Nexa, no dejes la luz al cuarenta por ciento",
            cut,
            Some("conflicting_action_evidence"),
        )
        .await?;
    }
    Ok(())
}

#[path = "prefix/ft216.rs"]
mod ft216;
#[path = "prefix/vf156.rs"]
mod vf156;
#[path = "prefix/vf164.rs"]
mod vf164;
