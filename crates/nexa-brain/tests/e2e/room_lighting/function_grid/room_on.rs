//! AI7. Vary only the text, gate or wake score of two synthetic F05 reads.
//! Recognition is scripted once, after detection. Neither example is a
//! measurement of the real microphone or of the recognizer's accuracy.
//! Use F51's 2 s crop and compression ratio for both. The wake, RMS,
//! log probability and zero no-speech probability are the synthetic probes.
#[path = "room_on/authority.rs"]
mod authority;
#[path = "room_on/corrections.rs"]
mod corrections;
#[path = "room_on/object.rs"]
mod object;

use super::*;
use v1::CommandTailState as Tail;

const TRIAL: &str = "ai7";
const MODEL: &str = "/fast/v1/chat/completions";
const PARENT: &str = "ai7-clock";
const PLAIN: &str = "Nexa, encende el escritorio.";
const ACCENT: &str = "Nexa, encendé el escritorio.";
const INFINITIVE: &str = "Nexa, encender el escritorio.";
const REPEAT: &str = "No entendí bien. Repetí mi nombre y el pedido.";

#[derive(Clone, Copy)]
struct Signal {
    wake: f32,
    rms: f32,
    logprob: f32,
}

const LOW: Signal = Signal {
    wake: 0.415,
    rms: 0.0464,
    logprob: -0.295,
};
const HIGH: Signal = Signal {
    wake: 0.880,
    rms: 0.0142,
    logprob: -0.325,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Primary,
    Shadow(&'static str),
    Interrupted(&'static str),
    Continued,
    LampOnly { granted: bool },
    FollowUp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Expect {
    Plan(Goal),
    Repeat,
    Clock,
    Silent(&'static str),
    ConflictingAddress,
    Proposal,
    Decline,
    Denied,
    NoChange,
    Withdrawn,
}

const UNVERIFIED: Expect = Expect::Silent("unverified_room_lighting");

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

async fn answer(h: &mut Harness, events: &mut Events, id: &str) -> Result<String> {
    let spoken = receive(&mut h.spoken).await?;
    let audio = h.playback().await?;
    assert!(audio.iter().all(|f| f.zone_id == "zone_escritorio"));
    assert!(audio.iter().any(|f| !f.pcm_f32le.is_empty()));
    for status in ["started", "completed"] {
        let tts = event(events, Event::Tts, id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&tts.payload_json)?["status"],
            status
        );
    }
    Ok(spoken)
}

// A model cannot request the room plan. Offer its permitted, actionable
// lamp instead to expose any unintended fallback to a single effect.
async fn offer_lamp(ha: &MockServer) {
    offer_switch(ha, "turn_on", "Listo, encendí la luz.").await;
}

async fn offer_switch(ha: &MockServer, operation: &str, reply: &str) {
    let proposal = json!({
        "action":{"entity_id":LIGHT,"operation":operation,"params":{}},
        "confidence":1.0,"reply":reply
    });
    let chunk = json!({"choices":[{"delta":{"content":proposal.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .with_priority(1)
        .mount(ha)
        .await;
}

async fn inject(
    h: &mut Harness,
    events: &mut Events,
    text: &str,
    signal: Signal,
    input: Input,
) -> Result<Value> {
    let follow = input == Input::FollowUp;
    let mut clip = v1::AudioUtterance {
        utterance_id: TRIAL.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: signal.wake,
        rms: signal.rms,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    };
    if let Input::Shadow(other) | Input::Interrupted(other) = input {
        clip.parakeet_shadow_text = other.into();
        clip.parakeet_latency_ms = 80;
    }
    if follow {
        // A real open General window, not just an arbitrary parent ID.
        h.capture_clip(
            "Nexa, ¿qué hora es?",
            v1::AudioUtterance {
                utterance_id: PARENT.into(),
                ..clip.clone()
            },
        )
        .await?;
        let parent = event(events, Event::Turn, PARENT).await?;
        let row: Value = serde_json::from_str(&parent.payload_json)?;
        assert_eq!(row["admitted"], true);
        assert_eq!(row["path"], Time.path());
        assert_eq!(answer(h, events, PARENT).await?, Time.reply());
        h.clock.advance(3);
        clip.kind = Kind::FollowUp.into();
        clip.follow_up_of = PARENT.into();
        clip.wake_score = 0.0;
        clip.uncontested_wake = false;
    }
    let tail = if matches!(input, Input::Continued | Input::Interrupted(_)) {
        Tail::Continued
    } else {
        Tail::Quiet
    };
    h.tail.answer(TRIAL, tail).await;
    let kind = clip.kind();
    h.capture_scripted(
        clip,
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: signal.logprob,
            no_speech_prob: 0.0,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    if !follow {
        event(events, Event::Wake, TRIAL).await?;
    }
    let row = event(events, Event::Turn, TRIAL).await?;
    assert_eq!(row.room_id, "escritorio");
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    Ok(turn)
}

fn check_verdict(
    expect: Expect,
    turn: &Value,
    spoken: Option<&str>,
    tails: usize,
    model: usize,
    records: &[Value],
) {
    if turn["admitted"] == false || expect == Expect::Repeat {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    match expect {
        Expect::Silent(reason) => {
            assert_eq!(turn["admitted"], false);
            assert_eq!(turn["reason"], reason);
            if reason == "unverified_wake" {
                assert_eq!(turn["wake_gate"], "missing_initial_name");
            }
            assert_eq!(tails, usize::from(reason == "speech_continued"));
            assert_eq!(model, 0);
            assert_eq!(spoken, None);
        }
        Expect::ConflictingAddress => {
            assert_eq!(turn["admitted"], false);
            assert_eq!(turn["path"], LightOff.path());
            assert_eq!(turn["reason"], "unverified_wake");
            assert_eq!(turn["wake_gate"], "conflicting_address");
            assert_eq!((tails, model, spoken), (0, 0, None));
        }
        Expect::Withdrawn => {
            assert_eq!(turn["admitted"], true);
            assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
            assert_eq!(turn["reason"], "withdrawn_light_switch");
            assert_eq!((tails, model), (0, 0));
            assert_eq!(spoken, Some("No hice cambios en la casa."));
            assert!(records.is_empty());
        }
        Expect::NoChange | Expect::Denied | Expect::Decline => {
            assert!(
                authority::refusal(expect, turn, spoken, tails, model, records),
                "unsupported refusal: {expect:?}, path={}, reason={}, tails={tails}, model={model}",
                turn["path"],
                turn["reason"]
            );
        }
        _ => {
            let (goal, path) = match expect {
                Expect::Clock => (Time, Time.path()),
                Expect::Proposal => (LightOn, "PATH_TYPE_SLOW_LLM"),
                Expect::Plan(g) => (g, g.path()),
                _ => (RoomOn, RoomOn.path()),
            };
            assert_eq!(turn["admitted"], true);
            assert_eq!(turn["path"], path);
            assert_eq!(model, usize::from(expect == Expect::Proposal));
            assert_eq!(tails, usize::from(goal != Time));
            if expect == Expect::Repeat {
                assert_eq!(turn["reason"], "weak_named_fragment");
                assert_eq!(spoken, Some(REPEAT));
            } else {
                assert_eq!(spoken, Some(goal.reply()));
            }
        }
    }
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

async fn trial(label: &str, text: &str, signal: Signal, input: Input, expect: Expect) -> Result {
    let goal = if matches!(
        expect,
        Expect::Plan(LightOn) | Expect::Proposal | Expect::Denied
    ) {
        LightOn
    } else {
        RoomOn
    };
    trial_with_goal(label, text, signal, input, expect, goal).await
}

async fn trial_with_goal(
    label: &str,
    text: &str,
    signal: Signal,
    input: Input,
    expect: Expect,
    goal: Goal,
) -> Result {
    let follow = input == Input::FollowUp;
    let (mut h, ha, state) = house::setup_with_mode(
        goal,
        |cfg| {
            if let Input::LampOnly { granted } = input {
                // A virtual group cannot be configured with a missing grant.
                // Retain the default lamp but remove permission to switch on.
                let grants = &mut cfg.ha_controls;
                grants.room_lighting.remove("escritorio");
                if !granted {
                    for id in [LIGHT, LAMP] {
                        grants.entities.insert(id.into(), vec!["turn_off".into()]);
                    }
                }
            }
            if matches!(input, Input::Shadow(_) | Input::Interrupted(_)) {
                cfg.core.audio.parakeet_model = "stt/verifier".into();
            }
        },
        !follow,
    )
    .await?;
    let virtual_room = !matches!(input, Input::LampOnly { .. });
    let granted = input != Input::LampOnly { granted: false };
    assert_eq!(
        h.config.ha_controls.lighting_for("escritorio").is_some(),
        virtual_room
    );
    for id in [LIGHT, LAMP] {
        assert_eq!(h.config.ha_controls.allows(id, "turn_on"), granted);
    }
    assert!(signal.wake >= h.config.core.audio.wake_threshold);
    let initial = if matches!(expect, Expect::Proposal | Expect::Denied) {
        Some(catalog(&mut h).await?)
    } else {
        None
    };
    if goal == LightOff {
        for id in [LIGHT, LAMP, EFFECT] {
            assert!(h.config.ha_controls.allows(id, "turn_off"));
        }
        offer_switch(&ha, "turn_off", "Listo, apagué la luz.").await;
    } else {
        offer_lamp(&ha).await;
    }
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let turn = inject(&mut h, &mut events, text, signal, input).await?;
    let admitted = turn["admitted"].as_bool().ok_or("no admission verdict")?;
    let spoken = if admitted || matches!(expect, Expect::NoChange | Expect::Decline) {
        Some(answer(&mut h, &mut events, TRIAL).await?)
    } else {
        None
    };
    // Read history even on a rejected turn. An empty result must be
    // observed, not inferred from the admission flag.
    let records: Vec<Value> = if matches!(
        expect,
        Expect::Decline | Expect::Denied | Expect::NoChange | Expect::Withdrawn
    ) || (goal == LightOff && !admitted)
    {
        let records = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                ..Default::default()
            })
            .await?
            .into_inner();
        serde_json::from_str(&records.payload_json)?
    } else {
        Vec::new()
    };
    if goal == LightOff && !admitted {
        assert!(records.is_empty(), "{label}");
    }
    let receipts = receipts(&mut h).await?;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut tts = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;

    let mut reads = 0;
    while let Ok(mode) = modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    assert_eq!(reads, 1 + usize::from(follow), "{label}");
    assert!(tts.try_recv().is_err());
    let calls = ha.received_requests().await.ok_or("no transport ledger")?;
    let mut posts = Vec::new();
    let mut model = 0;
    for call in &calls {
        if call.method.as_str() == "POST" && call.url.path() == MODEL {
            model += 1;
            continue;
        }
        assert!(house::expected_transport(call));
        if call.method.as_str() == "POST" {
            posts.push(json!([call.url.path(), call.body_json::<Value>()?]));
        }
    }
    let tails = tails.lock().await;
    assert!(
        tails
            .iter()
            .all(|r| r.utterance_id == TRIAL && r.room_id == "escritorio" && r.capture_epoch == 7)
    );
    eprintln!(
        "{} {label} wake={} admitted={admitted} path={} reason={} tails={} model={model} posts={} receipts={} repeat={}",
        if goal == LightOff { "AI8" } else { "AI7" },
        if follow { 0.0 } else { signal.wake },
        turn["path"],
        turn["reason"],
        tails.len(),
        posts.len(),
        receipts.len(),
        spoken.as_deref() == Some(REPEAT)
    );
    let plan = match expect {
        Expect::Plan(g) => g.plan(),
        Expect::Proposal => LightOn.plan(),
        _ => None,
    };
    assert_eq!(
        posts,
        plan.as_ref().map(Plan::posts).unwrap_or_default(),
        "{label}"
    );
    assert_eq!(receipts.len(), usize::from(plan.is_some()), "{label}");
    house::check_with(&snapshot, &state, goal, plan.is_some(), virtual_room)?;
    if let Some(initial) = initial {
        authority::compare_lamp(&initial, &snapshot, expect == Expect::Proposal);
    }
    if let Some(plan) = plan {
        plan.check_receipt(&receipts[0]);
        if goal == RoomOn {
            assert_eq!(precedes_observation(&calls, LAMP, EFFECT), Some(false));
        }
    }
    check_verdict(
        expect,
        &turn,
        spoken.as_deref(),
        tails.len(),
        model,
        &records,
    );
    Ok(())
}

#[tokio::test]
async fn accent_does_not_change_the_room_wake_floor() -> Result {
    for (label, text) in [("plain", PLAIN), ("accent", ACCENT)] {
        for (wake, expect) in [
            (LOW.wake, Expect::Repeat),
            (0.50_f32.next_down(), Expect::Repeat),
            (0.50, Expect::Plan(RoomOn)),
        ] {
            trial(label, text, Signal { wake, ..LOW }, Input::Primary, expect).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_high_score_cannot_turn_an_infinitive_into_a_room_imperative() -> Result {
    for (label, text, expect) in [
        ("infinitive", INFINITIVE, Expect::Repeat),
        (
            "bare_infinitive",
            INFINITIVE.trim_end_matches('.'),
            Expect::Repeat,
        ),
        (
            "bare_imperative",
            ACCENT.trim_end_matches('.'),
            Expect::Plan(RoomOn),
        ),
        ("plain", PLAIN, Expect::Plan(RoomOn)),
        ("accent", ACCENT, Expect::Plan(RoomOn)),
        (
            "tuteo",
            "Nexa, enciende el escritorio.",
            Expect::Plan(RoomOn),
        ),
        (
            "plural",
            "Nexa, encendé las luces del escritorio.",
            Expect::Plan(LightOn),
        ),
    ] {
        trial(label, text, HIGH, Input::Primary, expect).await?;
    }
    Ok(())
}

#[tokio::test]
async fn agreement_never_supplies_an_imperative_or_disarms_a_veto() -> Result {
    trial("low_pair", PLAIN, LOW, Input::Shadow(ACCENT), UNVERIFIED).await?;
    for (label, text, other, expect) in [
        ("same", PLAIN, ACCENT, Expect::Plan(RoomOn)),
        ("two_infinitives", INFINITIVE, INFINITIVE, UNVERIFIED),
        ("missing", INFINITIVE, ACCENT, UNVERIFIED),
        ("inverse", ACCENT, INFINITIVE, UNVERIFIED),
        ("rival", ACCENT, "Nexa, apagá el escritorio.", UNVERIFIED),
        (
            "question",
            ACCENT,
            "Nexa, ¿encendé el escritorio?",
            Expect::Silent("conflicting_action_evidence"),
        ),
    ] {
        trial(label, text, HIGH, Input::Shadow(other), expect).await?;
    }
    Ok(())
}

#[tokio::test]
async fn quoted_withdrawn_or_uncertain_room_speech_is_not_an_order() -> Result {
    for (label, text) in [
        ("title", "Nexa, el título es «Encendé el escritorio»."),
        ("dictation", "Nexa, escribí «encendé el escritorio»."),
        ("question", "Nexa, ¿encender el escritorio?"),
    ] {
        trial(label, text, HIGH, Input::Primary, Expect::Decline).await?;
    }
    trial(
        "withdrawn",
        "Nexa, encendé el escritorio. Mejor no.",
        HIGH,
        Input::Primary,
        Expect::Withdrawn,
    )
    .await?;
    trial(
        "negative",
        "Nexa, no enciendas el escritorio.",
        HIGH,
        Input::Primary,
        Expect::NoChange,
    )
    .await
}

#[tokio::test]
async fn more_speech_vetoes_both_the_effect_and_the_repeat_prompt() -> Result {
    for text in [PLAIN, INFINITIVE] {
        trial(
            "tail",
            text,
            HIGH,
            Input::Continued,
            Expect::Silent("speech_continued"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_real_clock_followup_is_not_a_new_room_wake() -> Result {
    trial("time", "Qué hora es", HIGH, Input::FollowUp, Expect::Clock).await?;
    trial("follow", PLAIN, HIGH, Input::FollowUp, UNVERIFIED).await
}

#[path = "ba26.rs"]
mod ba26;
#[path = "ba31.rs"]
mod ba31;

#[path = "room_on/vocative.rs"]
mod vocative;
