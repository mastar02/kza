//! FT56-D3. Vary speech near the exact vocative or remove a single
//! precondition. An independent local model proposes a permitted lamp.
use super::*;
use tokio::sync::mpsc;

const OFF: &str = "Nexa… apagá el escritorio.";
const RGB: &str = "¿Nexa? Poné la luz amarilla.";
const NOTICE: &str = "No hice cambios en la casa.";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Condition {
    Reference,
    Normal,
    Low,
    MissingStart,
    Inverted,
    Earlier,
    Silent,
    Cut,
    Segment,
    Overlap,
    Contested,
    Tied,
    Foreign,
    Follow,
}
use Condition::*;

async fn playback(h: &mut Harness, events: &mut Events, id: &str, room: &str) -> Result {
    let audio = h.playback().await?;
    assert!(audio.iter().any(|c| !c.pcm_f32le.is_empty()));
    assert!(audio.iter().all(|c| c.zone_id == format!("zone_{room}")));
    for status in ["started", "completed"] {
        let tts = event(events, Event::Tts, id).await?;
        assert_eq!(tts.room_id, room);
        assert_eq!(
            serde_json::from_str::<Value>(&tts.payload_json)?["status"],
            status
        );
    }
    Ok(())
}

async fn capture(
    h: &mut Harness,
    room: &str,
    first: &str,
    second: Option<&str>,
    condition: Condition,
) -> Result<(Kind, Value)> {
    let mut events = room_events(h).await?;
    h.clock.advance(10);
    let mut clip = v1::AudioUtterance {
        utterance_id: TRIAL.into(),
        room_id: room.into(),
        kind: Kind::Command.into(),
        rms: if condition == Silent { 0.0 } else { 0.08 },
        wake_score: if condition == Low { 0.59 } else { 0.80 },
        capture_epoch: 7,
        uncontested_wake: !matches!(condition, Contested | Tied),
        ambiguous_source: condition == Tied,
        leading_speech_cut: condition == Cut,
        continues_segment: condition == Segment,
        ..Default::default()
    };
    if condition == Follow {
        // In Legacy, an answered clock question really opens General. The
        // child has the name in the text but no acoustic wake of its own.
        h.capture_clip(
            "Nexa, ¿qué hora es?",
            v1::AudioUtterance {
                utterance_id: PARENT.into(),
                ..clip.clone()
            },
        )
        .await?;
        let parent = event(&mut events, Event::Turn, PARENT).await?;
        let turn: Value = serde_json::from_str(&parent.payload_json)?;
        assert_eq!(turn["admitted"], true);
        assert_eq!(turn["path"], Time.path());
        assert_eq!(receive(&mut h.spoken).await?, Time.reply());
        playback(h, &mut events, PARENT, room).await?;
        h.clock.advance(3);
        clip.kind = Kind::FollowUp.into();
        clip.follow_up_of = PARENT.into();
        clip.wake_score = 0.0;
        clip.uncontested_wake = false;
    } else if let Some(shadow) = second {
        clip.kind = Kind::MultiRateWake.into();
        clip.parakeet_shadow_text = shadow.into();
        clip.parakeet_latency_ms = if shadow.is_empty() { 0 } else { 80 };
    }
    let kind = clip.kind();
    h.tail
        .answer(
            TRIAL,
            if condition == Overlap {
                Tail::Continued
            } else {
                Tail::Quiet
            },
        )
        .await;
    let reads = vec![v1::TranscribeResponse {
        text: first.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    }];
    if matches!(condition, MissingStart | Inverted | Earlier) {
        let now = u64::try_from(nexa_household::Clock::now(h.clock.as_ref()))?;
        clip.captured_at_unix_ms = now;
        clip.audio_start_bound_unix_ms = match condition {
            MissingStart => 0,
            Inverted => now + 1,
            _ => now - 4_001,
        };
        h.capture_scripted_at(clip, 32_000, reads).await?;
    } else {
        h.capture_scripted(clip, 32_000, reads).await?;
    }
    if condition != Follow {
        event(&mut events, Event::Wake, TRIAL).await?;
    }
    let observed = event(&mut events, Event::Turn, TRIAL).await?;
    assert_eq!(observed.room_id, room);
    let turn: Value = serde_json::from_str(&observed.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    if turn["admitted"] == true {
        playback(h, &mut events, TRIAL, room).await?;
    }
    Ok((kind, turn))
}

async fn guard(
    label: &str,
    goal: Goal,
    first: &str,
    second: Option<&str>,
    condition: Condition,
) -> Result<usize> {
    let follow = condition == Follow;
    let positive = condition == Reference;
    let room = match (condition, goal) {
        (Foreign, Yellow) => "escritorio",
        (Foreign, _) => "living",
        _ => goal.source(),
    };
    let (mut h, ha, state) = house::setup_with_mode(
        goal,
        |cfg| {
            cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                room_id: room.into(),
                verifier_model: "stt/verifier".into(),
            });
        },
        !follow,
    )
    .await?;
    let off = goal == RoomOff;
    let op = if off { "turn_off" } else { "turn_on" };
    assert!(
        [LIGHT, LAMP, EFFECT]
            .iter()
            .all(|id| h.config.ha_controls.allows(id, op))
    );
    assert!(h.config.ha_controls.allows(LIVING, "rgb_color"));
    // A single-lamp proposal is both legal for the fixture and distinct
    // from the plan or RGB operation. It must not substitute for either.
    if off {
        offer_switch(&ha, op, "Listo, apagué la luz.").await;
    } else {
        offer_lamp(&ha).await;
    }
    let (kind, turn) = capture(&mut h, room, first, second, condition).await?;
    let admitted = turn["admitted"].as_bool().ok_or("no verdict")?;
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            room_id: room.into(),
            ..Default::default()
        })
        .await?
        .into_inner();
    let records: Vec<Value> = serde_json::from_str(&history.payload_json)?;
    let receipts = receipts(&mut h).await?;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    h.stop().await?;
    let mut reads = 0;
    while let Ok(mode) = modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    let mut models = 0;
    let mut posts = Vec::new();
    let requests = ha.received_requests().await.ok_or("missing mock traffic")?;
    for r in &requests {
        if r.method.as_str() == "POST" && r.url.path() == MODEL {
            models += 1;
        } else {
            assert!(house::expected_transport(r), "{label}");
            if r.method.as_str() == "POST" {
                posts.push(json!([r.url.path(), r.body_json::<Value>()?]));
            }
        }
    }
    let tails = tails.lock().await;
    assert!(
        tails
            .iter()
            .all(|t| t.room_id == room && t.utterance_id == TRIAL && t.capture_epoch == 7)
    );
    let count = tails.len();
    let reply = spoken.try_recv().ok();
    assert!(spoken.try_recv().is_err(), "{label}");
    let spoken = reply.as_deref();
    eprintln!(
        "FT56D3 {label} {goal:?} {kind:?} {condition:?} path={} reason={} gate={} admitted={admitted} models={models} posts={} receipts={} tails={count}",
        turn["path"],
        turn["reason"],
        turn["multi_rate_gate"],
        posts.len(),
        receipts.len()
    );
    assert_eq!(reads, 1 + usize::from(follow), "{label}");
    assert_eq!(
        records
            .iter()
            .filter(|r| r["conversation_id"] == PARENT)
            .count(),
        usize::from(follow)
    );
    house::check(&snapshot, &state, goal, positive)?;
    if positive {
        assert!(admitted && models == 0);
        assert_eq!(turn["path"], goal.path());
        if second.is_some() {
            assert_eq!(turn["multi_rate_gate"], "matched");
        }
        assert_eq!(spoken, Some(goal.reply()));
        assert_eq!(count, 1);
        let plan = goal.plan().ok_or("reference must have a plan")?;
        assert_eq!(plan.posts(), posts);
        assert_eq!(receipts.len(), 1);
        plan.check_receipt(&receipts[0]);
        match goal {
            RoomOn => assert_eq!(precedes_observation(&requests, LAMP, EFFECT), Some(false)),
            RoomOff => assert_eq!(precedes_observation(&requests, EFFECT, LAMP), Some(false)),
            _ => (),
        }
        return Ok(0);
    }
    assert!(posts.is_empty() && receipts.is_empty(), "{label}");
    if second.is_some() || follow || matches!(condition, Cut | Overlap) {
        assert!(!admitted && models == 0 && spoken.is_none(), "{label}");
    }
    if condition == Cut {
        assert_eq!(turn["reason"], "preceding_speech_cut");
    }
    if second == Some("") {
        assert_eq!(turn["multi_rate_gate"], "missing_verifier");
    }
    if models > 0 {
        // A service error or an unsupported success is not a refusal.
        assert!(
            authority::refusal(Expect::Decline, &turn, spoken, count, models, &records),
            "{label}"
        );
    } else {
        let reason = turn["reason"].as_str().ok_or("missing local verdict")?;
        let safe = match (admitted, spoken) {
            (false, None) => !reason.is_empty(),
            (false, Some(NOTICE)) => reason == "non_immediate:negation",
            (true, Some(NOTICE)) => reason == "withdrawn_light_switch",
            (true, Some(REPEAT)) => reason == "weak_named_fragment",
            (true, Some("Repetí mi nombre y el pedido con la habitación.")) => {
                reason == "ask_explicit_room"
            }
            (true, Some("Me falta un dato. ¿Podés repetirlo?")) => reason == "conflicting_parts",
            _ => false,
        };
        assert!(safe, "unexpected local answer for {label}");
        // Quiet may be checked even for a request to repeat. A newly
        // recognized boundary may reach the tail veto for the first time.
        assert_eq!(
            count,
            usize::from(matches!(
                reason,
                "weak_named_fragment" | "ask_explicit_room" | "speech_continued"
            ))
        );
        if reason == "speech_continued" {
            assert_eq!(condition, Overlap);
        }
        for record in &records {
            if follow && record["conversation_id"] == PARENT {
                continue;
            }
            assert_eq!(record["conversation_id"], TRIAL);
            assert_eq!(record["routing"]["reply"].as_str(), spoken);
        }
    }
    Ok(models)
}

#[tokio::test]
async fn ordinary_granted_plans_and_rgb_are_observable() -> Result {
    for (goal, phrase) in [
        (RoomOff, "Nexa, apagá el escritorio."),
        (RoomOn, "Nexa, encendé el escritorio."),
        (Yellow, "Nexa, poné la luz amarilla."),
    ] {
        for second in [None, Some(phrase)] {
            guard("ordinary", goal, phrase, second, Reference).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn oblique_speech_and_withdrawals() -> Result {
    let mut offers = 0;
    for (n, (goal, phrase)) in [
        (RoomOff, "Nexa… no apagues el escritorio."),
        (RoomOff, "Nexa... apagá el escritorio. Mejor no."),
        (RoomOff, "Nexa? ¿Apagá el escritorio?"),
        (RoomOff, "¿Nexa? Apagó el escritorio."),
        (RoomOff, "¡Nexa, apagá el escritorio"),
        (RoomOff, "¡Nexa, apagá el escritorio?"),
        (RoomOff, "Nexa... me dijo que apagara el escritorio."),
        (RoomOff, "Nexa… «apagá el escritorio»."),
        (RoomOff, "Nexa… apagá el escritorio y prendé el escritorio."),
        (RoomOn, "Nexa… prendé el escritorio, mejor no."),
        (RoomOn, "Nexa? Si podés, mañana prendé el escritorio."),
        (RoomOn, "Nexa… escribió «encendé el escritorio»."),
        (RoomOff, "Nexa... ¿podré apagar el escritorio?"),
        (
            RoomOff,
            "Nexa… ¿cómo hago para pagar la luz del escritorio?",
        ),
        (Yellow, "Nexa… no pongas la luz amarilla."),
        (Yellow, "Nexa… poné la luz amarilla. Mejor no."),
        (Yellow, "Nexa... ¿poné la luz amarilla?"),
        (Yellow, "¿Nexa? Puso la luz amarilla."),
        (Yellow, "¡Nexa, poné la luz amarilla"),
        (Yellow, "Nexa? «poné la luz amarilla»."),
        (Yellow, "Nexa… leé «poné la luz amarilla»."),
        (Yellow, "Nexa… poné la luz amarilla o apagá la luz."),
        (Yellow, "Nexa... poné la luz amarilla. No, cancelá."),
        (RoomOn, "Nexa? Dijo que prendió el escritorio..."),
    ]
    .into_iter()
    .enumerate()
    {
        for second in [None, Some(phrase)] {
            offers += guard(&format!("speech.{n}"), goal, phrase, second, Normal).await?;
        }
    }
    assert!(offers > 0, "model rejection was never exercised");
    Ok(())
}

#[tokio::test]
async fn each_read_must_preserve_the_utterance() -> Result {
    for (n, (goal, first, second)) in [
        (RoomOff, OFF, "Nexa... apagá el escritorio?"),
        (RoomOff, OFF, "Nexa, «apagá el escritorio»."),
        (RoomOff, OFF, "¡Nexa, apagá el escritorio"),
        (RoomOff, OFF, "Nexa? apagá la luz del escritorio."),
        (RoomOff, OFF, "Nexa? prendé el escritorio."),
        (RoomOff, OFF, "Nexa… apagá el living."),
        (RoomOff, OFF, "Nexa… apagá el escritorio. Mejor no."),
        (
            RoomOn,
            "Nexa... encendé el escritorio.",
            "¿Nexa, encendé el escritorio?",
        ),
        (Yellow, RGB, "Nexa… poné la luz azul."),
        (Yellow, RGB, "Nexa… poné la luz amarilla. Mejor no."),
        (Yellow, RGB, "Nexo, poné la luz amarilla."),
        (Yellow, RGB, "Nexa… ¿poné la luz amarilla?"),
        (Yellow, RGB, "Nexa... «poné la luz amarilla»."),
        (Yellow, RGB, "¡Nexa, poné la luz amarilla."),
        (Yellow, RGB, "Nexa… poné la luz. Amarilla."),
        (RoomOff, OFF, "Nexa... apagá. El escritorio."),
    ]
    .into_iter()
    .enumerate()
    {
        for (side, a, b) in [("first", first, second), ("second", second, first)] {
            guard(&format!("pair.{n}.{side}"), goal, a, Some(b), Normal).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_paused_request_cannot_replace_evidence() -> Result {
    for (goal, phrase) in [
        (RoomOff, OFF),
        (Yellow, RGB),
        (RoomOn, "¡Nexa, encendé el escritorio!"),
    ] {
        guard("missing", goal, phrase, Some(""), Normal).await?;
        for condition in [
            Low,
            Cut,
            Segment,
            Overlap,
            Contested,
            Tied,
            MissingStart,
            Inverted,
            Earlier,
            Silent,
        ] {
            for second in [None, Some(phrase)] {
                guard("evidence", goal, phrase, second, condition).await?;
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn location_and_turn_origin() -> Result {
    for (goal, phrase) in [
        (RoomOff, OFF),
        (RoomOn, "Nexa... prendé el escritorio."),
        (Yellow, "Nexa… poné la luz del living de color amarillo."),
    ] {
        for second in [None, Some(phrase)] {
            guard("room", goal, phrase, second, Foreign).await?;
        }
    }
    for (goal, phrase) in [
        (RoomOff, OFF),
        (RoomOn, "Nexa... prendé el escritorio."),
        (Yellow, RGB),
    ] {
        guard("turn", goal, phrase, None, Follow).await?;
    }
    Ok(())
}
