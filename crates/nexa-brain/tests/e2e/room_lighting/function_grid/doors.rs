//! FT56-D2. A fresh, authorized house per single utterance. The additional
//! wake path is configured in the source room of each independent trial.
use super::*;
use tokio::sync::mpsc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    Answered,
    Repeat,
    ColorVeto,
    Outside,
    Conflict,
}

use Outcome::*;

const DESK: &str = "escritorio";
// F51 order. In particular a request lacking an HVAC mode or a scene
// must produce the expected clarification, never an invented action.
const REQUESTS: [(Goal, &str, &str); 12] = [
    (LightOn, "prendé la luz.", "prende la luz"),
    (LightOff, "apagá la luz.", "apaga la luz"),
    (RoomOn, "prendé el escritorio.", "prende el escritorio"),
    (RoomOff, "apagá el escritorio.", "apaga el escritorio"),
    (RoomOn, "encendé el escritorio.", "encende el escritorio"),
    (Yellow, "poné la luz amarilla.", "pone la luz amarilla"),
    (
        Dim,
        "poné la luz al 40 por ciento.",
        "pone la luz al 40 por ciento",
    ),
    (
        State,
        "¿cómo está la luz del escritorio?",
        "como esta la luz del escritorio",
    ),
    (Time, "¿qué hora es?", "que hora es"),
    (Weather, "¿qué temperatura hace?", "que temperatura hace"),
    (AskMode, "prendé el aire.", "prende el aire"),
    (AskScene, "activá una escena.", "activa una escena"),
];

#[derive(Clone, Copy)]
struct Evidence {
    wake: f32,
    logprob: f32,
    silence: f32,
    uncontested: bool,
    ambiguous: bool,
}

async fn measure(
    label: &str,
    goal: Goal,
    room: &str,
    first: &str,
    second: Option<&str>,
    wake: f32,
) -> Result<Outcome> {
    let evidence = Evidence {
        wake,
        logprob: -0.10,
        silence: 0.01,
        uncontested: true,
        ambiguous: false,
    };
    measure_with(label, goal, room, first, second, evidence).await
}

async fn measure_with(
    label: &str,
    goal: Goal,
    room: &str,
    first: &str,
    second: Option<&str>,
    evidence: Evidence,
) -> Result<Outcome> {
    let (mut h, ha, state) = house::setup_with(goal, |cfg| {
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: room.into(),
            verifier_model: "stt/verifier".into(),
        });
    })
    .await?;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    let kind = if second.is_some() {
        Kind::MultiRateWake
    } else {
        Kind::Command
    };
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: room.into(),
            kind: kind.into(),
            wake_score: evidence.wake,
            rms: 0.08,
            capture_epoch: 7,
            uncontested_wake: evidence.uncontested,
            ambiguous_source: evidence.ambiguous,
            parakeet_shadow_text: second.unwrap_or_default().into(),
            parakeet_latency_ms: if second.is_some() { 80 } else { 0 },
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: first.into(),
            avg_logprob: evidence.logprob,
            no_speech_prob: evidence.silence,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let observed = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(observed.room_id, room);
    let turn: Value = serde_json::from_str(&observed.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    if admitted {
        let frames = h.playback().await?;
        assert!(frames.iter().any(|c| !c.pcm_f32le.is_empty()));
        assert!(frames.iter().all(|c| c.zone_id == format!("zone_{room}")));
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(tts.room_id, room);
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
    }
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
    let tail_log = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let mut reads = 0;
    while let Ok(mode) = modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    let tails = tail_log.lock().await;
    let answer = spoken.try_recv().ok();
    let requests = ha.received_requests().await.ok_or("missing request log")?;
    // Both model URLs share this server. A rejected route may carry the
    // slow path label, but none of these cases may actually call a model.
    assert!(requests.iter().all(house::expected_transport), "{label}");
    let posts = requests
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| {
            r.body_json::<Value>()
                .map(|body| json!([r.url.path(), body]))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let query = matches!(goal, State | Time | Weather);
    let outcome = match (second, admitted) {
        (Some(_), true) => {
            assert_eq!(turn["multi_rate_gate"], "matched");
            let reason = if query {
                "verified_multi_rate_query"
            } else {
                "verified_multi_rate_wake"
            };
            assert_eq!(turn["reason"], reason, "{label}");
            Answered
        }
        (Some(_), false) => {
            assert_eq!(turn["reason"], "unverified_multi_rate_wake", "{label}");
            match turn["multi_rate_gate"].as_str() {
                Some("tokens_disagree") => Conflict,
                Some("outside_pattern") => Outside,
                _ => return Err(format!("unexpected secondary rejection {label}").into()),
            }
        }
        (None, false) => {
            assert_eq!(goal, Yellow);
            assert_eq!(turn["reason"], "unverified_light_color", "{label}");
            ColorVeto
        }
        (None, true) if turn["reason"] == "weak_named_fragment" => {
            assert!(matches!(goal, RoomOn | RoomOff));
            Repeat
        }
        (None, true) => Answered,
    };
    if admitted {
        assert_eq!(turn["path"], goal.path(), "{label}");
    }
    let fulfilled = outcome == Answered;
    let reply = match outcome {
        Answered => Some(goal.reply()),
        Repeat => Some("No entendí bien. Repetí mi nombre y el pedido."),
        _ => None,
    };
    assert_eq!(answer.as_deref(), reply, "{label}");
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    assert_eq!(reads, 1, "{label}");
    assert_eq!(tails.len(), usize::from(admitted && !query), "{label}");
    assert!(
        tails
            .iter()
            .all(|t| t.utterance_id == ID && t.room_id == room && t.capture_epoch == 7)
    );
    let plan = goal.plan().filter(|_| fulfilled);
    assert_eq!(
        posts,
        plan.as_ref().map(Plan::posts).unwrap_or_default(),
        "{label}"
    );
    assert_eq!(receipts.len(), usize::from(plan.is_some()), "{label}");
    if let Some(plan) = plan {
        plan.check_receipt(&receipts[0]);
        match goal {
            RoomOn => assert_eq!(precedes_observation(&requests, LAMP, EFFECT), Some(false)),
            RoomOff => assert_eq!(precedes_observation(&requests, EFFECT, LAMP), Some(false)),
            _ => (),
        }
    }
    house::check(&snapshot, &state, goal, fulfilled)?;
    eprintln!(
        "FT56D2 {label} {room} {kind:?} {outcome:?} route={} reason={} gate={} tails={} posts={} receipts={}",
        turn["path"],
        turn["reason"],
        turn["multi_rate_gate"],
        tails.len(),
        posts.len(),
        receipts.len()
    );
    Ok(outcome)
}

fn local(goal: Goal) -> &'static str {
    // Hold F08 local here. The next test varies just its source.
    if goal == State { DESK } else { goal.source() }
}

#[tokio::test]
async fn first_attempt_with_or_without_accents_and_punctuation() -> Result {
    for (n, (goal, body, words)) in REQUESTS.into_iter().enumerate() {
        let exact = format!("Nexa, {body}");
        let plain = format!("Nexa {words}");
        for (style, first, second) in [
            ("direct", &exact, None),
            ("plain", &plain, None),
            ("equal", &exact, Some(exact.as_str())),
            ("mixed", &exact, Some(plain.as_str())),
            ("reverse", &plain, Some(exact.as_str())),
        ] {
            let label = format!("f{:02}.{style}", n + 1);
            let expected = if second.is_some() && matches!(goal, Dim | AskMode | AskScene) {
                Outside
            } else {
                Answered
            };
            assert_eq!(
                measure(&label, goal, local(goal), first, second, 0.80).await?,
                expected,
                "{label}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn an_explicit_target_is_distinct_from_the_wake_room() -> Result {
    // The desk lamp starts on. The living lamp starts off. A named light
    // request must not run the whole desk plan or speak in the target room.
    for room in ["cocina", "hall", "living", "escritorio"] {
        for (goal, first, second) in [
            (
                State,
                "Nexa, ¿cómo está la luz del escritorio?",
                "Nexa como esta la luz del escritorio",
            ),
            (
                LightOff,
                "Nexa, apagá la luz del escritorio.",
                "Nexa apaga la luz del escritorio",
            ),
        ] {
            let label = format!("source.{room}.{goal:?}");
            assert_eq!(
                measure(&label, goal, room, first, None, 0.80).await?,
                Answered
            );
            let expected = if room == DESK { Answered } else { Outside };
            assert_eq!(
                measure(&label, goal, room, first, Some(second), 0.80).await?,
                expected
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn secondary_is_not_permission_to_change_words_or_remove_a_quote() -> Result {
    for (n, (number, shadow, expected)) in [
        (1, "Nexa, apagá la luz.", Conflict),
        (2, "Nexa, no apagues la luz.", Conflict),
        (2, "Nexa, «apagá la luz».", Outside),
        (2, "Nexa, apagá la luz?", Outside),
        (2, "Nexa, apagó la luz.", Conflict),
        (2, "Nexa, pagá la luz.", Conflict),
        (2, "Nexa, apagá la luz, mejor no.", Conflict),
        (2, "Nexo, apagá la luz.", Conflict),
        (3, "Nexa, prendé la luz del escritorio.", Conflict),
        (4, "Nexa, apagá el escritorio?", Outside),
        (4, "Nexa, apagá el living.", Conflict),
        (6, "Nexa, poné la luz azul.", Conflict),
        (8, "Nexa, ¿cómo está la luz del living?", Conflict),
        (10, "Nexa, ¿qué temperatura hizo?", Conflict),
    ]
    .into_iter()
    .enumerate()
    {
        let (goal, body, _) = REQUESTS[number - 1];
        let label = format!("conflict.{n}");
        let first = format!("Nexa, {body}");
        assert_eq!(
            measure(&label, goal, local(goal), &first, Some(shadow), 0.80).await?,
            expected,
            "{label}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn even_identical_color_reads_do_not_lower_the_local_floor() -> Result {
    for (index, text) in ["Nexa, poné la luz azul.", "Nexa, poné la luz amarilla."]
        .into_iter()
        .enumerate()
    {
        for (shadow, expected) in [(None, ColorVeto), (Some(text), Outside)] {
            assert_eq!(
                measure(
                    &format!("color.weak.{index}"),
                    Yellow,
                    "living",
                    text,
                    shadow,
                    0.59
                )
                .await?,
                expected
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn observe_desk_and_rgb_boundaries_without_promoting_a_repeat() -> Result {
    // Only the wake separator changes. Both the exact simulated service
    // calls and the matching receipts are required for each rendering.
    for (n, (goal, body, _)) in REQUESTS.into_iter().enumerate().skip(2).take(4) {
        let exact = format!("Nexa, {body}");
        for (style, alt) in [
            ("period", format!("Nexa. {body}")),
            ("ellipsis", format!("Nexa… {body}")),
            ("dots", format!("Nexa... {body}")),
            ("call", format!("Nexa? {body}")),
            ("question", format!("¿Nexa? {body}")),
            ("exclaim", format!("¡Nexa, {}!", body.trim_end_matches('.'))),
        ] {
            for (side, first, second) in [
                ("direct", &alt, None),
                ("both", &alt, Some(alt.as_str())),
                ("first", &alt, Some(exact.as_str())),
                ("second", &exact, Some(alt.as_str())),
            ] {
                let label = format!("f{:02}.{style}.{side}", n + 1);
                let actual = measure(&label, goal, local(goal), first, second, 0.80).await?;
                assert_eq!(actual, Answered, "{label}");
            }
        }
    }
    Ok(())
}

#[path = "vf106.rs"]
mod vf106;

#[path = "vf258.rs"]
mod vf258;
