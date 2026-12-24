//! BA18. Exact text on the same direct primary path as F51. Each half has
//! its own synthetic home, consent and initial state. No earlier turn can
//! disambiguate a location, lend a permit or leave a device at its target.
use super::*;

#[path = "rioplatense/desk_request.rs"]
mod desk_request;

#[path = "rioplatense/evidence.rs"]
mod evidence;
use evidence::Evidence;

const TRIAL: &str = "ba18";

// Run each control independently, even when the corresponding request fails.
// Reuse F51's plans and house, but measure model fallbacks before asserting
// that the new request was handled locally. Keep the two reports separate.
macro_rules! pair {
    ($id:ident, $goal:ident, $request:literal, $control:literal) => {
        mod $id {
            use super::*;

            pub(super) const PHRASE: (Goal, &str) = ($goal, $request);

            #[tokio::test]
            async fn request() -> Result {
                trial(
                    stringify!($id),
                    PHRASE.0,
                    PHRASE.1,
                    true,
                    Evidence::Reference,
                )
                .await
            }

            #[tokio::test]
            async fn control() -> Result {
                trial(stringify!($id), $goal, $control, false, Evidence::Reference).await
            }
        }
    };
}

pair!(
    local_modal,
    LightOff,
    "Nexa, ¿me podés apagar la luz?",
    "Nexa, ¿me podés apagar la luz? Mejor no."
);
pair!(
    local_beneficiary,
    LightOn,
    "Nexa, ¿me prendés la luz, por favor?",
    "Nexa, ¿me prendés la luz, Alexa, por favor?"
);

// Same microphone, verb and tense. In the first case Cosmos must stay off.
// In the second, its POST must follow observation of the entire light group.
pair!(
    named_lamp_now,
    LightOn,
    "Nexa, encendeme la luz del escritorio ahora.",
    "Nexa, no me enciendas la luz del escritorio ahora."
);
pair!(
    whole_room_now,
    RoomOn,
    "Nexa, encendeme el escritorio ahora.",
    "Nexa, ayer te dije «encendeme el escritorio ahora»."
);
pair!(
    whole_room_thanks,
    RoomOff,
    "Nexa, apagame el escritorio, gracias.",
    "Nexa, apagame el escritorio, gracias. No, cancelá."
);

// A blue RGB lamp starts at 100%. Neither a bare turn_on nor a white
// temperature change is evidence of the requested yellow or percentage.
// Keep the simple forms paired with the beneficiary forms below. A
// dative pronoun is the only grammatical difference within each pair.
pair!(
    color_plain,
    Yellow,
    "Nexa, cambiá la luz a amarillo.",
    "Nexa, ayer cambié la luz a amarillo."
);
pair!(
    color_beneficiary,
    Yellow,
    "Nexa, cambiame la luz a amarillo.",
    "Nexa, no me cambies la luz a amarillo."
);
pair!(
    color_here,
    Yellow,
    "Nexa, poné la luz de acá de color amarillo.",
    "Nexa, poné la luz de acá de color amarillo. No, mejor no."
);
pair!(
    color_noun,
    Yellow,
    "Nexa, cambiá el color de la luz a amarillo.",
    "Nexa, el título es «Cambiá el color de la luz a amarillo»."
);
pair!(
    brightness_plain,
    Dim,
    "Nexa, bajá el brillo de la luz al cuarenta por ciento.",
    "Nexa, me dijeron «bajá el brillo de la luz al cuarenta por ciento»."
);
pair!(
    brightness_beneficiary,
    Dim,
    "Nexa, bajame el brillo de la luz al cuarenta por ciento.",
    "Nexa, no me bajes el brillo de la luz al cuarenta por ciento."
);
pair!(
    brightness_leave,
    Dim,
    "Nexa, dejame la luz al 40%.",
    "Nexa, dejame la luz al 40%. No, mejor no."
);
pair!(
    brightness_first,
    Dim,
    "Nexa, poneme al cuarenta por ciento el brillo de la luz.",
    "Nexa, poneme al cuarenta por ciento el brillo de la luz. No, mejor no."
);

// A question heard in the living room (OFF) explicitly identifies the desk
// lamp (ON). A fallback to the local microphone gives the wrong answer.
pair!(
    state_modal,
    State,
    "Nexa, ¿me podés decir si quedó prendida la luz del escritorio?",
    "Nexa, ¿me podés decir si quedó prendida la luz del escritorio, Siri?"
);
pair!(
    state_beneficiary,
    State,
    "Nexa, ¿me decís cómo quedó la luz del escritorio?",
    "Nexa, ¿me decís cómo quedó la luz del escritorio, Google, por favor?"
);

#[tokio::test]
async fn color_here_needs_exact_local_evidence_in_every_rendering() -> Result {
    for (id, phrase) in [
        ("plain", "Nexa pone la luz de aca en amarillo."),
        ("here", "Nexa, poneme las luces de aquí de color amarillo."),
        ("period", "Nexa. Poné la luz de aquí en color amarillo."),
    ] {
        trial(id, Yellow, phrase, true, Evidence::AtFloor).await?;
    }
    let phrase = color_here::PHRASE.1;
    for (id, evidence) in [
        ("low", Evidence::BelowFloor),
        ("delay", Evidence::Attempted),
        ("same", Evidence::Same),
        ("parent", Evidence::HasParent),
    ] {
        trial(id, Yellow, phrase, false, evidence).await?;
    }
    for (id, phrase) in [
        ("other", "Nexa, poné la luz de allá de color amarillo."),
        (
            "later",
            "Nexa, poné la luz de acá de color amarillo mañana.",
        ),
        ("name", "Alexa, poné la luz de acá en amarillo."),
        ("room", "Nexa, poné la luz del hall de acá en amarillo."),
        ("either", "Nexa, poné la luz de acá o del hall en amarillo."),
        ("report", "Nexa, dijo «poné la luz de acá en amarillo»."),
        ("no", "Nexa, no pongas la luz de acá de color amarillo."),
        ("both", "Nexa, poné la luz de acá en amarillo o azul."),
        ("black", "Nexa, poné la luz de acá de color negro."),
    ] {
        trial(id, Yellow, phrase, false, Evidence::Reference).await?;
    }
    Ok(())
}

async fn trial(label: &str, goal: Goal, text: &str, request: bool, evidence: Evidence) -> Result {
    let (mut h, ha, state) = house::setup_with(goal, |cfg| evidence.configure(goal, cfg)).await?;
    let virtual_room = match evidence {
        Evidence::Shared => false,
        Evidence::NoGrant if matches!(goal, LightOn | LightOff) => false,
        _ => true,
    };
    assert_eq!(
        h.config.ha_controls.lighting_for("escritorio").is_some(),
        virtual_room
    );
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(TRIAL, v1::CommandTailState::Quiet).await;
    let mut packet = v1::AudioUtterance {
        utterance_id: TRIAL.into(),
        room_id: goal.source().into(),
        kind: Kind::Command.into(),
        wake_score: 0.80,
        rms: 0.08,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    };
    let mut read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    evidence.perturb(&mut packet, &mut read);
    h.capture_scripted(packet, 32_000, vec![read]).await?;
    let row = event(&mut events, Event::Turn, TRIAL).await?;
    assert_eq!(row.room_id, goal.source());
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    // This is the privileged live event stream, not a public projection.
    // A refusal must always remain opaque. An ordinary accepted turn may
    // contain its own preview. Never include either field in BA18 output.
    if !admitted {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    } else if !turn["transcript"].is_null() {
        assert!(turn["transcript"].as_str() == Some(text));
    }
    if admitted {
        let frames = h.playback().await?;
        let zone = format!("zone_{}", goal.source());
        assert!(frames.iter().any(|c| !c.pcm_f32le.is_empty()));
        assert!(frames.iter().all(|c| c.zone_id == zone));
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, TRIAL).await?;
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
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let tail_log = h.tail.requests.clone();
    drop(events);
    h.stop().await?;

    let mut commands = 0;
    while let Ok(mode) = modes.try_recv() {
        commands += usize::from(mode == SttMode::Command);
    }
    // The same loopback double receives all model and HA calls. A refusal or
    // a conversation about a title need not use the same path as a denial.
    let requests = ha.received_requests().await.ok_or("missing request log")?;
    let mut posts = Vec::new();
    let mut model = 0;
    for r in &requests {
        if r.method.as_str() == "POST" && r.url.path() == "/fast/v1/chat/completions" {
            model += 1;
            continue;
        }
        assert!(house::expected_transport(r), "{label}");
        if r.method.as_str() == "POST" {
            let body = r.body_json::<Value>()?;
            posts.push(json!([r.url.path(), body]));
        }
    }
    let tails = tail_log.lock().await.len();
    let mut answers = Vec::new();
    while let Ok(answer) = spoken.try_recv() {
        answers.push(answer);
    }
    let matches_goal = answers.iter().any(|s| s == goal.reply());
    eprintln!(
        "BA18 {}",
        json!({"case":label, "request":request, "reads":commands, "admitted":admitted,
               "path":turn["path"], "reason":turn["reason"], "tails":tails, "model":model,
               "posts":posts.len(), "receipts":receipts.len(), "goal_reply":matches_goal,
               "status":receipts.first().map(|r| &r.status)})
    );
    assert_eq!(commands, 1, "{label}");
    let plan = if request { goal.plan() } else { None };
    let expected = plan.as_ref().map(Plan::posts).unwrap_or_default();
    assert_eq!(posts, expected, "{label}");
    assert_eq!(receipts.len(), usize::from(plan.is_some()), "{label}");
    if let Some(plan) = plan {
        plan.check_receipt(&receipts[0]);
        let order = match goal {
            RoomOn => Some((LAMP, EFFECT)),
            RoomOff => Some((EFFECT, LAMP)),
            _ => None,
        };
        if let Some((before, after)) = order {
            assert_eq!(
                precedes_observation(&requests, before, after),
                Some(false),
                "{label}"
            );
        }
    }
    house::check_with(&snapshot, &state, goal, request, virtual_room)?;
    if request {
        assert_eq!(model, 0, "{label}");
        assert_eq!(tails, usize::from(goal != State), "{label}");
        assert!(admitted && matches_goal, "{label}");
        assert_eq!(answers.len(), 1, "{label}");
        assert_eq!(turn["path"], goal.path(), "{label}");
    } else {
        assert!(!matches_goal, "{label}");
        if goal == State {
            assert!(
                !answers.iter().any(|s| s == "La luz está apagada."),
                "{label}"
            );
        }
    }
    Ok(())
}

#[path = "rioplatense/medial_courtesy.rs"]
mod medial_courtesy;

#[path = "rioplatense/medial_evidence.rs"]
mod medial_evidence;

#[path = "rioplatense/medial_adversarial.rs"]
mod medial_adversarial;
