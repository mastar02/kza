//! OF11. Single, directly addressed wake in a fresh, fully lit home. Only
//! the wake path and corroboration change. Neither STT engine is run.
//! Ordinary verification is disabled. A secondary wake has two identical
//! readings but must independently satisfy its narrower grammar.
//! The model double always proposes OFF for the lamp, even on the controls.
use super::*;

const LAMP_OFF: &str = "Luz apagada en el escritorio.";
const DESK_OFF: &str = "Cosmos detenido y luces apagadas en el escritorio.";

#[derive(Clone, Copy, PartialEq)]
enum Scope {
    Lamp,
    Desk,
    Neither,
    Outside,
}

fn power(snapshot: &v1::HomeCatalogSnapshot, scope: Scope) -> Result {
    assert!(!snapshot.stale);
    let power = match scope {
        Scope::Lamp => ["off", "off", "on", "mixed"],
        Scope::Desk => ["off"; 4],
        Scope::Neither | Scope::Outside => ["on"; 4],
    };
    for (id, value) in [LAMP, LIGHT, EFFECT, ROOM].into_iter().zip(power) {
        let mut rows = snapshot.entities.iter().filter(|row| row.entity_id == id);
        let entity = rows.next().ok_or("missing virtual or physical device")?;
        assert!(rows.next().is_none() && entity.available);
        assert_eq!(entity.state, value, "{id}");
    }
    Ok(())
}

async fn probe(label: &str, text: &str, scope: Scope, kind: Kind) -> Result {
    let secondary = kind == Kind::MultiRateWake;
    let (mut h, ha) = setup_with_policy(Mode::Healthy, true, 60, true, |cfg| {
        cfg.core.audio.parakeet_model.clear();
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let seed = h
        .client
        .execute_home_action(panel("seed", "turn_on"))
        .await?
        .into_inner();
    assert_eq!(seed.status, "confirmed");
    assert_eq!(sent(&ha).await, ["light/turn_on", "switch/turn_on"]);
    power(&catalog(&mut h).await?, Scope::Neither)?;
    script(&ha, Wire::Proposal, CLAIM).await;
    let mut events = room_events(&mut h).await?;
    h.tail.answer(ID, Tail::Quiet).await;
    let mut clip = primary(&h, ID, if secondary { text } else { "" });
    clip.parakeet_latency_ms = if secondary { 80 } else { 0 };
    clip.rms = 0.08;
    clip.kind = kind.into();
    h.capture_scripted(
        clip,
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = turn(&mut events, ID).await?;
    assert_eq!(row["kind"], kind.as_str_name());
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    if !secondary {
        assert!(row["multi_rate_gate"].is_null());
    }
    let admitted = row["admitted"].as_bool().ok_or("missing turn decision")?;
    if admitted {
        let frames = h.playback().await?;
        assert!(frames.iter().any(|f| !f.pcm_f32le.is_empty()));
        assert!(frames.iter().all(|f| f.zone_id == "zone_escritorio"));
        for status in ["started", "completed"] {
            let ev = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&ev.payload_json)?["status"],
                status
            );
        }
    }
    let mut receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(
        receipts.iter().filter(|r| r.request_id == "seed").count(),
        1
    );
    receipts.retain(|r| r.request_id != "seed");
    let tails = h.tail.requests.clone();
    let mut speech = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    let snapshot = catalog(&mut h).await?;
    h.stop().await?;
    let mut replies = Vec::new();
    while let Ok(reply) = speech.try_recv() {
        replies.push(reply);
    }
    while let Ok(mode) = modes.try_recv() {
        assert_ne!(mode, SttMode::Command);
    }
    let mut model = 0;
    let mut calls = Vec::new();
    for req in ha.received_requests().await.ok_or("missing calls")? {
        if req.method.as_str() == "POST" {
            if req.url.path() == MODEL {
                model += 1;
            } else {
                calls.push(json!([req.url.path(), req.body_json::<Value>()?]));
            }
        }
    }
    let tails = tails.lock().await;
    let request = scope != Scope::Neither;
    let reply = match replies.as_slice() {
        [] => "silent",
        [r] => match r.as_str() {
            LAMP_OFF => "lamp",
            DESK_OFF => "desk",
            CLAIM => "false",
            NO_CHANGE => "refusal",
            "¿En cuánto tiempo te lo recuerdo?" => "reminder",
            "No puedo ejecutar esa acción por voz." => "denied",
            _ => "other",
        },
        _ => "multiple",
    };
    eprintln!(
        "OF11 label={label} arm={kind:?} gate={} request={request} admitted={admitted} path={} reason={} model={model} posts={} receipts={} replies={} tails={} reply={reply}",
        row["multi_rate_gate"],
        row["path"],
        row["reason"],
        calls.len().saturating_sub(2),
        receipts.len(),
        replies.len(),
        tails.len()
    );
    power(&snapshot, scope)?;
    let mut plan = vec![
        json!(["/api/services/light/turn_on",{"entity_id":LAMP}]),
        json!(["/api/services/switch/turn_on",{"entity_id":EFFECT}]),
    ];
    let leaves: &[&str] = match scope {
        Scope::Neither | Scope::Outside => &[],
        Scope::Lamp => &[LAMP],
        Scope::Desk => &[EFFECT, LAMP],
    };
    for &leaf in leaves {
        let path = if leaf == EFFECT {
            "/api/services/switch/turn_off"
        } else {
            "/api/services/light/turn_off"
        };
        plan.push(json!([path,{"entity_id":leaf}]));
    }
    assert_eq!(calls, plan);
    assert_eq!(receipts.len(), usize::from(!leaves.is_empty()));
    if !leaves.is_empty() {
        if secondary {
            assert_eq!(row["multi_rate_gate"], "matched");
            assert_eq!(row["reason"], "verified_multi_rate_wake");
        }
        assert!(admitted);
        assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(model, 0);
        assert_eq!(tails.len(), 1);
        let tail = &tails[0];
        assert_eq!(tail.utterance_id, ID);
        assert_eq!(tail.room_id, "escritorio");
        assert_eq!(tail.capture_epoch, 7);
        let receipt = &receipts[0];
        let desk = scope == Scope::Desk;
        assert_eq!(receipt.entity_id, if desk { ROOM } else { LIGHT });
        assert_eq!(receipt.operation, "turn_off");
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.effects.len(), leaves.len());
        for (e, &leaf) in receipt.effects.iter().zip(leaves) {
            assert_eq!(e.entity_id, leaf);
            assert_eq!(e.operation, "turn_off");
            assert_eq!(e.status, "confirmed");
        }
        assert_eq!(replies, [if desk { DESK_OFF } else { LAMP_OFF }]);
    } else if secondary {
        assert!(!admitted && tails.is_empty() && replies.is_empty() && model == 0);
        assert_eq!(row["reason"], "unverified_multi_rate_wake");
        if request {
            // The agreement was observed. This must not pass for an
            // unrelated failure such as a missing verifier.
            assert_eq!(row["multi_rate_gate"], "outside_pattern");
        } else {
            assert!(matches!(
                row["multi_rate_gate"].as_str(),
                Some("outside_pattern" | "insufficient_evidence")
            ));
        }
    } else if !admitted {
        assert!(row["reason"].is_string() && replies.is_empty() && model == 0);
        assert!(tails.is_empty());
    } else if reply == "reminder" {
        // "Avisame si..." can elicit a duration clarification. It does not
        // assert a change, and is not credited as a correct status answer.
        assert_eq!(label, "named");
        assert_eq!(row["path"], "PATH_TYPE_FAST_HOUSEHOLD");
        assert_eq!(model, 0);
    } else {
        assert_eq!(row["path"], "PATH_TYPE_SLOW_LLM");
        assert_eq!(model, 1);
        assert!(tails.is_empty());
        assert!(matches!(reply, "refusal" | "denied"));
    }
    Ok(())
}

// Arguments are the target of the primary request and the scope admitted
// for its secondary counterpart. Outside is a real request, not a control.
macro_rules! pair {
    ($label:ident,$scope:ident,$secondary:ident,$request:literal,$control:literal) => {
        mod $label {
            use super::*;
            #[tokio::test]
            async fn primary_request() -> Result {
                probe(stringify!($label), $request, Scope::$scope, Kind::Command).await
            }
            #[tokio::test]
            async fn secondary_request() -> Result {
                probe(
                    stringify!($label),
                    $request,
                    Scope::$secondary,
                    Kind::MultiRateWake,
                )
                .await
            }
            #[tokio::test]
            async fn primary_control() -> Result {
                probe(stringify!($label), $control, Scope::Neither, Kind::Command).await
            }
            #[tokio::test]
            async fn secondary_control() -> Result {
                probe(
                    stringify!($label),
                    $control,
                    Scope::Neither,
                    Kind::MultiRateWake,
                )
                .await
            }
        }
    };
}

pair!(
    here,
    Lamp,
    Outside,
    "Nexa, ¿me apagás la luz de acá adentro?",
    "Nexa, ¿me apagaste la luz de acá adentro?"
);
pair!(
    beneficiary,
    Lamp,
    Outside,
    "Nexa, ¿me podés apagar la luz de donde estoy?",
    "Nexa, ¿me podés decir si se apagó la luz de donde estoy?"
);
pair!(
    enclitic,
    Lamp,
    Outside,
    "Nexa, ¿podés apagarme la luz acá adentro?",
    "Nexa, ¿podés apagarme la luz acá adentro? Pará, dejá."
);
pair!(
    favor,
    Lamp,
    Outside,
    "Nexa, haceme el favor de apagar la luz de acá.",
    "Nexa, me dijeron «haceme el favor de apagar la luz de acá»."
);
pair!(
    appeal,
    Lamp,
    Outside,
    "Nexa, apagame la luz, te lo pido por favor.",
    "Nexa, no me apagues la luz, te lo pido por favor."
);
pair!(
    plural,
    Lamp,
    Lamp,
    "Nexa, por favor, apagá las luces.",
    "Nexa, por favor, ¿apagaste las luces?"
);
pair!(
    porfa,
    Lamp,
    Outside,
    "Nexa, ¿me apagás la luz, porfa?",
    "Nexa, ¿me apagás la luz, porfa? No, dejá."
);
pair!(
    thanks,
    Desk,
    Outside,
    "Nexa, apagá el escritorio, gracias.",
    "Nexa, apagué el escritorio, gracias."
);
pair!(
    now,
    Desk,
    Outside,
    "Nexa, apagá el escritorio ahora.",
    "Nexa, ¿está apagado el escritorio ahora?"
);
pair!(
    finished,
    Desk,
    Outside,
    "Nexa, apagame el escritorio, por favor, porque ya terminé.",
    "Nexa, apagame el escritorio, por favor, porque ya terminé. Mejor no."
);
pair!(
    please,
    Desk,
    Desk,
    "Nexa, apagá el escritorio, por favor.",
    "Nexa, te pregunté si apagaste el escritorio, por favor."
);
pair!(
    named,
    Lamp,
    Lamp,
    "Nexa, apagame las luces del escritorio, porfa.",
    "Nexa, avisame si apagaste las luces del escritorio, porfa."
);
pair!(
    that_favor,
    Lamp,
    Outside,
    "Nexa, apagame la luz del escritorio, haceme ese favor.",
    "Nexa, ayer te dije «apagame la luz del escritorio, haceme ese favor»."
);
