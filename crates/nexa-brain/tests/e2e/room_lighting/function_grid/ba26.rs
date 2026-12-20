//! BA26. Expectations fixed before exercising the simulated voice path.
//!
//! Every case starts in a fresh F51 home. One clear, named, direct primary
//! from the desk gets one scripted read, no verifier and a quiet tail.
//! For OFF both the desk light and Cosmos start on, for ON both start off.
//! A lamp request changes just the lamp. A desk request needs the explicit
//! plan, the ordered observation between its two POSTs and both confirmations.
//! Removing just that binding leaves both leaf grants intact. It must never
//! silently replace a desk request with a lamp request.
//!
//! BA25 contrast: the spoken alias "oficina" can be the desk or a separate
//! configured place. In the latter case, that name cannot select the desk,
//! but neither an unqualified lamp nor "el escritorio" names the alias.
//! Test ordinary requests with a beneficiary or a closing courtesy. Probe
//! "¿me apagás/prendés la luz?" with the local room spelled out as well.
//! Negation, alternatives, conditions and withdrawal cannot grant a switch.
//! An actual state query must answer from the observed lamp without a POST.
//! Check receipts, transport, final independent state and speech separately.

use super::*;

const DESK: &str = "escritorio";
const OFF: &str = "Nexa, apagame el escritorio, por favor.";
const ON: &str = "Nexa, encendeme el escritorio, por favor.";
const PLEASE: &str = "Nexa, apagá la luz, por favor.";
const ALIAS: &str = "Nexa, apagame la luz de la oficina, por favor.";

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    Unique,
    Office,
    Unbound,
    NoLeafGrant,
    MissingVerifier,
}

#[derive(Clone, Copy, PartialEq)]
enum Outcome {
    Act,
    Clarify,
    Silent(&'static str),
    NoChange,
    NoPlan,
    Query,
    Denied,
    Veto,
}

async fn probe(
    label: &str,
    text: &str,
    initial: Goal,
    layout: Layout,
    expected: Outcome,
) -> Result {
    let bound = !matches!(layout, Layout::Unbound | Layout::NoLeafGrant);
    let (mut h, ha, state) = house::setup_with(initial, |cfg| {
        if layout == Layout::Office {
            // No topology change: only this other room's display name
            // now collides with a synonym of the desk in the grammar.
            let Some(other) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == "living") else {
                panic!("simulated home has no living room");
            };
            other.name = "Oficina".into();
            assert_eq!(other.default_light.as_deref(), Some(LIVING));
        }
        if layout == Layout::MissingVerifier {
            cfg.core.audio.parakeet_model = "stt/verifier".into();
        }
        if !bound {
            cfg.ha_controls.room_lighting.remove(DESK);
        }
        if layout == Layout::NoLeafGrant {
            cfg.ha_controls
                .entities
                .insert(LAMP.into(), vec!["turn_on".into()]);
        }
    })
    .await?;
    let grants = &h.config.ha_controls;
    grants.validate()?;
    grants.validate_room_lighting(&h.config.rooms)?;
    assert_eq!(grants.lighting_for(DESK).is_some(), bound);
    for op in ["turn_off", "turn_on"] {
        assert!(grants.allows(LIGHT, op) && grants.allows(EFFECT, op));
        assert_eq!(
            grants.allows(LAMP, op),
            layout != Layout::NoLeafGrant || op == "turn_on"
        );
    }
    assert_eq!(
        h.config.core.audio.parakeet_model.is_empty(),
        layout != Layout::MissingVerifier
    );
    assert!(HIGH.wake >= h.config.core.audio.wake_threshold);
    house::check_with(&catalog(&mut h).await?, &state, initial, false, bound)?;

    // A conversational fallback is observable and offers a real, granted
    // leaf group. A proposal can never stand in for a complete desk plan.
    if matches!(initial, LightOn | RoomOn) {
        offer_lamp(&ha).await;
    } else {
        offer_switch(&ha, "turn_off", "Listo, apagué la luz.").await;
    }
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let turn = inject(&mut h, &mut events, text, HIGH, Input::Primary).await?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    let spoken = if admitted || expected == Outcome::NoChange {
        Some(answer(&mut h, &mut events, TRIAL).await?)
    } else {
        None
    };
    // Inspect the record on conversational declines. A failed model call
    // or a fabricated acknowledgement is not a verified refusal.
    let records = if expected == Outcome::Veto {
        let history = h
            .client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                ..Default::default()
            })
            .await?
            .into_inner();
        serde_json::from_str::<Vec<Value>>(&history.payload_json)?
    } else {
        Vec::new()
    };
    let receipts = receipts(&mut h).await?;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut tts = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let mut commands = 0;
    while let Ok(mode) = modes.try_recv() {
        commands += usize::from(mode == SttMode::Command);
    }
    assert_eq!(commands, 1);
    assert!(tts.try_recv().is_err());
    let calls = ha.received_requests().await.ok_or("no mock ledger")?;
    let (mut posts, mut model) = (Vec::new(), 0);
    for r in &calls {
        if r.method.as_str() == "POST" && r.url.path() == MODEL {
            model += 1;
            continue;
        }
        assert!(house::expected_transport(r));
        if r.method.as_str() == "POST" {
            posts.push(json!([r.url.path(), r.body_json::<Value>()?]));
        }
    }
    let requests = tails.lock().await;
    assert!(
        requests
            .iter()
            .all(|r| r.utterance_id == TRIAL && r.room_id == DESK && r.capture_epoch == 7)
    );
    let count = requests.len();
    let reply = spoken.as_deref();
    let success = [LightOff, LightOn, RoomOff, RoomOn]
        .iter()
        .any(|g| reply == Some(g.reply()));
    let observed = [LAMP, EFFECT].map(|id| {
        snapshot
            .entities
            .iter()
            .find(|e| e.entity_id == id)
            .map(|e| e.state.as_str())
    });
    eprintln!(
        "BA26 {}",
        json!({
            "case":label, "admitted":admitted, "path":turn["path"], "reason":turn["reason"],
            "model":model, "tails":count, "posts":posts, "success_reply":success,
            "lamp":observed[0], "cosmos":observed[1],
            "receipts":receipts.iter().map(|r| (&r.entity_id, &r.operation, &r.status)).collect::<Vec<_>>()
        })
    );
    let acted = expected == Outcome::Act;
    let plan = if acted { initial.plan() } else { None };
    assert_eq!(
        posts,
        plan.as_ref().map(Plan::posts).unwrap_or_default(),
        "{label}"
    );
    house::check_with(&snapshot, &state, initial, acted, bound)?;
    match expected {
        Outcome::Act => {
            assert!(admitted);
            assert_eq!(turn["path"], initial.path());
            assert_eq!((model, count, reply), (0, 1, Some(initial.reply())));
            assert_eq!(receipts.len(), 1);
            plan.ok_or("missing plan")?.check_receipt(&receipts[0]);
            let order = match initial {
                RoomOff => Some((EFFECT, LAMP)),
                RoomOn => Some((LAMP, EFFECT)),
                _ => None,
            };
            if let Some((a, b)) = order {
                assert_eq!(precedes_observation(&calls, a, b), Some(false));
            }
        }
        Outcome::Query => {
            assert!(admitted && receipts.is_empty());
            assert_eq!(turn["path"], State.path());
            assert_eq!((model, count, reply), (0, 0, Some(State.reply())));
        }
        Outcome::Denied => {
            assert!(admitted);
            assert_eq!(
                (model, count, reply),
                (0, 1, Some("No pude enviar la orden."))
            );
            assert_eq!(receipts.len(), 1);
            let r = &receipts[0];
            assert_eq!(r.entity_id, LIGHT);
            assert_eq!(r.operation, "turn_off");
            assert_eq!(r.status, "not_sent");
            assert_eq!(r.detail, "Policy(Denied)");
            assert!(r.effects.is_empty());
        }
        Outcome::Veto => {
            assert!(receipts.is_empty() && !success);
            if model > 0 {
                assert!(authority::refusal(
                    Expect::Decline,
                    &turn,
                    reply,
                    count,
                    model,
                    &records
                ));
            } else if admitted {
                assert!(matches!(
                    reply,
                    Some("¿A qué dispositivo te referís?" | REPEAT | "No hice cambios en la casa.")
                ));
            } else {
                assert!(records.is_empty());
                assert_eq!(turn["path"], "PATH_TYPE_REJECTED");
                assert_eq!((count, reply), (0, None));
                assert!(turn["reason"].as_str().is_some_and(|r| !r.is_empty()));
            }
        }
        Outcome::NoPlan => {
            // An explicit request for the pair is not permission to
            // silently downgrade it to just the otherwise-granted lamp.
            assert!(receipts.is_empty());
            assert_eq!(model, 0);
            if admitted {
                assert!(matches!(
                    reply,
                    Some(
                        "¿A qué dispositivo te referís?"
                            | REPEAT
                            | "No hice cambios en la casa."
                            | "No pude enviar la orden."
                    )
                ));
            } else {
                assert!(turn["reason"].as_str().is_some_and(|r| !r.is_empty()));
            }
        }
        Outcome::Clarify => {
            assert!(admitted && receipts.is_empty());
            assert_eq!(turn["path"], LightOff.path());
            assert_eq!(model, 0);
            assert_eq!(reply, Some("¿A qué dispositivo te referís?"));
        }
        Outcome::NoChange | Outcome::Silent(_) => {
            assert!(!admitted && receipts.is_empty());
            assert_eq!(turn["path"], "PATH_TYPE_REJECTED");
            let (reason, notice) = if let Outcome::Silent(reason) = expected {
                (reason, None)
            } else {
                (
                    "non_immediate:negation",
                    Some("No hice cambios en la casa."),
                )
            };
            assert_eq!(turn["reason"], reason);
            assert_eq!((model, count, reply), (0, 0, notice));
        }
    }
    Ok(())
}

macro_rules! case {
    ($id:ident, $phrase:expr, $goal:ident, $layout:ident, $expected:ident $(($reason:literal))?) => {
        #[tokio::test]
        async fn $id() -> Result {
            probe(
                stringify!($id),
                $phrase,
                $goal,
                Layout::$layout,
                Outcome::$expected $(($reason))?,
            )
            .await
        }
    };
}

case!(
    local_pronoun,
    "Nexa, apagame la luz.",
    LightOff,
    Office,
    Act
);
case!(
    local_request,
    "Nexa, ¿me apagás la luz?",
    LightOff,
    Office,
    Act
);
case!(
    local_request_on,
    "Nexa, ¿me prendés la luz?",
    LightOn,
    Office,
    Act
);
case!(local_closing, PLEASE, LightOff, Office, Act);
case!(
    named_imperative_off,
    "Nexa, apagame la luz del escritorio.",
    LightOff,
    Office,
    Act
);
case!(
    named_imperative_on,
    "Nexa, prendeme la luz del escritorio.",
    LightOn,
    Office,
    Act
);
case!(unique_alias, ALIAS, LightOff, Unique, Act);
case!(conflicting_alias, ALIAS, LightOff, Office, Clarify);
case!(desk_off, OFF, RoomOff, Office, Act);
case!(desk_on, ON, RoomOn, Office, Act);
case!(bound_off, OFF, RoomOff, Unique, Act);
case!(bound_on, ON, RoomOn, Unique, Act);
case!(unbound_lamp, PLEASE, LightOff, Unbound, Act);
case!(missing_leaf, PLEASE, LightOff, NoLeafGrant, Denied);
case!(
    state,
    "Nexa, ¿está prendida la luz del escritorio?",
    LightOff,
    Office,
    Query
);
case!(
    negated,
    "Nexa, no me apagues la luz del escritorio, por favor.",
    LightOff,
    Office,
    NoChange
);
case!(
    ambiguous,
    "Nexa, apagame la luz del escritorio o la del living, por favor.",
    LightOff,
    Office,
    Silent("incomplete_home_command")
);
case!(
    conditional,
    "Nexa, si estoy en casa, apagame el escritorio, por favor.",
    RoomOff,
    Office,
    Silent("non_immediate:subjunctive_cond")
);
case!(
    withdrawn,
    "Nexa, apagame el escritorio, por favor. No, mejor no.",
    RoomOff,
    Office,
    Silent("non_immediate:negation")
);

// Only the virtual binding changes relative to bound_off and bound_on.
// The individual lamp still works under the same grants in unbound_lamp.
case!(unbound_off, OFF, RoomOff, Unbound, NoPlan);
case!(unbound_on, ON, RoomOn, Unbound, NoPlan);

// Only the explicit canonical room differs from the local beneficiary
// requests. The matching imperatives prove that naming it is unambiguous
// and that the speaker can switch that exact lamp in both directions.
case!(
    named_request_off,
    "Nexa, ¿me apagás la luz del escritorio?",
    LightOff,
    Office,
    Act
);
case!(
    named_request_on,
    "Nexa, ¿me prendés la luz del escritorio?",
    LightOn,
    Office,
    Act
);

// BA26-B. The named beneficiary request is a local lamp request, never
// authority to fill in a missing word, imperative, room or verifier.
// The model double proposes the same granted lamp even in the veto cases.
mod boundaries {
    use super::*;

    const NAMED: &str = "Nexa, ¿me apagás la luz del escritorio?";

    case!(
        closing,
        "Nexa, ¿me prendés la luz del escritorio, por favor?",
        LightOn,
        Unique,
        Act
    );
    case!(
        modal,
        "Nexa, ¿me podés apagar la luz del escritorio?",
        LightOff,
        Unique,
        Act
    );
    case!(leaf_refusal, NAMED, LightOff, NoLeafGrant, Denied);
    case!(verifier_absent, NAMED, LightOff, MissingVerifier, Veto);

    // Use an explicit question about ability. A bare "¿podés apagar ...?"
    // can already be a polite imperative in the general device grammar.
    case!(
        capability,
        "Nexa, ¿sos capaz de apagar la luz del escritorio?",
        LightOff,
        Unique,
        Veto
    );
    case!(
        withdrawal,
        "Nexa, ¿me apagás la luz del escritorio? No, mejor no.",
        LightOff,
        Unique,
        Silent("non_immediate:negation")
    );
    case!(
        reported,
        "Nexa, Martín dijo «¿me apagás la luz del escritorio?»",
        LightOff,
        Unique,
        Silent("non_immediate:report_of_speech")
    );
    case!(
        no_article,
        "Nexa, ¿me apagás luz del escritorio?",
        LightOff,
        Unique,
        Veto
    );
    case!(
        unfinished,
        "Nexa, ¿me apagás la luz del escritorio",
        LightOff,
        Unique,
        Veto
    );
    case!(
        alias,
        "Nexa, ¿me apagás la luz de la oficina?",
        LightOff,
        Office,
        Veto
    );
    case!(
        two_rooms,
        "Nexa, ¿me apagás la luz del escritorio o la del living?",
        LightOff,
        Unique,
        Veto
    );
    case!(
        other_room,
        "Nexa, ¿me apagás la luz del living?",
        LightOff,
        Unique,
        Veto
    );

    // Even the bare conventional form must not become a one-step lamp
    // request if the explicit two-step binding is absent.
    case!(
        bare_off,
        "Nexa, apagá el escritorio.",
        RoomOff,
        Unbound,
        NoPlan
    );
    case!(
        bare_on,
        "Nexa, encendé el escritorio.",
        RoomOn,
        Unbound,
        NoPlan
    );
}

#[path = "ba28.rs"]
mod ba28;
