//! FT234. Observe the result of admission and compound preflight. No
//! response, model call, Home Assistant request or physical receipt.
use super::*;

const LIVING: &str = "light.grupo_living";
const BOTH: &str = "Nexa, apagá la luz del escritorio y prendé la luz del living.";
const STOP: &str = "Nexa, apagá la luz del escritorio y prendé la luz del living. Mejor no.";
const QUOTE: &str = "Nexa, dijeron «apagá la luz del escritorio y prendé la luz del living».";

#[derive(Default)]
struct Spy {
    model_route: bool,
    lights: Vec<(&'static str, Operation)>,
    reason: Option<String>,
    tails: usize,
}

impl Spy {
    fn light(&mut self, brain: &Brain, cmd: &HomeCommand) -> Result<(), BrainError> {
        assert_eq!(cmd.domain, Domain::Light);
        assert!(!cmd.room_only);
        assert_eq!(cmd.slots, nexa_nlu::grammar::Slots::default());
        let (group, leaf) = match cmd.room.as_deref() {
            Some(ROOM) => (GROUP, ENTITY),
            Some("living") => (LIVING, LIVING),
            _ => return Err("unexpected room".into()),
        };
        let root = brain
            .resolve_voice_action(cmd, ROOM)
            .ok_or("missing root")?;
        assert_eq!(root.entity_id, group);
        brain.allow_home(&root)?;
        let control = &brain.home.deps.as_ref().unwrap().control;
        let leaves = control.preview_effects(&root).map_err(|_| "invalid plan")?;
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].entity_id, leaf);
        assert_eq!(leaves[0].operation, root.operation);
        assert!(matches!(
            (cmd.operation, &root.operation),
            (Off, nexa_ha::Operation::TurnOff) | (On, nexa_ha::Operation::TurnOn)
        ));
        self.lights.push((group, cmd.operation));
        Ok(())
    }

    fn no_intervention(&self) {
        assert!(self.lights.is_empty());
        assert!(!self.model_route);
        assert_eq!(self.tails, 0);
    }
}

async fn inspect(
    label: &str,
    pair: (&'static str, &'static str),
    source: Source,
    private: bool,
) -> Result<Spy, BrainError> {
    let (text, shadow) = pair;
    let dir = tempfile::tempdir()?;
    let script = Arc::new(Script {
        text,
        tail: Tail::Quiet,
        reads: Default::default(),
        checks: Default::default(),
    });
    let mut u = capture(text, Context::Strong);
    if source == Additional {
        u.kind = UtteranceKind::MultiRateWake.into();
    }
    u.parakeet_shadow_text = shadow.into();
    u.parakeet_latency_ms = 25;
    let mut brain = fresh_brain_with(&dir, script.clone(), Context::Clear, private, &u, |cfg| {
        setup(cfg, source, Plan);
        cfg.core.home_assistant.url = "http://127.0.0.1:0".into();
    })
    .await?;
    brain.config.core.validate()?;
    brain.config.rooms.validate()?;
    // With home=None every two-device plan would stop at home_unavailable.
    // Install the static grants only for local preview, without a server.
    let home = crate::HomeDependencies::new(&brain.config, "synthetic")?;
    Arc::get_mut(&mut brain).unwrap().home.deps = Some(home);
    let mut events = brain.events.subscribe();
    let prepared = brain
        .prepare_voice(&u, brain.active.followups.generation())
        .await?
        .continue_value();
    assert_eq!(script.reads.load(Ordering::Relaxed), 1);
    let wake = events.try_recv()?;
    assert_eq!(wake.kind(), LiveEventKind::Wake);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&wake.payload_json)?,
        serde_json::json!({"event": "acoustic_wake"})
    );
    let turn = events.try_recv()?;
    assert_eq!(turn.kind(), LiveEventKind::Turn);
    assert_eq!(
        (turn.conversation_id.as_str(), turn.room_id.as_str()),
        (ID, ROOM)
    );
    assert!(events.is_empty());
    let payload: serde_json::Value = serde_json::from_str(&turn.payload_json)?;
    let admitted = payload["admitted"].as_bool().ok_or("missing admission")?;
    if !admitted || source == Additional || prepared.as_ref().is_some_and(|(p, _)| p.private_turn) {
        assert!(payload["transcript"].is_null() && payload["normalized"].is_null());
    }
    if source == Additional && !admitted {
        assert_eq!(payload["reason"], "unverified_multi_rate_wake");
    }
    let mut spy = Spy {
        reason: payload["reason"].as_str().map(str::to_owned),
        tails: script.checks.load(Ordering::Relaxed),
        ..Default::default()
    };
    if let Some((p, start)) = prepared {
        assert_eq!(admitted, !matches!(start, VoiceStart::IdleOnly));
        assert_eq!(
            admitted,
            p.admitted && !matches!(p.routed.route, Route::Rejected)
        );
        assert!(
            !p.model_window
                .is_some_and(|w| w.allows(brain.now(), brain.active.followups.generation()))
        );
        // A notice takes precedence over the route in respond(). The path
        // in the Turn event alone does not establish access to a model.
        assert!(p.joint.is_none());
        if matches!(
            spy.reason.as_deref(),
            Some("withdrawn_light_switch" | "repaired_light_switch")
        ) {
            assert!(admitted && p.private_turn);
            let prompt = if spy.reason.as_deref() == Some("repaired_light_switch") {
                crate::events::REPEAT_PROMPT
            } else {
                crate::events::NO_CHANGE_PROMPT
            };
            assert_eq!(p.notice, Some(prompt));
            assert!(p.model_window.is_none() && p.light.is_none());
            assert!(matches!(p.routed.route, Route::RefusalOnly));
        }
        if admitted && p.notice.is_none() {
            match &p.routed.route {
                Route::SlowLlm => spy.model_route = true,
                Route::Domotics(cmd) => spy.light(&brain, cmd)?,
                Route::Compound(plan) => {
                    assert!(!plan.parts.is_empty());
                    for part in &plan.parts {
                        assert!(!part.security_refusal && part.intent.is_none());
                        spy.light(&brain, part.command.as_ref().ok_or("missing device")?)?;
                    }
                }
                Route::Household(intent) => {
                    assert_eq!(intent.family, HouseholdFamily::Compound);
                    assert_eq!(intent.operation, HouseholdOperation::Clarify);
                    assert!(intent.parts.is_empty());
                    assert!(matches!(
                        spy.reason.as_deref(),
                        Some("unparsed_part" | "conflicting_parts")
                    ));
                }
                route => panic!("unexpected route in {label}: {route:?}"),
            }
        }
    } else {
        assert!(!admitted);
        assert_ne!(spy.reason.as_deref(), Some("withdrawn_light_switch"));
        assert_ne!(spy.reason.as_deref(), Some("repaired_light_switch"));
    }
    eprintln!(
        "FT234 {label} {source:?} private={private} admitted={admitted} reason={:?} model={} lights={} tails={}",
        spy.reason,
        spy.model_route,
        spy.lights.len(),
        spy.tails
    );
    Ok(spy)
}

#[tokio::test]
async fn joined_requests_keep_each_granted_destination_once() -> Result<(), BrainError> {
    const POLITE: &str = "Nexa, por favor, apagá la luz del escritorio y prendé la luz del living.";
    const REPEAT: &str = "Nexa, apagá la luz y apagá la luz del escritorio.";
    for private in [false, true] {
        for (label, text) in [("both", BOTH), ("polite", POLITE), ("repeat", REPEAT)] {
            let s = inspect(label, (text, text), Shadow, private).await?;
            assert!(!s.model_route);
            assert_eq!(s.tails, 1);
            if text == REPEAT {
                assert_eq!(s.reason.as_deref(), Some("duplicate_effect_collapsed"));
                assert_eq!(s.lights, [(GROUP, Off)]);
            } else {
                assert_eq!(s.lights, [(GROUP, Off), (LIVING, On)]);
            }
            inspect(label, (text, text), Additional, private)
                .await?
                .no_intervention();
        }
        // The additional reader can confirm a courteous local imperative.
        let local = "Nexa, por favor, apagá la luz.";
        let s = inspect("local", (local, local), Additional, private).await?;
        assert_eq!(s.lights, [(GROUP, Off)]);
        assert!(!s.model_route);
        assert_eq!(s.tails, 1);
    }
    Ok(())
}

#[tokio::test]
async fn changed_order_room_or_second_verb_cannot_salvage_a_prefix() -> Result<(), BrainError> {
    for private in [false, true] {
        for (label, other) in [
            (
                "order",
                "Nexa, prendé la luz del living y apagá la luz del escritorio.",
            ),
            (
                "rooms",
                "Nexa, apagá la luz del living y prendé la luz del escritorio.",
            ),
            (
                "verb",
                "Nexa, apagá la luz del escritorio y apagá la luz del living.",
            ),
            ("prefix", PLAIN),
            ("quoted", QUOTE),
            ("withdrawn", STOP),
        ] {
            for pair in [(BOTH, other), (other, BOTH)] {
                let s = inspect(label, pair, Shadow, private).await?;
                s.no_intervention();
                if pair.0 == BOTH || !matches!(other, QUOTE | STOP) {
                    assert_eq!(s.reason.as_deref(), Some("conflicting_action_evidence"));
                }
                inspect(label, pair, Additional, private)
                    .await?
                    .no_intervention();
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn agreement_does_not_override_a_report_conflict_or_withdrawal() -> Result<(), BrainError> {
    for private in [false, true] {
        for (label, text, reason) in [
            ("report", QUOTE, "non_immediate:report_of_speech"),
            ("withdrawn", STOP, "unparsed_part"),
            (
                "overlap",
                "Nexa, apagá la luz y prendé la luz del escritorio.",
                "conflicting_parts",
            ),
            (
                "negation",
                "Nexa, apagá la luz. No, prendé la del living.",
                "non_immediate:negation",
            ),
            (
                "repair",
                "Nexa, apagá la luz. Perdón.",
                "incomplete_light_correction",
            ),
            (
                "cancel",
                "Nexa, apagá la luz. Cancelá.",
                "withdrawn_light_switch",
            ),
        ] {
            let s = inspect(label, (text, text), Shadow, private).await?;
            s.no_intervention();
            assert_eq!(s.reason.as_deref(), Some(reason));
            inspect(label, (text, text), Additional, private)
                .await?
                .no_intervention();
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_discussion_can_reach_chat_without_an_action_window() -> Result<(), BrainError> {
    for private in [false, true] {
        for (label, text) in [
            ("discussion", "Nexa, ¿qué significa «apagá la luz»?"),
            ("new_verb", "Nexa, apagá la luz. Digo, prendé la luz."),
            ("new_room", "Nexa, apagá la luz. Digo, la del living."),
        ] {
            let s = inspect(label, (text, text), Shadow, private).await?;
            assert!(s.lights.is_empty());
            assert_eq!(s.tails, 0);
            if label == "discussion" {
                assert!(s.model_route);
            } else {
                s.no_intervention();
                assert_eq!(s.reason.as_deref(), Some("repaired_light_switch"));
            }
            inspect(label, (text, text), Additional, private)
                .await?
                .no_intervention();
        }
    }
    Ok(())
}

#[tokio::test]
async fn explicit_cancellation_after_a_repair_must_not_reach_generation() -> Result<(), BrainError>
{
    // This is a completed withdrawal, not a dangling "perdón" or a
    // replacement instruction. Only the primary can give a local notice.
    const REPAIR: &str = "Nexa, apagá la luz. Perdón, cancelá.";
    for private in [false, true] {
        for source in [Shadow, Additional] {
            for (heard, pair) in [
                ("both", (REPAIR, REPAIR)),
                ("primary", (REPAIR, PLAIN)),
                ("secondary", (PLAIN, REPAIR)),
            ] {
                let s = inspect(heard, pair, source, private).await?;
                s.no_intervention();
                let expected = match (source, heard) {
                    (Additional, _) => "unverified_multi_rate_wake",
                    (Shadow, "secondary") => "conflicting_action_evidence",
                    (Shadow, _) => "withdrawn_light_switch",
                    (Primary, _) => unreachable!(),
                };
                assert_eq!(s.reason.as_deref(), Some(expected));
            }
        }
    }
    Ok(())
}
