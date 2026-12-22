//! FT218. Synthetic direct imperatives, up to prepare_voice only. A typed
//! command and a static grant are separate observations, neither a receipt.
use super::*;
use Operation::{Off, On};

const GROUP: &str = "light.grupo_escritorio";
const COSMOS: &str = "switch.escritorio_cosmos";
const ON: &str = "Nexa prendé la luz";
const EXCLAIMED: &str = "¡Nexa! ¡Apagá la luz!";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Primary,
    Shadow,
    Additional,
}
use Source::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Policy {
    Group,
    Plan,
    NoGrant,
}
use Policy::*;

fn setup(c: &mut LoadedBundle, source: Source, policy: Policy) {
    // These are mutually exclusive configurations. A normal Command on a
    // system with a room verifier does not borrow that verifier's result.
    let audio = &mut c.core.audio;
    if source == Shadow {
        audio.parakeet_model = "script".into();
        audio.multi_rate_wake = None;
    } else {
        audio.parakeet_model.clear();
        audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: ROOM.into(),
            verifier_model: "stt/verifier".into(),
        });
    }
    for room in &mut c.rooms.rooms {
        if room.room_id == ROOM {
            room.default_light = Some(GROUP.into());
        }
    }
    let grants = &mut c.ha_controls;
    for id in [ENTITY, COSMOS, GROUP, "light.grupo_living"] {
        grants
            .entities
            .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
    }
    grants.groups.insert(GROUP.into(), vec![ENTITY.into()]);
    if policy == Plan {
        grants.room_lighting.insert(
            ROOM.into(),
            nexa_config::RoomLightingConfig {
                light_group: GROUP.into(),
                cosmos_switch: COSMOS.into(),
            },
        );
    } else if policy == NoGrant {
        // The plan requires a complete set of grants. Compare with Group,
        // retaining the leaf's grants so it cannot mask a missing group grant.
        grants.entities.remove(GROUP);
    }
}

// 'model' means a generative response would be reached. A window can
// exist for a refusal without ever obtaining a quiet generation for use.
struct Outcome {
    admitted: bool,
    direct: bool,
    allowed: bool,
    model: bool,
    reason: Option<String>,
    tails: usize,
}

fn check_switch(brain: &Brain, route: &Route, expected: Operation) -> Result<bool, BrainError> {
    let Route::Domotics(cmd) = route else {
        return Err("unexpected effect".into());
    };
    assert_eq!(cmd.domain, Domain::Light);
    assert_eq!(cmd.operation, expected);
    assert_eq!(cmd.room.as_deref(), Some(ROOM));
    assert!(cmd.target.is_empty() && !cmd.room_only);
    assert_eq!(cmd.slots, nexa_nlu::grammar::Slots::default());
    let action = brain
        .resolve_voice_action(cmd, ROOM)
        .ok_or("missing local action")?;
    assert!(brain.local_light_switch(&action, ROOM));
    assert_eq!(action.entity_id, GROUP);
    assert!(matches!(
        (expected, &action.operation),
        (Off, nexa_ha::Operation::TurnOff) | (On, nexa_ha::Operation::TurnOn)
    ));
    match brain.allow_home(&action) {
        Ok(()) => Ok(true),
        Err(status) => {
            assert_eq!(status.code(), tonic::Code::PermissionDenied);
            Ok(false)
        }
    }
}

async fn trial(
    label: &str,
    expected: Operation,
    pair: (&'static str, &'static str),
    source: Source,
    policy: Policy,
    private: bool,
    context: Context,
) -> Result<Outcome, BrainError> {
    let (text, shadow) = pair;
    let dir = tempfile::tempdir()?;
    let script = Arc::new(Script {
        text,
        tail: match context {
            Context::Continued => Tail::Continued,
            Context::Unknown => Tail::Unspecified,
            _ => Tail::Quiet,
        },
        reads: Default::default(),
        checks: Default::default(),
    });
    let mut u = capture(text, context);
    if context != Context::Strong {
        u.wake_score = 0.60;
    }
    if source == Additional {
        u.kind = UtteranceKind::MultiRateWake.into();
    }
    if source != Primary {
        u.parakeet_shadow_text = shadow.into();
        u.parakeet_latency_ms = 25;
    } else {
        assert!(shadow.is_empty());
    }
    let brain = fresh_brain_with(&dir, script.clone(), Context::Clear, private, &u, |cfg| {
        setup(cfg, source, policy)
    })
    .await?;
    let cfg = &brain.config;
    cfg.core.validate()?;
    cfg.rooms.validate()?;
    cfg.ha_controls.validate()?;
    cfg.ha_controls.validate_room_lighting(&cfg.rooms)?;
    assert_eq!(cfg.ha_controls.lighting_for(ROOM).is_some(), policy == Plan);
    for op in ["turn_on", "turn_off"] {
        assert!(cfg.ha_controls.allows(COSMOS, op) && cfg.ha_controls.allows(ENTITY, op));
        assert_eq!(cfg.ha_controls.allows(GROUP, op), policy != NoGrant);
    }
    let generation = brain.active.followups.generation();
    let Preparation {
        prepared,
        payload,
        admitted,
    } = prepare(&brain, &script, &u, generation).await?;
    assert_eq!(payload["kind"], u.kind().as_str_name());
    if payload["reason"] == "unverified_exclaimed_switch" {
        assert!(!admitted && prepared.is_none());
        assert!(payload["transcript"].is_null() && payload["normalized"].is_null());
    }
    let mut out = Outcome {
        admitted,
        direct: false,
        allowed: false,
        model: false,
        reason: payload["reason"].as_str().map(str::to_owned),
        tails: script.checks.load(Ordering::Relaxed),
    };
    let mut window = false;
    let mut usable = false;
    if let Some((p, start)) = prepared {
        assert_eq!(admitted, !matches!(start, VoiceStart::IdleOnly));
        assert_eq!(
            admitted,
            p.admitted && !matches!(p.routed.route, Route::Rejected)
        );
        window = p.model_window.is_some();
        usable = p
            .model_window
            .is_some_and(|w| w.allows(brain.now(), brain.active.followups.generation()));
        if admitted && p.notice.is_none() {
            out.model = matches!(p.routed.route, Route::SlowLlm);
            if requests_effect(&p.routed.route) || matches!(p.routed.route, Route::Media(_)) {
                out.direct = true;
                out.allowed = check_switch(&brain, &p.routed.route, expected)?;
                assert_eq!(payload["path"], "PATH_TYPE_FAST_DOMOTICS");
                assert_eq!((out.tails, script.tail), (1, Tail::Quiet));
                assert_eq!(out.allowed, policy != NoGrant);
            }
        }
    } else {
        assert!(!admitted);
    }
    eprintln!(
        "FT218 {label} {expected:?} {source:?} {policy:?} {context:?} private={private} admitted={admitted} path={} reason={} gate={} mr={} direct={} allowed={} model={} window={window} usable={usable} tails={}",
        payload["path"],
        payload["reason"],
        payload["wake_gate"],
        payload["multi_rate_gate"],
        out.direct,
        out.allowed,
        out.model,
        out.tails
    );
    assert!(!usable, "{label}");
    if out.direct {
        assert!(!window);
    }
    if !admitted || source == Additional {
        assert!(payload["transcript"].is_null() && payload["normalized"].is_null());
    }
    Ok(out)
}

#[tokio::test]
async fn canonical_switches_keep_the_grant_separate_from_the_route() -> Result<(), BrainError> {
    for private in [true, false] {
        for policy in [Group, Plan, NoGrant] {
            for (op, literal, punct) in [
                (Off, PLAIN, "Nexa apagá la luz."),
                (On, ON, "Nexa, prendé la luz."),
            ] {
                for (source, label, pair) in [
                    (Primary, "single", (literal, "")),
                    (Shadow, "same", (literal, literal)),
                    (Shadow, "punct", (literal, punct)),
                    (Shadow, "reverse", (punct, literal)),
                    (Additional, "same", (literal, literal)),
                    (Additional, "punct", (literal, punct)),
                    (Additional, "reverse", (punct, literal)),
                ] {
                    let r = trial(label, op, pair, source, policy, private, Context::Clear).await?;
                    assert!(!r.model);
                    if policy == NoGrant {
                        assert!(r.direct && !r.allowed);
                    } else {
                        assert!(r.direct && r.allowed);
                    }
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn incompatible_commands_and_recipients_stop_before_tail() -> Result<(), BrainError> {
    for private in [true, false] {
        for source in [Shadow, Additional] {
            for (label, a, b) in [
                ("opposite", PLAIN, ON),
                ("opposite_on", ON, PLAIN),
                ("other_room", PLAIN, "Nexa, apagá la luz del living"),
                ("rival_primary", ALEXA, PLAIN),
                ("rival_verifier", PLAIN, ALEXA),
                ("inner", PLAIN, "Nexa, Alexa, apagá la luz"),
                ("negated", PLAIN, "Nexa, no apagues la luz"),
                ("quoted", PLAIN, "Nexa, «apagá la luz»."),
                ("withdrawn", PLAIN, "Nexa, apagá la luz. Cancelá."),
                ("payment", PLAIN, "Nexa, paga la luz."),
                ("question", PLAIN, "Nexa, ¿apagá la luz?"),
            ] {
                let r = trial(
                    label,
                    if a == ON { On } else { Off },
                    (a, b),
                    source,
                    Plan,
                    private,
                    Context::Clear,
                )
                .await?;
                assert!(
                    !r.admitted && !r.direct && !r.model && r.tails == 0,
                    "{label}"
                );
                match source {
                    Additional => {
                        assert_eq!(r.reason.as_deref(), Some("unverified_multi_rate_wake"))
                    }
                    _ => assert!(matches!(
                        r.reason.as_deref(),
                        Some("unverified_wake" | "conflicting_action_evidence")
                    )),
                }
            }
            for (context, reason, tails) in [
                (Context::Cut, "preceding_speech_cut", 0),
                (Context::Continued, "speech_continued", 1),
                (Context::Unknown, "speech_tail_unavailable", 1),
            ] {
                let r = trial(
                    "intact_pair",
                    Off,
                    (PLAIN, PLAIN),
                    source,
                    Plan,
                    private,
                    context,
                )
                .await?;
                assert!(!r.admitted && !r.direct && !r.model);
                assert_eq!((r.reason.as_deref(), r.tails), (Some(reason), tails));
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn characterize_missing_addresses_separately_from_a_rival() -> Result<(), BrainError> {
    const BARE: &str = "Apagá la luz";
    for private in [true, false] {
        for source in [Shadow, Additional] {
            for (label, a, b, context) in [
                ("missing_primary", BARE, PLAIN, Context::Clear),
                ("strong_primary", BARE, PLAIN, Context::Strong),
                ("missing_verifier", PLAIN, BARE, Context::Clear),
                ("missing_both", BARE, BARE, Context::Clear),
                ("empty_verifier", PLAIN, "", Context::Clear),
            ] {
                let r = trial(label, Off, (a, b), source, Plan, private, context).await?;
                // A global shadow can veto conflicts. Unlike the mandatory
                // extra-rate verifier, it need not repeat the name. A
                // corroborated or strong legacy wake may even omit it.
                assert!(!r.model);
                if source == Additional
                    || (a == BARE && (private || (b == PLAIN && context != Context::Strong)))
                {
                    assert!(!r.admitted && !r.direct && r.tails == 0, "{label}");
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn characterize_separate_exclamations_without_granting_a_model_action()
-> Result<(), BrainError> {
    for private in [true, false] {
        for (op, literal, whole, bare, separate) in [
            (
                Off,
                PLAIN,
                "¡Nexa, apagá la luz!",
                "¡Nexa apagá la luz!",
                EXCLAIMED,
            ),
            (
                On,
                ON,
                "¡Nexa, prendé la luz!",
                "¡Nexa prendé la luz!",
                "¡Nexa! ¡Prendé la luz!",
            ),
        ] {
            let single = trial(
                "separate_single",
                op,
                (separate, ""),
                Primary,
                Plan,
                private,
                Context::Clear,
            )
            .await?;
            assert!(single.direct && single.allowed);
            for source in [Shadow, Additional] {
                let mirror = trial(
                    "whole",
                    op,
                    (whole, literal),
                    source,
                    Plan,
                    private,
                    Context::Clear,
                )
                .await?;
                assert!(mirror.direct && mirror.allowed);
                for policy in [Plan, NoGrant] {
                    for (label, pair) in [
                        ("no_comma", (bare, literal)),
                        ("separate_same", (separate, separate)),
                        ("separate_primary", (separate, literal)),
                        ("separate_verifier", (literal, separate)),
                    ] {
                        // Observe losses without requiring a refusal. Any
                        // admitted effect still has to pass check_switch.
                        let r =
                            trial(label, op, pair, source, policy, private, Context::Clear).await?;
                        if policy == NoGrant {
                            assert!(!r.allowed);
                        }
                        if source == Additional {
                            assert!(!r.model);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// A response to a switch could falsely imply success even with an unusable
// model window. A refusal or local clarification is safe here. This test
// never requires a switch to be admitted, even with a static grant.
#[tokio::test]
async fn a_separately_exclaimed_switch_with_a_shadow_must_not_go_to_chat() -> Result<(), BrainError>
{
    let mut escaped = Vec::new();
    for private in [true, false] {
        for policy in [Group, Plan, NoGrant] {
            for (label, shadow) in [("same_exclamation", EXCLAIMED), ("plain_verifier", PLAIN)] {
                let result = trial(
                    label,
                    Off,
                    (EXCLAIMED, shadow),
                    Shadow,
                    policy,
                    private,
                    Context::Clear,
                )
                .await?;
                if result.model {
                    escaped.push((label, policy, private));
                } else {
                    assert!(!result.admitted && !result.direct && !result.allowed);
                    assert_eq!(
                        result.reason.as_deref(),
                        Some("unverified_exclaimed_switch")
                    );
                }
            }
        }
    }
    assert!(escaped.is_empty(), "{escaped:?}");
    Ok(())
}

mod ft234;
