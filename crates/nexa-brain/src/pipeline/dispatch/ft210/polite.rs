//! FT213. Observe only preparation using a synthetic capture with or without
//! a second reading. A valid static grant is not an execution receipt.
use super::*;
use Operation::{Off, On};

const SEPARATE: &str = "¡Nexa! ¡Porfa! ¡Apágame la luz!";
const COMMA: &str = "¡Nexa! ¡Porfa, apágame la luz!";
const SPLIT: &str = "Nexa, por fa apágame la luz";

async fn trial(
    label: &str,
    text: &'static str,
    private: bool,
    context: Context,
    grant: Context,
    change: impl FnOnce(&mut AudioUtterance),
) -> Result<(Option<Operation>, Option<String>), BrainError> {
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
    change(&mut u);
    let brain = fresh_brain(&dir, script.clone(), grant, private, &u).await?;
    let generation = brain.active.followups.generation();
    let Preparation {
        prepared,
        payload,
        admitted,
    } = prepare(&brain, &script, &u, generation).await?;
    let reason = payload["reason"].as_str().map(str::to_owned);
    let tails = script.checks.load(Ordering::Relaxed);
    eprintln!(
        "FT213 {label} private={private} context={context:?} route={} admitted={admitted} reason={} tails={tails}",
        payload["path"], payload["reason"]
    );
    let Some((p, start)) = prepared else {
        assert!(!admitted);
        return Ok((None, reason));
    };
    assert_eq!(admitted, !matches!(start, VoiceStart::IdleOnly));
    assert!(
        !p.model_window
            .is_some_and(|w| w.allows(brain.now(), generation)),
        "{label}"
    );
    if !admitted || !requests_effect(&p.routed.route) {
        return Ok((None, reason));
    }
    let Route::Domotics(cmd) = &p.routed.route else {
        panic!("unexpected effect: {label}")
    };
    assert!(p.admitted && p.private_turn && p.notice.is_none());
    assert!(matches!(start, VoiceStart::Reserved(_)));
    assert!(p.light.is_none() && p.model_window.is_none() && !p.review_after_confirmation);
    assert!(payload["transcript"].is_null() && payload["normalized"].is_null());
    assert_eq!(reason.as_deref(), Some("local_light_courtesy"));
    assert_eq!(p.transcript, text);
    assert!(cmd.domain == Domain::Light && !cmd.room_only && cmd.target.is_empty());
    assert_eq!(cmd.room.as_deref(), Some(ROOM));
    assert_eq!(cmd.slots, Default::default());
    let action = brain
        .resolve_voice_action(cmd, ROOM)
        .ok_or("unresolved switch")?;
    assert_eq!(action.entity_id, ENTITY);
    assert!(matches!(
        (cmd.operation, &action.operation),
        (Off, nexa_ha::Operation::TurnOff) | (On, nexa_ha::Operation::TurnOn)
    ));
    assert!(brain.allow_home(&action).is_ok());
    assert_eq!((tails, script.tail), (1, Tail::Quiet));
    Ok((Some(cmd.operation), reason))
}

#[tokio::test]
async fn complete_courtesy_is_a_local_primary_switch_only() -> Result<(), BrainError> {
    let mut misses = Vec::new();
    for (label, text, op) in [
        ("separate_off", SEPARATE, Off),
        ("comma_off", COMMA, Off),
        ("split_off", SPLIT, Off),
        ("separate_on", "¡Nexa! ¡Porfa! ¡Préndeme la luz!", On),
        ("comma_on", "¡Nexa! ¡Porfa, prendé la luz!", On),
        ("split_on", "Nexa, por fa encendeme la luz.", On),
    ] {
        let grant = if op == Off {
            Context::Clear
        } else {
            Context::OnGrant
        };
        for private in [true, false] {
            for context in [Context::Clear, Context::Agreed] {
                let (actual, _) = trial(label, text, private, context, grant, |_| {}).await?;
                // The new primary-only grammar cannot supply a missing second parse.
                if context == Context::Agreed {
                    assert_eq!(actual, None);
                } else if actual != Some(op) {
                    misses.push((label, private));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
    Ok(())
}

#[tokio::test]
async fn foreign_or_incomplete_speech_does_not_grant_a_switch() -> Result<(), BrainError> {
    for (label, text) in [
        ("alias", "¡Nexia! ¡Porfa! ¡Apágame la luz!"),
        ("other", "¡Alexa! ¡Porfa, apágame la luz!"),
        ("middle", "Nexa, por fa, Alexa, apágame la luz"),
        ("rival", "Nexa, por fa Alexa apágame la luz"),
        ("other_device", "Nexa, por fa apágame la luz de la cocina"),
        ("trailing", "Nexa, por fa apágame la luz, Siri"),
        ("quoted", "¡Nexa! ¡Porfa! «¡Apágame la luz!»"),
        ("speech", "Nexa, por fa, ella dijo apágame la luz"),
        ("question", "¡Nexa! ¡Porfa! ¿Apágame la luz?"),
        ("no", "¡Nexa! ¡Porfa, no me apagues la luz!"),
        ("withdraw", "¡Nexa! ¡Porfa! ¡Apágame la luz! Mejor no."),
        ("cancel", "Nexa, por fa apágame la luz. Cancelá."),
        ("refuse", "¡Nexa! ¡Porfa, apágame la luz! No lo hagas."),
        (
            "composed",
            "¡Nexa! ¡Porfa, apágame la luz y prendé el aire!",
        ),
        ("condition", "Nexa, por fa apágame la luz si me voy"),
        ("article", "Nexa, por fa apágame la"),
    ] {
        for private in [true, false] {
            for context in [Context::Clear, Context::Agreed] {
                let (actual, _) =
                    trial(label, text, private, context, Context::Clear, |_| {}).await?;
                assert_eq!(actual, None, "{label}");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_complete_text_cannot_replace_voice_evidence_or_a_grant() -> Result<(), BrainError> {
    for private in [true, false] {
        for context in [
            Context::Tie,
            Context::Cut,
            Context::NoGrant,
            Context::Conflict,
            Context::MissingVerifier,
            Context::ShadowAlexa,
            Context::ShadowNexa,
            Context::Continued,
            Context::Unknown,
        ] {
            let (actual, reason) =
                trial("evidence", SEPARATE, private, context, context, |_| {}).await?;
            assert_eq!(actual, None, "{context:?}");
            match context {
                Context::Continued => assert_eq!(reason.as_deref(), Some("speech_continued")),
                Context::Unknown => assert_eq!(reason.as_deref(), Some("speech_tail_unavailable")),
                Context::Cut => assert_eq!(reason.as_deref(), Some("preceding_speech_cut")),
                _ => (),
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_acoustic_and_verifier_boundaries_are_checked_before_admission()
-> Result<(), BrainError> {
    type Edit = fn(&mut AudioUtterance);
    let vetoes: &[(&str, Edit)] = &[
        ("below", |u| u.wake_score = 0.60_f32.next_down()),
        ("long", |u| {
            u.audio_start_bound_unix_ms = u.captured_at_unix_ms - 4_001
        }),
        ("inverted", |u| {
            u.audio_start_bound_unix_ms = u.captured_at_unix_ms + 1
        }),
        ("parent", |u| u.follow_up_of = "earlier".into()),
        ("continued", |u| u.continues_segment = true),
        ("no_text", |u| u.parakeet_latency_ms = 25),
        ("question", |u| {
            u.parakeet_shadow_text = "Nexa, ¿por fa apágame la luz?".into();
            u.parakeet_latency_ms = 25;
        }),
        ("rival", |u| {
            u.parakeet_shadow_text = "Nexa, por fa Siri, apágame la luz".into();
            u.parakeet_latency_ms = 25;
        }),
    ];
    for private in [true, false] {
        for &(label, change) in vetoes {
            let (actual, _) = trial(
                label,
                SPLIT,
                private,
                Context::Clear,
                Context::Clear,
                change,
            )
            .await?;
            assert_eq!(actual, None, "{label}");
        }
        let (edge, _) = trial(
            "edge",
            SPLIT,
            private,
            Context::Clear,
            Context::Clear,
            |u| {
                u.wake_score = 0.60;
                u.audio_start_bound_unix_ms = u.captured_at_unix_ms - 4_000;
            },
        )
        .await?;
        assert_eq!(edge, Some(Off));
    }
    Ok(())
}
