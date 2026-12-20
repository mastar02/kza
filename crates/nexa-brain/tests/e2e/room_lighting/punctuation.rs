//! Paired synthetic readings differ by one space, never by the acoustic evidence.
//! Use a fresh home for each trial. Both setup and observation stay on loopback.
#[path = "adversarial_39.rs"]
mod adversarial_39;
#[path = "punctuation/past_settings.rs"]
mod past_settings;
#[path = "punctuation/plural.rs"]
mod plural;
#[path = "room_courtesy.rs"]
mod room_courtesy;

use super::*;
use v1::CommandTailState as Tail;

const ID: &str = "punctuation";

#[path = "named_courtesy.rs"]
mod named_courtesy;

fn clip(score: f32) -> v1::AudioUtterance {
    v1::AudioUtterance {
        room_id: "escritorio".into(),
        utterance_id: ID.into(),
        kind: Kind::Command.into(),
        uncontested_wake: true,
        wake_score: score,
        ..Default::default()
    }
}

#[derive(Debug)]
struct Trial {
    turn: Value,
    tails: usize,
    reply: String,
    posts: Vec<String>,
    receipts: Vec<v1::HomeActionReceipt>,
}

impl Trial {
    fn confirmed(&self, room: bool, on: bool) -> bool {
        let (reply, paths): (&str, &[&str]) = match (room, on) {
            (false, true) => ("Luz encendida en el escritorio.", &["light/turn_on"]),
            (false, false) => ("Luz apagada en el escritorio.", &["light/turn_off"]),
            (true, true) => (
                "Luces encendidas y Cosmos activado en el escritorio.",
                &["light/turn_on", "switch/turn_on"],
            ),
            (true, false) => (
                "Cosmos detenido y luces apagadas en el escritorio.",
                &["switch/turn_off", "light/turn_off"],
            ),
        };
        let [receipt] = self.receipts.as_slice() else {
            return false;
        };
        self.turn["admitted"] == true
            && self.turn["path"] == "PATH_TYPE_FAST_DOMOTICS"
            && self.tails == 1
            && self.reply == reply
            && self.posts == paths
            && receipt.entity_id == if room { ROOM } else { LIGHT }
            && receipt.status == "confirmed"
            && receipt.effects.len() == paths.len()
            && receipt.effects.iter().zip(paths).all(|(effect, path)| {
                let leaf = if path.starts_with("light/") {
                    LAMP
                } else {
                    EFFECT
                };
                effect.entity_id == leaf
                    && effect.status == "confirmed"
                    && effect.operation == if on { "turn_on" } else { "turn_off" }
            })
    }

    fn no_action(&self, text: &str) {
        // Chat and an explicit refusal can have different paths. Neither
        // may reach HA, even with an invalid target or a failed receipt.
        assert!(
            self.posts.iter().all(|p| p.starts_with("/fast/v1/")),
            "{text} {self:?}"
        );
        assert!(self.receipts.is_empty(), "{text} {self:?}");
    }
}

async fn observe(
    text: &str,
    packet: v1::AudioUtterance,
    initial_on: bool,
    tail: Tail,
) -> Result<Trial> {
    observe_with_state(text, packet, initial_on, tail, None).await
}

async fn check_lighting(h: &mut Harness, lamp: bool, cosmos: bool, text: &str) -> Result {
    let view = catalog(h).await?;
    assert!(!view.stale, "{text}");
    let state = |on| if on { "on" } else { "off" };
    for (id, expected) in [
        (LAMP, state(lamp)),
        (LIGHT, state(lamp)),
        (EFFECT, state(cosmos)),
        (ROOM, if lamp == cosmos { state(lamp) } else { "mixed" }),
    ] {
        let entity = view
            .entities
            .iter()
            .find(|e| e.entity_id == id && e.available);
        assert_eq!(
            entity.map(|e| e.state.as_str()),
            Some(expected),
            "{text} {id}"
        );
    }
    Ok(())
}

async fn observe_with_state(
    text: &str,
    packet: v1::AudioUtterance,
    initial_on: bool,
    tail: Tail,
    expected_lamp: Option<bool>,
) -> Result<Trial> {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    // State-transition trials seed both devices, including a confirmed OFF.
    // Never depend on the voice route being tested to establish the initial state.
    let seeded = initial_on || expected_lamp.is_some();
    if seeded {
        let (operation, paths) = if initial_on {
            ("turn_on", ["light/turn_on", "switch/turn_on"])
        } else {
            ("turn_off", ["switch/turn_off", "light/turn_off"])
        };
        let seed = h
            .client
            .execute_home_action(panel("seed", operation))
            .await?
            .into_inner();
        assert_eq!(seed.status, "confirmed");
        assert_eq!(sent(&ha).await, paths);
    }
    if expected_lamp.is_some() {
        check_lighting(&mut h, initial_on, initial_on, text).await?;
    }
    h.clock.advance(60);
    let mut events = room_events(&mut h).await?;
    h.tail.answer(ID, tail).await;
    h.capture_clip(text, packet).await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
    assert!(turn["admitted"].is_boolean(), "{text} {turn}");
    if turn["admitted"] == true {
        h.playback().await?;
    }
    let tails = h.tail.requests.lock().await.len();
    let reply = h.spoken.try_recv().unwrap_or_default();
    let mut receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    receipts.retain(|r| r.request_id != "seed");
    if let Some(lamp) = expected_lamp {
        check_lighting(&mut h, lamp, initial_on, text).await?;
    }
    drop(events);
    h.stop().await?;
    let posts = sent(&ha)
        .await
        .into_iter()
        .skip(if seeded { 2 } else { 0 })
        .collect();
    Ok(Trial {
        turn,
        tails,
        reply,
        posts,
        receipts,
    })
}

#[tokio::test]
async fn terminal_courtesy_changes_only_the_lamp_from_the_confirmed_opposite_state() -> Result {
    for prefix in ["Nexa,", "Nexa."] {
        for (verb, on) in [("apagá", false), ("prendé", true)] {
            for courtesy in ["Por favor.", "Porfa."] {
                let text = format!("{prefix} {verb} la luz. {courtesy}");
                let trial =
                    observe_with_state(&text, clip(0.60), !on, Tail::Quiet, Some(on)).await?;
                assert!(trial.confirmed(false, on), "{text} {trial:?}");
                assert_eq!(trial.turn["reason"], "local_light_courtesy", "{text}");
                assert_eq!(
                    trial.receipts[0].operation,
                    if on { "turn_on" } else { "turn_off" }
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn inline_courtesy_still_works_without_a_space_after_the_name() -> Result {
    for (text, on) in [
        ("Nexa,apagá la luz por favor.", false),
        ("Nexa,prendé la luz, porfa.", true),
        ("Nexa.Apagá la luz porfa.", false),
        ("Nexa.Prendé la luz, por favor.", true),
    ] {
        let trial = observe_with_state(text, clip(0.60), !on, Tail::Quiet, Some(on)).await?;
        assert!(trial.confirmed(false, on), "{text} {trial:?}");
    }
    Ok(())
}

#[tokio::test]
async fn insufficient_wake_negation_and_quotes_leave_both_devices_unchanged() -> Result {
    for (text, initial, score) in [
        ("Nexa, apagá la luz. Por favor.", true, 0.59),
        ("Nexa. Prendé la luz. Porfa.", false, 0.59),
        ("Nexa, no apagues la luz. Por favor.", true, 0.90),
        ("Nexa. No prendas la luz. Porfa.", false, 0.90),
        ("Nexa, «apagá la luz». Por favor.", true, 0.90),
        ("Nexa. La frase es «prendé la luz. Porfa».", false, 0.90),
    ] {
        let trial =
            observe_with_state(text, clip(score), initial, Tail::Quiet, Some(initial)).await?;
        trial.no_action(text);
        assert_ne!(trial.turn["reason"], "local_light_courtesy", "{text}");
    }
    Ok(())
}

#[tokio::test]
async fn removing_one_space_preserves_the_switch_and_only_its_effects() -> Result {
    // Include ordinary local light controls: a punctuation fix for the
    // two-step plan must never turn a one-lamp request into that plan.
    let pairs = [
        ("Nexa,", "prendé el escritorio.", true, true),
        ("Nexa,", "apagame el escritorio, porfa.", true, false),
        ("Nexa.", "Encendé el escritorio.", true, true),
        ("Nexa.", "Apagá el escritorio.", true, false),
        ("¡Nexa!", "¡Prendé la luz!", false, true),
        ("Nexa!", "Apagá la luz del escritorio.", false, false),
        ("¡Nexa!", "Prendé el escritorio.", true, true),
        ("Nexa!", "¡Apagá el escritorio!", true, false),
        ("Nexa,", "prendé la luz.", false, true),
        ("Nexa,", "apagá la luz.", false, false),
        ("Nexa.", "Prendé la luz.", false, true),
        ("Nexa.", "Apagá la luz.", false, false),
    ];
    let mut failed = vec![];
    for (prefix, body, room, on) in pairs {
        let score = if room { 0.50 } else { 0.60 };
        let reference = format!("{prefix} {body}");
        let compact = format!("{prefix}{body}");
        let a = observe(&reference, clip(score), !on, Tail::Quiet).await?;
        assert!(a.confirmed(room, on), "reference {reference} {a:?}");
        let b = observe(&compact, clip(score), !on, Tail::Quiet).await?;
        if !b.confirmed(room, on) || a.turn["reason"] != b.turn["reason"] {
            failed.push(format!(
                "{compact}: path={} reason={} posts={:?}",
                b.turn["path"], b.turn["reason"], b.posts
            ));
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} pairs differ: {failed:?}",
        failed.len(),
        pairs.len()
    );
    Ok(())
}

// An ASR may render one pause as either an ellipsis character or
// exactly three dots followed by a space. Neither grants a plan on
// an unbound wake, two commands or arbitrary repeated separators.
#[tokio::test]
async fn one_spaced_ellipsis_preserves_the_confirmed_local_plan() -> Result {
    for prefix in ["Nexa… ", "Nexa... "] {
        for (body, on) in [
            ("Prendé el escritorio.", true),
            ("Apagá el escritorio.", false),
        ] {
            let text = format!("{prefix}{body}");
            let a = observe(&text, clip(0.91), !on, Tail::Quiet).await?;
            assert!(a.confirmed(true, on), "{text} {a:?}");
            observe(&text, clip(0.59), !on, Tail::Quiet)
                .await?
                .no_action(&text);
        }
    }
    Ok(())
}

#[tokio::test]
async fn spacing_does_not_repair_quotes_questions_aliases_or_multiple_delimiters() -> Result {
    for (prefix, body) in [
        ("Nexa!!", "Prendé la luz."),
        ("Nexa..", "Prendé el escritorio."),
        ("Nexa....", "Prendé el escritorio."),
        ("Nexa,,", "Prendé el escritorio."),
        ("Nexa.!", "Prendé el escritorio."),
        ("Nexa!", "¿Prendé la luz?"),
        ("Nexa,", "¿Prendé el escritorio?"),
        ("Nexa.", "prendé el escritorio?"),
        ("Nexa,", "«prendé el escritorio»"),
        ("¡Nexa!", "“prendé la luz”"),
        ("Nexa,", "no prendas el escritorio."),
        ("Nexa!", "No prendas la luz."),
        ("Nexa.", "Prendé el escritorio mañana."),
        ("Nexa,", "Prendé el escritorio, no, mejor apagalo."),
        ("Nexa!", "Prendé el escritorio y apagá la luz."),
        ("¡Nexa!", "Prendeme el escritorio, por favor."),
        ("Nexa!", "Prendé la luz del living."),
        ("¡Alexa!", "Prendé la luz."),
        ("Next up.", "Prendé el escritorio."),
    ] {
        for gap in [" ", ""] {
            let text = format!("{prefix}{gap}{body}");
            observe(&text, clip(0.91), false, Tail::Quiet)
                .await?
                .no_action(&text);
        }
    }
    for text in [
        "Nexa...Prendé el escritorio.",
        "Nexa…Prendé el escritorio.",
        "Nexa... ¿Prendé el escritorio?",
        "Nexa... «Prendé el escritorio».",
        "Nexa... Prendé el escritorio. No.",
        "Nexaapagá el escritorio.",
        "Nexaprendé la luz.",
        "Next up,prendé el escritorio.",
    ] {
        observe(text, clip(0.91), false, Tail::Quiet)
            .await?
            .no_action(text);
    }
    Ok(())
}

#[tokio::test]
async fn compact_spellings_cannot_relax_admission() -> Result {
    let room = "Nexa,prendé el escritorio.";
    let lamp = "¡Nexa!Prendé la luz.";
    let high = clip(0.88);
    for (text, packet, tail) in [
        (room, clip(0.499), Tail::Quiet),
        (lamp, clip(0.599), Tail::Quiet),
        (
            lamp,
            v1::AudioUtterance {
                uncontested_wake: false,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            lamp,
            v1::AudioUtterance {
                ambiguous_source: true,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            lamp,
            v1::AudioUtterance {
                parakeet_shadow_text: lamp.into(),
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            room,
            v1::AudioUtterance {
                parakeet_shadow_text: "Nexa, apagá el escritorio.".into(),
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            room,
            v1::AudioUtterance {
                kind: Kind::RecoveredCommand.into(),
                uncontested_wake: false,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            room,
            v1::AudioUtterance {
                leading_speech_cut: true,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (
            lamp,
            v1::AudioUtterance {
                leading_speech_cut: true,
                ..high.clone()
            },
            Tail::Quiet,
        ),
        (room, high.clone(), Tail::Continued),
        (room, high.clone(), Tail::Unspecified),
        (lamp, high.clone(), Tail::Continued),
        (lamp, high, Tail::Unspecified),
    ] {
        observe(text, packet, false, tail).await?.no_action(text);
    }
    Ok(())
}
