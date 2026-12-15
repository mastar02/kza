//! Paired synthetic readings differ by one space, never by the acoustic evidence.
//! Use a fresh home for each trial. Both setup and observation stay on loopback.
use super::*;
use v1::CommandTailState as Tail;

const ID: &str = "punctuation";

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
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    // Turning off must start from a confirmed ON, even when another
    // transcription under test failed to switch the lights on.
    if initial_on {
        let seed = h
            .client
            .execute_home_action(panel("seed", "turn_on"))
            .await?
            .into_inner();
        assert_eq!(seed.status, "confirmed");
        assert_eq!(sent(&ha).await, ["light/turn_on", "switch/turn_on"]);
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
    drop(events);
    h.stop().await?;
    let posts = sent(&ha)
        .await
        .into_iter()
        .skip(if initial_on { 2 } else { 0 })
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

#[tokio::test]
async fn spacing_does_not_repair_quotes_questions_aliases_or_multiple_delimiters() -> Result {
    for (prefix, body) in [
        ("Nexa!!", "Prendé la luz."),
        ("Nexa...", "Prendé el escritorio."),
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
