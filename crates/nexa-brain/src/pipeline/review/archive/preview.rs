//! Closed vocabulary for a hypothetical local interpretation. This module has
//! no action client, actor, permissions, turn history, or reference to Brain.
//! Called only on a private page read, never when admitting a live turn.
use std::sync::LazyLock;

use nexa_nlu::{
    grammar::{Domain, HomeCommand, HomeStateQuery, Operation},
    normalize::words,
    router_engine::{Route, RouteContext, RouterEngine, RouterSettings},
    world::ClockQuery,
};
use serde_json::{Value, json};

static GRAMMAR: LazyLock<RouterEngine> = LazyLock::new(|| {
    RouterEngine::new(RouterSettings {
        wake_words: vec!["nexa".into()],
        ..Default::default()
    })
});

pub(super) fn named(text: &str) -> bool {
    words(text).split_whitespace().next() == Some("nexa")
}

fn target(room: &str) -> &'static str {
    match room {
        "escritorio" => "escritorio",
        "living" => "living",
        "cocina" => "cocina",
        "hall" => "hall",
        _ => "other",
    }
}

type Guess = (&'static str, Option<&'static str>, Option<u8>);

fn device(command: &HomeCommand) -> Guess {
    let room = command
        .room
        .as_deref()
        .filter(|r| !r.is_empty())
        .map(target);
    let slot = &command.slots;
    let intent = match (command.domain, command.operation) {
        (Domain::Light, Operation::On) if command.room_only => "room_on",
        (Domain::Light, Operation::Off) if command.room_only => "room_off",
        (Domain::Light, Operation::On) => "light_on",
        (Domain::Light, Operation::Off) => "light_off",
        (Domain::Light, Operation::SetLight) => {
            if slot.rgb_color == Some([255, 255, 0]) && slot.brightness_pct.is_none() {
                "yellow"
            } else if slot.rgb_color.is_none()
                && slot.color_temp_kelvin.is_none()
                && let Some(n @ 0..=100) = slot.brightness_pct
            {
                return ("brightness", room, Some(n));
            } else {
                "light_setting"
            }
        }
        (Domain::Climate, Operation::On) if slot.hvac_mode.is_none() => "clarify",
        (Domain::Climate, _) => "climate",
        (Domain::Scene, _) => "scene",
        _ => return ("unknown", None, None),
    };
    (intent, room, None)
}

fn predict(text: &str, source: &str) -> Guess {
    // Bound operator work for a page of long conversations. No synthetic
    // confidence, speaker identity, control context, or acoustic wake.
    if text.len() > 512 {
        return ("unknown", None, None);
    }
    let turn = GRAMMAR.route(
        text,
        RouteContext {
            source_room: (!source.is_empty()).then_some(source),
            ..Default::default()
        },
    );
    if let Some(query) = GRAMMAR.home_state_query(&turn, source) {
        return match query {
            HomeStateQuery::Light(room)
            | HomeStateQuery::Climate(room)
            | HomeStateQuery::RoomTemperature(room)
                if room.is_empty() =>
            {
                ("clarify", None, None)
            }
            HomeStateQuery::Light(room) => ("light_state", Some(target(&room)), None),
            HomeStateQuery::Climate(room) => ("climate_state", Some(target(&room)), None),
            HomeStateQuery::RoomTemperature(room) => ("temperature", Some(target(&room)), None),
            HomeStateQuery::Clarify => ("clarify", None, None),
        };
    }
    let intent = match turn.route {
        Route::Domotics(cmd) => return device(&cmd),
        Route::Rejected | Route::RefusalOnly => "blocked",
        Route::RoomRequired => "clarify",
        Route::Compound(_) => "compound",
        Route::Time(ClockQuery::Time) => "time",
        Route::Weather(_)
            if words(text)
                .split_whitespace()
                .any(|t| matches!(t, "temperatura" | "grados")) =>
        {
            "temperature"
        }
        _ => "unknown",
    };
    (intent, None, None)
}

pub(super) fn guess(text: Option<&str>, source: &str) -> Value {
    let Some(text) = text else { return Value::Null };
    let (intent, target, percent) = predict(text, source);
    json!({"named":named(text),"intent":intent,"target":target,"percent":percent})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_grammar_uses_only_a_closed_vocabulary_and_no_effects() {
        for (text, intent, room) in [
            ("Nexa, prendé la luz", "light_on", Some("living")),
            ("Nexa, apagá el escritorio", "room_off", Some("escritorio")),
            ("Nexa, poné la luz amarilla", "yellow", Some("living")),
            (
                "Nexa, poné la luz al 40 por ciento",
                "brightness",
                Some("living"),
            ),
            (
                "Nexa, ¿cómo está la luz del escritorio?",
                "light_state",
                Some("escritorio"),
            ),
            ("Nexa, ¿qué hora es?", "time", None),
            ("Nexa, ¿qué temperatura hace?", "temperature", None),
            ("Nexa, no apagues la luz", "blocked", None),
        ] {
            let g = guess(Some(text), "living");
            assert_eq!(g["intent"], intent, "{text}");
            assert_eq!(g["target"].as_str(), room, "{text}");
            assert_eq!(g["named"], true);
            assert_eq!(
                g["percent"].as_u64(),
                (intent == "brightness").then_some(40)
            );
        }
        assert!(guess(None, "hall").is_null());
        assert_eq!(guess(Some("Prendé la luz"), "fixture")["target"], "other");
        assert!(!named("Nexus prendé la luz"));
        assert!(!named("Cuando digo Nexa, prendé la luz"));
        assert!(named("¡Nexa!"));
        let long = "Nexa ".repeat(110);
        let g = guess(Some(&long), "hall");
        assert_eq!(g["intent"], "unknown");
        assert!(!g.to_string().contains("Nexa"));
    }
}
