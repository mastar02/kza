//! Narrow veto of a pending local lamp switch. The caller verifies the
//! no-change route, direct address, source, freshness and pending ownership.
//! This comparison cannot select an entity, dispatch anything or undo a POST.

use nexa_ha::Operation;
use nexa_nlu::normalize::{fold, normalize_utterance, without_terminal_courtesy, words};

/// Require a complete, matching prohibition in every available reading.
/// Check grammar before comparing tokens: words() alone loses quotes and '?'.
pub(super) fn matches(text: &str, shadow: &str, room: &str, pending: &Operation) -> bool {
    matches!(room, "escritorio" | "living" | "cocina" | "hall")
        && prohibition(text, room, pending)
        && (shadow.trim().is_empty()
            || (prohibition(shadow, room, pending) && words(text) == words(shadow)))
}

fn prohibition(raw: &str, room: &str, pending: &Operation) -> bool {
    if raw.chars().any(char::is_control) {
        return false;
    }
    let normalized = normalize_utterance(raw);
    let text = normalized.strip_prefix('¡').unwrap_or(&normalized);
    let Some(tail) = text.strip_prefix("nexa") else {
        return false;
    };
    let Some(body) = tail.strip_prefix([',', ' ']) else {
        return false;
    };
    let body = without_terminal_courtesy(body.trim_start());
    let body = body.strip_suffix(['.', '!']).unwrap_or(body);
    let body = body.strip_prefix('¡').unwrap_or(body);
    // Preserve every other boundary. A second clause or a quoted verb must
    // never become a withdrawal just because its folded words would fit.
    let folded = fold(body);
    let phrase = ["por ahora", "ahora", "todavia", "aun"]
        .iter()
        .find_map(|&qualifier| {
            folded
                .strip_prefix(qualifier)
                .and_then(|s| s.strip_prefix(' '))
                .or_else(|| {
                    folded
                        .strip_suffix(qualifier)
                        .and_then(|s| s.strip_suffix(' '))
                })
        })
        .unwrap_or(&folded);
    let Some(("no" | "nunca" | "jamas" | "tampoco", rest)) = phrase.split_once(' ') else {
        return false;
    };
    let Some((verb, target)) = rest.strip_prefix("me ").unwrap_or(rest).split_once(' ') else {
        return false;
    };
    if !matches!(
        (pending, verb),
        (Operation::TurnOff, "apagues" | "apague")
            | (
                Operation::TurnOn,
                "prendas" | "prenda" | "enciendas" | "encienda" | "encendas"
            )
    ) {
        return false;
    }

    // A room alone can include Cosmos. A pronoun could refer to another
    // fixture. Require the lamp noun even when a pending target is known.
    let Some(scope) = target
        .strip_prefix("la luz")
        .or_else(|| target.strip_prefix("las luces"))
    else {
        return false;
    };
    let prefixes = if room == "cocina" {
        [" de la ", " en la "]
    } else {
        [" del ", " en el "]
    };
    scope.is_empty()
        || prefixes
            .into_iter()
            .any(|prefix| scope.strip_prefix(prefix) == Some(room))
}

#[cfg(test)]
mod tests {
    use super::matches;
    use nexa_ha::Operation::{ActivateScene, SetTemperature, TurnOff, TurnOn};

    #[test]
    fn local_lamp_and_operation_must_both_match() {
        let rooms = [
            ("escritorio", "del escritorio"),
            ("living", "del living"),
            ("cocina", "de la cocina"),
            ("hall", "del hall"),
        ];
        for (room, suffix) in rooms {
            for text in [
                "Nexa, no apagues la luz",
                "Nexa, todavía no apagues la luz",
                "Nexa, no apagues las luces",
                "¡Nexa, no me apagués las luces, por favor!",
            ] {
                assert!(matches(text, "", room, &TurnOff), "{text}");
                assert!(!matches(text, text, room, &TurnOn), "{text}");
            }
            assert!(matches("Nexa, no prendas la luz", "   ", room, &TurnOn));
            for (verb, op) in [("apagues", TurnOff), ("enciendas", TurnOn)] {
                let text = format!("Nexa, no {verb} la luz {suffix}.");
                let shadow = format!("NEXA no {verb} la luz {suffix}");
                for (source, _) in rooms {
                    assert_eq!(matches(&text, &shadow, source, &op), room == source);
                }
            }
        }
    }

    #[test]
    fn neither_reading_can_supply_missing_authority_or_an_object() {
        let valid = "Nexa, no apagues la luz";
        for text in [
            "¿Nexa, no apagues la luz?",
            "Nexa, ¿no apagues la luz?",
            "Nexa, no apagues la luz?",
            "Nexa, «no apagues la luz»",
            "Nexa, no apagues. La luz",
            "Nexa, no, apagues la luz",
            "Dijo Nexa, no apagues la luz",
            "Nexa, dijo que no apagues la luz",
            "Alexa, no apagues la luz",
            "Nesa, no apagues la luz",
            "Nexa,no apagues la luz o el aire",
            "No apagues la luz",
            "Nexa, no la apagues",
            "Nexa, no apagues",
            "Nexa, no apagues el escritorio",
            "Nexa, no apagues el aire",
            "Nexa, no apagues la luz del living",
            "Nexa, no apagues la luz de toda la casa",
            "Nexa, no apagues la luz del escritorio y del living",
            "Nexa, no prendas la luz",
            "Nexa, apagá la luz",
            "Nexa, no apagues la luz mañana",
            "...",
        ] {
            assert!(!matches(text, "", "escritorio", &TurnOff), "{text}");
            assert!(!matches(valid, text, "escritorio", &TurnOff), "{text}");
        }
        assert!(!matches(
            valid,
            "Nexa, no apagues las luces",
            "hall",
            &TurnOff
        ));
        assert!(!matches(valid, "", "", &TurnOff));
        assert!(!matches(valid, "", "otra", &TurnOff));
        assert!(!matches(valid, "", "hall", &ActivateScene));
        assert!(!matches(
            valid,
            "",
            "hall",
            &SetTemperature { temperature: 22.0 }
        ));
    }
}
