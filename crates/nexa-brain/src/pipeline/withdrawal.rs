//! Narrow veto of a pending local lamp switch. The caller verifies the
//! rejection, direct address, source, freshness and pending ownership.
//! This comparison cannot select an entity, dispatch anything or undo a POST.

use nexa_ha::Operation;
use nexa_nlu::{
    gate::GateReason,
    grammar::GrammarBlock,
    normalize::{fold, normalize_utterance, without_terminal_courtesy, words},
    router_engine::{Route, RoutedTurn},
};

// ASR can omit the inverted opening mark. The closing mark must
// still touch the literal name and be separated from the prohibition.
const EXCLAMATION: &str = "! ";

fn after_name(text: &str) -> Option<&str> {
    text.strip_prefix('¡').unwrap_or(text).strip_prefix("nexa")
}

/// The standalone vocative is not a notice. Only a rejected negation
/// can reach the pending switch's full two-reading and target checks.
pub(super) fn exclaimed_rejection(turn: &RoutedTurn) -> bool {
    matches!(turn.route, Route::Rejected)
        && !turn.acceptance.accept
        && turn.acceptance.reason == GateReason::NonImmediate(GrammarBlock::Negation)
        && after_name(&turn.decision.normalized_text)
            .is_some_and(|tail| tail.starts_with(EXCLAMATION))
}

/// Require a complete, matching prohibition in every available reading.
/// Check grammar before comparing tokens: words() alone loses quotes and '?'.
pub(super) fn matches(text: &str, shadow: &str, room: &str, pending: &Operation) -> bool {
    matches!(room, "escritorio" | "living" | "cocina" | "hall")
        && prohibition(text, room, pending)
        && (shadow.trim().is_empty()
            || (prohibition(shadow, room, pending) && words(text) == words(shadow)))
}

/// A narrow subset of the NLU head syntax, only after the rejection gate.
/// Keep the literal name, one pause and at most one courtesy. Stripping the
/// general wake/alias list here would also erase competing recipients.
fn addressed_body(text: &str) -> Option<&str> {
    let tail = after_name(text)?;
    let paused = tail.trim_start();
    let body = paused
        .strip_prefix("...")
        .or_else(|| paused.strip_prefix(['.', '…', '—', '–']))
        .or_else(|| tail.strip_prefix(EXCLAMATION))
        .or_else(|| tail.strip_prefix([',', ' ']))?
        .trim_start();
    let terminal = without_terminal_courtesy(body);
    if terminal != body {
        return Some(terminal);
    }
    Some(
        ["por favor", "porfa"]
            .into_iter()
            .find_map(|lead| body.strip_prefix(lead)?.strip_prefix([',', ' ']))
            .unwrap_or(body)
            .trim_start(),
    )
}

fn prohibition(raw: &str, room: &str, pending: &Operation) -> bool {
    if raw.chars().any(char::is_control) {
        return false;
    }
    let normalized = normalize_utterance(raw);
    let Some(body) = addressed_body(&normalized) else {
        return false;
    };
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
    fn a_single_pause_does_not_consume_any_body_punctuation_or_other_name() {
        let valid = "Nexa. No apagues la luz.";
        for head in ["Nexa…", "Nexa...", "Nexa —", "Nexa –", "Nexa."] {
            let text = format!("{head} No apagués la luz");
            for tail in ["", ", por favor.", " porfa!"] {
                let primary = format!("{text}{tail}");
                assert!(matches(&primary, "", "living", &TurnOff), "{primary}");
            }
            assert!(matches(valid, &text, "living", &TurnOff), "{head}");
            assert!(!matches(&text, "", "living", &TurnOn), "{head}");
        }
        let polite = "Nexa, por favor, no apagues la luz";
        assert!(matches(
            polite,
            "Nexa… por favor no apagues la luz",
            "living",
            &TurnOff
        ));
        assert!(!matches(polite, valid, "living", &TurnOff));
        for text in [
            "Nexa.com no apagues la luz.",
            "Nexa.no, no apagues la luz.",
            "Nexa.no no apagues la luz.",
            "Nexa.. No apagues la luz.",
            "Nexa., no apagues la luz.",
            "Nexa , no apagues la luz.",
            "Nexa.... No apagues la luz.",
            "Nexa. ¿No apagues la luz?",
            "Nexa. «No apagues la luz»",
            "Nexa… no apagues. La luz.",
            "Nexa. No apagues la luz, Alexa.",
            "Nexa. Por favor, Nexa, no apagues la luz.",
            "Nexa. Alexa, no apagues la luz.",
            "Nexa… por favor, no apagues la luz, porfa.",
            "Nexa. Por favor, no apagues la luz del escritorio.",
            "Nexa. Por favor, no apagues la luz y prendé el aire.",
            "Nexa… por favor, no apagues el living.",
            "Nexa. Por favor, no la apagues.",
        ] {
            assert!(!matches(text, "", "living", &TurnOff), "{text}");
            assert!(!matches(valid, text, "living", &TurnOff), "{text}");
        }
    }

    #[test]
    fn a_joined_period_still_requires_the_entire_prohibition() {
        // Without a space, "no" can be the first word of the prohibition.
        // A separate domain component before the negation cannot disappear.
        let joined = "Nexa.no apagues la luz.";
        assert!(matches(joined, "", "escritorio", &TurnOff));
        assert!(!matches(joined, "", "escritorio", &TurnOn));
        assert!(!matches("Nexa.no", "", "escritorio", &TurnOff));
    }

    #[test]
    fn an_exclaimed_name_is_only_a_pending_veto_never_a_notice() {
        use nexa_nlu::{
            gate::GateReason,
            grammar::GrammarBlock,
            router_engine::{Route, RouteContext, RouterEngine},
        };
        let router = RouterEngine::default();
        for (text, recognized) in [
            ("¡Nexa, no apagues la luz!", true),
            ("¡Nexa, no apagues la luz.", true),
            ("¡Nexa! No apagues la luz.", false),
            ("Nexa! No apagues la luz.", false),
            ("¡Nexa! Por favor, no apagues la luz.", false),
            ("¡Nexa! No apagues la luz, por favor.", false),
            ("Nexa! Porfa, no apagues la luz.", false),
            ("Nexa! No apagues la luz, porfa.", false),
        ] {
            let turn = router.route(
                text,
                RouteContext {
                    source_room: Some("escritorio"),
                    acoustic_wake: true,
                    wake_score: 0.8,
                    rms: 0.3,
                    ..RouteContext::default()
                },
            );
            assert_eq!(turn.route, Route::Rejected);
            assert_eq!(
                turn.acceptance.reason,
                GateReason::NonImmediate(GrammarBlock::Negation)
            );
            assert_eq!(router.rejected_light_switch(&turn), recognized);
            assert_eq!(super::exclaimed_rejection(&turn), !recognized);
            assert!(matches(text, "", "escritorio", &TurnOff));
        }
    }

    #[test]
    fn a_standalone_vocative_cannot_supply_an_address_or_repair_quotes() {
        let valid = "¡Nexa! No apagues la luz.";
        for text in [
            "¡Nexa!No apagues la luz.",
            "Nexa!No apagues la luz.",
            "Nexa ! No apagues la luz.",
            "Nexa!! No apagues la luz.",
            "¡¡Nexa! No apagues la luz.",
            "Nexa! Por favor, no apagues la luz, por favor.",
            "¡Nexa! Por favor, no la apagues.",
            "¡Nexa! Por favor, no apagues la luz. No prendas el aire.",
            "¡Nexa!! No apagues la luz.",
            "«¡Nexa! No apagues la luz.»",
            "¡Nexa! ¿No apagues la luz?",
            "¡Nexa! «No apagues la luz».",
            "¡Nexa! Alexa, no apagues la luz.",
            "¡Nexa! No apagues la luz del living.",
            "¡Nexa! No apagues la luz de pie.",
            "¡Nexa! No apagues la luz y cerrá la puerta.",
            "¡Nexa! No prendas la luz.",
            "¡Nexa! No la apagues.",
        ] {
            assert!(!matches(text, "", "escritorio", &TurnOff), "{text}");
            assert!(!matches(valid, text, "escritorio", &TurnOff), "{text}");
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
