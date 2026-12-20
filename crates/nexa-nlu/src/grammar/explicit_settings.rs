//! Local light settings with a beneficiary or a preposed percentage.
//! Do not add these verbs to the shared device lexicon.

use crate::normalize::fold;

use super::lexicon::Verb;
use super::{Domain, GrammarMatch, HomeCommand, Operation, light, rooms, slots};

fn addressed(text: &str) -> Option<&str> {
    text.strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))
}

// Keep the preposition, article and complete object. A clause, quote,
// question, relative adjustment or another target cannot trail the value.
fn setting(core: &str) -> Option<(Verb, &str)> {
    let body = core.strip_suffix(['.', '!']).unwrap_or(core);
    let (verb, rest) = body.split_once(' ')?;
    let (verb, tail) = match verb {
        "cambiame" | "cambia" | "cambiá" => {
            let object = if verb == "cambiame" {
                rest
            } else {
                rest.strip_prefix("el color de ")?
            };
            let tail = object.strip_prefix("la luz ")?;
            return (tail == "a amarillo").then_some((Verb::Set, tail));
        }
        "bajame" => (Verb::Lower, rest.strip_prefix("el brillo de la luz ")?),
        "poneme" => (Verb::Set, rest.strip_suffix(" el brillo de la luz")?),
        _ => return None,
    };
    absolute_percent(tail.strip_prefix("al ")?).then_some((verb, tail))
}

fn absolute_percent(text: &str) -> bool {
    let amount = if let Some(n) = text.strip_suffix('%') {
        n.strip_suffix(' ').unwrap_or(n)
    } else if let Some(n) = text
        .strip_suffix(" por ciento")
        .or_else(|| text.strip_suffix(" porciento"))
    {
        n
    } else {
        return false;
    };
    let value = if amount.len() <= 3 && amount.bytes().all(|b| b.is_ascii_digit()) {
        amount.parse::<u8>().ok()
    } else if amount
        .chars()
        .all(|c| c.is_ascii_lowercase() || matches!(c, ' ' | 'á' | 'é' | 'í' | 'ó' | 'ú'))
    {
        slots::cardinal(&fold(amount))
    } else {
        None
    };
    matches!(value, Some(1..=100))
}

/// Syntax only, for a final withdrawal veto. The caller has already
/// checked the name. No target, slots, permission or operation are inferred.
pub fn has_explicit_light_setting(body: &str) -> bool {
    setting(body).is_some()
}

/// Only for the direct, independently verified voice route. Never enable
/// additional actions in the ordinary router, follow-ups or suggestions.
pub fn direct_light_setting(text: &str, source: Option<&str>) -> Option<HomeCommand> {
    let core = addressed(text)?;
    let (verb, tail) = setting(core)?;
    if !matches!(super::parse_core(core, source), GrammarMatch::Unclaimed) {
        return None;
    }
    let tail = fold(tail);
    let (Operation::SetLight, "", slots) = light::light(Some(verb), "luz", &tail).ok()?? else {
        return None;
    };
    let room = rooms::resolve_room("", source, Domain::Light, "luz").ok()?;
    Some(HomeCommand {
        domain: Domain::Light,
        operation: Operation::SetLight,
        target: String::new(),
        room,
        room_only: false,
        slots,
    })
}

/// Independent RGB check on the full normalized transcript. The caller
/// must compare the typed command with the original route before use.
pub fn direct_light_color(normalized_text: &str, source_room: Option<&str>) -> Option<HomeCommand> {
    let core = addressed(normalized_text)?;
    let (Verb::Set, "a amarillo") = setting(core)? else {
        return None;
    };
    let cmd = direct_light_setting(normalized_text, source_room)?;
    (cmd.domain == Domain::Light
        && cmd.operation == Operation::SetLight
        && cmd.target.is_empty()
        && !cmd.room_only
        && cmd.slots.brightness_pct.is_none()
        && cmd.slots.color_temp_kelvin.is_none()
        && cmd.slots.rgb_color.is_some())
    .then_some(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{Slots, inferred_home_command, parse_core};
    use crate::normalize::{normalize_utterance, strip_normalized_head};

    const YELLOW: [&str; 2] = [
        "cambiame la luz a amarillo",
        "cambiá el color de la luz a amarillo",
    ];
    const DIM: [&str; 2] = [
        "bajame el brillo de la luz al cuarenta por ciento",
        "poneme al cuarenta por ciento el brillo de la luz",
    ];

    fn direct(text: &str, source: Option<&str>) -> Option<HomeCommand> {
        direct_light_setting(&normalize_utterance(text), source)
    }

    #[test]
    fn only_direct_surfaces_match_the_original_light_settings() {
        for (forms, baseline, slots) in [
            (
                YELLOW,
                "cambiá la luz a amarillo",
                Slots {
                    rgb_color: Some([255, 255, 0]),
                    ..Slots::default()
                },
            ),
            (
                DIM,
                "bajá el brillo de la luz al cuarenta por ciento",
                Slots {
                    brightness_pct: Some(40),
                    ..Slots::default()
                },
            ),
        ] {
            for source in [None, Some("living"), Some("cocina")] {
                let expected = HomeCommand {
                    domain: Domain::Light,
                    operation: Operation::SetLight,
                    target: String::new(),
                    room: source.map(str::to_owned),
                    room_only: false,
                    slots: slots.clone(),
                };
                assert_eq!(
                    parse_core(baseline, source),
                    GrammarMatch::Command(expected.clone())
                );
                for body in forms {
                    let text = format!("Nexa, {body}.");
                    assert_eq!(direct(&text, source), Some(expected.clone()), "{text}");
                    assert_eq!(
                        direct_light_color(&normalize_utterance(&text), source),
                        slots.rgb_color.map(|_| expected.clone()),
                        "{text}"
                    );
                    // Neither a raw clause in a compound nor a model-suggested
                    // action has access to the extra addressed productions.
                    assert_eq!(parse_core(body, source), GrammarMatch::Unclaimed, "{body}");
                    assert_eq!(inferred_home_command(&text, &[], "living"), None, "{text}");
                }
            }
        }
    }

    #[test]
    fn absolute_levels_reuse_numeric_and_spoken_slots() {
        for (spoken, pct) in [
            ("1%", 1),
            ("16 %", 16),
            ("veintidós por ciento", 22),
            ("treinta y siete por ciento", 37),
            ("100%", 100),
        ] {
            for text in [
                format!("Nexa bajame el brillo de la luz al {spoken}!"),
                format!("Nexa, poneme al {spoken} el brillo de la luz."),
            ] {
                let Some(command) = direct(&text, Some("hall")) else {
                    panic!("missing setting: {text}");
                };
                assert_eq!(command.operation, Operation::SetLight);
                assert_eq!(
                    command.slots,
                    Slots {
                        brightness_pct: Some(pct),
                        ..Slots::default()
                    }
                );
                assert_eq!(command.room.as_deref(), Some("hall"));
                assert_eq!(
                    direct_light_color(&normalize_utterance(&text), Some("hall")),
                    None
                );
            }
        }
    }

    fn refused(text: &str) {
        let source = Some("living");
        let normalized = normalize_utterance(text);
        let core = strip_normalized_head(&normalized, &[]);
        let prior = parse_core(&core, source);
        assert!(!matches!(prior, GrammarMatch::Command(_)), "{text}");
        assert_eq!(direct_light_setting(&normalized, source), None, "{text}");
        assert_eq!(direct_light_color(&normalized, source), None, "{text}");
        assert_eq!(inferred_home_command(text, &[], "living"), None, "{text}");
    }

    #[test]
    fn stripped_context_cannot_create_a_direct_setting() {
        for body in YELLOW.into_iter().chain(DIM) {
            for text in [
                body.to_owned(),
                format!("Alexa, {body}."),
                format!("Nexus, {body}."),
                format!("Nexa, Alexa, {body}."),
                format!("Nexa, {body}, Nexa"),
                format!("Nexa, {body}, Alexa, por favor."),
                format!("¿Nexa, {body}?"),
                format!("Nexa, «{body}»."),
                format!("Nexa, el título es «{body}»."),
                format!("Nexa, no, {body}."),
                format!("Nexa, {body}. No, mejor no."),
                format!("Nexa, {body}, cancelá."),
                format!("Nexa, {body} y prendé la luz del hall."),
            ] {
                refused(&text);
            }
        }
    }

    #[test]
    fn incomplete_or_mixed_settings_remain_outside_this_route() {
        for body in [
            "no me cambies la luz a amarillo",
            "no me bajes el brillo de la luz al cuarenta por ciento",
            "cambiame a amarillo",
            "cambiame la luz del escritorio a amarillo",
            "cambiame la luz a rojo",
            "cambiá el color de la luz a amarillo y al 30%",
            "cambiá el color de la luz a amarillo o verde",
            "cambiame el aire a 22 grados",
            "cambié el color de la luz a amarillo",
            "cambie el color de la luz a amarillo",
            "bajame el brillo al 40%",
            "bajame el brillo de la luz un 40%",
            "bajame el brillo de la luz al 40% más",
            "bajame la persiana al 40%",
            "poneme al 40% el brillo de la luz del hall",
            "poneme al 40% el brillo de la tele",
        ] {
            refused(&format!("Nexa, {body}."));
        }
        for amount in [
            "0%",
            "101%",
            "-40%",
            "+40%",
            "4.5%",
            "40",
            "cuarenta",
            "cuarenta coma cinco por ciento",
            "40% o 60%",
            "40% menos",
            "40% por ciento",
        ] {
            refused(&format!("Nexa, poneme al {amount} el brillo de la luz."));
            refused(&format!("Nexa, bajame el brillo de la luz al {amount}."));
        }
    }
}
