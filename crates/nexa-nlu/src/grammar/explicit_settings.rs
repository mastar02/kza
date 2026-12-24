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
        "dejame" | "déjame" => (
            Verb::Set,
            rest.strip_prefix("la luz ")
                .or_else(|| rest.strip_prefix("el brillo de la luz "))?,
        ),
        "poneme" => (Verb::Set, rest.strip_suffix(" el brillo de la luz")?),
        _ => return None,
    };
    absolute_percent(tail.strip_prefix("al ")?)?;
    Some((verb, tail))
}

fn absolute_percent(text: &str) -> Option<u8> {
    percentage_literal(text).filter(|level| (1..=100).contains(level))
}

// Recognizing a reported number is separate from validating a command.
pub(super) fn percentage_literal(text: &str) -> Option<u8> {
    let amount = if let Some(n) = text.strip_suffix('%') {
        n.strip_suffix(' ').unwrap_or(n)
    } else {
        text.strip_suffix(" por ciento")
            .or_else(|| text.strip_suffix(" porciento"))?
    };
    if amount.len() <= 3 && amount.bytes().all(|b| b.is_ascii_digit()) {
        amount.parse::<u8>().ok()
    } else if amount
        .chars()
        .all(|c| c.is_ascii_lowercase() || matches!(c, ' ' | 'á' | 'é' | 'í' | 'ó' | 'ú'))
    {
        slots::cardinal(&fold(amount))
    } else {
        None
    }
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
    setting_command(core, source, verb, tail)
}

fn setting_command(
    core: &str,
    source: Option<&str>,
    verb: Verb,
    tail: &str,
) -> Option<HomeCommand> {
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

fn ordinary_amount(body: &str) -> Option<&str> {
    [
        "poné la luz al ",
        "pone la luz al ",
        "poneme la luz al ",
        "poné el brillo de la luz al ",
        "pone el brillo de la luz al ",
    ]
    .into_iter()
    .find_map(|start| body.strip_prefix(start))
}

/// Syntax alone for a withdrawal. Do not infer a room or parse an action
/// from a cancelled request. The caller checks the name and boundaries.
pub fn has_light_percentage(body: &str) -> bool {
    !body.ends_with(['.', '!'])
        && (ordinary_amount(body).and_then(absolute_percent).is_some()
            || setting(body).is_some_and(|(_, tail)| tail.starts_with("al ")))
}

/// Check one complete, normalized body after the caller verified its
/// address and sentence boundaries. This does not strip a name, infer a
/// destination or enable a setting in the ordinary grammar or suggestions.
pub fn checked_light_percentage(body: &str, room: &str) -> Option<HomeCommand> {
    if room.is_empty() || body.ends_with(['.', '!']) {
        return None;
    }
    let source = Some(room);
    let (amount, command) = if let Some(amount) = ordinary_amount(body) {
        let GrammarMatch::Command(cmd) = super::parse_core(body, source) else {
            return None;
        };
        (amount, cmd)
    } else {
        let (verb, tail) = setting(body)?;
        (
            tail.strip_prefix("al ")?,
            setting_command(body, source, verb, tail)?,
        )
    };
    // Require the explicitly delimited number and the independently parsed
    // typed effect to agree, including the absence of other slots.
    let expected = super::Slots {
        brightness_pct: Some(absolute_percent(amount)?),
        ..Default::default()
    };
    (command.domain == Domain::Light
        && command.operation == Operation::SetLight
        && command.target.is_empty()
        && !command.room_only
        && command.room.as_deref() == source
        && command.slots == expected)
        .then_some(command)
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
    const DIM: [&str; 4] = [
        "bajame el brillo de la luz al cuarenta por ciento",
        "poneme al cuarenta por ciento el brillo de la luz",
        "dejame la luz al cuarenta por ciento",
        "déjame el brillo de la luz al cuarenta por ciento",
    ];

    fn direct(text: &str, source: Option<&str>) -> Option<HomeCommand> {
        direct_light_setting(&normalize_utterance(text), source)
    }

    #[test]
    fn only_direct_surfaces_match_the_original_light_settings() {
        for (forms, baseline, slots) in [
            (
                YELLOW.as_slice(),
                "cambiá la luz a amarillo",
                Slots {
                    rgb_color: Some([255, 255, 0]),
                    ..Slots::default()
                },
            ),
            (
                DIM.as_slice(),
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
                for &body in forms {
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
                format!("Nexa, dejame la luz al {spoken}."),
                format!("Nexa, déjame el brillo de la luz al {spoken}."),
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

    #[test]
    fn checked_percentages_equal_the_existing_typed_effect() {
        let room = "living";
        for level in 1..=100 {
            for unit in ["%", " %", " por ciento", " porciento"] {
                let amount = format!("{level}{unit}");
                assert_eq!(absolute_percent(&amount), Some(level));
                let ordinary = format!("poné la luz al {amount}");
                let GrammarMatch::Command(expected) = parse_core(&ordinary, Some(room)) else {
                    panic!("missing numeric level {level}");
                };
                assert_eq!(expected.slots.brightness_pct, Some(level));
                for (body, direct_only) in [
                    (ordinary, false),
                    (format!("poneme la luz al {amount}"), false),
                    (format!("pone el brillo de la luz al {amount}"), false),
                    (format!("bajame el brillo de la luz al {amount}"), true),
                    (format!("dejame la luz al {amount}"), true),
                    (format!("déjame el brillo de la luz al {amount}"), true),
                    (format!("poneme al {amount} el brillo de la luz"), true),
                ] {
                    assert_eq!(
                        checked_light_percentage(&body, room).as_ref(),
                        Some(&expected)
                    );
                    assert!(has_light_percentage(&body));
                    assert_eq!(has_explicit_light_setting(&body), direct_only);
                    assert_eq!(
                        direct(&format!("Nexa, {body}."), Some(room)).as_ref(),
                        direct_only.then_some(&expected)
                    );
                }
            }
        }
        for (amount, expected) in [
            ("uno por ciento", 1),
            ("veintidós por ciento", 22),
            ("treinta y nueve por ciento", 39),
            ("cien por ciento", 100),
        ] {
            assert_eq!(absolute_percent(amount), Some(expected));
            for body in [
                format!("poné la luz al {amount}"),
                format!("poneme al {amount} el brillo de la luz"),
            ] {
                assert_eq!(
                    checked_light_percentage(&body, room).and_then(|cmd| cmd.slots.brightness_pct),
                    Some(expected)
                );
            }
        }
    }

    #[test]
    fn vf159_padded_decimals_have_the_same_value_on_both_parsing_paths() {
        // The existing direct grammar limits the digit count to three
        // and checks 1..=100. Leading zeroes do not imply a fraction.
        let room = Some("living");
        for (raw, value) in [("01%", 1), ("001%", 1), ("040 por ciento", 40)] {
            let literal = format!("poné la luz al {raw}");
            let GrammarMatch::Command(expected) = parse_core(&literal, room) else {
                panic!("ordinary percentage not recognized");
            };
            assert_eq!(expected.slots.brightness_pct, Some(value));
            for (body, direct_only) in [
                (literal, false),
                (format!("bajame el brillo de la luz al {raw}"), true),
                (format!("poneme al {raw} el brillo de la luz"), true),
            ] {
                assert_eq!(has_explicit_light_setting(&body), direct_only);
                assert_eq!(
                    checked_light_percentage(&body, "living").as_ref(),
                    Some(&expected)
                );
                assert_eq!(
                    direct(&format!("Nexa, {body}."), room).as_ref(),
                    direct_only.then_some(&expected)
                );
            }
        }
    }

    #[test]
    fn no_partial_level_or_adjacent_clause_can_supply_an_absolute_percentage() {
        for amount in [
            "",
            "0%",
            "101%",
            "256%",
            "0001%",
            "000%",
            "00,1%",
            "0 por ciento",
            "40",
            "cuarenta",
            "+40%",
            "-40%",
            "4,5%",
            "4.0%",
            "40% por ciento",
            "40% menos",
            "40% o 70%",
            "mitad por ciento",
            "cuarenta coma cinco por ciento",
        ] {
            assert_eq!(absolute_percent(amount), None);
            for body in [
                format!("poné la luz al {amount}"),
                format!("bajame el brillo de la luz al {amount}"),
                format!("dejame la luz al {amount}"),
                format!("déjame el brillo de la luz al {amount}"),
                format!("poneme al {amount} el brillo de la luz"),
            ] {
                assert!(!has_light_percentage(&body));
                assert_eq!(checked_light_percentage(&body, "living"), None);
            }
        }
        for body in [
            "poné la luz al 40%?",
            "poné la luz al 40%, cancelá",
            "poné la luz al 40% y apagá la del hall",
            "poné la luz del hall al 40%",
            "poné la luz amarilla al 40%",
            "cambiame la luz a amarillo",
            "poneme al 40% el brillo de la luz.",
            "pone la luz al 40%. no",
            "no pongas la luz al 40%",
            "nexa, poné la luz al 40%",
            "poné la luz a la mitad",
        ] {
            assert!(!has_light_percentage(body));
            assert_eq!(checked_light_percentage(body, "living"), None);
        }
        assert_eq!(checked_light_percentage("poné la luz al 40%", ""), None);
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
            "dejame la luz",
            "dejame la luz del hall al 40%",
            "dejame el escritorio al 40%",
            "dejame la luz un 40%",
            "dejame la luz al 40% menos",
            "déjame la luz al 40% mañana",
            "dejame la luz al 40% o apagada",
            "dejame las luces al 40%",
            "dejame la luz a amarillo",
            "dejame la tele al 40%",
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
