//! Parse device commands and dispatch domain-specific settings.

use crate::normalize::{fold, prefix};

use super::guards::{non_immediate, security_order};
use super::lexicon::{Verb, action, entity_at};
use super::light::light;
use super::rooms::{has_multiple_targets, resolve_room};
use super::slots::{bounded_percent, number};
use super::{
    CommandParts, Domain, GrammarBlock, GrammarMatch, HomeClarification, HomeCommand, HvacMode,
    Operation, Slots,
};

pub(crate) fn parse_core(core: &str, source_room: Option<&str>) -> GrammarMatch {
    if security_order(core) {
        return GrammarMatch::Blocked(GrammarBlock::Security);
    }
    if let Some(reason) = non_immediate(core) {
        return GrammarMatch::Blocked(reason);
    }
    let folded = fold(
        core.trim_start_matches(['¡', '¿', '?'])
            .trim_end_matches(['!', '.', ',', '?', '¿']),
    );
    let after_greeting = ["buenos dias", "buen dia", "buenas tardes", "buenas noches"]
        .iter()
        .find_map(|greeting| {
            let tail = folded.strip_prefix(greeting)?;
            let rest = tail.trim_start_matches([',', '.', ':', ';', ' ']);
            (!rest.is_empty() && tail.len() != rest.len()).then_some(rest)
        })
        .unwrap_or(folded.as_str());
    let polite = ["podes ", "puedes ", "podrias ", "podria ", "podre "]
        .iter()
        .find_map(|lead| after_greeting.strip_prefix(lead));
    // Test the full surface before discarding edge punctuation. A
    // trailing exclamation or period must not erase a question mark.
    let direct_question = core.contains(['¿', '?']);
    if (direct_question && polite.is_none()) || after_greeting.contains([';', '?', '¿']) {
        return GrammarMatch::Unclaimed;
    }
    let core = polite.unwrap_or(after_greeting);
    let core = core.strip_suffix(" ahora").unwrap_or(core);
    // Both "aprendé" and a misheard "prendé" are plausible. Even two
    // recognizers agreeing on the former cannot authorize an activation.
    if let Some(("aprende" | "aprender", target)) =
        core.strip_prefix("a ").unwrap_or(core).split_once(' ')
    {
        let target = trim_article(target.strip_prefix("a ").unwrap_or(target));
        let noun = target.split_whitespace().next().unwrap_or_default();
        let unclear = if super::canonical_room(target).is_some() {
            HomeClarification::RoomVerb
        } else if entity_at(noun) == Some(Domain::Light) || super::canonical_room(noun).is_some() {
            HomeClarification::LightVerb
        } else {
            return GrammarMatch::Unclaimed;
        };
        return GrammarMatch::Blocked(GrammarBlock::Clarify(unclear));
    }
    let (raw_head, rest) = core.split_once(' ').unwrap_or((core, ""));
    let head = raw_head.trim_end_matches(',');
    let verb = action(head);
    if matches!(verb, Some(Verb::On | Verb::Set)) {
        let scene = rest
            .strip_prefix("una ")
            .unwrap_or_else(|| trim_article(rest));
        if scene == "escena"
            || super::split_scene_qualifier(scene).is_some_and(|(name, room)| {
                name == "escena" && super::canonical_room(room).is_some()
            })
        {
            return GrammarMatch::Blocked(GrammarBlock::Clarify(HomeClarification::SceneName));
        }
    }
    let light_first = super::light::light_first(core);
    let rest = light_first
        .as_deref()
        .unwrap_or_else(|| trim_article(if verb.is_some() { rest } else { core }));
    let (noun, tail) = rest.split_once(' ').unwrap_or((rest, ""));
    let clitic_on_off = matches!(
        head,
        "prendela"
            | "prendelo"
            | "prenderla"
            | "prenderlo"
            | "encendela"
            | "encendelo"
            | "encenderla"
            | "encenderlo"
            | "apagala"
            | "apagalo"
            | "apagarla"
            | "apagarlo"
    );
    // If the user repeated the exact same clitic command ("Nexa, apagalo, nexa, apagalo"),
    // collapse the repeated wake+clitic tail so fast domotics executes immediately.
    let repeated_clitic = clitic_on_off
        && !rest.is_empty()
        && crate::normalize::words(rest)
            .split_whitespace()
            .all(|word| {
                word == head
                    || crate::normalize::WAKE_WORDS.contains(&word)
                    || matches!(word, "neska" | "nexca")
            });
    let clitic_level = matches!(
        head,
        "ponela" | "ponelo" | "subila" | "subilo" | "bajala" | "bajalo"
    ) && !rest.is_empty();
    let (verb, domain, tail) = match entity_at(noun) {
        Some(Domain::Climate) if noun == "aire" && prefix(tail, "acondicionado") => (
            verb,
            Domain::Climate,
            tail.strip_prefix("acondicionado")
                .unwrap_or(tail)
                .trim_start(),
        ),
        Some(Domain::Light) if noun == "brillo" => (
            verb,
            Domain::Light,
            tail.strip_prefix("de la luz ")
                .or_else(|| tail.strip_prefix("de las luces "))
                .unwrap_or(tail),
        ),
        Some(domain) => (verb, domain, tail),
        None if (clitic_on_off || clitic_level) && core.split_whitespace().count() <= 6 => {
            (verb, Domain::Light, if repeated_clitic { "" } else { rest })
        }
        None if matches!(verb, Some(Verb::On | Verb::Off))
            && super::canonical_room(noun).is_some() =>
        {
            (verb, Domain::Light, rest)
        }
        None => return GrammarMatch::Unclaimed,
    };
    let parsed = if domain == Domain::Light {
        light(verb, noun, tail)
    } else {
        extended(domain, verb, tail)
    };
    let (operation, target, slots) = match parsed {
        Ok(Some(value)) => value,
        Ok(None) => return GrammarMatch::Unclaimed,
        Err(reason) => return GrammarMatch::Blocked(reason),
    };
    let fixture = domain == Domain::Light
        && !matches!(noun, "luz" | "luces" | "brillo")
        && entity_at(noun).is_some();
    let room = if domain == Domain::Scene {
        None
    } else {
        match resolve_room(target, source_room, domain, noun) {
            Ok(room) => room,
            Err(reason) => return GrammarMatch::Blocked(reason),
        }
    };
    let target = if fixture {
        [noun, target].join(" ").trim_end().to_owned()
    } else {
        target.to_owned()
    };
    let room_only = domain == Domain::Light
        && matches!(operation, Operation::On | Operation::Off)
        && entity_at(noun).is_none()
        && !clitic_on_off
        && !clitic_level
        && super::canonical_room(noun).is_some()
        && rest == noun;
    GrammarMatch::Command(HomeCommand {
        room_only,
        domain,
        operation,
        target,
        room,
        slots,
    })
}

fn trim_article(text: &str) -> &str {
    ["el ", "la ", "los ", "las "]
        .iter()
        .find_map(|p| text.strip_prefix(p))
        .unwrap_or(text)
}

fn extended(domain: Domain, verb: Option<Verb>, tail: &str) -> CommandParts<'_> {
    let Some(verb) = verb else {
        return Ok(None);
    };
    let mut slots = Slots::default();
    let (operation, target) = match (domain, verb) {
        (Domain::Scene, Verb::On | Verb::Set) if !tail.is_empty() => {
            (Operation::ActivateScene, tail)
        }
        (Domain::Climate, Verb::Set | Verb::On) => {
            if matches!(verb, Verb::Set)
                && let Some(m) = TEMPERATURE_SETTING.captures(tail)
                && let Some(value) = number(m[2].trim())
            {
                if !(10.0..=35.0).contains(&value) {
                    return Err(GrammarBlock::InvalidTemperature);
                }
                slots.temperature = Some(value);
                (
                    Operation::SetTemperature,
                    m.get(1).map_or("", |m| m.as_str()),
                )
            } else if let Some(m) = HVAC_MODE.captures(tail) {
                slots.hvac_mode = Some(match &m[2] {
                    "apagado" | "apagada" | "off" => HvacMode::Off,
                    "frio" | "fria" | "refrigeracion" => HvacMode::Cool,
                    "calor" | "calefaccion" => HvacMode::Heat,
                    "seco" | "deshumidificacion" | "deshumidificar" => HvacMode::Dry,
                    "ventilacion" | "solo ventilador" => HvacMode::FanOnly,
                    _ => HvacMode::Auto,
                });
                if matches!(verb, Verb::On) && slots.hvac_mode == Some(HvacMode::Off) {
                    return Err(GrammarBlock::Incomplete);
                }
                (Operation::SetHvacMode, m.get(1).map_or("", |m| m.as_str()))
            } else if matches!(verb, Verb::On) {
                (Operation::On, tail)
            } else {
                return Err(GrammarBlock::Incomplete);
            }
        }
        (Domain::Climate, Verb::Off) => {
            slots.hvac_mode = Some(HvacMode::Off);
            (Operation::SetHvacMode, tail)
        }
        (Domain::Fan, Verb::On) => (Operation::On, tail),
        (Domain::Fan, Verb::Off) => (Operation::Off, tail),
        (Domain::Cover, Verb::Set | Verb::Raise | Verb::Lower | Verb::Open | Verb::Close) => {
            if let Some(m) = COVER_POSITION.captures(tail) {
                slots.position = Some(
                    number(m[2].trim())
                        .and_then(bounded_percent)
                        .ok_or(GrammarBlock::Incomplete)?,
                );
                (
                    Operation::SetCoverPosition,
                    m.get(1).map_or("", |m| m.as_str()),
                )
            } else if MALFORMED_COVER_POSITION.is_match(tail) {
                return Err(GrammarBlock::Incomplete);
            } else {
                let operation = match verb {
                    Verb::Raise | Verb::Open => Operation::OpenCover,
                    Verb::Lower | Verb::Close => Operation::CloseCover,
                    _ => return Err(GrammarBlock::Incomplete),
                };
                (operation, tail)
            }
        }
        (Domain::Cover, Verb::Stop) => (Operation::StopCover, tail),
        (Domain::MediaPlayer, Verb::Set | Verb::Play) => (Operation::MediaPlay, tail),
        (Domain::MediaPlayer, Verb::Pause | Verb::Stop) => (Operation::MediaPause, tail),
        (Domain::MediaPlayer, Verb::Next) => (Operation::MediaNext, tail),
        (Domain::Scene | Domain::Climate | Domain::Cover, _) => {
            return Err(GrammarBlock::Incomplete);
        }
        _ => return Ok(None),
    };
    if domain != Domain::Scene && has_multiple_targets(target) {
        return Err(GrammarBlock::Incomplete);
    }
    Ok(Some((operation, target, slots)))
}

regex_patterns! {
    TEMPERATURE_SETTING => r"^(?:(.*?) )?(?:a|en) (.+?)(?: *(?:grados?(?: celsius| centigrados)?|° *c|celsius))?$";
    // Try an unqualified mode first so "en" and "modo" don't become room names.
    HVAC_MODE => r"^(?:(.*?) )??(?:en )?(?:modo )?(apagado|apagada|off|frio|fria|refrigeracion|calor|calefaccion|seco|deshumidificacion|deshumidificar|ventilacion|solo ventilador|automatico|automatica|auto)$";
    COVER_POSITION => r"^(?:(.*?) )?(?:al?|hasta el) (.+?) *(?:%|por ciento|porciento)$";
    MALFORMED_COVER_POSITION => r"\b(?:al?|hasta el) [0-9]|%|\bporciento\b|\bpor ciento\b";
}
