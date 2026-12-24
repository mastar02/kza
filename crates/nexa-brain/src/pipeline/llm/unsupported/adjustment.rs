//! A short acknowledgement can stand for a light adjustment in the
//! preceding request. This is only a reason to withhold generated speech.
use nexa_nlu::{
    grammar::is_light_setting_value,
    normalize::{fold, normalize_utterance, without_terminal_courtesy},
};

use super::{QUOTES, SENTENCE_END};

fn without_prefix<'a>(text: &'a str, prefixes: &[&str]) -> &'a str {
    prefixes
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .unwrap_or(text)
}

fn value(text: &str) -> bool {
    is_light_setting_value(without_prefix(
        text,
        &["al ", "a ", "en ", "de color ", "en color "],
    ))
}

// The person might specify a different room, incompatible levels or a
// relative change. None of those entitles a model to announce success.
fn target(text: &str) -> bool {
    if let Some((one, other)) = text.split_once(" o ") {
        return value(one) && value(other);
    }
    if let Some(change) = text.strip_prefix("un ") {
        return [" mas baja", " mas alta", " menos", " mas"]
            .iter()
            .any(|suffix| change.strip_suffix(suffix).is_some_and(value));
    }
    if let Some((level, place)) = text.split_once(" en ")
        && value(level)
    {
        let mut words = place.split_whitespace();
        return matches!(words.next(), Some("el" | "la"))
            && words
                .next()
                .is_some_and(|w| w.chars().all(char::is_alphabetic))
            && words.next().is_none();
    }
    value(text)
}

pub(super) fn requested(text: &str) -> bool {
    if text.contains(QUOTES) || text.contains(['¿', '?']) {
        return false;
    }
    let normalized = fold(&normalize_utterance(text));
    let Some(request) = normalized
        .trim_start_matches('¡')
        .strip_prefix("nexa")
        .and_then(|t| t.strip_prefix([' ', ',', '.', '!', '…', '—']))
    else {
        return false;
    };
    let request = request.trim_start_matches([' ', '¡', '—', '.']);
    let body = without_terminal_courtesy(request).trim_end_matches(['.', '!']);
    let noun = without_prefix(
        body,
        &[
            "dejame ", "deja ", "pone ", "poneme ", "pon ", "bajame ", "subime ", "ajusta ",
        ],
    );
    let noun = noun.strip_prefix("el brillo de ").unwrap_or(noun);
    let Some(tail) = ["la luz ", "las luces ", "la lampara ", "las lamparas "]
        .iter()
        .find_map(|prefix| noun.strip_prefix(prefix))
    else {
        return false;
    };
    let local = without_prefix(tail, &["de aca ", "de aqui "]);
    // A noun by itself can refer to a story or a color. Only the local
    // fragment with an explicit value supplies a setting context.
    (noun != body || local != tail) && target(local)
}

pub(super) fn reports_change(text: &str) -> bool {
    text.split_inclusive(SENTENCE_END).any(|sentence| {
        if sentence.contains(['?', '¿']) {
            return false;
        }
        let folded = fold(&normalize_utterance(sentence));
        let part = folded.trim_matches([' ', '¡', '.', '!', '…']);
        if matches!(part, "listo" | "hecho" | "ya esta" | "ya quedo") {
            return true;
        }
        let rest = without_prefix(part, &["listo, ", "hecho, "]);
        let rest = rest.strip_prefix("ya ").unwrap_or(rest);
        ["quedo ", "esta ", "quedaron ", "estan "]
            .iter()
            .any(|verb| rest.strip_prefix(verb).is_some_and(value))
    })
}

#[cfg(test)]
mod tests {
    use super::super::reply_filter;

    #[test]
    fn only_a_request_for_a_light_setting_supplies_the_subject() {
        for prompt in [
            "Nexa, dejame la luz al 40%, por favor.",
            "Nexa, ¡dejame la luz al 40%!",
            "Nexa — dejame la luz al 40%.",
            "Nexa, dejame la luz al 40% en el dormitorio.",
            "Nexa, dejame la luz al 40% o al 30%.",
            "Nexa, dejame la luz un 40% más baja.",
            "Nexa, la luz de acá amarilla.",
            "Nexa… déjame el brillo de la luz al cuarenta por ciento.",
            "Nexa, poneme las luces de aquí de color amarillo.",
        ] {
            let unsupported = reply_filter(prompt);
            for reply in [
                "¡Listo!",
                "Hecho.",
                "Quedó al 40%.",
                "Ya está al cuarenta por ciento.",
                "Ya está al 0%.",
                "Listo, ya quedó en amarillo.",
                "Quedaron azules. Ya está.",
                "Por ejemplo, «Listo». Quedó al 25 %.",
            ] {
                assert!(unsupported(reply), "{prompt} -> {reply}");
            }
            for reply in [
                "La batería está al 40%.",
                "¿Quedó al 40%?",
                "No quedó al 40%.",
                "Si querés puedo bajarla al 40%.",
                "Listo para empezar.",
                "Por ejemplo, «Quedó al 40%».",
                "«Listo» es una cita.",
                "No cambié la luz.",
            ] {
                assert!(!unsupported(reply), "{prompt} -> {reply}");
            }
        }
    }

    #[test]
    fn keep_unrelated_percentages_and_end_markers() {
        for question in [
            "Nexa, ¿cuánta batería queda?",
            "Nexa, qué es la luz",
            "Nexa, la luz amarilla",
            "Nexa, ¿qué significa «dejame la luz al 40%»?",
            "Nexa, no me dejes la luz al 40%.",
            "Nexa, si llego dejame la luz al 40%.",
            "Nexa, dejame la luz al 40%. No, mejor no.",
        ] {
            for answer in [
                "Listo.",
                "Terminé de leer el texto. ¡Listo!",
                "Está al 40%.",
            ] {
                assert!(!reply_filter(question)(answer));
            }
            assert!(reply_filter(question)("Apagué la luz."));
        }
    }
}
