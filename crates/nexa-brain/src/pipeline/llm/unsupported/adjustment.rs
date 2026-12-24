//! A short acknowledgement can stand for a light adjustment in the
//! preceding request. This is only a reason to withhold generated speech.
use nexa_nlu::{
    grammar::{canonical_room, is_light_setting_value},
    normalize::{fold, normalize_utterance, without_terminal_courtesy},
};

use super::{QUOTES, SENTENCE_END};

fn without_prefix<'a>(text: &'a str, prefixes: &[&str]) -> &'a str {
    prefixes
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .unwrap_or(text)
}

// Recognize syntax for withholding speech, never for controlling a device.
fn value(text: &str) -> bool {
    let raw = without_prefix(text, &["al ", "a ", "de color ", "en color ", "en "]);
    is_light_setting_value(raw)
        || matches!(
            raw,
            "la mitad"
                | "minimo"
                | "maximo"
                | "mas tenue"
                | "mas baja"
                | "mas alta"
                | "calida"
                | "calido"
                | "fria"
                | "frio"
        )
        || (raw.chars().all(char::is_alphabetic)
            && ["s", "es"]
                .iter()
                .any(|suffix| raw.strip_suffix(suffix).is_some_and(is_light_setting_value)))
}

// Recognize relative changes even when a model omits the subject.
fn amount(text: &str) -> bool {
    if let Some((one, other)) = text.split_once(" o ") {
        return value(one) && value(other);
    }
    let change = text.strip_prefix("un ").unwrap_or(text);
    let level = [" mas baja", " mas alta", " menos", " mas"]
        .iter()
        .find_map(|suffix| change.strip_suffix(suffix))
        .unwrap_or(change);
    value(level)
}

fn target(text: &str) -> bool {
    if amount(text) {
        return true;
    }
    // An article is insufficient. "En el cuento" is not a room.
    for prep in ["del ", "de la ", "en el ", "en la "] {
        if let Some((place, level)) = text
            .strip_prefix(prep)
            .and_then(|tail| tail.split_once(' '))
            && canonical_room(place).is_some()
            && amount(level)
        {
            return true;
        }
        if let Some((level, place)) = text.rsplit_once(prep)
            && let Some(level) = level.strip_suffix(' ')
            && canonical_room(place).is_some()
            && amount(level)
        {
            return true;
        }
    }
    false
}

fn courtesy(text: &str) -> &str {
    without_prefix(text, &["por favor, ", "por favor ", "porfa, ", "porfa "])
}

fn request_object(text: &str) -> Option<(&str, bool)> {
    let name = text.trim_start_matches(['¡', '¿']).strip_prefix("nexa")?;
    let request = name
        .strip_prefix([' ', ',', '.', ':', '!', '…', '—', '–', '?'])?
        .trim_start_matches([' ', '¡', '¿', '—', '–', '.']);
    let request = courtesy(without_terminal_courtesy(
        request.trim_end_matches(['.', '!', '?']),
    ));
    let rest = without_prefix(request, &["podes ", "podrias ", "puedes "]);
    if rest != request {
        let (verb, tail) = courtesy(rest).split_once(' ')?;
        return matches!(
            verb,
            "poner" | "dejar" | "bajar" | "subir" | "ajustar" | "cambiar"
        )
        .then_some((tail, true));
    }
    if text.contains(['¿', '?']) {
        return None;
    }
    let object = without_prefix(
        request,
        &[
            "dejame ",
            "deja ",
            "pone ",
            "poneme ",
            "pon ",
            "bajame ",
            "subime ",
            "ajusta ",
            "ajustame ",
            "cambia ",
            "cambiame ",
        ],
    );
    Some((object, object != request))
}

pub(super) fn requested(text: &str) -> bool {
    if text.contains(QUOTES) {
        return false;
    }
    let normalized = fold(&normalize_utterance(text));
    let Some((object, has_verb)) = request_object(&normalized) else {
        return false;
    };
    let noun = without_prefix(object, &["el brillo de ", "el color de "]);
    let Some(tail) = ["la luz ", "las luces ", "la lampara ", "las lamparas "]
        .iter()
        .find_map(|prefix| noun.strip_prefix(prefix))
    else {
        return false;
    };
    let local = without_prefix(tail, &["de aca ", "de aqui "]);
    // "La luz amarilla" can be the subject of a story. Only accept a
    // fragment with an explicit local qualifier in place of a verb.
    (has_verb || local != tail) && target(local)
}

fn report(clause: &str) -> bool {
    let part = clause.trim_matches([' ', '¡', '.', '!', '…', ',', ';', ':', '—']);
    if part.is_empty() || part.contains(['?', '¿']) {
        return false;
    }
    if matches!(part, "listo" | "hecho" | "ya esta" | "ya quedo") {
        return true;
    }
    let rest = without_prefix(
        part,
        &["la luz ", "las luces ", "la lampara ", "las lamparas "],
    );
    let rest = rest.strip_prefix("ya ").unwrap_or(rest);
    ["quedo ", "esta ", "quedaron ", "estan "]
        .iter()
        .any(|verb| rest.strip_prefix(verb).is_some_and(target))
}

pub(super) fn reports_change(text: &str) -> bool {
    // The caller has already removed balanced explanatory examples.
    // An isolated quotation mark cannot hide the remaining assertion.
    let folded = fold(&normalize_utterance(text));
    folded.split(QUOTES).any(|piece| {
        piece
            .split_inclusive(SENTENCE_END)
            .any(|sentence| sentence.split_inclusive([',', ';', ':', '—']).any(report))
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
            "Nexa, ¿podés por favor poner la luz al 40%?",
            "Nexa, bajame la luz un 40%.",
            "Nexa, dejame la luz del hall al 40%.",
            "Nexa: poné la luz de la cocina en color amarillo.",
            "Nexa – dejame la luz cálida.",
            "Nexa, por favor, dejame la luz a la mitad.",
        ] {
            let unsupported = reply_filter(prompt);
            for reply in [
                "¡Listo!",
                "Hecho.",
                "Quedó al 40%.",
                "Ya está al cuarenta por ciento.",
                "Ya está al 0%.",
                "Listo, ya quedó en amarillo.",
                "Quedaron azules.",
                "Ya está.",
                "La luz quedó un 40% más baja.",
                "Ya quedó en la cocina a la mitad.",
                "Quedó al mínimo.",
                "Está más tenue.",
                "Quedó al 40% en el dormitorio.",
                "Listo, ¿necesitás algo más?",
                "Listo: quedó al 40%.",
                "Listo, al 40%.",
                "¡Hecho!, ¿algo más?",
                "Por ejemplo, «Quedó al 40%.",
                "Por ejemplo, «Listo”.",
                "\"Listo.\"",
                "«Listo».",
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
                "¿Listo?",
                "Por ejemplo, «Listo».",
                "La pantalla está más tenue.",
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
            "Nexa, dejame la luz roja en el cuento.",
            "Nexa, dejame la luz del personaje al 40%.",
            "Nexa, por favor, contame cómo poner la luz al 40%.",
            "Nexa, ¿podés explicar cómo poner la luz al 40%?",
            "Nexa, ¿cómo está la luz del hall al 40%?",
            "Nexa, la luz amarilla, por favor.",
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
