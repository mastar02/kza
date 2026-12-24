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
            raw.strip_suffix('s').unwrap_or(raw),
            "la mitad"
                | "minimo"
                | "maximo"
                | "mas tenue"
                | "mas baja"
                | "mas alta"
                | "mas calida"
                | "mas fria"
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
    let change = without_prefix(text, &["un ", "a un ", "en un "]);
    let relative = change.strip_suffix('s').unwrap_or(change);
    let level = [" mas baja", " mas alta", " mas tenue"]
        .iter()
        .find_map(|suffix| relative.strip_suffix(suffix))
        .or_else(|| change.strip_suffix(" menos"))
        .or_else(|| change.strip_suffix(" mas"))
        .unwrap_or(change);
    value(level)
}

const LOCATIONS: [&str; 4] = ["del ", "de la ", "en el ", "en la "];
const LOCAL: [&str; 2] = ["de aca ", "de aqui "];
const LIGHTS: [&str; 4] = ["la luz ", "las luces ", "la lampara ", "las lamparas "];

// Use the same room vocabulary on both sides of the verb. Remove a
// location only when its complete noun is known, never just its article.
fn without_room(text: &str) -> &str {
    LOCATIONS
        .iter()
        .find_map(|prefix| {
            let (place, rest) = text.strip_prefix(prefix)?.split_once(' ')?;
            canonical_room(place).map(|_| rest)
        })
        .unwrap_or_else(|| without_prefix(text, &LOCAL))
}

fn target(text: &str) -> bool {
    amount(without_room(text))
        || LOCATIONS.iter().any(|prep| {
            let Some((level, place)) = text.rsplit_once(prep) else {
                return false;
            };
            canonical_room(place).is_some() && level.strip_suffix(' ').is_some_and(amount)
        })
}

fn courtesy(text: &str) -> &str {
    without_prefix(text, &["por favor, ", "por favor ", "porfa, ", "porfa "])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Adjustment {
    Fragment,
    Setting,
    Direction,
}

fn request_object(text: &str) -> Option<(&str, Adjustment)> {
    let name = text.trim_start_matches(['¡', '¿']).strip_prefix("nexa")?;
    let request = name
        .strip_prefix([' ', ',', '.', ':', '!', '…', '—', '–', '?'])?
        .trim_start_matches([' ', '¡', '¿', '—', '–', '.']);
    let request = courtesy(without_terminal_courtesy(
        request.trim_end_matches(['.', '!', '?']),
    ));
    let modal = request.strip_prefix("me ").unwrap_or(request);
    let rest = without_prefix(modal, &["podes ", "podrias ", "puedes "]);
    let infinitive = rest != modal;
    if !infinitive && text.contains(['¿', '?']) {
        return None;
    }
    let phrase = if infinitive { courtesy(rest) } else { request };
    let (verb, tail) = phrase.split_once(' ')?;
    let verb = verb.strip_suffix("me").unwrap_or(verb);
    match (verb, infinitive) {
        ("bajar" | "subir", true) | ("baja" | "subi", false) => Some((tail, Adjustment::Direction)),
        ("poner" | "dejar" | "ajustar" | "cambiar", true)
        | ("deja" | "pone" | "pon" | "ajusta" | "cambia", false) => {
            Some((tail, Adjustment::Setting))
        }
        (_, true) => None,
        (_, false) => Some((request, Adjustment::Fragment)),
    }
}

pub(super) fn requested(text: &str) -> bool {
    if text.contains(QUOTES) {
        return false;
    }
    let normalized = fold(&normalize_utterance(text));
    let Some((object, adjustment)) = request_object(&normalized) else {
        return false;
    };
    let noun = without_prefix(object, &["el brillo de ", "el color de "]);
    // "Bajame la luz" supplies a direction even without a number.
    // A bare noun, a partial room or an extra clause does not.
    if adjustment == Adjustment::Direction && LIGHTS.iter().any(|lamp| lamp.trim_end() == noun) {
        return true;
    }
    let Some(tail) = LIGHTS.iter().find_map(|prefix| noun.strip_prefix(prefix)) else {
        return false;
    };
    let local = without_prefix(tail, &LOCAL);
    // "La luz amarilla" can be the subject of a story. Only accept a
    // fragment with an explicit local qualifier in place of a verb.
    (adjustment != Adjustment::Fragment || local != tail) && target(local)
}

fn acknowledgement(text: &str) -> bool {
    matches!(
        text.strip_suffix('s').unwrap_or(text),
        "listo" | "hecho" | "lista" | "hecha"
    )
}

fn normalize_light_clause(clause: &str) -> (&str, bool) {
    let part = clause.trim_matches([' ', '¡', '.', '!', '…', ',', ';', ':', '—']);
    if part.is_empty() || part.contains(['?', '¿']) {
        return ("", false);
    }
    // The speaker can put a room before the subject, between the subject
    // and verb, or alongside the value. A non-light subject stays intact.
    let lead = without_prefix(part, &["ahora ", "ya "]);
    let no_room = without_room(lead);
    let subject = without_prefix(no_room, &LIGHTS);
    let stripped_light = subject != no_room;
    let rest = without_prefix(without_room(subject), &["ya ", "ahora "]);
    (rest, stripped_light || rest != part)
}

fn without_local_tail(text: &str) -> &str {
    text.strip_suffix(" aca")
        .or_else(|| text.strip_suffix(" aqui"))
        .or_else(|| text.strip_suffix(" ahi"))
        .unwrap_or(text)
}

fn bare_light_subject(clause: &str) -> bool {
    let part = clause.trim_matches([' ', '¡', '.', '!', '…', ',', ';', ':', '—']);
    if part.is_empty() || part.contains(['?', '¿']) {
        return false;
    }
    let lead = without_prefix(part, &["ahora ", "ya "]);
    let Some(tail) = LIGHTS.iter().find_map(|noun| {
        let bare = noun.trim_end();
        let rest = lead.strip_prefix(bare)?;
        if rest.is_empty() {
            Some("")
        } else {
            rest.strip_prefix(' ')
        }
    }) else {
        return false;
    };
    tail.is_empty()
        || matches!(tail.trim(), "aca" | "aqui" | "ahi")
        || LOCATIONS.iter().any(|prep| {
            tail.strip_prefix(prep)
                .is_some_and(|place| canonical_room(place.trim()).is_some())
        })
}

fn is_heading_clause(clause: &str) -> bool {
    clause == "hechos:" || clause == "hechos —" || clause == "hechos—"
}

fn report(clause: &str) -> bool {
    let (rest, changed) = normalize_light_clause(clause);
    if rest.is_empty() {
        return false;
    }
    if acknowledgement(rest) || (changed && matches!(rest, "esta" | "quedo")) {
        return true;
    }
    ["quedo ", "esta ", "quedaron ", "estan "]
        .iter()
        .any(|verb| {
            rest.strip_prefix(verb).is_some_and(|tail| {
                let local = without_local_tail(tail);
                acknowledgement(local) || target(local)
            })
        })
}

fn asks_to_repeat(sentence: &str) -> bool {
    let Some(tail) = sentence.strip_prefix("decime ") else {
        return false;
    };
    let mut quotes = super::marks(tail);
    matches!((quotes.next(), quotes.next(), quotes.next()),
        (Some((0, open)), Some((right, close)), None)
            if super::closer(open) == Some(close)
            && tail[right + close.len()..].trim_end_matches('.').trim() == "cuando termines"
            && matches!(&tail[open.len()..right], "listo" | "hecho"))
}

fn heading_target(clause: &str) -> bool {
    let (rest, stripped_any) = normalize_light_clause(clause);
    if rest.is_empty() {
        return false;
    }
    let trimmed = without_local_tail(without_prefix(rest, &["ahi ", "aca ", "aqui "]));
    // Avoid blocking bare explanatory enumerations like
    // "Hechos: azul, rojo y verde están disponibles." or
    // "Hechos: 40%, 60% y 100% son los niveles."
    if clause.trim_end().ends_with(',') && !stripped_any {
        let explicit_setting = [
            "al ",
            "a ",
            "de color ",
            "en color ",
            "en ",
            "un ",
            "a un ",
            "en un ",
            "mas ",
        ]
        .iter()
        .any(|p| trimmed.starts_with(p))
            || trimmed != rest;
        if !explicit_setting {
            return false;
        }
    }
    target(trimmed)
}

fn assertion(piece: &str) -> bool {
    let mut narrative = false;
    let mut after_heading = false;
    let mut clauses = piece.split_inclusive([',', ';', ':', '—']).peekable();
    while let Some(clause) = clauses.next() {
        let clause = clause.trim();
        let under_heading = after_heading;
        // A heading needs a body. Check the body independently, even
        // when it immediately follows "Hechos:" or "Hechos —".
        let heading =
            is_heading_clause(clause) && clauses.peek().is_some_and(|s| !s.trim().is_empty());
        let carry_subject = under_heading
            && clause.ends_with(',')
            && bare_light_subject(clause)
            && clauses.peek().is_some_and(|s| !s.trim().is_empty());
        after_heading = heading || carry_subject;
        let description = narrative && LIGHTS.iter().any(|noun| clause.starts_with(noun));
        if !heading && !description && (report(clause) || (under_heading && heading_target(clause)))
        {
            return true;
        }
        // A story lead covers only one following clause.
        narrative = clause
            .strip_suffix([',', ':'])
            .is_some_and(|lead| matches!(lead, "en el cuento" | "en la historia" | "en la novela"));
    }
    false
}

pub(super) fn reports_change(text: &str) -> bool {
    // The caller has already removed balanced explanatory examples. A
    // request to repeat a word applies to one sentence only. Never let a
    // quotation mark or a second sentence hide a separate assertion.
    let folded = fold(&normalize_utterance(text));
    folded.split_inclusive(SENTENCE_END).any(|sentence| {
        let sentence = sentence.trim();
        !asks_to_repeat(sentence) && sentence.split(QUOTES).any(assertion)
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
            "Nexa, bajá la luz un 40%.",
            "Nexa, subí las luces un 20%.",
            "Nexa, bajame la luz.",
            "Nexa, subime las luces.",
            "Nexa, ¿me podés bajar el brillo de la luz?",
            "Nexa, dejá la luz más cálida.",
            "Nexa, bajame las luces un 40%.",
            "Nexa, dejame la luz de acá un 40% más baja.",
            "Nexa, ¿me podés bajar la luz un 40%?",
            "Nexa, ¿podés dejarme la luz al 40%?",
            "Nexa, dejame la luz a un 40%.",
            "Nexa, dejame la luz del hall un 40% más baja.",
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
                "Quedó al 40% acá.",
                "Quedaron más cálidas aquí.",
                "¡Hechos!",
                "Hechos: quedó al 40%.",
                "Hechos: al 40%.",
                "Hechos: en amarillo.",
                "Hechos: un 40% más baja.",
                "Hechos: la luz del hall al 40%.",
                "Hechos: al 40% acá.",
                "Hechos: la luz, al 40%.",
                "Hechos — al 40%.",
                "Hechos: ahí al 40%.",
                "En el cuento: la luz quedó más tenue. Hecho.",
                "Ya está al cuarenta por ciento.",
                "Ya está al 0%.",
                "Listo, ya quedó en amarillo.",
                "Quedaron azules.",
                "La luz de aquí quedó más tenue.",
                "Las luces de acá están listas.",
                "Las luces quedaron cálidas.",
                "Quedaron un 40% más bajas.",
                "Están más tenues.",
                "En el cuento, la luz del hall quedó más tenue. Quedó al 40%.",
                "En el cuento, la luz del hall quedó más tenue, pero no mucho. Listo.",
                "En el cuento, listo.",
                "Decime «listo» cuando termines. Listo.",
                "Quedó un 40% más tenue.",
                "Ahora está al 40%.",
                "Ya está listo.",
                "Está hecho.",
                "Quedó en un 40%.",
                "La luz del hall quedó al mínimo.",
                "La luz del dormitorio quedó más tenue.",
                "Ya en el dormitorio está al 40%.",
                "En el dormitorio la luz está al 40%.",
                "En la cocina ya está al 40%.",
                "La luz de la cocina quedó a la mitad.",
                "Las luces del escritorio quedaron azules.",
                "Decime «listo» cuando termines. Quedó al 40%.",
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
                "Decime «listo» cuando termines.",
                "Decime «listo» cuando termines. Después seguimos.",
                "En el cuento, la luz del hall quedó más tenue.",
                "La luz del cuento quedó más tenue.",
                "El teléfono del hall quedó al 40%.",
                "En el dormitorio la batería quedó al 40%.",
                "La luz del hall no quedó al mínimo.",
                "¿Listo?",
                "Por ejemplo, «Listo».",
                "La pantalla está más tenue.",
                "El monitor quedó al 40% acá.",
                "En el cuento: la luz quedó más tenue.",
                "Hechos: la lámpara admite varios niveles.",
                "Hechos: no quedó al 40%.",
                "Hechos: ¿al 40%?",
                "Hechos: la lámpara admite varios niveles, al igual que antes.",
                "Hechos: azul, rojo y verde están disponibles.",
                "Hechos: 40%, 60% y 100% son los niveles.",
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
            "Nexa, la luz.",
            "Nexa, dejame la luz.",
            "Nexa, ¿por qué baja la luz?",
            "Nexa, ¿podés contarme cómo subir la luz?",
            "Nexa, subí la luz. No, pará.",
            "Nexa, no me bajes la luz.",
            "Nexa, bajame la luz del personaje.",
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
