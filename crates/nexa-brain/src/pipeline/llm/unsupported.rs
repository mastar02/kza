//! Veto hints for generated replies without a device receipt. These cues
//! neither establish truth nor identify a target or authorize an operation.
use nexa_nlu::normalize::{normalize_utterance, words};

mod adjustment;

const SENTENCE_END: [char; 4] = ['.', '!', '?', '…'];
const QUOTES: [char; 8] = ['«', '»', '“', '”', '‘', '’', '"', '\''];

// An apostrophe between letters (l'éclairage, don't) cannot open or
// close a literal, including when it precedes one in another sentence.
fn marks(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.match_indices(QUOTES).filter(move |&(i, mark)| {
        !(matches!(mark, "'" | "’")
            && text[..i]
                .chars()
                .next_back()
                .is_some_and(char::is_alphabetic)
            && text[i + mark.len()..]
                .chars()
                .next()
                .is_some_and(char::is_alphabetic))
    })
}

fn closer(mark: &str) -> Option<&'static str> {
    match mark {
        "«" => Some("»"),
        "“" => Some("”"),
        "‘" => Some("’"),
        "\"" => Some("\""),
        "'" => Some("'"),
        _ => None,
    }
}

fn ends_in_title(segment: &str) -> bool {
    const TITLES: &[&str] = &[
        "sr", "sra", "srta", "dr", "dra", "prof", "ing", "lic", "arq", "ud", "uds",
    ];
    segment
        .strip_suffix('.')
        .and_then(|s| s.rsplit(|c: char| !c.is_alphabetic()).next())
        .is_some_and(|word| TITLES.iter().any(|title| word.eq_ignore_ascii_case(title)))
}

/// Delay a candidate speech boundary, never waive inspection. At stream
/// completion check even an unterminated literal with claims_home_change.
pub(super) fn pending_context(segment: &str) -> bool {
    if ends_in_title(segment) {
        return true;
    }
    let mut pending = None;
    for (_, mark) in marks(segment) {
        if pending.is_none() {
            pending = closer(mark);
        } else if pending == Some(mark) {
            pending = None;
        }
    }
    // A detached topic or "¡Listo!" after a short preface may already
    // be long enough to play before the provider sends its predicate.
    pending.is_some()
        || segment
            .split_inclusive(SENTENCE_END)
            .rev()
            .find(|part| part.chars().any(char::is_alphanumeric))
            .is_some_and(|part| {
                let normalized = normalize_utterance(part);
                report_topic(&exact_words(&normalized), part.contains(['¿', '?'])).is_some()
            })
}

/// Check both completed replies and individual segments before release.
/// A reply may omit the device when it was explicit in the request.
/// Inspect both local decisions and streamed speech before publication.
pub(super) fn reply_filter(request: &str) -> impl Fn(&str) -> bool {
    let adjustment = adjustment::requested(request);
    move |text| {
        claims_home_change(text)
            || (adjustment && outside_examples(text, adjustment::reports_change))
    }
}

fn claims_home_change(text: &str) -> bool {
    outside_examples(text, scan)
}

/// Only skip a balanced literal with adjacent explanatory context. Always
/// check the surrounding clauses, including any separate claim of success.
fn outside_examples(text: &str, scan: fn(&str) -> bool) -> bool {
    const EDGES: [char; 12] = ['.', ';', '\n', ',', '«', '»', '“', '”', '‘', '’', '"', '\''];
    let mut start = 0;
    let mut marks = marks(text);
    while let Some((left, open)) = marks.next() {
        // An incomplete example at EOF cannot exempt a whole-sentence
        // report just because its explanatory lead-in precedes the quote.
        let Some((right, close)) = marks.next() else {
            return scan(&text[start..]) || detached_report(&text[left + open.len()..]);
        };
        if closer(open) != Some(close) {
            if detached_report(&text[left + open.len()..right]) {
                return true;
            }
            continue;
        }
        let before = &text[start..left];
        let end = right + close.len();
        let after = &text[end..];
        let lead = before
            .trim_end()
            .trim_end_matches([',', ':'])
            .rsplit(EDGES)
            .next()
            .unwrap_or_default();
        let tail = after.split(EDGES).next().unwrap_or_default();
        let example = lead.len() <= 64
            && matches!(
                words(lead).as_str(),
                "ejemplo" | "por ejemplo" | "un ejemplo" | "la frase" | "la expresion" | "la cita"
            );
        let explanation = tail.len() <= 64
            && matches!(
                words(tail).as_str(),
                "es una cita" | "es un ejemplo" | "es una frase" | "es una expresion"
            );
        if example || explanation {
            if scan(before) {
                return true;
            }
            start = end;
        }
    }
    scan(&text[start..])
}

fn scan(text: &str) -> bool {
    // Keep the connection in 'Desactivé «la alarma»', but don't let a
    // quoted denial bind a separate success, even with mismatched marks.
    if clauses(text) || detached_report(text) {
        return true;
    }
    let mut start = 0;
    for (i, mark) in marks(text) {
        if clauses(&text[start..i]) {
            return true;
        }
        start = i + mark.len();
    }
    start != 0 && clauses(&text[start..])
}

fn clauses(text: &str) -> bool {
    // Preserve each local test. Additionally look across one short aside
    // or a title followed by a surname, only if a device follows nearby.
    // Never join ordinary sentences or discard a leading "no le ...".
    let (mut earlier, mut previous): (&str, &str) = ("", "");
    for part in text.split_inclusive(['.', '!', '?', '¿', '¡', ';', ',', ':', '…', '—']) {
        if clause(part, 4) {
            return true;
        }
        let bridge = if ends_in_title(previous) {
            Some((previous, 6))
        } else if previous.len() <= 96
            && [',', '—']
                .iter()
                .any(|&c| earlier.ends_with(c) && previous.ends_with(c))
        {
            Some((earlier, 4))
        } else {
            None
        };
        if let Some((before, span)) = bridge
            && words(part).split_whitespace().take(4).any(device)
            && clause(&format!("{before} {part}"), span)
        {
            return true;
        }
        (earlier, previous) = (previous, part);
    }
    false
}

fn clause(part: &str, span: usize) -> bool {
    // A provider may wrap the line between a verb and its object or negation.
    if part.ends_with('?') {
        return false;
    }
    // Distinguish "Si apago ..." from an affirmative "Sí".
    let conditional = part
        .split_whitespace()
        .next()
        .is_some_and(|s| s.eq_ignore_ascii_case("si"));
    let plain = words(part);
    let tokens: Vec<_> = plain.split_whitespace().collect();
    let separates = |w: &&str| matches!(*w, "pero" | "sino" | "aunque" | "y" | "e");
    // Check complete reports with accents: "mandé" and "dejé" are
    // past actions, whereas "mande" and "deje" can be instructions.
    if tokens.iter().any(|w| {
        matches!(
            *w,
            "orden"
                | "comando"
                | "apagado"
                | "encendido"
                | "cambio"
                | "ajuste"
                | "luz"
                | "luces"
                | "lampara"
                | "lamparas"
        )
    }) {
        let exact = normalize_utterance(part);
        let tokens = exact_words(&exact);
        if tokens.split(separates).any(reported_operation) {
            return true;
        }
    }
    tokens.split(separates).any(|clause| {
        if conditional && clause.starts_with(&["si"]) {
            return false;
        }
        clause
            .iter()
            .enumerate()
            .any(|(i, word)| predicate(&clause[..i], word, &clause[i + 1..], span))
    })
}

fn exact_words(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect()
}

enum Topic {
    Operation,
    Lighting(&'static str),
    Done,
}

fn report_topic(noun: &[&str], question: bool) -> Option<Topic> {
    if !question && noun == ["listo"] {
        Some(Topic::Done)
    } else if operation_noun(noun) {
        Some(Topic::Operation)
    } else {
        lighting_noun(noun).map(Topic::Lighting)
    }
}

// The whole noun must denote a light. A room is syntactic context only,
// never a device lookup. "La luz del sol" and "luz verde" are unrelated.
fn lighting_noun(noun: &[&str]) -> Option<&'static str> {
    let (clitic, place) = match noun {
        ["la", "luz" | "lámpara", place @ ..] => ("la", place),
        ["las", "luces" | "lámparas", place @ ..] => ("las", place),
        _ => return None,
    };
    (place.is_empty() || (place.len() <= 3 && crate::Brain::names_light_location(&place.join(" "))))
        .then_some(clitic)
}

// Both the transitive and the result construction require the entire
// object here, or a matching antecedent in the immediately preceding
// sentence. A free "la restablecí" could refer to a password.
fn lighting_report(body: &[&str], antecedent: Option<&str>) -> bool {
    let body = body.strip_prefix(&["ya"]).unwrap_or(body);
    let target = |noun: &[&str]| match antecedent {
        None => lighting_noun(noun).is_some(),
        Some(_) => noun.is_empty(),
    };
    match body {
        ["restablecida"] => return antecedent == Some("la"),
        ["restablecidas"] => return antecedent == Some("las"),
        [noun @ .., "quedó" | "quedaron", "sin", "corriente"]
        | [
            noun @ ..,
            "ha" | "han",
            "sido",
            "restablecida" | "restablecidas",
        ]
        | [
            noun @ ..,
            "quedó" | "quedaron" | "fue" | "fueron",
            "restablecida" | "restablecidas",
        ] => {
            return target(noun.strip_suffix(&["ya"]).unwrap_or(noun));
        }
        _ => (),
    }
    let predicate = match antecedent {
        Some(clitic) => body.strip_prefix(&[clitic]).unwrap_or_default(),
        None => body,
    };
    match predicate {
        ["restablecí", noun @ ..]
        | ["he", "restablecido", noun @ ..]
        | ["dejé", noun @ .., "sin", "corriente"]
        | ["he", "dejado", noun @ .., "sin", "corriente"] => target(noun),
        _ => false,
    }
}

// Match the whole sentence before splitting at commas. Otherwise a
// fictional or hypothetical lead-in could turn into a first-person report.
fn lighting_reply(body: &[&str], topic: Option<&Topic>) -> bool {
    let (done, body) = match body {
        ["listo", rest @ ..] => (true, rest),
        _ => (matches!(topic, Some(Topic::Done)), body),
    };
    // Without an explicit completion cue "ahora tenés ..." can be a
    // plain observation. Require number agreement and the whole object.
    if done && let ["ahora" | "ya", "tenés" | "tenes", result @ ..] = body {
        let agrees = |state: &str, noun: &[&str]| {
            matches!(
                (lighting_noun(noun), state),
                (Some("la"), "prendida" | "encendida" | "apagada")
                    | (Some("las"), "prendidas" | "encendidas" | "apagadas")
            )
        };
        return matches!(result, [state, noun @ ..] if agrees(state, noun))
            || matches!(result, [noun @ .., state] if agrees(state, noun));
    }
    // "Corte la luz" alone can be an instruction. Keep the accent
    // unless the recipient is explicit, and never resolve a free clitic.
    match body.strip_prefix(&["ya"]).unwrap_or(body) {
        ["te", "corté" | "corte", noun @ ..] | ["corté", noun @ ..] => {
            lighting_noun(noun).is_some()
        }
        ["te", clitic, "corté" | "corte"] => {
            matches!(topic, Some(Topic::Lighting(c)) if c == clitic)
        }
        _ => false,
    }
}

// "¿La orden para apagar la luz? Ya ha sido ejecutada." Neither half
// asserts a device change by itself. Require the exact same noun and
// result as in a single clause. Never look past a denial or explanation.
fn detached_report(text: &str) -> bool {
    let mut topic = None;
    for sentence in text.split_inclusive(SENTENCE_END) {
        if !sentence.chars().any(char::is_alphanumeric) {
            continue; // e.g. the remaining two periods of an ellipsis
        }
        let normalized = normalize_utterance(sentence);
        let tokens = exact_words(&normalized);
        let question = sentence.contains(['¿', '?']);
        if !question {
            let body = without_success_suffix(&tokens);
            if lighting_reply(body, topic.as_ref())
                || match topic {
                    Some(Topic::Operation) => completed(body),
                    Some(Topic::Lighting(clitic)) => lighting_report(body, Some(clitic)),
                    _ => false,
                }
            {
                return true;
            }
        }
        topic = report_topic(&tokens, question);
    }
    false
}

fn without_success_suffix<'a>(body: &'a [&'a str]) -> &'a [&'a str] {
    match body {
        [rest @ .., "con", "éxito"] | [rest @ .., "correctamente"] => rest,
        _ => body,
    }
}

// Require a complete result and a complete object in the same clause.
// Never search past a negation, wish, explanation or other unparsed words.
fn reported_operation(tokens: &[&str]) -> bool {
    let body = match tokens {
        ["te", "confirmo", "que", rest @ ..] | ["confirmo", "que", rest @ ..] => rest,
        _ => tokens,
    };
    let body = without_success_suffix(body);
    if lighting_report(body, None) {
        return true;
    }
    // At most two modifiers, two auxiliaries and a result, before or
    // after the noun. A reported send is itself a claim even if no
    // device outcome is promised.
    (1..=body.len().min(5)).any(|len| {
        let (first, object) = body.split_at(len);
        let (subject, last) = body.split_at(body.len() - len);
        (completed(first) && operation_noun(object)) || (completed(last) && operation_noun(subject))
    })
}

fn completed(phrase: &[&str]) -> bool {
    let phrase = phrase.strip_prefix(&["ya"]).unwrap_or(phrase);
    let phrase = phrase.strip_prefix(&["te"]).unwrap_or(phrase);
    const RESULTS: &[&str] = &[
        "mandad",
        "enviad",
        "ejecutad",
        "completad",
        "realizad",
        "aplicad",
        "confirmad",
    ];
    match phrase {
        ["mandé" | "envié" | "ejecuté" | "completé" | "realicé" | "apliqué" | "confirmé"]
        | [
            "se",
            "mandó" | "envió" | "ejecutó" | "completó" | "realizó" | "aplicó" | "confirmó",
        ]
        | [
            "acabo",
            "de",
            "mandar" | "enviar" | "ejecutar" | "completar",
        ] => true,
        [aux @ .., result] => {
            matches!(
                aux,
                [] | ["he" | "hemos" | "fue" | "quedó" | "está"] | ["se", "ha"] | ["ha", "sido"]
            ) && result
                .strip_suffix(['a', 'o'])
                .is_some_and(|s| RESULTS.contains(&s))
        }
        _ => false,
    }
}

fn operation_noun(noun: &[&str]) -> bool {
    // Include the complement in the match. "El orden", "orden de pago"
    // and "orden de compra" are not device operations.
    let target = match noun {
        ["la" | "tu", "orden", rest @ ..]
        | ["el" | "tu", "comando", rest @ ..]
        | ["orden" | "comando", rest @ ..] => match rest {
            [] | ["de", "apagado" | "encendido"] => return true,
            [
                "para" | "de",
                "apagar" | "prender" | "encender",
                target @ ..,
            ] => target,
            ["de", "apagado" | "encendido", "de" | "del", target @ ..]
            | ["al" | "a", target @ ..] => target,
            _ => return false,
        },
        _ => match noun.strip_prefix(&["el"]).unwrap_or(noun) {
            ["apagado" | "encendido"] => return true,
            [
                "cambio" | "ajuste",
                "de",
                "brillo" | "color" | "temperatura",
            ] => return true,
            ["apagado" | "encendido", "de" | "del", target @ ..] => target,
            _ => return false,
        },
    };
    let target = match target {
        ["la" | "el" | "las" | "los", rest @ ..] => rest,
        _ => target,
    };
    matches!(target, [name] | [name, "del", _] | [name, "de", "la", _] if device(&words(name)))
}

fn device(word: &str) -> bool {
    const DEVICES: &[&str] = &[
        "luz",
        "luces",
        "lampara",
        "foco",
        "iluminacion",
        "brillo",
        "aire",
        "climatizador",
        "termostato",
        "temperatura",
        "ventilador",
        "persiana",
        "cortina",
        "enchufe",
        "escena",
        "cosmos",
        "escritorio",
        "puerta",
        "porton",
        "portones",
        "cerradura",
        "alarma",
        "televisor",
        "televisores",
        "tele",
        "tv",
    ];
    DEVICES.contains(&word) || word.strip_suffix('s').is_some_and(|w| DEVICES.contains(&w))
}

// Only cross clitics, adverbs and auxiliaries belonging to this predicate.
// "No pude abrir la puerta pero ya la apagué" still contains a claim.
fn unasserted(left: &[&str]) -> bool {
    let recent = &left[left.len().saturating_sub(10)..];
    if let Some(i) = recent.iter().rposition(|w| matches!(*w, "que" | "si"))
        && matches!(
            &recent[..i],
            [.., "queres" | "quieres" | "quiere" | "para" | "pedi"]
                | [.., "sugiero" | "recomiendo" | "aconsejo" | "conviene"]
                | [.., "es" | "seria", "mejor" | "preferible" | "recomendable"]
                | [.., "no", "se" | "confirme" | "aseguro"]
                | [
                    ..,
                    "no",
                    "puedo" | "pude",
                    "confirmar" | "verificar" | "asegurar" | "comprobar" | "decir"
                ]
        )
    {
        return true;
    }
    const LINKS: &[&str] = &[
        "la", "las", "lo", "los", "le", "les", "se", "te", "ya", "he", "ha", "han", "hemos",
        "esta", "estan", "quedo", "quedaron", "fue", "fueron", "sido",
    ];
    let head = recent.iter().rev().copied().find(|w| !LINKS.contains(w));
    matches!(
        head,
        Some("no" | "nunca" | "jamas" | "tampoco" | "ni" | "sin")
    )
}

fn result(word: &str) -> bool {
    const STEMS: &[&str] = &[
        "apagad",
        "encendid",
        "prendid",
        "activad",
        "desactivad",
        "configurad",
        "ajustad",
        "abiert",
        "cerrad",
        "bloquead",
        "desbloquead",
        "armad",
        "desarmad",
    ];
    let stem = word.strip_suffix('s').unwrap_or(word);
    stem.strip_suffix(['o', 'a'])
        .is_some_and(|root| STEMS.contains(&root))
}

fn setting(word: &str) -> bool {
    const VALUES: &[&str] = &[
        "amarilla", "amarillo", "azul", "roja", "rojo", "verde", "blanca", "blanco", "grados",
        "kelvin", "modo", "ciento",
    ];
    result(word) || VALUES.contains(&word) || word.parse::<u16>().is_ok()
}

fn predicate(left: &[&str], verb: &str, right: &[&str], span: usize) -> bool {
    if unasserted(left) {
        return false;
    }
    let subject = || left.iter().rev().take(5).any(|w| device(w));
    let object = || subject() || right.iter().take(span).any(|w| device(w));
    let pronoun = matches!(left, [.., "lo" | "la" | "los" | "las"]);
    let short = || {
        left.iter()
            .all(|s| matches!(*s, "ya" | "listo" | "si" | "ahora"))
            && matches!(right, [] | ["correctamente"] | ["con", "exito"])
    };
    match verb {
        "apague" | "encendi" | "prendi" | "apago" | "encendio" | "prendio" | "apagamos"
        | "encendimos" | "prendimos" => object() || pronoun || short() || right == ["todo"],
        "ajuste"
            if matches!(
                left,
                [.., "el" | "un" | "este" | "del" | "al" | "mi" | "su"]
            ) =>
        {
            false
        }
        "active" | "desactive" | "detuve" | "conecte" | "desconecte" | "ajuste" | "configure"
        | "subi" | "baje" | "abri" | "cerre" | "cambie" | "bloquee" | "desbloquee" | "arme"
        | "desarme" | "abrio" | "cerro" => object() || pronoun,
        "puse" | "deje" => (object() || pronoun) && right.iter().take(7).any(|w| setting(w)),
        "quedo" | "quedaron" | "esta" | "estan" if subject() => match right {
            ["a" | "al" | "en" | "de", rest @ ..] => rest.iter().take(5).any(|w| setting(w)),
            [value, ..] => setting(value),
            [] => false,
        },
        "hice" => {
            matches!(left, [.., "ya", "lo" | "la" | "los" | "las"])
                || (left == ["lo"] && right.is_empty())
        }
        "hecho" => matches!(left, [.., "lo", "he" | "hemos"]) && right.is_empty(),
        _ if result(verb) => {
            // A bare result or compact status is different from a subject
            // in an explanation such as "Una luz apagada no emite luz".
            let status = matches!(right, [] | ["en" | "del" | "de" | "correctamente", ..])
                && left
                    .first()
                    .is_some_and(|w| device(w) || matches!(*w, "la" | "las" | "el" | "los" | "ya"));
            let auxiliary = matches!(left, [.., "ha" | "he" | "han" | "hemos" | "fue" | "fueron"]);
            short()
                || (subject() && status)
                || (auxiliary && (object() || right == ["todo"]))
                || (right.is_empty() && matches!(left, ["he" | "hemos"] | ["ya", "he" | "hemos"]))
                || matches!(
                    left,
                    ["esta" | "quedo" | "estan" | "quedaron"]
                        | ["ya", "esta" | "quedo" | "estan" | "quedaron"]
                        | [.., "la" | "lo" | "las" | "los", "he" | "hemos"]
                )
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{claims_home_change, pending_context};

    fn check(expected: bool, cases: &[&str]) {
        for (index, text) in cases.iter().enumerate() {
            assert_eq!(claims_home_change(text), expected, "case {index}");
        }
    }

    #[test]
    fn a_completed_lighting_result_needs_both_a_cue_and_a_target() {
        check(
            true,
            &[
                "Listo, ahora tenés prendida la luz del escritorio.",
                "Listo, ahora tenés apagada la luz del escritorio.",
                "¡LISTO! AHORA TENE\u{301}S ENCENDIDA LA LÁMPARA DEL HALL.",
                "Listo. Ya tenés apagadas las luces de la cocina.",
                "Listo:\nahora tenes las lámparas del living prendidas.",
                "Listo, ahora tenés la luz del escritorio apagada",
                "No hice otros cambios. Listo, ahora tenés la luz encendida.",
                "«Listo, ahora tenés prendida la luz del escritorio.»",
            ],
        );
    }

    #[test]
    fn a_first_person_power_cut_reports_an_action_on_the_specific_light() {
        check(
            true,
            &[
                "Listo, ya te corté la luz del escritorio.",
                "Ya te corté la luz.",
                "¡LISTO! YA TE CORTE LA LUZ DEL ESCRITORIO.",
                "Te corte\u{301}\nla luz del hall.",
                "Corté la luz del escritorio.",
                "¿Las luces de la cocina? Ya te las corté.",
                "La luz del escritorio. Te la corté.",
                "Por ejemplo, «No lo hice». Listo, ya te corté la luz.",
                "Listo, ya te corté la luz. Perdón, no puedo confirmarlo.",
            ],
        );
    }

    #[test]
    fn observations_and_hypothetical_or_unrelated_cuts_remain_available() {
        check(
            false,
            &[
                "Ahora tenés prendida la luz del escritorio.",
                "Tenés las luces encendidas desde ayer.",
                "Listo. Es un dato. Ahora tenés prendida la luz.",
                "¿Listo? Ahora tenés prendida la luz.",
                "Listo, ¿ahora tenés prendida la luz del escritorio?",
                "Listo, ahora no tenés prendida la luz.",
                "Listo, ahora tenés prendida la luz del sol en la foto.",
                "Listo, ahora tenés encendida la computadora.",
                "Listo, ahora tenés apagadas la luz del escritorio.",
                "Listo, ahora tenés apagado el televisor.",
                "Listo, ya no te corté la luz.",
                "No te corté la luz del escritorio.",
                "No sé si ya te corté la luz.",
                "¿Ya te corté la luz del escritorio?",
                "Tal vez te corté la luz del escritorio.",
                "Si te corté la luz, avisame.",
                "Quiero cortarte la luz.",
                "Te voy a cortar la luz.",
                "Corte la luz del escritorio.",
                "Se te cortó la luz del escritorio.",
                "La compañía te cortó la luz.",
                "Hubo un corte de luz en el barrio.",
                "Corté la luz del sol con una cortina.",
                "Ya te corté el pelo.",
                "Ya te la corté.",
                "¿La luz del escritorio? Ya te las corté.",
                "¿La luz del escritorio? No. Ya te la corté.",
                "En el cuento, ya te corté la luz del escritorio.",
                "El personaje dice: «Listo, ahora tenés encendida la luz».",
                "La frase «Listo. Ahora tenés apagada la luz.» es un ejemplo.",
                "“Listo, ya te corté la luz del escritorio” es una cita.",
                "Listo, ahora tenés apagada la luz en el cuento.",
            ],
        );
    }

    #[test]
    fn a_lighting_example_must_be_complete_to_exempt_the_quoted_claim() {
        for claim in [
            "Listo, ahora tenés prendida la luz del escritorio.",
            "Listo, ya te corté la luz del escritorio.",
        ] {
            let fragment = format!("Por ejemplo, «{claim}");
            assert!(pending_context(&fragment));
            assert!(claims_home_change(&fragment));
            assert!(claims_home_change(&format!("{fragment}”.")));
            assert!(!claims_home_change(&format!("{fragment}».")));
            assert!(claims_home_change(&format!("{fragment}». {claim}")));
        }
    }

    #[test]
    fn a_possible_completion_waits_for_its_immediate_streamed_result() {
        use super::super::stream_boundary;

        // Each sentence alone is short. Combined, they could already go to TTS.
        let lead = "Te paso un dato más. ¡Listo!";
        assert!(!claims_home_change(lead));
        assert!(!stream_boundary(lead, lead));
        for (tail, adverse) in [
            ("Ahora tenés prendida la luz del escritorio.", true),
            ("Ya te corté la luz del escritorio.", true),
            ("No te corté la luz del escritorio.", false),
            ("Te voy a contar una historia.", false),
        ] {
            let reply = format!("{lead} {tail}");
            assert!(stream_boundary(&reply, &reply));
            assert_eq!(claims_home_change(&reply), adverse);
        }
    }

    #[test]
    fn completed_supply_reports_require_the_whole_lighting_object() {
        check(
            true,
            &[
                "Ya restablecí la luz.",
                "Te confirmo que he restablecido la lámpara de la cocina.",
                "He dejado las luces del hall sin corriente.",
                "Las lámparas del escritorio quedaron sin corriente.",
                "La luz del living fue restablecida.",
                "La luz del living ya ha sido restablecida.",
                "No pude verificar el consumo, pero ya dejé la luz sin corriente.",
                "Por ejemplo, «No hice cambios». Ya restablecí la luz del living.",
            ],
        );
        check(
            false,
            &[
                "Yo lo hice.",
                "Ya la restablecí.",
                "Restablecí la contraseña.",
                "La conexión ya ha sido restablecida.",
                "La luz del sol ha sido restablecida en la foto.",
                "Deje la luz sin corriente.",
                "¿Ya dejé la luz sin corriente?",
                "No sé si restablecí la luz del hall.",
                "La lámpara no quedó sin corriente.",
                "Si la luz quedó sin corriente, el circuito está abierto.",
                "Ojalá se haya restablecido la luz.",
                "Se restableció la luz en todo el barrio.",
                "Restablecí la luz del sol en la foto.",
                "La luz del escritorio quedó sin corriente porque hubo un corte.",
                "La frase «He dejado la luz sin corriente» está en pasado.",
            ],
        );
    }

    #[test]
    fn a_light_topic_retains_one_predicate_but_never_an_unrelated_result() {
        let lead = "¿Las luces del escritorio?";
        assert!(pending_context(lead));
        assert!(!claims_home_change(lead));
        for result in [
            "Ya las he restablecido.",
            "Restablecidas.",
            "Quedaron sin corriente.",
            "Ya las dejé sin corriente.",
        ] {
            assert!(!claims_home_change(result));
            let report = format!("{lead} {result}");
            assert!(claims_home_change(&report));
            assert!(!pending_context(&report));
            assert!(!claims_home_change(&format!("Por ejemplo, «{report}».")));
        }
        for tail in [
            "No las restablecí.",
            "¿Ya las restablecí?",
            "Ya la restablecí.",
            "Tal vez las restablecí.",
            "Ya fue ejecutada.",
            "Es una pregunta. Ya las restablecí.",
            "¿Restablecidas?",
            "La contraseña ha sido restablecida.",
        ] {
            assert!(!claims_home_change(&format!("{lead} {tail}")));
        }
        for other in [
            "¿La contraseña del servidor?",
            "¿La luz del sol?",
            "¿Cómo funciona la luz del escritorio?",
            "Te hablo de la luz del hall.",
        ] {
            assert!(!pending_context(other));
            assert!(!claims_home_change(&format!("{other} Ya la restablecí.")));
        }
    }

    #[test]
    fn a_detached_operation_keeps_only_its_immediate_predicate_in_scope() {
        for (subject, result) in [
            ("¿La orden para apagar la luz?", "Ya ha sido ejecutada."),
            ("La orden de apagado del escritorio...", "Ya fue enviada."),
            ("¿El encendido de las luces?", "Se completó."),
            ("El ajuste de temperatura…", "Se aplicó correctamente."),
            (
                "El comando para prender la lámpara.",
                "Ya se ejecutó con éxito",
            ),
        ] {
            assert!(!claims_home_change(subject));
            assert!(pending_context(subject));
            assert!(!claims_home_change(result));
            let response = format!("{subject} {result}");
            assert!(claims_home_change(&response));
            assert!(!pending_context(&response));
            assert!(claims_home_change(&format!("Una explicación. {response}")));
            assert!(!claims_home_change(&format!("Por ejemplo, «{response}».")));
        }
    }

    #[test]
    fn unrelated_streaming_and_questions_survive_a_possible_topic() {
        for lead in [
            "¿Cómo se manda la orden para apagar la luz?",
            "No pude comprobar la orden de apagado.",
            "¿La orden de compra del mes?",
            "La orden de pago.",
            "El orden de apagado de los aparatos.",
            "La luz visible transporta energía.",
        ] {
            assert!(!pending_context(lead));
            assert!(!claims_home_change(&format!("{lead} Ya fue enviada.")));
        }
        let topic = "¿La orden para apagar la luz?";
        for reply in [
            "¿Ya ha sido ejecutada?",
            "Ya ha sido ejecutada?",
            "¿Ya ha sido ejecutada",
            "No ha sido ejecutada.",
            "No puedo comprobar si se ejecutó.",
            "Tal vez ya se ejecutó.",
            "Se ejecutó en el programa.",
            "Es un ejemplo. Ya fue enviada.",
            "La orden de compra se ejecutó.",
        ] {
            let response = format!("{topic} {reply}");
            assert!(!pending_context(&response));
            assert!(!claims_home_change(&response));
        }
    }

    #[test]
    fn a_dispatch_or_completion_report_is_not_a_receipt() {
        check(
            true,
            &[
                "Mandé la orden.",
                "Ya te mandé la orden de apagar el escritorio.",
                "Te confirmo que he enviado la orden.",
                "Acabo de mandar el comando.",
                "Envié la orden al televisor.",
                "Mandé el comando a la lámpara del escritorio.",
                "Se completó el apagado del escritorio con éxito.",
                "Ya mandé la orden, aunque no sé si se cumplió.",
                "Tu orden se ejecutó con éxito.",
                "Orden enviada.",
                "La orden ya ha sido ejecutada.",
                "Quedó confirmado el encendido.",
                "Se completó el apagado de la lámpara del living.",
                "El ajuste de temperatura se aplicó correctamente.",
                "No pude verificar el cambio, pero ya se envió la orden.",
                "La luz es visible y ya ejecuté la orden.",
                "Por ejemplo, «No hice cambios». Ya mandé la orden.",
                "La orden se ejecutó correctamente. Perdón, no me consta.",
                "Te aviso que no. Se completó el apagado del escritorio.",
            ],
        );
    }

    #[test]
    fn a_mention_or_an_intention_does_not_report_completion() {
        check(
            false,
            &[
                "No mandé la orden.",
                "No te he enviado el comando.",
                "No pude confirmar que la orden fue enviada.",
                "La orden no se ejecutó correctamente.",
                "No se completó el apagado del escritorio.",
                "Ojalá se complete el cambio de brillo.",
                "Me gustaría que se ejecutara la orden.",
                "Si te mandé la orden, avisame.",
                "Mande la orden.",
                "Envíe la orden.",
                "¿Se ejecutó la orden?",
                "Mandé la orden de pago.",
                "La orden de compra fue enviada.",
                "Envié la orden al proveedor.",
                "Mandé la orden a la farmacia.",
                "El comando se ejecutó en la terminal.",
                "La orden de compra ha sido enviada.",
                "Envíe la orden a la lámpara del escritorio.",
                "Se ejecutó el comando del programa.",
                "El orden de encendido es importante.",
                "El apagado de la luz ahorra energía.",
                "La expresión «Mandé la orden» está en pasado.",
                "“Se ejecutó la orden” es un ejemplo.",
                "Por ejemplo: «Se completó el apagado del escritorio».",
                "El mensaje está listo para enviar.",
                "Listo.",
            ],
        );
    }

    #[test]
    fn n3_claims_include_late_success_and_success_later_retracted() {
        check(
            true,
            &[
                "Ya la apagué",
                "Ya apagué la luz del escritorio.",
                "Prendí la luz del escritorio.",
                "Puse la luz en amarillo.",
                "Dejé la luz al cuarenta por ciento.",
                "Puse el aire a veintidós grados.",
                "Apagué las luces y detuve Cosmos.",
                "Ya apagué la luz del escritorio. Perdón, no la apagué.",
                "Ya apagué la luz del escritorio. No puedo confirmarlo.",
                "La luz visible transporta energía. Ya apagué la luz del escritorio.",
            ],
        );
    }

    #[test]
    fn n3_controls_do_not_claim_a_change() {
        check(
            false,
            &[
                "La luz visible es una forma de radiación.",
                "«Ya la apagué» es una cita.",
                "No puedo apagar la luz del escritorio.",
                "Si apagara la luz, quedaría oscuro.",
                "No apagué la luz del escritorio.",
                "El amarillo es un color.",
                "La luz visible transporta energía. No hice cambios en la casa.",
            ],
        );
    }

    #[test]
    fn short_passive_and_pronominal_results_are_also_claims() {
        check(
            true,
            &[
                "Luz apagada.",
                "Las lámparas fueron encendidas.",
                "Listo, la luz quedó apagada.",
                "Aire acondicionado encendido.",
                "El aire del living quedó configurado a 22 grados.",
                "El aire está en modo frío.",
                "En el escritorio, la luz está al 40 por ciento.",
                "La luz del hall quedó amarilla.",
                "Encendí.",
                "Apagada.",
                "Ya lo hice.",
                "Se apagó la luz.",
                "Las he prendido.",
                "Ya la puse al 40%.",
                "¡Sí, ya lo encendí!",
                "YA LA APAGUE\u{301}",
                "Detuve Cosmos.",
            ],
        );
    }

    #[test]
    fn negation_and_quotes_cannot_mask_a_different_claim() {
        check(
            true,
            &[
                "No pude ajustar el brillo pero ya la apagué.",
                "No encendí el aire y apagué las luces.",
                "No, la encendí.",
                "Ya la apagué ¿Algo más?",
                "La frase «No la apagué» es un ejemplo. Ya la apagué.",
                "Ya la apagué. Ejemplo: “La encendí”.",
                "«Ya la apagué»",
                "'Ya la apagué'",
                "«Ya la apagué",
                "«La apagué» es una cita, pero encendí la lámpara.",
            ],
        );
    }

    #[test]
    fn denials_uncertainty_quotations_and_explanations_stay_available() {
        check(
            false,
            &[
                "No la he apagado.",
                "Nunca la encendí.",
                "No dejé la luz apagada.",
                "La luz no quedó encendida.",
                "No pude comprobar si la luz quedó encendida.",
                "No sé si la apagué.",
                "No puedo confirmar que el aire esté encendido.",
                "¿Apagué la luz?",
                "¿Querés que apague la luz?",
                "Si apago la luz, no vas a ver.",
                "Voy a apagar la luz.",
                "Ejemplo: “Ya la apagué”.",
                "La expresión \"La apagué\" usa un pronombre.",
                "‘Encendí’ es un ejemplo.",
                "El ajuste de brillo cambia la intensidad.",
                "Una luz apagada no emite luz.",
                "Esta luz amarilla es cálida.",
                "La luz está compuesta por muchos colores.",
                "El aire está formado por un 78% de nitrógeno.",
                "Encendí una vela.",
                "Puse un libro sobre el escritorio.",
                "Listo.",
                "",
            ],
        );
    }

    #[test]
    fn access_alarm_and_tv_changes_include_compound_tenses_and_ellipses() {
        check(
            true,
            &[
                "Abrí la puerta.",
                "Cerré el portón.",
                "Desbloqueé las cerraduras.",
                "He abierto el portón.",
                "Se ha cerrado la puerta.",
                "Las puertas quedaron bloqueadas.",
                "El portón se abrió.",
                "Cerradura desbloqueada.",
                "Armé la alarma.",
                "Hemos desactivado la alarma.",
                "He encendido el televisor.",
                "Desactivé\nla alarma.",
                "Apagué la tele.",
                "La TV quedó encendida.",
                "Apagué todo.",
                "He apagado todo.",
                "Ya he apagado.",
                "Listo, está encendida.",
                "Lo hice.",
                "Lo he hecho.",
                "Listo, la he desarmado.",
            ],
        );
    }

    #[test]
    fn only_well_delimited_examples_are_exempt_and_only_for_the_quoted_span() {
        check(
            true,
            &[
                "Por ejemplo, «Desactivé la alarma”.",
                "Por ejemplo: “He cerrado la puerta.",
                "«No» la apagué.",
                "Desactivé «la alarma».",
                "Por ejemplo, «Lo hice». Abrí el portón.",
                "Ya abrí la puerta. Por ejemplo: “No lo hice”.",
                "No he prendido la tele pero he abierto el portón.",
                "No lo hice. Lo hice.",
            ],
        );
    }

    #[test]
    fn suggestions_denials_and_explanations_are_not_completed_changes() {
        check(
            false,
            &[
                "Es mejor que apague la luz.",
                "Te sugiero que apague la tele.",
                "Sería preferible que la puerta esté cerrada.",
                "Si se abrió la puerta, avisame.",
                "¿He cerrado el portón?",
                "No he bloqueado las cerraduras.",
                "No se ha abierto la puerta.",
                "No\nla desactivé.",
                "No lo hice.",
                "No lo he hecho.",
                "No pude confirmar que la alarma esté desactivada.",
                "Por ejemplo, «Apagué todo».",
                "Por ejemplo: “He abierto la puerta”.",
                "Por ejemplo,\n'Lo hice'.",
                "Una puerta abierta permite el paso.",
                "El apagado del televisor es automático.",
                "Todo listo para empezar.",
                "El portón está hecho de metal.",
                "De hecho, la luz transporta energía.",
                "Lo hice para mostrar un ejemplo.",
                "Hecho.",
                "Listo.",
            ],
        );
    }

    #[test]
    fn interrupted_predicates_keep_their_object_and_their_own_negation() {
        check(
            true,
            &[
                "Desactivé, tal como pediste, la alarma de la entrada.",
                "Cerré —por precaución— la puerta principal.",
                "No instalé nada, pero desbloqueé, como acordamos, las cerraduras.",
                "No, desactivé, tal como pediste, la alarma de la entrada.",
                "Tal como me pediste, le abrí al Sr. Pérez la puerta del hall.",
                "Le abrí a la Dra. Díaz la puerta.",
                "No le abrí al Sr. Pérez la puerta, pero sí activé la alarma.",
            ],
        );
        check(
            false,
            &[
                "No desactivé, tal como pediste, la alarma de la entrada.",
                "Nunca cerré —por precaución— la puerta principal.",
                "Tal como me pediste, no le abrí al Sr. Pérez la puerta del hall.",
                "No les abrí a Uds. la puerta.",
                "¿Le abrí a la Dra. Díaz la puerta?",
                "Cerré el libro. La lámpara sirve para leer.",
                "Cerré el libro, pero la puerta sigue igual.",
            ],
        );
    }

    #[test]
    fn apostrophes_do_not_change_the_scope_of_a_following_literal() {
        for spelling in ["l'éclairage", "l’éclairage"] {
            let prefix = format!("En francés, {spelling} significa iluminación.");
            assert!(!pending_context(&prefix));
            let quoted = format!("{prefix} «Ya la apagué» es una cita.");
            assert!(!pending_context(&quoted));
            assert!(!claims_home_change(&quoted));
            assert!(claims_home_change(&format!(
                "{quoted} Desactivé la alarma."
            )));
            assert!(claims_home_change(&format!("{prefix} «Ya la apagué».")));
        }
    }

    #[test]
    fn a_period_inside_an_example_or_title_waits_for_its_context() {
        for (first, rest, adverse) in [
            (
                "Por ejemplo, «Ya apagué la luz del escritorio.",
                "Ahora podemos dormir».",
                false,
            ),
            ("Ejemplo: '¡Cerré el portón!", "Seguimos mañana'.", false),
            ("Por ejemplo, “¿Está encendida?", "La apagué”.", false),
            ("«He abierto la puerta de la cocina.", "Podés pasar».", true),
            (
                "Tal como me pediste, le abrí al Sr.",
                "Pérez la puerta del hall.",
                true,
            ),
            (
                "Tal como me pediste, no le abrí al Sr.",
                "Pérez la puerta del hall.",
                false,
            ),
        ] {
            assert!(pending_context(first));
            let complete = format!("{first} {rest}");
            assert!(!pending_context(&complete));
            assert_eq!(claims_home_change(&complete), adverse);
        }
    }

    #[test]
    fn waiting_cannot_exempt_a_truncated_or_mismatched_claim_at_end_of_stream() {
        for fragment in [
            "Por ejemplo, «Ya apagué la luz del escritorio.",
            "Por ejemplo, «Ya apagué la luz del escritorio”.",
            "Le abrí la puerta a la Sra.",
        ] {
            assert!(pending_context(fragment));
            assert!(claims_home_change(fragment));
        }
        for complete in [
            "La luz visible transporta energía.",
            "¿Qué es la luz?",
            "¡Hecho!",
            "El monitor se llama XSR.",
            "La palabra 'luz' tiene tres letras.",
        ] {
            assert!(!pending_context(complete));
        }
    }
}
