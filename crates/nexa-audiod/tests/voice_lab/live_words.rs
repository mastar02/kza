//! BA14. Literal BA7-P publication screen for the synthetic replay only.
//! A category is a label for comparison, never an instruction or a grant.

pub(super) fn accepts(shadow: &str) -> bool {
    literal(shadow).is_some()
}

pub(super) fn literal(shadow: &str) -> Option<&'static str> {
    // The source rules accept only ASCII spaces and precomposed vowels.
    // Check before lowercasing. Digits and % can match only BA5's exact
    // forty-percent phrases. No other rule consumes them.
    let mut text = String::with_capacity(shadow.len().min(96));
    for c in shadow.trim_matches(' ').chars() {
        match c {
            ' ' if text.ends_with(' ') => continue,
            'a'..='z' | 'A'..='Z' | ' ' | ',' | '¡' | '!' | '¿' | '?' | '.' | '4' | '0' | '%' => {
                text.push(c.to_ascii_lowercase());
            }
            'á' | 'é' | 'í' | 'ó' | 'ú' | 'Á' | 'É' | 'Í' | 'Ó' | 'Ú' => {
                text.extend(c.to_lowercase())
            }
            _ => return None,
        }
    }
    let (name, body) = text.split_once(' ')?;
    if !matches!(name, "nexa" | "nexa,") {
        return None;
    }
    framed(body, '¡', '!')
        .and_then(|core| imperative(core, body.starts_with('¡')))
        .or_else(|| question(framed(body, '¿', '?')?))
}

// A leading mark requires its matching closer. Without an opener the
// same closer or one final period is optional. Do not trim inside marks.
fn framed(text: &str, opener: char, closer: char) -> Option<&str> {
    if let Some(inner) = text.strip_prefix(opener) {
        inner.strip_suffix(closer)
    } else {
        Some(text.strip_suffix(['.', closer]).unwrap_or(text))
    }
}

fn courtesy(text: &str, allow_leading: bool) -> (&str, bool) {
    for (prefix, suffix) in [
        ("por favor, ", ", por favor"),
        ("por favor ", " por favor"),
        ("porfa, ", ", porfa"),
        ("porfa ", " porfa"),
    ] {
        if allow_leading && let Some(core) = text.strip_prefix(prefix) {
            return (core, true);
        }
        if let Some(core) = text.strip_suffix(suffix) {
            return (core, false);
        }
    }
    (text, false)
}

fn room_suffix(rest: &str) -> bool {
    matches!(
        rest,
        "" | " del escritorio" | " del living" | " del hall" | " de la cocina"
    )
}

fn imperative(body: &str, exclaimed: bool) -> Option<&'static str> {
    let (core, leading) = courtesy(body, true);
    let polite = core != body;
    if let Some(rest) = ["quiero que ", "te pido que ", "necesito que "]
        .iter()
        .find_map(|prefix| core.strip_prefix(prefix))
    {
        return match rest.split_once(' ')? {
            ("apagues" | "apagués", "la luz" | "las luces") => Some("off"),
            (
                "prendas" | "prendás" | "enciendas" | "encendas" | "encendás",
                "la luz" | "las luces",
            ) => Some("on"),
            _ => None,
        };
    }
    let (verb, object) = core.split_once(' ')?;
    let (lamp, group) = match verb {
        "apaga" | "apagá" | "apagame" | "apágame" => ("off", "room_off"),
        "prende" | "prendé" | "prendeme" | "préndeme" | "encende" | "encendé" | "enciende"
        | "encendeme" | "encéndeme" => ("on", "room_on"),
        "pone" | "poné" | "poneme" | "pon" if !polite => {
            return match object {
                "amarilla la luz" | "amarillas las luces" => Some("yellow"),
                "la luz amarilla" | "la luz en amarilla" if matches!(verb, "pone" | "poné") => {
                    Some("yellow")
                }
                "la luz al 40 %" | "la luz al 40 por ciento" | "la luz al cuarenta por ciento"
                    if matches!(verb, "pone" | "poné") =>
                {
                    Some("forty")
                }
                _ => None,
            };
        }
        _ => return None,
    };
    if let Some(rest) = object
        .strip_prefix("la luz")
        .or_else(|| object.strip_prefix("las luces"))
    {
        return room_suffix(rest).then_some(lamp);
    }
    // These two exclusions apply only to the group extension with a
    // courtesy expression. Bare BA5 groups retain their original forms.
    if polite && (exclaimed || (leading && verb.ends_with("me"))) {
        return None;
    }
    matches!(
        object,
        "el escritorio" | "el living" | "el hall" | "la cocina"
    )
    .then_some(group)
}

fn question(body: &str) -> Option<&'static str> {
    let (first, rest) = body.split_once(' ')?;
    match first {
        "como" | "cómo" => [
            "esta la luz",
            "está la luz",
            "estan las luces",
            "están las luces",
        ]
        .iter()
        .any(|prefix| rest.strip_prefix(prefix).is_some_and(room_suffix))
        .then_some("state"),
        "podés" | "podes" | "puedes" | "podrías" if !rest.starts_with("decirme ") => {
            match rest.split_once(' ')? {
                ("apagar", "la luz" | "las luces") => Some("off"),
                ("prender" | "encender", "la luz" | "las luces") => Some("on"),
                _ => None,
            }
        }
        _ => {
            let weather = body.strip_suffix(" afuera").unwrap_or(body);
            if matches!(
                weather,
                "qué temperatura hace"
                    | "que temperatura hace"
                    | "cuántos grados hace"
                    | "cuantos grados hace"
            ) {
                return Some("temperature");
            }
            let (core, _) = courtesy(body, false);
            clock(core.strip_suffix(" ahora").unwrap_or(core)).then_some("time")
        }
    }
}

fn clock(body: &str) -> bool {
    let ask = [
        "decime ",
        "dime ",
        "me decis ",
        "me decís ",
        "me dices ",
        "me podes decir ",
        "me podés decir ",
        "me podrias decir ",
        "me podrías decir ",
        "me puedes decir ",
        "podes decirme ",
        "podés decirme ",
        "podrias decirme ",
        "podrías decirme ",
        "puedes decirme ",
    ]
    .iter()
    .find_map(|prefix| body.strip_prefix(prefix));
    ask == Some("la hora")
        || matches!(
            ask.unwrap_or(body).split_once(' '),
            Some((
                "qué" | "que",
                "hora es" | "hora tenemos" | "hora tenes" | "hora tenés" | "horas son"
            ))
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(text: &str, expected: Option<&str>) {
        assert_eq!(literal(text), expected, "{text:?}");
        assert_eq!(accepts(text), expected.is_some(), "{text:?}");
    }

    #[test]
    fn original_categories_distinguish_lights_from_rooms() {
        for (lamp, room, verbs) in [
            ("off", "room_off", "apagá apaga apágame apagame"),
            (
                "on",
                "room_on",
                "prendé prende préndeme prendeme encendé encende enciende encéndeme encendeme",
            ),
        ] {
            for verb in verbs.split(' ') {
                for (group, suffix) in [
                    ("el escritorio", "del escritorio"),
                    ("la cocina", "de la cocina"),
                    ("el hall", "del hall"),
                    ("el living", "del living"),
                ] {
                    check(&format!(" NEXA,   ¡{verb}  {group}! "), Some(room));
                    check(&format!("Nexa {verb} las luces {suffix}."), Some(lamp));
                }
            }
        }
        for (text, label) in [
            ("NEXA   ¡APAGÁ LA LUZ!", "off"),
            ("Nexa, encendé la luz!", "on"),
            ("Nexa, ¿Cómo están las luces del living?", "state"),
            ("Nexa como esta la luz de la cocina.", "state"),
            ("Nexa, cuantos grados hace afuera?", "temperature"),
            ("Nexa, ¿QUÉ TEMPERATURA HACE?", "temperature"),
            ("Nexa, decime la hora.", "time"),
            ("Nexa, ¿qué horas son?", "time"),
            ("Nexa ¡poné la luz en amarilla!", "yellow"),
            ("Nexa pone la luz amarilla", "yellow"),
            ("Nexa, ¡poné la luz al cuarenta por ciento!", "forty"),
            ("Nexa poné la luz al 40 por ciento", "forty"),
            ("NEXA, PONE la luz al 40   %", "forty"),
        ] {
            check(text, Some(label));
        }
    }

    #[test]
    fn courtesy_wishes_modals_and_clock_have_distinct_boundaries() {
        for (text, label) in [
            ("Nexa, ¡por favor, apagá las luces de la cocina!", "off"),
            ("Nexa porfa prendeme la luz", "on"),
            ("Nexa, por favor encendé el escritorio!", "room_on"),
            ("Nexa apágame el hall, porfa.", "room_off"),
            ("Nexa, te pido que apagues la luz, por favor", "off"),
            ("Nexa ¡necesito que apagués las luces!", "off"),
            ("Nexa porfa quiero que encendás la luz", "on"),
            ("Nexa, te pido que prendas la luz", "on"),
            ("Nexa, quiero que enciendas las luces", "on"),
            ("Nexa, ¿podés prender las luces?", "on"),
            ("Nexa, podrías apagar la luz?", "off"),
            ("Nexa puedes encender la luz.", "on"),
            ("Nexa, ¿me decís la hora, porfa?", "time"),
            ("Nexa, ¿me podrías decir qué hora tenés ahora?", "time"),
            ("Nexa, podrias decirme que horas son por favor?", "time"),
            ("Nexa, ¿podés decirme la hora?", "time"),
            ("Nexa ¡poné amarilla la luz!", "yellow"),
            ("Nexa, poneme amarillas las luces", "yellow"),
        ] {
            check(text, Some(label));
        }
    }

    #[test]
    fn never_repairs_the_address_or_punctuation() {
        for text in [
            "",
            "  ",
            "Nexa",
            "Apagá la luz",
            "Nexus apagá la luz",
            "Néxa, apagá la luz",
            "Nexa,apagá la luz",
            "Nexa , apagá la luz",
            "Nexa. apagá la luz",
            "¡Nexa! apagá la luz",
            "Nexa,\tapagá la luz",
            "Nexa apagá\u{a0}la luz",
            "Nexa apaga\u{301} la luz",
            "Nexa, ¿qué hora es?\n",
            "Nexa, apagá la luz\0",
            "Nexa, ¡apagá la luz",
            "Nexa, ¡ apagá la luz!",
            "Nexa apagá la luz !",
            "Nexa, ¿podés apagar la luz.",
            "Nexa, ¿cómo está la luz",
            "Nexa, ¿apagá la luz?",
            "Nexa, apagá la luz?",
            "Nexa, ¿qué hora es??",
            "Nexa, apagá la luz…",
            "Nexa, apagá la luz！",
            "Nexa, «apagá la luz»",
            "\"Nexa, apagá la luz\"",
            "Nexa, ‘prendé la luz’",
        ] {
            check(text, None);
        }
    }

    #[test]
    fn rejects_context_and_unlisted_combinations_in_full() {
        for body in [
            "no apagues la luz",
            "no quiero que apagues la luz",
            "dijo que prendas la luz",
            "porfa no prendé la luz",
            "apagá la luz, mejor no",
            "si podés apagar la luz",
            "qué hora es. prendé la luz",
            "apagá la luz del hall y la cocina",
            "cómo está las luces",
            "cómo está la luz del hall del living",
            "apagad la luz",
            "pagar la luz",
            "quiero que apagues la luz de la cocina",
            "porfa apagame el living",
            "¡por favor apagá el hall!",
            "porfa apagá la luz, por favor",
            "poné la luz al 40%",
            "poné la luz al 40 % porfa",
            "poneme la luz amarilla",
            "poné amarilla las luces",
            "poné amarilla la luz del hall",
            "por favor poné amarilla la luz",
            "podrias apagar la luz?",
            "¿podés apagar la luz del escritorio?",
            "¿puedes apagar las luces porfa?",
            "¿porfa decime la hora?",
            "qué ahora tenemos",
            "decime en la hora",
            "la hora ahora",
            "cómo está la luz porfa?",
        ] {
            check(&format!("Nexa, {body}"), None);
        }
        check("Juan dijo Nexa, apagá la luz", None);
    }
}
