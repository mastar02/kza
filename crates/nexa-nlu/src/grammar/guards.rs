//! Reasons a device utterance cannot authorize an immediate action.

use crate::normalize::{fold, words};

use super::lexicon::{action, entity_at};
use super::light::brightness;
use super::{Domain, GrammarBlock};

pub(crate) fn has_deferral_time(text: &str) -> bool {
    DEFERRAL.is_match(text)
}

pub(crate) fn security_order(text: &str) -> bool {
    let plain = words(text);
    LOCK_ORDER.is_match(&plain) || ALARM_ORDER.is_match(&plain)
}

/// Recognize a direct prohibition without adding negative subjunctives to
/// the action lexicon. An omitted object/clitic only permits the generic
/// "No hice cambios en la casa" notice. It identifies no device or room.
pub(crate) fn negative_light_switch(core: &str) -> bool {
    let core = core.strip_prefix('¡').unwrap_or(core);
    let folded = fold(core.strip_suffix(['.', '!']).unwrap_or(core));
    // Keep these immediate adverbs separate from scheduled instructions,
    // quoted clauses and conjunctions. Strip at most one qualifier.
    let phrase = ["por ahora", "ahora", "todavia", "aun"]
        .iter()
        .find_map(|adverb| {
            folded
                .strip_prefix(adverb)
                .and_then(|rest| rest.strip_prefix(' '))
                .or_else(|| {
                    folded
                        .strip_suffix(adverb)
                        .and_then(|rest| rest.strip_suffix(' '))
                })
        })
        .unwrap_or(&folded);
    let Some(("no" | "nunca" | "jamas" | "tampoco", body)) = phrase.split_once(' ') else {
        return false;
    };
    let body = body.strip_prefix("me ").unwrap_or(body);
    let prohibition = |word: &str| {
        matches!(
            word,
            "prendas" | "enciendas" | "encendas" | "apagues" | "prenda" | "encienda" | "apague"
        )
    };
    // An omitted object or clitic is enough to decline an action. Do not
    // resolve the pronoun or import a target from the preceding turn.
    let Some((head, target)) = body.split_once(' ') else {
        return prohibition(body);
    };
    if matches!(head, "la" | "lo" | "las" | "los") {
        return prohibition(target);
    }
    if !prohibition(head) {
        return false;
    }
    let target = ["el ", "la ", "las ", "los "]
        .iter()
        .find_map(|article| target.strip_prefix(article))
        .unwrap_or(target);
    let (noun, scope) = target.split_once(' ').unwrap_or((target, ""));
    super::canonical_room(target).is_some()
        || (entity_at(noun) == Some(Domain::Light)
            && super::rooms::resolve_room(scope, None, Domain::Light, noun).is_ok())
}

// A negation with an ambiguous verb and an exact room may refer to money
// or to a switch. Veto only. Never turn "pagues" into a lighting verb, even
// for a reply, or strip punctuation for the positive command grammar.
fn ambiguous_prohibition(folded: &str) -> bool {
    let Some(("no" | "nunca" | "jamas" | "tampoco", body)) = folded.split_once(' ') else {
        return false;
    };
    let body = body.strip_prefix("me ").unwrap_or(body);
    let Some(("pagues" | "pague", target)) = body.split_once(' ') else {
        return false;
    };
    let target = target
        .strip_prefix("el ")
        .or_else(|| target.strip_prefix("la "))
        .unwrap_or(target);
    super::canonical_room(target).is_some()
}

// A prohibition can omit its object. With an explicit noun, require a
// device or room to keep "prohibido prender fuego" conversational.
fn prohibited_switch(folded: &str) -> bool {
    SWITCH_PROHIBITION.captures_iter(folded).any(|m| {
        m.name("clitic").is_some()
            || m.name("target").is_none_or(|noun| {
                entity_at(noun.as_str()).is_some() || super::canonical_room(noun.as_str()).is_some()
            })
    })
}

// A preposition can turn a clock phrase into a question about a schedule.
fn clock_question(folded: &str) -> bool {
    CLOCK_QUESTION.find_iter(folded).any(|q| {
        !matches!(
            folded[..q.start()].split_whitespace().next_back(),
            Some("a" | "para" | "hasta" | "desde" | "sobre" | "de" | "entre")
        )
    })
}

/// Determine why speech cannot authorize an immediate action.
pub(crate) fn non_immediate(core: &str) -> Option<GrammarBlock> {
    let folded = words(core);
    let has_device = folded.split_whitespace().any(|w| entity_at(w).is_some());
    let has_action = folded.split_whitespace().any(|w| action(w).is_some());
    if folded
        .split_whitespace()
        .any(|w| entity_at(w) == Some(Domain::Light))
        && brightness(&fold(core)).is_err()
    {
        return Some(GrammarBlock::InvalidBrightness);
    }
    // Require the clock request inside the quotation itself. Titles and
    // other quoted words elsewhere in a live question are not evidence.
    if folded.contains("hora")
        && QUOTATION
            .captures_iter(core)
            .any(|q| clock_question(&words(&q[1])))
    {
        return Some(GrammarBlock::ReportedSpeech);
    }
    // A remembered question can be about the clock, with no appliance
    // token. Do not mistake the quoted question for a live request.
    if !has_device
        && !has_action
        && !negative_light_switch(core)
        && !negative_light_switch(&folded)
        && !ambiguous_prohibition(&folded)
        && !recalled_question(&folded)
    {
        return prohibited_switch(&folded).then_some(GrammarBlock::Negation);
    }
    if let Some(reason) = speech_context(core, &folded) {
        return Some(reason);
    }
    if INFORMATION.is_match(&folded) {
        return Some(GrammarBlock::Information);
    }
    (has_device && has_deferral_time(&folded)).then_some(GrammarBlock::Deferred)
}

// A clock mention with reported speech can contain an intact time query.
// A reporting verb normally precedes it. An explicit topic ("lo de la
// hora") can also precede the verb. A date or "hora" alone never suffices.
fn recalled_question(folded: &str) -> bool {
    RECALLED_QUESTION.is_match(folded)
        || (folded.contains("hora")
            && (REPORTED_CLOCK
                .captures_iter(folded)
                .any(|m| m.name("aside").is_none())
                || (SPOKEN_QUOTATION.is_match(folded) && clock_question(folded))))
}

fn speech_context(core: &str, folded: &str) -> Option<GrammarBlock> {
    if prohibited_switch(folded) {
        return Some(GrammarBlock::Negation);
    }
    let checks = [
        (GrammarBlock::Negation, &*NEGATION),
        (GrammarBlock::Conditional, &*CONDITIONAL),
        (GrammarBlock::ReportedSpeech, &*REPORTED_SPEECH),
    ];
    for (reason, pattern) in checks {
        if pattern.is_match(if reason == GrammarBlock::ReportedSpeech {
            core
        } else {
            folded
        }) {
            return Some(reason);
        }
    }
    // ASR often removes the quotation marks but keeps the spoken marker,
    // sometimes as a separate sentence following a complete command.
    if SPOKEN_QUOTATION.is_match(folded) || recalled_question(folded) {
        return Some(GrammarBlock::ReportedSpeech);
    }
    if PAST_ACTION.is_match(core)
        || ambiguous_device_verb(core, folded)
        || PERFECT_ACTION.is_match(folded)
        || PAST_CONTEXT.is_match(folded)
    {
        return Some(GrammarBlock::Past);
    }
    let core_lower = core.to_lowercase();
    if FUTURE_INFLECTED.is_match(&core_lower) || FUTURE_PERIPHRASTIC.is_match(folded) {
        return Some(GrammarBlock::Future);
    }
    None
}

/// Turbo can drop the final stress in "dejé la luz al 40%". Agreement
/// on "deje" cannot distinguish a report from a formal imperative.
/// Check the whole turn before splitting clauses or accepting a model
/// proposal. Keep voseo and tuteo ("dejá", "deja") distinct.
fn ambiguous_device_verb(core: &str, folded: &str) -> bool {
    let mut tokens = folded.split_whitespace().peekable();
    let mut previous = "";
    let mut ambiguous = false;
    while let Some(word) = tokens.next() {
        if matches!(
            word,
            "deje"
                | "ajuste"
                | "configure"
                | "cambie"
                | "apague"
                | "corte"
                | "active"
                | "desactive"
                | "baje"
        ) {
            // An informational question about "el ajuste de brillo" or
            // "un corte de luz" stays informational. Exempt only this
            // noun, never a second verb elsewhere in the same turn.
            let noun = matches!(word, "ajuste" | "corte")
                && matches!(previous, "el" | "un")
                && tokens.peek() == Some(&"de")
                && !folded.starts_with("tengo ")
                && INFORMATION.is_match(folded);
            if !noun {
                ambiguous = true;
                break;
            }
        }
        previous = word;
    }
    ambiguous
        && (core.contains('%')
            || crate::normalize::has_phrase(folded, "por ciento")
            || folded
                .split_whitespace()
                .any(|w| entity_at(w).is_some() || super::canonical_room(w).is_some()))
}

/// Additional restrictions only. No variant can authorize an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferredActionLimit {
    Block,
    LocalLightOn,
    Standard,
}

/// Only an unambiguous second person can address the assistant.
/// An ASR result may omit accents and question marks. "Podré" still
/// describes the speaker; "podría" can refer to the speaker or a third party.
pub(crate) fn addressed_modal(lead: &str) -> bool {
    matches!(lead, "podes" | "puedes" | "podrias")
}

pub(super) fn after_modal(body: &str) -> Option<&str> {
    let (lead, tail) = body.split_once(' ')?;
    addressed_modal(lead).then_some(tail)
}

fn polite_switch(body: &str) -> bool {
    let Some(tail) = after_modal(body) else {
        return false;
    };
    let tail = tail.strip_prefix("por favor ").unwrap_or(tail);
    tail.split_whitespace().next().is_some_and(|verb| {
        action(verb).is_some() || matches!(verb, "encenderme" | "prenderme" | "apagarme")
    })
}

/// A model can suggest an appliance where the grammar saw none.
/// Check the whole request first.
pub(crate) fn inferred_action_limit(text: &str, wakes: &[String]) -> InferredActionLimit {
    use InferredActionLimit::{Block, LocalLightOn, Standard};
    let core = crate::normalize::strip_head(text, wakes);
    let folded = words(&core);
    let Some(first) = folded.split_whitespace().next() else {
        return Block;
    };
    if text.contains(['"', '«', '»', '“', '”', '‘', '’', '\''])
        || speech_context(&core, &folded).is_some()
        // Warnings and clock examples can be conversational. Keep them
        // outside model-suggested appliance actions even without punctuation.
        || crate::normalize::has_phrase(&folded, "ojo con")
        || (crate::normalize::has_phrase(&folded, "por ejemplo")
            && folded.split_whitespace().any(|word| matches!(word, "hora" | "horas")))
        || has_deferral_time(&folded)
        || folded.split_whitespace().any(|w| {
            matches!(
                w,
                "puedo" | "podre" | "podria"
                    | "no" | "nunca"
                    | "jamas"
                    | "tampoco"
                    | "ni"
                    | "sin"
                    | "evita"
                    | "evites"
                    | "olvidate"
                    | "cancela"
                    | "cancelar"
                    | "cancelalo"
            )
        })
        || folded.starts_with("deja de ")
    {
        return Block;
    }

    // Keep ordinary indirect requests, but a model may only propose
    // switching on the unique default light of the requesting room.
    let hint = folded.strip_suffix(" aca").unwrap_or(&folded);
    if matches!(
        hint,
        "esta oscuro" | "esta muy oscuro" | "esta re oscuro" | "tengo poca luz" | "hay poca luz"
    ) {
        return if text.contains(['?', '¿']) {
            Block
        } else {
            LocalLightOn
        };
    }
    if matches!(
        folded.as_str(),
        "tengo poca luz podes prender"
            | "tengo poca luz podes encender"
            | "tengo poca luz podes prender la luz"
            | "tengo poca luz podes encender la luz"
    ) {
        return LocalLightOn;
    }
    if (first != "tengo" && INFORMATION.is_match(&folded))
        || matches!(
            first,
            "cuanto"
                | "cuantos"
                | "cuanta"
                | "cuantas"
                | "cual"
                | "cuales"
                | "decime"
                | "dime"
                | "contame"
                | "cuentame"
                | "explicame"
                | "consulta"
        )
        || ((addressed_modal(first) || text.contains(['?', '¿'])) && !polite_switch(&folded))
    {
        Block
    } else {
        Standard
    }
}

/// Recover only a complete command. Never search the middle of a sentence
/// for a verb: a quote, a reminder or an explanation can contain one.
pub(crate) fn inferred_home_command(
    text: &str,
    wakes: &[String],
    source_room: &str,
) -> Option<super::HomeCommand> {
    if inferred_action_limit(text, wakes) != InferredActionLimit::Standard {
        return None;
    }
    let core = crate::normalize::strip_head(text, wakes);
    let folded = fold(
        core.trim_start_matches(['¿', '¡'])
            .trim_end_matches(['.', '?', '!']),
    );
    let body = after_modal(&folded).unwrap_or(&folded);
    let body = body.strip_prefix("por favor ").unwrap_or(body);
    // Check the full stop *before* removing the suffix. Otherwise
    // "luz. por favor" becomes "luz." and the parser can erase it.
    if body.contains(". ") {
        return None;
    }
    let body = body.strip_suffix(" por favor").unwrap_or(body);
    // Preserve the existing handling of courtesy commas and decimals.
    if body.contains(['?', '¿', '!', ':', ';']) || body.contains(", ") {
        return None;
    }
    let (verb, rest) = body.split_once(' ').unwrap_or((body, ""));
    let verb = match verb {
        "encenderme" => "encender",
        "prenderme" => "prender",
        "apagarme" => "apagar",
        _ => {
            action(verb)?;
            verb
        }
    };
    let command = format!("{verb} {rest}");
    match super::parse_core(command.trim_end(), Some(source_room)) {
        super::GrammarMatch::Command(cmd) if !cmd.room_only => Some(cmd),
        _ => None,
    }
}

regex_patterns! {
    LOCK_ORDER => concat!(
        r"\b(?:cerr(?:a|ar|e|en|ala|alo|arla|arlo)|cierr(?:a|e|en|ala|alo)|abr(?:i|ir|a|an|ila|ilo|irla|irlo)",
        r"|(?:des)?trab(?:a|ar|e|en|ala|alo|arla|arlo)|(?:des)?bloque(?:a|ar|e|en))\b(?: \S+){0,4}?",
        r" +(?:puertas?|porton(?:es)?|cerraduras?|cerrojos?|candados?|rejas?|garag(?:e|es)|garaj(?:e|es)|llave)\b",
        r"|\b(?:ech|pas)(?:a|ar|e|ale|arle) (?:la )?llave\b"
    );
    ALARM_ORDER => concat!(
        r"\b(?:(?:des)?activ|(?:des)?arm|(?:des)?conect)(?:a|ar|e|en|ala|arla)\b(?: \S+){0,3}? alarmas?\b",
        r"|\b(?:encend|prend)(?:e|er|ela|erla)\b(?: \S+){0,3}? alarmas?\b"
    );
    DEFERRAL => r"\b(?:manana|mas tarde|despues|luego|en (?:\w+ ){1,5}(?:segundos?|minutos?|horas?)|a las? (?:[0-9]+|una?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce))\b";
    NEGATION => r"\b(?:no|nunca|jamas|tampoco|ni se (?:te|le|les) ocurra) \w+";
    SWITCH_PROHIBITION => concat!(
        // After "ojo con" the article in "la prenda" introduces a noun.
        // Other prohibitions allow a clitic, as in "que nadie la prenda".
        r"\b(?:(?:que (?:a )?nadie(?: se le ocurra)?|por nada del mundo|bajo ningun concepto|",
        r"en ningun caso|de ninguna manera|prohibido) (?:(?:me|se) )?(?:(?P<clitic>las?|los?) )?|ojo con )",
        r"(?:apag(?:ar|ue[ns]?)|prend(?:er|a[ns]?)|encend(?:er|as)|encienda[ns]?)\b",
        r"(?: (?:ahora(?: mismo)?|ya|aun|hoy|todavia|manana|luego|despues|enseguida|[a-z]{2,}mente|tod[oa]s?)\b){0,2}",
        r"(?: (?:el|las?|los|est?(?:e|[oa]s?)|mis?|tus?|sus?|nuestr[oa]s?)\b)?(?: (?P<target>\w+))?"
    );
    QUOTATION => r#"["«“‘']([^"«»“”‘’']+)["»”’']"#;
    CLOCK_QUESTION => concat!(
        r"\b(?:que horas? (?:es|son|era|eran|tenes|tenemos|tenias)|(?:tenes|tienes) hora|",
        r"(?:decime|dime|(?:dar|decir|pasar)(?:me)?|sabes|me (?:das|pasas|decis|dirias|darias)) la hora)\b"
    );
    RECALLED_QUESTION => concat!(
        r"^(?:la|mi|tu|su|nuestra) (?:pregunta|consulta) ",
        r"(?:(?:anterior|original|(?:por|sobre) la hora|del? (?:\w+ ){0,2}\w+) )?",
        r"(?:fue|era|habia sido) \w"
    );
    REPORTED_CLOCK => concat!(
        // Consume the aside as one unit. A later reporting verb still counts.
        r"(?P<aside>\bpor ejemplo\b)|\b(?:dije|dijo|dijiste|dijeron|dijimos|dicho|decia|decian|",
        r"pregunte|pregunto|preguntaste|preguntaron|preguntamos|preguntado|",
        r"(?:ejemplo|frase)(?: \w+){0,4} (?:es|era|fue|dice|decia)|",
        r"me acord(?:e|aba) de|me acuerdo de|(?:tuve|tuvo|tuviste|tuvieron) que contestar)",
        r"(?: \w+){0,12} (?:que horas? (?:es|son|era|eran|tenes|tenemos|tenias)|(?:tenes|tienes) hora|la hora)\b",
        r"|\b(?:pedi|pediste|pidio|pidieron|(?:he|has|ha|hemos|han|habia[ns]?|habiamos) pedido) ",
        r"(?:que (?:\w+ ){1,2})?la hora\b",
        r"|\blo de la hora (?:\w+ ){0,4}(?:pregunte|preguntaste|preguntaron|preguntado|pedi|pedido)\b"
    );
    CONDITIONAL => r"\b(?:ojala|si|cuando|aunque|en caso de que) \w+";
    REPORTED_SPEECH => r"\b(?:dije|dijo|dijiste|dijeron|coment[oé]|comentaste|comentaron|pregunt[oé]|preguntaste|preguntaron|avis[oé]|explic[oé])\b";
    SPOKEN_QUOTATION => concat!(
        r"\b(?:es|era|fue|seria) (?:(?:solo|solamente|apenas) )?(?:un ejemplo|una cita|una frase de ejemplo)\b",
        r"|\b(?:estoy citando|entre comillas|fin de (?:la )?cita|(?:abro|cierro) comillas)\b"
    );
    PAST_ACTION => r"\b(?:\w+(?:aste|iste|aron|ieron|asteis|isteis)|apagué|prendí|encendí|bajé|cerré|cambié|pausé|frené|puse|puso|pusimos|apag[oó]|prendi[oó]|encendi[oó]|subi[oó]|bajó|cerró|abri[oó]|(?:ajust|configur|dej|activ|desactiv|par|cambi|levant)[éó]|reprodujo|apagaba[ns]?|prend[ií]a[ns]?|encend[ií]a[ns]?|sub[ií]a[ns]?|bajaba[ns]?|cerraba[ns]?|abr[ií]a[ns]?|pon[ií]a[ns]?)\b";
    PERFECT_ACTION => r"\b(?:he|has|ha|hemos|han|habia[ns]?|habiamos|hubo|habras?) (?:\w+ ){0,2}(?:apagado|prendido|encendido|subido|bajado|cerrado|abierto|puesto|activado|desactivado|cambiado)\b";
    PAST_CONTEXT => r"\b(?:ayer|anteayer|anoche|recien|antes|(?:ya|yo) (?:subi|abri))\b";
    FUTURE_INFLECTED => r"\b(?:apagar|prender|encender|subir|bajar|cerrar|abrir|activar|desactivar|poner)(?:é|ás|á|emos|án)\b";
    FUTURE_PERIPHRASTIC => r"\b(?:voy|vas|va|vamos|van) a (?:apagar|prender|encender|subir|bajar|cerrar|abrir|activar|desactivar|poner)\b";
    INFORMATION => r"^(?:(?:decime|dime|contame|cuentame|explicame) )?(?:que|como|cuando|donde|quien|por que|para que)\b|^(?:(?:la luz|las luces|el aire|las? persianas?)(?: \w+){0,4} )?(?:esta|estas|estan|sigue|siguen|quedo|quedaron|tengo|tenes)\b";
}
