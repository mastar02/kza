//! Vetoes on generative replies only. A spoken destination is checked for
//! syntax, never resolved to a physical device. The prefix is never routed
//! or compared with an earlier switch that might be in flight.

use super::{
    Brain, beneficiary_question, direct_switch, fold, grammar, local_beneficiary,
    without_terminal_courtesy,
};

/// Preserve all punctuation after a single separated name. Only the
/// withdrawal veto may see this equivalent comma, never an action parser.
fn after_paused_name(text: &str) -> Option<&str> {
    if let Some(body) = text.strip_prefix("¿nexa? ") {
        return Some(body);
    }
    let tail = text.strip_prefix("nexa")?.trim_start();
    tail.strip_prefix("...")
        .or_else(|| tail.strip_prefix(['…', '?', '—', '–', '-', ':', ';']))
        .map(str::trim_start)
}

/// Inspect the complete punctuation-preserving normalized primary. In
/// particular a quoted request, "¿mejor no?" or a bare trailing "no"
/// is not a withdrawal.
pub(in crate::pipeline) fn withdrawn_switch(text: &str) -> bool {
    // An opening before the name does not invalidate a clear withdrawal.
    // Save the actual final sign before removing e.g. ", por favor!".
    let closed = text.ends_with('!');
    let body = without_terminal_courtesy(text);
    let body = body.strip_suffix(['.', '!']).unwrap_or(body);
    let Some(head) = body
        .strip_suffix("mejor no")
        .or_else(|| body.strip_suffix("cancelá"))
        .or_else(|| body.strip_suffix("cancela"))
    else {
        return false;
    };
    // A single spoken repair may introduce the *explicit* veto above.
    // Preserve the original left boundary for the complete-clause tests.
    let (head, closed) = before_repair(head, closed).unwrap_or((head, closed));
    if separated_request(head, closed) {
        return true;
    }
    let head = head.strip_prefix('¡').unwrap_or(head);
    // Require a real boundary. Keep any punctuation inside the instruction.
    let trimmed = head.trim_end();
    if trimmed.ends_with('?') {
        // An explicit withdrawal is final even from a different room.
        // Only local_question can turn this frame into a local candidate.
        let equivalent;
        let trimmed = if let Some(body) = after_paused_name(trimmed) {
            equivalent = format!("nexa, {body}");
            equivalent.as_str()
        } else {
            trimmed
        };
        return beneficiary_question(trimmed, Brain::names_light_location).is_some();
    }
    named_light_request(head) || withdrawn_percentage(head, closed)
}

// Preserve the separator before the whole interjection, including its
// optional opening mark. Never strip "digo" from e.g. "código".
fn repair_prefix(clause: &str) -> Option<&str> {
    let head = clause
        .strip_suffix("perdón")
        .or_else(|| clause.strip_suffix("perdon"))
        .or_else(|| clause.strip_suffix("digo"))?;
    head.strip_suffix('¡')
        .unwrap_or(head)
        .ends_with([' ', ',', ';', '.', '!', '?', '…'])
        .then_some(head)
}

// Return the intact request and whether its inner exclamation may still
// use the final '!'. Each inverted opening needs its own closing mark.
fn before_repair(head: &str, closed: bool) -> Option<(&str, bool)> {
    let (head, closed) = match head.strip_suffix('¡') {
        Some(prefix) if closed => (prefix, false),
        Some(_) => return None,
        None => (head, closed),
    };
    let trimmed = head.trim_end();
    let clause = match trimmed
        .strip_suffix("...")
        .or_else(|| trimmed.strip_suffix([',', ';', '.', '!', '…']))
    {
        Some(prefix) => prefix.trim_end(),
        None if trimmed.len() < head.len() => trimmed,
        None => return None,
    };
    repair_boundary(clause, trimmed.ends_with('!'), closed)
}

// Keep the closing mark on a repair separate from a possible second
// mark on the cancellation. A mark can close at most one opening.
fn repair_boundary(clause: &str, own: bool, final_mark: bool) -> Option<(&str, bool)> {
    let head = repair_prefix(clause)?;
    match head.strip_suffix('¡') {
        None => Some((head, own || final_mark)),
        Some(prefix) if own => Some((prefix, final_mark)),
        Some(prefix) => final_mark.then_some((prefix, false)),
    }
}

// Share the exact spoken form, including its opening and closing marks,
// without resolving a destination or creating an operation. A joined
// suffix is not a second clause.
fn separated_request(head: &str, closed: bool) -> bool {
    let head = if closed {
        head.strip_suffix('¡').unwrap_or(head)
    } else {
        head
    };
    let trimmed = head.trim_end();
    let request = match trimmed
        .strip_suffix("...")
        .or_else(|| trimmed.strip_suffix([',', ';', '…']))
    {
        Some(clause) => clause.trim_end(),
        None if head.len() != trimmed.len() || trimmed.ends_with(['.', '!']) => trimmed,
        None => return false,
    };
    super::separated_light_request(request)
}

// This check sees only the complete clause before the withdrawal. It can
// suppress a generated answer, never pass the clause to the action parser.
fn withdrawn_percentage(head: &str, closed: bool) -> bool {
    let trimmed = head.trim_end();
    // A mixed boundary such as "., cancelá" can still veto generation.
    // Never erase punctuation within the level or a question mark.
    let clause = if let Some(before) = trimmed.strip_suffix("...") {
        if before.ends_with('.') {
            return false;
        }
        before.trim_end()
    } else if let Some(before) = trimmed.strip_suffix([',', ';', '…']) {
        before.trim_end()
    } else if trimmed.len() < head.len() || trimmed.ends_with(['.', '!']) {
        trimmed
    } else {
        return false;
    };
    let Some(request) = after_name(clause) else {
        return false;
    };
    // The courtesy can precede an inner exclamation or be inside it.
    // Keep the one-courtesy limit across that boundary. A period next
    // to the separator does not itself close an inner exclamation.
    let lead = after_leading_courtesy(request);
    let request = lead.unwrap_or(request);
    let body = if let Some(inner) = request.strip_prefix('¡') {
        let inner = inner.strip_suffix('.').unwrap_or(inner);
        let Some(inner) = inner.strip_suffix('!').or_else(|| closed.then_some(inner)) else {
            return false;
        };
        inner
    } else {
        request.strip_suffix(['.', '!']).unwrap_or(request)
    };
    grammar::has_light_percentage(if lead.is_some() {
        body
    } else {
        without_one_courtesy(body)
    })
}

/// The speaker started a repair without supplying a replacement. Unlike a
/// withdrawal this neither acknowledges cancellation nor affects a pending
/// switch. Keep the entire instruction, including any quotation marks.
pub(in crate::pipeline) fn incomplete_light_correction(text: &str) -> bool {
    let body = text
        .strip_suffix("...")
        .or_else(|| text.strip_suffix(['.', '!', '…', ',']))
        .unwrap_or(text);
    repair_boundary(body, text.ends_with('!'), false)
        .is_some_and(|(head, closed)| light_clause(head, closed))
}

fn light_clause(head: &str, closed: bool) -> bool {
    if separated_request(head, closed) {
        return true;
    }
    // A leading mark on the vocative is optional, as in withdrawn_switch.
    // Inside a level request, each opening still needs its own close.
    let head = head.strip_prefix('¡').unwrap_or(head);
    named_light_request(head) || withdrawn_percentage(head, closed)
}

fn corrective_tail(tail: &str) -> bool {
    if tail.is_empty() || tail.contains(['«', '»', '"', '“', '”']) {
        return false;
    }
    if !tail.contains(['?', '¿']) {
        return true;
    }
    // A room repeated as a question is still a disputed destination.
    // Other questions do not identify a replacement.
    let question = tail.strip_prefix('¿').unwrap_or(tail);
    let question = question.strip_suffix('?').unwrap_or(question);
    ["la ", "las ", "la luz ", "las luces "]
        .into_iter()
        .any(|noun| {
            question
                .strip_prefix(noun)
                .is_some_and(Brain::names_light_location)
        })
}

/// A repair after a complete light instruction cannot be sent to chat to
/// decide which half to execute. Only used to ask for a fresh request.
/// Never resolve the new object or use the original clause as authority.
pub(in crate::pipeline) fn restarted_light_request(text: &str) -> bool {
    const SEPARATOR: [char; 6] = [' ', ',', ';', '.', '!', '…'];
    ["digo", "perdón", "perdon"].into_iter().any(|marker| {
        let Some(end) = text
            .match_indices(marker)
            .map(|(index, _)| index + marker.len())
            .find(|&end| {
                text[end..].starts_with(SEPARATOR) && repair_prefix(&text[..end]).is_some()
            })
        else {
            return false;
        };
        // Bare interjections and explicit withdrawals have their own outcomes.
        let rest = &text[end..];
        let tail = rest.trim_start_matches(SEPARATOR);
        if !corrective_tail(tail) {
            return false;
        }
        let separator = &rest[..rest.len() - tail.len()];
        let final_mark = text.ends_with('!') && !rest.contains(['¡', '.', '…']);
        repair_boundary(&text[..end], separator.contains('!'), final_mark)
            .is_some_and(|(prefix, closed)| light_clause(prefix, closed))
    })
}

fn after_name(named: &str) -> Option<&str> {
    after_paused_name(named)
        .or_else(|| {
            named
                .strip_prefix("nexa")?
                .strip_prefix([' ', ',', '.', '!'])
        })
        .map(str::trim_start)
}

fn after_leading_courtesy(request: &str) -> Option<&str> {
    ["por favor, ", "porfa, ", "por favor ", "porfa "]
        .into_iter()
        .find_map(|lead| request.strip_prefix(lead))
}

fn without_one_courtesy(request: &str) -> &str {
    after_leading_courtesy(request).unwrap_or_else(|| without_terminal_courtesy(request))
}

fn named_light_request(head: &str) -> bool {
    let trimmed = head.trim_end();
    let named = match trimmed.strip_suffix([',', '.', '!', ';', '…']) {
        Some(request) => request.trim_end(),
        None if head.len() != trimmed.len() => trimmed,
        None => return false,
    };
    let Some(request) = after_name(named) else {
        return false;
    };
    // Look for a single internal courtesy before stripping an outer one.
    if Brain::names_medial_switch(request) || local_beneficiary(request).is_some() {
        return true;
    }
    let body = without_one_courtesy(request);
    if grammar::has_explicit_light_setting(body) || grammar::has_preposed_light_color(&fold(body)) {
        return true;
    }
    let Some((verb, target)) = body.split_once(' ') else {
        return false;
    };
    (direct_switch(&fold(verb)).is_some() || matches!(verb, "apagad" | "prended" | "encended"))
        && matches!(
            target,
            "la luz"
                | "las luces"
                | "el escritorio"
                | "la luz del escritorio"
                | "la luz del living"
                | "la luz de la cocina"
                | "la luz del hall"
        )
}

#[cfg(test)]
mod tests {
    use super::{incomplete_light_correction, withdrawn_switch};
    use nexa_nlu::normalize::normalize_utterance;

    #[test]
    fn a_courtesy_veto_keeps_the_place_and_the_sentence_boundary() {
        for text in [
            "Nexa, por fa prendé la luz de la cocina... Cancelá.",
            "Nexa, por fa prendé las luces… Mejor no.",
            "¡Nexa! ¡Porfa, prendé la luz! Cancelá!",
            "¡Nexa! ¡Porfa, prendé la luz!¡Mejor no!",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
        for text in [
            "Nexa, por fa apagá la luz¡Cancelá!",
            "Nexa, por fa apagá la luzcancelá!",
            "Nexa, por fa prendé la luz del living a las dos. Mejor no.",
            "¡Nexa! ¡Porfa, apagá la luz! ¿Mejor no?",
            "Nexa, por fa prendé la luz de la cocina. «Cancelá».",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
        for text in [
            "¡Nexa! ¡Porfa, apagá la luz de la cocina! Perdón!",
            "Nexa, por fa apagá la luz del living... ¡Perdón!",
        ] {
            assert!(
                incomplete_light_correction(&normalize_utterance(text)),
                "{text}"
            );
        }
    }

    #[test]
    fn a_separate_exclamation_or_ellipsis_can_delimit_a_veto() {
        for request in [
            "¡Nexa! ¡Porfa! ¡Apágame la luz!",
            "Nexa, por fa prendé la luz",
        ] {
            for join in [" ", "... ", "… "] {
                for end in ["¡Cancelá!", "¡Mejor no!", "Cancelá."] {
                    let text = normalize_utterance(&format!("{request}{join}{end}"));
                    assert!(withdrawn_switch(&text), "{text}");
                    assert!(!incomplete_light_correction(&text));
                }
                for end in ["¡Perdón!", "¡Digo!", "digo..."] {
                    let text = normalize_utterance(&format!("{request}{join}{end}"));
                    assert!(!withdrawn_switch(&text));
                    assert!(incomplete_light_correction(&text), "{text}");
                }
                for end in [
                    "¿Mejor no?",
                    "«Cancelá»",
                    "¡Cancelá.",
                    "¡Perdón.",
                    "¿Perdón?",
                    "dijo cancelá",
                    "Perdón, la de la cocina",
                ] {
                    let text = normalize_utterance(&format!("{request}{join}{end}"));
                    assert!(!withdrawn_switch(&text), "{text}");
                    assert!(!incomplete_light_correction(&text), "{text}");
                }
            }
        }
    }

    #[test]
    fn a_retracted_separated_courtesy_cannot_get_a_success_claim() {
        for request in [
            "¡Nexa! ¡Porfa! ¡Apágame la luz!",
            "¡Nexa! ¡Porfa, prendé la luz!",
            "Nexa, por fa apagame la luz",
            "Nexa, por fa encéndeme la luz.",
        ] {
            for end in [
                " Mejor no.",
                " Cancelá.",
                " Cancela, por favor!",
                ", cancelá",
            ] {
                let text = normalize_utterance(&format!("{request}{end}"));
                assert!(withdrawn_switch(&text), "{text}");
                assert!(!incomplete_light_correction(&text));
            }
            for end in [" Perdón.", " Digo…"] {
                let text = normalize_utterance(&format!("{request}{end}"));
                assert!(!withdrawn_switch(&text));
                assert!(incomplete_light_correction(&text), "{text}");
            }
        }
    }

    #[test]
    fn a_spoken_withdrawal_requires_a_separate_clause_and_a_complete_request() {
        for text in [
            "Nexa, por fa apágame la luzcancelá.",
            "Nexa, por fa «apagá la luz». Mejor no.",
            "¡Nexa! ¡Porfa! «¡Apágame la luz!» Cancelá.",
            "Nexa, por fa, ella dijo apágame la luz. Mejor no.",
            "Nexa, por fa apagame la luz. ¿Mejor no?",
            "Nexa, por fa apagame la luz, cancelá la alarma.",
            "¡Nexa! ¡Porfa! ¡Apágame la luz! Mejor no, prendela.",
            "¡Nexa! ¡Porfa! ¡Apágame la luz! Perdón, la del hall.",
            "Nexa, por fa porfa apagame la luz. Mejor no.",
            "Nexa, por fa apagame la. Cancelá.",
            "¡Nexa! ¡Porfa, prendé la luz. Mejor no.",
            "¡Alexa! ¡Porfa! ¡Apágame la luz! Cancelá.",
            "Nexa, por fa apagó la luz. Cancelá.",
        ] {
            let body = normalize_utterance(text);
            assert!(!withdrawn_switch(&body), "{text}");
            assert!(!incomplete_light_correction(&body), "{text}");
        }
    }

    #[test]
    fn an_explicit_veto_can_follow_one_spoken_repair() {
        for text in [
            "Nexa, apagá la luz, perdón, cancelá.",
            "Nexa, apagá la luz. Perdón, mejor no.",
            "Nexa, apagá el escritorio, perdón, cancelá",
            "Nexa prendé la luz del living perdon cancela",
            "Nexa… por favor, encendé las luces. Digo, mejor no.",
            "¡Nexa! ¡Porfa! ¡Apágame la luz! Perdón. ¡Cancelá!",
            "Nexa, poné la luz al cuarenta por ciento, perdón, cancelá.",
            "¡Nexa, poné la luz al 40%… perdón… mejor no!",
            "Nexa, prendé el escritorio. Digo... cancelá, por favor.",
        ] {
            let text = normalize_utterance(text);
            assert!(withdrawn_switch(&text), "{text}");
            assert!(!incomplete_light_correction(&text), "{text}");
        }
    }

    #[test]
    fn a_repair_never_strips_a_suffix_from_a_word_or_level() {
        // Check the split itself. The remaining request could be invalid
        // for unrelated reasons after accidentally chopping a word.
        for ending in ["código", "índigo", "luzperdon", "40%perdón", "40%¡digo!"] {
            let head = format!("nexa, poné la luz al {ending} ");
            assert!(super::before_repair(&head, false).is_none(), "{head}");
        }
    }

    #[test]
    fn a_repair_can_have_its_own_exclamation_before_the_veto() {
        for text in [
            "Nexa, apagá la luz. ¡Perdón! Cancelá.",
            "Nexa, apagá la luz. ¡Perdón! ¡Cancelá!",
            "Nexa, por fa apagá la luz. ¡Digo!¡Mejor no!",
            "Nexa, poné la luz al 40%, ¡perdon! Cancela.",
            "Nexa, por fa apagá la luz. ¡Perdón, cancelá!",
            "Nexa, ¡poné la luz al 40%! ¡Perdón! ¡Cancelá!",
        ] {
            let text = normalize_utterance(text);
            assert!(withdrawn_switch(&text), "{text}");
            assert!(!incomplete_light_correction(&text), "{text}");
        }
    }

    #[test]
    fn a_second_instruction_requires_a_complete_first_request_and_a_separate_repair() {
        for text in [
            "Nexa, apagá la luz. Digo, prendé la luz.",
            "Nexa, apagá la luz. Digo, la del living.",
            "Nexa… prendé las luces, perdón, la de la cocina.",
            "Nexa, prendé las luces. Perdón, ¿las del living?",
            "Nexa, apagá la luz, digo la de la cocina?",
            "Nexa, apagá la luz. Digo, ¿el living?",
            "Nexa, apagá la luz. Perdón, ¿el del living?",
            "Nexa, apagá el escritorio. Perdón, ¿el hall?",
            "Nexa, prendé la luz. Digo, ¿la cocina?",
            "Nexa, apagá la luz. Digo, ¿en el escritorio?",
            "Nexa, apagá la luz. Perdón, ¿del living?",
            "Nexa, apagá la luz. ¡Perdón, la del living! Por favor.",
            "Nexa, apagá la luz. ¡Perdón, la del living! ¡Prendela!",
            "Nexa, apagá el escritorio. ¡Perdón! Encendé el living.",
            "Nexa, poné la luz al 40%, perdon al 20%.",
            "¡Nexa! ¡Porfa! ¡Apágame la luz! Perdón, la del hall.",
        ] {
            let text = normalize_utterance(text);
            assert!(super::restarted_light_request(&text), "{text}");
            assert!(!withdrawn_switch(&text));
            assert!(!incomplete_light_correction(&text));
        }
        for text in [
            "Nexa, apagá la luz. Digo…",
            "Nexa, apagá la luz. Perdón,",
            "Nexa, apagá la luz. ¿Digo la del living?",
            "Nexa, ¿cómo está la luz? Digo, la del living.",
            "Nexa, apagá la luz. Digo, ¿qué hora es?",
            "Nexa, apagá la luz. Digo, ¿el living está ocupado?",
            "Nexa, apagá la luz. Digo, ¿el libro?",
            "Nexa, apagá la luz. Digo, ¿qué significa «el hall»?",
            "Nexa, apagá la luz. Digo, ¿el living de quién?",
            "Nexa, ¡poné la luz al 40%, ¡perdón! La del living!",
            "Nexa, ¡poné la luz al 40%, ¡perdón! La del living; prendela!",
            "Nexa, «apagá la luz». Digo, prendé la luz.",
            "Nexa, apagá la luz. Digo, «prendé la luz».",
            "Nexa, apagá la luz. Código, por favor.",
            "Nexa, apagá la luzperdón, la otra.",
            "Nexa, apagá la luz. Digonada, la otra.",
            "Nexa, ¡poné la luz al 40%, ¡perdón! La del living. ¡Prendela!",
            "Nexa, apagá la luz. ¡Perdón, la del living. ¡Prendela!",
            "Nexa, apagá la luz. ¡Perdón. La del living!",
            "Nexa, apagá el código. Digo, prendé la luz.",
            "Nexa, te digo, apagá la luz. Digo, prendé la luz.",
            "Nexa, apagá la luz y prendé la del hall.",
            "Nexa, cuando digo apagá la luz, quiero decir la de acá.",
            "Alexa, apagá la luz. Digo, la del living.",
        ] {
            let text = normalize_utterance(text);
            assert!(!super::restarted_light_request(&text), "{text}");
        }
    }

    #[test]
    fn a_closing_mark_after_a_repair_may_finish_exactly_one_exclamation() {
        for text in [
            "Nexa, ¡poné la luz al 40%, perdón! Cancelá.",
            "Nexa, ¡poné la luz al 40%, perdón! ¡Cancelá!",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
        for text in [
            "Nexa, apagá la luz. ¡Perdón!",
            "Nexa, apagá el escritorio, ¡digo!",
            "¡Nexa, apagá el escritorio, ¡digo!",
            "Nexa, ¡poné la luz al 40%, perdón!",
        ] {
            assert!(
                incomplete_light_correction(&normalize_utterance(text)),
                "{text}"
            );
        }
        for text in [
            "Nexa, apagá la luz. ¡Perdón.",
            "Nexa, apagá la luz. Código.",
            "Nexa, poné la luz al 40%perdón.",
            "Nexa, ¡poné la luz al 40%, ¡perdón!",
        ] {
            assert!(
                !incomplete_light_correction(&normalize_utterance(text)),
                "{text}"
            );
        }
    }

    #[test]
    fn one_closing_bang_cannot_close_two_openings() {
        for text in [
            "Nexa, por fa apagá la luz. ¡Perdón, ¡Cancelá!",
            "Nexa, ¡poné la luz al 40%, perdón, ¡cancelá!",
            "Nexa, apagá la luz. ¡Perdón! ¡Cancelá.",
            "Nexa, apagá la luz. ¡Perdón. Cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn punctuation_does_not_make_a_quote_question_or_replacement_a_veto() {
        for text in [
            "Nexa, apagá la luz. ¡Perdón! ¿Cancelá?",
            "Nexa, ¿está la luz prendida? ¡Perdón! Cancelá.",
            "Nexa, «apagá la luz». ¡Perdón! Cancelá.",
            "Nexa, apagá la luz. ¡Perdón! «Cancelá».",
            "Nexa, apagá la luz. ¡Perdón! Encendé la del hall.",
            "Nexa, apagá la luz. ¡Perdón! Cancelá la del living.",
            "Nexa, apagá la luz¡Perdón! Cancelá.",
            "Nexa, apagá la luz. ¡Perdóncancelá!",
            "Nexa, poné la luz al 40%perdón, cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn an_interjection_is_never_permission_to_crop_an_unrelated_request() {
        for text in [
            "Nexa, apagá la luz, perdón, cancelá el timer.",
            "Nexa, apagá la luz, perdón, ¿mejor no?",
            "Nexa, apagá la luz, perdón, no.",
            "Nexa, apagá la luz. Perdón, la del living.",
            "Nexa, apagá la luz. Digo, encendé la del hall.",
            "Nexa, ¿está la luz apagada? Perdón, cancelá.",
            "Nexa, «apagá la luz», perdón, cancelá.",
            "Nexa, dijo apagá la luz. Perdón, mejor no.",
            "Nexa, apagá la luz. Perdón, digo, cancelá.",
            "Nexa, apagá la luz. Después, cancelá.",
            "Nexa, apagá la luz. Perdóncancelá.",
            "Nexa, apagá la luzperdón, cancelá.",
            "Nexa, apagá la luz. Código, cancelá.",
            "Nexa, apagá la luz. ¿Perdón? Cancelá.",
            "Alexa, apagá la luz, perdón, cancelá.",
            "Apagá la luz, perdón, cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn a_dangling_repair_only_vetoes_a_whole_named_request() {
        for text in [
            "Nexa, prende el escritorio. Perdón.",
            "Nexa, prendé el escritorio. Digo...",
            "¿Nexa? Por favor, apagá la luz del escritorio, perdon",
            "Nexa… encendeme las luces, digo…",
            "¡Nexa, apagá la luz, perdón!",
            "Nexa, prendé la luz. Digo,",
        ] {
            let text = normalize_utterance(text);
            assert!(incomplete_light_correction(&text), "{text}");
            assert!(!withdrawn_switch(&text), "{text}");
        }
        for text in [
            "Nexa, ¿cómo está la luz? Perdón.",
            "Nexa, ¿me prendés la luz? Perdón.",
            "Nexa, prendé el escritorio. ¿Perdón?",
            "Nexa, «prendé el escritorio». Perdón.",
            "Nexa, dije apagá la luz, digo...",
            "Nexa, te pido perdón.",
            "Nexa, apagá la luz y encendé la del living. Perdón.",
            "Nexa, apagá la luz. Perdón, cancelá.",
            "Nexa, prendé el escritorio. Digo, la luz.",
            "Nexa, prendé el escritorio. Mejor no.",
            "Nexa, prendé el escritorio.",
            "Nexa, prende el escritoriodigo...",
            "Nexa, prende el escritorio. Código.",
            "Alexa, prendé el escritorio. Perdón.",
        ] {
            assert!(
                !incomplete_light_correction(&normalize_utterance(text)),
                "{text}"
            );
        }
    }

    #[test]
    fn only_a_complete_level_before_a_separate_withdrawal_prevents_generation() {
        for text in [
            "¡Nexa! Poné la luz al 40%, cancelá.",
            "Nexa! Pone el brillo de la luz al cuarenta por ciento mejor no.",
            "¡Nexa! ¡Poneme la luz al 40%! Cancelá.",
            "¿Nexa? ¡Bajame el brillo de la luz al 40%! Mejor no.",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
        for text in [
            "¡Nexa! ¿Está la luz al 40%? Cancelá.",
            "¡Nexa! Poné la luz al 40%. ¿Mejor no?",
            "¡Nexa! ¿Poné la luz al 40%? Mejor no.",
            "¡Nexa! «Poné la luz al 40%». Cancelá.",
            "¡Nexa! Dijo poné la luz al 40%. Cancelá.",
            "¡Nexa! Poné la luz al 40%cancelá.",
            "¡Nexa! ¡Poné la luz al 40%. Cancelá.",
            "¡Nexa! Poné la luz al 0%. Cancelá.",
            "¡Nexa! Poné la luz al 40% y encendé el aire. Mejor no.",
            "¡Nexa! Poné la luz del living al 40%. Cancelá.",
            "¡Nexia! Poné la luz al 40%. Cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn vf159_no_withdrawal_from_a_query_quote_or_undelimited_suffix() {
        for text in [
            "¡Nexa! Poné la luz al 40%... ¿Mejor no?",
            "¡Nexa! ¿Está la luz al 40%?... Cancelá.",
            "¡Nexa! «Poné la luz al 40%»... Cancelá.",
            "¡Nexa! Poné la luz al 40%.... Cancelá.",
            "¡Nexa! ¡Poné la luz al 40%, cancelá.",
            "¡Nexa, bajame el brillo de la luz al 40%... cancelá el timer!",
            "¡Nexa! Poné la luz al 40%... Después, cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn vf159_complete_level_with_a_punctuated_retraction_only_vetoes() {
        for text in [
            "¡Nexa, bajame el brillo de la luz al 40%, cancelá!",
            "¡Nexa! Poné la luz al 40%... Cancelá.",
            "Nexa! Poné la luz al 40%...Mejor no.",
            "¡Nexa, bajame el brillo de la luz al 40%... mejor no!",
            "¡Nexa! ¡Poné la luz al 40%, cancelá!",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn vf159_a_veto_does_not_require_an_action_quality_separator() {
        for text in [
            "¡Nexa, bajame el brillo de la luz al 40%, cancelá.",
            "¡Nexa! Poné la luz al 40%., Cancelá.",
            "¡Nexa! Poné la luz al 40%.; Cancelá.",
            "¡Nexa! Poné la luz al 40%.… Mejor no.",
            "Nexa!Poné la luz al 40%... cancelá.",
            "¡Nexa? Poné la luz al 40%, cancelá.",
        ] {
            let normalized = normalize_utterance(text);
            assert!(withdrawn_switch(&normalized), "{text}");
            assert!(super::super::paused_percentage(&normalized, "living").is_none());
        }
    }

    #[test]
    fn vf159_courtesy_preserves_the_boundary_of_a_withdrawn_level() {
        for text in [
            "¡Nexa! ¡Poné la luz al 40%, cancelá, por favor!",
            "¡Nexa! Poné la luz al 40% por favor, cancelá.",
            "¡Nexa! Poné la luz al 40%, por favor. Cancelá.",
            "¡Nexa! Por favor, poné la luz al 40%. Cancelá.",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
        for text in [
            "¡Nexa! Poné la luz al 40%, por favor. ¿Mejor no?",
            "¡Nexa! «Poné la luz al 40%, por favor». Cancelá.",
            "¡Nexa! ¿Está la luz al 40% por favor? Cancelá.",
            "¡Nexa! Poné la luz al 40% por favor y apagá el aire, cancelá.",
            "¡Nexa! Por favor, ¿está la luz al 40%? Cancelá.",
            "¡Nexa! Por favor, dijo que apagara la luz. Cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn vf161_courtesy_and_bang_can_nest_but_not_hide_incomplete_syntax() {
        for text in [
            "¡Nexa! ¡Poné la luz al 40%., cancelá!",
            "¡Nexa! ¡Poné la luz al 40%., cancelá, por favor!",
            "¡Nexa! ¡Poné la luz al 40%!., cancelá.",
            "¡Nexa! Por favor, ¡poné la luz al 40%!, cancelá.",
            "Nexa… Porfa, ¡poneme al 40% el brillo de la luz, mejor no!",
            "Nexa, ¡por favor, poné la luz al 40%! Cancelá.",
        ] {
            let normalized = normalize_utterance(text);
            assert!(withdrawn_switch(&normalized), "{text}");
            assert!(super::super::paused_percentage(&normalized, "living").is_none());
        }
    }

    #[test]
    fn vf161_incomplete_or_multiply_quoted_levels_are_not_complete_withdrawals() {
        for text in [
            "¡Nexa! Por favor, ¡poné la luz al 40%, cancelá.",
            "¡Nexa! ¡Poné la luz al 40%., cancelá.",
            "¡Nexa! Por favor, ¡poné la luz al 40%., cancelá.",
            "¡Nexa! Por favor, ¡poné la luz al 40%, porfa! Cancelá.",
            "¡Nexa! ¡Poné la luz al 40%, cancelá, por favor.",
            "¡Nexa! Por favor, poné la luz al 40%, por favor. Cancelá.",
            "¡Nexa! Por favor, ¡porfa, poné la luz al 40%! Cancelá.",
            "¡Nexa! ¡¡Poné la luz al 40%!! Cancelá.",
            "¡Nexa! Por favor, «¡poné la luz al 40%!», cancelá.",
            "Nexa, por favor, ¡poné la luz al 40%?, cancelá!",
            "Nexa, poné la luz al 40% y encendé el aire. Cancelá.",
            "Nexa, porfa, ¡poné la luz al 40%!, ¿cancelá?",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn veto_only_complete_settings_and_single_interleaved_courtesies() {
        for text in [
            "Nexa, me podés apagar la luz. Mejor no.",
            "Nexa me podes prender la luz cancelá",
            "Nexa. Me podés encender la luz, cancela.",
            "Nexa, cambiame la luz a amarillo. Cancelá.",
            "Nexa, cambiá el color de la luz a amarillo. Mejor no.",
            "Nexa… porfa, bajame el brillo de la luz al cuarenta por ciento. Cancelá.",
            "Nexa, poneme al 40% el brillo de la luz. Mejor no.",
            "¿Nexa? Apagame, por favor, el escritorio. Cancelá.",
            "Nexa, prendeme porfa el escritorio, cancela",
            "Nexa, poneme amarilla la luz del escritorio, por favor. Cancelá.",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
        for text in [
            "Nexa, me puedo apagar la luz. Mejor no.",
            "Nexa, él me puede prender la luz, cancela.",
            "Nexa, «me podés encender la luz». Mejor no.",
            "Nexa, me podés apagar la luz del living. Cancelá.",
            "Nexa, «cambiame la luz a amarillo». Cancelá.",
            "Nexa, cambiá el color de la luz a amarillo. ¿Mejor no?",
            "Nexa, cambiame la luz a amarillo, dijo él. Cancelá.",
            "Nexa, poneme al 0% el brillo de la luz. Mejor no.",
            "Nexa, bajame el brillo de la luz un 40%. Cancelá.",
            "Nexa, prendeme, porfa el escritorio, cancelá",
            "Nexa, prendeme por favor el escritorio porfa. Cancelá.",
            "Nexa, poneme amarilla la luz del escritorio si querés. Cancelá.",
            "Nexa, poneme amarilla la luz de alguien. Mejor no.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn only_whole_named_switches_with_a_clear_final_withdrawal() {
        for text in [
            "Nexa, apagá la luz, mejor no",
            "Nexa. Apagad la luz. Mejor no.",
            "¡Nexa, apagame el escritorio, por favor. Cancelá!",
            "Nexa prendé las luces mejor no",
            "Nexa, encendé la luz de la cocina… mejor no, por favor.",
            "Nexa, prende la luz del escritorio,cancela",
            "Nexa. Por favor, prendeme la luz. Mejor no.",
            "Nexa, ¿me podés apagar la luz? Mejor no.",
            "Nexa, ¿me prendés la luz del escritorio? Cancelá.",
            "Nexa, ¿me prendés la luz del living? Mejor no.",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn a_pause_cannot_turn_a_withdrawal_into_a_claim_of_success() {
        for name in [
            "Nexa… ",
            "Nexa... ",
            "Nexa? ",
            "¿Nexa? ",
            "Nexa — ",
            "Nexa–",
            "Nexa: ",
            "Nexa - ",
        ] {
            for clause in [
                "apagá la luz. Cancelá.",
                "prendé el escritorio, mejor no.",
                "por favor, encendé las luces. Cancela.",
                "¿me podés apagar la luz? Mejor no.",
                "¿me prendés la luz del living? Cancelá.",
            ] {
                let text = normalize_utterance(&format!("{name}{clause}"));
                assert!(withdrawn_switch(&text), "{text}");
            }
            for clause in [
                "apagá la luz.",
                "¿cómo está la luz? Mejor no.",
                "«prendé la luz». Cancelá.",
                "dijo que apagara la luz. Mejor no.",
                "apagá la luz, ¿mejor no?",
                "apagá la luz. Cancelá la alarma.",
                "apagá la luz. Mejor no, encendela.",
            ] {
                let text = normalize_utterance(&format!("{name}{clause}"));
                assert!(!withdrawn_switch(&text), "{text}");
            }
        }
        for text in [
            "¿Nexa, apagá la luz. Cancelá.",
            "¿Alexa? Apagá la luz. Cancelá.",
            "Nexar… apagá la luz. Cancelá.",
            "Nexa... «apagá la luz. Cancelá.»",
            "Nexa.... apagá la luz. Cancelá.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn the_veto_accepts_a_spelled_out_destination_without_granting_a_cross_room_switch() {
        for (room, place) in [
            ("living", "del living"),
            ("cocina", "en la cocina"),
            ("escritorio", "en el escritorio"),
            ("hall", "del hall"),
            ("cuarto", "del cuarto"),
            ("balcon", "en el balcón"),
            ("bano", "del baño"),
        ] {
            let question = format!("nexa, ¿me prendés la luz {place}?");
            let other = if room == "hall" { "living" } else { "hall" };
            assert!(super::super::local_question(&question, room).is_some());
            assert!(super::super::local_question(&question, other).is_none());
            for withdrawal in ["mejor no.", "cancelá."] {
                assert!(withdrawn_switch(&format!("{question} {withdrawal}")));
            }
        }
    }

    #[test]
    fn no_inference_from_mentions_or_unfinished_corrections() {
        for text in [
            "Nexa, apagá la luz, ¿mejor no?",
            "Nexa, ¿apagá la luz? Mejor no.",
            "Nexa, ¿me podés apagar la luz? ¿Mejor no?",
            "Nexa, ¿me podés decir si está prendida la luz? Mejor no.",
            "Nexa, ¿podés apagar la luz? Mejor no.",
            "Nexa, ¿me prendés la luz del living o del hall? Mejor no.",
            "Nexa, ¿me prendés la luz del living, no? Mejor no.",
            "Nexa, ¿me prendés la luz del living? ¿Mejor no?",
            "Nexa, ¿me prendés la luz de la oficina? Mejor no.",
            "Nexa, ¿me prendés la luzdel living? Mejor no.",
            "Nexa, ¿me prendés la luz de el living? Mejor no.",
            "Nexa, ¿me prendés la luz del living? Mejor no, la otra.",
            "Nexa, ¿me prendés la luz del living? Cancelá la alarma.",
            "Nexa, ¿me prendés la luz de la cocina mañana? Mejor no.",
            "Nexa, ¿me decís si está encendida la luz del living? Mejor no.",
            "Nexa, apagá la luz, no.",
            "Nexa, apagá la luz, mejor no la del hall.",
            "Nexa, apagá la luz, mejor no, prendela.",
            "Nexa, apagá la luz. Cancelá el recordatorio.",
            "Nexa, apagá la luzmejor no",
            "Nexa, apagó la luz. Mejor no.",
            "Nexa, ¿no está prendida la luz?",
            "Nexa, dijo que apagá la luz, mejor no.",
            "Nexa, «apagá la luz», mejor no.",
            "Nexa, leeme la lista mejor no.",
            "Nexa, recordame apagá la luz. Mejor no.",
            "Nexa, pagá la luz, mejor no.",
            "Alexa, apagá la luz, mejor no.",
            "Apagá la luz, mejor no.",
        ] {
            assert!(!withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }
}
