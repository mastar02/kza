//! A bound indirect question ("decir si quedó…") is not a conditional
//! instruction. Recognize the entire address and a single present/resulting
//! state. Never feed a shortened phrase to a command parser.

use super::{RouterEngine, grammar, scoped_device};
use crate::normalize::{fold, without_terminal_courtesy};

/// Keep the existing modal forms separate from the new single-turn question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndirectLightForm {
    Modal,
    MeDecis,
}

pub(super) const HEADS: [&str; 8] = [
    "me podes decir",
    "me podrias decir",
    "podes decirme",
    "podrias decirme",
    "me podes indicar",
    "me podrias indicar",
    "podes indicarme",
    "podrias indicarme",
];

pub(super) fn addressed(text: &str) -> Option<&str> {
    text.strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))
}

// Inspect punctuation before folding. A quote, aside or second sentence
// must not become an ordinary request merely because its tokens agree.
pub(super) fn body(raw: &str) -> Option<(&str, bool)> {
    let body = ["por favor, ", "por favor ", "porfa, ", "porfa "]
        .into_iter()
        .find_map(|head| raw.strip_prefix(head))
        .unwrap_or(raw);
    let question = body.ends_with('?');
    if body.starts_with('¿') && !question {
        return None;
    }
    let body = body.strip_prefix('¿').unwrap_or(body);
    let body = without_terminal_courtesy(body.strip_suffix(['?', '.']).unwrap_or(body));
    body.chars()
        .all(|c| c.is_alphabetic() || c == ' ')
        .then_some((body, question))
}

// Accept either order, with number and gender agreement. Retain the
// explicit room on the subject in both cases.
fn parts(predicate: &str) -> Option<(&str, &str, &str)> {
    let (first, tail) = predicate.split_once(' ')?;
    if matches!(first, "la" | "las") {
        let (head, state) = predicate.rsplit_once(' ')?;
        let (subject, verb) = head.rsplit_once(' ')?;
        Some((subject, verb, state))
    } else {
        let (state, subject) = tail.split_once(' ')?;
        Some((subject, first, state))
    }
}

impl RouterEngine {
    pub(super) fn indirect_light<'a>(
        &self,
        text: &'a str,
    ) -> Option<(&'a str, grammar::HomeStateQuery, IndirectLightForm)> {
        let (request, question) = body(addressed(text)?)?;
        let (head, predicate) = request.split_once(" si ")?;
        let head = fold(head);
        let form = match head.as_str() {
            // Without a final question mark this can be a statement.
            "me decis" if question => IndirectLightForm::MeDecis,
            modal if HEADS.contains(&modal) => IndirectLightForm::Modal,
            _ => return None,
        };
        let plain = fold(predicate);
        let (subject, verb, state) = parts(&plain)?;
        let (device, room) = scoped_device(subject)?;
        if !matches!(
            (device, verb, state),
            (
                "la luz",
                "esta" | "sigue" | "quedo",
                "prendida" | "encendida" | "apagada"
            ) | (
                "las luces",
                "estan" | "siguen" | "quedaron",
                "prendidas" | "encendidas" | "apagadas"
            )
        ) || subject.split_whitespace().next_back()? != room
            || !self
                .indoor_rooms
                .iter()
                .any(|configured| configured == room)
        {
            return None;
        }
        // Require the independent query grammar to agree without a microphone
        // fallback. Return the unmodified predicate for the read-only gate.
        let query = grammar::parse_state_query(predicate, "", false)?;
        matches!(&query, grammar::HomeStateQuery::Light(target) if target == room)
            .then_some((predicate, query, form))
    }
}
