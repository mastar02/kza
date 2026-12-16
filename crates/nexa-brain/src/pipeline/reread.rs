//! Constrained local reread. The only possible positive result is a state
//! query about the same device and room named on both passes.

use std::time::Duration;

use nexa_nlu::{
    grammar::{HomeStateQuery, canonical_room},
    normalize::words,
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::{AudioUtterance, TranscribeResponse};

use crate::Brain;

pub(super) fn missing_room(turn: &RoutedTurn) -> bool {
    if !matches!(turn.route, Route::Rejected)
        || turn.decision.reason.as_deref() != Some("ambiguous_wake")
        || !turn.decision.normalized_text.starts_with("next up, ")
    {
        return false;
    }
    let text = words(&turn.decision.normalized_text);
    matches!(
        text.split_whitespace().collect::<Vec<_>>().as_slice(),
        [
            "next",
            "up",
            "prende" | "encende" | "enciende" | "apaga",
            "la",
            "luz"
        ] | [
            "next",
            "up",
            "prende" | "encende" | "enciende" | "apaga",
            "las",
            "luces"
        ] | ["next", "up", "como", "esta", "la", "luz"]
            | ["next", "up", "como", "esta", "el", "aire"]
    )
}

/// Match a complete nominal phrase in an already normalized transcript.
/// Preserve punctuation: neither an echoed quote nor a question can stand
/// in for a missing verb. A room qualifier is syntax only, never a target.
pub(super) fn bare_light(text: &str) -> bool {
    let Some(body) = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))
    else {
        return false;
    };
    let body = body.strip_suffix('.').unwrap_or(body);
    let Some(tail) = ["la luz", "luz", "las luces", "luces"]
        .iter()
        .find_map(|noun| body.strip_prefix(noun))
    else {
        return false;
    };
    matches!(
        tail,
        "" | " del escritorio" | " del living" | " del hall" | " de la cocina"
    )
}

/// A narrow reason to ask for a new request. Return neither a repaired
/// token nor a direction. Inspect the full normalized surface first so a
/// question, quotation or extra clause cannot disappear during folding.
pub(super) fn uncertain_light_verb(text: &str) -> bool {
    let Some(body) = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))
    else {
        return false;
    };
    let Some((verb, rest)) = body.strip_suffix('.').unwrap_or(body).split_once(' ') else {
        return false;
    };
    let target = rest
        .strip_suffix(", por favor")
        .or_else(|| rest.strip_suffix(" por favor"))
        .unwrap_or(rest);
    // Count letters in NFC. A single acute accent may cost an extra
    // UTF-8 byte. Reject other marks and ñ before folding.
    if !matches!(target, "la luz" | "las luces")
        || !(7..=10).contains(&verb.chars().count())
        || verb.matches(['á', 'é']).count() > 1
        || !verb
            .chars()
            .all(|c| c.is_ascii_lowercase() || matches!(c, 'á' | 'é'))
    {
        return false;
    }
    let verb = nexa_nlu::normalize::fold(verb);
    // Preserve every letter except the final consonant of the stem.
    // A change further inside can be a real verb such as "entendeme".
    [
        ("apa", b'g', "ame"),
        ("apa", b'g', "adme"),
        ("pren", b'd', "eme"),
        ("pren", b'd', "edme"),
        ("encen", b'd', "eme"),
        ("encen", b'd', "edme"),
        ("encien", b'd', "eme"),
    ]
    .into_iter()
    .any(|(prefix, expected, ending)| {
        verb.strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(ending))
            .is_some_and(|middle| {
                matches!(middle.as_bytes(), &[c]
                    if c != expected && !matches!(c, b'a' | b'e' | b'i' | b'o' | b'u'))
            })
    })
}

/// Never turn a near-match into an imperative. A local prompt is safer than
/// sending a low-confidence light fragment to the conversational model.
pub(super) fn unclear_light(turn: &RoutedTurn, stt: &TranscribeResponse) -> bool {
    if !matches!(turn.route, Route::SlowLlm)
        || !stt.avg_logprob.is_finite()
        || stt.avg_logprob >= -0.70
        || stt.text.contains(['¿', '?'])
    {
        return false;
    }
    let text = words(&stt.text);
    match text.split_whitespace().collect::<Vec<_>>().as_slice() {
        ["nexa", lost, "luz"] | ["nexa", lost, "la", "luz"] => !matches!(
            *lost,
            "no" | "sin"
                | "mas"
                | "menos"
                | "que"
                | "como"
                | "hay"
                | "tengo"
                | "falta"
                | "quiero"
                | "necesito"
                | "poca"
                | "mucha"
        ),
        ["nexa", "aprendele" | "prendele" | "apaguele", "a", _] => true,
        // A fused verb and a clipped room name can survive ASR as two
        // unrelated words. This is only a reason to ask for a repeat.
        ["nexa", verb, room] => clipped_room_request(verb, room),
        _ => false,
    }
}

fn clipped_room_request(verb: &str, room: &str) -> bool {
    (verb.starts_with("pre") || verb.starts_with("apre"))
        && (6..=10).contains(&verb.len())
        && verb.contains("del")
        && (6..=11).contains(&room.len())
        && room.ends_with("torio")
}

fn subject(text: &str, strict: bool) -> Option<HomeStateQuery> {
    let normalized = words(text);
    let tokens = normalized.split_whitespace().collect::<Vec<_>>();
    let ["nexa", "como", verb, article, device, rest @ ..] = tokens.as_slice() else {
        return None;
    };
    let target = match rest {
        ["del" | "de", room] | ["de", "la", room] | ["en", "el" | "la", room] => {
            canonical_room(room)?
        }
        _ => return None,
    };
    if !(*verb == "esta" || (!strict && matches!(*verb, "ta" | "esa" | "estar" | "va" | "anda"))) {
        return None;
    }
    match (*article, *device) {
        ("la", "luz") => Some(HomeStateQuery::Light(target.into())),
        ("la", "lus") if !strict => Some(HomeStateQuery::Light(target.into())),
        ("el", "aire") => Some(HomeStateQuery::Climate(target.into())),
        _ => None,
    }
}

impl Brain {
    pub(super) async fn reread_state(
        &self,
        utterance: &AudioUtterance,
        first: &TranscribeResponse,
        routed: &RoutedTurn,
    ) -> Option<HomeStateQuery> {
        if utterance.wake_score < 0.60
            || !matches!(routed.route, Route::SlowLlm)
            || self
                .router
                .home_state_query(routed, &utterance.room_id)
                .is_some_and(|q| q != HomeStateQuery::Clarify)
        {
            return None;
        }
        let target = subject(&first.text, false)?;
        let (input, closed, padding) =
            self.review
                .reread(utterance, &self.config.core.nlu.language, self.now())?;
        let result = tokio::select! {
            biased;
            _=closed.cancelled()=>return Some(HomeStateQuery::Clarify),
            result=tokio::time::timeout(Duration::from_millis(650),self.ml.transcribe(input))=>result,
        };
        // After a second read, disagreement, pause or timeout can only
        // request clarification. Never fall through to a generative route.
        let Ok(Ok(second)) = result else {
            return Some(HomeStateQuery::Clarify);
        };
        let now = self.now();
        let accepted = !closed.is_cancelled()
            && second.text.len() <= 512
            && super::dispatch::recovery_evidence(utterance, &second, now)
            && subject(&second.text, true).as_ref() == Some(&target);
        tracing::info!(room_id=%utterance.room_id,padding_ms=padding,accepted,"local state reread");
        Some(if accepted {
            target
        } else {
            HomeStateQuery::Clarify
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cv1b_requires_one_final_stem_change_and_a_complete_phrase() {
        for verb in [
            "apalame",
            "apaladme",
            "prénteme",
            "prentedme",
            "encénteme",
            "encentedme",
            "enciénteme",
            "apabame",
            "apáname",
            "prénseme",
        ] {
            for name in ["nexa, ", "nexa "] {
                for noun in ["la luz", "las luces"] {
                    for polite in ["", " por favor", ", por favor"] {
                        for end in ["", "."] {
                            let text = format!("{name}{verb} {noun}{polite}{end}");
                            assert!(uncertain_light_verb(&text), "{text}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cv1b_keeps_existing_verbs_other_words_and_invalid_surfaces_out() {
        for verb in [
            "plendéme",
            "preldeme",
            "entendeme",
            "entendedme",
            "entiéndeme",
            "amagame",
            "apagame",
            "apágame",
            "apagáme",
            "apagadme",
            "prendeme",
            "prendéme",
            "prendedme",
            "encendeme",
            "encendedme",
            "enciéndeme",
            "aprendeme",
            "explicame",
            "contame",
            "mostrame",
            "pagame",
            "prestame",
            "apartame",
            "aclarame",
            "anotame",
            "decime",
            "apagale",
            "apagalo",
            "apegame",
            "opagame",
            "apabeme",
            "apagane",
            "apaladles",
            "apa1ame",
            "apa!ame",
            "apa_ame",
            "apañame",
            "apa’ame",
            "apa\u{200b}ame",
        ] {
            assert!(
                !uncertain_light_verb(&format!("nexa, {verb} la luz por favor.")),
                "{verb}"
            );
        }
        for text in [
            "apalame la luz",
            "néxa, apalame la luz",
            "nexa,, apalame la luz",
            "nexa,apalame la luz",
            "nexa! apalame la luz",
            "nexa, ¿apalame la luz?",
            "nexa, apalame la luz?",
            "nexa, apalame la luz por favor!",
            "nexa, «apalame la luz»",
            "nexa, apalame la luz...",
            "nexa, apalame la luz,",
            "nexa, no apalame la luz",
            "nexa, apalame la luz, no",
            "nexa, apalame la luz mejor no",
            "nexa, apalame la luz y apagá el aire",
            "nexa, apalame la luz del hall",
            "nexa, apalame la luz amarilla",
            "nexa, apalame la luz al 40 por ciento",
            "nexa, apalame la luz alexa",
            "nexa, apalame la luz mañana",
            "nexa, apalame la luces",
            "nexa, apalame la luz por favor por favor",
            "nexa, cómo está la luz",
        ] {
            assert!(!uncertain_light_verb(text), "{text}");
        }
    }

    #[test]
    fn cv1b_counts_normalized_letters_and_allows_at_most_one_acute() {
        use nexa_nlu::normalize::normalize_utterance;
        for verb in [
            "Encéntedme",
            "Enciénteme",
            "ENCIÉNTEME",
            "encie\u{301}nteme",
        ] {
            let normalized = normalize_utterance(verb);
            assert_eq!(normalized.chars().count(), 10);
            assert_eq!(normalized.len(), 11);
            assert!(uncertain_light_verb(&format!("nexa, {normalized} la luz")));
        }
        for verb in [
            "apáláme",
            "préntéme",
            "enciéntéme",
            "encentedmee",
            "énciendeme",
        ] {
            assert!(
                !uncertain_light_verb(&format!("nexa, {verb} la luz")),
                "{verb}"
            );
        }
    }

    #[test]
    fn a_bare_light_must_be_the_entire_addressed_phrase() {
        for t in [
            "nexa luz",
            "nexa, la luz.",
            "nexa, las luces del living",
            "nexa, luz del hall",
            "nexa, luces de la cocina",
            "nexa, la luz del escritorio",
        ] {
            assert!(bare_light(t), "{t}");
        }
        for t in [
            "la luz",
            "nesa, la luz",
            "néxa, la luz",
            "nexa, la luz alexa",
            "nexa, siri, la luz",
            "nexa, ¿la luz?",
            "nexa, la luz?",
            "nexa, no la luz",
            "nexa, la luz, no",
            "nexa, «la luz»",
            "dijo nexa, la luz",
            "nexa, la luz del pasillo",
            "nexa, la luz del hall y del living",
            "nexa, la luz al 40 por ciento",
            "nexa, la luz amarilla",
            "nexa, prendé la luz",
            "nexa, la luz está encendida",
            "nexa, qué es la luz",
            "nexa, el escritorio",
        ] {
            assert!(!bare_light(t), "{t}");
        }
    }

    #[test]
    fn clipped_room_needs_both_hints() {
        assert!(clipped_room_request("predeles", "gritorio"));
        assert!(clipped_room_request("aprendele", "critorio"));
        assert!(!clipped_room_request("aprende", "escritorio"));
        assert!(!clipped_room_request("prendele", "cocina"));
        assert!(!clipped_room_request("modelo", "laboratorio"));
        assert!(!clipped_room_request("prendelo", "torio"));
    }

    #[test]
    fn only_an_explicit_matching_status_pair_is_available_after_a_reread() {
        let target = Some(HomeStateQuery::Light("escritorio".into()));
        for s in [
            "Nexa, ¿cómo ta la luz del escritorio?",
            "Nexa, como esta la lus del escritorio",
        ] {
            assert_eq!(subject(s, false), target);
            assert_eq!(subject(s, true), None);
        }
        assert_eq!(
            subject("Nexa, ¿cómo está la luz del escritorio?", true),
            target
        );
        for s in [
            "¿Cómo está la luz del escritorio?",
            "Nexa, cómo está la luz",
            "Nexa apagá la luz del escritorio",
            "Nexa, no apagues la luz del escritorio",
            "Nexa cómo está el aire de la cocina y apagalo",
            "Nexa, ¿cómo está la luz de la cocina?",
            "Nexa, ¿cómo está el aire del escritorio?",
            "Nexa, ¿cómo está la luz del escritorio o del living?",
            "Nexa, ¿cómo está la luz del depósito?",
        ] {
            for strict in [true, false] {
                assert_ne!(subject(s, strict), target);
            }
        }
    }
}
