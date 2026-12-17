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

fn fragment_body(text: &str) -> Option<&str> {
    let address = text.strip_prefix("nexa")?;
    let body = if let Some(after) = address.strip_prefix([',', '.']) {
        after.strip_prefix(' ').unwrap_or(after)
    } else {
        address.strip_prefix(' ')?
    };
    Some(body.strip_suffix('.').unwrap_or(body))
}

// An isolated "a" before a room predicate leaves the request unresolved.
// Never join pieces, remove the preposition or suggest a switch direction.
fn room_fragment(body: &str) -> bool {
    matches!(
        body.strip_prefix("a para ")
            .or_else(|| body.strip_prefix("a apagar ")),
        Some("el escritorio" | "el living" | "el hall" | "la cocina")
    )
}

/// A follow-up may omit the name. Match that surface only for this veto,
/// never to grant a direct clarification or infer a room operation.
pub(super) fn unresolved_room_followup(text: &str) -> bool {
    let body = fragment_body(text).unwrap_or_else(|| text.strip_suffix('.').unwrap_or(text));
    room_fragment(body)
}

/// Keep punctuation inside the request. The whole surface must agree
/// between readings before asking for a complete new request.
pub(super) fn unresolved_light(text: &str) -> Option<&str> {
    let body = fragment_body(text)?;
    if room_fragment(body) {
        return Some(body);
    }
    // "Pagá" may be about a bill. Neither that nor a split word or
    // adjective is evidence of a switch. Never join them into a verb.
    let noun = [
        "pagá ",
        "paga ",
        "a pagá ",
        "a paga ",
        "apagada ",
        "apagadas ",
        "apagado ",
        "encendida ",
        "encendidas ",
        "encendido ",
    ]
    .into_iter()
    .find_map(|modifier| body.strip_prefix(modifier))
    .unwrap_or(body);
    let tail = ["la luz", "luz", "las luces", "luces"]
        .iter()
        .find_map(|subject| noun.strip_prefix(subject))?;
    matches!(
        tail,
        "" | " del escritorio" | " del living" | " del hall" | " de la cocina"
    )
    .then_some(body)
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
    fn a_bare_light_must_be_the_entire_addressed_phrase() {
        for t in [
            "nexa luz",
            "nexa, la luz.",
            "nexa, las luces del living",
            "nexa, luz del hall",
            "nexa, luces de la cocina",
            "nexa, la luz del escritorio",
            "nexa. la luz.",
            "nexa.la luz",
            "nexa,luz del hall",
            "nexa, pagá la luz.",
            "nexa, paga la luz",
            "nexa, a paga la luz del escritorio",
            "nexa, apagada la luz",
            "nexa, encendidas las luces del living",
        ] {
            assert!(unresolved_light(t).is_some(), "{t}");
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
            "nexa... la luz",
            "nexala luz",
            "nexa. ¿la luz?",
            "nexa, no pagues la luz",
            "nexa, cómo se paga la luz",
            "nexa, a paga la luz, mejor no",
            "nexa, paga la luz con tarjeta",
            "nexa, ¿está apagada la luz?",
            "nexa, la luz del pago",
            "nexa, apagá la luz",
        ] {
            assert_eq!(unresolved_light(t), None, "{t}");
        }
    }

    #[test]
    fn room_fragments_require_the_entire_surface_and_preserve_each_modifier() {
        for target in ["el escritorio", "el living", "el hall", "la cocina"] {
            for lead in ["a para", "a apagar"] {
                let body = format!("{lead} {target}");
                for bare in [&body, &format!("{body}.")] {
                    assert!(unresolved_room_followup(bare));
                    assert_eq!(unresolved_light(bare), None);
                }
                for address in ["nexa ", "nexa, ", "nexa.", "nexa,"] {
                    let text = format!("{address}{body}.");
                    assert!(unresolved_room_followup(&text));
                    assert_eq!(unresolved_light(&text), Some(body.as_str()));
                }
            }
        }
        for text in [
            "a apagar el escritorio..",
            "a pagar el escritorio",
            "¿a apagar el escritorio?",
            "«a para el escritorio»",
            "no voy a apagar el escritorio",
            "a apagar el escritorio, mejor no",
            "a apagar el escritorio y prender la luz",
            "nexo, a apagar el escritorio",
            "nexa, a parar el escritorio",
            "nexa, a pagar el escritorio",
            "nexa, a pagá el escritorio",
            "nexa, ¿cómo se paga el escritorio?",
            "nexa, a para el escritorio que tengo en casa",
            "nexa, a para la oficina",
            "nexa, a apagar la luz del escritorio",
            "nexa, a apagar el escritorio, no",
            "nexa, no voy a apagar el escritorio",
            "nexa, a apagar el escritorio y prendé la luz",
            "nexa, a apagar el escritorio. prendé la luz",
            "nexa, ¿a apagar el escritorio?",
            "nexa, «a para el escritorio»",
            "nexa, a, apagar el escritorio",
            "nexa, apagá el escritorio",
        ] {
            assert!(!unresolved_room_followup(text), "{text}");
            assert_eq!(unresolved_light(text), None, "{text}");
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
