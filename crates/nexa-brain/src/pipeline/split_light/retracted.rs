//! A veto on generative replies only. The prefix is never routed, resolved
//! against a room or compared with an earlier switch that might be in flight.

use super::{direct_switch, fold, without_terminal_courtesy};

/// Inspect the complete punctuation-preserving normalized primary. In
/// particular a question, quote or a bare trailing "no" is not a withdrawal.
pub(in crate::pipeline) fn withdrawn_switch(text: &str) -> bool {
    let text = text.strip_prefix('¡').unwrap_or(text);
    let Some(body) = text
        .strip_prefix("nexa")
        .and_then(|s| s.strip_prefix([' ', ',', '.', '!']))
    else {
        return false;
    };
    let body = without_terminal_courtesy(body.trim_start());
    let body = body.strip_suffix(['.', '!']).unwrap_or(body);
    let Some(head) = body
        .strip_suffix("mejor no")
        .or_else(|| body.strip_suffix("cancelá"))
        .or_else(|| body.strip_suffix("cancela"))
    else {
        return false;
    };
    // Require a real boundary. Keep any punctuation inside the instruction.
    let trimmed = head.trim_end();
    let request = match trimmed.strip_suffix([',', '.', '!', ';', '…']) {
        Some(request) => request.trim_end(),
        None if head.len() != trimmed.len() => trimmed,
        None => return false,
    };
    let Some((verb, target)) = without_terminal_courtesy(request).split_once(' ') else {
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
    use super::withdrawn_switch;
    use nexa_nlu::normalize::normalize_utterance;

    #[test]
    fn only_whole_named_switches_with_a_clear_final_withdrawal() {
        for text in [
            "Nexa, apagá la luz, mejor no",
            "Nexa. Apagad la luz. Mejor no.",
            "¡Nexa, apagame el escritorio, por favor. Cancelá!",
            "Nexa prendé las luces mejor no",
            "Nexa, encendé la luz de la cocina… mejor no, por favor.",
            "Nexa, prende la luz del escritorio,cancela",
        ] {
            assert!(withdrawn_switch(&normalize_utterance(text)), "{text}");
        }
    }

    #[test]
    fn no_inference_from_mentions_or_unfinished_corrections() {
        for text in [
            "Nexa, apagá la luz, ¿mejor no?",
            "Nexa, ¿apagá la luz? Mejor no.",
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
