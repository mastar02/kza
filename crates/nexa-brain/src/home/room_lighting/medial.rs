//! Only direct primary speech with a single complete switch request.
//! Never strip these words in the shared grammar or in model proposals.

use super::{Brain, HomeCommand, Route, RoutedTurn, grammar, location, room_switch};
use grammar::{CommandGrammar, Domain, GrammarMatch, Operation, Slots};

/// The verb and the complete object must be on either side of one
/// courtesy. Commas must be paired. Keep the original text for the gate,
/// conflict checks, tail check, review and history.
fn parts(text: &str) -> Option<(&str, &str, Operation)> {
    let body = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))?;
    let core = body.strip_suffix(['.', '!']).unwrap_or(body);
    medial_body(core)
}

fn medial_body(core: &str) -> Option<(&str, &str, Operation)> {
    let (head, rest) = core.split_once(' ')?;
    let (verb, prefixes) = match head.strip_suffix(',') {
        Some(verb) => (verb, ["por favor, ", "porfa, "]),
        None => (head, ["por favor ", "porfa "]),
    };
    let operation = room_switch(verb)?;
    let object = prefixes
        .into_iter()
        .find_map(|prefix| rest.strip_prefix(prefix))?;
    matches!(object, "la luz" | "las luces" | "el escritorio").then_some((verb, object, operation))
}

impl Brain {
    /// A final withdrawal needs only the syntax, never a new route.
    pub(crate) fn names_medial_switch(body: &str) -> bool {
        medial_body(body).is_some()
    }

    /// Match the ordinary unqualified command independently. A room
    /// name must remain a room name, never a local lamp or a scene.
    pub(crate) fn medial_switch(turn: &RoutedTurn, source: &str) -> Option<HomeCommand> {
        if !matches!(turn.route, Route::SlowLlm) {
            return None;
        }
        let (verb, object, operation) = parts(&turn.decision.normalized_text)?;
        let GrammarMatch::Command(cmd) =
            CommandGrammar::default().parse(&format!("{verb} {object}"), Some(source))
        else {
            return None;
        };
        (cmd.domain == Domain::Light
            && cmd.operation == operation
            && cmd.slots == Slots::default()
            && cmd.room_only == (object == "el escritorio")
            && (cmd.room_only || cmd.target.is_empty()))
        .then_some(cmd)
    }

    /// This check is separate from courteous_room_form, which also
    /// participates in corroboration of secondary detections.
    pub(crate) fn medial_room_agrees(&self, turn: &RoutedTurn, room: &str) -> bool {
        let Route::Domotics(cmd) = &turn.route else {
            return false;
        };
        let Some((_, object, op)) = parts(&turn.decision.normalized_text) else {
            return false;
        };
        self.is_room_lighting(cmd)
            && cmd.room.as_deref() == Some(room)
            && location(room) == Some(object)
            && cmd.operation == op
            && cmd.slots == Slots::default()
            && self.resolve_voice_action(cmd, room).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_delimiters_and_a_single_courtesy() {
        for (verb, operation) in [
            ("apagá", Operation::Off),
            ("apagame", Operation::Off),
            ("prendé", Operation::On),
            ("encendeme", Operation::On),
        ] {
            for object in ["la luz", "las luces", "el escritorio"] {
                for bridge in [" porfa ", ", porfa, ", " por favor ", ", por favor, "] {
                    let text = format!("nexa, {verb}{bridge}{object}.");
                    assert_eq!(parts(&text), Some((verb, object, operation)));
                }
            }
        }
    }

    #[test]
    fn no_repair_of_fragments_questions_or_other_recipients() {
        for text in [
            "nexa, apaga, por favor el escritorio",
            "nexa, apagá por favor, la luz",
            "nexa, apaga porfa la luz?",
            "nexa, apagá porfa la luz, no",
            "nexa, apagá porfa la luz del living",
            "nexa, prendé, por favor, el escritorio y el aire",
            "nexa, no prendas porfa la luz",
            "nexa, apagá por favor la luz, por favor",
            "nexa, si podés apagá porfa la luz",
            "nexa, «apagá porfa la luz»",
            "nexa, pagá porfa la luz",
            "nexa, apagar porfa la luz",
            "next up, apaga porfa la luz",
            "nexa apaga porfa la luz, alexa",
            "nexa, apagá porfa alexa, la luz",
            "nexa, prendeme por favor el escritorio o el living",
        ] {
            assert!(parts(text).is_none(), "{text}");
        }
    }
}
