//! A split name is never a global wake alias. Local control and retention
//! require different, disjoint evidence. A local recovery never opens a
//! continuation. Explicit alias review grants no extra follow-up rights.
use nexa_nlu::{
    grammar::{self, CommandGrammar, Domain, GrammarMatch, HomeCommand, Operation},
    normalize::fold,
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::AudioUtterance;

use crate::Brain;

const LOCAL_FLOOR: f32 = 0.60;
const EXPLICIT_FLOOR: f32 = 0.50;

#[derive(PartialEq, Debug)]
enum Target {
    Local,
    Named(&'static str),
}

/// Preserve punctuation and require the whole utterance. In particular,
/// questions, elisions, scene names and multi-action speech fail closed.
fn switch(text: &str) -> Option<(Operation, Target)> {
    let body = text.strip_prefix("next up, ")?;
    let body = body.strip_prefix('¡').unwrap_or(body);
    let folded = fold(body.strip_suffix(['.', '!']).unwrap_or(body));
    let mut tokens = folded.split_whitespace();
    let op = match tokens.next()? {
        "prende" | "encende" | "enciende" => Operation::On,
        "apaga" => Operation::Off,
        _ => return None,
    };
    match (tokens.next()?, tokens.next()?) {
        ("la", "luz") | ("las", "luces") => (),
        _ => return None,
    }
    let room = match tokens.collect::<Vec<_>>().as_slice() {
        [] => Target::Local,
        ["del" | "de", room] | ["de", "la" | "el", room] | ["en", "el" | "la", room] => {
            Target::Named(grammar::canonical_room(room)?)
        }
        _ => return None,
    };
    Some((op, room))
}

impl Brain {
    /// The caller has admitted a direct, trusted wake and the existing
    /// grammar would otherwise ask for the room. Resolve one local switch
    /// through the ordinary grammar, unique default and downstream policy.
    pub(super) fn uncontested_light(
        &self,
        u: &AudioUtterance,
        turn: &RoutedTurn,
    ) -> Option<HomeCommand> {
        if !u.uncontested_wake || !(LOCAL_FLOOR..=1.0).contains(&u.wake_score) {
            return None;
        }
        let text = &turn.decision.normalized_text;
        let (expected, Target::Local) = switch(text)? else {
            return None;
        };
        let body = text.strip_prefix("next up, ")?;
        let GrammarMatch::Command(command) =
            CommandGrammar::default().parse(body, Some(&u.room_id))
        else {
            return None;
        };
        if command.domain != Domain::Light
            || command.operation != expected
            || command.room.as_deref() != Some(&u.room_id)
        {
            return None;
        }
        let action = self.resolve_voice_action(&command, &u.room_id)?;
        self.local_light_switch(&action, &u.room_id)
            .then_some(command)
    }
}

/// Eligibility is checked here. Retention waits for a confirmed receipt
/// for the unique light of the explicitly named room.
pub(super) fn review_candidate(u: &AudioUtterance, turn: &RoutedTurn) -> bool {
    if !(EXPLICIT_FLOOR..=1.0).contains(&u.wake_score) {
        return false;
    }
    let Route::Domotics(command) = &turn.route else {
        return false;
    };
    let Some((op, Target::Named(room))) = switch(&turn.decision.normalized_text) else {
        return false;
    };
    command.domain == Domain::Light
        && command.operation == op
        && command.room.as_deref() == Some(room)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_named_room_and_an_implicit_local_light_are_disjoint() {
        assert_eq!(
            switch("next up, prendé la luz."),
            Some((Operation::On, Target::Local))
        );
        assert_eq!(
            switch("next up, apagá las luces de la cocina."),
            Some((Operation::Off, Target::Named("cocina")))
        );
        for request in [
            "next up, ¿prendé la luz?",
            "next up, apagá la luz?",
            "next up, apagá el escritorio",
            "next up, apagá el aire",
            "next up, prendé la luz; apagá el aire",
            "next up, encendé la luz del living al 50%",
            "next up, prendé la luz del cuarto o del living",
            "next up, no prendas la luz",
            "next up, prendé la luz del patio",
            "next up, aprendé la luz",
            "next up prendé la luz",
            "next up, en diez minutos apagá la luz",
        ] {
            assert_eq!(switch(request), None, "{request}");
        }
    }
}
