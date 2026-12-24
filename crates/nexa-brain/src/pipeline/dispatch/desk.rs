//! A polite question can name the entire desk. Keep this separate from
//! individual lamps, model proposals, continuations and the shared grammar.
use super::{AudioUtterance, Brain, Route, RoutedTurn};
use nexa_nlu::grammar::{CommandGrammar, Domain, GrammarMatch, Operation, Slots};
use nexa_proto::v1::PathType;

const ROOM: &str = "escritorio";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DeskQuestion {
    Unrelated,
    Denied,
    Verified,
}

// Keep the remainder untouched. A retraction after a complete request
// can prevent an action, but cannot enter chat as its replacement.
fn request(text: &str) -> Option<(Operation, &str)> {
    let body = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))
        .or_else(|| text.strip_prefix("nexa. "))?;
    let (verb, rest) = body
        .strip_prefix('¿')
        .unwrap_or(body)
        .split_once(" el escritorio")?;
    let operation = match verb {
        "me prendés" | "me prendes" | "me podés prender" | "me podes prender"
        | "me podés encender" | "me podes encender" => Operation::On,
        "me apagás" | "me apagas" | "me podés apagar" | "me podes apagar" => Operation::Off,
        _ => return None,
    };
    Some((operation, rest))
}

impl Brain {
    pub(super) fn route_desk_question(
        &self,
        u: &AudioUtterance,
        turn: &mut RoutedTurn,
        direct: bool,
    ) -> DeskQuestion {
        if !matches!(turn.route, Route::SlowLlm) {
            return DeskQuestion::Unrelated;
        }
        let Some((operation, rest)) = request(&turn.decision.normalized_text) else {
            return DeskQuestion::Unrelated;
        };
        if !direct
            || u.room_id != ROOM
            || !super::super::multi_rate::bounded_onset(u)
            || !matches!(
                rest,
                "?" | ", por favor?" | " por favor?" | ", porfa?" | " porfa?"
            )
        {
            return DeskQuestion::Denied;
        }
        let core = match operation {
            Operation::On => "prendé el escritorio",
            Operation::Off => "apagá el escritorio",
            _ => return DeskQuestion::Denied,
        };
        let GrammarMatch::Command(command) = CommandGrammar::default().parse(core, Some(ROOM))
        else {
            return DeskQuestion::Denied;
        };
        // The ordinary switch guard checks a single primary, the exact
        // source, both grants and the configured group. Never fall back to
        // a default lamp when the virtual room plan is missing.
        if !command.room_only
            || command.room.as_deref() != Some(ROOM)
            || command.domain != Domain::Light
            || command.operation != operation
            || command.slots != Slots::default()
            || !self.medial_switch_allowed(u, &command)
        {
            return DeskQuestion::Denied;
        }
        turn.earcon_eligible = false;
        turn.route = Route::Domotics(command);
        turn.decision.path = PathType::FastDomotics;
        turn.decision.reason = Some("direct_desk_question".into());
        DeskQuestion::Verified
    }
}
