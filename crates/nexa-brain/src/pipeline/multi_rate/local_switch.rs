//! Admit an already typed local light command only when a second route
//! independently agrees. A string match alone cannot grant permission.
use crate::Brain;
use nexa_nlu::{
    grammar::{Domain, Operation, Slots},
    router_engine::{Route, RouteContext, RoutedTurn},
};
use nexa_proto::v1::{AudioUtterance, PathType};

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Switch<'a> {
    operation: Operation,
    target: &'a str,
}

// The caller checked the exact address and word agreement. Check punctuation
// and inflection here, before token folding could erase a quote or a question.
pub(super) fn phrasing(input: &str) -> (&str, bool) {
    let text = input.strip_prefix('¡').unwrap_or(input);
    let text = text.strip_suffix(['.', '!']).unwrap_or(text);
    let polite = ["por favor, ", "por favor ", "porfa, ", "porfa "]
        .into_iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .or_else(|| {
            [", por favor", " por favor", ", porfa", " porfa"]
                .into_iter()
                .find_map(|suffix| text.strip_suffix(suffix))
        });
    (polite.unwrap_or(text), polite.is_some())
}

// Only a second-person modal can introduce a question here. Match the
// entire local request before stripping courtesy or accepting a room suffix.
// Both readings must still route independently to this exact switch.
fn modal_request(input: &str) -> Option<Operation> {
    let text = match input.strip_prefix('¿') {
        Some(question) => question.strip_suffix('?')?,
        None => input.strip_suffix(['.', '?']).unwrap_or(input),
    };
    let ("podés" | "podes" | "puedes" | "podrías" | "podrias", request) = text.split_once(' ')?
    else {
        return None;
    };
    let (verb, "la luz" | "las luces") = request.split_once(' ')? else {
        return None;
    };
    match verb {
        "apagar" => Some(Operation::Off),
        "prender" | "encender" => Some(Operation::On),
        _ => None,
    }
}

pub(super) fn parse<'a>(input: &'a str, room: &str) -> Option<Switch<'a>> {
    if let Some(operation) = modal_request(input) {
        return Some(Switch {
            operation,
            target: "",
        });
    }
    imperative(input, room)
}

pub(super) fn imperative<'a>(input: &'a str, room: &str) -> Option<Switch<'a>> {
    let (text, polite) = phrasing(input);
    let (verb, noun) = text.split_once(' ')?;
    let operation = match verb {
        "prendeme" | "préndeme" | "encendeme" | "encéndeme" => Operation::On,
        "apagame" | "apágame" => Operation::Off,
        // Bare short imperatives stay on their existing path.
        "prende" | "prendé" | "encende" | "encendé" | "enciende" if polite => Operation::On,
        "apaga" | "apagá" if polite => Operation::Off,
        _ => return None,
    };
    let tail = noun
        .strip_prefix("la luz")
        .or_else(|| noun.strip_prefix("las luces"))?;
    let target = if tail.is_empty() {
        ""
    } else {
        let target = tail.strip_prefix(' ')?;
        if !matches!(
            (room, target.strip_suffix(room)?),
            ("escritorio" | "living" | "hall", "del ") | ("cocina", "de la ")
        ) {
            return None;
        }
        target
    };
    Some(Switch { operation, target })
}

impl Switch<'_> {
    fn agrees(self, turn: &RoutedTurn, room: &str) -> bool {
        turn.acceptance.accept
            && !turn.acceptance.refusal_only
            && !turn.acceptance.ring_stop
            && !turn.requires_veto
            && turn.decision.path == PathType::FastDomotics
            && matches!(&turn.route, Route::Domotics(command)
                if command.domain == Domain::Light
                    && command.operation == self.operation
                    && command.room.as_deref() == Some(room)
                    && !command.room_only
                    && command.target == self.target
                    && command.slots == Slots::default())
    }
}

impl Brain {
    pub(super) fn paired_local_switch(
        &self,
        u: &AudioUtterance,
        primary: &RoutedTurn,
        second: Option<Switch<'_>>,
        switch: Switch<'_>,
    ) -> bool {
        let room = u.room_id.as_str();
        if !u.uncontested_wake
            || u.ambiguous_source
            || u.leading_speech_cut
            || !(0.60..=1.0).contains(&u.wake_score)
            || second != Some(switch)
            || !switch.agrees(primary, room)
        {
            return false;
        }
        // The verifier supplies no STT scores. Never borrow the primary's.
        let other = self.router.route(
            &u.parakeet_shadow_text,
            RouteContext {
                acoustic_wake: true,
                source_room: Some(room),
                wake_score: u.wake_score,
                rms: u.rms,
                ..RouteContext::default()
            },
        );
        let Route::Domotics(command) = &primary.route else {
            return false;
        };
        switch.agrees(&other, room)
            && self
                .resolve_voice_action(command, room)
                .is_some_and(|action| {
                    self.local_light_switch(&action, room) && self.allow_home(&action).is_ok()
                })
    }
}
