//! Only a veto on a pair of already typed local light commands. Never turn a
//! string match into an action, a room shorthand or a follow-up permission.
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
pub(super) fn parse<'a>(input: &'a str, room: &str) -> Option<Switch<'a>> {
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
    let (verb, noun) = polite.unwrap_or(text).split_once(' ')?;
    let operation = match verb {
        "prendeme" | "préndeme" | "encendeme" | "encéndeme" => Operation::On,
        "apagame" | "apágame" => Operation::Off,
        // Bare short imperatives stay on their existing path.
        "prende" | "prendé" | "encende" | "encendé" | "enciende" if polite.is_some() => {
            Operation::On
        }
        "apaga" | "apagá" if polite.is_some() => Operation::Off,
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
        second: &str,
        switch: Switch<'_>,
    ) -> bool {
        let room = u.room_id.as_str();
        if !u.uncontested_wake
            || u.ambiguous_source
            || u.leading_speech_cut
            || !(0.60..=1.0).contains(&u.wake_score)
            || parse(second, room) != Some(switch)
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
