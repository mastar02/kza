//! Two narrow light routes without new global wake aliases. A split name
//! ("Next up,") gives disjoint permissions for local control and retention.
//! Its local fallback never opens a continuation, and an explicit alias review
//! grants no extra follow-up rights. A punctuated exact name is an ordinary
//! direct request only after verification.
use nexa_nlu::{
    grammar::{self, CommandGrammar, Domain, GrammarMatch, HomeCommand, Operation},
    normalize::{fold, without_terminal_courtesy},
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

/// No generic wake alias, inferred noun, implied switch, reported speech or
/// second instruction can acquire the new RGB permission. Parse the complete
/// request independently of punctuation immediately after the exact name.
fn color_request(turn: &RoutedTurn, source: Option<&str>) -> Option<HomeCommand> {
    let text = &turn.decision.normalized_text;
    let body = ["nexa ", "nexa, ", "nexa! ", "¡nexa! ", "nexa. "]
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))?;
    let body = without_terminal_courtesy(body);
    let body = body.strip_prefix('¡').unwrap_or(body);
    let body = body.strip_suffix(['.', '!']).unwrap_or(body);
    let folded = fold(body);
    if !folded
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '%'))
    {
        return None;
    }
    let (verb, rest) = folded.split_once(' ')?;
    let noun_first = [
        "la luz ",
        "las luces ",
        "luz ",
        "luces ",
        "la lampara ",
        "las lamparas ",
    ]
    .iter()
    .any(|noun| rest.starts_with(noun));
    if !matches!(
        verb,
        "pone"
            | "poneme"
            | "pon"
            | "ponme"
            | "prende"
            | "encende"
            | "enciende"
            | "cambia"
            | "cambiame"
    ) || !(noun_first || grammar::has_preposed_light_color(&folded))
    {
        return None;
    }
    let cmd = rgb_command(body, source)?;
    match &turn.route {
        Route::Domotics(parsed) if parsed == &cmd => Some(cmd),
        Route::SlowLlm if text.starts_with("¡nexa! ") || text.starts_with("nexa! ") => Some(cmd),
        _ => None,
    }
}

fn rgb_command(body: &str, source: Option<&str>) -> Option<HomeCommand> {
    let GrammarMatch::Command(cmd) = CommandGrammar::default().parse(body, source) else {
        return None;
    };
    if cmd.domain != Domain::Light
        || cmd.room_only
        || !matches!(cmd.operation, Operation::On | Operation::SetLight)
        || cmd.slots.color_temp_kelvin.is_some()
        || cmd.slots.rgb_color? == [0; 3]
    {
        return None;
    }
    Some(cmd)
}

// Only a complete primary command can fill this gap in the ordinary
// grammar. The local suffix cannot replace a named target or a veto.
fn here_color(u: &AudioUtterance, turn: &RoutedTurn) -> Option<HomeCommand> {
    if u.kind() != nexa_proto::v1::UtteranceKind::Command
        || !matches!(turn.route, Route::SlowLlm)
        || u.continues_segment
        || u.leading_speech_cut
        || !u.parakeet_shadow_text.is_empty()
    {
        return None;
    }
    let text = &turn.decision.normalized_text;
    let body = ["nexa, ", "nexa ", "nexa. "]
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))?;
    let folded = fold(body.strip_suffix(['.', '!']).unwrap_or(body));
    let core = folded
        .strip_suffix(" de aca")
        .or_else(|| folded.strip_suffix(" de aqui"))?;
    if !grammar::has_preposed_light_color(core) {
        return None;
    }
    let cmd = rgb_command(core, Some(&u.room_id))?;
    (cmd.target.is_empty()
        && cmd.operation == Operation::SetLight
        && cmd.slots.brightness_pct.is_none())
    .then_some(cmd)
}

/// The original syntax and signal checks can justify a local question.
/// Neither the question nor a contradictory solo-winner bit grants RGB.
pub(super) fn unscoped_color(u: &AudioUtterance, turn: &RoutedTurn) -> bool {
    (LOCAL_FLOOR..=1.0).contains(&u.wake_score)
        && color_request(turn, None).is_some_and(|c| c.target.is_empty() && c.room.is_none())
}

pub(super) fn direct_color(u: &AudioUtterance, turn: &RoutedTurn) -> Option<HomeCommand> {
    let tied = u.kind() == nexa_proto::v1::UtteranceKind::Command && u.ambiguous_source;
    let cmd = color_request(turn, (!tied).then_some(u.room_id.as_str()))
        .or_else(|| here_color(u, turn))?;
    let room = cmd.room.as_deref()?;
    let precise = if cmd.target.is_empty() {
        room == u.room_id
            && !u.ambiguous_source
            && u.uncontested_wake
            && (LOCAL_FLOOR..=1.0).contains(&u.wake_score)
    } else {
        let target = ["de la ", "de el ", "en el ", "en la ", "del ", "de ", "en "]
            .iter()
            .find_map(|prefix| cmd.target.strip_prefix(prefix))
            .unwrap_or(&cmd.target);
        grammar::canonical_room(target) == Some(room)
            && (EXPLICIT_FLOOR..=1.0).contains(&u.wake_score)
    };
    precise.then_some(cmd)
}

pub(super) fn has_color_action(route: &Route) -> bool {
    match route {
        Route::Domotics(command) => command.slots.rgb_color.is_some(),
        Route::Compound(intent) => intent.parts.iter().any(|part| {
            part.command
                .as_ref()
                .is_some_and(|cmd| cmd.slots.rgb_color.is_some())
        }),
        _ => false,
    }
}

/// Resolve a complete, literal local request. Only "de acá" and "de aquí"
/// can account for an unknown room. Never strip an arbitrary preposition,
/// sentence, second courtesy or condition to find a plausible operation.
fn local_request(body: &str, unknown_room: bool) -> Option<(&str, Operation)> {
    let favor = ["haceme el favor de ", "hace el favor de "]
        .into_iter()
        .find_map(|prefix| body.strip_prefix(prefix));
    let lead = ["porfa, ", "por favor, ", "porfa ", "por favor "]
        .into_iter()
        .find_map(|prefix| body.strip_prefix(prefix));
    let end = [
        ". por favor",
        ". porfa",
        ", te lo pido por favor",
        " te lo pido por favor",
        ", por favor y gracias",
        " por favor y gracias",
        ", dale",
    ]
    .into_iter()
    .find_map(|suffix| body.strip_suffix(suffix));
    // Short inline courtesies are already handled by the ordinary grammar.
    // Here they are only relevant if the room is identified by "here".
    let request = favor
        .or(lead)
        .or(end)
        .unwrap_or_else(|| without_terminal_courtesy(body));
    let here = request
        .strip_suffix(" de aca")
        .or_else(|| request.strip_suffix(" de aqui"));
    if here.is_none() && (unknown_room || (favor.is_none() && end.is_none())) {
        return None;
    }
    let core = here.unwrap_or(request);
    let (verb, noun) = core.split_once(' ')?;
    if !matches!(noun, "la luz" | "las luces") {
        return None;
    }
    let operation = match (favor.is_some(), verb) {
        (false, imperative) => direct_switch(imperative)?,
        (true, "apagar") => Operation::Off,
        (true, "prender" | "encender") => Operation::On,
        _ => return None,
    };
    Some((core, operation))
}

fn direct_switch(verb: &str) -> Option<Operation> {
    match verb {
        "apaga" | "apagame" => Some(Operation::Off),
        "prende" | "prendeme" | "encende" | "encendeme" | "enciende" => Some(Operation::On),
        _ => None,
    }
}

/// Do not let an unparsed location become an implicit "here". Keep the full
/// target for the grammar and require it to identify this very microphone.
fn named_closing<'a>(body: &'a str, room: &str) -> Option<(&'a str, Operation)> {
    let (core, closing) = body.split_once(", ")?;
    if !matches!(closing, "gracias" | "haceme el favor" | "haceme ese favor") {
        return None;
    }
    let (verb, light) = core.split_once(' ')?;
    let operation = direct_switch(verb)?;
    let target = light
        .strip_prefix("la luz ")
        .or_else(|| light.strip_prefix("las luces "))?;
    let place = ["del ", "de la ", "en el ", "en la "]
        .into_iter()
        .find_map(|p| target.strip_prefix(p))?;
    (place == room && grammar::canonical_room(place) == Some(room)).then_some((core, operation))
}

/// A single local reference, with at most one closing after an imperative.
/// In "ahora, gracias" the only target is the preceding bare "la luz".
fn local_scope(scope: &str, imperative: bool) -> bool {
    let place = if !imperative {
        scope
    } else if let Some(before) = scope.strip_suffix(", gracias") {
        if before == "ahora" {
            return true;
        }
        before
    } else if let Some(before) = scope
        .strip_suffix(" porfa")
        .or_else(|| scope.strip_suffix(" por favor"))
    {
        before.strip_suffix(',').unwrap_or(before)
    } else {
        scope
    };
    if place == "de donde estoy" {
        return true;
    }
    let here = place.strip_prefix("de ").unwrap_or(place);
    matches!(
        here.strip_suffix(" adentro").unwrap_or(here),
        "acá" | "aca" | "aquí" | "aqui"
    )
}

/// Recognize the complete singular request before normalizing its verb.
/// Interrogative forms require a first-person beneficiary. Preserve
/// punctuation and never search inside a second clause.
fn local_verb(body: &str, unknown_room: bool) -> Option<(&str, Operation)> {
    let (request, question) = if let Some(query) = body.strip_prefix('¿') {
        (query.strip_suffix('?')?, true)
    } else {
        (body.strip_suffix(['.', '!']).unwrap_or(body), false)
    };
    let (head, scope) = request.split_once(" la luz ")?;
    let (frame, word) = head.rsplit_once(' ').unwrap_or(("", head));
    // The ordinary parser recognizes the imperative and fails on its
    // qualifier. A request with a conjugated lead must be unclaimed.
    if frame.is_empty() != unknown_room || !local_scope(scope, frame.is_empty()) {
        return None;
    }
    let verb = match frame {
        "" if !question => word.strip_suffix("me").unwrap_or(word),
        "me" => word.strip_suffix('s')?,
        "me podés" | "me podes" if word.is_ascii() => word.strip_suffix('r')?,
        "podés" | "podes" if word.is_ascii() => word.strip_suffix("rme")?,
        "te pido que" if !question => match word {
            "apagues" | "apagués" => "apaga",
            "prendas" | "prendás" => "prende",
            "enciendas" | "encendás" | "encendas" => "encende",
            _ => return None,
        },
        _ => return None,
    };
    let operation = match verb {
        "apaga" | "apagá" => Operation::Off,
        "prende" | "prendé" | "encende" | "encendé" => Operation::On,
        _ => return None,
    };
    Some((verb, operation))
}

impl Brain {
    /// A single switch in the uniquely identified room, independently
    /// resolved by both the surface check and the ordinary device grammar.
    pub(super) fn courteous_light(
        &self,
        u: &AudioUtterance,
        turn: &RoutedTurn,
    ) -> Option<HomeCommand> {
        let unknown_room = matches!(turn.route, Route::Rejected)
            && turn.decision.reason.as_deref() == Some(grammar::GrammarBlock::UnknownRoom.code());
        if (!matches!(turn.route, Route::SlowLlm) && !unknown_room)
            || !u.uncontested_wake
            || !(LOCAL_FLOOR..=1.0).contains(&u.wake_score)
            || u.continues_segment
            || u.leading_speech_cut
            || !u.parakeet_shadow_text.is_empty()
        {
            return None;
        }
        let text = &turn.decision.normalized_text;
        let body = ["nexa, ", "nexa ", "nexa. "]
            .iter()
            .find_map(|prefix| text.strip_prefix(prefix))?;
        let normalized = fold(body.strip_suffix(['.', '!']).unwrap_or(body));
        let canonical;
        let room = u.room_id.as_str();
        let (instruction, operation) =
            if let Some(existing) = local_request(&normalized, unknown_room) {
                existing
            } else if u.kind() == nexa_proto::v1::UtteranceKind::Command
                && u.follow_up_of.is_empty()
                && !u.ambiguous_source
                && let Some(explicit) = named_closing(&normalized, room)
            {
                explicit
            } else {
                let (verb, op) = local_verb(body, unknown_room)?;
                canonical = format!("{verb} la luz");
                (canonical.as_str(), op)
            };
        let GrammarMatch::Command(command) =
            CommandGrammar::default().parse(instruction, Some(room))
        else {
            return None;
        };
        if command.room_only
            || command.domain != Domain::Light
            || command.operation != operation
            || command.room.as_deref() != Some(room)
        {
            return None;
        }
        let action = self.resolve_voice_action(&command, room)?;
        self.local_light_switch(&action, room).then_some(command)
    }

    /// An exclamation after the exact name can hide an otherwise complete
    /// switch from the ordinary grammar. Preserve the original transcript.
    /// Never widen wake stripping for other intents or aliases.
    pub(super) fn exclaimed_light(
        &self,
        u: &AudioUtterance,
        turn: &RoutedTurn,
    ) -> Option<HomeCommand> {
        if !matches!(turn.route, Route::SlowLlm)
            || !u.uncontested_wake
            || !u.parakeet_shadow_text.trim().is_empty()
            || !(EXPLICIT_FLOOR..=1.0).contains(&u.wake_score)
        {
            return None;
        }
        let text = &turn.decision.normalized_text;
        let body = text
            .strip_prefix("¡nexa!")
            .or_else(|| text.strip_prefix("nexa!"))?;
        let body = body.strip_prefix(' ').unwrap_or(body);
        let room = u.room_id.as_str();
        let expected = super::followup::short_switch(body, room)?;
        let GrammarMatch::Command(command) = CommandGrammar::default().parse(body, Some(room))
        else {
            return None;
        };
        if command.domain != Domain::Light
            || command.operation != expected
            || command.room.as_deref() != Some(room)
        {
            return None;
        }
        if command.room_only {
            return self.is_room_lighting(&command).then_some(command);
        }
        if u.wake_score < LOCAL_FLOOR {
            return None;
        }
        let action = self.resolve_voice_action(&command, room)?;
        self.local_light_switch(&action, room).then_some(command)
    }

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
    fn named_closing_keeps_the_complete_target_and_an_unambiguous_switch() {
        for (room, where_) in [
            ("escritorio", "del escritorio"),
            ("cocina", "de la cocina"),
            ("living", "en el living"),
            ("hall", "del hall"),
        ] {
            for (verb, op) in [("apagame", Operation::Off), ("prende", Operation::On)] {
                let core = format!("{verb} la luz {where_}");
                let text = format!("{core}, haceme ese favor");
                assert_eq!(named_closing(&text, room), Some((core.as_str(), op)));
                for bad in [
                    format!("{text} luego"),
                    format!("{core} o la del hall, gracias"),
                    format!("{text}, gracias"),
                    format!("no {text}"),
                    format!("¿{text}?"),
                ] {
                    assert!(named_closing(&bad, room).is_none());
                }
                assert!(named_closing(&text, "other").is_none());
            }
        }
        assert!(named_closing("apagar la luz del hall, gracias", "hall").is_none());
        assert!(
            named_closing(
                "apaga la luz del cuarto de al lado, gracias",
                "cuarto de al lado"
            )
            .is_none()
        );
    }

    #[test]
    fn local_forms_keep_their_verb_and_require_the_full_scope_and_route() {
        for (frame, imperative, operation) in [
            ("me prendés", false, Operation::On),
            ("me podés apagar", false, Operation::Off),
            ("podes encenderme", false, Operation::On),
            ("te pido que prendas", false, Operation::On),
            ("te pido que apagués", false, Operation::Off),
            ("apagame", true, Operation::Off),
            ("encendé", true, Operation::On),
        ] {
            for scope in ["acá", "aquí", "de aca adentro", "de donde estoy"] {
                let body = format!("{frame} la luz {scope}");
                let (verb, parsed) = local_verb(&body, imperative).expect("valid local frame");
                assert_eq!(parsed, operation, "{body}");
                let GrammarMatch::Command(cmd) =
                    CommandGrammar::default().parse(&format!("{verb} la luz"), Some("cocina"))
                else {
                    panic!("unparsed {body}");
                };
                assert_eq!(cmd.operation, operation);
                assert_eq!(cmd.domain, Domain::Light);
                assert_eq!(cmd.room.as_deref(), Some("cocina"));
                assert_eq!(local_verb(&body, !imperative), None);
                for surface in [
                    format!("no {body}"),
                    format!("«{body}»"),
                    format!("{body}, no"),
                    format!("{body} y el aire"),
                    format!("{body} de noche"),
                    format!("{body}. porfa. porfa."),
                    body.replace("la luz", "esta luz"),
                    body.replace("la luz", "las luces"),
                ] {
                    assert_eq!(local_verb(&surface, imperative), None, "{surface}");
                }
            }
        }
    }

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
