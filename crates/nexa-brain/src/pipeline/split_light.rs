//! Two narrow light routes without new global wake aliases. A split name
//! ("Next up,") gives disjoint permissions for local control and retention.
//! Its local fallback never opens a continuation, and an explicit alias review
//! grants no extra follow-up rights. A punctuated exact name is an ordinary
//! direct request only after verification.
mod retracted;
pub(super) use retracted::{
    incomplete_light_correction, restarted_light_request, withdrawn_switch,
};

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

/// Exact boundaries missing from the primary grammar. A closed call can
/// hide an ordinary level. Other pauses are relevant only to the
/// direct-only percentage forms. Never rebuild a wake or discard a tail.
fn paused_percentage_body(text: &str) -> Option<&str> {
    let exclaimed = text
        .strip_prefix("¡nexa! ")
        .or_else(|| text.strip_prefix("nexa! "));
    let body = if let Some(outer) = text.strip_prefix("¡nexa, ") {
        outer.strip_suffix('!')?
    } else {
        let core = exclaimed.or_else(|| {
            ["nexa. ", "nexa… ", "nexa... ", "nexa? ", "¿nexa? "]
                .into_iter()
                .find_map(|prefix| text.strip_prefix(prefix))
        })?;
        if let Some(inner) = core.strip_prefix('¡') {
            inner.strip_suffix('!')?
        } else {
            core.strip_suffix(['.', '!']).unwrap_or(core)
        }
    };
    if exclaimed.is_none() && !grammar::has_explicit_light_setting(body) {
        return None;
    }
    Some(body)
}

pub(super) fn paused_percentage(text: &str, room: &str) -> Option<HomeCommand> {
    grammar::checked_light_percentage(paused_percentage_body(text)?, room)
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
    // The two additional word orders require a complete, addressed match.
    // Never use them to recover a colour request from a chat fallback.
    if let Route::Domotics(parsed) = &turn.route
        && let Some(cmd) = grammar::direct_light_color(text, source)
    {
        return (parsed == &cmd).then_some(cmd);
    }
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

// A locative between the object and its color is not a room name.
// Accept one complete clause and let the ordinary grammar type the RGB slot.
fn local_color_clause(text: &str, room: &str) -> Option<HomeCommand> {
    let body = ["nexa, ", "nexa ", "nexa. "]
        .into_iter()
        .find_map(|prefix| text.strip_prefix(prefix))?;
    let body = body.strip_suffix(['.', '!']).unwrap_or(body);
    let (verb, object) = body.split_once(' ')?;
    if !matches!(verb, "poné" | "pone" | "poneme" | "pon") {
        return None;
    }
    let (noun, place) = object.split_once(" de ")?;
    if !matches!(noun, "la luz" | "las luces") {
        return None;
    }
    let (here, setting) = place.split_once(' ')?;
    if !matches!(here, "acá" | "aca" | "aquí" | "aqui") {
        return None;
    }
    let color = ["de color ", "en color ", "en "]
        .into_iter()
        .find_map(|prefix| setting.strip_prefix(prefix))?;
    if color.is_empty() || !color.chars().all(char::is_alphabetic) {
        return None;
    }
    let cmd = rgb_command(&format!("{verb} {noun} {setting}"), Some(room))?;
    (cmd.target.is_empty()
        && cmd.room.as_deref() == Some(room)
        && cmd.operation == Operation::SetLight
        && cmd.slots.brightness_pct.is_none())
    .then_some(cmd)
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

/// Two literal readings that differ only by a closing courtesy can justify
/// asking for the missing room. They never corroborate a device command.
pub(super) fn polite_room_pair(u: &AudioUtterance, primary: &str, turn: &RoutedTurn) -> bool {
    let Route::Domotics(command) = &turn.route else {
        return false;
    };
    u.kind() == nexa_proto::v1::UtteranceKind::Command
        && u.ambiguous_source
        && !u.uncontested_wake
        && u.follow_up_of.is_empty()
        && !u.continues_segment
        && u.wake_score >= LOCAL_FLOOR
        && !turn.requires_veto
        && command.domain == Domain::Light
        && !command.room_only
        && command.room.is_none()
        && courtesy_delta(primary, &u.parakeet_shadow_text) == Some(command.operation)
}

fn courtesy_delta(primary: &str, secondary: &str) -> Option<Operation> {
    use nexa_nlu::normalize::normalize_utterance;

    fn request(text: &str) -> Option<(&str, bool)> {
        let body = text
            .strip_prefix("nexa, ")
            .or_else(|| text.strip_prefix("nexa "))?;
        let rest = without_terminal_courtesy(body);
        let courtesy = rest.len() != body.len();
        let phrase = if courtesy {
            rest
        } else {
            rest.strip_suffix(['.', '!']).unwrap_or(rest)
        };
        Some((phrase, courtesy))
    }
    let a = normalize_utterance(primary);
    let b = normalize_utterance(secondary);
    let (first, polite_a) = request(&a)?;
    let (second, polite_b) = request(&b)?;
    if first != second || polite_a == polite_b {
        return None;
    }
    let (verb, noun) = first.split_once(' ')?;
    if !matches!(noun, "la luz" | "las luces") {
        return None;
    }
    direct_switch(&fold(verb))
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
    requested_switch(frame, word, question)
}

/// A full second-person modal can lose both question marks in ASR.
/// Keep the first-person beneficiary, local singular noun and infinitive
/// mandatory. Never trim an address, a location or a second clause here.
fn local_beneficiary(body: &str) -> Option<(&str, Operation)> {
    let (frame, infinitive) = body.strip_suffix(" la luz")?.rsplit_once(' ')?;
    if !matches!(frame, "me podés" | "me podes")
        || !matches!(infinitive, "apagar" | "prender" | "encender")
    {
        return None;
    }
    requested_switch(frame, infinitive, true)
}

/// Require both an actual question and a first-person beneficiary. A
/// capability question alone is not a request. Keep a named destination
/// intact so the independent parse must also resolve the local room.
fn local_question(text: &str, room: &str) -> Option<(String, Operation)> {
    let (verb, suffix, op) =
        beneficiary_question(text, |phrase| Brain::names_source_room(phrase, room))?;
    Some((format!("{verb} la luz{suffix}"), op))
}

/// Validate the whole question, including the separator and full location
/// when present. Only the source-room check can feed an actionable parse.
fn beneficiary_question(
    text: &str,
    accepts_location: impl FnOnce(&str) -> bool,
) -> Option<(&str, &str, Operation)> {
    let body = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))
        .or_else(|| text.strip_prefix("nexa. "))?
        .strip_suffix('?')?;
    // Only a comma-delimited courtesy may precede the question. Never
    // peel both ends or strip punctuation from inside the request.
    let opening = body
        .strip_prefix("por favor, ")
        .or_else(|| body.strip_prefix("porfa, "));
    let body = opening.unwrap_or(body);
    let body = body.strip_prefix('¿').unwrap_or(body);
    if body.contains(['.', '!', '¿', '?']) {
        return None;
    }
    let request = without_terminal_courtesy(body);
    if opening.is_some() && request != body {
        return None;
    }
    let (lead, suffix) = request.split_once(" la luz")?;
    if !suffix.is_empty() && !accepts_location(suffix.strip_prefix(' ')?) {
        return None;
    }
    let (frame, word) = lead.rsplit_once(' ')?;
    if frame.is_empty() {
        return None;
    }
    let (verb, op) = requested_switch(frame, word, true)?;
    Some((verb, suffix, op))
}

fn requested_switch<'a>(
    frame: &str,
    word: &'a str,
    question: bool,
) -> Option<(&'a str, Operation)> {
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

/// A separated "porfa" can occupy its own exclamation or share the
/// request's pair of marks. Keep both boundaries and the full imperative.
/// The two-word spelling is local to this grammar, never an address filler.
fn separated_body(text: &str) -> Option<&str> {
    if let Some(body) = text.strip_prefix("¡nexa! ¡porfa") {
        body.strip_prefix("! ¡")
            .or_else(|| body.strip_prefix(", "))?
            .strip_suffix('!')
    } else {
        let body = text.strip_prefix("nexa, por fa ")?;
        Some(body.strip_suffix('.').unwrap_or(body))
    }
}

fn separated_operation(verb: &str) -> Option<Operation> {
    match verb {
        "apagá" | "apágame" => Some(Operation::Off),
        "prendé" | "préndeme" | "encendé" | "encéndeme" => Some(Operation::On),
        verb => direct_switch(verb),
    }
}

fn separated_clause(text: &str) -> Option<(&str, Operation)> {
    let core = separated_body(text)?;
    Some((core, separated_operation(core.strip_suffix(" la luz")?)?))
}

/// Veto only. If the typed route could not verify this complete request,
/// do not invite the model to invent a receipt. Recognizing an explicit
/// place here never makes the request eligible for the local switch.
pub(super) fn separated_light_request(text: &str) -> bool {
    // Final punctuation and plural nouns may suppress a reply. Keep
    // these out of separated_clause, the singular action grammar.
    let core = match text.strip_prefix("nexa, por fa ") {
        Some(body) => body
            .strip_suffix("...")
            .or_else(|| body.strip_suffix(['.', '!', '…']))
            .unwrap_or(body),
        None => {
            let Some(body) = separated_body(text) else {
                return false;
            };
            body
        }
    };
    let Some((verb, object)) = core.split_once(' ') else {
        return false;
    };
    separated_operation(verb).is_some()
        && ["la luz", "las luces"].iter().any(|noun| {
            object == *noun
                || object
                    .strip_prefix(*noun)
                    .and_then(|tail| tail.strip_prefix(' '))
                    .is_some_and(Brain::names_light_location)
        })
}

/// Share exactly the same complete clause with the veto. Parsing its
/// shape neither resolves a room nor grants a second path to execution.
pub(super) fn exclaimed_switch<'a>(text: &'a str, room: &str) -> Option<(&'a str, Operation)> {
    let body = text
        .strip_prefix("¡nexa!")
        .or_else(|| text.strip_prefix("nexa!"))?;
    let body = body.strip_prefix(' ').unwrap_or(body);
    Some((body, super::followup::short_switch(body, room)?))
}

fn separated_courtesy(text: &str, room: &str) -> Option<HomeCommand> {
    let (core, op) = separated_clause(text)?;
    let GrammarMatch::Command(command) = CommandGrammar::default().parse(core, Some(room)) else {
        return None;
    };
    (command.domain == Domain::Light
        && command.operation == op
        && !command.room_only
        && command.target.is_empty()
        && command.room.as_deref() == Some(room)
        && command.slots == grammar::Slots::default())
    .then_some(command)
}

/// A complete plural imperative, never a suffix correction. Match the
/// punctuation-preserving view, not the folded courtesy or wake aliases.
/// Only the device grammar receives the corresponding singular verb.
fn plural_imperative(text: &str) -> Option<(String, Operation)> {
    let body = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))?;
    let (verb, noun) = body.strip_suffix('.').unwrap_or(body).split_once(' ')?;
    if !matches!(noun, "la luz" | "las luces") {
        return None;
    }
    let (base, operation) = match verb {
        "apagad" => ("apaga", Operation::Off),
        "encended" => ("encende", Operation::On),
        "prended" => ("prende", Operation::On),
        _ => return None,
    };
    Some((format!("{base} {noun}"), operation))
}

impl Brain {
    fn direct_light_evidence(&self, u: &AudioUtterance, command: &HomeCommand) -> bool {
        u.kind() == nexa_proto::v1::UtteranceKind::Command
            && u.uncontested_wake
            && !u.ambiguous_source
            && !u.continues_segment
            && !u.leading_speech_cut
            && u.follow_up_of.is_empty()
            && (LOCAL_FLOOR..=1.0).contains(&u.wake_score)
            && self.config.core.audio.parakeet_model.is_empty()
            && u.parakeet_shadow_text.is_empty()
            && u.parakeet_latency_ms == 0
            && command.room.as_deref() == Some(u.room_id.as_str())
    }

    /// A complete primary phrase, one destination and its exact permission.
    pub(super) fn direct_setting_allowed(&self, u: &AudioUtterance, command: &HomeCommand) -> bool {
        let room = u.room_id.as_str();
        self.direct_light_evidence(u, command)
            && self
                .resolve_voice_action(command, room)
                .is_some_and(|action| {
                    self.unique_light(&action, room) && self.allow_home(&action).is_ok()
                })
    }

    /// Only the unresolved locative may change. No fallback from another
    /// rejection, a chat, a continuation, or an attempted secondary reading.
    pub(super) fn local_color(&self, u: &AudioUtterance, turn: &RoutedTurn) -> Option<HomeCommand> {
        if !matches!(turn.route, Route::Rejected)
            || turn.decision.reason.as_deref() != Some(grammar::GrammarBlock::UnknownRoom.code())
            || !super::multi_rate::bounded_onset(u)
        {
            return None;
        }
        let command = local_color_clause(&turn.decision.normalized_text, &u.room_id)?;
        self.direct_setting_allowed(u, &command).then_some(command)
    }

    pub(super) fn medial_switch_allowed(&self, u: &AudioUtterance, command: &HomeCommand) -> bool {
        if !self.direct_light_evidence(u, command) {
            return false;
        }
        // Without the configured room plan, the ordinary resolution of a
        // room name may yield the default lamp. Do not accept that fallback.
        if command.room_only && !self.is_room_lighting(command) {
            return false;
        }
        let room = u.room_id.as_str();
        self.resolve_voice_action(command, room)
            .is_some_and(|action| {
                command.room_only
                    || (self.local_light_switch(&action, room) && self.allow_home(&action).is_ok())
            })
    }

    /// A single switch in the uniquely identified room, independently
    /// resolved by both the surface check and the ordinary device grammar.
    pub(super) fn courteous_light(
        &self,
        u: &AudioUtterance,
        turn: &RoutedTurn,
    ) -> Option<HomeCommand> {
        // Only a bounded primary with no verifier configured or attempted.
        // Reuse the direct switch's unique destination and permission checks.
        if matches!(turn.route, Route::SlowLlm)
            && let Some(command) = separated_courtesy(&turn.decision.normalized_text, &u.room_id)
        {
            return (super::multi_rate::bounded_onset(u)
                && self.medial_switch_allowed(u, &command))
            .then_some(command);
        }
        let ordinary_shadow = !self.config.core.audio.parakeet_model.is_empty();
        let command = Self::local_switch_candidate(u, turn, ordinary_shadow)?;
        let action = self.resolve_voice_action(&command, &u.room_id)?;
        self.local_light_switch(&action, &u.room_id)
            .then_some(command)
    }

    fn local_switch_candidate(
        u: &AudioUtterance,
        turn: &RoutedTurn,
        ordinary_shadow: bool,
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
        let direct = u.kind() == nexa_proto::v1::UtteranceKind::Command
            && u.follow_up_of.is_empty()
            && !u.ambiguous_source;
        let (instruction, operation) =
            if let Some(existing) = local_request(&normalized, unknown_room) {
                existing
            } else if direct && let Some(explicit) = named_closing(&normalized, room) {
                explicit
            } else if direct
                && !unknown_room
                && !ordinary_shadow
                && u.parakeet_latency_ms == 0
                && let Some((core, op)) = plural_imperative(text)
                    .or_else(|| local_question(text, room))
                    .or_else(|| {
                        let (verb, op) = local_beneficiary(body.strip_suffix('.').unwrap_or(body))?;
                        Some((format!("{verb} la luz"), op))
                    })
            {
                canonical = core;
                (canonical.as_str(), op)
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
        Some(command)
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
        let room = u.room_id.as_str();
        let (body, expected) = exclaimed_switch(&turn.decision.normalized_text, room)?;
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
    use nexa_nlu::router_engine::{RouteContext, RouterEngine};
    use nexa_proto::v1::UtteranceKind;

    fn primary(room: &str) -> AudioUtterance {
        AudioUtterance {
            room_id: room.into(),
            kind: UtteranceKind::Command.into(),
            wake_score: 0.60,
            uncontested_wake: true,
            ..Default::default()
        }
    }

    #[test]
    fn local_color_requires_the_whole_clause_and_a_single_rgb_value() {
        for room in ["escritorio", "living", "cocina", "hall"] {
            for (request, rgb) in [
                ("poné la luz de acá de color amarillo.", [255, 255, 0]),
                ("poneme las luces de aquí en azul", [0, 0, 255]),
                ("pone la luz de aca en color verde!", [0, 255, 0]),
                ("pon la luz de aqui de color rojo", [255, 0, 0]),
            ] {
                for name in ["nexa, ", "nexa ", "nexa. "] {
                    let text = format!("{name}{request}");
                    let cmd = local_color_clause(&text, room).expect("local RGB");
                    assert_eq!(cmd.slots.rgb_color, Some(rgb), "{text}");
                    assert!(cmd.target.is_empty() && !cmd.room_only);
                    assert_eq!(cmd.room.as_deref(), Some(room));
                }
            }
        }
        let text = "nexa, poné la luz de acá de color amarillo";
        for body in [
            text.replace("nexa, ", ""),
            text.replace("nexa", "alexa"),
            text.replace("nexa", "nexo"),
            text.replace("poné", "no pongas"),
            text.replace("poné", "si ponés"),
            text.replace("poné", "prendé"),
            text.replace("la luz", "la lámpara"),
            text.replace("de acá", "del escritorio de acá"),
            text.replace("acá", "allá"),
            text.replace("acá", "acá al lado"),
            text.replace("acá", "acá o del hall"),
            text.replace("amarillo", "negro"),
            text.replace("amarillo", "cálida"),
            text.replace("amarillo", "amarillo o verde"),
            text.replace("amarillo", "amarillo al 40%"),
            format!("«{text}»"),
            format!("{text}?"),
            format!("{text}, si podés"),
            format!("{text} cuando vuelva"),
            format!("{text}. no, mejor no."),
            format!("{text} y apagá la luz."),
        ] {
            assert!(local_color_clause(&body, "living").is_none(), "{body}");
        }
    }

    #[test]
    fn only_the_exact_call_and_whole_percentage_are_recoverable() {
        let ordinary = "poné la luz al 40%";
        let explicit = "bajame el brillo de la luz al cuarenta por ciento";
        for body in [ordinary, explicit, "poneme al 40% el brillo de la luz"] {
            let checked = |text: &str| paused_percentage(text, "living");
            let expected = grammar::checked_light_percentage(body, "living");
            assert!(expected.is_some());
            assert_eq!(checked(&format!("¡nexa! {body}.")), expected);
            for head in [
                "",
                "nexia! ",
                "alexa. ",
                "next up, ",
                "¿nexa, ",
                "nexa!! ",
                "nexa!?",
                "¡nexa, ",
                "nexa, ",
                "nexa.com ",
                "nexa.. ",
                "nexa! él dijo ",
            ] {
                assert_eq!(checked(&format!("{head}{body}.")), None);
            }
            for suffix in [
                "?",
                "!?",
                "..",
                "!!",
                ", cancelá.",
                ". mejor no.",
                ". no.",
                ", digo...",
                " si podés.",
                " o al 60%.",
                " y apagá la luz.",
                " del escritorio.",
                ", google.",
            ] {
                assert_eq!(checked(&format!("¡nexa! {body}{suffix}")), None);
            }
            for around in [
                format!("nexa! ¿{body}?"),
                format!("¡nexa! «{body}»"),
                format!("nexa! ¡{body}."),
                format!("nexa! no {body}"),
                format!("nexa! nexa, {body}."),
                format!("¿nexa, {body}?"),
            ] {
                assert_eq!(checked(&around), None);
            }
        }
        assert!(paused_percentage("nexa… cambiame la luz a amarillo.", "living").is_none());
        assert!(paused_percentage("nexa… poné la luz al 40%.", "living").is_none());
    }

    #[test]
    fn courtesy_delta_requires_a_single_literal_light_clause() {
        for (verb, op) in [
            ("prendé", Operation::On),
            ("encendé", Operation::On),
            ("apagá", Operation::Off),
        ] {
            for noun in ["la luz", "las luces"] {
                for extra in [", por favor.", " porfa!"] {
                    let base = format!("Nexa, {verb} {noun}.");
                    let polite = format!("Nexa {verb} {noun}{extra}");
                    assert_eq!(courtesy_delta(&base, &polite), Some(op));
                    assert_eq!(courtesy_delta(&polite, &base), Some(op));
                    assert_eq!(courtesy_delta(&base, &base), None);
                    assert_eq!(courtesy_delta(&polite, &polite), None);
                }
            }
        }
        for core in [
            "Nexa, pagá la luz",
            "Alexa, apagá la luz",
            "Nexa apagá el escritorio",
            "Nexa no apagues la luz",
            "Nexa, apagá la luz y seguí",
            "Nexa apaga la luz del living",
            "Nexa, apagá la luz por favor",
            "Nexa, ¿apagá la luz?",
            "Nexa apagá la luz Alexa",
            "Nexa, apagá la luz pero no",
            "Nexa, a paga la luz",
            "Dijo Nexa, apagá la luz",
            "Nexa, apagá la luz…",
            "Nexa apagá la luz y apagá la tele",
            "Apagá la luz",
        ] {
            let polite = format!("{core}, por favor");
            assert_eq!(courtesy_delta(core, &polite), None, "{core}");
            assert_eq!(courtesy_delta("Nexa apagá la luz", &polite), None, "{core}");
        }
        assert_eq!(
            courtesy_delta("Nexa apagá la luz", "Nexa prendé la luz porfa"),
            None
        );
        assert_eq!(
            courtesy_delta("Nexa apagá la luz", "Nexa apagá las luces porfa"),
            None
        );
    }

    #[test]
    fn polite_room_pair_is_a_direct_clarification_only() {
        const TEXT: &str = "Nexa, apagá la luz.";
        let u = AudioUtterance {
            ambiguous_source: true,
            uncontested_wake: false,
            parakeet_shadow_text: "Nexa apagá la luz por favor".into(),
            ..primary("living")
        };
        let router = RouterEngine::default();
        let context = RouteContext {
            acoustic_wake: true,
            wake_score: u.wake_score,
            ..Default::default()
        };
        let mut turn = router.route(TEXT, context);
        assert!(polite_room_pair(&u, TEXT, &turn), "{:?}", turn.route);
        for bad in [
            AudioUtterance {
                wake_score: 0.59,
                ..u.clone()
            },
            AudioUtterance {
                wake_score: f32::NAN,
                ..u.clone()
            },
            AudioUtterance {
                ambiguous_source: false,
                ..u.clone()
            },
            AudioUtterance {
                uncontested_wake: true,
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::MultiRateWake.into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::FollowUp.into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::RecoveredCommand.into(),
                ..u.clone()
            },
            AudioUtterance {
                continues_segment: true,
                ..u.clone()
            },
            AudioUtterance {
                follow_up_of: "parent".into(),
                ..u.clone()
            },
        ] {
            assert!(!polite_room_pair(&bad, TEXT, &turn));
        }
        for other in [
            "Nexa prendé la luz",
            "Nexa apagá el aire",
            "Nexa apagá el escritorio",
            "Nexa apagá la luz del hall",
            "Nexa qué hora es",
        ] {
            assert!(!polite_room_pair(&u, TEXT, &router.route(other, context)));
        }
        turn.requires_veto = true;
        assert!(!polite_room_pair(&u, TEXT, &turn));
    }

    #[test]
    fn a_closed_courtesy_can_block_chat_without_authorizing_a_lamp() {
        use nexa_nlu::normalize::normalize_utterance;

        for text in [
            "¡Nexa! ¡Porfa! ¡Apágame la luz de la cocina!",
            "Nexa, por fa prendé la luz del living...",
            "Nexa, por fa apagame la luz!",
            "Nexa, por fa prendé las luces…",
            "¡Nexa! ¡Porfa, encendé las luces en la cocina!",
        ] {
            let primary = normalize_utterance(text);
            assert!(separated_light_request(&primary), "{text}");
            assert!(separated_courtesy(&primary, "escritorio").is_none());
        }
        for text in [
            "Nexa, por fa apagame la luz del living si no hay nadie",
            "Nexa, por fa prendé la luz del living y apagá la de la cocina",
            "Nexa, por fa encendé las luces de la cámara",
            "Nexa, por fa «prendé la luz»",
            "Nexa, por fa ¿prendé la luz?",
            "¡Nexa! ¡Porfa, no me apagues la luz!",
            "¡Nexa! ¡Porfa! ¡Apágame la luz y después charlamos!",
        ] {
            let primary = normalize_utterance(text);
            assert!(!separated_light_request(&primary), "{text}");
        }
    }

    #[test]
    fn separated_courtesy_checks_the_whole_singular_clause_without_folding() {
        for (verb, op) in [
            ("apaga", Operation::Off),
            ("apagá", Operation::Off),
            ("apagame", Operation::Off),
            ("apágame", Operation::Off),
            ("prende", Operation::On),
            ("prendé", Operation::On),
            ("prendeme", Operation::On),
            ("préndeme", Operation::On),
            ("encende", Operation::On),
            ("encendé", Operation::On),
            ("encendeme", Operation::On),
            ("encéndeme", Operation::On),
            ("enciende", Operation::On),
        ] {
            for (start, end) in [
                ("¡nexa! ¡porfa! ¡", "!"),
                ("¡nexa! ¡porfa, ", "!"),
                ("nexa, por fa ", "."),
            ] {
                let text = format!("{start}{verb} la luz{end}");
                for room in ["escritorio", "living", "hall", "cocina"] {
                    let command = separated_courtesy(&text, room).expect("literal request");
                    assert_eq!(command.operation, op);
                    assert_eq!(command.room.as_deref(), Some(room));
                }
            }
        }
        for text in [
            "¡nexa! ¡porfa! apágame la luz!",
            "¡nexa! ¡porfa! ¡apágame la luz",
            "¡nexa! ¡porfa, apágame la luz?",
            "¡nexa! ¡porfa, ¡apágame la luz!",
            "¡nexa! ¡porfa, apágame la luz!!",
            "¡nexa! ¡porfa, prendé la luz. mañana!",
            "¡nexa! ¡porfa! ¡apagá las luces!",
            "¡nexa! ¡porfa, apagá la luz del living!",
            "nexa, por fa apagá la luz del escritorio",
            "nexa, por fa apagá el escritorio",
            "nexa, por fa pagame la luz",
            "nexa, por fa apagó la luz",
            "nexa, por fa prendí la luz",
            "nexa, por fa prendé la luz al 40%",
            "nexa, por fa prendé la luz, porfa",
            "nexa, por fa apagá la luz y prendé la luz",
            "nexa, por fa «apagá la luz»",
            "nexa, por fa no apagues la luz",
            "nexa, por fa, alexa, apagá la luz",
            "nexa, por fa alexa apagá la luz",
            "nexa, por fa apagá la luz, siri",
            "nexa, por fa apagá la luz, mejor no",
            "nexa, por fa apagá la luz. cancelá.",
        ] {
            assert!(separated_courtesy(text, "escritorio").is_none(), "{text}");
        }
    }

    #[test]
    fn plural_imperatives_keep_the_local_device_and_original_reading() {
        let router = RouterEngine::default();
        for room in ["escritorio", "cocina", "hall", "living"] {
            let u = primary(room);
            let context = RouteContext {
                acoustic_wake: true,
                source_room: Some(room),
                wake_score: u.wake_score,
                ..Default::default()
            };
            for (verb, expected) in [
                ("apagad", Operation::Off),
                ("prended", Operation::On),
                ("encended", Operation::On),
            ] {
                for noun in ["la luz", "las luces"] {
                    for (prefix, end) in
                        [("Nexa,", "."), ("Nexa,", ""), ("Nexa", "."), ("Nexa", "")]
                    {
                        let text = format!("{prefix} {verb} {noun}{end}");
                        let turn = router.route(&text, context);
                        assert_eq!(turn.route, Route::SlowLlm, "{text}");
                        let command = Brain::local_switch_candidate(&u, &turn, false)
                            .expect("local plural imperative");
                        assert_eq!(turn.decision.normalized_text, text.to_ascii_lowercase());
                        assert_eq!(command.operation, expected);
                        assert_eq!(command.domain, Domain::Light);
                        assert_eq!(command.room.as_deref(), Some(room));
                        assert!(!command.room_only && command.target.is_empty());
                        assert_eq!(command.slots, grammar::Slots::default());
                    }
                }
            }
        }
    }

    #[test]
    fn plural_imperatives_require_an_unqualified_literal_address_and_switch() {
        let u = primary("living");
        let router = RouterEngine::default();
        let context = RouteContext {
            acoustic_wake: true,
            source_room: Some("living"),
            ..Default::default()
        };
        for text in [
            "apagad la luz",
            "nexa. apagad la luz",
            "nexa! apagad la luz",
            "néxa, apagad la luz",
            "nexus, apagad la luz",
            "next up, apagad la luz",
            "alexa, apagad la luz",
            "nexa, no apagad la luz",
            "nexa, ¿apagad la luz?",
            "nexa, apagad la luz?",
            "nexa, apagad la luz!",
            "nexa, apagad la luz..",
            "nexa, apagad, la luz",
            "nexa, apagád la luz",
            "nexa, apagado la luz",
            "nexa, encendid la luz",
            "nexa, aprended la luz",
            "nexa, apagad la luces",
            "nexa, apagad luces",
            "nexa, apagad la lámpara",
            "nexa, apagad el escritorio",
            "nexa, prended el aire",
            "nexa, apagad la luz de acá",
            "nexa, apagad la luz del living",
            "nexa, encended la luz del escritorio",
            "nexa, prended las luces, gracias",
            "nexa, apagad la luz y prended el aire",
            "nexa, apagad la luz. mejor no",
            "dijo nexa, apagad la luz",
            "nexa, dijo apagad la luz",
            "«nexa, apagad la luz»",
            "nexa, «apagad la luz»",
        ] {
            assert_eq!(plural_imperative(text), None, "{text}");
            let turn = router.route(text, context);
            assert!(
                Brain::local_switch_candidate(&u, &turn, false).is_none(),
                "{text}"
            );
        }
    }

    #[test]
    fn plural_imperatives_never_recover_a_rejection_or_an_auxiliary_attempt() {
        let u = primary("living");
        let mut turn = RouterEngine::default().route(
            "Nexa, apagad la luz.",
            RouteContext {
                acoustic_wake: true,
                source_room: Some("living"),
                ..Default::default()
            },
        );
        assert!(Brain::local_switch_candidate(&u, &turn, false).is_some());
        assert!(Brain::local_switch_candidate(&u, &turn, true).is_none());
        let vetoes: &[fn(&mut AudioUtterance)] = &[
            |u| u.kind = UtteranceKind::Ambient.into(),
            |u| u.kind = UtteranceKind::MultiRateWake.into(),
            |u| u.kind = UtteranceKind::RecoveredCommand.into(),
            |u| u.kind = UtteranceKind::FollowUp.into(),
            |u| u.follow_up_of = "parent".into(),
            |u| u.ambiguous_source = true,
            |u| u.uncontested_wake = false,
            |u| u.leading_speech_cut = true,
            |u| u.continues_segment = true,
            |u| u.wake_score = 0.599,
            |u| u.wake_score = f32::NAN,
            |u| u.wake_score = 1.01,
            |u| u.parakeet_latency_ms = 1,
            |u| u.parakeet_shadow_text = "Nexa, apagad la luz.".into(),
            |u| u.parakeet_shadow_text = " ".into(),
        ];
        for (i, veto) in vetoes.iter().enumerate() {
            let mut changed = u.clone();
            veto(&mut changed);
            assert!(
                Brain::local_switch_candidate(&changed, &turn, false).is_none(),
                "veto {i}"
            );
        }
        turn.route = Route::Rejected;
        turn.decision.reason = Some(grammar::GrammarBlock::UnknownRoom.code().into());
        assert!(Brain::local_switch_candidate(&u, &turn, false).is_none());
    }

    #[test]
    fn ba26_named_questions_keep_the_spoken_room_through_parsing() {
        let engine = RouterEngine::default();
        for (room, place) in [
            ("escritorio", "del escritorio"),
            ("living", "en el living"),
            ("cocina", "de la cocina"),
            ("hall", "en el hall"),
        ] {
            let u = primary(room);
            for (head, expected) in [
                ("me apagás", Operation::Off),
                ("me prendés", Operation::On),
                ("me podés apagar", Operation::Off),
                ("podés encenderme", Operation::On),
            ] {
                let text = format!("Nexa, ¿{head} la luz {place}?");
                let turn = engine.route(
                    &text,
                    RouteContext {
                        acoustic_wake: true,
                        source_room: Some(room),
                        wake_score: u.wake_score,
                        ..Default::default()
                    },
                );
                let command = Brain::local_switch_candidate(&u, &turn, false)
                    .unwrap_or_else(|| panic!("expected complete named request {text}"));
                assert_eq!(command.operation, expected);
                assert_eq!(command.room.as_deref(), Some(room));
                assert_eq!(command.target, place);
                assert!(!command.room_only);
                assert_eq!(command.slots, grammar::Slots::default());
                assert!(Brain::local_switch_candidate(&u, &turn, true).is_none());
                let foreign = primary(if room == "hall" { "cocina" } else { "hall" });
                assert!(Brain::local_switch_candidate(&foreign, &turn, false).is_none());
            }
        }
    }

    #[test]
    fn ba26_named_questions_must_be_direct_and_complete() {
        for sentence in [
            "¿me apagás la luz del living?",
            "¿me apagás la luz de la oficina?",
            "¿me apagás la luz del escritorio o del living?",
            "¿me apagás la luz del escritorio, no?",
            "¿me apagás la luz del escritorio? no.",
            "¿me apagás la luz del escritorio? ¿me prendés la luz?",
            "¿no me apagás la luz del escritorio?",
            "¿le apagás la luz del escritorio?",
            "¿podés apagar la luz del escritorio?",
            "¿me apagaste la luz del escritorio?",
            "¿me apagás el escritorio?",
            "¿me apagás la luz escritorio?",
            "¿me apagás la luz de la escritorio?",
            "¿me apagás la luz del escritorio mañana?",
            "¿me apagás la luz del escritorio",
            "me apagás la luz del escritorio.",
            "«¿me apagás la luz del escritorio?»",
            "¿me apagás la luz del escritorio y encendés el aire?",
            "¿me apagás la luz del escritorio al 50%?",
        ] {
            assert!(
                local_question(&format!("nexa, {sentence}"), "escritorio").is_none(),
                "{sentence}"
            );
        }
        let u = primary("escritorio");
        let mut turn = RouterEngine::default().route(
            "Nexa, ¿me apagás la luz del escritorio?",
            RouteContext {
                acoustic_wake: true,
                source_room: Some("escritorio"),
                wake_score: u.wake_score,
                ..Default::default()
            },
        );
        let vetoes: &[fn(&mut AudioUtterance)] = &[
            |u| u.kind = UtteranceKind::FollowUp.into(),
            |u| u.kind = UtteranceKind::Ambient.into(),
            |u| u.kind = UtteranceKind::RecoveredCommand.into(),
            |u| u.kind = UtteranceKind::MultiRateWake.into(),
            |u| u.follow_up_of = "earlier".into(),
            |u| u.ambiguous_source = true,
            |u| u.uncontested_wake = false,
            |u| u.leading_speech_cut = true,
            |u| u.continues_segment = true,
            |u| u.wake_score = 0.599,
            |u| u.parakeet_latency_ms = 1,
            |u| u.parakeet_shadow_text = "otra lectura".into(),
        ];
        for veto in vetoes {
            let mut changed = u.clone();
            veto(&mut changed);
            assert!(Brain::local_switch_candidate(&changed, &turn, false).is_none());
        }
        turn.route = Route::Rejected;
        turn.decision.reason = Some(grammar::GrammarBlock::UnknownRoom.code().into());
        assert!(Brain::local_switch_candidate(&u, &turn, false).is_none());
    }

    #[test]
    fn ba28_wake_pause_and_opening_courtesy_keep_the_named_room() {
        let engine = RouterEngine::default();
        let u = primary("escritorio");
        for (text, expected) in [
            (
                "Nexa. ¿Me apagás la luz del escritorio, por favor?",
                Operation::Off,
            ),
            (
                "Nexa, porfa, ¿me prendés la luz del escritorio?",
                Operation::On,
            ),
        ] {
            let turn = engine.route(
                text,
                RouteContext {
                    acoustic_wake: true,
                    source_room: Some(&u.room_id),
                    wake_score: u.wake_score,
                    ..Default::default()
                },
            );
            let command = Brain::local_switch_candidate(&u, &turn, false)
                .unwrap_or_else(|| panic!("expected complete named request {text}"));
            assert_eq!(command.operation, expected);
            assert_eq!(command.target, "del escritorio");
            assert_eq!(command.room.as_deref(), Some("escritorio"));
            assert!(Brain::local_switch_candidate(&primary("living"), &turn, false).is_none());
            let mut ambiguous = u.clone();
            ambiguous.ambiguous_source = true;
            assert!(Brain::local_switch_candidate(&ambiguous, &turn, false).is_none());
        }
    }

    #[test]
    fn ba28_question_has_one_recipient_one_clause_and_at_most_one_courtesy() {
        for text in [
            "nexas. ¿me apagás la luz?",
            "nexa. alexa, ¿me apagás la luz?",
            "nexa, por favor, ¿me apagás la luz, alexa?",
            "nexa, por favor, ¿le apagás la luz?",
            "nexa, por favor, ¿apagá la luz?",
            "nexa. ¿me apagó la luz?",
            "nexa, porfa, ¿no me apagás la luz?",
            "nexa, porfa, ¿me apagás la luz o la del hall?",
            "nexa. ¿me apagás la luz? ¿me prendés la luz?",
            "nexa, por favor, ¿me apagás la luz",
            "nexa, por favor, ¿me apagás la luz, porfa?",
            "nexa. por favor, porfa, ¿me apagás la luz?",
            "nexa. ¿me apagás la luz, por favor, porfa?",
            "nexa. ¿me apagás la luz, por favor.?",
        ] {
            assert!(local_question(text, "escritorio").is_none(), "{text}");
        }
    }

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
