//! A pause after the exact name, or a single pair of marks around the
//! complete request. These surfaces used to fail before either grammatical
//! check. Never strip arbitrary punctuation from a verifier's proposal.
use super::{
    Brain, ClockQuery, Domain, HomeStateQuery, PathType, Route, RoutedTurn, Slots, WeatherHorizon,
    body, words,
};
use nexa_nlu::grammar::{CommandGrammar, GrammarMatch, HomeCommand, Operation};
use nexa_nlu::router_engine::RouteContext;
use nexa_proto::v1::{AudioUtterance, UtteranceKind};

#[derive(Debug, PartialEq, Eq)]
struct Clause<'a> {
    core: &'a str,
    interrogative: bool,
}

fn clause(text: &str) -> Option<Clause<'_>> {
    marked(text).filter(|s| !s.core.contains(','))
}

fn after_name(text: &str) -> Option<&str> {
    ["nexa… ", "nexa... ", "nexa? ", "¿nexa? "]
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .or_else(|| body(text))
}

// Keep a possible courtesy comma intact for the full imperative parser.
// All other callers of clause() still require an uninterrupted surface.
fn marked(text: &str) -> Option<Clause<'_>> {
    let outer = text
        .strip_prefix("¿nexa, ")
        .map(|s| (s, '?'))
        .or_else(|| text.strip_prefix("¡nexa, ").map(|s| (s, '!')));
    let (core, interrogative) = if let Some((s, end)) = outer {
        (s.strip_suffix(end)?, end == '?')
    } else {
        let s = after_name(text)?;
        if let Some(s) = s.strip_prefix('¿') {
            (s.strip_suffix('?')?, true)
        } else if let Some(s) = s.strip_prefix('¡') {
            (s.strip_suffix('!')?, false)
        } else {
            (
                s.strip_suffix(['.', '!', '?']).unwrap_or(s),
                s.ends_with('?'),
            )
        }
    };
    (!core.is_empty()
        && core.trim() == core
        && core
            .chars()
            .all(|c| c.is_alphabetic() || matches!(c, ' ' | ',')))
    .then_some(Clause {
        core,
        interrogative,
    })
}

impl Clause<'_> {
    fn switch(&self) -> bool {
        !self.interrogative
            && matches!(
                self.core.split_once(' '),
                Some((
                    "prendé" | "prende" | "encendé" | "encende" | "enciende" | "apagá" | "apaga",
                    "la luz" | "las luces"
                ))
            )
    }
}

// Only the extra parser is this narrow. Two ordinary name boundaries
// stay on body/marked. A missing space after a comma or ellipsis
// requires bare local switches on both sides. Keep the boundary literal:
// neither a run of arbitrary dots nor a generic punctuation split.
fn plain_switch<'a>(text: &'a str, compact: &str) -> Option<Clause<'a>> {
    let body = ["nexa, ", "nexa ", compact]
        .into_iter()
        .find_map(|prefix| text.strip_prefix(prefix))?;
    let clause = Clause {
        core: body.strip_suffix('.').unwrap_or(body),
        interrogative: false,
    };
    clause.switch().then_some(clause)
}

fn accepted(turn: &RoutedTurn) -> bool {
    turn.acceptance.accept
        && !turn.acceptance.refusal_only
        && !turn.acceptance.ring_stop
        && !turn.requires_veto
}

impl Brain {
    /// An explicit, complete local imperative. The routed command and the
    /// grammar applied to the entire body must independently agree. No
    /// phrase can supply a missing article, target, action or color.
    fn local_plan_or_color<'a>(
        &self,
        u: &AudioUtterance,
        turn: &'a RoutedTurn,
        clause: &Clause<'_>,
    ) -> Option<&'a HomeCommand> {
        let Route::Domotics(cmd) = &turn.route else {
            return None;
        };
        let room = u.room_id.as_str();
        if clause.interrogative
            || !super::bounded_onset(u)
            || !u.rms.is_finite()
            || u.rms <= 0.0
            || !accepted(turn)
            || turn.decision.path != PathType::FastDomotics
            || cmd.domain != Domain::Light
            || cmd.room.as_deref() != Some(room)
            || !u.uncontested_wake
            || u.ambiguous_source
            || u.leading_speech_cut
            || u.continues_segment
            || !u.follow_up_of.is_empty()
            || !(0.60..=1.0).contains(&u.wake_score)
        {
            return None;
        }
        match clause.core.split_once(' ')? {
            (
                "prendé" | "prende" | "encendé" | "encende" | "enciende" | "apagá" | "apaga",
                "el escritorio",
            ) if room == "escritorio"
                && self.is_room_lighting(cmd)
                && matches!(cmd.operation, Operation::On | Operation::Off)
                && cmd.slots == Slots::default()
                && self.resolve_voice_action(cmd, room).is_some() => {}
            ("poné" | "pone" | "pon", "la luz amarilla" | "la luz amarillo")
                if !cmd.room_only
                    && cmd.target.is_empty()
                    && cmd.operation == Operation::SetLight
                    && cmd.slots
                        == (Slots {
                            rgb_color: Some([255, 255, 0]),
                            ..Default::default()
                        }) => {}
            _ => return None,
        }
        matches!(CommandGrammar::default().parse(clause.core, Some(room)), GrammarMatch::Command(checked) if &checked == cmd)
            .then_some(cmd)
    }

    /// Only a wake punctuation variant missing from the ordinary path.
    /// Multi-rate input must also pass paired_pause before dispatch.
    pub(in crate::pipeline) fn separated_light<'a>(
        &self,
        u: &AudioUtterance,
        turn: &'a RoutedTurn,
    ) -> Option<&'a HomeCommand> {
        match u.kind() {
            UtteranceKind::Command if u.parakeet_shadow_text.is_empty() => {}
            UtteranceKind::MultiRateWake if !u.parakeet_shadow_text.trim().is_empty() => {}
            _ => return None,
        }
        let text = &turn.decision.normalized_text;
        if body(text).is_some() {
            return None;
        }
        self.local_plan_or_color(u, turn, &clause(text)?)
    }

    /// Called from the standard two-reader gate and only when a name
    /// boundary was not recognized. Both original strings must route.
    pub(super) fn paired_pause(
        &self,
        u: &AudioUtterance,
        turn: &mut RoutedTurn,
        shadow: &str,
    ) -> bool {
        if !u.uncontested_wake
            || u.ambiguous_source
            || u.leading_speech_cut
            || u.wake_score < 0.60
            || !accepted(turn)
        {
            return false;
        }
        let primary = &turn.decision.normalized_text;
        let Some((first, second)) = marked(primary).zip(marked(shadow)).or_else(|| {
            // Pair a compact boundary only with itself or a standard
            // separator. Never combine two independent pause exceptions.
            let pair = ["nexa,", "nexa…", "nexa..."]
                .into_iter()
                .find_map(|compact| {
                    plain_switch(primary, compact).zip(plain_switch(shadow, compact))
                })?;
            // Require the operation grant before admitting this new boundary.
            // The ordinary typed agreement and execution gates still apply.
            let Route::Domotics(command) = &turn.route else {
                return None;
            };
            let action = self.resolve_voice_action(command, &u.room_id)?;
            self.allow_home(&action).ok()?;
            Some(pair)
        }) else {
            return false;
        };
        let text = words(first.core);
        if text != words(second.core) {
            return false;
        }
        let room = u.room_id.as_str();
        // Only imperative forms may take this path after a pause. Check
        // the complete wording on each side before the two routed plans.
        let parsed = |core| super::local_switch::imperative(core, room);
        match (parsed(first.core), parsed(second.core)) {
            (None, None) => {}
            (Some(switch), Some(other)) => {
                return !first.interrogative
                    && !second.interrogative
                    && u.rms.is_finite()
                    && u.rms > 0.0
                    && self.paired_local_switch(u, turn, Some(other), switch);
            }
            _ => return false,
        }
        // Full words already agree. Allow a courtesy comma for the scoped
        // open question only if both original clauses independently parse.
        let query = self.router.home_state_query(turn, room);
        let polite_light = matches!(query, Some(HomeStateQuery::Light(_)))
            && text.strip_suffix(" por favor").is_some_and(|status| {
                super::named_light_status(status, room)
                    && [first.core, second.core]
                        .into_iter()
                        .all(|s| super::question(s).is_some_and(|q| words(q) == status))
            });
        let direct: Option<fn(&str) -> bool> = match turn.route {
            Route::Time(ClockQuery::Time) => Some(super::direct_time),
            Route::Weather(WeatherHorizon::Current) => Some(super::direct_weather),
            _ => None,
        };
        if let Some(check) = direct {
            let (Some(a), Some(b)) = (super::question(first.core), super::question(second.core))
            else {
                return false;
            };
            let core = words(a);
            if core != words(b) || !check(&core) {
                return false;
            }
        } else if !polite_light && (first.core.contains(',') || second.core.contains(',')) {
            return false;
        }
        let other = self.router.route(
            &u.parakeet_shadow_text,
            RouteContext {
                acoustic_wake: true,
                source_room: Some(room),
                wake_score: u.wake_score,
                rms: u.rms,
                ..Default::default()
            },
        );
        if !accepted(&other) {
            return false;
        }
        // A statement about a room is not a question. For yes/no forms
        // check both sets of original marks, including the opening ¿.
        // Both readers must resolve an identical local read, never a switch.
        if let Some(query @ HomeStateQuery::Light(_)) = query {
            let explicit = |s: &str| {
                if let Some(tail) = s.strip_prefix("¿nexa, ") {
                    // Remove only the vocative inside the original question.
                    // The grammar still requires its own final question mark.
                    super::marked_state_question(&format!("¿{tail}"), &query)
                } else {
                    after_name(s).is_some_and(|q| super::marked_state_question(q, &query))
                }
            };
            if !matches!(&query, HomeStateQuery::Light(target) if target == room)
                || self.router.home_state_query(&other, room).as_ref() != Some(&query)
                || !(polite_light
                    || super::direct_light_status(&text)
                    || super::named_light_status(&text, room)
                    || super::named_plural_status(&text, room)
                    || (explicit(&turn.decision.normalized_text) && explicit(shadow)))
            {
                return false;
            }
            turn.route = Route::HomeState(query);
            turn.decision.path = PathType::FastDomotics;
            return true;
        }
        match direct {
            Some(_) => turn.route == other.route,
            _ if let Some(command) = self.local_plan_or_color(u, turn, &first) => {
                self.local_plan_or_color(u, &other, &second) == Some(command)
            }
            _ => {
                first.switch()
                    && second.switch()
                    && turn.route == other.route
                    && turn.decision.path == PathType::FastDomotics
                    && other.decision.path == PathType::FastDomotics
                    && matches!(&turn.route, Route::Domotics(cmd)
                    if cmd.domain == Domain::Light && cmd.target.is_empty()
                        && !cmd.room_only && cmd.slots == Slots::default())
                    && self.local_light_followup(turn, first.core, room)
                    && self.local_light_followup(&other, second.core, room)
            }
        }
    }
}
