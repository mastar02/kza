//! Pure NLU routing. The caller owns admission, execution and data acquisition.

use nexa_proto::v1::PathType;

use crate::gate::{
    AcceptanceDecision, CommandAcceptanceGate, EarconSettings, Evidence, GateContext, GateReason,
    GateSettings, should_play_earcon,
};
use crate::grammar::{self, Domain, GrammarMatch, HomeCommand};
use crate::household::{
    HouseholdFamily, HouseholdIntent, HouseholdIntentClassifier, HouseholdIntentSettings,
    HouseholdOperation,
};
use crate::normalize::{
    fold, normalize_utterance, strip_normalized_head, without_terminal_courtesy, words,
};
use crate::world::{self, ClockQuery, WeatherHorizon};

mod modal_state;
pub use modal_state::IndirectLightForm;

const MAX_UTTERANCE_BYTES: usize = 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteDecision {
    pub path: PathType,
    pub normalized_text: String,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RouterSettings {
    pub gate: GateSettings,
    pub household: HouseholdIntentSettings,
    pub earcon: EarconSettings,
    /// Wake aliases stripped for commands without imposing a transcript wake.
    pub wake_words: Vec<String>,
    pub indoor_rooms: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RouteContext<'a> {
    pub gate: GateContext,
    pub source_room: Option<&'a str>,
    pub acoustic_wake: bool,
    /// Includes ambient strictness, textual wakes and captures without their own wake.
    pub tv_signal: bool,
    pub wake_score: f32,
    pub rms: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Route {
    Rejected,
    RefusalOnly,
    Household(HouseholdIntent),
    Compound(HouseholdIntent),
    Domotics(HomeCommand),
    HomeState(grammar::HomeStateQuery),
    HomeClarification(grammar::HomeClarification),
    RoomRequired,
    Media(HomeCommand),
    Time(ClockQuery),
    Weather(WeatherHorizon),
    SlowLlm,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoutedTurn {
    pub decision: RouteDecision,
    pub route: Route,
    pub acceptance: AcceptanceDecision,
    /// Positive local classification still requires a veto before dispatch when set.
    pub requires_veto: bool,
    pub earcon_eligible: bool,
}

#[derive(Debug, Clone)]
pub struct RouterEngine {
    gate: CommandAcceptanceGate,
    household: HouseholdIntentClassifier,
    earcon: EarconSettings,
    wakes: Vec<String>,
    indoor_rooms: Vec<String>,
}

impl Default for RouterEngine {
    fn default() -> Self {
        Self::new(RouterSettings::default())
    }
}

// Whisper sometimes spells an acoustic "Nexa," as "Next up,". "next" is
// already a wake spelling. Do not add this phrase to the global wake words.
const SPLIT_WAKE: &str = "next up, ";

fn scoped_device(plain: &str) -> Option<(&str, &'static str)> {
    let (prefix, target) = plain.rsplit_once(' ')?;
    let room = grammar::canonical_room(target)?;
    let device = [" del", " de la", " de el", " en el", " en la", " de", " en"]
        .iter()
        .find_map(|prep| prefix.strip_suffix(prep))?;
    Some((device, room))
}

/// Check a normalized, already parsed yes/no question without its addressee.
/// "Está prendida la luz..." can also be a statement. Require both Spanish
/// question marks, one complete local clause and the same explicit room.
#[must_use]
pub fn marked_state_question(text: &str, query: &grammar::HomeStateQuery) -> bool {
    let Some(body) = text.strip_prefix('¿').and_then(|s| s.strip_suffix('?')) else {
        return false;
    };
    if !body.chars().all(|c| c.is_alphabetic() || c == ' ') {
        return false;
    }
    let plain = words(body);
    let Some((first, tail)) = plain.split_once(' ') else {
        return false;
    };
    let (subject, verb, state) = if matches!(first, "esta" | "estan") {
        let Some((state, subject)) = tail.split_once(' ') else {
            return false;
        };
        (subject, first, state)
    } else {
        let Some((head, state)) = plain.rsplit_once(' ') else {
            return false;
        };
        let Some((subject, verb)) = head.rsplit_once(' ') else {
            return false;
        };
        (subject, verb, state)
    };
    let Some((device, room)) = scoped_device(subject) else {
        return false;
    };
    match query {
        grammar::HomeStateQuery::Light(r) if r == room => matches!(
            (device, verb, state),
            ("la luz", "esta", "prendida" | "encendida" | "apagada")
                | (
                    "las luces",
                    "estan",
                    "prendidas" | "encendidas" | "apagadas"
                )
        ),
        grammar::HomeStateQuery::Climate(r) if r == room => matches!(
            (device, verb, state),
            ("el aire", "esta", "prendido" | "encendido" | "apagado")
        ),
        _ => false,
    }
}

fn explicitly_scoped_home(body: &str) -> Option<HomeCommand> {
    // No microphone fallback for an ambiguous spelling.
    let GrammarMatch::Command(cmd) = grammar::parse_core(body, None) else {
        return None;
    };
    let scoped = match cmd.domain {
        Domain::Light | Domain::Climate => cmd.room.is_some(),
        Domain::Scene => cmd
            .target
            .split_whitespace()
            .last()
            .and_then(grammar::canonical_room)
            .is_some(),
        _ => false,
    };
    scoped.then_some(cmd)
}

/// Courtesy and a reference to the present are meaningful for the local
/// clock only. Never pass the shortened text on to the device parser.
fn current_time_request(raw: &str) -> bool {
    let body = [
        "porfa… ",
        "por favor… ",
        "por favor, ",
        "porfa, ",
        "por favor ",
        "porfa ",
        "si sos tan amable, ",
    ]
    .into_iter()
    .find_map(|head| raw.strip_prefix(head))
    .unwrap_or(raw);
    let body = body
        .strip_suffix(" gracias.")
        .or_else(|| body.strip_suffix(" gracias"))
        .filter(|s| s.ends_with('?'))
        .unwrap_or(body);
    let question = body.ends_with('?');
    if body.starts_with('¿') && !question {
        return false;
    }
    let body = body.strip_prefix('¿').unwrap_or(body);
    let plain = fold(without_terminal_courtesy(
        body.strip_suffix(['?', '.']).unwrap_or(body),
    ));
    let core = plain.as_str();
    if question
        && matches!(
            core,
            "tenes hora, por casualidad"
                | "tenes hora por casualidad"
                | "tenes la hora, por casualidad"
                | "tenes la hora por casualidad"
                | "me haces la gauchada de decirme la hora"
                | "me harias la gauchada de decirme la hora"
                | "me haces el favor de decirme la hora"
                | "podes decirme que hora es"
                | "me podes decir que hora es"
                | "me podrias decir que hora es"
                | "podrias decirme que hora es"
        )
    {
        return true;
    }
    matches!(
        core,
        "decime la hora"
            | "decime que hora es"
            | "me das la hora de ahora"
            | "me pasas la hora de ahora"
            | "que hora es exactamente"
            | "que hora es justo ahora"
            | "que hora es en este instante"
            | "que hora es en este momento"
    )
}

impl RouterEngine {
    /// Prepare the rule tables before the first transcript arrives.
    pub fn new(mut settings: RouterSettings) -> Self {
        grammar::prepare_patterns();
        HouseholdIntentClassifier::prepare();
        world::prepare_patterns();
        let mut wakes: Vec<_> = settings
            .wake_words
            .iter()
            .chain(&settings.household.wake_words)
            .chain(&settings.gate.wake_words)
            .map(|word| words(word))
            .filter(|word| !word.is_empty())
            .collect();
        wakes.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        wakes.dedup();
        settings.household.wake_words.clone_from(&wakes);
        Self {
            gate: CommandAcceptanceGate::new(settings.gate),
            household: HouseholdIntentClassifier::new(settings.household),
            earcon: settings.earcon,
            wakes,
            indoor_rooms: settings
                .indoor_rooms
                .iter()
                .map(|room| words(room))
                .collect(),
        }
    }

    /// Keep the admission checks of the original route, then resolve a status
    /// request before any generative fallback gets a chance to propose an action.
    pub fn home_state_query(
        &self,
        turn: &RoutedTurn,
        source_room: &str,
    ) -> Option<grammar::HomeStateQuery> {
        if let Route::HomeState(query) = &turn.route {
            return Some(query.clone());
        }
        // The ordinary query grammar also recognizes "me decís si".
        // An indirect request must wait for the stricter evidence checks.
        if !matches!(turn.route, Route::SlowLlm | Route::Weather(_))
            || self.indirect_light_request(turn)
        {
            return None;
        }
        let core = strip_normalized_head(&turn.decision.normalized_text, &self.wakes);
        // The shared normalizer deliberately preserves a final question mark.
        // Only here, on the read-only path, accept one courtesy inside it.
        let query = core
            .strip_suffix('?')
            .filter(|s| !s.ends_with(['.', '!']))
            .and_then(|s| {
                let without = without_terminal_courtesy(s);
                (without.len() < s.len()).then_some(without)
            })
            .filter(|s| {
                let body = s.strip_prefix('¿').unwrap_or(s);
                !body.is_empty() && body.chars().all(|c| c.is_alphabetic() || c == ' ')
            })
            .unwrap_or(&core);
        grammar::parse_state_query(
            query,
            source_room,
            matches!(turn.route, Route::Weather(WeatherHorizon::Indoor)),
        )
    }

    /// This narrow exception to the conditional gate has one permissible
    /// answer source. A missing or conflicting second reading can bar the
    /// answer, but cannot turn it back into an ordinary chat question.
    pub fn indirect_light_request(&self, turn: &RoutedTurn) -> bool {
        self.indirect_light_form(turn).is_some()
    }

    /// Only the previously supported modal forms can keep a follow-up window.
    pub fn indirect_light_form(&self, turn: &RoutedTurn) -> Option<IndirectLightForm> {
        let text = &turn.decision.normalized_text;
        if !matches!(turn.route, Route::SlowLlm) || !text.contains(" si ") {
            return None;
        }
        self.indirect_light(text).map(|(_, _, form)| form)
    }

    /// Last read-only resolution for an already admitted ordinary turn.
    /// Keep this separate from route(), recovery and unnamed state queries.
    pub fn requested_local_read(
        &self,
        turn: &RoutedTurn,
        verifier: &str,
    ) -> Option<(PathType, Route)> {
        if !matches!(turn.route, Route::SlowLlm)
            || !turn.acceptance.accept
            || turn.acceptance.ring_stop
            || turn.acceptance.refusal_only
            || turn.requires_veto
            || self.home_state_query(turn, "").is_some()
        {
            return None;
        }
        let primary = &turn.decision.normalized_text;
        let read = self.read_request_surface(primary)?;
        if !verifier.is_empty() {
            // Agreement after folding cannot rule out a quote or a split clause.
            let other = normalize_utterance(verifier);
            if words(primary) != words(&other) || self.read_request_surface(&other)? != read {
                return None;
            }
        }
        Some(read)
    }

    fn read_request_surface(&self, text: &str) -> Option<(PathType, Route)> {
        let raw = modal_state::addressed(text)?;
        if current_time_request(raw) {
            return Some((PathType::FastTime, Route::Time(ClockQuery::Time)));
        }
        if raw.contains(" si ")
            && let Some((_, query, _)) = self.indirect_light(text)
        {
            return Some((PathType::FastDomotics, Route::HomeState(query)));
        }
        let (body, question) = modal_state::body(raw)?;
        let plain = fold(body);
        // Without a question mark, "tenés hora" could be a statement.
        if (question
            && matches!(
                plain.as_str(),
                "tenes hora"
                    | "tenes la hora"
                    | "que hora es"
                    | "que hora tenes"
                    | "que hora tenemos"
                    | "que horas son"
            ))
            || matches!(plain.as_str(), "me das la hora" | "me pasas la hora")
        {
            return Some((PathType::FastTime, Route::Time(ClockQuery::Time)));
        }
        let core = modal_state::HEADS
            .into_iter()
            .find_map(|head| plain.strip_prefix(head)?.strip_prefix(' '))?;
        let (device, room) = scoped_device(core)?;
        if !matches!(device, "como esta la luz" | "como estan las luces")
            || core.split_whitespace().next_back()? != room
            || !self
                .indoor_rooms
                .iter()
                .any(|configured| configured == room)
        {
            return None;
        }
        // Parse the intact question, without a microphone as implicit target.
        match grammar::parse_state_query(core, "", false)? {
            grammar::HomeStateQuery::Light(target) if target == room => Some((
                PathType::FastDomotics,
                Route::HomeState(grammar::HomeStateQuery::Light(target)),
            )),
            _ => None,
        }
    }

    /// Only an already rejected direct prohibition can receive the
    /// no-change notice. It must never produce a HomeCommand.
    pub fn rejected_light_switch(&self, turn: &RoutedTurn) -> bool {
        matches!(turn.route, Route::Rejected)
            && turn.acceptance.reason == GateReason::NonImmediate(grammar::GrammarBlock::Negation)
            && grammar::negative_light_switch(&strip_normalized_head(
                &turn.decision.normalized_text,
                &self.wakes,
            ))
    }

    /// Narrow an already gated turn after two microphones overlap. Re-parse
    /// without a source-room default. This path must never invoke the LLM.
    pub fn restrict_recovered_home(&self, turn: &mut RoutedTurn) -> bool {
        use grammar::HomeStateQuery::{Clarify, Climate, Light, RoomTemperature};
        if !turn.acceptance.accept
            || turn.requires_veto
            || turn.acceptance.ring_stop
            || turn.acceptance.refusal_only
            || words(&turn.decision.normalized_text)
                .split_whitespace()
                .next()
                != Some("nexa")
        {
            return false;
        }
        let core = strip_normalized_head(&turn.decision.normalized_text, &self.wakes);
        let route = match &turn.route {
            Route::Domotics(cmd)
                if matches!(cmd.domain, Domain::Light | Domain::Climate | Domain::Scene) =>
            {
                // Require an actual action verb. Do not recover inferred
                // "aprende" elisions, fragments or multiple spoken locations.
                let plain = words(&core);
                let mut tokens = plain.split_whitespace().peekable();
                if tokens
                    .peek()
                    .is_some_and(|word| grammar::addressed_modal(word))
                {
                    tokens.next();
                }
                if tokens.next().and_then(grammar::action).is_none()
                    || tokens
                        .clone()
                        .any(|t| matches!(t, "no" | "y" | "o" | "tambien"))
                {
                    return false;
                }
                let mut rooms = tokens.filter_map(grammar::canonical_room);
                let room = rooms.next();
                if rooms.next().is_some() {
                    return false;
                }
                match explicitly_scoped_home(&core) {
                    Some(mut parsed) if &parsed == cmd && room.is_some() => {
                        if cmd.domain == Domain::Scene {
                            let qualified = grammar::split_scene_qualifier(&cmd.target)
                                .is_some_and(|(name, alias)| {
                                    !name.is_empty()
                                        && !cmd.target.starts_with("general ")
                                        && grammar::canonical_room(alias) == room
                                });
                            if qualified {
                                parsed.room = room.map(str::to_owned);
                            }
                        }
                        if parsed.room.as_deref() == room {
                            Route::Domotics(parsed)
                        } else {
                            Route::RoomRequired
                        }
                    }
                    _ => Route::RoomRequired,
                }
            }
            Route::SlowLlm | Route::Weather(WeatherHorizon::Indoor) => {
                match self.home_state_query(turn, "") {
                    Some(Clarify) => Route::RoomRequired,
                    Some(Light(ref room) | Climate(ref room) | RoomTemperature(ref room))
                        if room.is_empty() =>
                    {
                        Route::RoomRequired
                    }
                    Some(query) => Route::HomeState(query),
                    None => return false,
                }
            }
            _ => return false,
        };
        turn.route = route;
        turn.decision.path = PathType::FastDomotics;
        turn.decision.reason = Some("recovered_room".into());
        true
    }

    /// Apply speech restrictions even if only the downstream model suggests a device.
    pub fn inferred_action_limit(&self, text: &str) -> grammar::InferredActionLimit {
        grammar::inferred_action_limit(text, &self.wakes)
    }

    /// Independent evidence for a model proposal. The caller still needs to
    /// resolve the exact device and compare the complete typed operation.
    pub fn inferred_home_command(
        &self,
        text: &str,
        source_room: &str,
    ) -> Option<grammar::HomeCommand> {
        grammar::inferred_home_command(text, &self.wakes, source_room)
    }

    /// An acoustic hit can arrive after the recognizer has dropped the name.
    /// Only exact, single-room questions qualify. In particular, a statement
    /// about a device, an instruction or an unknown prefix must not qualify.
    pub fn explicit_state_question(&self, turn: &RoutedTurn) -> Option<grammar::HomeStateQuery> {
        if !turn.acceptance.accept
            || turn.requires_veto
            || turn.acceptance.ring_stop
            || turn.acceptance.refusal_only
            || !matches!(
                turn.route,
                Route::SlowLlm | Route::Weather(WeatherHorizon::Indoor)
            )
        {
            return None;
        }
        let question = self.home_state_query(turn, "")?;
        if marked_state_question(&turn.decision.normalized_text, &question) {
            return Some(question);
        }
        let plain = words(&turn.decision.normalized_text);
        let (device, room) = scoped_device(&plain)?;
        let valid = match &question {
            grammar::HomeStateQuery::Light(r) => {
                r == room
                    && matches!(
                        device,
                        "como esta la luz" | "como estan las luces" | "que brillo tiene la luz"
                    )
            }
            grammar::HomeStateQuery::Climate(r) => {
                r == room
                    && matches!(
                        device,
                        "como esta el aire"
                            | "en que modo esta el aire"
                            | "a que temperatura esta el aire"
                    )
            }
            grammar::HomeStateQuery::RoomTemperature(r) => {
                r == room && device == "que temperatura hay"
            }
            grammar::HomeStateQuery::Clarify => false,
        };
        valid.then_some(question)
    }

    /// Classify a full turn. Only the minimum evidence for the selected path is returned.
    pub fn route(&self, text: &str, context: RouteContext<'_>) -> RoutedTurn {
        if text.len() > MAX_UTTERANCE_BYTES {
            let reason = GateReason::UtteranceTooLong;
            return RoutedTurn {
                decision: RouteDecision {
                    path: PathType::Rejected,
                    normalized_text: String::new(),
                    reason: Some(reason.code().into()),
                },
                route: Route::Rejected,
                acceptance: AcceptanceDecision {
                    accept: false,
                    reason,
                    confidence: context.gate.confidence,
                    would_reject: Vec::new(),
                    ring_stop: false,
                    refusal_only: false,
                },
                requires_veto: false,
                earcon_eligible: false,
            };
        }
        let normalized_text = normalize_utterance(text);
        let core = strip_normalized_head(&normalized_text, &self.wakes);
        let claim = self.household.classify_in_room(text, context.source_room);
        let routine_read = (claim.is_none()
            || claim.as_ref().is_some_and(|i| {
                i.family == HouseholdFamily::Routine && i.operation == HouseholdOperation::Query
            }))
        .then(|| self.household.routine_read(&core))
        .flatten();
        let known_routine_read = routine_read.is_some();
        let claim = routine_read.or(claim);
        let ring_stop = if context.gate.ring_stop_open && claim.is_none() {
            self.household.ring_stop(text)
        } else {
            None
        };
        let clock = claim
            .is_none()
            .then(|| world::parse_clock_query(text, &self.wakes))
            .flatten();
        let weather = (claim.is_none() && clock.is_none())
            .then(|| world::parse_weather_query(&core, &self.indoor_rooms))
            .flatten();
        let mut acceptance = self.gate.evaluate_with_evidence(
            text,
            &core,
            context.gate,
            Evidence {
                claim: claim.as_ref(),
                read_only: clock.is_some() || weather.is_some() || known_routine_read,
                ring_stop: ring_stop.is_some(),
            },
        );
        let weak_wake = !context.acoustic_wake || context.tv_signal;
        // Only a complete, explicitly addressed question can bind this "si".
        // Recheck the entire transcript (including prompt, wake and confidence)
        // with just its status predicate as the read-only grammar evidence.
        let indirect = if acceptance.reason
            == GateReason::NonImmediate(grammar::GrammarBlock::Conditional)
            && !weak_wake
            && context.wake_score > 0.0
            && context.wake_score <= 1.0
            && context.source_room.is_some_and(|room| !room.is_empty())
            && !context.gate.ring_stop_open
            && !context.gate.reply_to_deferred_routine
            && claim.is_none()
            && clock.is_none()
            && weather.is_none()
            && let Some((predicate, _, _)) = self.indirect_light(&normalized_text)
        {
            acceptance = self.gate.evaluate_with_evidence(
                text,
                predicate,
                context.gate,
                Evidence {
                    read_only: true,
                    ..Default::default()
                },
            );
            true
        } else {
            false
        };
        let (path, route, reason, requires_veto) = if !acceptance.accept {
            (
                PathType::Rejected,
                Route::Rejected,
                Some(acceptance.reason.code()),
                false,
            )
        } else if acceptance.refusal_only {
            (
                PathType::FastHousehold,
                Route::RefusalOnly,
                Some("non_immediate:deferred"),
                false,
            )
        } else if indirect {
            // Keep the same late, named-read evidence checks as "cómo está".
            // Never route the isolated predicate as a command or an early read.
            (PathType::SlowLlm, Route::SlowLlm, None, false)
        } else if normalized_text.strip_prefix("nexus").is_some_and(|tail| {
            // A similar name is neither a wake alias nor authority for the
            // conversational model to reinterpret a complete device command.
            let body = tail.trim_start_matches([' ', ',', '.', '!']);
            body.len() != tail.len()
                && matches!(
                    grammar::parse_core(body, context.source_room),
                    GrammarMatch::Command(_)
                )
        }) {
            (
                PathType::Rejected,
                Route::Rejected,
                Some("ambiguous_wake"),
                false,
            )
        } else if let Some(body) = normalized_text.strip_prefix(SPLIT_WAKE) {
            // Keep the ordinary gate above. Never ask a generative model to
            // guess a command, target or room from this English phrase.
            let reject = (
                PathType::Rejected,
                Route::Rejected,
                Some("ambiguous_wake"),
                false,
            );
            if weak_wake
                || !context.wake_score.is_finite()
                || context.wake_score <= 0.0
                || context.wake_score > 1.0
                || claim.is_some()
                || ring_stop.is_some()
            {
                reject
            } else if let Some(query) = grammar::parse_state_query(body, "", false) {
                // Carry a read-only route all the way to brain. A missing or
                // ambiguous location must not disclose the microphone room.
                match &query {
                    grammar::HomeStateQuery::Light(room)
                    | grammar::HomeStateQuery::Climate(room)
                        if !room.is_empty() =>
                    {
                        (PathType::FastDomotics, Route::HomeState(query), None, false)
                    }
                    _ => reject,
                }
            } else if let Some(command) = explicitly_scoped_home(body) {
                (
                    PathType::FastDomotics,
                    Route::Domotics(command),
                    None,
                    false,
                )
            } else {
                reject
            }
        } else if let Some(intent) = claim.or(ring_stop) {
            let veto = if known_routine_read || intent.integration_query() {
                weak_wake
            } else {
                self.household
                    .requires_veto(text, context.acoustic_wake, context.tv_signal)
            };
            let reason = intent.reason;
            if intent.family == HouseholdFamily::Compound
                && intent.operation == HouseholdOperation::Execute
            {
                (PathType::Compound, Route::Compound(intent), reason, veto)
            } else {
                (
                    PathType::FastHousehold,
                    Route::Household(intent),
                    reason,
                    veto,
                )
            }
        } else if let Some(query) = clock {
            (PathType::FastTime, Route::Time(query), None, weak_wake)
        } else if let Some(query) = weather {
            (
                PathType::FastWeather,
                Route::Weather(query),
                None,
                weak_wake,
            )
        } else {
            match grammar::parse_core(&core, context.source_room) {
                GrammarMatch::Command(cmd) if cmd.domain == Domain::MediaPlayer => {
                    (PathType::FastHousehold, Route::Media(cmd), None, weak_wake)
                }
                GrammarMatch::Command(cmd) => (
                    PathType::FastDomotics,
                    Route::Domotics(cmd),
                    None,
                    weak_wake,
                ),
                GrammarMatch::Blocked(grammar::GrammarBlock::Information) => {
                    (PathType::SlowLlm, Route::SlowLlm, None, false)
                }
                GrammarMatch::Blocked(block @ grammar::GrammarBlock::Clarify(prompt)) => (
                    PathType::FastDomotics,
                    Route::HomeClarification(prompt),
                    Some(block.code()),
                    weak_wake,
                ),
                GrammarMatch::Blocked(block) => (
                    PathType::Rejected,
                    Route::Rejected,
                    Some(block.code()),
                    false,
                ),
                GrammarMatch::Unclaimed => (PathType::SlowLlm, Route::SlowLlm, None, false),
            }
        };
        let earcon_eligible = path == PathType::Rejected
            && reason.is_some_and(|reason| {
                should_play_earcon(reason, context.wake_score, context.rms, &self.earcon)
            });
        RoutedTurn {
            decision: RouteDecision {
                path,
                normalized_text,
                reason: reason.map(str::to_owned),
            },
            route,
            acceptance,
            requires_veto,
            earcon_eligible,
        }
    }
}
