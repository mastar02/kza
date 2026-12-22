//! Two acoustic readings can corroborate a restricted live request.
//! Each turn needs its own authorization, independent of prior responses.
use crate::Brain;
use nexa_nlu::{
    grammar::{Domain, HomeStateQuery, Slots},
    normalize::{normalize_utterance, without_terminal_courtesy, words},
    router_engine::{Route, RoutedTurn, marked_state_question},
    world::{ClockQuery, WeatherHorizon},
};
use nexa_proto::v1::{AudioUtterance, PathType, TranscribeResponse};

mod direct_wish;
mod local_switch;
mod paused;

// A new wake boundary must belong to one recorded turn. A zero
// or inverted bound cannot establish that the name and action belong
// together. Use the existing multi-rate bound on either path.
pub(super) fn bounded_onset(u: &AudioUtterance) -> bool {
    u.audio_start_bound_unix_ms != 0
        && u.captured_at_unix_ms
            .checked_sub(u.audio_start_bound_unix_ms)
            .is_some_and(|age| age <= 4_000)
}

fn body(text: &str) -> Option<&str> {
    ["nexa ", "nexa, ", "nexa! ", "¡nexa! ", "nexa. "]
        .into_iter()
        .find_map(|prefix| text.strip_prefix(prefix))
}

// Reject quoted and interrogative forms even if punctuation
// would disappear in the two word lists used for corroboration.
fn imperative(input: &str) -> bool {
    let s = input.strip_prefix('¡').unwrap_or(input);
    let s = s.strip_suffix(['.', '!']).unwrap_or(s);
    !s.is_empty() && s.chars().all(|c| c.is_alphabetic() || c == ' ')
}

// Word agreement alone erases quotes and sentence boundaries. Check each
// surface before classifying the question, including the verifier's text.
fn question(input: &str) -> Option<&str> {
    let s = input.strip_prefix(['¿', '¡']).unwrap_or(input);
    let s = s.strip_suffix(['?', '.', '!']).unwrap_or(s);
    let core = without_terminal_courtesy(s);
    (!core.is_empty() && core.chars().all(|c| c.is_alphabetic() || c == ' ')).then_some(core)
}

// The general clock grammar also understands indirect speech, repeated
// names and fillers. Only a direct request qualifies on this acoustic path.
fn direct_time(input: &str) -> bool {
    let request = [
        "decime ",
        "dime ",
        "me decis ",
        "me dices ",
        "me podes decir ",
        "me podrias decir ",
        "me puedes decir ",
        "podes decirme ",
        "podrias decirme ",
        "puedes decirme ",
    ]
    .into_iter()
    .find_map(|prefix| input.strip_prefix(prefix));
    let time = request.unwrap_or(input);
    let time = time.strip_suffix(" ahora").unwrap_or(time);
    matches!(
        time,
        "que hora es" | "que hora tenes" | "que hora tenemos" | "que horas son"
    ) || (request.is_some() && time == "la hora")
}

// Only the configured current outdoor reading, never a forecast or HVAC.
fn direct_weather(input: &str) -> bool {
    matches!(
        input,
        "que temperatura hace"
            | "que temperatura hace afuera"
            | "cuantos grados hace"
            | "cuantos grados hace afuera"
    )
}

fn named_light_status(input: &str, room: &str) -> bool {
    matches!(
        input.strip_suffix(room),
        Some(
            "como esta la luz del "
                | "como esta la luz de la "
                | "como esta la luz en el "
                | "como esta la luz en la "
        )
    )
}

// The original named singular has its own lower score threshold. Plurals
// always require the unambiguous, stronger wake in both routing paths.
fn named_plural_status(input: &str, room: &str) -> bool {
    matches!(
        input.strip_suffix(room),
        Some(
            "como estan las luces del "
                | "como estan las luces de la "
                | "como estan las luces en el "
                | "como estan las luces en la "
        )
    )
}

fn direct_light_status(input: &str) -> bool {
    let status = ["decime ", "dime ", "me decis "]
        .into_iter()
        .find_map(|prefix| input.strip_prefix(prefix))
        .unwrap_or(input);
    matches!(
        status,
        "como esta la luz"
            | "como estan las luces"
            | "que brillo tiene la luz"
            | "cual es el estado de la luz"
    )
}

impl Brain {
    /// Called only after normal direct admission, confidence, signal, age
    /// and corroboration checks. Return a closed set of local routes.
    pub(super) fn restrict_multi_rate(
        &self,
        u: &AudioUtterance,
        stt: &TranscribeResponse,
        turn: &mut RoutedTurn,
    ) -> bool {
        let room = u.room_id.as_str();
        if !self
            .config
            .core
            .audio
            .multi_rate_wake
            .as_ref()
            .is_some_and(|extra| extra.room_id == room)
            || !u.follow_up_of.is_empty()
            || u.continues_segment
            || !(0.55..=1.0).contains(&u.wake_score)
            || !(0.0..=0.03).contains(&stt.no_speech_prob)
            || !(-0.50..=0.0).contains(&stt.avg_logprob)
            || !bounded_onset(u)
        {
            return false;
        }
        let shadow = normalize_utterance(&u.parakeet_shadow_text);
        let (Some(primary), Some(second)) = (body(&turn.decision.normalized_text), body(&shadow))
        else {
            return self.paired_pause(u, turn, &shadow);
        };
        let input = words(primary);
        if input != words(second) {
            return false;
        }
        if let (Some(first), Some(verified)) = (question(primary), question(second)) {
            // Preserve the original thresholds for the two established forms.
            let unique = u.uncontested_wake && !u.ambiguous_source && u.wake_score >= 0.60;
            let core = words(first);
            if matches!(turn.route, Route::Time(ClockQuery::Time)) {
                return (input == "que hora es" && u.uncontested_wake)
                    || (unique && direct_time(&core));
            }
            if unique
                && matches!(turn.route, Route::Weather(WeatherHorizon::Current))
                && direct_weather(&core)
            {
                return true;
            }
            // Only the original plain named question keeps its lower floor.
            // Match the personal form on all agreed words, before courtesy removal.
            let personal = input
                .strip_prefix("me decis ")
                .is_some_and(|status| named_light_status(status, room));
            let named = named_light_status(&input, room)
                || (unique
                    && (named_light_status(&core, room) || personal)
                    && words(verified) == core);
            if let Some(query @ HomeStateQuery::Light(target)) =
                self.router.home_state_query(turn, room).as_ref()
                && target == room
                && (named
                    || (unique
                        && (direct_light_status(&core)
                            || (named_plural_status(&core, room) && words(verified) == core)
                            || marked_state_question(primary, query))))
            {
                turn.route = Route::HomeState(query.clone());
                turn.decision.path = PathType::FastDomotics;
                return true;
            }
        }
        if let Some(command) = self.paired_light_wish(u, stt, turn, primary, second) {
            turn.route = Route::Domotics(command);
            turn.decision.path = PathType::FastDomotics;
            return true;
        }
        if let Some(switch) = local_switch::parse(primary, room) {
            let other = local_switch::parse(second, room);
            return self.paired_local_switch(u, turn, other, switch);
        }
        if let Route::Domotics(command) = &turn.route
            && command.room_only
            && (local_switch::phrasing(primary).1 || local_switch::phrasing(second).1)
        {
            // Only two literal, independently routed requests for the same
            // reviewed local plan. Word equality above loses punctuation.
            if !self.courteous_room_form(u, turn) {
                return false;
            }
            let other = self.router.route(
                &u.parakeet_shadow_text,
                nexa_nlu::router_engine::RouteContext {
                    acoustic_wake: true,
                    source_room: Some(room),
                    wake_score: u.wake_score,
                    rms: u.rms,
                    ..Default::default()
                },
            );
            return self.courteous_room_form(u, &other)
                && matches!(&other.route, Route::Domotics(agreed) if agreed == command);
        }
        if !imperative(primary) || !imperative(second) {
            return false;
        }
        let Route::Domotics(command) = &turn.route else {
            return false;
        };
        if command.domain != Domain::Light || command.room.as_deref() != Some(room) {
            return false;
        }
        if command.room_only {
            return self.room_lighting_utterance(turn) == Some(true);
        }
        // RGB also passed the existing exact, typed direct_color gate.
        if command.slots.rgb_color.is_some() {
            return super::split_light::direct_color(u, turn).as_ref() == Some(command);
        }
        if command.slots != Slots::default() || !self.local_light_followup(turn, primary, room) {
            return false;
        }
        if command.target.is_empty() && !(u.uncontested_wake && u.wake_score >= 0.60) {
            // A local noun cannot choose a room in an acoustic tie.
            turn.route = Route::RoomRequired;
            turn.decision.reason = Some(crate::events::ASK_EXPLICIT_ROOM.into());
        }
        true
    }
}
