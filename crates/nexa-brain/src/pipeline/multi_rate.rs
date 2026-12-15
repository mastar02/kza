//! A second acoustic view is a distinct, restricted live command. It cannot
//! borrow permissions from a listener, a conversation or a prior response.
use crate::Brain;
use nexa_nlu::{
    grammar::{Domain, HomeStateQuery, Slots},
    normalize::{normalize_utterance, words},
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::{AudioUtterance, PathType, TranscribeResponse};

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
            || u.audio_start_bound_unix_ms == 0
            || !u
                .captured_at_unix_ms
                .checked_sub(u.audio_start_bound_unix_ms)
                .is_some_and(|age| age <= 4_000)
        {
            return false;
        }
        let shadow = normalize_utterance(&u.parakeet_shadow_text);
        let (Some(primary), Some(second)) = (body(&turn.decision.normalized_text), body(&shadow))
        else {
            return false;
        };
        let input = words(primary);
        if input != words(second) {
            return false;
        }
        if input == "que hora es" {
            return u.uncontested_wake && matches!(turn.route, Route::Time(_));
        }
        if matches!(
            input.strip_suffix(room),
            Some(
                "como esta la luz del "
                    | "como esta la luz de la "
                    | "como esta la luz en el "
                    | "como esta la luz en la "
            )
        ) && let Some(HomeStateQuery::Light(target)) = self.router.home_state_query(turn, room)
            && target == room
        {
            turn.route = Route::HomeState(HomeStateQuery::Light(target));
            turn.decision.path = PathType::FastDomotics;
            return true;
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
