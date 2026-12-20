//! A pause after the exact name, or a single pair of marks around the
//! complete request. These surfaces used to fail before either grammatical
//! check. Never strip arbitrary punctuation from a verifier's proposal.
use super::{
    Brain, ClockQuery, Domain, HomeStateQuery, PathType, Route, RoutedTurn, Slots, WeatherHorizon,
    body, words,
};
use nexa_nlu::router_engine::RouteContext;
use nexa_proto::v1::AudioUtterance;

#[derive(Debug, PartialEq, Eq)]
struct Clause<'a> {
    core: &'a str,
    interrogative: bool,
}

fn clause(text: &str) -> Option<Clause<'_>> {
    let outer = text
        .strip_prefix("¿nexa, ")
        .map(|s| (s, '?'))
        .or_else(|| text.strip_prefix("¡nexa, ").map(|s| (s, '!')));
    let (core, interrogative) = if let Some((s, end)) = outer {
        (s.strip_suffix(end)?, end == '?')
    } else {
        let s = ["nexa… ", "nexa... ", "nexa? ", "¿nexa? "]
            .iter()
            .find_map(|prefix| text.strip_prefix(prefix))
            .or_else(|| body(text))?;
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
    (!core.is_empty() && core.trim() == core && core.chars().all(|c| c.is_alphabetic() || c == ' '))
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

fn accepted(turn: &RoutedTurn) -> bool {
    turn.acceptance.accept
        && !turn.acceptance.refusal_only
        && !turn.acceptance.ring_stop
        && !turn.requires_veto
}

impl Brain {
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
        let (Some(first), Some(second)) = (clause(&turn.decision.normalized_text), clause(shadow))
        else {
            return false;
        };
        let text = words(first.core);
        if text != words(second.core) {
            return false;
        }
        let room = u.room_id.as_str();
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
        match text.as_str() {
            "que hora es" => {
                matches!(turn.route, Route::Time(ClockQuery::Time)) && turn.route == other.route
            }
            "que temperatura hace" => {
                matches!(turn.route, Route::Weather(WeatherHorizon::Current))
                    && turn.route == other.route
            }
            "como esta la luz" | "como esta la luz del escritorio" => {
                let Some(query @ HomeStateQuery::Light(_)) =
                    self.router.home_state_query(turn, room)
                else {
                    return false;
                };
                if !matches!(&query, HomeStateQuery::Light(target) if target == room)
                    || self.router.home_state_query(&other, room).as_ref() != Some(&query)
                {
                    return false;
                }
                turn.route = Route::HomeState(query);
                turn.decision.path = PathType::FastDomotics;
                true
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
