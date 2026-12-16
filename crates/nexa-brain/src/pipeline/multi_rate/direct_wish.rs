//! An affirmative main clause with a subjunctive is not a free-standing
//! verb. Do not add these forms to the generic action vocabulary or allow
//! a missing main clause, an unresolved name or a quoted clause.
use super::{Brain, Route, RoutedTurn, local_switch};
use nexa_nlu::grammar::{Domain, HomeCommand, Operation, Slots};
use nexa_nlu::router_engine::RouteContext;
use nexa_proto::v1::{AudioUtterance, PathType, TranscribeResponse};

/// The caller has verified both initial names and equality of all words.
/// Check both surfaces before punctuation, an accent or a quote can be lost.
fn requested(input: &str) -> Option<Operation> {
    let (clause, _) = local_switch::phrasing(input);
    let request = ["quiero que ", "te pido que ", "necesito que "]
        .iter()
        .find_map(|prefix| clause.strip_prefix(prefix))?;
    let (verb, light) = request.split_once(' ')?;
    if !matches!(light, "la luz" | "las luces") {
        return None;
    }
    match verb {
        "prendas" | "prendás" | "enciendas" | "encendas" | "encendás" => Some(Operation::On),
        "apagues" | "apagués" => Some(Operation::Off),
        _ => None,
    }
}

fn unclaimed(turn: &RoutedTurn) -> bool {
    matches!(turn.route, Route::SlowLlm)
        && turn.decision.path == PathType::SlowLlm
        && turn.acceptance.accept
        && !turn.acceptance.refusal_only
        && !turn.acceptance.ring_stop
        && !turn.requires_veto
}

impl Brain {
    /// No proposal or memory supplies a room, object or polarity.
    /// The caller still enforces the end-of-speech veto and execution checks.
    pub(super) fn paired_light_wish(
        &self,
        u: &AudioUtterance,
        stt: &TranscribeResponse,
        turn: &RoutedTurn,
        primary: &str,
        second: &str,
    ) -> Option<HomeCommand> {
        let operation = requested(primary)?;
        if requested(second)? != operation
            || !unclaimed(turn)
            || !u.uncontested_wake
            || u.ambiguous_source
            || u.leading_speech_cut
            || !(0.90..=1.0).contains(&u.wake_score)
            || !(-0.35..=0.0).contains(&stt.avg_logprob)
            || !(0.0..=0.02).contains(&stt.no_speech_prob)
        {
            return None;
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
        if !unclaimed(&other) {
            return None;
        }
        let command = HomeCommand {
            domain: Domain::Light,
            operation,
            target: String::new(),
            room: Some(room.into()),
            room_only: false,
            slots: Slots::default(),
        };
        let action = self.resolve_voice_action(&command, room)?;
        (self.local_light_switch(&action, room) && self.allow_home(&action).is_ok())
            .then_some(command)
    }
}
