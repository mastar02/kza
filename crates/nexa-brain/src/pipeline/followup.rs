//! Continuations are scoped to one room, microphone epoch and audio stream.
//! A second acoustic detection can turn a natural follow-up into a Command.
//! Both paths must enforce the same limits after a direct light instruction.
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
    time::Duration,
};

use nexa_nlu::{
    grammar::{self, Domain, Operation},
    normalize::fold,
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::AudioUtterance;

use crate::Brain;

const LIGHT_WINDOW: Duration = Duration::from_secs(8);

#[derive(Debug, Default)]
pub(super) struct FollowUps(Mutex<Session>);

#[derive(Debug, Default)]
struct Session {
    generation: u64,
    rooms: HashMap<String, Window>,
}

#[derive(Debug)]
struct Window {
    capture_epoch: u64,
    expires: Duration,
    light: Option<Arc<LightTurn>>,
}

/// Only the original reply has a handle to arm this exact window. Replacing
/// or removing the map entry makes a late receipt harmless, even for reused IDs.
#[derive(Debug)]
pub(super) struct LightTurn {
    origin: String,
    completed: OnceLock<(Duration, u64)>,
}

impl LightTurn {
    pub(super) fn complete(&self, now: Duration, unix_ms: u64) {
        self.completed.get_or_init(|| (now, unix_ms));
    }
}

#[derive(Debug, Default)]
pub(super) enum Previous {
    #[default]
    None,
    General,
    // An active switch context. Absent permission means pending, unconfirmed,
    // outside the shorter limit, replayed or predating the completed reply.
    Light(Option<LightPermit>),
}

#[derive(Debug)]
pub(super) struct LightPermit {
    started: Duration,
    expires: Duration,
    started_ms: u64,
    captured_ms: u64,
}

impl Previous {
    pub(super) fn permits_light(&self, now: Duration, unix_ms: u64) -> bool {
        let Self::Light(Some(permit)) = self else {
            return false;
        };
        (permit.started..permit.expires).contains(&now)
            && unix_ms >= permit.captured_ms
            && unix_ms
                .checked_sub(permit.started_ms)
                .is_some_and(|age| Duration::from_millis(age) < LIGHT_WINDOW)
    }
}

impl FollowUps {
    fn session(&self) -> MutexGuard<'_, Session> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn generation(&self) -> u64 {
        self.session().generation
    }

    pub(super) fn disconnect(&self) {
        let mut session = self.session();
        session.generation = session.generation.wrapping_add(1);
        session.rooms.clear();
    }

    pub(super) fn open(
        &self,
        u: &AudioUtterance,
        generation: u64,
        expires: Duration,
        light: bool,
    ) -> Option<Arc<LightTurn>> {
        let mut session = self.session();
        if session.generation != generation {
            return None;
        }
        let light = light.then(|| {
            Arc::new(LightTurn {
                origin: u.utterance_id.clone(),
                completed: OnceLock::new(),
            })
        });
        session.rooms.insert(
            u.room_id.clone(),
            Window {
                capture_epoch: u.capture_epoch,
                expires,
                light: light.clone(),
            },
        );
        light
    }

    pub(super) fn close(&self, room: &str) {
        self.session().rooms.remove(room);
    }

    pub(super) fn active(&self, u: &AudioUtterance, now: Duration) -> bool {
        self.session()
            .rooms
            .get(&u.room_id)
            .is_some_and(|window| window.capture_epoch == u.capture_epoch && now < window.expires)
    }

    /// Consume a light opportunity before STT. No lock across async work, no
    /// retry on a rejected phrase, and no retroactive approval by a late TTS.
    pub(super) fn claim(&self, u: &AudioUtterance, generation: u64, now: Duration) -> Previous {
        let mut session = self.session();
        if session.generation != generation {
            return Previous::None;
        }
        let Some(window) = session.rooms.get(&u.room_id) else {
            return Previous::None;
        };
        if window.capture_epoch != u.capture_epoch || now >= window.expires {
            session.rooms.remove(&u.room_id);
            return Previous::None;
        }
        let Some(light) = &window.light else {
            return Previous::General;
        };
        let permit = light.completed.get().copied().and_then(|(start, ms)| {
            let expires = window.expires.min(start.saturating_add(LIGHT_WINDOW));
            (start <= now
                && now < expires
                && u.utterance_id != light.origin
                && u.captured_at_unix_ms > ms)
                .then_some(LightPermit {
                    started: start,
                    expires,
                    started_ms: ms,
                    captured_ms: u.captured_at_unix_ms,
                })
        });
        session.rooms.remove(&u.room_id);
        Previous::Light(permit)
    }
}

/// Require an exact imperative in the original transcript as well as the
/// accepted typed route. Do not turn a question, quote, elision or fragment
/// into an action by discarding punctuation or relying on a fuzzy match.
fn short_switch(text: &str, room: &str) -> Option<Operation> {
    let folded = fold(text.trim());
    let raw = folded.strip_prefix('¡').unwrap_or(&folded);
    let plain = raw.strip_suffix(['.', '!']).unwrap_or(raw);
    let mut tokens = plain.split_whitespace();
    let operation = match tokens.next()? {
        "prende" | "encende" | "enciende" => Operation::On,
        "apaga" => Operation::Off,
        _ => return None,
    };
    let local = |word: &str| grammar::canonical_room(word) == Some(room);
    let target: Vec<_> = tokens.collect();
    let exact = match target.as_slice() {
        ["la", "luz"] | ["las", "luces"] => true,
        ["el" | "la", name] => local(name),
        ["la", "luz", "del", name] | ["la", "luz", "de", "la", name] => local(name),
        _ => false,
    };
    exact.then_some(operation)
}

impl Brain {
    pub(super) fn local_light_followup(&self, routed: &RoutedTurn, text: &str, room: &str) -> bool {
        let Route::Domotics(command) = &routed.route else {
            return false;
        };
        routed.acceptance.accept
            && !routed.acceptance.refusal_only
            && !routed.acceptance.ring_stop
            && command.domain == Domain::Light
            && command.room.as_deref() == Some(room)
            && short_switch(text, room) == Some(command.operation)
            && self
                .resolve_voice_action(command, room)
                .is_some_and(|action| self.local_light_switch(&action, room))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_proto::v1::UtteranceKind;

    fn capture(id: &str) -> AudioUtterance {
        AudioUtterance {
            room_id: "escritorio".into(),
            utterance_id: id.into(),
            capture_epoch: 4,
            captured_at_unix_ms: 1_500,
            kind: UtteranceKind::Command.into(),
            ..Default::default()
        }
    }

    #[test]
    fn exact_local_switch_phrases_only() {
        for text in [
            "Prendé la luz.",
            "Encendé las luces",
            "enciende la luz",
            "¡Prendé el escritorio!",
            "Prende la luz del escritorio",
        ] {
            assert_eq!(
                short_switch(text, "escritorio"),
                Some(Operation::On),
                "{text}"
            );
        }
        assert_eq!(
            short_switch("Apagá la luz de la cocina", "cocina"),
            Some(Operation::Off)
        );
        for text in [
            "Prendé el escritorio",
            "Prendé la luz del escritorio",
            "ahora prendé la luz",
            "apagalo",
            "aprende la luz",
            "¿Prendé la luz?",
            "apaga la luz?",
            "prendé la luz del hall",
            "apagá la luz y la tele",
            "no prendas la luz",
            "prendé la luz al 20",
            "si apaga la luz",
            "apaga el aire",
            "apagá la",
            "Nexa prende la luz",
            "«prendé la luz»",
            "se prende la luz",
            "prendé el grupo",
        ] {
            assert_eq!(short_switch(text, "living"), None, "{text}");
        }
    }

    #[test]
    fn only_the_next_capture_can_use_a_completed_turn_before_both_deadlines() {
        let windows = FollowUps::default();
        let origin = capture("one");
        let open = || windows.open(&origin, 0, Duration::from_secs(30), true);
        let when = Duration::from_secs(1);
        let light = open().unwrap();
        light.complete(when, 1_000);
        light.complete(when + Duration::from_secs(5), 6_000);
        let mut next = capture("two");
        next.room_id = "hall".into();
        assert!(matches!(windows.claim(&next, 0, when), Previous::None));
        next.room_id = "escritorio".into();
        let permit = windows.claim(&next, 0, when);
        assert!(permit.permits_light(Duration::from_millis(8999), 8999));
        assert!(!permit.permits_light(Duration::from_secs(9), 8999));
        assert!(!permit.permits_light(when, 9000));
        assert!(!permit.permits_light(when, 999));
        assert!(!permit.permits_light(when, 1_499));
        assert!(!permit.permits_light(Duration::ZERO, 1_500));
        assert!(matches!(windows.claim(&next, 0, when), Previous::None));
        for change in ["replay", "wrong-epoch", "early", "pending", "late"] {
            let light = open().unwrap();
            let mut candidate = next.clone();
            let mut at = when;
            match change {
                "replay" => candidate.utterance_id = origin.utterance_id.clone(),
                "wrong-epoch" => candidate.capture_epoch += 1,
                "early" => candidate.captured_at_unix_ms = 999,
                "late" => at += LIGHT_WINDOW,
                _ => {}
            }
            if change != "pending" {
                light.complete(when, 1_000);
            }
            let rejected = windows.claim(&candidate, 0, at);
            light.complete(when, 1_000);
            assert!(!rejected.permits_light(when, 1500), "{change}");
            assert!(matches!(windows.claim(&next, 0, when), Previous::None));
        }
    }

    #[test]
    fn queued_expired_or_restarted_captures_have_no_followup_context() {
        let windows = FollowUps::default();
        let origin = capture("one");
        for switch in [false, true] {
            for restarted in [false, true] {
                let mut next = capture("two");
                next.kind = UtteranceKind::FollowUp.into();
                windows.open(&origin, 0, Duration::from_secs(2), switch);
                assert!(windows.active(&next, Duration::from_secs(1)));
                let mut now = Duration::from_secs(2);
                if restarted {
                    next.capture_epoch += 1;
                    now = Duration::from_secs(1);
                }
                assert!(matches!(windows.claim(&next, 0, now), Previous::None));
                assert!(!windows.active(&origin, Duration::from_secs(1)));
            }
        }
    }

    #[test]
    fn disconnect_replacement_or_shorter_configured_window_cannot_revive_a_light_turn() {
        let windows = FollowUps::default();
        let origin = capture("one");
        let next = capture("two");
        let open = |gen_id| windows.open(&origin, gen_id, Duration::from_secs(2), true);
        let when = Duration::from_secs(1);
        let stale = open(0).unwrap();
        windows.disconnect();
        assert!(open(0).is_none());
        let replaced = open(1).unwrap();
        stale.complete(when, 1_000);
        assert!(!windows.claim(&next, 1, when).permits_light(when, 1500));
        let _new = open(1).unwrap();
        replaced.complete(when, 1_000);
        assert!(!windows.claim(&next, 1, when).permits_light(when, 1500));
        let current = open(1).unwrap();
        current.complete(when, 1_000);
        assert!(matches!(windows.claim(&next, 0, when), Previous::None));
        let ready = windows.claim(&next, 1, when);
        assert!(ready.permits_light(when, 1500));
        assert!(!ready.permits_light(Duration::from_secs(2), 2000));
    }
}
