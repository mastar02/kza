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
use nexa_proto::v1::{AudioUtterance, UtteranceKind};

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
    origin: String,
    capture_epoch: u64,
    expires: Duration,
    kind: WindowKind,
}

#[derive(Debug)]
pub(super) enum WindowKind {
    General,
    AdjustedLight(Arc<LightTurn>),
    Switch(Arc<LightTurn>),
}

impl WindowKind {
    pub(super) fn switch() -> Self {
        Self::Switch(Arc::default())
    }

    pub(super) fn adjusted_light() -> Self {
        Self::AdjustedLight(Arc::default())
    }
}

impl Window {
    fn matches(&self, u: &AudioUtterance, now: Duration) -> bool {
        now < self.expires
            && u.capture_epoch == self.capture_epoch
            && !u.utterance_id.is_empty()
            && u.utterance_id != self.origin
            && !self.origin.is_empty()
            && u.follow_up_of == self.origin
            && matches!(u.kind(), UtteranceKind::Command | UtteranceKind::FollowUp)
    }
}

/// Only the original reply has a handle to arm this exact window. Replacing
/// or removing the map entry makes a late receipt harmless, even for reused IDs.
#[derive(Debug, Default)]
pub(super) struct LightTurn {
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
    General {
        expires: Duration,
    },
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
    /// A literal vocative can be inside a native continuation even without
    /// a new acoustic wake. It grants nothing. Require the entire clip to
    /// follow the confirmed reply, then reuse the one-shot local permit.
    pub(super) fn addressed_light<'a>(&self, u: &AudioUtterance, text: &'a str) -> Option<&'a str> {
        let Self::Light(Some(permit)) = self else {
            return None;
        };
        if u.kind() != UtteranceKind::FollowUp
            || u.wake_score != 0.0
            || u.uncontested_wake
            || u.ambiguous_source
            || u.continues_segment
            || u.leading_speech_cut
            || u.audio_start_bound_unix_ms <= permit.started_ms
            || u.audio_start_bound_unix_ms > permit.captured_ms
        {
            return None;
        }
        let body = named_light_body(text, &u.room_id)?;
        let shadow = &u.parakeet_shadow_text;
        // Word agreement alone would lose a question or quotation mark.
        if !shadow.is_empty() {
            named_light_body(shadow, &u.room_id)?;
        }
        Some(body)
    }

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
        kind: WindowKind,
    ) -> Option<Arc<LightTurn>> {
        let mut session = self.session();
        if session.generation != generation {
            return None;
        }
        let light = match &kind {
            WindowKind::Switch(handle) | WindowKind::AdjustedLight(handle) => {
                Some(Arc::clone(handle))
            }
            _ => None,
        };
        session.rooms.insert(
            u.room_id.clone(),
            Window {
                origin: u.utterance_id.clone(),
                capture_epoch: u.capture_epoch,
                expires,
                kind,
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
            .is_some_and(|window| window.matches(u, now))
    }

    /// Consume either kind of opportunity before STT, including when a new
    /// wake supersedes the parent but fails verification. Match the acoustic
    /// parent again after queueing. A missing/dropped wake cannot lend its
    /// predecessor's permission, even within the same microphone epoch.
    pub(super) fn claim(&self, u: &AudioUtterance, generation: u64, now: Duration) -> Previous {
        let mut session = self.session();
        if session.generation != generation {
            return Previous::None;
        }
        let Some(window) = session.rooms.remove(&u.room_id) else {
            return Previous::None;
        };
        if !window.matches(u, now) {
            return Previous::None;
        }
        let light = match &window.kind {
            WindowKind::Switch(light) => light,
            _ if u.kind() != UtteranceKind::FollowUp => return Previous::None,
            WindowKind::General => {
                return Previous::General {
                    expires: window.expires,
                };
            }
            // Adjustments can authorize only a native continuation, never
            // a fresh unaddressed acoustic wake. Both require completion.
            WindowKind::AdjustedLight(light) => light,
        };
        let permit = light.completed.get().copied().and_then(|(start, ms)| {
            let expires = window.expires.min(start.saturating_add(LIGHT_WINDOW));
            (start <= now && now < expires && u.captured_at_unix_ms > ms).then_some(LightPermit {
                started: start,
                expires,
                started_ms: ms,
                captured_ms: u.captured_at_unix_ms,
            })
        });
        Previous::Light(permit)
    }
}

// A location may only restate the source of the same single lamp.
// Never authorize an alias, a room plan or an implicit group this way.
fn named_light_body<'a>(text: &'a str, room: &str) -> Option<&'a str> {
    if text.chars().any(char::is_control) {
        return None;
    }
    let text = text.trim();
    let text = text.strip_prefix('¡').unwrap_or(text);
    let (name, rest) = text.split_once(char::is_whitespace)?;
    if !name
        .strip_suffix(',')
        .unwrap_or(name)
        .eq_ignore_ascii_case("nexa")
    {
        return None;
    }
    let body = rest.trim_start();
    let plain = body.strip_suffix(['.', '!']).unwrap_or(body);
    let normalized = nexa_nlu::normalize::normalize_utterance(plain);
    let (action, target) = normalized.split_once(' ')?;
    (matches!(
        action,
        "apaga" | "apagá" | "encende" | "encendé" | "enciende" | "prende" | "prendé"
    ) && (matches!(target, "la luz" | "las luces")
        || matches!(
            (room, target),
            ("escritorio", "la luz del escritorio")
                | ("living", "la luz del living")
                | ("cocina", "la luz de la cocina")
                | ("hall", "la luz del hall")
        )))
    .then_some(body)
}

/// Veto only. A trailing withdrawal can send a complete named switch to
/// conversation. Never pass the prefix to a router or infer a new command.
fn retracted_named_light(text: &str, room: &str) -> bool {
    if text.chars().any(char::is_control) {
        return false;
    }
    let normalized = nexa_nlu::normalize::normalize_utterance(text);
    let plain = normalized.strip_suffix(['.', '!']).unwrap_or(&normalized);
    plain
        .strip_suffix("mejor no")
        .and_then(|prefix| {
            prefix
                .strip_suffix(", ")
                .or_else(|| prefix.strip_suffix([',', ' ']))
        })
        .is_some_and(|prefix| named_light_body(prefix, room).is_some())
}

/// A question-shaped switch can fall through to chat. Discard it in the
/// one-shot window. Punctuation removal here can only veto, never route.
pub(super) fn veto_named_light_chat(text: &str, room: &str) -> bool {
    retracted_named_light(text, room)
        || (text.contains(['¿', '?'])
            && named_light_body(&text.replace(['¿', '?'], ""), room).is_some())
}

/// Require an exact imperative in the original transcript as well as the
/// accepted typed route. Do not turn a question, quote, elision or fragment
/// into an action by discarding punctuation or relying on a fuzzy match.
pub(super) fn short_switch(text: &str, room: &str) -> Option<Operation> {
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

    fn kind(switch: bool) -> WindowKind {
        if switch {
            WindowKind::switch()
        } else {
            WindowKind::General
        }
    }

    fn capture(id: &str) -> AudioUtterance {
        AudioUtterance {
            room_id: "escritorio".into(),
            utterance_id: id.into(),
            follow_up_of: "one".into(),
            capture_epoch: 4,
            captured_at_unix_ms: 1_500,
            kind: UtteranceKind::Command.into(),
            ..Default::default()
        }
    }

    #[test]
    fn a_new_detection_supersedes_general_context_before_verification() {
        let windows = FollowUps::default();
        let now = Duration::from_secs(1);
        let origin = capture("one");
        windows.open(&origin, 0, Duration::from_secs(30), WindowKind::General);
        // Even if STT subsequently fails, the second command has replaced
        // the acoustic parent. A third clip must not inherit the first turn.
        let _ = windows.claim(&capture("two"), 0, now);
        let mut third = capture("three");
        third.kind = UtteranceKind::FollowUp.into();
        third.follow_up_of = "two".into();
        assert!(!windows.active(&third, now));
        assert!(matches!(windows.claim(&third, 0, now), Previous::None));
    }

    #[test]
    fn a_continuation_has_one_exact_acoustic_parent_even_if_a_wake_was_lost() {
        let windows = FollowUps::default();
        let now = Duration::from_secs(1);
        let origin = capture("one");
        let open = |light| {
            if let Some(handle) = windows.open(&origin, 0, Duration::from_secs(20), kind(light)) {
                handle.complete(now, 1_000);
            }
        };
        for light in [false, true] {
            for kind in [UtteranceKind::Command, UtteranceKind::FollowUp] {
                for (parent, id) in [
                    ("", "second"),
                    ("lost", "third"),
                    ("one", "one"),
                    ("one", ""),
                ] {
                    open(light);
                    let mut candidate = capture(id);
                    candidate.follow_up_of = parent.into();
                    candidate.kind = kind.into();
                    assert!(!windows.active(&candidate, now));
                    assert!(matches!(windows.claim(&candidate, 0, now), Previous::None));
                }
            }
        }
        let mut next = capture("two");
        next.kind = UtteranceKind::FollowUp.into();
        open(false);
        assert!(windows.active(&next, now));
        assert!(matches!(
            windows.claim(&next, 0, now),
            Previous::General { .. }
        ));
        assert!(matches!(windows.claim(&next, 0, now), Previous::None));
        open(false);
        assert!(windows.active(&next, now));
        windows.open(
            &capture("other"),
            0,
            Duration::from_secs(30),
            WindowKind::General,
        );
        assert!(matches!(windows.claim(&next, 0, now), Previous::None));
    }

    #[test]
    fn recovery_cannot_use_or_extend_either_kind_of_context() {
        let windows = FollowUps::default();
        let now = Duration::from_secs(1);
        let origin = capture("one");
        let mut native = capture("other");
        native.follow_up_of.clone_from(&origin.utterance_id);
        native.kind = UtteranceKind::FollowUp.into();
        let mut recovery = native.clone();
        recovery.kind = UtteranceKind::RecoveredCommand.into();
        for light in [false, true] {
            if let Some(handle) = windows.open(&origin, 0, Duration::from_secs(20), kind(light)) {
                handle.complete(now, 1_000);
            }
            // Same valid parent, epoch, time and distinct candidate ID.
            // Changing only the kind must remove all permission.
            assert!(windows.active(&native, now));
            assert!(!windows.active(&recovery, now));
            assert!(matches!(windows.claim(&recovery, 0, now), Previous::None));
            let mut later = capture("later");
            later.kind = UtteranceKind::FollowUp.into();
            for parent in [&origin, &recovery] {
                later.follow_up_of.clone_from(&parent.utterance_id);
                assert!(!windows.active(&later, now));
            }
        }
    }

    #[test]
    fn literal_address_is_optional_syntax_only_on_a_complete_switch() {
        for (text, expected) in [
            ("Nexa, apagá la luz", Operation::Off),
            ("nexa apaga las luces.", Operation::Off),
            ("¡NEXA,   ENCENDÉ LA LUZ!", Operation::On),
            ("Nexa, Enciende la luz.", Operation::On),
            ("Nexa prendé la luz", Operation::On),
        ] {
            let body = named_light_body(text, "escritorio");
            assert_eq!(
                body.and_then(|s| short_switch(s, "escritorio")),
                Some(expected),
                "{text}"
            );
        }
        for text in [
            "Nexa, ¿apagá la luz?",
            "Nexa, apaga la luz?",
            "¿Nexa apaga la luz",
            "«Nexa, apaga la luz»",
            "Nexa, “apaga la luz”",
            "Nexa, no apagues la luz",
            "Nexa, prendé la luz, no",
            "no, Nexa, apaga la luz",
            "dijo Nexa, apaga la luz",
            "AneXa, apagá la luz",
            "Néxa apagá la luz",
            "Ne´xa apaga la luz",
            "Nexa, ¡Siri, apaga la luz!",
            "Nexa Nexa apaga la luz",
            "Nexa. Apaga la luz",
            "Nexa, apaga la luz del living",
            "Nexa prendé el escritorio",
            "Nexa prendé la luz y el aire",
            "Nexa, apagá las luces del escritorio",
            "Nexa, prende la luz al 20",
            "Nexa, prendéla",
            "Nexa, apága la luz",
            "Nexa, apaga la lúz",
            "Nexa,\napagá la luz",
            "Nexa? apagá la luz",
            "Nexa, apaga la luz...",
            "Nexa, enciende la luz amarilla",
            "Nexa, apagar la luz",
        ] {
            assert_eq!(named_light_body(text, "escritorio"), None, "{text}");
        }
    }

    #[test]
    fn of7_location_may_only_restate_the_local_lamp() {
        let cases = [
            ("escritorio", "la luz del escritorio"),
            ("cocina", "la luz de la cocina"),
            ("hall", "la luz del hall"),
            ("living", "la luz del living"),
        ];
        for (room, target) in cases {
            let text = format!("Nexa, apagá {target}");
            assert_eq!(
                named_light_body(&text, room).and_then(|s| short_switch(s, room)),
                Some(Operation::Off)
            );
            for other in cases.map(|(name, _)| name) {
                assert_eq!(named_light_body(&text, other).is_some(), room == other);
            }
            for suffix in ["?", ", mejor no", ", mejor no."] {
                let disputed = format!("{text}{suffix}");
                assert!(named_light_body(&disputed, room).is_none());
                assert!(veto_named_light_chat(&disputed, room));
            }
            assert!(!veto_named_light_chat(
                &format!("Nexa, ¿cómo está {target}?"),
                room
            ));
        }
        for t in [
            "Nexa, apagá la luz de la escritorio",
            "Nexa, apagá la luz de escritorio",
            "Nexa, apagá la luz del despacho",
            "Nexa, apagá la luz del escritórió",
            "Nexa, apagá la luz del escritorio y Cosmos",
            "Nexa, apagá la luz del escritorio, no",
            "Nexa, apagá la luz del escritorio y la cocina",
            "Nexa, apagá la luz del escritorio\n",
        ] {
            assert!(named_light_body(t, "escritorio").is_none(), "{t}");
        }
    }

    #[test]
    fn withdrawal_is_confined_to_a_complete_named_switch_and_terminal_correction() {
        for text in [
            "Nexa, apagá la luz, mejor no",
            "Nexa, prendé la luz, mejor no.",
            "NEXA ENCENDÉ LAS LUCES MEJOR NO",
            "Nexa, enciende la luz. Mejor no.",
            "¡Nexa, apaga las luces,mejor no!",
        ] {
            assert!(retracted_named_light(text, "escritorio"), "{text}");
            assert!(named_light_body(text, "escritorio").is_none(), "{text}");
        }
        for text in [
            "Nexa, apagá la luz",
            "Nexa, ¿apagá la luz, mejor no?",
            "Nexa, apagá la luz, ¿mejor no?",
            "Nexa, ¿cómo está la luz?, mejor no",
            "Nexa, apagá la luz, mejor no?",
            "Nexa, explicame qué significa mejor no",
            "Nexa, dijo «apagá la luz», mejor no",
            "Nexa, «apagá la luz», mejor no",
            "Dijo Nexa, apagá la luz, mejor no",
            "Nexa, apagá la luz\nmejor no",
            "Nexa, apagá la luz, mejor no lo hagas",
            "Nexa, apagá la luz y el aire, mejor no",
            "Nexa, cancelá el temporizador, mejor no",
            "Nexa, apagá el escritorio, mejor no",
            "Nexa, apagá la luz del living, mejor no",
            "Nexa, apagá la luzmejor no",
            "Alexa, prendé la luz, mejor no",
            "Apagá la luz, mejor no",
        ] {
            assert!(!retracted_named_light(text, "escritorio"), "{text}");
        }
    }

    #[test]
    fn named_continuation_requires_a_known_lower_bound_after_the_reply_and_native_flags() {
        let text = "Nexa, apagá la luz";
        let previous = Previous::Light(Some(LightPermit {
            started: Duration::ZERO,
            expires: LIGHT_WINDOW,
            started_ms: 1000,
            captured_ms: 4100,
        }));
        // Revision zero is a valid running epoch. claim() separately checks
        // equality with the parent and consumes the sole permission.
        let u = AudioUtterance {
            kind: UtteranceKind::FollowUp.into(),
            captured_at_unix_ms: 4100,
            audio_start_bound_unix_ms: 1001,
            ..Default::default()
        };
        assert_eq!(previous.addressed_light(&u, text), Some("apagá la luz"));
        for lost in [
            Previous::None,
            Previous::Light(None),
            Previous::General {
                expires: LIGHT_WINDOW,
            },
        ] {
            assert_eq!(lost.addressed_light(&u, text), None);
        }
        let changes: [fn(&mut AudioUtterance); 13] = [
            |x| x.audio_start_bound_unix_ms = 0,
            |x| x.audio_start_bound_unix_ms = 1000,
            |x| x.audio_start_bound_unix_ms = 4101,
            |x| x.kind = UtteranceKind::Command.into(),
            |x| x.kind = UtteranceKind::Ambient.into(),
            |x| x.kind = UtteranceKind::MultiRateWake.into(),
            |x| x.uncontested_wake = true,
            |x| x.ambiguous_source = true,
            |x| x.continues_segment = true,
            |x| x.leading_speech_cut = true,
            |x| x.wake_score = 0.9,
            |x| x.wake_score = f32::NAN,
            |x| x.parakeet_shadow_text = "Nexa, ¿apagá la luz?".into(),
        ];
        for change in changes {
            let mut altered = u.clone();
            change(&mut altered);
            assert_eq!(previous.addressed_light(&altered, text), None);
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
    fn adjustment_only_arms_one_later_native_capture_in_the_same_room_and_epoch() {
        let windows = FollowUps::default();
        let now = Duration::from_secs(1);
        let open = || {
            windows
                .open(
                    &capture("one"),
                    0,
                    Duration::from_secs(20),
                    WindowKind::adjusted_light(),
                )
                .unwrap()
        };
        let mut next = capture("two");
        next.kind = UtteranceKind::FollowUp.into();
        let mut wrong_room = next.clone();
        wrong_room.room_id = "hall".into();
        let first = open();
        assert!(matches!(windows.claim(&wrong_room, 0, now), Previous::None));
        assert!(!windows.claim(&next, 0, now).permits_light(now, 1500));
        first.complete(now, 1000);
        assert!(matches!(windows.claim(&next, 0, now), Previous::None));
        for case in [
            "native",
            "same-time",
            "epoch",
            "command",
            "expired",
            "lost-parent",
        ] {
            let handle = open();
            handle.complete(now, 1000);
            let mut capture = next.clone();
            let mut when = now;
            match case {
                "same-time" => capture.captured_at_unix_ms = 1000,
                "epoch" => capture.capture_epoch += 1,
                "command" => capture.kind = UtteranceKind::Command.into(),
                "expired" => when += LIGHT_WINDOW,
                "lost-parent" => capture.follow_up_of = "other".into(),
                _ => {}
            }
            let permission = windows.claim(&capture, 0, when);
            assert_eq!(
                permission.permits_light(when, 1500),
                case == "native",
                "{case}"
            );
            assert!(matches!(windows.claim(&next, 0, now), Previous::None));
        }
    }

    #[test]
    fn only_the_next_capture_can_use_a_completed_turn_before_both_deadlines() {
        let windows = FollowUps::default();
        let origin = capture("one");
        let open = || windows.open(&origin, 0, Duration::from_secs(30), WindowKind::switch());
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
                windows.open(&origin, 0, Duration::from_secs(2), kind(switch));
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
        let open = |gen_id| {
            windows.open(
                &origin,
                gen_id,
                Duration::from_secs(2),
                WindowKind::switch(),
            )
        };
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
