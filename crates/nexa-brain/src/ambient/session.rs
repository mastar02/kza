use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;

use nexa_llm::ChatTurn;
use nexa_proto::v1::{AmbientControlStatus, AudioUtterance, TranscribeResponse};

use super::source::{SourceClassifier, SourceKind, TvTracker};

const SESSION_IDLE_GAP_MS: u64 = 45_000;

/// A clock rewind cannot prove continuity across two recorded events.
pub(crate) fn same_capture_window(previous: u64, current: u64) -> bool {
    current
        .checked_sub(previous)
        .is_some_and(|gap| gap <= SESSION_IDLE_GAP_MS)
}

// audiod timestamps the onset but publishes a completed segment. Only the wall-clock
// sweep waits for a full capture plus a bounded allowance for local delivery.
const AMBIENT_DELIVERY_GRACE_MS: u64 = 1_000;
const IDLE_SWEEP_AFTER_MS: u64 =
    SESSION_IDLE_GAP_MS + nexa_proto::AMBIENT_MAX_SEGMENT_MS + AMBIENT_DELIVERY_GRACE_MS;
const DISTILL_WINDOW_TURNS: usize = 24;
const DISTILL_WINDOW_CHARS: usize = 6_000;
const MAX_STITCHED_TURN_CHARS: usize = 1_600;
const MAX_ROLLING_SUMMARY_CHARS: usize = 600;
const ERASED_FENCE_CAPACITY: usize = 256;

#[derive(Debug, Clone)]
pub(crate) struct AmbientTurn {
    pub text: String,
    pub matched_profile_id: Option<String>,
    pub captured_at_unix_ms: u64,
    pub continues_segment: bool,
    // Missing audio prevents stitching but never establishes a second speaker or turn.
    pub interrupted: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ClosedSession {
    pub control_revision: u64,
    pub conversation_id: String,
    pub room_id: String,
    pub turns: Vec<AmbientTurn>,
    pub matched_profiles: HashSet<String>,
    pub window_index: u32,
    pub prior_context: Option<String>,
    pub is_final: bool,
}

#[derive(Debug)]
struct ActiveSession {
    control_revision: u64,
    conversation_id: String,
    room_id: String,
    turns: Vec<AmbientTurn>,
    buffered_chars: usize,
    last_at_unix_ms: u64,
    next_window_index: u32,
    rolling_summary: Option<String>,
}

impl ActiveSession {
    fn take_window(&mut self, is_final: bool) -> Option<ClosedSession> {
        if self.turns.is_empty() {
            return None;
        }
        let turns = std::mem::take(&mut self.turns);
        self.buffered_chars = 0;
        let window_index = self.next_window_index;
        self.next_window_index = self.next_window_index.saturating_add(1);
        let matched_profiles = turns
            .iter()
            .filter_map(|turn| turn.matched_profile_id.clone())
            .collect();
        Some(ClosedSession {
            control_revision: self.control_revision,
            conversation_id: self.conversation_id.clone(),
            room_id: self.room_id.clone(),
            turns,
            matched_profiles,
            window_index,
            prior_context: self.rolling_summary.clone(),
            is_final,
        })
    }
}

fn normalize_word(word: &str) -> String {
    word.trim_matches(|ch: char| {
        matches!(
            ch,
            '.' | ',' | ';' | ':' | '!' | '?' | '¿' | '¡' | '"' | '\'' | '(' | ')'
        )
    })
    .to_lowercase()
}

/// Join a continued segment (`continues_segment = true`), deduplicating up to 4 overlapping
/// boundary words introduced by the 480 ms segment pre-roll.
pub(crate) fn stitch_transcript(prev: &str, next: &str) -> String {
    let prev = prev.trim();
    let next = next.trim();
    if prev.is_empty() {
        return next.to_owned();
    }
    if next.is_empty() {
        return prev.to_owned();
    }
    let prev_words: Vec<&str> = prev.split_whitespace().collect();
    let next_words: Vec<&str> = next.split_whitespace().collect();
    let max_overlap = prev_words.len().min(next_words.len()).min(4);
    for overlap in (1..=max_overlap).rev() {
        let prev_tail = &prev_words[prev_words.len() - overlap..];
        let next_head = &next_words[..overlap];
        let mut has_non_empty = false;
        let matches = prev_tail.iter().zip(next_head.iter()).all(|(a, b)| {
            let na = normalize_word(a);
            let nb = normalize_word(b);
            if !na.is_empty() {
                has_non_empty = true;
            }
            na == nb
        });
        if has_non_empty && matches {
            let suffix = next_words[overlap..].join(" ");
            return if suffix.is_empty() {
                prev.to_owned()
            } else {
                format!("{prev} {suffix}")
            };
        }
    }
    format!("{prev} {next}")
}

#[derive(Debug, Default)]
pub(crate) struct ConversationTracker {
    sessions: HashMap<String, ActiveSession>,
}

impl ConversationTracker {
    pub(crate) fn prepare_conversation_id(
        &mut self,
        room_id: &str,
        captured_at_ms: u64,
        control_revision: u64,
    ) -> (String, Option<ClosedSession>) {
        if let Some(existing) = self.sessions.get(room_id)
            && existing.control_revision == control_revision
            && same_capture_window(existing.last_at_unix_ms, captured_at_ms)
        {
            return (existing.conversation_id.clone(), None);
        }
        let closed = self
            .sessions
            .remove(room_id)
            .filter(|session| session.control_revision == control_revision)
            .and_then(|mut session| session.take_window(true));
        let conversation_id = crate::id("conv");
        self.sessions.insert(
            room_id.to_owned(),
            ActiveSession {
                control_revision,
                conversation_id: conversation_id.clone(),
                room_id: room_id.to_owned(),
                turns: Vec::new(),
                buffered_chars: 0,
                last_at_unix_ms: captured_at_ms,
                next_window_index: 1,
                rolling_summary: None,
            },
        );
        (conversation_id, closed)
    }

    pub(crate) fn push_turn(
        &mut self,
        room_id: &str,
        conversation_id: &str,
        turn: AmbientTurn,
    ) -> Option<ClosedSession> {
        let session = self.sessions.get_mut(room_id)?;
        if session.conversation_id != conversation_id {
            return None;
        }
        session.last_at_unix_ms = session.last_at_unix_ms.max(turn.captured_at_unix_ms);
        let mut pushed = false;
        // A continuation only describes the recording boundary. Preserve both
        // anonymous transcripts verbatim, even if their boundary words coincide.
        if turn.continues_segment
            && !turn.interrupted
            && let Some(profile) = turn.matched_profile_id.as_deref()
            && !profile.is_empty()
            && let Some(prev) = session.turns.last_mut()
            && prev.matched_profile_id.as_deref() == Some(profile)
        {
            let stitched = stitch_transcript(&prev.text, &turn.text);
            let new_len = stitched.chars().count();
            if new_len <= MAX_STITCHED_TURN_CHARS {
                let old_len = prev.text.chars().count();
                session.buffered_chars = session
                    .buffered_chars
                    .saturating_sub(old_len)
                    .saturating_add(new_len);
                prev.text = stitched;
                prev.captured_at_unix_ms = prev.captured_at_unix_ms.max(turn.captured_at_unix_ms);
                pushed = true;
            }
        }
        if !pushed {
            session.buffered_chars = session
                .buffered_chars
                .saturating_add(turn.text.chars().count());
            session.turns.push(turn);
        }
        if session.turns.len() >= DISTILL_WINDOW_TURNS
            || session.buffered_chars >= DISTILL_WINDOW_CHARS
        {
            return session.take_window(false);
        }
        None
    }

    pub(crate) fn take_idle(&mut self, room_id: &str, now_ms: u64) -> Option<ClosedSession> {
        let expired = self.sessions.get(room_id).is_some_and(|session| {
            now_ms.saturating_sub(session.last_at_unix_ms) > IDLE_SWEEP_AFTER_MS
        });
        if expired {
            self.sessions
                .remove(room_id)
                .and_then(|mut session| session.take_window(true))
        } else {
            None
        }
    }

    pub(crate) fn record_window_summary(
        &mut self,
        room_id: &str,
        conversation_id: &str,
        facts: &[String],
    ) {
        if facts.is_empty() {
            return;
        }
        let Some(session) = self.sessions.get_mut(room_id) else {
            return;
        };
        if session.conversation_id != conversation_id {
            return;
        }
        let mut lines: VecDeque<String> = session
            .rolling_summary
            .as_deref()
            .map(|summary| summary.lines().map(ToOwned::to_owned).collect())
            .unwrap_or_default();
        for fact in facts {
            let trimmed = fact.trim();
            if !trimmed.is_empty() {
                lines.push_back(format!("- {trimmed}"));
            }
        }
        let mut total_chars = lines
            .iter()
            .map(|line| line.chars().count())
            .sum::<usize>()
            .saturating_add(lines.len().saturating_sub(1));
        while lines.len() > 1 && total_chars > MAX_ROLLING_SUMMARY_CHARS {
            if let Some(removed) = lines.pop_front() {
                total_chars = total_chars.saturating_sub(removed.chars().count() + 1);
            }
        }
        if lines.len() == 1
            && let Some(only) = lines.front_mut()
            && only.chars().count() > MAX_ROLLING_SUMMARY_CHARS
        {
            *only = only.chars().take(MAX_ROLLING_SUMMARY_CHARS).collect();
        }
        session.rolling_summary =
            (!lines.is_empty()).then(|| lines.into_iter().collect::<Vec<_>>().join("\n"));
    }

    pub(crate) fn evict_conversation(&mut self, conversation_id: &str) {
        self.sessions
            .retain(|_, session| session.conversation_id != conversation_id);
    }
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    conversation_id: String,
    role: String,
    content: String,
}

#[derive(Debug)]
pub(crate) struct ShortTermHistory {
    max_turns: usize,
    per_room: HashMap<String, VecDeque<HistoryEntry>>,
}

impl ShortTermHistory {
    pub(crate) fn new(max_turns: usize) -> Self {
        Self {
            max_turns,
            per_room: HashMap::new(),
        }
    }

    /// A single message cannot represent a complete exchange. Keep the
    /// configured upper bound even when it is odd or lower than two.
    fn push_exchange(&mut self, room_id: &str, conversation_id: &str, request: &str, reply: &str) {
        let (request, reply) = (request.trim(), reply.trim());
        if self.max_turns < 2 || request.is_empty() || reply.is_empty() {
            return;
        }
        let queue = self.per_room.entry(room_id.to_owned()).or_default();
        if queue.len() > self.max_turns - 2 {
            queue.pop_front();
            queue.pop_front();
        }
        for (role, content) in [("user", request), ("assistant", reply)] {
            queue.push_back(HistoryEntry {
                conversation_id: conversation_id.to_owned(),
                role: role.to_owned(),
                content: content.to_owned(),
            });
        }
    }

    pub(crate) fn chat_turns(&self, room_id: &str) -> Vec<ChatTurn> {
        self.per_room
            .get(room_id)
            .map(|queue| {
                queue
                    .iter()
                    .map(|entry| ChatTurn {
                        role: entry.role.clone(),
                        content: entry.content.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(crate) fn evict_conversation(&mut self, conversation_id: &str) {
        for queue in self.per_room.values_mut() {
            queue.retain(|entry| entry.conversation_id != conversation_id);
        }
    }
}

#[derive(Debug)]
struct AmbientInner {
    control_revision: u64,
    tv: TvTracker,
    conversations: ConversationTracker,
    history: ShortTermHistory,
    erased: VecDeque<String>,
}

#[derive(Debug)]
pub(crate) struct AmbientState {
    inner: Mutex<AmbientInner>,
}

impl AmbientState {
    pub(crate) fn new(short_term_turns: usize) -> Self {
        Self {
            inner: Mutex::new(AmbientInner {
                control_revision: 0,
                tv: TvTracker::default(),
                conversations: ConversationTracker::default(),
                history: ShortTermHistory::new(short_term_turns),
                erased: VecDeque::with_capacity(ERASED_FENCE_CAPACITY),
            }),
        }
    }

    pub(crate) fn classify(
        &self,
        utterance: &AudioUtterance,
        stt: &TranscribeResponse,
        room_media_playing: bool,
        control_revision: u64,
    ) -> Option<SourceKind> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A control reply in another room may have invalidated this request
        // between revalidation and classification. Do not seed a newer streak.
        (guard.control_revision == control_revision)
            .then(|| SourceClassifier::classify(utterance, stt, room_media_playing, &mut guard.tv))
    }

    /// A pause affects every room. A delayed reply from another worker must
    /// never restore the previous revision or clear newer conversations.
    pub(crate) fn apply_control(&self, control: &AmbientControlStatus) -> bool {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if control.revision < guard.control_revision {
            return false;
        }
        if control.paused || control.revision != guard.control_revision {
            guard.control_revision = control.revision;
            guard.conversations = ConversationTracker::default();
            guard.tv = TvTracker::default();
        }
        true
    }

    pub(crate) fn prepare_ambient(
        &self,
        room_id: &str,
        captured_at_ms: u64,
        control_revision: u64,
    ) -> Option<(String, Option<ClosedSession>)> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.control_revision == control_revision).then(|| {
            guard
                .conversations
                .prepare_conversation_id(room_id, captured_at_ms, control_revision)
        })
    }

    pub(crate) fn finish_ambient(
        &self,
        room_id: &str,
        conversation_id: &str,
        turn: AmbientTurn,
    ) -> Option<ClosedSession> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.erased.iter().any(|id| id == conversation_id) {
            return None;
        }
        guard
            .conversations
            .push_turn(room_id, conversation_id, turn)
    }

    pub(crate) fn take_idle(&self, room_id: &str, now_ms: u64) -> Option<ClosedSession> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.conversations.take_idle(room_id, now_ms)
    }

    pub(crate) fn record_window_summary(
        &self,
        room_id: &str,
        conversation_id: &str,
        facts: &[String],
    ) {
        if facts.is_empty() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.erased.iter().any(|id| id == conversation_id) {
            return;
        }
        guard
            .conversations
            .record_window_summary(room_id, conversation_id, facts);
    }

    pub(crate) fn record_exchange(
        &self,
        room_id: &str,
        conversation_id: &str,
        request: &str,
        reply: &str,
    ) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.erased.iter().any(|id| id == conversation_id) {
            return;
        }
        guard
            .history
            .push_exchange(room_id, conversation_id, request, reply);
    }

    pub(crate) fn chat_turns(&self, room_id: &str) -> Vec<ChatTurn> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.history.chat_turns(room_id)
    }

    pub(crate) fn evict_conversation(&self, conversation_id: &str) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.conversations.evict_conversation(conversation_id);
        guard.history.evict_conversation(conversation_id);
        if !guard.erased.iter().any(|id| id == conversation_id) {
            if guard.erased.len() == ERASED_FENCE_CAPACITY {
                guard.erased.pop_front();
            }
            guard.erased.push_back(conversation_id.to_owned());
        }
    }

    pub(crate) fn is_erased(&self, conversation_id: &str) -> bool {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.erased.iter().any(|id| id == conversation_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_keeps_only_whole_exchanges_under_its_limit_and_erasure_fence() {
        for capacity in 0..=7 {
            let state = AmbientState::new(capacity);
            for id in ["one", "two", "three", "four"] {
                state.record_exchange("living", id, id, " ok ");
            }
            state.record_exchange("living", "blank", "only question", "  ");
            state.record_exchange("living", "blank", "", "only reply");
            let entries = state.chat_turns("living");
            assert_eq!(entries.len(), capacity / 2 * 2);
            for (pair, id) in entries
                .as_chunks::<2>()
                .0
                .iter()
                .rev()
                .zip(["four", "three", "two"])
            {
                assert_eq!(pair[0].role, "user");
                assert_eq!(pair[0].content, id);
                assert_eq!(pair[1].role, "assistant");
                assert_eq!(pair[1].content, "ok");
            }
            state.evict_conversation("four");
            state.record_exchange("living", "four", "late", "response");
            assert_eq!(
                state.chat_turns("living").len(),
                entries.len().saturating_sub(2)
            );
            assert!(state.chat_turns("hall").is_empty());
        }
    }

    #[test]
    fn stitch_transcript_deduplicates_spanish_overlap_and_joins_cleanly() {
        assert_eq!(
            stitch_transcript(
                "Estábamos hablando de organizar,",
                "¿Organizar mejor la semana?"
            ),
            "Estábamos hablando de organizar, mejor la semana?"
        );
        assert_eq!(
            stitch_transcript(
                "Mañana vamos para organizar",
                "para organizar la compra del súper"
            ),
            "Mañana vamos para organizar la compra del súper"
        );
        assert_eq!(
            stitch_transcript("Primera frase completa.", "Segunda frase nueva."),
            "Primera frase completa. Segunda frase nueva."
        );
    }

    fn anonymous(at: u64, text: &str, continues_segment: bool) -> AmbientTurn {
        AmbientTurn {
            text: text.into(),
            captured_at_unix_ms: at,
            matched_profile_id: None,
            continues_segment,
            interrupted: false,
        }
    }

    #[test]
    fn a_rewound_capture_cannot_attach_to_a_later_conversation() {
        let mut tracker = ConversationTracker::default();
        let (first, _) = tracker.prepare_conversation_id("living", 90_000, 0);
        tracker.push_turn("living", &first, anonymous(90_000, "primero", false));
        let (second, _) = tracker.prepare_conversation_id("living", 89_999, 0);
        assert_ne!(first, second);
    }

    #[test]
    fn sweep_allows_in_flight_capture_then_closes_once() {
        let mut tracker = ConversationTracker::default();
        let (id, _) = tracker.prepare_conversation_id("living", 0, 7);
        tracker.push_turn("living", &id, anonymous(0, "primero", false));
        // Segment two starts at +37s. A sweep at +46s precedes delivery at +47.5s.
        assert!(tracker.take_idle("living", 46_000).is_none());
        let (next, closed) = tracker.prepare_conversation_id("living", 37_000, 7);
        assert_eq!(next, id);
        assert!(closed.is_none());
        tracker.push_turn("living", &id, anonymous(37_000, "segundo", false));
        assert!(tracker.take_idle("living", 37_000 + 58_000).is_none());
        let window = tracker.take_idle("living", 37_000 + 58_001).expect("idle");
        assert!(window.is_final);
        assert_eq!(window.control_revision, 7);
        assert_eq!(window.turns.len(), 2);
        assert!(tracker.take_idle("living", u64::MAX).is_none());
    }

    #[test]
    fn delivery_allowance_never_expands_the_gap_between_onsets() {
        let mut tracker = ConversationTracker::default();
        let (first, _) = tracker.prepare_conversation_id("living", 0, 0);
        tracker.push_turn("living", &first, anonymous(0, "primero", false));
        assert!(tracker.take_idle("living", 57_999).is_none());
        let (same, closed) = tracker.prepare_conversation_id("living", 45_000, 0);
        assert_eq!(first, same);
        assert!(closed.is_none());
        tracker.push_turn("living", &first, anonymous(45_000, "segundo", false));
        let (different, closed) = tracker.prepare_conversation_id("living", 90_001, 0);
        assert_ne!(first, different);
        assert_eq!(closed.expect("old session").turns.len(), 2);
    }

    #[test]
    fn revision_changes_discard_active_text_and_stale_workers_cannot_restore_it() {
        let state = AmbientState::new(4);
        state.record_exchange("living", "command", "pedido", "respuesta");
        let (id, _) = state.prepare_ambient("living", 0, 0).expect("initial");
        state.finish_ambient("living", &id, anonymous(0, "anterior", false));
        state.record_window_summary("living", &id, &["contexto anterior".into()]);
        // A complete pause/resume can happen between observations.
        let resumed = AmbientControlStatus {
            revision: 2,
            ..Default::default()
        };
        assert!(state.apply_control(&resumed));
        assert!(state.prepare_ambient("living", 1, 0).is_none());
        assert!(
            state
                .classify(
                    &AudioUtterance::default(),
                    &TranscribeResponse::default(),
                    false,
                    0
                )
                .is_none()
        );
        let (fresh, closed) = state.prepare_ambient("living", 2, 2).expect("resumed");
        assert_ne!(id, fresh);
        assert!(closed.is_none());
        assert!(!state.apply_control(&AmbientControlStatus {
            paused: true,
            revision: 1,
            ..Default::default()
        }));
        state.finish_ambient("living", &id, anonymous(1, "tardío", true));
        state.finish_ambient("living", &fresh, anonymous(2, "nuevo", true));
        let window = state.take_idle("living", u64::MAX).expect("new session");
        assert_eq!(window.turns.len(), 1);
        assert_eq!(window.turns[0].text, "nuevo");
        assert_eq!(window.control_revision, 2);
        assert!(window.prior_context.is_none());
        assert_eq!(state.chat_turns("living").len(), 2);
    }

    #[test]
    fn pause_discards_all_rooms_and_keeps_the_erasure_fence() {
        let state = AmbientState::new(4);
        let (id, _) = state.prepare_ambient("living", 0, 0).expect("initial");
        state.finish_ambient("living", &id, anonymous(0, "anterior", false));
        assert!(state.take_idle("living", 46_000).is_none());
        state.evict_conversation(&id);
        state.finish_ambient("living", &id, anonymous(37_000, "tardío", true));
        assert!(state.take_idle("living", u64::MAX).is_none());
        for room in ["living", "hall"] {
            let (current, _) = state.prepare_ambient(room, 38_000, 0).expect("new");
            assert_ne!(current, id);
            state.finish_ambient(room, &current, anonymous(38_000, "otro", false));
        }
        assert!(state.apply_control(&AmbientControlStatus {
            paused: true,
            revision: 1,
            ..Default::default()
        }));
        assert!(state.is_erased(&id));
        assert!(state.take_idle("living", u64::MAX).is_none());
        assert!(state.take_idle("hall", u64::MAX).is_none());
    }

    #[test]
    fn anonymous_continuations_keep_both_lines_but_only_count_one_intervention() {
        use crate::ambient::distiller::should_distill;

        let mut tracker = ConversationTracker::default();
        let (id, _) = tracker.prepare_conversation_id("living", 0, 0);
        let first = "a b c d e f g h i límite";
        let second = "límite j k l m n o p q r";
        tracker.push_turn("living", &id, anonymous(0, first, false));
        tracker.push_turn("living", &id, anonymous(12_000, second, true));
        let mut window = tracker.take_idle("living", u64::MAX).expect("idle");
        assert_eq!(window.turns.len(), 2);
        assert_eq!(window.turns[0].text, first);
        assert_eq!(window.turns[1].text, second);
        assert!(window.matched_profiles.is_empty());
        assert!(
            !should_distill(&window),
            "19 words plus one repeated overlap"
        );
        window.turns[1].text.push_str(" s");
        assert!(should_distill(&window), "20 words");
        window.turns[1] = anonymous(12_000, "bien", false);
        assert!(should_distill(&window), "independent second turn");
    }

    #[test]
    fn interrupted_chain_keeps_both_edges_without_creating_an_independent_turn() {
        let mut tracker = ConversationTracker::default();
        let (id, _) = tracker.prepare_conversation_id("living", 0, 0);
        let mut first = anonymous(0, "vamos a organizar", false);
        first.matched_profile_id = Some("one".into());
        let mut after_loss = anonymous(24_000, "organizar esto", true);
        after_loss.matched_profile_id = Some("one".into());
        after_loss.interrupted = true;
        tracker.push_turn("living", &id, first);
        tracker.push_turn("living", &id, after_loss);
        let window = tracker.take_idle("living", u64::MAX).expect("idle");
        assert_eq!(window.turns.len(), 2);
        assert_eq!(window.turns[0].text, "vamos a organizar");
        assert_eq!(window.turns[1].text, "organizar esto");
        assert!(!crate::ambient::distiller::should_distill(&window));
    }

    #[test]
    fn only_a_matching_known_profile_can_stitch_a_continuation() {
        for (profile, expected_len) in [(Some("one"), 1), (Some("two"), 2), (None, 2)] {
            let mut tracker = ConversationTracker::default();
            let (id, _) = tracker.prepare_conversation_id("living", 0, 0);
            let mut first = anonymous(0, "vamos a organizar", false);
            first.matched_profile_id = Some("one".into());
            let mut second = anonymous(12_000, "organizar esto", true);
            second.matched_profile_id = profile.map(str::to_string);
            tracker.push_turn("living", &id, first);
            tracker.push_turn("living", &id, second);
            let window = tracker.take_idle("living", u64::MAX).expect("idle");
            assert_eq!(window.turns.len(), expected_len);
            if expected_len == 1 {
                assert_eq!(window.turns[0].text, "vamos a organizar esto");
            }
        }
    }

    #[test]
    fn tracker_keeps_single_conversation_id_across_rolling_windows_and_idle_closes() {
        let mut tracker = ConversationTracker::default();
        let mut now_ms = 1_800_000_000_000_u64;
        let mut first_conv = None;
        let mut windows = Vec::new();

        for idx in 0..100 {
            let (conv_id, idle_closed) = tracker.prepare_conversation_id("living", now_ms, 0);
            assert!(idle_closed.is_none());
            match &first_conv {
                Some(expected) => assert_eq!(&conv_id, expected),
                None => first_conv = Some(conv_id.clone()),
            }
            if let Some(window) = tracker.push_turn(
                "living",
                &conv_id,
                AmbientTurn {
                    text: format!("Turno continuo número {idx} con contenido suficiente"),
                    matched_profile_id: Some("prof-1".into()),
                    captured_at_unix_ms: now_ms,
                    continues_segment: false,
                    interrupted: false,
                },
            ) {
                tracker.record_window_summary(
                    "living",
                    &conv_id,
                    &[format!("Hecho ventana {}", window.window_index)],
                );
                windows.push(window);
            }
            now_ms += 12_000;
        }

        let conv_id = first_conv.expect("conversation id");
        assert_eq!(windows.len(), 4);
        assert_eq!(windows[0].window_index, 1);
        assert!(!windows[0].is_final);
        assert!(windows[0].prior_context.is_none());
        assert_eq!(windows[1].window_index, 2);
        assert_eq!(
            windows[1].prior_context.as_deref(),
            Some("- Hecho ventana 1")
        );

        let final_window = tracker
            .take_idle("living", now_ms + IDLE_SWEEP_AFTER_MS + 1)
            .expect("final idle window");
        assert_eq!(final_window.conversation_id, conv_id);
        assert_eq!(final_window.window_index, 5);
        assert!(final_window.is_final);
        assert_eq!(final_window.turns.len(), 4);
        assert!(
            final_window
                .prior_context
                .as_deref()
                .is_some_and(|ctx| ctx.contains("- Hecho ventana 4"))
        );
    }
}
