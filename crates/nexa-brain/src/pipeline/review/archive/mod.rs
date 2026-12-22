//! Voice review for an explicitly consenting household. All retained speech
//! is sealed in a bounded volatile store. Never send a clip to an action API.
mod audio;
mod channels;
mod comparison;
mod incomplete;
#[cfg(test)]
mod passive;
#[cfg(test)]
mod pcm_storage;
mod preview;
mod seal;
mod signal_dsp;
mod signal_levels;
mod signal_trials;
mod work;

use std::{
    collections::{HashMap, HashSet, VecDeque},
    time::Duration,
};

use nexa_proto::v1::{
    ArchiveWork, ArchiveWorkRows, AudioUtterance, CommandReviewStatus, SttMode, TranscribeRequest,
    TranscribeResponse, UtteranceKind,
};
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use tokio::time::Instant;
use zeroize::Zeroizing;

use super::{Purge, pair::Delivery, speakers::Speakers, vault::MAX_HOURS};
pub(super) use comparison::{Failure, classify};
use seal::{Cipher, Part, Sealed};
pub(super) use signal_dsp::expand_s16;
pub(super) use signal_trials::{Ticket as SignalTicket, TrialPower};

pub(super) const LIMIT_MIB: u32 = 768;
const MAX_ROWS: usize = 8192;
const MAX_TEXT: usize = 4096;
// Already charged to each row, separately from PCM and the three text
// budgets. Include their four AEAD tags and separately authenticated
// observations for WN10 (two bytes), HF25 (three) and RT55 (eight).
// Reserve the RW26 inner trailer here so the original F32 body charge
// remains unchanged even if a single sample prevents compaction.
const PCM_TRAILER: usize = 5;
const ROW_OVERHEAD: usize = 1024;
const CAP_BYTES: usize = 3 + 16;
const _: () = assert!(
    size_of::<Segment>() + 4 * 16 + (2 + 16) + CAP_BYTES + (8 + 16) + PCM_TRAILER <= ROW_OVERHEAD
);
const MINUTE: Duration = Duration::from_secs(60);
const LIFETIME: Duration = Duration::from_secs(MAX_HOURS as u64 * 3600 - 60);
const NEWEST_UNIX_MS: u64 = 45_000;
const MAX_PCM_BYTES: usize = 12 * 16_000 * 4;
const MAX_PAGE: usize = 24;
const PAGE_MARGIN: Duration = Duration::from_secs(5);

/// Requested fields on one private page, independent of access checks.
/// Each level requires the full prefix of preceding capabilities.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Detail {
    Basic,
    Quality,
    ChannelTiming,
    TrialVoice,
    TurnSignals,
    VoiceBounds,
    SignalBands,
    LiteralProbe,
    CapLevels,
}

// Internal correlation only. The caller additionally binds the authorization
// window, capture epoch and producer. Never include this in a page or event.
pub(super) struct OtherRequest {
    pub(super) index: u64,
    pub(super) live: u32,
    pub(super) samples: u32,
    pub(super) sha256: [u8; 32],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Published(UtteranceKind),
    Incomplete { vad_voice_ms: u32 },
}

struct Segment {
    index: u64,
    // Only the current idle pass can be deferred. This position never
    // changes the immutable index used for authentication or projection.
    resume_after: u64,
    turn: [u8; 32],
    room: usize,
    at: u64,
    until: u64,
    deadline: Instant,
    kind: Source,
    // Diagnostic only. Never reconstruct a source-room default from a
    // winning microphone when the capture itself withheld that evidence.
    origin: &'static str,
    duration_ms: u32,
    bytes: usize,
    audio: Sealed,
    heard: Option<Sealed>,
    admitted: Option<bool>,
    primary_status: Option<PrimaryStatus>,
    alternative: Option<Sealed>,
    check: Check,
    interruptions: u8,
    changed: bool,
    comparison: comparison::Comparison,
    channels: Option<channels::Paired>,
    cap_levels: Option<Zeroizing<Sealed>>,
    signals: Option<Box<signal_trials::Series>>,
    session: Option<u64>,
    voice: Option<u8>,
    continuation: bool,
    interrupted: bool,
}

impl Segment {
    fn on_page(&self, room: usize, before: u64, now: u64) -> bool {
        self.room == room
            && now >= self.at
            && (before == 0 || self.index < before)
            && self.until > now.saturating_add(PAGE_MARGIN.as_millis() as u64)
            && self.deadline.saturating_duration_since(Instant::now()) > PAGE_MARGIN
    }

    fn page_kind(&self) -> Option<&'static str> {
        Some(match self.kind {
            Source::Incomplete { .. } => "incomplete",
            Source::Published(UtteranceKind::Ambient) => "conversation",
            Source::Published(UtteranceKind::Command | UtteranceKind::MultiRateWake) => "command",
            Source::Published(UtteranceKind::FollowUp) => "follow_up",
            Source::Published(UtteranceKind::RecoveredCommand) => "recovered",
            _ => return None,
        })
    }

    // PX3 describes the stored publication only. In particular, secondary
    // captures cannot be classified as cut from the primary's trigger.
    fn command_origin(&self, paired: bool) -> Option<&'static str> {
        use UtteranceKind as K;
        match (self.kind, self.origin) {
            (Source::Published(K::Command), "direct" | "ambiguous") => Some(self.origin),
            (Source::Published(K::Command), "cut")
            | (Source::Published(K::MultiRateWake), "secondary")
                if !paired
                    && self
                        .signals
                        .as_deref()
                        .is_none_or(signal_trials::Series::live_only) =>
            {
                Some(self.origin)
            }
            (Source::Published(K::Ambient), "ambient")
            | (Source::Published(K::RecoveredCommand), "recovered")
            | (Source::Published(K::FollowUp), "follow_up")
            | (Source::Incomplete { .. }, "incomplete") => Some("not_command"),
            _ => None,
        }
    }

    fn add_acoustic(&self, kind: &str, item: &mut Value, command_origin: bool) -> Option<()> {
        if self.signals.is_some() && !self.show_trials(kind, Detail::SignalBands) {
            return None;
        }
        let (coverage, pair) = signal_trials::acoustic_coverage(self)?;
        item["channel_contrast"] = json!(
            self.channels
                .as_ref()
                .map_or("missing", channels::Paired::contrast)
        );
        item["rounding_contrast"] = json!(
            self.channels
                .as_ref()
                .map_or("missing", channels::Paired::rounding_contrast)
        );
        item["trial_coverage"] = json!(coverage);
        item["pair_available"] = json!(pair);
        if command_origin {
            item["command_origin"] = json!(self.command_origin(pair)?);
        }
        Some(())
    }

    fn show_trials(&self, kind: &str, detail: Detail) -> bool {
        let turn = matches!(
            self.kind,
            Source::Published(UtteranceKind::RecoveredCommand | UtteranceKind::FollowUp)
        );
        !turn || (detail >= Detail::TurnSignals && self.origin == kind)
    }

    fn page_expiry(&self, now: u64) -> u64 {
        self.until.min(
            now.saturating_add(
                self.deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis() as u64,
            ),
        ) / 1000
    }

    // Yield to queued work and one new admission, not to every future
    // arrival. Equal positions favor the less interrupted candidate.
    fn idle_position(&self, interruptions: u8) -> (u64, u8, u64) {
        (self.resume_after.max(self.index), interruptions, self.index)
    }
}

// Rehearsal only. Never retain a model error or RPC details.
#[derive(PartialEq, Eq, Clone, Copy, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum PrimaryStatus {
    Pending,
    Ok,
    Empty,
    Failed,
    Timeout,
    Cancelled,
    Skipped,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Check {
    Ready,
    Running,
    Failed(Failure),
    Done,
}

impl Check {
    fn label(self) -> &'static str {
        match self {
            Self::Ready | Self::Running => "pending",
            Self::Done => "done",
            Self::Failed(_) => "unavailable",
        }
    }
}

// Encryption covers the short-lived centers between segments. They expire
// on loss of continuity, even when older encrypted transcripts remain.
struct Talk {
    index: u64,
    last_at: u64,
    fresh_until: Instant,
    epoch: u64,
    control: u64,
    model: Option<[u8; 32]>,
    centers: Sealed,
}

// On a backwards clock step the independent monotonic deadline still
// applies. Subtracting elapsed time also avoids overflow near u64::MAX.
fn label_remaining(now: u64, last_at: u64) -> Duration {
    MINUTE.saturating_sub(Duration::from_millis(now.saturating_sub(last_at)))
}

pub(in crate::pipeline) struct Speech<'a> {
    pub text: &'a str,
    pub vector: &'a [f32],
    pub model: &'a str,
    pub control: u64,
    pub interrupted: bool,
    pub reliable: bool,
}

// Counts dispatched idle jobs, never successful decodes. Charge even a
// busy or interrupted dispatch. No admission, consent or live path reads
// these counts. Only eligible work can use a reserved opportunity.
#[derive(Default)]
struct IdleOrder {
    passes_since_signal: u8,
    transcripts_since_comparison: u8,
    published_transcripts: u8,
    foreground_comparisons: u8,
    foreground_signals: u8,
    original_signals: u8,
    ambient_originals: u8,
    variant_position: u8,
}

fn streak(count: u8, continued: bool) -> u8 {
    if continued {
        count.saturating_add(1)
    } else {
        0
    }
}

pub(super) struct Archive {
    cipher: Cipher,
    audio_format: audio::Format,
    #[cfg(test)]
    passive: Option<passive::Store>,
    count: u64,
    max_bytes: usize,
    used: usize,
    rows: VecDeque<Segment>,
    order: IdleOrder,
    talks: HashMap<usize, Talk>,
    skipped: u32,
    unverified: u32,
    boundary: u32,
    unreadable: u32,
    evicted: ArchiveWorkRows,
    expired: ArchiveWorkRows,
    erased: VecDeque<(Instant, [u8; 32])>,
}

fn readable(text: &str) -> bool {
    // Match browser trimming as well as Rust whitespace.
    text.len() <= MAX_TEXT && text.chars().any(|c| !c.is_whitespace() && c != '\u{feff}')
}

fn fingerprint(id: &str) -> [u8; 32] {
    let mut hash = [0; 32];
    hash.copy_from_slice(digest(&SHA256, id.as_bytes()).as_ref());
    hash
}

impl Archive {
    pub(super) fn new() -> Option<Self> {
        Some(Self {
            cipher: Cipher::new()?,
            audio_format: audio::Format::Raw,
            #[cfg(test)]
            passive: None,
            count: 0,
            max_bytes: LIMIT_MIB as usize * 1024 * 1024,
            used: 0,
            rows: VecDeque::new(),
            order: IdleOrder::default(),
            talks: HashMap::new(),
            skipped: 0,
            unverified: 0,
            boundary: 0,
            unreadable: 0,
            evicted: ArchiveWorkRows::default(),
            expired: ArchiveWorkRows::default(),
            erased: VecDeque::new(),
        })
    }

    #[cfg(test)]
    pub(super) fn enable_compact_audio(&mut self) {
        assert!(
            self.count == 0 && self.used == 0 && self.rows.is_empty(),
            "choose the format before the first row"
        );
        assert!(matches!(self.audio_format, audio::Format::Raw));
        self.audio_format = audio::Format::Compact;
    }

    pub(super) fn retained_rows(&self) -> usize {
        self.rows.len()
    }

    /// Speaker centers may expire during an unrelated review. Arm the same
    /// two deadlines both while idle and while an RPC is in flight.
    fn next_label(&self, now: u64, clock: Instant) -> Option<Instant> {
        self.talks
            .values()
            .map(|t| t.fresh_until.min(clock + label_remaining(now, t.last_at)))
            .min()
    }

    pub(super) fn idle_wait(&self, now: u64, limit: Duration) -> Duration {
        let clock = Instant::now();
        self.next_label(now, clock)
            .map_or(limit, |at| at.saturating_duration_since(clock).min(limit))
    }

    pub(super) fn retire_labels(&mut self, now: u64) -> Option<Instant> {
        let clock = Instant::now();
        self.talks
            .retain(|_, t| t.fresh_until > clock && !label_remaining(now, t.last_at).is_zero());
        self.next_label(now, clock)
    }

    #[cfg(test)]
    pub(super) fn rw7_running(&self, now: u64) -> bool {
        // Preserve RW7's original eligibility for its synthetic overlap,
        // including the label reservation from before independent expiry.
        self.rows
            .iter()
            .any(|r| r.comparison.check == Check::Running)
            && self.talks.values().all(|t| {
                t.fresh_until > Instant::now() + super::COMPARISON_RPC
                    && !label_remaining(now, t.last_at).is_zero()
            })
            && self.erased.iter().all(|(until, _)| *until > Instant::now())
    }

    #[cfg(test)]
    pub(super) fn cap_at_current_usage(&mut self) {
        self.max_bytes = self.used;
    }

    #[cfg(test)]
    pub(super) fn cap_synthetic_bytes(&mut self, bytes: usize) {
        assert!(self.count == 0 && self.rows.is_empty() && self.used == 0);
        assert!((1..=self.max_bytes).contains(&bytes));
        self.max_bytes = bytes;
    }

    #[cfg(test)]
    pub(super) fn synthetic_usage(&self) -> usize {
        self.used
    }

    // RW27 observes only the existing serial worker. Never put this
    // ordinal in an RPC, page, log or aggregate.
    #[cfg(test)]
    pub(super) fn running_synthetic_row(&self) -> usize {
        let mut running = self.rows.iter().flat_map(|row| {
            let trials = row.signals.iter().flat_map(|s| s.assigned_checks());
            [row.check, row.comparison.check]
                .into_iter()
                .chain(trials)
                .filter(|check| *check == Check::Running)
                .map(|_| row.index)
        });
        let Some(index) = running.next() else {
            panic!("no running archive job")
        };
        assert!(running.next().is_none());
        index as usize - 1
    }

    /// A caller outside the review worker must interrupt an in-flight
    /// read if a wall-clock jump removed audio during this operation.
    #[must_use = "interrupt a concurrent read if any audio expired"]
    pub(super) fn purge(&mut self, now: u64) -> bool {
        self.purge_for(now, Purge::Strict)
    }

    // Return whether to interrupt. The single consumer identifies its own
    // comparison. A reader needs exactly one surviving comparison under
    // this same lock and must still interrupt on an early wall-clock expiry.
    #[must_use]
    pub(super) fn purge_for(&mut self, now: u64, scope: Purge) -> bool {
        let mut running = None;
        let mut removed = false;
        let mut interrupt = false;
        #[cfg(test)]
        let before = self.rows.len();
        let _ = self.retire_labels(now);
        let clock = Instant::now();
        self.erased.retain(|(until, _)| *until > clock);
        self.rows.retain(|row| {
            let keep = row.deadline > clock && row.until > now;
            if keep {
                if row.comparison.check == Check::Running {
                    interrupt |= running.replace(row.index).is_some();
                }
            } else {
                removed = true;
                interrupt |= (matches!(scope, Purge::Observer) && row.deadline > clock)
                    || !row.settled_conversation();
                work::record(&mut self.expired, row);
                self.used = self.used.saturating_sub(row.bytes);
            }
            keep
        });
        #[cfg(test)]
        if let Some(store) = &mut self.passive {
            store.expire(now);
            if self.rows.len() != before {
                self.rw29_reconcile();
            }
        }
        match scope {
            Purge::Strict => removed,
            Purge::Observer => removed && (interrupt || running.is_none()),
            Purge::Comparison(id) => interrupt || running != Some(id),
        }
    }

    pub(super) fn forget(&mut self, id: &str) {
        let key = fingerprint(id);
        if self.erased.len() >= MAX_ROWS {
            self.erased.pop_front();
        }
        self.erased.push_back((Instant::now() + MINUTE, key));
        self.rows.retain(|row| {
            if row.turn != key {
                return true;
            }
            self.used = self.used.saturating_sub(row.bytes);
            if let Some(group) = row.session {
                self.talks.retain(|_, t| t.index != group);
            }
            false
        });
        #[cfg(test)]
        if let Some(store) = &mut self.passive {
            store.forget(key);
            self.rw29_reconcile();
        }
    }

    // This reservation is strictly for audio. Speaker centers have a
    // separate timer on the consumer even during a long comparison.
    #[cfg(test)]
    pub(super) fn next_deadline(&self, now: u64, clock: Instant) -> Option<Instant> {
        self.deadline_for(now, clock, false)
    }

    pub(super) fn deadline_for(
        &self,
        now: u64,
        clock: Instant,
        comparison: bool,
    ) -> Option<Instant> {
        self.rows
            .iter()
            .filter(|r| !comparison || !r.settled_conversation())
            .map(|r| {
                let left = Duration::from_millis(r.until.saturating_sub(now));
                r.deadline.min(clock + left.min(LIFETIME))
            })
            .min()
    }

    fn label(&mut self, row: &mut Segment, u: &AudioUtterance, s: Speech<'_>) -> Option<()> {
        let model = (!s.model.is_empty()).then(|| fingerprint(s.model));
        let now = Instant::now();
        let previous = self.talks.remove(&row.room).filter(|last| {
            !s.interrupted
                && last.epoch == u.capture_epoch
                && last.control == s.control
                && (model.is_none() || last.model.is_none() || last.model == model)
                && last.fresh_until > now
                && crate::ambient::session::same_capture_window(last.last_at, row.at)
        });
        // A missing encoder can leave a gap in labels, never reassign or
        // compare vectors from two different encoders.
        let model = model.or_else(|| previous.as_ref().and_then(|t| t.model));
        let (group, mut speakers) = match previous {
            Some(talk) => {
                let Some(speakers) = self
                    .cipher
                    .open(talk.index, row.room, Part::Centers, &talk.centers)
                    .and_then(|plain| serde_json::from_slice::<Speakers>(&plain).ok())
                else {
                    // Do not reuse a broken label mapping. The independently
                    // sealed recording and its words remain usable.
                    self.unreadable = self.unreadable.saturating_add(1);
                    tracing::warn!("retired an unreadable conversation label set");
                    row.session = Some(row.index);
                    row.interrupted = true;
                    row.voice = None;
                    return Some(());
                };
                (talk.index, speakers)
            }
            None => (row.index, Speakers::default()),
        };
        let voiced = ((row.duration_ms as f32) * u.speech_ratio) as u32;
        row.voice = speakers.label(s.vector, voiced, s.reliable);
        row.session = Some(group);
        row.continuation = u.continues_segment && group != row.index;
        row.interrupted = s.interrupted || (u.continues_segment && !row.continuation);
        let serialized = Zeroizing::new(serde_json::to_vec(&speakers).ok()?);
        let centers = self
            .cipher
            .seal(group, row.room, Part::Centers, &serialized)?;
        self.talks.insert(
            row.room,
            Talk {
                index: group,
                last_at: row.at,
                fresh_until: now + MINUTE,
                epoch: u.capture_epoch,
                control: s.control,
                model,
                centers,
            },
        );
        Some(())
    }

    // Apply pre-roll and the earlier ALSA bound before doing any private
    // inference. Insertion checks the consent boundary again after both
    // models. The caller separately rechecks the ambient control revision.
    pub(super) fn verified(
        &mut self,
        room: usize,
        since: u64,
        u: &AudioUtterance,
        now: u64,
    ) -> bool {
        let start = u.audio_start_bound_unix_ms;
        if start != 0
            && since > 0
            && start > since
            && start <= u.captured_at_unix_ms
            && u.captured_at_unix_ms <= now
            && now - start < NEWEST_UNIX_MS
        {
            return true;
        }
        self.record_skip(room, since, u, now);
        false
    }

    pub(super) fn insert_evaluation(
        &mut self,
        room: usize,
        since: u64,
        u: &AudioUtterance,
        now: u64,
        scheduled: bool,
    ) -> bool {
        let status = if scheduled {
            PrimaryStatus::Pending
        } else {
            PrimaryStatus::Skipped
        };
        self.insert_inner(room, since, u, now, None, Some(status))
    }

    pub(super) fn cancel_evaluations(&mut self) {
        for row in &mut self.rows {
            if row.primary_status == Some(PrimaryStatus::Pending) {
                row.primary_status = Some(PrimaryStatus::Cancelled);
            }
        }
    }

    pub(super) fn insert(
        &mut self,
        room: usize,
        since: u64,
        u: &AudioUtterance,
        now: u64,
        speech: Option<Speech<'_>>,
    ) -> bool {
        self.insert_inner(room, since, u, now, speech, None)
    }

    fn insert_inner(
        &mut self,
        room: usize,
        since: u64,
        u: &AudioUtterance,
        now: u64,
        speech: Option<Speech<'_>>,
        primary_status: Option<PrimaryStatus>,
    ) -> bool {
        // Review::store holds the lock and checks the row count on failure.
        // A successful insert interrupts through the live activity path.
        let _ = self.purge(now);
        let key = fingerprint(&u.utterance_id);
        if self.erased.iter().any(|(_, hash)| *hash == key)
            || self.rows.iter().any(|row| row.turn == key)
        {
            return false;
        }
        #[cfg(test)]
        if self.passive.as_ref().is_some_and(|s| s.contains(key)) {
            return false;
        }
        if !self.verified(room, since, u, now) {
            return false;
        }
        if self
            .try_insert(room, u, now, speech, primary_status)
            .is_some()
        {
            return true;
        }
        self.record_skip(room, since, u, now);
        false
    }

    fn record_skip(&mut self, room: usize, since: u64, u: &AudioUtterance, now: u64) {
        if u.kind() == UtteranceKind::Ambient {
            self.talks.remove(&room);
        }
        self.skipped = self.skipped.saturating_add(1);
        let bound = u.audio_start_bound_unix_ms;
        if bound == 0 || bound > u.captured_at_unix_ms || now < u.captured_at_unix_ms {
            self.unverified = self.unverified.saturating_add(1);
        } else if since == 0 || bound <= since {
            self.boundary = self.boundary.saturating_add(1);
        }
    }

    fn try_insert(
        &mut self,
        room: usize,
        u: &AudioUtterance,
        now: u64,
        speech: Option<Speech<'_>>,
        primary_status: Option<PrimaryStatus>,
    ) -> Option<()> {
        let start = u.audio_start_bound_unix_ms;
        let ambient = u.kind() == UtteranceKind::Ambient;
        if (ambient != speech.is_some())
            || (!ambient
                && !matches!(
                    u.kind(),
                    UtteranceKind::Command
                        | UtteranceKind::FollowUp
                        | UtteranceKind::RecoveredCommand
                        | UtteranceKind::MultiRateWake
                ))
            || u.sample_rate != 16000
            || u.pcm_f32le.is_empty()
            || u.pcm_f32le.len() > MAX_PCM_BYTES
            || !u.pcm_f32le.len().is_multiple_of(4)
            || u.utterance_id.is_empty()
        {
            return None;
        }
        // The optional opposite channel is charged separately at attachment.
        // An absent or invalid response must not evict another row.
        let channels = channels::Paired::validated(u);
        let signals = signal_trials::Series::for_request(u, channels.as_ref());
        let input = self.audio_format.prepare(&u.pcm_f32le)?;
        let bytes = input.charge()
            + 3 * MAX_TEXT
            + ROW_OVERHEAD
            + signals.as_ref().map_or(0, |_| signal_trials::RESERVATION);
        #[cfg(test)]
        let bytes = self.rw29_stage(u, input.charge(), bytes)?;
        if bytes > self.max_bytes {
            return None;
        }
        self.count = self.count.checked_add(1)?;
        let index = self.count;
        let audio = input.seal(&mut self.cipher, index, room)?;
        let until = start.checked_add(LIFETIME.as_millis() as u64)?;
        let deadline =
            Instant::now().checked_add(Duration::from_millis(until.checked_sub(now)?))?;
        let mut row = Segment {
            index,
            resume_after: 0,
            turn: fingerprint(&u.utterance_id),
            room,
            at: u.captured_at_unix_ms,
            until,
            deadline,
            kind: Source::Published(u.kind()),
            origin: match u.kind() {
                UtteranceKind::Ambient => "ambient",
                UtteranceKind::RecoveredCommand => "recovered",
                UtteranceKind::FollowUp => "follow_up",
                UtteranceKind::MultiRateWake => "secondary",
                UtteranceKind::Command if u.leading_speech_cut => "cut",
                UtteranceKind::Command if u.ambiguous_source => "ambiguous",
                UtteranceKind::Command => "direct",
                _ => return None,
            },
            duration_ms: u.pcm_f32le.len().div_ceil(64) as u32,
            bytes,
            audio,
            heard: None,
            admitted: primary_status.map(|_| false),
            primary_status,
            alternative: None,
            check: Check::Ready,
            interruptions: 0,
            changed: false,
            comparison: comparison::Comparison::new(),
            channels,
            cap_levels: None,
            signals,
            session: None,
            voice: None,
            continuation: false,
            interrupted: false,
        };
        if let Some(s) = speech {
            if !readable(s.text)
                || (s.model.is_empty() && !s.vector.is_empty())
                || !(0.0..=1.0).contains(&u.speech_ratio)
            {
                return None;
            }
            row.heard = Some(
                self.cipher
                    .seal(index, room, Part::Heard, s.text.as_bytes())?,
            );
            row.comparison.named = preview::named(s.text);
            self.label(&mut row, u, s)?;
            // Label continuity can mark a previously intact segment as
            // interrupted. Decide only after the final label and text.
            row.signals = signal_trials::Series::for_conversation(u, &row);
        }
        while self.used + bytes > self.max_bytes || self.rows.len() >= MAX_ROWS {
            // Lose a discarded endpoint before displacing a published row.
            let victim = self.rows.iter().position(Segment::incomplete).unwrap_or(0);
            let removed = self.rows.remove(victim)?;
            self.used = self.used.saturating_sub(removed.bytes);
            work::record(&mut self.evicted, &removed);
            #[cfg(test)]
            if let Some(store) = &mut self.passive {
                store.retire(removed, now);
            }
        }
        // Reserve optional turn trials only from the space left after
        // ordinary admission. Never evict another row to enable them.
        if row.signals.is_none()
            && self
                .max_bytes
                .checked_sub(self.used)
                .and_then(|free| free.checked_sub(row.bytes))
                .is_some_and(|free| signal_trials::RESERVATION <= free)
            && let Some(series) = signal_trials::Series::for_turn(&row)
        {
            row.signals = Some(series);
            row.bytes += signal_trials::RESERVATION;
        }
        self.used += row.bytes;
        self.match_attempts(&mut row);
        self.rows.push_back(row);
        #[cfg(test)]
        self.rw29_reconcile();
        Some(())
    }

    /// Called under the same consent lock as a successful insert. Only the
    /// last row can issue a request, including after eviction or erasure.
    pub(super) fn other_request(
        &mut self,
        room: usize,
        u: &AudioUtterance,
        now: u64,
    ) -> Option<OtherRequest> {
        let row = self.rows.back_mut()?;
        let pair = row.channels.as_ref()?;
        let signals = row.signals.as_mut()?;
        let start = u.audio_start_bound_unix_ms;
        if row.index != self.count
            || row.room != room
            || !matches!(
                (row.origin, u.ambiguous_source),
                ("direct", false) | ("ambiguous", true)
            )
            || row.kind != Source::Published(UtteranceKind::Command)
            || Source::Published(u.kind()) != row.kind
            || u.leading_speech_cut
            || u.continues_segment
            || !u.follow_up_of.is_empty()
            || u.utterance_id.trim().is_empty()
            || u.room_id.trim().is_empty()
            || row.turn != fingerprint(&u.utterance_id)
            || start == 0
            || start > row.at
            || row.at != u.captured_at_unix_ms
            || row.at > now
            || now - start >= NEWEST_UNIX_MS
            || start.checked_add(LIFETIME.as_millis() as u64)? != row.until
            || row.deadline <= Instant::now()
            || channels::Paired::validated(u).as_ref() != Some(pair)
            // Do not request an extra transfer we already know cannot fit.
            // Nothing is charged here. Recheck after the UDS round trip.
            || signal_trials::other_reservation(pair.samples() as usize * 2)
                > self.max_bytes.saturating_sub(self.used)
        {
            return None;
        }
        // Do not keep a second plaintext fingerprint of any clip. Bind the
        // exact F32LE bytes in this call to the authenticated original.
        let original = self
            .audio_format
            .open(&self.cipher, row.index, room, &row.audio)?;
        if *original != u.pcm_f32le {
            return None;
        }
        signals.request_other(u, now)?;
        Some(OtherRequest {
            index: row.index,
            live: pair.live(),
            samples: pair.samples(),
            sha256: digest(&SHA256, &original).as_ref().try_into().ok()?,
        })
    }

    /// A bad or late response consumes the one delivery opportunity. Never
    /// insert a row or lengthen its life to accommodate the other channel.
    pub(super) fn attach_other_until(
        &mut self,
        room: usize,
        index: u64,
        pcm_s16le: &[u8],
        now: u64,
        transit: Instant,
    ) -> Delivery {
        // Session::receive checks for removal even when the attachment
        // fails. Only that caller has access to the consumer's notifier.
        let _ = self.purge(now);
        let Some(row) = self.rows.iter_mut().rev().find(|r| r.index == index) else {
            return Delivery::Rejected;
        };
        let Some(signals) = row.signals.as_mut() else {
            return Delivery::Rejected;
        };
        let Some(deadline) = signals.consume_request(now) else {
            return Delivery::Rejected;
        };
        let deadline = deadline.min(row.deadline).min(transit);
        if row.room != room
            || row.kind != Source::Published(UtteranceKind::Command)
            || !matches!(row.origin, "direct" | "ambiguous")
            || row.at > now
            || !row
                .channels
                .as_ref()
                .is_some_and(|p| p.matches_other(pcm_s16le))
            || Instant::now() >= deadline
        {
            return Delivery::Rejected;
        }
        let bytes = signal_trials::other_reservation(pcm_s16le.len());
        if bytes > self.max_bytes.saturating_sub(self.used) {
            // Concurrent offers can fit individually but not together.
            return Delivery::NoSpace;
        }
        let Some(audio) = self.cipher.seal(index, room, Part::OtherAudio, pcm_s16le) else {
            return Delivery::Rejected;
        };
        let audio = Zeroizing::new(audio);
        if Instant::now() >= deadline {
            return Delivery::Rejected;
        }
        signals.attach_other(audio, pcm_s16le.len());
        row.bytes += bytes;
        self.used += bytes;
        #[cfg(test)]
        self.rw29_reconcile();
        Delivery::Attached
    }

    // Archive-only fixtures have no wire ticket. The row and response
    // deadlines still apply, and only a stored view counts as an attachment.
    #[cfg(test)]
    fn attach_other(&mut self, room: usize, index: u64, pcm_s16le: &[u8], now: u64) -> bool {
        self.attach_other_until(
            room,
            index,
            pcm_s16le,
            now,
            Instant::now() + super::pair::TRANSIT,
        ) == Delivery::Attached
    }

    /// Fill in the first recognition when it becomes available. A missed
    /// admission never acquires authority just because it is reviewed here.
    pub(super) fn annotate(&mut self, room: usize, u: &AudioUtterance, text: &str, admitted: bool) {
        self.first_read(room, u, text, admitted, None);
    }

    pub(super) fn finish_evaluation(
        &mut self,
        room: usize,
        u: &AudioUtterance,
        result: Result<&str, tonic::Code>,
    ) {
        let (text, status) = match result {
            Ok(text) if text.len() > MAX_TEXT => ("", PrimaryStatus::Failed),
            Ok(text) if readable(text) => (text, PrimaryStatus::Ok),
            Ok(_) => ("", PrimaryStatus::Empty),
            Err(tonic::Code::DeadlineExceeded) => ("", PrimaryStatus::Timeout),
            Err(_) => ("", PrimaryStatus::Failed),
        };
        self.first_read(room, u, text, false, Some(status));
    }

    fn first_read(
        &mut self,
        room: usize,
        u: &AudioUtterance,
        text: &str,
        admitted: bool,
        status: Option<PrimaryStatus>,
    ) {
        let key = fingerprint(&u.utterance_id);
        let Some(row) = self.rows.iter_mut().rev().find(|r| {
            r.turn == key
                && r.at == u.captured_at_unix_ms
                && r.session.is_none()
                && r.room == room
                && r.kind == Source::Published(u.kind())
                && match status {
                    Some(_) => r.primary_status == Some(PrimaryStatus::Pending),
                    None => r.primary_status.is_none() && r.admitted.is_none(),
                }
        }) else {
            return;
        };
        row.admitted = Some(admitted);
        row.primary_status = status;
        if readable(text) {
            row.heard = self
                .cipher
                .seal(row.index, row.room, Part::Heard, text.as_bytes());
            if row.heard.is_some() {
                row.comparison
                    .compare_first(&self.cipher, row.index, room, text);
            } else if status.is_some() {
                row.primary_status = Some(PrimaryStatus::Failed);
            }
            // A queued first pass may finish after the idle comparison.
            if row.heard.is_some()
                && let Some(alternate) = &row.alternative
            {
                row.changed = self
                    .cipher
                    .open(row.index, room, Part::Alternative, alternate)
                    .as_deref()
                    .and_then(|bytes| std::str::from_utf8(bytes).ok())
                    .is_some_and(|other| {
                        super::vault::fingerprint(text) != super::vault::fingerprint(other)
                    });
            }
        }
    }

    // Direct archive tests pass a single explicit cutoff.
    #[cfg(test)]
    pub(super) fn next_work(
        &mut self,
        language: &str,
        now: u64,
        expiry: Instant,
    ) -> Option<super::Work> {
        self.dispatch(language, now, Some(expiry), expiry)
    }

    /// A missing or unreadable candidate never consumes both opportunities.
    /// Select one job at most and recheck the longer deadline at use.
    pub(super) fn dispatch(
        &mut self,
        language: &str,
        now: u64,
        short: Option<Instant>,
        comparison_expiry: Instant,
    ) -> Option<super::Work> {
        use super::{COMPARISON_RPC, Purpose, Work};
        let finish_by = now.saturating_add(COMPARISON_RPC.as_millis() as u64);
        let compare = |archive: &mut Self| {
            if comparison_expiry.saturating_duration_since(Instant::now()) <= COMPARISON_RPC {
                return None;
            }
            let (id, input) = archive.comparison(finish_by)?;
            Some(Work {
                id,
                input,
                purpose: Purpose::Comparison,
            })
        };
        // Only a comparison can retire unrelated settled conversations
        // during its RPC. Preserve every waiting short read. Probe signal
        // readiness without that shared expiry solely as a veto: no slot
        // is taken and views awaiting their own comparison are not ready.
        let Some(expiry) = short else {
            if comparison_expiry <= Instant::now() + COMPARISON_RPC
                || self.rows.iter().any(|r| r.check == Check::Ready)
                || self.signal_slot(now, comparison_expiry).is_some()
            {
                return None;
            }
            let job = compare(self)?;
            self.order.passes_since_signal = streak(self.order.passes_since_signal, true);
            return Some(job);
        };
        let read = |archive: &mut Self| {
            let (id, input) = archive.next(language)?;
            Some(Work {
                id,
                input,
                purpose: Purpose::Transcript,
            })
        };
        // A ready signal normally follows two other passes. Fresh requests
        // may defer it by one more pair, never by an unbounded stream.
        let passes = self.order.passes_since_signal;
        let deadline = Instant::now() + COMPARISON_RPC;
        let fresh_request = |row: &Segment| {
            // Do not wait behind a longer pass that cannot run in this window.
            row.request()
                && (row.check == Check::Ready
                    || (comparison_expiry > deadline
                        && row.comparison_fits(finish_by, deadline)
                        && row.fresh_comparison()))
        };
        // A short retry after the first read can finish before a long
        // background comparison. Waiting for both passes can repeatedly
        // put the same signal at the very end of a brief quiet interval.
        let early = passes == 1 && self.order.transcripts_since_comparison > 0;
        let due = passes >= 4 || ((passes >= 2 || early) && !self.rows.iter().any(fresh_request));
        // Authorize and open the same slot. A second scan could see a
        // different winner as the first one crosses its deadline.
        let slot = due
            .then(|| self.signal_slot(now, expiry))
            .flatten()
            .filter(|pick| !early || pick.first_retry);
        let attempted = slot.is_some();
        if let Some(job) = slot.and_then(|pick| self.take_signal(pick)) {
            self.order.passes_since_signal = 0;
            return Some(job);
        }
        let job = if comparison_expiry > deadline && self.prefer_comparison(finish_by, deadline) {
            compare(self).or_else(|| read(self))
        } else {
            read(self).or_else(|| compare(self))
        }
        .or_else(|| {
            // A failed read of a sealed blob can change its state. Never
            // attempt a second signal selection in this scheduling tick.
            if attempted || (due && !early) {
                None
            } else {
                self.next_signal(now, expiry)
            }
        })?;
        self.order.passes_since_signal = streak(passes, !matches!(job.purpose, Purpose::Signal(_)));
        Some(job)
    }

    /// After two published reads, offer a turn to the oldest background
    /// or diagnostic clip. All remain low-priority ambient work in ML.
    pub(super) fn next(&mut self, language: &str) -> Option<(u64, TranscribeRequest)> {
        let prefer_published = self.order.published_transcripts < 2;
        let row = self
            .rows
            .iter_mut()
            .filter(|r| r.check == Check::Ready)
            .min_by_key(|r| {
                (
                    r.request() != prefer_published,
                    r.idle_position(r.interruptions),
                )
            })?;
        row.resume_after = 0;
        row.check = Check::Failed(Failure::Storage);
        let pcm = self
            .audio_format
            .open(&self.cipher, row.index, row.room, &row.audio)?;
        row.check = Check::Running;
        let mut audio = Vec::with_capacity(pcm.len() + 2 * 16_000);
        audio.resize(16_000, 0);
        audio.extend_from_slice(&pcm);
        audio.resize(audio.len() + 16_000, 0);
        let command = row.request();
        self.order.published_transcripts = streak(self.order.published_transcripts, command);
        self.order.transcripts_since_comparison =
            self.order.transcripts_since_comparison.saturating_add(1);
        Some((
            row.index,
            TranscribeRequest {
                pcm_f32le: audio,
                sample_rate: 16_000,
                language: language.to_owned(),
                mode: SttMode::Ambient.into(),
                beam_size: 5,
                // Local comparison only. A vocabulary hint can also hallucinate
                // words, so the alternative is neither ground truth nor an action.
                hotwords: if command {
                    "Nexa, luz, luces, amarilla, amarillo, cálida, prendé, apagá, poné, escritorio, living, cocina, hall".into()
                } else {
                    String::new()
                },
                ..Default::default()
            },
        ))
    }

    pub(super) fn interrupted(&mut self, index: u64) {
        if let Some(r) = self.rows.iter_mut().find(|row| row.index == index)
            && r.check == Check::Running
        {
            // Barge-in and fresh speech are priority changes, not failed
            // transcriptions. Requeue only the interrupted pass.
            r.interruptions = r.interruptions.saturating_add(1);
            r.resume_after = self.count.saturating_add(1);
            r.check = Check::Ready;
        }
    }

    pub(super) fn finish(&mut self, index: u64, result: Result<&TranscribeResponse, Failure>) {
        let Some(row) = self
            .rows
            .iter_mut()
            .find(|r| r.index == index && r.check == Check::Running)
        else {
            return;
        };
        let Some(result) = row.check.accept(result) else {
            return;
        };
        let Some(alternative) =
            self.cipher
                .seal(index, row.room, Part::Alternative, result.text.as_bytes())
        else {
            row.check = Check::Failed(Failure::Storage);
            return;
        };
        let original = row
            .heard
            .as_ref()
            .and_then(|s| self.cipher.open(index, row.room, Part::Heard, s));
        row.changed = original
            .as_ref()
            .and_then(|v| std::str::from_utf8(v).ok())
            .is_some_and(|text| {
                super::vault::fingerprint(text) != super::vault::fingerprint(&result.text)
            });
        row.alternative = Some(alternative);
        row.check = Check::Done;
    }

    pub(super) fn summarize(&self, out: &mut CommandReviewStatus) {
        out.channel_totals = None;
        let mut sessions = HashSet::new();
        let mut duration = 0_u64;
        let mut retained = ArchiveWorkRows::default();
        for row in &self.rows {
            work::record(&mut retained, row);
            if let Some(pair) = &row.channels {
                pair.add(out);
            }
            if let Some(session) = row.session {
                sessions.insert(session);
                out.saved_segments += 1;
                out.voice_uncertain += u32::from(row.voice.is_none());
            } else {
                out.saved_requests += 1;
            }
            duration += u64::from(row.duration_ms);
            out.rechecked += u32::from(row.check == Check::Done);
            out.recheck_changed += u32::from(row.changed);
            out.recheck_failed += u32::from(matches!(row.check, Check::Failed(_)));
            out.comparison_completed += u32::from(row.comparison.check == Check::Done);
            out.comparison_failed += u32::from(matches!(row.comparison.check, Check::Failed(_)));
            out.comparison_changed += u32::from(row.comparison.changed);
            out.possible_wake_misses += u32::from(row.possible_miss());
        }
        out.archive_evicted = self.evicted.rows;
        out.archive_work = Some(ArchiveWork {
            retained: Some(retained),
            evicted: Some(self.evicted),
            expired: Some(self.expired),
        });
        out.archive_skipped = self.skipped;
        out.archive_unverified = self.unverified;
        out.archive_boundary = self.boundary;
        out.archive_unreadable = self.unreadable;
        out.archive_sessions = sessions.len() as u32;
        out.archive_seconds = (duration / 1000) as u32;
    }

    #[cfg(test)]
    pub(super) fn page(
        &mut self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
    ) -> Option<Value> {
        self.private_page(room, room_id, before, now, Detail::Basic)
    }

    /// Same private window and cursor as the full page. Do not call the
    /// full projection here: even a rejected reading can have valid measures.
    pub(super) fn acoustic_page(
        &self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
        command_origin: bool,
    ) -> Option<Value> {
        self.measurements(room, room_id, before, now, |row, kind, item| {
            row.add_acoustic(kind, item, command_origin)
        })
    }

    pub(super) fn contrast_page(
        &self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
        onset_only: bool,
    ) -> Option<Value> {
        self.measurements(room, room_id, before, now, |row, kind, item| {
            row.add_acoustic(kind, item, true)?;
            if onset_only {
                item["onset_contrast"] = json!(signal_trials::onset_contrast(row));
            } else {
                item["phase_contrast"] = json!(signal_trials::phase_contrast(row));
            }
            Some(())
        })
    }

    /// Both labels come from stored job states alone. Done means stored,
    /// and unavailable conveys no cause. Neither reading is reopened.
    /// The page still requires consistent acoustic trials and origins.
    pub(super) fn read_coverage_page(
        &self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
    ) -> Option<Value> {
        self.measurements(room, room_id, before, now, |row, kind, item| {
            row.add_acoustic(kind, item, true)?;
            item["read_coverage"] = json!({
                "second": row.check.label(),
                "third": row.comparison.check.label(),
            });
            Some(())
        })
    }

    /// No audio or transcript is opened, even when a measurement is absent.
    /// The two readings are inseparable. An empty array means unavailable.
    pub(super) fn spanish_page(
        &self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
    ) -> Option<Value> {
        self.measurements(room, room_id, before, now, |row, kind, item| {
            let pair = if row.request() && matches!(kind, "command" | "recovered" | "follow_up") {
                row.comparison
                    .spanish_pair(&self.cipher, row.index, row.room)
            } else {
                None
            };
            item["spanish_pair"] = pair.map_or_else(|| json!([]), |codes| json!(&*codes));
            Some(())
        })
    }

    fn measurements(
        &self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
        add: impl Fn(&Segment, &str, &mut Value) -> Option<()>,
    ) -> Option<Value> {
        let mut rows = Vec::new();
        let mut candidates = self
            .rows
            .iter()
            .rev()
            .filter(|row| row.on_page(room, before, now))
            .peekable();
        while let Some(row) = candidates.next() {
            let kind = row.page_kind()?;
            let last = rows.len() + 1 == MAX_PAGE;
            let mut item = json!({
                "room_id":room_id, "index":row.index, "kind":kind, "at_ms":row.at,
                "expires_at":row.page_expiry(now), "older":last && candidates.peek().is_some(),
            });
            add(row, kind, &mut item)?;
            rows.push(item);
            if last {
                break;
            }
        }
        Some(json!({"rows":rows}))
    }

    /// Page by immutable, window-relative sequence. Never serve keys,
    /// voice vectors, raw IDs, confidence fingerprints or audio.
    pub(super) fn private_page(
        &mut self,
        room: usize,
        room_id: &str,
        before: u64,
        now: u64,
        detail: Detail,
    ) -> Option<Value> {
        let quality_reasons = detail != Detail::Basic;
        let mut rows = Vec::new();
        let mut unreadable = HashSet::new();
        let mut candidates = self
            .rows
            .iter()
            .rev()
            .filter(|row| row.on_page(room, before, now))
            .peekable();
        while let Some(row) = candidates.next() {
            let read = |field: &Option<Sealed>, part| -> Option<Option<String>> {
                if let Some(blob) = field {
                    let bytes = self.cipher.open(row.index, row.room, part, blob)?;
                    Some(Some(std::str::from_utf8(&bytes).ok()?.to_owned()))
                } else {
                    Some(None)
                }
            };
            let (Some(text), Some(alternative), Some(third)) = (
                read(&row.heard, Part::Heard),
                read(&row.alternative, Part::Alternative),
                read(&row.comparison.result, Part::Comparison),
            ) else {
                // A single invalid tag must not expose unverified text or
                // prevent reading other, independently authenticated rows.
                unreadable.insert(row.index);
                continue;
            };
            let kind = row.page_kind()?;
            let check = row.check.label();
            let expires_at = row.page_expiry(now);
            let last = rows.len() + 1 == MAX_PAGE;
            let mut item = json!({
                "room_id":room_id,"index":row.index,"kind":kind,"at_ms":row.at,
                "duration_ms":row.duration_ms,"session":row.session,"voice":row.voice,
                "continues":row.continuation,"interrupted":row.interrupted,"admitted":row.admitted,
                "text":text,"alternative":alternative,
                "evaluation":{
                    "origin":row.origin,
                    "status":row.comparison.check.label(),
                    "text":third,
                    "changed":row.comparison.changed,
                    "possible_miss":row.possible_miss(),
                },
                "check":check,"changed":row.changed,"expires_at":expires_at,
                "older":last && candidates.peek().is_some(),
            });
            if let Some(replay) = &row.comparison.replay {
                item["evaluation"]["replay"] = json!(replay);
                if let Some(rates) = &row.comparison.rate_replay {
                    item["evaluation"]["rate_replay"] = json!(rates);
                    if detail >= Detail::LiteralProbe
                        && let Some(pair) =
                            row.comparison.literal(&self.cipher, row.index, row.room)
                    {
                        item["evaluation"]["literal_probe"] = pair;
                    }
                }
            } else if !row.incomplete() {
                // Preserve the optional field of existing private pages.
                item["evaluation"]["replay"] = Value::Null;
            }
            if let Source::Incomplete { vad_voice_ms } = row.kind {
                item["evaluation"]["vad_voice_ms"] = json!(vad_voice_ms);
                if detail == Detail::CapLevels && row.cap_levels.is_some() {
                    item["evaluation"]["cap_levels"] = row.read_cap_levels(&self.cipher)?;
                }
            }
            if let Some(status) = row.primary_status {
                item["evaluation"]["primary_status"] = json!(status);
            }
            if let Check::Failed(cause) = row.check {
                cause.project(
                    &mut item["evaluation"],
                    "second_failure",
                    "second_quality",
                    quality_reasons,
                );
            }
            if let Check::Failed(cause) = row.comparison.check {
                cause.project(
                    &mut item["evaluation"],
                    "third_failure",
                    "third_quality",
                    quality_reasons,
                );
            }
            if let Some(pair) = &row.channels {
                item["channels"] = pair.card();
            }
            if let Some(series) = &row.signals
                && row.show_trials(kind, detail)
            {
                item["signal_trials"] = series.card(&self.cipher, row, detail);
            }
            rows.push(item);
            if last {
                break;
            }
        }
        if !unreadable.is_empty() {
            self.rows.retain(|r| {
                if !unreadable.contains(&r.index) {
                    return true;
                }
                self.used = self.used.saturating_sub(r.bytes);
                self.unreadable = self.unreadable.saturating_add(1);
                if let Some(session) = r.session {
                    self.talks.retain(|_, t| t.index != session);
                }
                false
            });
            #[cfg(test)]
            self.rw29_reconcile();
        }
        Some(json!({"rows":rows}))
    }
}

#[cfg(test)]
mod tests;
