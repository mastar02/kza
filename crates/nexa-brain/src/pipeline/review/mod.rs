//! Local, opt-in command and conversation review. No replay reaches the turn router,
//! household worker, LLM, audio player, event stream or Home Assistant.
mod archive;
mod consent;
pub(crate) mod pair;
mod speakers;
mod vault;

use std::{
    fmt, io,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use nexa_llm::CancellationToken;
use nexa_proto::v1::{
    AudioUtterance, CommandReviewStatus, SetCommandReviewRequest, SttMode, TranscribeRequest,
    UtteranceKind,
};
use ring::rand::{SecureRandom, SystemRandom};
use tokio::{
    sync::{Notify, RwLock, RwLockReadGuard},
    time::Instant,
};
use tonic::Status;
use zeroize::Zeroize;

use self::{
    consent::Mode,
    vault::{Trial, Vault},
};
use crate::{Brain, BrainClock, unsigned};

const IDLE: Duration = Duration::from_secs(5);
const MIN_GAP: Duration = Duration::from_secs(1);
const MAX_PCM_BYTES: usize = 16_000 * 4 * 7;
const ACTIVE_RPC: Duration = crate::clients::ACTIVE_REVIEW_RPC;
// Includes a lazy, local CPU model load. Only completed conversations
// can expire during this reservation, under the consumer's own timer.
const COMPARISON_RPC: Duration = crate::clients::PRIVATE_COMPARISON_RPC;

// Status and transcript pages can win the expiry timer race. A reader
// never decides which row is running or bypasses a mutation notice.
#[derive(Clone, Copy)]
enum Purge {
    Strict,
    Observer,
    Comparison(u64),
}

struct State {
    generation: String,
    // An explicitly private household never falls back to durable profiles
    // after a pause, including a pause requested by a legacy dashboard.
    private: bool,
    window: Option<Vault>,
    persistence_failed: bool,
    last_live: Instant,
    pending_changes: usize,
    closing: bool,
    failed_job: bool,
    // A private, connection-scoped address. No PCM or transport keys here.
    pair: Option<pair::Sink>,
    // Only boot-time rehearsal uses this child of the encrypted window.
    // Revoke queued and running reads together, also on erasure within a window.
    evaluation: Option<CancellationToken>,
}

impl State {
    fn stable(&self) -> bool {
        self.pending_changes == 0 && !self.closing && !self.persistence_failed
    }

    fn private_ready(&self) -> bool {
        self.private && self.stable()
    }

    fn paired_window(&self, generation: &str, shutdown: &CancellationToken) -> Option<&Vault> {
        let window = self.window.as_ref()?;
        (self.generation == generation
            && self.private_ready()
            && self.last_live + IDLE <= Instant::now()
            && !shutdown.is_cancelled()
            && !window.closed.is_cancelled())
        .then_some(window)
    }

    fn evaluation_window(&mut self) -> Option<CancellationToken> {
        if !self.private_ready() {
            return None;
        }
        let window = self.window.as_ref()?;
        window.archive.as_ref()?;
        Some(
            self.evaluation
                .get_or_insert_with(|| window.closed.child_token())
                .clone(),
        )
    }

    fn revoke_evaluation(&mut self) {
        self.pair = None;
        if let Some(token) = self.evaluation.take() {
            token.cancel();
            if let Some(archive) = self
                .window
                .as_mut()
                .and_then(|window| window.archive.as_mut())
            {
                archive.cancel_evaluations();
            }
        }
    }
}

pub(crate) struct Review {
    marker: PathBuf,
    scope: Vec<String>,
    state: Mutex<State>,
    transition: RwLock<()>,
    change: Notify,
    // Only wake a parked consumer for a new diagnostic. Live activity,
    // erasure and consent changes still interrupt work through `change`.
    incomplete_ready: Notify,
}

// Register synchronously before spawning so a disconnected client cannot
// lose a queued pause to an orderly service restart.
struct Change(Arc<Review>);

impl Drop for Change {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.pending_changes = state.pending_changes.saturating_sub(1);
    }
}

// Never derive Debug on anything containing a key, ciphertext or speech.
impl fmt::Debug for Review {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Review").finish_non_exhaustive()
    }
}

fn revision() -> Option<String> {
    let mut bytes = [0_u8; 16];
    SystemRandom::new().fill(&mut bytes).ok()?;
    Some(u128::from_le_bytes(bytes).to_string())
}

fn start(now: u64, private: bool) -> Option<Vault> {
    let mut window = Vault::new(now)?;
    if private {
        window.archive = Some(archive::Archive::new()?);
    }
    Some(window)
}

impl Review {
    pub(crate) async fn open(marker: PathBuf, mut scope: Vec<String>, now: u64) -> Arc<Self> {
        scope.sort_unstable();
        let generation = revision().unwrap_or_default();
        let saved = tokio::task::spawn_blocking({
            let marker = marker.clone();
            let scope = scope.clone();
            let generation = generation.clone();
            move || consent::load(&marker, &scope, &generation)
        })
        .await
        .ok()
        .and_then(Result::ok);
        // Unknown/corrupt consent is never an invitation to resume legacy storage.
        let private = matches!(saved, None | Some(Mode::Private | Mode::Guests));
        let active = matches!(saved, Some(Mode::Private | Mode::Commands));
        let window = if active && !generation.is_empty() && !scope.is_empty() {
            start(now, private)
        } else {
            None
        };
        let persistence_failed = saved.is_none() || active && window.is_none();
        if persistence_failed {
            tracing::warn!(
                "command review paused: cannot verify consent or start encrypted session"
            );
        }
        Arc::new(Self {
            marker,
            scope,
            state: Mutex::new(State {
                generation,
                private,
                window,
                persistence_failed,
                last_live: Instant::now(),
                pending_changes: 0,
                closing: false,
                failed_job: false,
                pair: None,
                evaluation: None,
            }),
            transition: RwLock::new(()),
            change: Notify::new(),
            incomplete_ready: Notify::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poison| {
            let mut state = poison.into_inner();
            state.pair = None;
            state.window = None;
            state.persistence_failed = true;
            state.private = true;
            self.state.clear_poison();
            state
        })
    }

    // The consumer checks both clocks before issuing a read and creates
    // its notification before taking the state lock. Report interruptions
    // even when the operation itself fails. Never leave a permit that
    // would cancel a future, unrelated read.
    fn interrupt_expired(&self, interrupt: bool) {
        if interrupt {
            self.change.notify_waiters();
        }
    }

    fn snapshot(&self, now: u64) -> CommandReviewStatus {
        let mut state = self.lock();
        let mut result = CommandReviewStatus {
            enabled: state.window.is_some(),
            private_mode: state.private,
            archive_limit_mib: archive::LIMIT_MIB,
            revision: state.generation.clone(),
            capacity: vault::LIMIT as u32,
            max_hours: vault::MAX_HOURS,
            rooms: self.scope.len() as u32,
            persistence_failed: state.persistence_failed,
            ..Default::default()
        };
        let scope = if state.private_ready() {
            Purge::Observer
        } else {
            Purge::Strict
        };
        if let Some(window) = state.window.as_mut() {
            self.interrupt_expired(window.purge_for(now, scope));
            window.summarize(&mut result);
        }
        result
    }

    pub(crate) async fn status(&self, now: u64) -> CommandReviewStatus {
        let _gate = self.transition.read().await;
        self.snapshot(now)
    }

    // Serialize the final legacy observation with a switch to private mode.
    // Parallel rooms remain independent while legacy storage is enabled.
    pub(crate) async fn legacy_observation(&self) -> Option<RwLockReadGuard<'_, ()>> {
        let guard = self.transition.read().await;
        (self.ambient_path() == AmbientPath::Legacy).then_some(guard)
    }

    pub(super) fn job_failed(&self) {
        self.lock().failed_job = true;
    }

    fn register_change(self: &Arc<Self>) -> Result<Change, Status> {
        let mut state = self.lock();
        if state.closing {
            return Err(Status::unavailable("review shutting down"));
        }
        state.revoke_evaluation();
        state.pending_changes += 1;
        // Cancel background reads before a queued privacy change can wait
        // behind another transition or a legacy observer.
        self.change.notify_waiters();
        Ok(Change(Arc::clone(self)))
    }

    // A pending transition vetoes handoff even before its task is polled.
    // Once closing is set, no later request can falsely acknowledge a pause.
    pub(crate) async fn handoff_after_drain(&self) -> io::Result<()> {
        let generation = {
            let mut state = self.lock();
            state.closing = true;
            state.pair = None;
            if !state.private || state.persistence_failed || state.window.is_none() {
                return Ok(());
            }
            state.window = None;
            if state.pending_changes != 0 || state.failed_job {
                tracing::warn!("review left paused after incomplete drain");
                return Ok(());
            }
            state.generation.clone()
        };
        let path = self.marker.clone();
        let scope = self.scope.clone();
        tokio::task::spawn_blocking(move || consent::handoff(&path, &scope, &generation)).await?
    }

    pub(crate) async fn configure(
        self: &Arc<Self>,
        req: SetCommandReviewRequest,
        clock: Arc<dyn BrainClock>,
    ) -> Result<CommandReviewStatus, Status> {
        let enabled = req
            .enabled
            .ok_or_else(|| Status::invalid_argument("missing review state"))?;
        if !enabled && req.conversation_consent_confirmed {
            return Err(Status::invalid_argument("unexpected guest confirmation"));
        }
        if enabled && (!req.consent_confirmed || self.scope.is_empty()) {
            return Err(Status::failed_precondition("all occupants must consent"));
        }
        // Finish the transition even on a disconnected dashboard. Pausing is
        // unconditional. Resuming requires the exact current revision.
        let change = self.register_change()?;
        tokio::spawn(async move {
            let this = &change.0;
            let _gate = this.transition.write().await;
            if this.lock().closing {
                return Err(Status::unavailable("review shutting down"));
            }
            let current = this.snapshot(unsigned(clock.now()));
            if enabled && (current.revision.is_empty() || req.expected_revision != current.revision)
            {
                return Err(Status::aborted("review control changed"));
            }
            if enabled && current.private_mode && !req.conversation_consent_confirmed {
                return Err(Status::failed_precondition(
                    "new conversation consent required",
                ));
            }
            let private = current.private_mode || req.conversation_consent_confirmed;
            if enabled && current.enabled && current.private_mode == private {
                return Ok(current);
            }
            let mode = match (enabled, private) {
                (true, true) => Mode::Private,
                (false, true) => Mode::Guests,
                (true, false) => Mode::Commands,
                (false, false) => Mode::Off,
            };
            let generation = revision().unwrap_or_default();
            let mut pending = if enabled {
                if generation.is_empty() {
                    return Err(Status::unavailable("session nonce unavailable"));
                }
                Some(
                    start(0, private)
                        .ok_or_else(|| Status::unavailable("encryption unavailable"))?,
                )
            } else {
                None
            };
            {
                let mut state = this.lock();
                state.generation = generation.clone();
                state.private = private;
                state.window = None;
            }
            this.change.notify_one();
            let path = this.marker.clone();
            let scope = this.scope.clone();
            let written = tokio::task::spawn_blocking(move || {
                consent::save(&path, &scope, mode, &generation)
            })
            .await;
            let now = unsigned(clock.now());
            {
                let mut state = this.lock();
                state.persistence_failed = !matches!(written, Ok(Ok(())));
                if state.persistence_failed {
                    tracing::error!(
                        enabled,
                        "command review paused: cannot persist consent change"
                    );
                } else if !state.closing {
                    if let Some(w) = pending.as_mut() {
                        w.since_ms = now;
                    }
                    state.window = pending;
                }
            }
            this.change.notify_one();
            Ok(this.snapshot(now))
        })
        .await
        .map_err(|_| Status::internal("review transition failed"))?
    }

    pub(crate) fn forget(&self, turn: &str) {
        let mut state = self.lock();
        state.revoke_evaluation();
        if let Some(w) = state.window.as_mut() {
            w.forget(turn);
            self.change.notify_one();
        }
    }

    pub(super) fn activity(&self) {
        // Publish the interrupt under the same lock as the completion fence.
        let mut state = self.lock();
        state.last_live = Instant::now();
        self.change.notify_one();
    }

    fn in_scope(&self, u: &AudioUtterance, now: u64) -> bool {
        u.kind() == UtteranceKind::Command
            && u.sample_rate == 16_000
            && !u.pcm_f32le.is_empty()
            && u.pcm_f32le.len() <= MAX_PCM_BYTES
            && u.pcm_f32le.len().is_multiple_of(4)
            && self.scope.contains(&u.room_id)
            && matches!(now.checked_sub(u.captured_at_unix_ms), Some(0..10_000))
    }

    // The wake can already be nearly 10 s old. Allow up to another 10 s
    // for the prefix, delivery and queues, within the vault's 60 s reserve.
    fn audio_start(u: &AudioUtterance, now: u64) -> Option<u64> {
        let start = u.audio_start_bound_unix_ms;
        (start > 0
            && start <= u.captured_at_unix_ms
            && matches!(now.checked_sub(start), Some(0..20_000)))
        .then_some(start)
    }

    /// A live, unresolved status question is processed transiently. It is
    /// never added to the comparison window or treated as training truth.
    pub(super) fn reread(
        &self,
        u: &AudioUtterance,
        language: &str,
        now: u64,
    ) -> Option<(TranscribeRequest, nexa_llm::CancellationToken, u32)> {
        let mut state = self.lock();
        if !state.stable() {
            return None;
        }
        let window = state.window.as_mut()?;
        if !self.in_scope(u, now)
            || window.since_ms == 0
            || Self::audio_start(u, now)? <= window.since_ms
        {
            return None;
        }
        self.interrupt_expired(window.purge(now));
        let mut status = CommandReviewStatus::default();
        window.summarize(&mut status);
        let padding = status.preferred_padding_ms;
        let mut bytes = vec![0; padding as usize * 64];
        bytes.extend_from_slice(&u.pcm_f32le);
        Some((request(bytes, language), window.closed.clone(), padding))
    }

    pub(super) fn retain(&self, u: &AudioUtterance, text: &str, now: u64) {
        let mut state = self.lock();
        if !state.stable() {
            return;
        }
        let Some(window) = state.window.as_mut() else {
            return;
        };
        if !self.in_scope(u, now) {
            return;
        }
        let Some(start) = Self::audio_start(u, now).filter(|_| window.since_ms != 0) else {
            window.skipped_unverified = window.skipped_unverified.saturating_add(1);
            return;
        };
        if start <= window.since_ms {
            window.skipped_boundary = window.skipped_boundary.saturating_add(1);
            return;
        }
        self.interrupt_expired(window.purge(now));
        if window
            .save(&u.utterance_id, &u.pcm_f32le, text, now)
            .is_none()
        {
            tracing::warn!("skipped command review sample: encryption unavailable");
        }
        self.change.notify_one();
    }
}

fn request(pcm_f32le: Vec<u8>, language: &str) -> TranscribeRequest {
    TranscribeRequest {
        include_wake_rates: false,
        include_trial_voice: false,
        spanish_pair_recipe: 0,
        include_literal_probe: false,
        pcm_f32le,
        sample_rate: 16_000,
        language: language.to_owned(),
        mode: SttMode::Command.into(),
        beam_size: crate::COMMAND_STT_BEAM_SIZE,
        initial_prompt: crate::COMMAND_STT_INITIAL_PROMPT.to_owned(),
        hotwords: crate::COMMAND_STT_HOTWORDS.to_owned(),
    }
}

/// Private capture never falls back to legacy persistent observation when
/// consent is missing or an in-flight turn crosses a generation boundary.
#[derive(PartialEq, Eq)]
pub(super) enum AmbientPath {
    Legacy,
    Private(String),
    Paused,
}

pub(super) use archive::Speech;

enum Capture<'a> {
    Attempt,
    Rehearsal { scheduled: bool },
    Conversation(&'a str, Speech<'a>),
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PageRequest {
    view: String,
    room_id: String,
    revision: String,
    before: u64,
    #[serde(default, deserialize_with = "explicit_detail")]
    quality_reasons: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    channel_timing: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    trial_voice: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    turn_signals: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    voice_bounds: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    signal_bands: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    acoustic_only: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    command_origin: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    read_coverage: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    literal_probe: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    cap_levels: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    spanish_pair: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    phase_contrast: bool,
    #[serde(default, deserialize_with = "explicit_detail")]
    onset_contrast: bool,
}

fn explicit_detail<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    match <bool as serde::Deserialize>::deserialize(d)? {
        true => Ok(true),
        false => Err(serde::de::Error::custom(
            "invalid private transcript request",
        )),
    }
}

impl Review {
    pub(crate) fn permits_legacy(&self) -> bool {
        self.ambient_path() == AmbientPath::Legacy
    }

    pub(super) fn ambient_path(&self) -> AmbientPath {
        let state = self.lock();
        if !state.stable() {
            return AmbientPath::Paused;
        }
        if !state.private {
            return AmbientPath::Legacy;
        }
        if state.window.as_ref().is_some_and(|w| w.archive.is_some()) {
            AmbientPath::Private(state.generation.clone())
        } else {
            AmbientPath::Paused
        }
    }

    fn store(&self, state: &mut State, u: &AudioUtterance, now: u64, capture: Capture<'_>) -> bool {
        if !state.private_ready() {
            return false;
        }
        let Some(room) = self.scope.iter().position(|id| id == &u.room_id) else {
            return false;
        };
        let Some(window) = state.window.as_mut() else {
            return false;
        };
        #[cfg(test)]
        let before = tests::rw3::rw7::before(window, &capture, now);
        let Some(archive) = window.archive.as_mut() else {
            return false;
        };
        let retained = archive.retained_rows();
        let saved = match capture {
            Capture::Attempt => archive.insert(room, window.since_ms, u, now, None),
            Capture::Rehearsal { scheduled } => {
                archive.insert_evaluation(room, window.since_ms, u, now, scheduled)
            }
            Capture::Conversation(generation, speech) => {
                generation == state.generation
                    && archive.insert(room, window.since_ms, u, now, Some(speech))
            }
        };
        if saved {
            state.last_live = Instant::now();
            if let Some(link) = &mut state.pair
                && self.in_scope(u, now)
            {
                link.offer(archive, room, u, now);
            }
            #[cfg(test)]
            if tests::rw3::rw7::deferred(window, before, now) {
                self.incomplete_ready.notify_one();
                return true;
            }
            self.change.notify_one();
        } else {
            self.interrupt_expired(archive.retained_rows() < retained);
        }
        saved
    }

    pub(super) fn attempt(&self, u: &AudioUtterance, now: u64) {
        self.store(&mut self.lock(), u, now, Capture::Attempt);
    }

    pub(super) fn evaluation_window(&self) -> Option<CancellationToken> {
        self.lock().evaluation_window()
    }

    /// Only a successful insert in this exact private window permits the
    /// rehearsal's primary read. No authority to route or act is returned.
    pub(super) fn evaluation_attempt(
        &self,
        u: &AudioUtterance,
        now: u64,
        scheduled: bool,
    ) -> Option<CancellationToken> {
        let mut state = self.lock();
        let closed = state.evaluation_window()?;
        let saved = self.store(&mut state, u, now, Capture::Rehearsal { scheduled });
        (saved && scheduled).then_some(closed)
    }

    pub(super) fn private_source_allowed(
        &self,
        u: &AudioUtterance,
        now: u64,
        generation: &str,
        resumed: u64,
        evaluation: Option<&CancellationToken>,
    ) -> bool {
        let mut state = self.lock();
        // A pending pause may have revoked this work before it can replace
        // the generation. A biased select alone cannot interrupt a poll.
        if !state.private_ready()
            || generation != state.generation
            || evaluation.is_some_and(CancellationToken::is_cancelled)
        {
            return false;
        }
        let Some(room) = self.scope.iter().position(|id| id == &u.room_id) else {
            return false;
        };
        let Some(window) = state.window.as_mut() else {
            return false;
        };
        let since = window.since_ms.max(resumed);
        window
            .archive
            .as_mut()
            .is_some_and(|a| a.verified(room, since, u, now))
    }

    pub(super) fn speech(
        &self,
        u: &AudioUtterance,
        now: u64,
        generation: &str,
        speech: Speech<'_>,
        evaluation: Option<&CancellationToken>,
    ) -> bool {
        let mut state = self.lock();
        if evaluation.is_some_and(CancellationToken::is_cancelled) {
            return false;
        }
        self.store(
            &mut state,
            u,
            now,
            Capture::Conversation(generation, speech),
        )
    }

    pub(super) fn annotate(&self, u: &AudioUtterance, text: &str, admitted: bool, now: u64) {
        self.annotate_locked(&mut self.lock(), u, now, |archive, room| {
            archive.annotate(room, u, text, admitted)
        });
    }

    pub(super) fn finish_evaluation(
        &self,
        closed: &CancellationToken,
        u: &AudioUtterance,
        result: Result<&str, tonic::Code>,
        now: u64,
    ) {
        let mut state = self.lock();
        // The same lock serializes a late answer against revoke and replacement.
        if !closed.is_cancelled() {
            self.annotate_locked(&mut state, u, now, |archive, room| {
                archive.finish_evaluation(room, u, result)
            });
        }
    }

    fn annotate_locked(
        &self,
        state: &mut State,
        u: &AudioUtterance,
        now: u64,
        write: impl FnOnce(&mut archive::Archive, usize),
    ) {
        if state.private_ready()
            && let Some(window) = state.window.as_mut()
            && let Some(archive) = window.archive.as_mut()
        {
            self.interrupt_expired(archive.purge(now));
            if let Some(room) = self.scope.iter().position(|id| id == &u.room_id) {
                write(archive, room);
            }
        }
    }

    pub(crate) fn transcript_page(&self, body: &str, now: u64) -> Result<String, Status> {
        let started = Instant::now();
        let invalid = || Status::invalid_argument("invalid private transcript request");
        let q: PageRequest = serde_json::from_str(body).map_err(|_| invalid())?;
        // Serde also permits positional struct decoding. This capability
        // requires the explicit field name in a private request object.
        if q.view != "private_review"
            || q.revision.is_empty()
            || (q.quality_reasons && !body.trim_start().starts_with('{'))
            || (q.channel_timing && !q.quality_reasons)
            || (q.trial_voice && !q.channel_timing)
            || (q.turn_signals && !q.trial_voice)
            || (q.voice_bounds && !q.turn_signals)
            || (q.signal_bands && !q.voice_bounds)
            || (q.acoustic_only && !q.signal_bands)
            || (q.command_origin && !q.acoustic_only)
            || (q.read_coverage && !q.command_origin)
            || (q.phase_contrast && (!q.command_origin || q.read_coverage))
            || (q.onset_contrast && (!q.command_origin || q.read_coverage || q.phase_contrast))
            || (q.literal_probe && (!q.signal_bands || q.acoustic_only || q.command_origin))
            || (q.cap_levels && !q.literal_probe)
            || (q.spanish_pair && (!q.signal_bands || q.acoustic_only || q.literal_probe))
        {
            return Err(invalid());
        }
        let detail = if q.cap_levels {
            archive::Detail::CapLevels
        } else if q.literal_probe {
            archive::Detail::LiteralProbe
        } else if q.signal_bands {
            archive::Detail::SignalBands
        } else if q.voice_bounds {
            archive::Detail::VoiceBounds
        } else if q.turn_signals {
            archive::Detail::TurnSignals
        } else if q.trial_voice {
            archive::Detail::TrialVoice
        } else if q.channel_timing {
            archive::Detail::ChannelTiming
        } else if q.quality_reasons {
            archive::Detail::Quality
        } else {
            archive::Detail::Basic
        };
        let room = self
            .scope
            .iter()
            .position(|id| id == &q.room_id)
            .ok_or_else(invalid)?;
        let mut state = self.lock();
        if !state.private_ready() || state.generation != q.revision {
            return Err(Status::failed_precondition("private review changed"));
        }
        let archive = state
            .window
            .as_mut()
            .and_then(|w| w.archive.as_mut())
            .ok_or_else(|| Status::failed_precondition("private review paused"))?;
        self.interrupt_expired(archive.purge_for(now, Purge::Observer));
        // Select the projection before opening any text. Never construct
        // a transcript page and strip fields afterwards.
        let mut page = if q.spanish_pair {
            archive.spanish_page(room, &q.room_id, q.before, now)
        } else if q.acoustic_only {
            if q.phase_contrast || q.onset_contrast {
                archive.contrast_page(room, &q.room_id, q.before, now, q.onset_contrast)
            } else if q.read_coverage {
                archive.read_coverage_page(room, &q.room_id, q.before, now)
            } else {
                archive.acoustic_page(room, &q.room_id, q.before, now, q.command_origin)
            }
        } else {
            archive.private_page(room, &q.room_id, q.before, now, detail)
        }
        .ok_or_else(|| Status::data_loss("private review unavailable"))?;
        drop(state);
        if !q.acoustic_only && !q.spanish_pair {
            archive::Archive::preview(&mut page, &q.room_id)
                .ok_or_else(|| Status::data_loss("private review unavailable"))?;
        }
        let encoded = page.to_string();
        let mut state = self.lock();
        if !state.private_ready() || state.generation != q.revision {
            return Err(Status::failed_precondition("private review changed"));
        }
        let archive = state
            .window
            .as_mut()
            .and_then(|w| w.archive.as_mut())
            .ok_or_else(|| Status::failed_precondition("private review paused"))?;
        let elapsed = started.elapsed();
        let end = now.saturating_add(elapsed.as_millis() as u64);
        self.interrupt_expired(archive.purge_for(end, Purge::Observer));
        if elapsed >= Duration::from_secs(4) || !archive.visible(&page) {
            return Err(Status::failed_precondition("private review changed"));
        }
        drop(state);
        Ok(encoded)
    }
}

enum Purpose {
    Padding { profile: usize, expected: [u8; 32] },
    Transcript,
    Comparison,
    Signal(archive::SignalTicket),
}

struct Work {
    id: u64,
    purpose: Purpose,
    input: TranscribeRequest,
}

impl From<Trial> for Work {
    fn from(t: Trial) -> Self {
        Self {
            id: t.id,
            input: t.input,
            purpose: Purpose::Padding {
                profile: t.profile,
                expected: t.expected,
            },
        }
    }
}

impl Review {
    #[cfg(test)]
    fn schedule(
        &self,
        now: u64,
        language: &str,
        occupied: bool,
        after: Instant,
    ) -> (Duration, Option<(String, Work)>) {
        self.schedule_if(now, language, occupied, after, || true)
    }

    fn schedule_if(
        &self,
        now: u64,
        language: &str,
        occupied: bool,
        after: Instant,
        arm: impl FnOnce() -> bool,
    ) -> (Duration, Option<(String, Work)>) {
        let mut state = self.lock();
        let stable = state.stable();
        let generation = state.generation.clone();
        let ready = (state.last_live + IDLE).max(after);
        #[cfg(test)]
        let ready = tests::rw3::rw5::ready(&state, after, ready);
        let Some(window) = state.window.as_mut() else {
            return (Duration::from_secs(86_400), None);
        };
        // No RPC is in flight while the single consumer is choosing work.
        // Notifying here would interrupt the job we are about to select.
        let clock = Instant::now();
        let _ = window.purge(now);
        let (expiry, wake) = window.next_wake(now, clock);
        let idle = wake.saturating_duration_since(Instant::now());
        let Some(expiry) = expiry else {
            return (idle, None);
        };
        // A requested pause can be waiting behind a transition. Continue
        // expiring material while refusing all work, even without a reader.
        if !stable || occupied {
            return (idle.min(MIN_GAP), None);
        }
        if ready > Instant::now() {
            return (
                idle.min(ready.saturating_duration_since(Instant::now())),
                None,
            );
        }
        // Dispatch reserves the slot and charges the attempt. Check for
        // earlier notifications under this same lock, after purging but
        // before opening audio or changing any queue or retry counters.
        if !arm() {
            return (idle, None);
        }
        // Use the same clock sample for both reservations. A second
        // scan must not extend the wall-clock deadline.
        let comparison_expiry = if expiry <= clock + COMPARISON_RPC {
            window.expiry_for(now, clock, true).unwrap_or(expiry)
        } else {
            expiry
        };
        #[cfg(test)]
        let idle = if let Some(archive) = &mut window.archive
            && tests::rw3::rv443::enabled()
        {
            archive.rv443_wait(ready, comparison_expiry, idle)
        } else {
            idle
        };
        let job = window.dispatch(language, now, expiry, comparison_expiry);
        (idle, job.map(|job| (generation, job)))
    }

    fn signal_current(
        &self,
        generation: &str,
        id: u64,
        ticket: archive::SignalTicket,
        now: u64,
    ) -> bool {
        let state = self.lock();
        state.generation == generation
            && state.private_ready()
            && state.last_live + IDLE <= Instant::now()
            && state
                .window
                .as_ref()
                .and_then(|w| w.archive.as_ref())
                .is_some_and(|a| a.signal_current(id, ticket, now))
    }

    fn measure_signal_pair(
        &self,
        generation: &str,
        id: u64,
        ticket: archive::SignalTicket,
        response: &nexa_proto::v1::TranscribeResponse,
        mut clock: impl FnMut() -> u64,
        shutdown: &CancellationToken,
    ) -> Option<archive::SignalTicket> {
        if !ticket.pair_candidate() {
            return None;
        }
        let (scan, closed) = {
            // Optional work never waits for the consent lock. The key
            // and retained ciphertext stay inside the current vault.
            let now = clock();
            let state = self.state.try_lock().ok()?;
            let window = state.paired_window(generation, shutdown)?;
            let scan = window
                .archive
                .as_ref()?
                .open_signal_pair(id, ticket, response, now)?;
            (scan, window.closed.clone())
        };
        // A pause, erasure, clock jump or generation change can intervene
        // after opening. Take a fresh reading and check the original lease
        // again, with no lock, await or transfer during the actual scan.
        {
            let now = clock();
            let state = self.state.try_lock().ok()?;
            let window = state.paired_window(generation, shutdown)?;
            if !window.archive.as_ref()?.signal_current(id, ticket, now) {
                return None;
            }
        }
        if shutdown.is_cancelled() || closed.is_cancelled() {
            return None;
        }
        let measured = scan.measure()?;
        // The worker still revalidates the result at finish_signal.
        (!shutdown.is_cancelled() && !closed.is_cancelled()).then_some(measured)
    }

    fn finish_signal(
        &self,
        generation: &str,
        id: u64,
        ticket: archive::SignalTicket,
        result: Result<&nexa_proto::v1::TranscribeResponse, archive::Failure>,
        now: u64,
    ) {
        self.finish_measured_signal(generation, id, ticket, result, None, now);
    }

    fn finish_measured_signal(
        &self,
        generation: &str,
        id: u64,
        ticket: archive::SignalTicket,
        result: Result<&nexa_proto::v1::TranscribeResponse, archive::Failure>,
        power: Option<archive::TrialPower>,
        now: u64,
    ) {
        let mut state = self.lock();
        let allowed = state.private_ready();
        if state.generation == generation
            && let Some(a) = state.window.as_mut().and_then(|w| w.archive.as_mut())
        {
            // The RPC has ended. finish_signal checks the remaining ticket.
            let _ = a.purge(now);
            let result = if allowed {
                result
            } else {
                Err(archive::Failure::Interrupted)
            };
            a.finish_measured_signal(id, ticket, result, power);
        }
    }

    fn score(&self, generation: &str, id: u64, profile: usize, matched: bool, now: u64) {
        let mut state = self.lock();
        if generation == state.generation
            && let Some(window) = state.window.as_mut()
        {
            // The RPC has ended. score only updates a surviving clip.
            let _ = window.purge(now);
            window.score(id, profile, matched);
        }
    }
}

impl Brain {
    #[cfg(test)]
    async fn with_label_expiry<F: Future>(&self, generation: &str, rpc: F) -> Option<F::Output> {
        self.with_review_expiry(generation, None, rpc).await
    }

    // Keep the same RPC and timeout while retiring speaker centers or
    // completed conversations. Neither is an input to this comparison.
    // Mutations still interrupt through the original outer waiter.
    async fn with_review_expiry<F: Future>(
        &self,
        generation: &str,
        comparison: Option<u64>,
        rpc: F,
    ) -> Option<F::Output> {
        tokio::pin!(rpc);
        loop {
            let due = {
                let mut state = self.review.lock();
                // A revocation between polling the outer waiter and entering
                // here is not the same as an empty set of speaker labels.
                if state.generation != generation
                    || !state.stable()
                    || self.shutdown.is_cancelled()
                    || (comparison.is_some() && !state.private)
                {
                    return None;
                }
                let window = state.window.as_mut()?;
                if window.closed.is_cancelled() {
                    return None;
                }
                let clock = Instant::now();
                let now = self.now();
                if let Some(id) = comparison {
                    if window.purge_for(now, Purge::Comparison(id)) {
                        return None;
                    }
                    let (audio, wake) = window.next_wake(now, clock);
                    audio?;
                    Some(wake)
                } else {
                    window.archive.as_mut().and_then(|a| a.retire_labels(now))
                }
            };
            // Short reads only need a timer if speaker centers remain.
            let Some(at) = due else {
                return Some(rpc.await);
            };
            tokio::select! {
                biased;
                _ = tokio::time::sleep_until(at) => {}
                response = &mut rpc => return Some(response),
            }
        }
    }

    /// Single low-priority consumer, woken by real commands and consent changes.
    /// There is no public method for fetching audio or starting playback.
    pub(crate) async fn run_command_review(&self) {
        let mut after = Instant::now();
        loop {
            let changed = self.review.change.notified();
            tokio::pin!(changed);
            let busy = self.active.pending_admissions()
                || self.review.scope.iter().any(|room| self.active.busy(room));
            // A burst may wake the previous RPC AND leave one permit.
            // If already notified, recheck activity without reserving work.
            // Otherwise keep the very same waiter armed through dispatch.
            let (wait, trial) = self.review.schedule_if(
                self.now(),
                &self.config.core.nlu.language,
                busy,
                after,
                || !changed.as_mut().enable(),
            );
            let Some((generation, job)) = trial else {
                tokio::select! {
                    biased;
                    _ = self.shutdown.cancelled() => break,
                    _ = changed => {
                        // Remain cooperative even under continuous notices.
                        tokio::task::yield_now().await;
                        continue;
                    }
                    _ = self.review.incomplete_ready.notified() => continue,
                    _ = tokio::time::sleep(wait) => continue,
                }
            };
            let Work {
                id,
                mut purpose,
                mut input,
            } = job;
            after = Instant::now() + MIN_GAP;
            let mut power = None;
            if let Purpose::Signal(ticket) = &mut purpose {
                let failure = if !ticket.prepare_measured(&mut input, &mut power) {
                    Some(archive::Failure::Quality)
                } else if !self
                    .review
                    .signal_current(&generation, id, *ticket, self.now())
                {
                    input.pcm_f32le.zeroize();
                    Some(archive::Failure::Interrupted)
                } else {
                    None
                };
                if let Some(reason) = failure {
                    self.review
                        .finish_signal(&generation, id, *ticket, Err(reason), self.now());
                    continue;
                }
            }
            let comparison = matches!(purpose, Purpose::Comparison).then_some(id);
            let timeout = if comparison.is_some() {
                COMPARISON_RPC
            } else {
                ACTIVE_RPC
            };
            let response = tokio::select! {
                biased;
                _ = self.shutdown.cancelled()=>break,
                _ = &mut changed => None,
                result = self.with_review_expiry(&generation, comparison,
                    tokio::time::timeout(timeout,self.ml.transcribe(input)))=>result,
            };
            let Some(mut result) = response else {
                let mut state = self.review.lock();
                if state.generation == generation
                    && let Some(w) = state.window.as_mut()
                {
                    match purpose {
                        Purpose::Padding { profile, .. } => w.interrupted(id, profile),
                        Purpose::Transcript => {
                            if let Some(archive) = w.archive.as_mut() {
                                archive.interrupted(id)
                            }
                        }
                        Purpose::Comparison => {
                            if let Some(archive) = w.archive.as_mut() {
                                archive.defer_comparison(id, false)
                            }
                        }
                        Purpose::Signal(ticket) => {
                            if let Some(archive) = w.archive.as_mut() {
                                archive.finish_signal(
                                    id,
                                    ticket,
                                    Err(archive::Failure::Interrupted),
                                )
                            }
                        }
                    }
                }
                continue;
            };
            let response = archive::classify(&result);
            match purpose {
                Purpose::Signal(ticket) => {
                    let ticket = response
                        .ok()
                        .and_then(|reply| {
                            self.review.measure_signal_pair(
                                &generation,
                                id,
                                ticket,
                                reply,
                                || self.now(),
                                &self.shutdown,
                            )
                        })
                        .unwrap_or(ticket);
                    self.review.finish_measured_signal(
                        &generation,
                        id,
                        ticket,
                        response,
                        power,
                        self.now(),
                    );
                    if let Ok(Ok(output)) = &mut result {
                        output.text.zeroize();
                    }
                }
                Purpose::Padding { profile, expected } => {
                    if let Ok(response) = response {
                        let matched = vault::fingerprint(&response.text) == expected;
                        self.review
                            .score(&generation, id, profile, matched, self.now());
                    }
                }
                Purpose::Transcript | Purpose::Comparison => {
                    let mut state = self.review.lock();
                    // A notification can arrive inside the successful poll of
                    // the RPC, after the biased select polled this same waiter.
                    let allow_literal = state.private_ready() && !self.shutdown.is_cancelled();
                    let revoked = comparison.is_some() && changed.as_mut().enable();
                    if state.generation == generation
                        && let Some(window) = state.window.as_mut()
                    {
                        let scope = comparison.map_or(Purge::Strict, Purge::Comparison);
                        let interrupted = window.purge_for(self.now(), scope);
                        if let Some(archive) = window.archive.as_mut() {
                            if matches!(purpose, Purpose::Transcript) {
                                archive.finish(id, response);
                            } else if revoked
                                || interrupted
                                || !allow_literal
                                || window.closed.is_cancelled()
                            {
                                archive.defer_comparison(id, false);
                            } else if matches!(response, Err(archive::Failure::Busy)) {
                                // A canceled native inference can still be winding down.
                                #[cfg(test)]
                                if let Ok(Err(status)) = &result {
                                    tests::rw3::rv442::note(id, status);
                                }
                                archive.defer_comparison(id, true);
                                after = Instant::now() + IDLE;
                            } else {
                                archive.finish_review(id, response, allow_literal);
                            }
                        }
                    }
                    if comparison.is_some()
                        && let Ok(Ok(output)) = &mut result
                    {
                        output.text.zeroize();
                    }
                }
            }
        }
    }
}

fn valid_comparison(response: &nexa_proto::v1::TranscribeResponse) -> bool {
    response.text.len() <= 4096
        && response.avg_logprob.is_finite()
        && response.no_speech_prob.is_finite()
        && response.compression_ratio.is_finite()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    mod fairness;
    mod paired;
    pub(super) mod rw3;
    use super::*;
    use nexa_household::Clock;
    use std::os::unix::fs::{PermissionsExt, symlink};
    #[derive(Debug)]
    struct TestClock;
    impl Clock for TestClock {
        fn now(&self) -> i64 {
            10_000
        }
        fn monotonic(&self) -> Duration {
            Duration::from_secs(10)
        }
    }
    fn request_state(on: bool, last: &str) -> SetCommandReviewRequest {
        SetCommandReviewRequest {
            enabled: Some(on),
            consent_confirmed: on,
            expected_revision: last.into(),
            ..Default::default()
        }
    }
    fn command() -> AudioUtterance {
        AudioUtterance {
            room_id: "living".into(),
            kind: UtteranceKind::Command.into(),
            captured_at_unix_ms: 12_000,
            audio_start_bound_unix_ms: 10_320,
            sample_rate: 16_000,
            pcm_f32le: 0.08_f32.to_le_bytes().repeat(1280),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn consent_is_scoped_pause_is_durable_and_no_audio_or_key_survives_restart() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("consent");
        let rooms = vec!["living".to_owned(), "hall".to_owned()];
        let r = Review::open(marker.clone(), rooms.clone(), 10_000).await;
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let initial = r.status(10_000).await;
        assert!(!initial.enabled);
        let mut state = request_state(true, &initial.revision);
        state.consent_confirmed = false;
        assert!(r.configure(state, clock.clone()).await.is_err());
        assert!(!marker.exists());
        let active = r
            .configure(request_state(true, &initial.revision), clock.clone())
            .await
            .unwrap();
        assert!(active.enabled && !active.persistence_failed);
        assert_eq!(
            std::fs::metadata(&marker).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let marker_data = std::fs::read(&marker).unwrap();
        let u = command();
        for invalid in [
            AudioUtterance {
                audio_start_bound_unix_ms: 0,
                ..u.clone()
            },
            AudioUtterance {
                audio_start_bound_unix_ms: 9_999,
                ..u.clone()
            },
            AudioUtterance {
                audio_start_bound_unix_ms: 10_000,
                ..u.clone()
            },
            AudioUtterance {
                audio_start_bound_unix_ms: 12_001,
                ..u.clone()
            },
            AudioUtterance {
                room_id: "guest".into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::Ambient.into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::RecoveredCommand.into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::FollowUp.into(),
                ..u.clone()
            },
            AudioUtterance {
                pcm_f32le: vec![0; MAX_PCM_BYTES + 4],
                ..u.clone()
            },
        ] {
            assert!(r.reread(&invalid, "es", 12_000).is_none());
            r.retain(&invalid, "ignored", 12_000);
        }
        let skipped = r.status(12_000).await;
        assert_eq!(skipped.retained, 0);
        assert_eq!(
            (skipped.skipped_unverified, skipped.skipped_boundary),
            (2, 2)
        );
        assert!(r.reread(&u, "es", 12_000).is_some());
        r.retain(&u, "Nexa, apagá la luz", 12_000);
        assert_eq!(r.status(12_000).await.retained, 1);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(marker_data, std::fs::read(&marker).unwrap());
        drop(r);
        let other = Review::open(marker.clone(), vec!["hall".into()], 12_000).await;
        assert!(!other.status(12_000).await.enabled);
        let r = Review::open(marker.clone(), rooms.clone(), 12_000).await;
        let reopened = r.status(12_000).await;
        assert!(reopened.enabled);
        assert_eq!(reopened.retained, 0);
        assert_eq!(
            (reopened.skipped_unverified, reopened.skipped_boundary),
            (0, 0)
        );
        assert_ne!(reopened.revision, active.revision);
        r.retain(
            &AudioUtterance {
                captured_at_unix_ms: 14_000,
                audio_start_bound_unix_ms: 12_001,
                ..u.clone()
            },
            "Nexa luz",
            14_000,
        );
        assert_eq!(r.status(14_000).await.retained, 1);
        // Replaying an old envelope across the new consent boundary is ineligible.
        r.retain(&u, "ignored", 14_000);
        assert_eq!(r.status(14_000).await.skipped_boundary, 1);
        let paused = r
            .configure(request_state(false, ""), clock.clone())
            .await
            .unwrap();
        assert!(!paused.enabled && !paused.persistence_failed && paused.retained == 0);
        assert_eq!((paused.skipped_unverified, paused.skipped_boundary), (0, 0));
        assert!(!marker.exists());
        assert!(
            r.configure(request_state(true, &reopened.revision), clock)
                .await
                .is_err()
        );
        assert!(
            !Review::open(marker, rooms, 14_000)
                .await
                .status(14_000)
                .await
                .enabled
        );
    }

    fn all_present(revision: &str) -> SetCommandReviewRequest {
        SetCommandReviewRequest {
            conversation_consent_confirmed: true,
            ..request_state(true, revision)
        }
    }

    #[tokio::test]
    async fn rehearsal_pause_and_resume_alone_replace_the_active_window() {
        let dir = tempfile::tempdir().unwrap();
        let review = Review::open(dir.path().join("policy"), vec!["living".into()], 10_000).await;
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let initial = review.status(10_000).await;
        assert!(review.evaluation_window().is_none());
        let active = review
            .configure(all_present(&initial.revision), clock.clone())
            .await
            .unwrap();
        let first = review.evaluation_window().unwrap();
        assert!(!first.is_cancelled());
        let paused = review
            .configure(request_state(false, ""), clock.clone())
            .await
            .unwrap();
        assert!(first.is_cancelled());
        assert!(review.evaluation_window().is_none());
        let fresh = review
            .configure(all_present(&paused.revision), clock)
            .await
            .unwrap();
        assert_ne!(fresh.revision, active.revision);
        let current = review.evaluation_window().unwrap();
        assert!(first.is_cancelled() && !current.is_cancelled());
        let u = AudioUtterance {
            utterance_id: "retry".into(),
            ..command()
        };
        let ticket = review.evaluation_attempt(&u, 12_000, true).unwrap();
        review.finish_evaluation(&first, &u, Ok("tardía"), 12_000);
        review.finish_evaluation(&ticket, &u, Ok("actual"), 12_000);
        let request = serde_json::json!({"view":"private_review","room_id":"living","revision":fresh.revision,"before":0});
        let page = review
            .transcript_page(&request.to_string(), 12_000)
            .unwrap();
        let page: serde_json::Value = serde_json::from_str(&page).unwrap();
        assert_eq!(page["rows"][0]["text"], "actual");
    }

    #[tokio::test]
    async fn rehearsal_revokes_under_lock_before_a_queued_pause_changes_generation() {
        let dir = tempfile::tempdir().unwrap();
        let review = Review::open(dir.path().join("policy"), vec!["living".into()], 10_000).await;
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let initial = review.status(10_000).await;
        let u = AudioUtterance {
            utterance_id: "same".into(),
            ..command()
        };
        let part = AudioUtterance {
            utterance_id: "speech".into(),
            kind: UtteranceKind::Ambient.into(),
            speech_ratio: 0.8,
            ..command()
        };
        let speech = || Speech {
            text: "prueba",
            vector: &[],
            model: "",
            control: 1,
            interrupted: false,
            reliable: false,
        };
        assert!(review.evaluation_attempt(&u, 12_000, true).is_none());
        let active = review
            .configure(all_present(&initial.revision), clock.clone())
            .await
            .unwrap();
        let first = review.evaluation_attempt(&u, 12_000, true).unwrap();
        assert!(review.evaluation_attempt(&u, 12_000, true).is_none());
        let ambient = review.evaluation_window().unwrap();
        assert!(review.private_source_allowed(&part, 12_000, &active.revision, 0, Some(&ambient)));
        // Force the discontinuity that an already-polled future can straddle.
        // The archive and its revision still exist, but even a caller
        // without a rehearsal token must already see the queued pause.
        let pending = review.register_change().unwrap();
        {
            let state = review.lock();
            assert_eq!(state.generation, active.revision);
            assert!(state.private && state.window.is_some());
        }
        assert!(matches!(review.ambient_path(), AmbientPath::Paused));
        assert!(!review.private_source_allowed(&part, 12_000, &active.revision, 0, None));
        assert!(!review.speech(&part, 12_000, &active.revision, speech(), None));
        assert!(first.is_cancelled() && ambient.is_cancelled());
        assert!(review.evaluation_window().is_none());
        assert!(!review.private_source_allowed(&part, 12_000, &active.revision, 0, Some(&ambient)));
        assert!(!review.speech(&part, 12_000, &active.revision, speech(), Some(&ambient)));
        drop(pending);
        let second = review.evaluation_window().unwrap();
        assert!(!second.is_cancelled());
        assert!(!review.speech(&part, 12_000, &active.revision, speech(), Some(&ambient)));
        assert!(review.speech(&part, 12_000, &active.revision, speech(), Some(&second)));
        review.forget("same");
        assert!(second.is_cancelled());
        assert!(review.evaluation_attempt(&u, 12_000, true).is_none());
        let paused = review
            .configure(request_state(false, ""), clock.clone())
            .await
            .unwrap();
        let fresh = review
            .configure(all_present(&paused.revision), clock)
            .await
            .unwrap();
        // Simulate ID and timestamp reuse, even though capture dedup also
        // protects the live subscription. The first read must still lose.
        let current = review.evaluation_attempt(&u, 12_000, true).unwrap();
        review.finish_evaluation(&first, &u, Ok("anterior"), 12_000);
        review.finish_evaluation(&current, &u, Ok("nueva"), 12_000);
        let request = serde_json::json!({"view":"private_review","revision":fresh.revision,"room_id":"living","before":0});
        let page = review
            .transcript_page(&request.to_string(), 12_000)
            .unwrap();
        let page: serde_json::Value = serde_json::from_str(&page).unwrap();
        assert_eq!(page["rows"][0]["text"], "nueva");
        assert_eq!(page["rows"][0]["admitted"], false);
        review.handoff_after_drain().await.unwrap();
        assert!(current.is_cancelled());
    }

    #[tokio::test]
    async fn an_idle_command_comparison_is_not_queued_behind_a_conversation() {
        let dir = tempfile::tempdir().unwrap();
        let review = Review::open(dir.path().join("policy"), vec!["living".into()], 10_000).await;
        let initial = review.status(10_000).await;
        let active = review
            .configure(all_present(&initial.revision), Arc::new(TestClock))
            .await
            .unwrap();
        // A short idle interval can end before a transcript backlog drains.
        // Under load we should still get the independent read of the request.
        for i in 0..16 {
            let part = AudioUtterance {
                utterance_id: format!("ambient-{i}"),
                kind: UtteranceKind::Ambient.into(),
                speech_ratio: 0.8,
                ..command()
            };
            assert!(review.speech(
                &part,
                12_000,
                &active.revision,
                Speech {
                    text: "prueba",
                    vector: &[],
                    model: "",
                    control: 1,
                    interrupted: false,
                    reliable: false
                },
                None
            ));
        }
        for id in ["one", "two"] {
            review.attempt(
                &AudioUtterance {
                    utterance_id: id.into(),
                    ..command()
                },
                12_000,
            );
        }
        let after = Instant::now() - IDLE;
        review.lock().last_live = after;
        let take = || review.schedule(12_000, "es", false, after).1.unwrap().1;
        let finish = |id| {
            let mut state = review.lock();
            let window = state.window.as_mut().unwrap();
            window
                .archive
                .as_mut()
                .unwrap()
                .finish(id, Err(archive::Failure::Operation));
        };
        let ids = [(); 2].map(|()| {
            let work = take();
            assert_eq!(work.input.mode(), SttMode::Ambient);
            assert!(!work.input.hotwords.is_empty());
            finish(work.id);
            work.id
        });
        assert_ne!(ids[0], ids[1]);
        assert!(review.schedule(12_000, "es", true, after).1.is_none());
        // Neither a command nor a comparison can override the budget of the
        // oldest private clip. The short job still fits at this instant.
        let near =
            command().audio_start_bound_unix_ms + (u64::from(vault::MAX_HOURS) * 3600 - 70) * 1000;
        let short = review.schedule(near, "es", false, after).1.unwrap().1;
        assert_eq!(short.input.mode(), SttMode::Ambient);
        assert!(short.input.hotwords.is_empty());
        finish(short.id);
        for id in ids {
            let work = take();
            assert_eq!(work.input.mode(), SttMode::Review);
            assert_eq!(work.id, id);
            let mut state = review.lock();
            let window = state.window.as_mut().unwrap();
            let archive = window.archive.as_mut().unwrap();
            if id == ids[0] {
                archive.defer_comparison(id, true);
            } else {
                archive.finish_comparison(id, Err(archive::Failure::Operation));
            }
        }
        // One busy decoder cannot starve all the short reads.
        let background = take();
        assert_eq!(background.input.mode(), SttMode::Ambient);
        assert!(background.input.hotwords.is_empty());
        review.activity();
        assert!(review.schedule(12_000, "es", false, after).1.is_none());
    }

    #[tokio::test]
    async fn a_pending_pause_revokes_signal_trials_and_all_private_reads_before_disk_io() {
        pending_pause_with_signal_trial(false).await;
    }

    #[tokio::test]
    async fn ambient_signals_obey_pending_pause_generation_rotation_and_erasure() {
        pending_pause_with_signal_trial(true).await;
    }

    async fn pending_pause_with_signal_trial(ambient: bool) {
        use nexa_proto::v1::{ChannelComparison, TranscribeResponse};
        let dir = tempfile::tempdir().unwrap();
        let review = Review::open(dir.path().join("policy"), vec!["living".into()], 10_000).await;
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let prior = review.status(10_000).await;
        let active = review
            .configure(all_present(&prior.revision), clock.clone())
            .await
            .unwrap();
        let frames = if ambient { 10 } else { 1 };
        let u = AudioUtterance {
            utterance_id: "fixture-signal".into(),
            kind: if ambient {
                UtteranceKind::Ambient
            } else {
                UtteranceKind::Command
            }
            .into(),
            speech_ratio: 0.85,
            channels: Some(ChannelComparison {
                live_channel: Some(0),
                voice_frames: frames,
                background_frames: 0,
                energy: vec![1280 * u64::from(frames); 2],
                voice_energy: vec![1280 * u64::from(frames); 2],
                background_energy: vec![0; 2],
                clipped_samples: vec![0; 2],
                zero_frames: vec![0; 2],
            }),
            pcm_f32le: (1_f32 / 32768.)
                .to_le_bytes()
                .repeat(1280 * frames as usize),
            ..command()
        };
        let request=serde_json::json!({"view":"private_review","room_id":"living","revision":active.revision,"before":0}).to_string();
        let stage = |generation: &str| {
            if ambient {
                let speech = Speech {
                    text: "fragmento sintético",
                    vector: &[],
                    model: "",
                    control: 1,
                    interrupted: false,
                    reliable: false,
                };
                assert!(review.speech(&u, 12_000, generation, speech, None));
            } else {
                review.attempt(&u, 12_000);
            }
            let after = Instant::now() - IDLE;
            review.lock().last_live = after;
            let take = || review.schedule(12_000, "es", false, after).1.unwrap();
            let (_, first) = take();
            assert!(matches!(first.purpose, Purpose::Transcript));
            review
                .lock()
                .window
                .as_mut()
                .unwrap()
                .archive
                .as_mut()
                .unwrap()
                .finish(first.id, Err(archive::Failure::Quality));
            let (_, second) = take();
            assert!(matches!(second.purpose, Purpose::Comparison));
            review
                .lock()
                .window
                .as_mut()
                .unwrap()
                .archive
                .as_mut()
                .unwrap()
                .finish_comparison(second.id, Err(archive::Failure::Quality));
            let (rev, job) = take();
            let Purpose::Signal(ticket) = job.purpose else {
                panic!("expected signal");
            };
            assert!(review.signal_current(&rev, job.id, ticket, 12_000));
            (rev, job.id, ticket)
        };
        let (rev, id, ticket) = stage(&active.revision);
        assert!(review.transcript_page(&request, 12_000).is_ok());
        let pending = review.register_change().unwrap();
        assert!(!review.signal_current(&rev, id, ticket, 12_000));
        assert!(review.transcript_page(&request, 12_000).is_err());
        let late = TranscribeResponse {
            text: "synthetic stale reply".into(),
            model_id: "whisper-v3-turbo".into(),
            avg_logprob: -0.1,
            compression_ratio: 0.8,
            no_speech_prob: 0.01,
            ..Default::default()
        };
        review.finish_signal(&rev, id, ticket, Ok(&late), 12_000);
        let other = AudioUtterance {
            utterance_id: "different".into(),
            ..u.clone()
        };
        review.attempt(&other, 12_000);
        review.retain(&other, "fixture", 12_000);
        assert!(review.reread(&other, "es", 12_000).is_none());
        assert_eq!(review.status(12_000).await.retained, 0);
        assert!(matches!(review.ambient_path(), AmbientPath::Paused));
        let saved = review.status(12_000).await;
        assert_eq!(saved.saved_requests, u32::from(!ambient));
        assert_eq!(saved.saved_segments, u32::from(ambient));
        assert!(!review.private_source_allowed(&other, 12_000, &rev, 0, None));
        drop(pending);
        assert!(
            !review
                .transcript_page(&request, 12_000)
                .unwrap()
                .contains(&late.text)
        );
        let paused = review
            .configure(request_state(false, ""), clock.clone())
            .await
            .unwrap();
        assert!(review.transcript_page(&request, 12_000).is_err());
        let resumed = review
            .configure(all_present(&paused.revision), clock)
            .await
            .unwrap();
        let (new_rev, new_id, new_ticket) = stage(&resumed.revision);
        assert_ne!(rev, new_rev);
        assert_eq!(id, new_id);
        review.finish_signal(&rev, id, ticket, Ok(&late), 12_000);
        let new_request = request.replace(&rev, &resumed.revision);
        assert!(
            !review
                .transcript_page(&new_request, 12_000)
                .unwrap()
                .contains(&late.text)
        );
        assert!(review.signal_current(&new_rev, new_id, new_ticket, 12_000));
        review.forget(&u.utterance_id);
        review.finish_signal(&new_rev, new_id, new_ticket, Ok(&late), 12_000);
        let saved = review.status(12_000).await;
        assert_eq!((saved.saved_requests, saved.saved_segments), (0, 0));
    }

    #[tokio::test]
    async fn private_comparison_waits_for_idle_yields_to_pause_and_respects_both_deadlines() {
        let dir = tempfile::tempdir().unwrap();
        let review = Review::open(dir.path().join("policy"), vec!["living".into()], 10_000).await;
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let prior = review.status(10_000).await;
        let active = review
            .configure(all_present(&prior.revision), clock.clone())
            .await
            .unwrap();
        let u = AudioUtterance {
            utterance_id: "synthetic".into(),
            ..command()
        };
        review.attempt(&u, 12_000);
        let after = Instant::now() - IDLE;
        let next = |now, busy| review.schedule(now, "es", busy, after).1;
        assert!(next(12_000, false).is_none());
        review.lock().last_live = after;
        assert!(next(12_000, true).is_none());
        let (generation, work) = next(12_000, false).unwrap();
        assert_eq!(work.input.mode(), SttMode::Ambient);
        assert_eq!(generation, active.revision);
        {
            let mut state = review.lock();
            state
                .window
                .as_mut()
                .unwrap()
                .archive
                .as_mut()
                .unwrap()
                .finish(work.id, Err(archive::Failure::Operation));
            state.pending_changes = 1;
        }
        assert!(next(12_000, false).is_none());
        review.lock().pending_changes = 0;
        let near_expiry =
            u.audio_start_bound_unix_ms + (u64::from(vault::MAX_HOURS) * 3600 - 61) * 1000;
        assert!(next(near_expiry, false).is_none());
        let (_, candidate) = next(12_000, false).unwrap();
        assert_eq!(candidate.input.mode(), SttMode::Review);
        review
            .configure(request_state(false, ""), clock)
            .await
            .unwrap();
        assert!(next(12_000, false).is_none());
        let paused = review.status(12_000).await;
        assert_eq!(paused.saved_requests, 0);
        assert_ne!(paused.revision, generation);
        assert_eq!(paused.comparison_completed, 0);
    }

    #[tokio::test]
    async fn private_consent_survives_only_a_clean_handoff_and_guests_survive_any_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("policy");
        let rooms = vec!["living".to_owned()];
        let open = || Review::open(path.clone(), rooms.clone(), 10_000);
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let r = open().await;
        let first = r.status(10_000).await;
        let commands = r
            .configure(request_state(true, &first.revision), clock.clone())
            .await
            .unwrap();
        assert!(
            commands.enabled && !commands.private_mode && r.ambient_path() == AmbientPath::Legacy
        );
        let mut no = all_present(&commands.revision);
        no.consent_confirmed = false;
        assert!(r.configure(no, clock.clone()).await.is_err());
        assert!(!r.status(10_000).await.private_mode);
        let lease = r.legacy_observation().await.unwrap();
        assert!(r.transition.try_write().is_err());
        let writer = tokio::spawn({
            let r = r.clone();
            let clock = clock.clone();
            async move { r.configure(all_present(&commands.revision), clock).await }
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while r.lock().pending_changes == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(!writer.is_finished());
        drop(lease);
        let active = writer.await.unwrap().unwrap();
        assert!(active.enabled && active.private_mode && !active.persistence_failed);
        assert!(r.legacy_observation().await.is_none());
        let u = AudioUtterance {
            utterance_id: "fixture".into(),
            ..command()
        };
        r.attempt(&u, 12_000);
        assert_eq!(r.status(12_000).await.saved_requests, 1);
        let paused_marker = std::fs::read(&path).unwrap();
        r.handoff_after_drain().await.unwrap();
        assert!(!r.status(12_000).await.enabled);
        drop(r);
        let r = open().await;
        let fresh = r.status(12_000).await;
        assert!(fresh.enabled && fresh.private_mode && !fresh.persistence_failed);
        assert_eq!(fresh.saved_requests, 0);
        assert_ne!(active.revision, fresh.revision);
        assert_eq!(std::fs::read(&path).unwrap(), paused_marker);
        // An unclean exit cannot leave the review armed.
        drop(r);
        let r = open().await;
        let blocked = r.status(12_000).await;
        assert!(blocked.private_mode && !blocked.enabled && !blocked.persistence_failed);
        r.attempt(&u, 12_000);
        assert_eq!(r.status(12_000).await.saved_requests, 0);
        assert!(r.ambient_path() == AmbientPath::Paused);
        assert!(
            r.configure(request_state(true, &blocked.revision), clock.clone())
                .await
                .is_err()
        );
        assert!(
            r.configure(all_present(&fresh.revision), clock.clone())
                .await
                .is_err()
        );
        let active = r
            .configure(all_present(&blocked.revision), clock.clone())
            .await
            .unwrap();
        assert!(active.enabled);
        let part = AudioUtterance {
            utterance_id: "delayed".into(),
            kind: UtteranceKind::Ambient.into(),
            speech_ratio: 0.8,
            ..command()
        };
        let speech = || Speech {
            text: "prueba",
            vector: &[],
            model: "",
            control: 1,
            interrupted: false,
            reliable: false,
        };
        assert!(!r.private_source_allowed(&part, 12_000, &fresh.revision, 0, None));
        assert!(!r.speech(&part, 12_000, &fresh.revision, speech(), None));
        assert!(!r.private_source_allowed(&part, 12_000, &active.revision, 10_340, None));
        assert_eq!(r.status(12_000).await.archive_boundary, 1);
        assert!(r.private_source_allowed(&part, 12_000, &active.revision, 10_010, None));
        assert!(r.speech(&part, 12_000, &active.revision, speech(), None));
        let saved = r.status(12_000).await;
        assert_eq!((saved.saved_segments, saved.voice_uncertain), (1, 1));
        let guests = r
            .configure(request_state(false, ""), clock.clone())
            .await
            .unwrap();
        assert!(guests.private_mode && !guests.enabled && !guests.persistence_failed);
        r.handoff_after_drain().await.unwrap();
        drop(r);
        let r = open().await;
        assert!(r.ambient_path() == AmbientPath::Paused);
        assert!(r.legacy_observation().await.is_none());
        assert!(!r.status(12_000).await.enabled);
        drop(r);
        let moved = Review::open(path, vec!["hall".to_owned()], 12_000).await;
        let unavailable = moved.status(12_000).await;
        assert!(!unavailable.enabled && unavailable.private_mode && unavailable.persistence_failed);
        assert!(moved.ambient_path() == AmbientPath::Paused);
        assert!(moved.legacy_observation().await.is_none());
    }

    #[tokio::test]
    async fn a_disconnected_pause_or_failed_worker_prevents_handoff() {
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        for disconnect in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("policy");
            let rooms = vec!["living".to_owned()];
            let r = Review::open(path.clone(), rooms.clone(), 10_000).await;
            let revision = r.status(10_000).await.revision;
            let active = r
                .configure(all_present(&revision), clock.clone())
                .await
                .unwrap();
            assert!(active.enabled);
            if disconnect {
                // Force the pause to queue before it gets its write lock.
                let guard = r.transition.read().await;
                let request = tokio::spawn({
                    let r = r.clone();
                    let clock = clock.clone();
                    async move { r.configure(request_state(false, ""), clock).await }
                });
                tokio::time::timeout(Duration::from_secs(2), async {
                    while r.lock().pending_changes == 0 {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .unwrap();
                request.abort();
                assert!(request.await.is_err());
                r.handoff_after_drain().await.unwrap();
                drop(guard);
                tokio::time::timeout(Duration::from_secs(2), async {
                    while r.lock().pending_changes != 0 {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .unwrap();
            } else {
                r.job_failed();
                r.handoff_after_drain().await.unwrap();
            }
            assert!(
                r.configure(all_present(&active.revision), clock.clone())
                    .await
                    .is_err()
            );
            drop(r);
            let reopened = Review::open(path, rooms, 11_000).await;
            assert!(reopened.ambient_path() == AmbientPath::Paused);
            assert!(!reopened.status(11_000).await.enabled);
        }
    }

    #[test]
    fn the_oldest_sample_has_a_separate_deadline_from_the_wake() {
        let u = AudioUtterance {
            captured_at_unix_ms: 30_000,
            audio_start_bound_unix_ms: 16_000,
            ..command()
        };
        assert_eq!(Review::audio_start(&u, 35_999), Some(16_000));
        assert_eq!(Review::audio_start(&u, 36_000), None);
    }

    #[test]
    fn comparisons_ignore_nonfinite_recognition_scores() {
        use nexa_proto::v1::TranscribeResponse;
        let ok = TranscribeResponse {
            text: "synthetic".into(),
            avg_logprob: -0.1,
            compression_ratio: 1.0,
            no_speech_prob: 0.01,
            ..Default::default()
        };
        assert!(valid_comparison(&ok));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!valid_comparison(&TranscribeResponse {
                avg_logprob: bad,
                ..ok.clone()
            }));
            assert!(!valid_comparison(&TranscribeResponse {
                compression_ratio: bad,
                ..ok.clone()
            }));
            assert!(!valid_comparison(&TranscribeResponse {
                no_speech_prob: bad,
                ..ok.clone()
            }));
        }
    }

    #[tokio::test]
    async fn damaged_marker_and_durable_write_failure_never_enable_collection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("policy");
        let target = dir.path().join("other");
        std::fs::write(&target, "other").unwrap();
        symlink(&target, &path).unwrap();
        let r = Review::open(path.clone(), vec!["living".to_owned()], 10_000).await;
        let status = r.status(10_000).await;
        assert!(!status.enabled && status.persistence_failed);
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let result = r
            .configure(
                SetCommandReviewRequest {
                    conversation_consent_confirmed: true,
                    ..request_state(true, &status.revision)
                },
                Arc::new(TestClock),
            )
            .await
            .unwrap();
        assert!(result.persistence_failed && !result.enabled);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "other");
    }
}
