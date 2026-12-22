use std::{
    collections::HashMap,
    ops::ControlFlow,
    sync::{Arc, Mutex},
    time::Duration,
};

use futures_util::StreamExt;
use nexa_llm::CancellationToken;
use nexa_proto::v1::{
    self, AudioUtterance, LiveEventKind, SttMode, TranscribeRequest, TranscribeResponse,
    UtteranceKind,
};
use serde_json::json;
use tokio::{
    sync::{OnceCell, OwnedSemaphorePermit, Semaphore, mpsc, oneshot},
    task::JoinSet,
    time::Instant,
};
use tonic::Status;

use super::dispatch::{VoiceDrop, VoiceStart};
use super::pending_light::{Arrival, Handoff, PendingLight};
use crate::{
    Brain,
    ambient::{AmbientTurn, ClosedSession, SourceKind, source::NoiseReason},
    events::{AdmissionSkip, WakeReceipt},
};

const AMBIENT_CONTROL_TIMEOUT: Duration = Duration::from_secs(1);
const AMBIENT_ROOM_QUEUE_CAPACITY: usize = 32;
const FILTERED_NOISE: &str = "filtered_noise";
const AMBIENT_OBSERVATION_BUDGET: Duration = Duration::from_secs(15);
const DISTILL_QUEUE_CAPACITY: usize = 32;
const AMBIENT_IDLE_SWEEP_INTERVAL: Duration = Duration::from_secs(5);
const MAX_OBSERVATION_PREVIEW_BYTES: usize = 4096;
const VOICE_ID_TIMEOUT: Duration = Duration::from_millis(200);
const PRIVATE_LABEL_TIMEOUT: Duration = Duration::from_secs(2);
// One transcription plus one queued interruption per room. A stuck model must
// not monopolize every room's slots or execute an old instruction after recovery.
const ROOM_ADMISSIONS: usize = 2;
const ADMISSION_TIMEOUT: Duration = Duration::from_secs(10);
const TURN_TIMEOUT: Duration = Duration::from_secs(75);
const MAX_RECENT_CAPTURES: usize = 1024;
const SUBSCRIBE_TIMEOUT: Duration = Duration::from_secs(3);
const RECONNECT_DELAY: Duration = Duration::from_millis(250);
const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(2);

fn live_capture(now_ms: u64, captured_ms: u64) -> bool {
    captured_ms != 0
        && now_ms
            .checked_sub(captured_ms)
            .is_some_and(|age| Duration::from_millis(age) < TURN_TIMEOUT)
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = 0;
    for (idx, ch) in text.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    text[..end].to_owned()
}

struct QueuedAmbient {
    utterance: AudioUtterance,
    evaluation: Option<CancellationToken>,
    received: Instant,
    interrupted: bool,
}

impl QueuedAmbient {
    fn deadline(&self) -> Instant {
        self.received + AMBIENT_OBSERVATION_BUDGET
    }

    async fn process(
        &mut self,
        previous_epoch: &mut Option<u64>,
        observe: impl AsyncFnOnce(&Self) -> Result<&'static str, Status>,
    ) -> Result<&'static str, Status> {
        // Only a successful observation can bridge to the next segment.
        self.interrupted |= previous_epoch.take() != Some(self.utterance.capture_epoch);
        // timeout_at can poll an immediately ready future even at its deadline.
        if Instant::now() >= self.deadline() {
            return Ok("expired_in_queue");
        }
        let observation = tokio::time::timeout_at(self.deadline(), observe(self));
        let result = if let Some(closed) = &self.evaluation {
            tokio::select! {
                biased;
                _ = closed.cancelled() => return Ok("private_paused"),
                result = observation => result,
            }
        } else {
            observation.await
        };
        let status = result.unwrap_or(Ok("timed_out"))?;
        if status == "observed" {
            *previous_epoch = Some(self.utterance.capture_epoch);
        }
        Ok(status)
    }
}

struct AmbientRoom {
    tx: mpsc::Sender<QueuedAmbient>,
    interrupted: bool,
}

impl AmbientRoom {
    // A full queue loses the incoming segment. Mark only the next arrival so
    // the segments already waiting in this room can still join in order.
    fn enqueue(
        &mut self,
        utterance: AudioUtterance,
        received: Instant,
        evaluation: Option<CancellationToken>,
    ) -> Option<QueuedAmbient> {
        let item = QueuedAmbient {
            utterance,
            evaluation,
            received,
            interrupted: std::mem::take(&mut self.interrupted),
        };
        match self.tx.try_send(item) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Closed(returned)) => return Some(returned),
            Err(mpsc::error::TrySendError::Full(dropped)) => {
                self.interrupted = true;
                tracing::warn!(
                    room_id = %dropped.utterance.room_id,
                    utterance_id = %dropped.utterance.utterance_id,
                    "Ambient room worker queue full; dropping utterance"
                );
            }
        }
        None
    }
}

fn enqueue_distillation(tx: &mpsc::Sender<ClosedSession>, session: ClosedSession) {
    if let Err(mpsc::error::TrySendError::Full(dropped)) = tx.try_send(session) {
        tracing::warn!(
            conversation_id = %dropped.conversation_id,
            room_id = %dropped.room_id,
            "Ambient distiller queue full; dropping closed session"
        );
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ActiveTurns {
    zones: Arc<Mutex<HashMap<String, Lease>>>,
    admission: Arc<Mutex<AdmissionQueue>>,
    pub(super) followups: Arc<super::followup::FollowUps>,
}

#[derive(Debug, Clone)]
pub(super) struct Lease {
    pub(super) id: String,
    pub(super) cancel: CancellationToken,
    pub(super) cancel_rpc: Arc<OnceCell<()>>,
    pending: Option<Arc<PendingLight>>,
}

#[derive(Debug)]
pub(crate) struct Turn {
    active: ActiveTurns,
    pub(crate) zone: String,
    pub(super) lease: Lease,
}

impl Turn {
    pub(super) fn owned_switch(&self) -> Option<&PendingLight> {
        self.lease
            .pending
            .as_deref()
            .filter(|p| p.owns(&self.lease.id))
    }
}

#[derive(Debug)]
struct AdmissionLane {
    slots: Arc<Semaphore>,
    tail: Option<oneshot::Receiver<()>>,
}

#[derive(Debug, Default)]
struct AdmissionQueue {
    lanes: HashMap<String, AdmissionLane>,
    // Opaque audiod recording IDs only. Shared by all rooms and retained
    // through resubscription, even if the first turn failed or was cancelled.
    recent: HashMap<String, Instant>,
    // If there is no room for another ID, refuse the pre-overload
    // backlog even after one of the earlier reservations expires.
    overflow: Option<(u64, Instant)>,
}

impl AdmissionQueue {
    fn consume(
        &mut self,
        id: &str,
        captured_ms: u64,
        received: Instant,
    ) -> Result<(), AdmissionSkip> {
        self.recent
            .retain(|_, at| received.duration_since(*at) < TURN_TIMEOUT);
        if self.recent.contains_key(id) {
            return Err(AdmissionSkip::Duplicate);
        }
        if self.overflow.is_some_and(|(through, at)| {
            received.duration_since(at) < TURN_TIMEOUT && captured_ms <= through
        }) {
            return Err(AdmissionSkip::QueueFull);
        }
        if self.recent.len() >= MAX_RECENT_CAPTURES {
            self.overflow = Some((captured_ms, received));
            return Err(AdmissionSkip::QueueFull);
        }
        self.recent.insert(id.to_owned(), received);
        Ok(())
    }
}

struct Admission {
    generation: u64,
    received: tokio::time::Instant,
    _slot: OwnedSemaphorePermit,
    previous: Option<oneshot::Receiver<()>>,
    // Dropping the guard releases the next admission, including on error and cancellation.
    _release: oneshot::Sender<()>,
}

impl ActiveTurns {
    #[cfg(test)]
    fn reserve(&self, zone: &str, capture: &str) -> Result<Admission, AdmissionSkip> {
        self.reserve_capture(zone, capture, 1, None)
    }

    /// Reserve in capture order, before spawning. Never wait for another room or for TTS.
    fn reserve_capture(
        &self,
        zone: &str,
        capture: &str,
        captured_ms: u64,
        skip: Option<AdmissionSkip>,
    ) -> Result<Admission, AdmissionSkip> {
        let mut queue = self
            .admission
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let received = Instant::now();
        // Even a rejected follow-up or a full lane consumes this capture.
        // Reconnecting must not dispatch a previously discarded recording.
        queue.consume(capture, captured_ms, received)?;
        if let Some(reason) = skip {
            return Err(reason);
        }
        let lane = queue
            .lanes
            .entry(zone.to_owned())
            .or_insert_with(|| AdmissionLane {
                slots: Arc::new(Semaphore::new(ROOM_ADMISSIONS)),
                tail: None,
            });
        let slot = Arc::clone(&lane.slots)
            .try_acquire_owned()
            .map_err(|_| AdmissionSkip::QueueFull)?;
        let (release, next) = oneshot::channel();
        let previous = lane.tail.replace(next);
        Ok(Admission {
            generation: self.followups.generation(),
            received,
            previous,
            _slot: slot,
            _release: release,
        })
    }

    pub(super) fn start(
        &self,
        zone: &str,
        parent: &CancellationToken,
        replace: bool,
    ) -> Option<(Turn, Option<Lease>)> {
        self.start_voice(zone, parent, replace, Arrival::Other)
    }

    pub(super) fn reserve_idle(&self, zone: &str, parent: &CancellationToken) -> Option<Turn> {
        let (turn, previous) = self.start_voice(zone, parent, false, Arrival::Other)?;
        debug_assert!(previous.is_none());
        Some(turn)
    }

    fn start_voice(
        &self,
        zone: &str,
        parent: &CancellationToken,
        replace: bool,
        arrival: Arrival,
    ) -> Option<(Turn, Option<Lease>)> {
        let mut zones = self
            .zones
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !replace && zones.contains_key(zone) {
            return None;
        }
        let id = crate::id("play");
        let cancel = parent.child_token();
        let mut defer_stop = false;
        let mut inherited = None;
        if let Some(old) = zones.get(zone)
            && let Some(pending) = &old.pending
        {
            if let Arrival::Read(stamp) = &arrival
                && let Some(handoff) = pending.yield_to(*stamp)
            {
                // The switch owner must remain alive until submission. A
                // second read may immediately silence the first reader.
                defer_stop = pending.owns(&old.id) && matches!(handoff, Handoff::BeforeSubmission);
                inherited = Some(Arc::clone(pending));
            } else {
                pending.abandon();
            }
        }
        let lease = Lease {
            pending: match arrival {
                Arrival::Switch(stamp, action) => {
                    Some(PendingLight::new(&id, &cancel, stamp, action))
                }
                _ => inherited,
            },
            id,
            cancel,
            cancel_rpc: Arc::default(),
        };
        let previous = zones
            .insert(zone.to_owned(), lease.clone())
            .filter(|_| !defer_stop);
        if let Some(old) = &previous {
            old.cancel.cancel();
        }
        Some((
            Turn {
                active: self.clone(),
                zone: zone.to_owned(),
                lease,
            },
            previous,
        ))
    }

    /// Admission can still be transcribing after the review idle delay.
    /// Do not redefine busy() here: a recovery owns an admission itself.
    pub(super) fn pending_admissions(&self) -> bool {
        self.admission
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lanes
            .values()
            .any(|lane| lane.slots.available_permits() < ROOM_ADMISSIONS)
    }

    pub(super) fn busy(&self, zone: &str) -> bool {
        self.zones
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(zone)
    }

    pub(super) fn withdraw_switch(&self, u: &AudioUtterance, generation: u64, text: &str) -> bool {
        let pending = self
            .zones
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&u.room_id)
            .and_then(|lease| lease.pending.clone());
        pending.is_some_and(|p| p.withdraw(u, generation, text))
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if let Some(pending) = self.owned_switch() {
            pending.abandon();
        }
        let mut zones = self
            .active
            .zones
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if zones
            .get(&self.zone)
            .is_some_and(|lease| lease.id == self.lease.id)
        {
            zones.remove(&self.zone);
        }
    }
}

// All tasks stay owned by this listener, including during reconnect and
// shutdown. Only an irrevocably rejected turn with its PCM and lane released
// may borrow a receipt slot. Keep its permit in the JoinSet result until reap:
// otherwise a fast reply could fill the voice budget again before join_next.
struct VoiceJobs {
    tasks: JoinSet<Option<OwnedSemaphorePermit>>,
    receipts: HashMap<String, Arc<Semaphore>>,
}

impl VoiceJobs {
    fn new(config: &nexa_config::RoomsConfig) -> Self {
        // A burst from one room cannot borrow another room's notice.
        let receipts = config
            .rooms
            .iter()
            .map(|room| (room.room_id.clone(), Arc::new(Semaphore::new(1))))
            .collect();
        Self {
            tasks: JoinSet::new(),
            receipts,
        }
    }

    fn available_receipts(&self) -> usize {
        self.receipts
            .values()
            .map(|slot| slot.available_permits())
            .sum()
    }

    fn full(&self) -> bool {
        let rooms = self.receipts.len();
        let notices = rooms - self.available_receipts();
        self.tasks.len().saturating_sub(notices) >= rooms.saturating_mul(4)
    }

    fn spawn(&mut self, work: impl Future<Output = ()> + Send + 'static) {
        self.tasks.spawn(async move {
            work.await;
            None
        });
    }
}

impl Brain {
    /// Subscribe and reconnect until shutdown. Capture work remains bounded by room count.
    pub async fn run_voice(self: Arc<Self>) {
        tokio::join!(Arc::clone(&self).listen(), self.run_command_review());
    }

    async fn listen(self: Arc<Self>) {
        let mut jobs = VoiceJobs::new(&self.config.rooms);
        let mut ambient_rooms: HashMap<String, AmbientRoom> = HashMap::new();
        let (distill_tx, mut distill_rx) = mpsc::channel::<ClosedSession>(DISTILL_QUEUE_CAPACITY);
        if self.config.core.audio.voice_evaluation_only {
            // Private conversations stay in their volatile archive. Even a
            // mistaken distillation enqueue cannot reach durable memory.
            drop(distill_rx);
        } else {
            let distill_brain = Arc::clone(&self);
            jobs.spawn(async move {
                loop {
                    tokio::select! {
                        biased;
                        _ = distill_brain.shutdown.cancelled() => break,
                        maybe = distill_rx.recv() => {
                            let Some(session) = maybe else { break };
                            distill_brain.distill_closed_session(session).await;
                        }
                    }
                }
            });
        }
        let ambient_enabled = self.config.core.memory.ambient_enabled && self.memory.is_some();
        let mut delay = RECONNECT_DELAY;
        let mut attempts = 0_u64;
        while !self.shutdown.is_cancelled() {
            let result = tokio::select! {
                _ = self.shutdown.cancelled() => break,
                result = tokio::time::timeout(SUBSCRIBE_TIMEOUT, self.audio.subscribe(ambient_enabled)) => result,
            };
            let code = match result {
                Ok(Ok(mut stream)) => {
                    self.events.voice_connection(true);
                    tracing::info!(attempts, "Voice subscription connected");
                    attempts = 0;
                    delay = RECONNECT_DELAY;
                    loop {
                        tokio::select! {
                            biased;
                            _ = self.shutdown.cancelled() => break tonic::Code::Cancelled,
                            Some(result) = jobs.tasks.join_next(), if !jobs.tasks.is_empty() => {
                                self.voice_completion(result);
                            }
                            item = stream.next() => match item {
                                Some(Ok(utterance)) => self.accept(utterance, &mut jobs, &mut ambient_rooms, &distill_tx, ambient_enabled),
                                Some(Err(error)) => break error.code(),
                                None => break tonic::Code::Unavailable,
                            }
                        }
                    }
                }
                Ok(Err(error)) => error.code(),
                Err(_) => tonic::Code::DeadlineExceeded,
            };
            if self.shutdown.is_cancelled() {
                break;
            }
            self.events.voice_connection(false);
            self.active.followups.disconnect();
            for room in ambient_rooms.values_mut() {
                room.interrupted = true;
            }
            attempts = attempts.saturating_add(1);
            if attempts.is_power_of_two() {
                tracing::warn!(
                    ?code,
                    attempts,
                    delay_ms = delay.as_millis(),
                    "Voice subscription unavailable"
                );
            }
            tokio::select! {
                _ = self.shutdown.cancelled() => break,
                _ = tokio::time::sleep(delay) => {}
            }
            delay = (delay * 2).min(MAX_RECONNECT_DELAY);
        }
        ambient_rooms.clear();
        drop(distill_tx);
        let grace = async {
            while let Some(result) = jobs.tasks.join_next().await {
                self.voice_completion(result);
            }
        };
        if tokio::time::timeout(Duration::from_millis(600), grace)
            .await
            .is_err()
        {
            self.review.job_failed();
            jobs.tasks.shutdown().await;
        }
    }

    fn voice_completion(
        &self,
        result: Result<Option<OwnedSemaphorePermit>, tokio::task::JoinError>,
    ) {
        if result.is_err() {
            self.review.job_failed();
            tracing::warn!("voice worker exited unexpectedly");
        }
    }

    fn spawn_ambient_room_worker(
        self: &Arc<Self>,
        room_id: String,
        distill_tx: mpsc::Sender<ClosedSession>,
        jobs: &mut VoiceJobs,
    ) -> AmbientRoom {
        let (tx, mut rx) = mpsc::channel::<QueuedAmbient>(AMBIENT_ROOM_QUEUE_CAPACITY);
        let brain = Arc::clone(self);
        jobs.spawn(async move {
            let mut previous_epoch = None;
            let mut sweep = tokio::time::interval(AMBIENT_IDLE_SWEEP_INTERVAL);
            sweep.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            sweep.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = brain.shutdown.cancelled() => break,
                    maybe = rx.recv() => {
                        let Some(mut item) = maybe else { break };
                        let started = Instant::now();
                        let queue_ms = started.saturating_duration_since(item.received).as_millis();
                        let mut rejection = None;
                        let result = tokio::select! {
                            biased;
                            _ = brain.shutdown.cancelled() => Ok("cancelled"),
                            result = item.process(&mut previous_epoch, async |item| {
                                brain.ambient(item, &distill_tx, &mut rejection).await
                            }) => result,
                        };
                        let utterance_id = &item.utterance.utterance_id;
                        let latency_ms = started.elapsed().as_millis();
                        match result {
                            Ok(status @ ("expired_in_queue" | "timed_out")) => tracing::warn!(
                                %room_id, %utterance_id, queue_ms, latency_ms, status,
                                code = ?tonic::Code::DeadlineExceeded, "Ambient observation"),
                            Ok(status) => tracing::info!(
                                %room_id, %utterance_id, queue_ms, latency_ms, status,
                                noise_reason = rejection.filter(|_| status == FILTERED_NOISE).map(NoiseReason::label),
                                "Ambient observation"),
                            Err(error) => tracing::warn!(%room_id, %utterance_id, queue_ms, latency_ms,
                                status = "failed_closed", code = ?error.code(), "Ambient observation"),
                        }
                    }
                    _ = sweep.tick(), if !brain.config.core.audio.voice_evaluation_only => {
                        if let Some(closed) = brain.ambient.take_idle(&room_id, brain.now()) {
                            enqueue_distillation(&distill_tx, closed);
                        }
                    }
                }
            }
        });
        AmbientRoom {
            tx,
            interrupted: false,
        }
    }

    fn accept(
        self: &Arc<Self>,
        utterance: AudioUtterance,
        jobs: &mut VoiceJobs,
        ambient_rooms: &mut HashMap<String, AmbientRoom>,
        distill_tx: &mpsc::Sender<ClosedSession>,
        ambient_enabled: bool,
    ) {
        if !self.zone(&utterance.room_id)
            || utterance.utterance_id.len() > 128
            || utterance.utterance_id.trim().is_empty()
            || utterance.sample_rate != self.config.core.audio.capture_sample_rate
            || utterance.pcm_f32le.is_empty()
            || !utterance.pcm_f32le.len().is_multiple_of(4)
            || utterance.pcm_f32le.len() > 4 * 1024 * 1024
        {
            if utterance.kind() == UtteranceKind::Ambient
                && let Some(room) = ambient_rooms.get_mut(&utterance.room_id)
            {
                room.interrupted = true;
            }
            self.events.skipped(AdmissionSkip::Invalid);
            return;
        }
        if utterance.kind() == UtteranceKind::MultiRateWake
            && !self
                .config
                .core
                .audio
                .multi_rate_wake
                .as_ref()
                .is_some_and(|c| c.room_id == utterance.room_id)
        {
            // Fail closed on mismatched daemon configurations before touching
            // either recognizer, the private review or a prior continuation.
            self.events.skipped(AdmissionSkip::Invalid);
            self.event(
                LiveEventKind::Turn, &utterance.room_id, &utterance.utterance_id,
                json!({"kind":utterance.kind().as_str_name(), "admitted":false, "reason":"multi_rate_not_configured"}),
            );
            return;
        }
        let brain = Arc::clone(self);
        let evaluation = self.config.core.audio.voice_evaluation_only;
        if utterance.kind() == UtteranceKind::Ambient {
            if !ambient_enabled {
                return;
            }
            let window = if evaluation {
                // Bind queued speech at receipt, not at the next available
                // worker slot. Neither legacy nor guests have this window.
                let Some(closed) = self.review.evaluation_window() else {
                    return;
                };
                Some(closed)
            } else {
                if self.review.ambient_path() == super::review::AmbientPath::Paused {
                    return;
                }
                None
            };
            let received = Instant::now();
            let room_id = utterance.room_id.clone();
            let room = ambient_rooms.entry(room_id.clone()).or_insert_with(|| {
                self.spawn_ambient_room_worker(room_id.clone(), distill_tx.clone(), jobs)
            });
            if let Some(returned) = room.enqueue(utterance, received, window) {
                *room = self.spawn_ambient_room_worker(room_id.clone(), distill_tx.clone(), jobs);
                if room.tx.try_send(returned).is_err() {
                    tracing::warn!(%room_id, "ambient room worker queue unavailable");
                }
            }
        } else if matches!(
            utterance.kind(),
            UtteranceKind::Command
                | UtteranceKind::RecoveredCommand
                | UtteranceKind::MultiRateWake
                | UtteranceKind::FollowUp
        ) {
            // After the ID guard expires, the original capture can no longer
            // be live. Do not retain or transcribe delayed or future audio.
            let now_ms = self.now();
            if !live_capture(now_ms, utterance.captured_at_unix_ms) {
                self.events.skipped(AdmissionSkip::Stale);
                return;
            }
            // A short job (including a dropped notice) may have finished
            // after select polled join_next and before this arrival.
            // Reclaim ready results without waiting for any worker.
            while let Some(result) = jobs.tasks.try_join_next() {
                self.voice_completion(result);
            }
            let skip = if !evaluation
                && utterance.kind() == UtteranceKind::FollowUp
                && !self
                    .active
                    .followups
                    .active(&utterance, self.clock.monotonic())
            {
                Some(AdmissionSkip::ExpiredFollowup)
            } else if jobs.full() {
                Some(AdmissionSkip::QueueFull)
            } else {
                None
            };
            let result = self.active.reserve_capture(
                &utterance.room_id,
                &utterance.utterance_id,
                utterance.captured_at_unix_ms,
                skip,
            );
            if evaluation {
                // Consume the same capture IDs and room budget as normal turns.
                // No review outcome, including a failed insert, can fall through.
                if matches!(result, Err(AdmissionSkip::Duplicate)) {
                    self.events.skipped(AdmissionSkip::Duplicate);
                    return;
                }
                let closed = self
                    .review
                    .evaluation_attempt(&utterance, now_ms, result.is_ok());
                self.event(
                    LiveEventKind::Turn,
                    &utterance.room_id,
                    &utterance.utterance_id,
                    json!({"admitted":false, "reason":"voice_evaluation_only"}),
                );
                match (result, closed) {
                    (Ok(admission), Some(closed)) => {
                        jobs.spawn(async move {
                            brain.evaluate_voice(utterance, admission, closed).await;
                        });
                    }
                    (Err(reason), _) => self.events.skipped(reason),
                    (Ok(_), None) => {}
                }
                return;
            }
            // Keep discarded attempts in the separately authorized volatile
            // review, excluding known duplicates.
            if !matches!(result, Err(AdmissionSkip::Duplicate)) {
                self.review.attempt(&utterance, now_ms);
                if !matches!(result, Err(AdmissionSkip::ExpiredFollowup)) {
                    self.review.activity();
                }
            }
            let admission = match result {
                Ok(admission) => admission,
                Err(reason) => {
                    self.events.skipped(reason);
                    if matches!(reason, AdmissionSkip::QueueFull) {
                        tracing::warn!(room_id = %utterance.room_id, reason = "voice_queue_full", "Voice admission skipped");
                    }
                    return;
                }
            };
            // zone() and the immutable receipt map share the same configuration.
            let receipt = Arc::clone(&jobs.receipts[&utterance.room_id]);
            jobs.tasks
                .spawn(async move { brain.command(utterance, admission, receipt).await });
        }
    }

    pub(super) async fn transcribe(
        &self,
        utterance: &AudioUtterance,
        mode: SttMode,
    ) -> Result<TranscribeResponse, Status> {
        let (beam_size, initial_prompt, hotwords) = if mode == SttMode::Command {
            (
                crate::COMMAND_STT_BEAM_SIZE,
                crate::COMMAND_STT_INITIAL_PROMPT.to_owned(),
                crate::COMMAND_STT_HOTWORDS.to_owned(),
            )
        } else {
            (0, String::new(), String::new())
        };
        let response = self
            .ml
            .transcribe(TranscribeRequest {
                include_wake_rates: false,
                include_trial_voice: false,
                spanish_pair_recipe: 0,
                include_literal_probe: false,
                pcm_f32le: utterance.pcm_f32le.clone(),
                sample_rate: utterance.sample_rate,
                language: self.config.core.nlu.language.clone(),
                beam_size,
                initial_prompt,
                hotwords,
                mode: mode.into(),
            })
            .await?;
        if response.text.len() > 4096 {
            return Err(Status::resource_exhausted("transcript too long"));
        }
        Ok(response)
    }

    fn room_media_playing(&self, room_id: &str) -> bool {
        self.catalog().entities.into_iter().any(|entity| {
            entity.room_id == room_id
                && entity.domain == "media_player"
                && entity.state == "playing"
        })
    }

    pub(crate) async fn ambient_control(&self) -> Result<v1::AmbientControlStatus, Status> {
        let memory = self
            .memory
            .as_deref()
            .ok_or_else(|| Status::failed_precondition("memory disabled"))?;
        let control = tokio::time::timeout(AMBIENT_CONTROL_TIMEOUT, memory.ambient_control())
            .await
            .map_err(|_| Status::deadline_exceeded("ambient control lookup timed out"))??;
        if !self.ambient.apply_control(&control) {
            return Err(Status::failed_precondition(
                "stale ambient control revision",
            ));
        }
        Ok(control)
    }

    async fn ambient(
        &self,
        item: &QueuedAmbient,
        distill_tx: &mpsc::Sender<ClosedSession>,
        rejection: &mut Option<NoiseReason>,
    ) -> Result<&'static str, Status> {
        use super::review::{AmbientPath, Speech};
        let utterance = &item.utterance;
        let path = self.review.ambient_path();
        if path == AmbientPath::Paused
            || (self.config.core.audio.voice_evaluation_only
                && (!matches!(path, AmbientPath::Private(_)) || item.evaluation.is_none()))
        {
            return Ok("private_paused");
        }
        let Some(memory) = &self.memory else {
            return Ok("memory_disabled");
        };
        let before = self.ambient_control().await?;
        // A segment can span pause/resume, or wait in the room queue across it.
        // Gate the earliest possible sample before either inference sees the PCM.
        if !nexa_proto::ambient_observation_allowed(&before, utterance.captured_at_unix_ms) {
            return Ok(if before.paused {
                "paused"
            } else {
                "before_resume"
            });
        }
        // Control lookup consumes the same budget as queueing and inference.
        if Instant::now() >= item.deadline() {
            return Ok("timed_out");
        }
        if let AmbientPath::Private(generation) = &path
            && !self.review.private_source_allowed(
                utterance,
                self.now(),
                generation,
                before.updated_at_unix_ms,
                item.evaluation.as_ref(),
            )
        {
            return Ok("review_skipped");
        }
        let transcript = self.transcribe(utterance, SttMode::Ambient);
        let embedding = self.ml.embed_speaker(v1::EmbedSpeakerRequest {
            pcm_f32le: utterance.pcm_f32le.clone(),
            sample_rate: utterance.sample_rate,
        });
        let usable = |embedding: &v1::SpeakerEmbeddingResponse| {
            embedding.vector.len() == 192
                && embedding.vector.iter().all(|value| value.is_finite())
                && !embedding.encoder_model_key.trim().is_empty()
        };
        let (transcript, embedding) = if matches!(path, AmbientPath::Private(_)) {
            // A failed or slow encoder must not cost a good transcript.
            // Absence of a vector results in an unassigned voice.
            let (transcript, label) = tokio::try_join!(transcript, async {
                Ok::<_, Status>(
                    tokio::time::timeout(PRIVATE_LABEL_TIMEOUT, embedding)
                        .await
                        .ok()
                        .and_then(Result::ok)
                        .filter(usable)
                        .unwrap_or_default(),
                )
            })?;
            (transcript, label)
        } else {
            let (transcript, embedding) = tokio::try_join!(transcript, embedding)?;
            if !usable(&embedding) {
                return Err(Status::data_loss("invalid speaker embedding"));
            }
            (transcript, embedding)
        };
        let after = self.ambient_control().await?;
        if after.paused || after.revision != before.revision {
            return Ok("control_changed");
        }
        let media_playing = self.room_media_playing(&utterance.room_id);
        let Some(source) =
            self.ambient
                .classify(utterance, &transcript, media_playing, after.revision)
        else {
            return Ok("control_changed");
        };
        if path != self.review.ambient_path() {
            return Ok("control_changed");
        }
        if let AmbientPath::Private(generation) = &path {
            // Do not identify a person, create a fingerprint, send ambient
            // text to distillation or let a media stream pass via identity.
            match source {
                SourceKind::Noise(reason) => {
                    // Only the closed cause reaches the existing observation.
                    // No fallback transcription, extra retention or session.
                    *rejection = Some(reason);
                    return Ok(FILTERED_NOISE);
                }
                SourceKind::MediaTv { .. } => return Ok("filtered_media_tv"),
                SourceKind::Live => {}
            }
            let saved = self.review.speech(
                utterance,
                self.now(),
                generation,
                Speech {
                    text: transcript.text.trim(),
                    vector: &embedding.vector,
                    model: &embedding.encoder_model_key,
                    control: after.revision,
                    interrupted: item.interrupted,
                    reliable: !embedding.vector.is_empty()
                        && transcript.no_speech_prob <= 0.20
                        && transcript.avg_logprob >= -0.85
                        && utterance.speech_ratio >= 0.35,
                },
                item.evaluation.as_ref(),
            );
            return Ok(if saved { "observed" } else { "review_skipped" });
        }
        let Some(_legacy) = self.review.legacy_observation().await else {
            return Ok("control_changed");
        };
        match source {
            // The diagnostic cause requires the private review consent above.
            // Keep the legacy event at its original granularity.
            SourceKind::Noise(_) => return Ok(FILTERED_NOISE),
            SourceKind::MediaTv {
                confirmed_by_ha: true,
            } => return Ok("filtered_media_tv"),
            SourceKind::MediaTv {
                confirmed_by_ha: false,
            } => {
                let identified = tokio::time::timeout(
                    VOICE_ID_TIMEOUT,
                    memory.identify_voice(v1::IdentifyVoiceRequest {
                        embedding: embedding.vector.clone(),
                        encoder_model_key: embedding.encoder_model_key.clone(),
                        room_id: utterance.room_id.clone(),
                        actor: Some(v1::ActorContext {
                            subject: "nexa-brain".into(),
                            role: v1::Role::Operator as i32,
                            permissions: vec![v1::Permission::VoicesRead as i32],
                            ..Default::default()
                        }),
                    }),
                )
                .await;
                if !matches!(identified, Ok(Ok(ref res)) if res.consented && !res.profile_id.is_empty())
                {
                    return Ok("filtered_media_tv");
                }
            }
            SourceKind::Live => {}
        }
        if Instant::now() >= item.deadline() {
            return Ok("timed_out");
        }
        let Some((conversation_id, idle_closed)) = self.ambient.prepare_ambient(
            &utterance.room_id,
            utterance.captured_at_unix_ms,
            after.revision,
        ) else {
            return Ok("control_changed");
        };
        if let Some(closed) = idle_closed {
            enqueue_distillation(distill_tx, closed);
        }
        // The observation receipt is acoustic metadata. It does not enter command admission.
        let receipt = memory
            .observe_voice(v1::RecordVoiceObservationRequest {
                utterance_id: utterance.utterance_id.clone(),
                room_id: utterance.room_id.clone(),
                embedding: embedding.vector,
                encoder_model_key: embedding.encoder_model_key,
                transcript_preview: truncate_utf8_bytes(
                    transcript.text.trim(),
                    MAX_OBSERVATION_PREVIEW_BYTES,
                ),
                captured_at_unix_ms: utterance.captured_at_unix_ms,
                conversation_id: conversation_id.clone(),
            })
            .await?;
        if Instant::now() >= item.deadline() {
            return Ok("timed_out");
        }
        if let Some(window_closed) = self.ambient.finish_ambient(
            &utterance.room_id,
            &conversation_id,
            AmbientTurn {
                text: transcript.text,
                matched_profile_id: (!receipt.matched_profile_id.is_empty())
                    .then_some(receipt.matched_profile_id),
                captured_at_unix_ms: utterance.captured_at_unix_ms,
                continues_segment: utterance.continues_segment,
                interrupted: item.interrupted,
            },
        ) {
            enqueue_distillation(distill_tx, window_closed);
        }
        Ok("observed")
    }

    /// The primary local read uses normal command STT parameters. Only a
    /// private page read may interpret its text through the pure preview.
    async fn evaluate_voice(
        &self,
        utterance: AudioUtterance,
        mut admission: Admission,
        closed: CancellationToken,
    ) {
        let deadline = admission.received + ADMISSION_TIMEOUT;
        let read = async {
            if let Some(previous) = admission.previous.take() {
                let _ = previous.await;
            }
            if closed.is_cancelled() || Instant::now() >= deadline {
                return Err(tonic::Code::DeadlineExceeded);
            }
            self.transcribe(&utterance, SttMode::Command)
                .await
                .map_err(|error| error.code())
        };
        let transcript = tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => return,
            _ = closed.cancelled() => return,
            result = tokio::time::timeout_at(deadline, read) => result.unwrap_or(Err(tonic::Code::DeadlineExceeded)),
        };
        let text = match &transcript {
            Ok(t) => Ok(t.text.as_str()),
            Err(code) => Err(*code),
        };
        self.review
            .finish_evaluation(&closed, &utterance, text, self.now());
    }

    async fn send_rejection(
        &self,
        receipt: Arc<Semaphore>,
        request: v1::ReleaseRejectedWakeRequest,
    ) -> Option<OwnedSemaphorePermit> {
        if self.shutdown.is_cancelled() {
            return None;
        }
        let Ok(permit) = receipt.try_acquire_owned() else {
            // The optional notice may be lost. Never wait for capacity
            // or retry an acknowledgement from an older subscription.
            let total = self.events.wake_receipt(WakeReceipt::Busy);
            if total.is_power_of_two() {
                tracing::warn!(total, "negative wake receipt budget exhausted");
            }
            return None;
        };
        tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => (),
            sent = tokio::time::timeout(
                crate::clients::REJECTED_WAKE_RPC,
                self.audio.release_rejected_wake(request),
            ) => {
                // A reply also covers intentional no-ops. Count
                // transport outcomes only, never identity or text.
                if matches!(sent, Ok(Ok(()))) {
                    self.events.wake_receipt(WakeReceipt::Replied);
                } else {
                    let total = self.events.wake_receipt(WakeReceipt::Unconfirmed);
                    if total.is_power_of_two() {
                        tracing::warn!(total, timed_out=sent.is_err(), "negative wake receipt unconfirmed");
                    }
                }
            },
        }
        Some(permit)
    }

    async fn command(
        &self,
        utterance: AudioUtterance,
        mut admission: Admission,
        receipt: Arc<Semaphore>,
    ) -> Option<OwnedSemaphorePermit> {
        let room = &utterance.room_id;
        let deadline = admission.received + TURN_TIMEOUT;
        let admit_by = admission.received + ADMISSION_TIMEOUT;
        let prepare = async {
            if let Some(previous) = admission.previous.take() {
                let _ = previous.await;
            }
            if tokio::time::Instant::now() >= admit_by {
                return Err(Status::deadline_exceeded("voice admission expired"));
            }
            self.prepare_voice(&utterance, admission.generation).await
        };
        let result = tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => return None,
            result = tokio::time::timeout_at(admit_by, prepare) => result,
        };
        let (prepared, start) = match result {
            Ok(Ok(ControlFlow::Continue(prepared))) => prepared,
            Ok(Ok(ControlFlow::Break(VoiceDrop::Silent))) => return None,
            Ok(Ok(ControlFlow::Break(VoiceDrop::ReleaseWake(request)))) => {
                // The rejection is final. Neither a stalled peer nor a
                // transport failure may delay the next admission, retain
                // audio, or turn this decision into a failed command.
                drop(admission);
                drop(utterance);
                return self.send_rejection(receipt, request).await;
            }
            Ok(Err(error)) => {
                self.voice_failed(&utterance, error.code());
                return None;
            }
            Err(_) => {
                self.voice_failed(&utterance, tonic::Code::DeadlineExceeded);
                return None;
            }
        };
        // We still own the admission lane. A second voice from this
        // room cannot replace the reservation before drop(admission).
        // Cross-room announcements can only claim an idle room.
        let started = match start {
            VoiceStart::Reserved(turn) => Some((turn, None)),
            VoiceStart::IdleOnly => self.active.start(room, &self.shutdown, false),
            VoiceStart::Replace(arrival) => {
                self.active.start_voice(room, &self.shutdown, true, arrival)
            }
        };
        let (turn, previous) = started?;
        drop(admission);
        if let Some(previous) = previous {
            self.cancel_playback(room, &previous).await;
        }
        let cancel = &turn.lease.cancel;
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                self.cancel_playback(room, &turn.lease).await;
                tracing::info!(room_id = %room, utterance_id = %utterance.utterance_id,
                    code = ?tonic::Code::Cancelled, "Voice turn cancelled");
                self.event(LiveEventKind::Tts, room, &utterance.utterance_id, json!({"status": "cancelled"}));
                return None;
            }
            result = tokio::time::timeout_at(deadline, async {
                // Do not hold an admission slot while the earlier speaker
                // is stopping. A newer request can still withdraw the switch.
                if let Some(pending)=&turn.lease.pending
                    && !pending.owns(&turn.lease.id)
                {
                    pending.wait(prepared.asks_about_light(room)).await;
                }
                self.respond(&utterance, &turn, prepared).await
            }) => result,
        };
        let code = match result {
            Ok(Ok(())) => return None,
            // respond can cancel its own token and return in the same poll.
            // play_speech already emitted the terminal TTS event in this case.
            Ok(Err(error)) if super::tts::is_barge_in(&error) => {
                self.cancel_playback(room, &turn.lease).await;
                tracing::info!(room_id = %room, utterance_id = %utterance.utterance_id,
                    code = ?error.code(), reason = "barge_in", "Voice turn cancelled");
                return None;
            }
            Ok(Err(error)) => error.code(),
            Err(_) => tonic::Code::DeadlineExceeded,
        };
        cancel.cancel();
        self.cancel_playback(room, &turn.lease).await;
        self.voice_failed(&utterance, code);
        None
    }

    fn voice_failed(&self, utterance: &AudioUtterance, code: tonic::Code) {
        let room = &utterance.room_id;
        tracing::warn!(room_id = %room, utterance_id = %utterance.utterance_id, ?code, "Voice turn failed");
        self.event(
            LiveEventKind::Turn,
            room,
            &utterance.utterance_id,
            json!({"status": "failed", "code": format!("{code:?}")}),
        );
    }
}

#[cfg(test)]
mod interrupted_review;

#[cfg(test)]
mod notice_pressure;

#[cfg(test)]
mod secondary_lab;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BrainError, Dependencies,
        clients::{UdsAudio, UdsMl, channel},
    };
    use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
    use nexa_household::SystemClock;
    use nexa_proto::v1::{
        audio_service_client::AudioServiceClient, ml_service_client::MlServiceClient,
    };

    #[test]
    fn reserving_an_idle_room_is_exclusive_and_releases_on_drop() {
        let zones = ActiveTurns::default();
        let parent = CancellationToken::new();
        let Some(first) = zones.reserve_idle("zone", &parent) else {
            panic!("idle room was busy");
        };
        let start = VoiceStart::Reserved(first);
        assert!(zones.reserve_idle("zone", &parent).is_none());
        drop(start);
        assert!(!zones.busy("zone"));
        let Some(second) = zones.reserve_idle("zone", &parent) else {
            panic!("room remained busy");
        };
        let Some((next, Some(previous))) = zones.start("zone", &parent, true) else {
            panic!("explicit replacement failed");
        };
        assert_eq!(previous.id, second.lease.id);
        assert!(second.lease.cancel.is_cancelled());
        drop(second);
        assert!(zones.busy("zone"));
        drop(next);
        assert!(!zones.busy("zone"));
    }

    #[tokio::test]
    async fn ambient_budget_includes_queueing_and_expiry_breaks_the_chain() -> Result<(), BrainError>
    {
        let now = Instant::now();
        let (tx, mut rx) = mpsc::channel(4);
        let mut room = AmbientRoom {
            tx,
            interrupted: false,
        };
        for age in [15, 2, 1, 0] {
            let queued = AudioUtterance {
                capture_epoch: if age == 0 { 2 } else { 1 },
                continues_segment: true,
                ..Default::default()
            };
            assert!(
                room.enqueue(queued, now - Duration::from_secs(age), None)
                    .is_none()
            );
        }
        let mut previous = Some(1);
        let mut stale = rx.try_recv()?;
        assert_eq!(stale.deadline(), now);
        let result = stale
            .process(&mut previous, async |_| {
                panic!("expired item reached control lookup or inference");
            })
            .await?;
        assert_eq!(result, "expired_in_queue");
        assert!(previous.is_none());

        let mut fresh = rx.try_recv()?;
        assert_eq!(fresh.deadline(), now + Duration::from_secs(13));
        fresh
            .process(&mut previous, async |item| {
                assert!(item.interrupted);
                assert!(item.utterance.continues_segment);
                Ok("observed")
            })
            .await?;
        assert_eq!(previous, Some(1));
        rx.try_recv()?
            .process(&mut previous, async |item| {
                assert!(!item.interrupted, "adjacent observations reconnect");
                Ok("observed")
            })
            .await?;
        rx.try_recv()?
            .process(&mut previous, async |item| {
                assert!(item.interrupted, "capture epoch changed");
                Ok("observed")
            })
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn ambient_overflow_only_interrupts_the_first_segment_after_loss()
    -> Result<(), BrainError> {
        let (tx, mut rx) = mpsc::channel(2);
        let mut room = AmbientRoom {
            tx,
            interrupted: false,
        };
        let utterance = || AudioUtterance {
            continues_segment: true,
            ..Default::default()
        };
        for _ in 0..3 {
            room.enqueue(utterance(), Instant::now(), None);
        }
        let mut previous = Some(0);
        for _ in 0..2 {
            rx.try_recv()?
                .process(&mut previous, async |item| {
                    assert!(!item.interrupted, "already queued before the loss");
                    Ok("observed")
                })
                .await?;
        }
        for _ in 0..2 {
            room.enqueue(utterance(), Instant::now(), None);
        }
        rx.try_recv()?
            .process(&mut previous, async |item| {
                assert!(item.interrupted, "missing predecessor");
                Ok("observed")
            })
            .await?;
        rx.try_recv()?
            .process(&mut previous, async |item| {
                assert!(!item.interrupted, "normal delivery resumed");
                Ok("filtered_noise")
            })
            .await?;
        assert!(previous.is_none(), "filtered clips cannot bridge the chain");
        Ok(())
    }

    #[tokio::test]
    async fn pending_admissions_are_ordered_and_bounded_by_room() -> Result<(), BrainError> {
        let active = ActiveTurns::default();
        assert!(!active.pending_admissions());
        let first = active.reserve("living", "one").map_err(|_| "first")?;
        assert!(active.pending_admissions());
        assert!(!active.busy("living"));
        let mut second = active.reserve("living", "two").map_err(|_| "second")?;
        assert!(matches!(
            active.reserve("living", "three"),
            Err(AdmissionSkip::QueueFull)
        ));
        let other = active.reserve("hall", "separate").map_err(|_| "other")?;
        assert!(other.previous.is_none());
        let mut wait = second.previous.take().ok_or("missing predecessor")?;
        assert!(matches!(
            wait.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        drop(first);
        assert!(wait.await.is_err());
        assert!(matches!(
            active.reserve("living", "three"),
            Err(AdmissionSkip::Duplicate)
        ));
        let mut third = active
            .reserve("living", "new-after-pressure")
            .map_err(|_| "room did not recover")?;
        assert!(matches!(
            active.reserve("living", "four"),
            Err(AdmissionSkip::QueueFull)
        ));
        drop(second);
        assert!(
            third
                .previous
                .take()
                .ok_or("missing predecessor")?
                .await
                .is_err()
        );
        drop(third);
        assert!(active.pending_admissions());
        drop(other);
        assert!(!active.pending_admissions());
        Ok(())
    }

    #[tokio::test]
    async fn capture_reservations_survive_disconnect_and_never_evict_live_ids()
    -> Result<(), BrainError> {
        let active = ActiveTurns::default();
        let original = active.reserve("living", "one").map_err(|_| "original")?;
        assert!(matches!(
            active.reserve("hall", "one"),
            Err(AdmissionSkip::Duplicate)
        ));
        drop(original);
        active.followups.disconnect();
        assert!(matches!(
            active.reserve("living", "one"),
            Err(AdmissionSkip::Duplicate)
        ));
        for i in 1..MAX_RECENT_CAPTURES {
            drop(
                active
                    .reserve("living", &i.to_string())
                    .map_err(|_| "premature limit")?,
            );
        }
        assert!(matches!(
            active.reserve("hall", "next"),
            Err(AdmissionSkip::QueueFull)
        ));
        assert!(matches!(
            active.reserve("hall", "one"),
            Err(AdmissionSkip::Duplicate)
        ));
        let mut queue = active
            .admission
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let at = Instant::now();
        // Simulate one recently skipped recording immediately before the
        // older entries expire, without subtracting from system uptime.
        for accepted in queue.recent.values_mut() {
            *accepted = at;
        }
        let overflow_at = at + TURN_TIMEOUT - Duration::from_millis(1);
        assert!(matches!(
            queue.consume("dropped", 2, overflow_at),
            Err(AdmissionSkip::QueueFull)
        ));
        let later = at + TURN_TIMEOUT;
        assert!(matches!(
            queue.consume("dropped", 2, later),
            Err(AdmissionSkip::QueueFull)
        ));
        assert!(queue.consume("fresh", 3, later).is_ok());
        assert!(
            queue
                .consume("after-expiry", 1, later + TURN_TIMEOUT)
                .is_ok()
        );
        Ok(())
    }

    #[test]
    fn capture_age_rejects_missing_expired_and_future_timestamps() {
        assert!(live_capture(100_000, 100_000));
        assert!(live_capture(100_000, 25_001));
        for invalid in [0, 25_000, 100_001, u64::MAX] {
            assert!(!live_capture(100_000, invalid));
        }
    }

    #[tokio::test]
    async fn saturated_command_queue_keeps_the_active_turn() -> Result<(), BrainError> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let mut core =
            NexaConfig::from_toml_str(include_str!("../../../../config/nexa/nexa.toml"))?;
        core.paths.data_dir = dir.path().join("data");
        core.paths.runtime_dir = dir.path().join("run");
        core.paths.secrets_dir = dir.path().join("secrets");
        let mut utterance = AudioUtterance {
            room_id: "living".into(),
            utterance_id: "incoming".into(),
            sample_rate: core.audio.capture_sample_rate,
            pcm_f32le: vec![0; 4],
            kind: UtteranceKind::Command.into(),
            ..Default::default()
        };
        let config = LoadedBundle {
            core,
            rooms: RoomsConfig::load_file(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../config/nexa/rooms.example.toml"
            ))?,
            ha_controls: Default::default(),
        };
        let channel = channel(&dir.path().join("unused.sock"));
        let brain = Brain::open(
            config,
            Dependencies {
                audio: Arc::new(UdsAudio(AudioServiceClient::new(channel.clone()))),
                ml: Arc::new(UdsMl(MlServiceClient::new(channel))),
                memory: None,
                home: None,
                clock: Arc::new(SystemClock::default()),
            },
        )
        .await?;
        let (active, _) = brain
            .active
            .start(&utterance.room_id, &brain.shutdown, false)
            .ok_or("could not start active turn")?;
        let mut ambient_rooms = HashMap::new();
        let (distill_tx, _distill_rx) = mpsc::channel(1);
        let mut jobs = VoiceJobs::new(&brain.config.rooms);
        let now = brain.now();
        for invalid in ["", "    "] {
            let mut invalid_id = utterance.clone();
            invalid_id.captured_at_unix_ms = now;
            invalid_id.utterance_id = invalid.into();
            brain.accept(
                invalid_id,
                &mut jobs,
                &mut ambient_rooms,
                &distill_tx,
                false,
            );
        }
        assert_eq!(brain.events.counts().invalid, 2);
        assert!(jobs.tasks.is_empty());
        for invalid in [0, now - 75_000, now + 60_000] {
            utterance.captured_at_unix_ms = invalid;
            brain.accept(
                utterance.clone(),
                &mut jobs,
                &mut ambient_rooms,
                &distill_tx,
                false,
            );
        }
        assert_eq!(brain.events.counts().stale_captures, 3);
        assert!(jobs.tasks.is_empty());
        utterance.captured_at_unix_ms = now;
        let mut expired = utterance.clone();
        expired.utterance_id = "missed-followup".into();
        expired.kind = UtteranceKind::FollowUp.into();
        brain.accept(
            expired.clone(),
            &mut jobs,
            &mut ambient_rooms,
            &distill_tx,
            false,
        );
        assert_eq!(brain.events.counts().expired_followups, 1);
        expired.kind = UtteranceKind::Command.into();
        brain.accept(expired, &mut jobs, &mut ambient_rooms, &distill_tx, false);
        assert_eq!(brain.events.counts().duplicate_captures, 1);
        assert!(jobs.tasks.is_empty());
        let capacity = brain.config.rooms.rooms.len() * 4;
        for _ in 0..capacity {
            jobs.spawn(std::future::pending());
        }
        brain.accept(
            utterance.clone(),
            &mut jobs,
            &mut ambient_rooms,
            &distill_tx,
            false,
        );
        assert_eq!(jobs.tasks.len(), capacity);
        assert_eq!(brain.events.counts().queue_full, 1);
        assert!(!active.lease.cancel.is_cancelled());
        assert!(brain.active.busy(&utterance.room_id));

        jobs.tasks.shutdown().await;
        brain.accept(
            utterance.clone(),
            &mut jobs,
            &mut ambient_rooms,
            &distill_tx,
            false,
        );
        assert!(jobs.tasks.is_empty());
        assert_eq!(brain.events.counts().duplicate_captures, 2);
        utterance.utterance_id = "new-after-recovery".into();
        brain.accept(utterance, &mut jobs, &mut ambient_rooms, &distill_tx, false);
        assert_eq!(jobs.tasks.len(), 1);
        assert!(
            !active.lease.cancel.is_cancelled(),
            "pending speech is not yet an interruption"
        );
        jobs.tasks.shutdown().await;
        Ok(())
    }

    #[test]
    fn truncate_utf8_bytes_preserves_multibyte_boundaries() {
        let sample = "Configuración y canción con ñ y ¿¡acentos!";
        let truncated = truncate_utf8_bytes(sample, 10);
        assert!(truncated.len() <= 10);
        assert!(sample.starts_with(&truncated));
        assert_eq!(truncate_utf8_bytes("á", 1), "");
        assert_eq!(truncate_utf8_bytes("á", 2), "á");
    }

    #[tokio::test]
    async fn whisper_confidence_runs_in_shadow_while_compression_ratio_enforces()
    -> Result<(), BrainError> {
        use nexa_nlu::{
            gate::{GateContext, GateReason, SttConfidence},
            router_engine::{Route, RouteContext},
        };

        let dir = tempfile::tempdir_in("/tmp")?;
        let mut core =
            NexaConfig::from_toml_str(include_str!("../../../../config/nexa/nexa.toml"))?;
        core.paths.data_dir = dir.path().join("data");
        core.paths.runtime_dir = dir.path().join("run");
        core.paths.secrets_dir = dir.path().join("secrets");
        let config = LoadedBundle {
            core,
            rooms: RoomsConfig::load_file(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../config/nexa/rooms.example.toml"
            ))?,
            ha_controls: Default::default(),
        };
        let channel = channel(&dir.path().join("unused.sock"));
        let brain = Brain::open(
            config,
            Dependencies {
                audio: Arc::new(UdsAudio(AudioServiceClient::new(channel.clone()))),
                ml: Arc::new(UdsMl(MlServiceClient::new(channel))),
                memory: None,
                home: None,
                clock: Arc::new(SystemClock::default()),
            },
        )
        .await?;

        let low_conf = brain.router.route(
            "Nexa, prendé la luz",
            RouteContext {
                gate: GateContext {
                    confidence: SttConfidence {
                        no_speech_prob: Some(0.85),
                        avg_logprob: Some(-1.8),
                        compression_ratio: Some(1.1),
                    },
                    ..GateContext::default()
                },
                acoustic_wake: true,
                source_room: Some("escritorio"),
                wake_score: 0.54,
                rms: 0.012,
                ..RouteContext::default()
            },
        );
        assert!(low_conf.acceptance.accept);
        assert!(matches!(low_conf.route, Route::Domotics(_)));
        assert_eq!(
            low_conf.acceptance.would_reject,
            vec![GateReason::LowConfidence]
        );

        let high_comp = brain.router.route(
            "Nexa, prendé la luz",
            RouteContext {
                gate: GateContext {
                    confidence: SttConfidence {
                        no_speech_prob: Some(0.0),
                        avg_logprob: Some(-0.2),
                        compression_ratio: Some(2.5),
                    },
                    ..GateContext::default()
                },
                acoustic_wake: true,
                source_room: Some("escritorio"),
                wake_score: 0.54,
                rms: 0.012,
                ..RouteContext::default()
            },
        );
        assert!(!high_comp.acceptance.accept);
        assert_eq!(high_comp.acceptance.reason, GateReason::HighCompression);
        assert!(matches!(high_comp.route, Route::Rejected));
        Ok(())
    }
}
