//! Room supervision and capture ownership across device and inference I/O.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nexa_config::RoomDefinition;
use nexa_proto::v1::{
    AudioUtterance, CaptureControlStatus, MicCaptureState, MicrophoneRoomStatus, UtteranceKind,
};
use tokio::sync::{Semaphore, mpsc, watch};

use crate::ambient_guard::{AmbientGuard, CaptureOutcome};
use crate::arbiter::{
    ArbitrationOutcome, FrameTime, PendingWake, VoiceLead, WakeArbiter, WakeClaim,
};
use crate::barge_in::Evidence;
use crate::capture_seal::{
    CaptureError, CaptureTransition, SharedCapture, change_capture, running_epoch,
};
use crate::channel_comparison;
use crate::dsp::{FRAME_SAMPLES, NoiseFloorTracker, SAMPLE_RATE, frame_duration, frame_rms};
use crate::endpoint::{EndpointDecision, EndpointTelemetry, PostWakeEndpoint};
use crate::grpc::{AmbientDemand, AudioService, WakeEvent};
use crate::prefix_guard::PrefixGuard;
use crate::ring::{CaptureConsumer, capture_ring_with_frames};
use crate::signal_watchdog::{
    FreezeCheck, FrozenSignal, RUN_FRAMES, RecoveryBackoff, SignalWatchdog,
};
use crate::traits::{
    AmpTransport, AudioError, CaptureSource, DspProbe, PlaybackOutput, RecoveryPermit, ShadowStt,
    VadEngine, WakeEngine,
};
use crate::wake_drop::{ProvisionalVeto, QueueFailure, ShadowFailure, WakeDrop};

mod follow_up_prefix;
mod incomplete;
#[cfg(feature = "voice-lab")]
mod lab_clock;
#[cfg(feature = "voice-lab")]
mod lab_probe;
#[cfg(feature = "voice-lab")]
mod lab_screen;
#[cfg(feature = "voice-lab")]
mod lab_verifier;
#[cfg(feature = "voice-lab")]
mod late_prefix;
mod onset_debt;
mod prefix_time;
mod primary_continuity;
#[cfg(test)]
mod primary_handoff_tests;
#[cfg(test)]
mod probe_queue;
mod quiet_context;
pub(crate) mod reset;
#[cfg(feature = "voice-lab")]
pub use lab_clock::LabClockFrame;
#[cfg(feature = "voice-lab")]
pub use lab_probe::LabProbeRearm;
#[cfg(feature = "voice-lab")]
pub use lab_screen::LabProbeScreen;
#[cfg(feature = "voice-lab")]
pub use lab_verifier::LabBurst;

const FIRST_RETRY: Duration = Duration::from_millis(100);
const MAX_RETRY: Duration = Duration::from_secs(5);
const STABLE_CAPTURE: Duration = Duration::from_secs(5);
pub(crate) const FRAME_TIMEOUT: Duration = Duration::from_secs(2);
const CAPTURE_RING_FRAMES: usize = 24;
const MAX_WATCHDOG_REBOOTS_PER_HOUR: usize = 4;
const WATCHDOG_WINDOW: Duration = Duration::from_secs(3600);
const REBOOT_AFTER_NO_AUDIO_FAILURES: u32 = 3;
const DSP_PROBE_INTERVAL: Duration = Duration::from_millis(500);
const AMBIENT_MIN_VOICE_FRAMES: usize = 10; // 800 ms of voiced frames.
const AMBIENT_MAX_FRAMES: usize = 150; // 12 s, including pauses.
const NON_WAKE_END_SILENCE_FRAMES: usize = 8; // 640 ms at the capture frame size.
const AMBIENT_SILENCE_COOLDOWN: Duration = Duration::from_millis(500);
const AMBIENT_COOLDOWN_FRAMES: u64 = (AMBIENT_SILENCE_COOLDOWN.as_millis() as u64
    * SAMPLE_RATE as u64)
    .div_ceil(FRAME_SAMPLES as u64 * 1000);
const FOLLOW_UP_WINDOW: Duration = Duration::from_secs(12);
const FOLLOW_UP_MIN_VOICE_FRAMES: usize = 3;
const FOLLOW_UP_MAX_FRAMES: usize = 62; // Just under the 5 s command cap.
const FOLLOW_UP_PREROLL_FRAMES: usize = 4; // 320 ms onset pre-roll (parity with legacy follow_up_preroll_s).
const AMBIENT_PREROLL_FRAMES: usize = 6; // 480 ms onset pre-roll (parity with legacy ambient preroll_ms).
// Keep the writer's privacy boundary and idle sweep tied to the PCM geometry.
const _: () = {
    assert!(
        AMBIENT_PREROLL_FRAMES as u64 * FRAME_SAMPLES as u64 * 1000
            == nexa_proto::AMBIENT_PREROLL_MS * SAMPLE_RATE as u64
    );
    assert!(
        AMBIENT_MAX_FRAMES as u64 * FRAME_SAMPLES as u64 * 1000
            == nexa_proto::AMBIENT_MAX_SEGMENT_MS * SAMPLE_RATE as u64
    );
};
const WAKE_PREROLL_FRAMES: usize = 15; // 1.2 s pre-roll so continuous commands finishing as wake fires are preserved.
const WAKE_ONSET_FRAMES: usize = 5;
const WAKE_HISTORY_FRAMES: usize = WAKE_PREROLL_FRAMES + WAKE_ONSET_FRAMES;
// Another 320 ms can prove the quiet gap before a late trigger. Even the
// longest command (24+1 frames, then 5 s) stays within the 7 s review bound.
const MAX_QUIET_PREFIX: usize = 4;
const ONSET_GAP: usize = 2;
const BRIDGE_SPEECH_FRAMES: usize = 4;
pub(super) const WAKE_LOOKBACK_FRAMES: usize = WAKE_HISTORY_FRAMES + MAX_QUIET_PREFIX;
const _: () = {
    assert!(WAKE_PREROLL_FRAMES >= BRIDGE_SPEECH_FRAMES);
    assert!(WAKE_ONSET_FRAMES >= 2 * ONSET_GAP);
    assert!(
        (WAKE_LOOKBACK_FRAMES + 1) * FRAME_SAMPLES
            + crate::endpoint::MAX_CAPTURE.as_millis() as usize * SAMPLE_RATE as usize / 1000
            <= 7 * SAMPLE_RATE as usize
    );
};
const PREROLL_MIN_VOICED_FRAMES: usize = 3; // 240 ms of speech inside pre-roll.
const PREROLL_VAD_THRESHOLD: f32 = 0.35;
const NEAR_WAKE_LOG_MIN: f32 = 0.15;
const NEAR_WAKE_LOG_INTERVAL: Duration = Duration::from_secs(3);

/// Bounded sliding-window event counter used to escalate repeated transient errors (e.g. ALSA xruns).
#[derive(Debug)]
pub struct BurstTracker {
    limit: usize,
    window: Duration,
    events: VecDeque<Instant>,
}

impl BurstTracker {
    #[must_use]
    pub fn new(limit: usize, window: Duration) -> Self {
        let limit = limit.max(1);
        Self {
            limit,
            window,
            events: VecDeque::with_capacity(limit),
        }
    }

    /// Record an event at `now` and return `true` if the burst limit within `window` is reached.
    pub fn record_exceeded(&mut self, now: Instant) -> bool {
        while self
            .events
            .front()
            .is_some_and(|ts| now.saturating_duration_since(*ts) >= self.window)
        {
            self.events.pop_front();
        }
        self.events.push_back(now);
        self.events.len() >= self.limit
    }
}

/// Sliding-window rate limiter for hardware microphone watchdog reboots.
#[derive(Debug)]
pub struct RebootRateLimiter {
    limit: usize,
    window: Duration,
    history: VecDeque<Instant>,
    veto: RecoveryBackoff,
    reported_limit: bool,
}

impl RebootRateLimiter {
    #[must_use]
    pub fn new(limit: usize, window: Duration) -> Self {
        Self {
            limit,
            window,
            history: VecDeque::with_capacity(limit),
            veto: RecoveryBackoff::default(),
            reported_limit: false,
        }
    }

    fn available(&self, now: Instant) -> bool {
        self.veto.ready()
            && (self.history.len() < self.limit
                || self
                    .history
                    .front()
                    .is_some_and(|at| now.saturating_duration_since(*at) >= self.window))
    }

    /// Attempt to reserve one reboot slot at `now`.
    pub fn try_acquire(&mut self, now: Instant) -> bool {
        if !self.veto.ready() {
            return false;
        }
        while self
            .history
            .front()
            .is_some_and(|ts| now.saturating_duration_since(*ts) >= self.window)
        {
            self.history.pop_front();
        }
        if self.history.len() < self.limit {
            self.history.push_back(now);
            self.reported_limit = false;
            true
        } else {
            false
        }
    }

    /// One warning per continuous period of exhausted hardware slots.
    /// A short preflight cooldown alone is never a budget exhaustion.
    fn report_limit_once(&mut self) -> bool {
        self.history.len() >= self.limit && !std::mem::replace(&mut self.reported_limit, true)
    }

    /// The room supervisor serializes reset attempts. Release only its
    /// latest reservation on a confirmed veto before any hardware action.
    /// An I/O error could follow an actual write and must still count.
    fn settle(&mut self, result: &Result<bool, AudioError>) -> bool {
        if matches!(result, Ok(false)) {
            self.history.pop_back();
            self.veto.defer();
            false
        } else {
            self.veto = RecoveryBackoff::default();
            true
        }
    }
}

#[derive(Clone, Copy)]
struct BeamReading {
    started: Instant,
    generation: u64,
    radians: f32,
}

impl BeamReading {
    // Consume even on silence or a vetoed frame. Each physical poll may
    // contribute at most once, regardless of repeated numerical values.
    fn take(latest: &mut watch::Receiver<Option<Self>>) -> Option<Self> {
        if latest.has_changed().ok()? {
            *latest.borrow_and_update()
        } else {
            None
        }
    }

    fn for_frame(
        self,
        generation: Option<u64>,
        start: Option<AmbientStamp>,
        now: Instant,
    ) -> Option<f32> {
        // Reject delayed USB responses, data from before a discontinuity
        // and a live reading attached to old audio in the capture backlog.
        let start = start?.at;
        (self.generation == generation?
            && self.started >= start
            && now.checked_duration_since(self.started)? <= DSP_PROBE_INTERVAL
            && now.checked_duration_since(start)?
                <= DSP_PROBE_INTERVAL + frame_duration(FRAME_SAMPLES)
            && self.radians.is_finite())
        .then_some(self.radians)
    }
}

#[derive(Debug)]
enum ProcessExit {
    Stopped,
    Frozen(FrozenSignal),
    StalledOutput(tokio::sync::OwnedRwLockWriteGuard<()>),
}

pub fn zone_id(room_id: &str) -> String {
    format!("zone_{room_id}")
}

pub(crate) fn unix_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_millis().try_into().unwrap_or(u64::MAX),
        Err(error) => {
            tracing::warn!(%error, "system clock precedes the Unix epoch");
            0
        }
    }
}

fn unavailable(operation: &'static str, error: impl std::fmt::Display) -> AudioError {
    tracing::warn!(operation, %error, "audio operation failed");
    AudioError::Unavailable
}

fn update_microphone<A: AmpTransport, P: PlaybackOutput>(
    service: &AudioService<A, P>,
    room: &MicrophoneRoomStatus,
) {
    if let Err(error) = service.update_microphone(room.clone()) {
        tracing::warn!(room_id = %room.room_id, %error, "microphone diagnostics update failed");
    }
}

/// Acknowledge sealed admission and resume policy. Live room owners are retired
/// separately, after device stop and all capture-dependent work have completed.
pub async fn run_capture_control(
    capture: SharedCapture,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), CaptureError> {
    if *shutdown.borrow() {
        return Ok(());
    }
    let mut transitions =
        change_capture(&capture, |control| Ok(control.watch_transitions())).await?;
    loop {
        let transition = *transitions.borrow_and_update();
        if let Some(transition) = transition {
            let result = change_capture(&capture, move |control| match transition {
                CaptureTransition::Seal { revision } => control.acknowledge_seal(revision),
                CaptureTransition::Resume { revision } => control.acknowledge_resumed(revision),
            })
            .await;
            match result {
                Ok(()) => {}
                Err(
                    error @ (CaptureError::RevisionConflict { .. }
                    | CaptureError::StaleAcknowledgment),
                ) => {
                    tracing::warn!(%error, "capture transition was superseded");
                }
                Err(error) => return Err(error),
            }
        }
        tokio::select! {
            result = shutdown.wait_for(|stopping| *stopping) => {
                if let Err(error) = result {
                    tracing::warn!(%error, "capture shutdown channel closed");
                }
                return Ok(());
            }
            result = transitions.changed() => if let Err(error) = result {
                tracing::warn!(%error, "capture transition channel closed");
                return Ok(());
            },
        }
    }
}

#[derive(Clone)]
struct CaptureGate {
    control: SharedCapture,
    status: watch::Receiver<CaptureControlStatus>,
    shutdown: watch::Receiver<bool>,
    room_closed: watch::Receiver<bool>,
}

impl CaptureGate {
    fn recovery_permit(&self, epoch: u64) -> RecoveryPermit {
        let gate = self.clone();
        Box::new(move || gate.epoch() == Some(epoch))
    }

    fn stopping(&self) -> bool {
        *self.shutdown.borrow() || *self.room_closed.borrow()
    }

    fn epoch(&self) -> Option<u64> {
        if self.stopping() {
            return None;
        }
        running_epoch(&self.status.borrow())
    }

    async fn changed(&mut self) -> bool {
        tokio::select! {
            _ = self.room_closed.wait_for(|closed| *closed) => false,
            result = self.shutdown.wait_for(|stopping| *stopping) => {
                if let Err(error) = result {
                    tracing::warn!(%error, "room shutdown channel closed");
                }
                false
            }
            change = self.status.changed() => {
                if let Err(error) = change {
                    tracing::warn!(%error, "capture status channel closed");
                    return false;
                }
                true
            }
        }
    }

    async fn wait_for_epoch(&mut self) -> Option<u64> {
        loop {
            if let Some(epoch) = self.epoch() {
                return Some(epoch);
            }
            if !self.changed().await {
                return None;
            }
        }
    }

    async fn closed(&mut self, epoch: u64) {
        while self.epoch() == Some(epoch) && self.changed().await {}
    }
}

/// A single shared recognizer with at most one blocking worker, including while
/// an epoch is being sealed. Waiting rooms can cancel before entering the worker.
#[derive(Debug)]
pub struct SharedShadow<S> {
    model: Arc<Mutex<S>>,
    permit: Arc<Semaphore>,
    enabled: bool,
    additional_only: bool,
    #[cfg(test)]
    before_model_lock: Option<std::sync::mpsc::SyncSender<()>>,
}

struct ShadowResult {
    recording: Recording,
    text: Result<String, ShadowFailure>,
    latency_ms: u32,
}

impl<S: ShadowStt + 'static> SharedShadow<S> {
    pub fn new(model: S) -> Self {
        let enabled = model.is_enabled();
        let additional_only = model.additional_only();
        Self {
            model: Arc::new(Mutex::new(model)),
            permit: Arc::new(Semaphore::new(1)),
            enabled,
            additional_only,
            #[cfg(test)]
            before_model_lock: None,
        }
    }

    async fn transcribe(
        &self,
        mut gate: CaptureGate,
        epoch: u64,
        recording: Recording,
        deadline: Option<tokio::time::Instant>,
        submitted: &mut bool,
    ) -> Result<Option<ShadowResult>, ShadowFailure> {
        let verify = deadline.is_some();
        if !self.enabled || (self.additional_only && !verify) {
            if gate.epoch() != Some(epoch) {
                return Ok(None);
            }
            if verify {
                return Err(ShadowFailure::Disabled);
            }
            return Ok(Some(ShadowResult {
                recording,
                text: Ok(String::new()),
                latency_ms: 0,
            }));
        }
        let permit = tokio::select! {
            biased;
            _ = gate.closed(epoch) => return Ok(None),
            permit = Arc::clone(&self.permit).acquire_owned() =>
                permit.map_err(|_| ShadowFailure::PermitClosed)?,
        };
        if deadline.is_some_and(|until| tokio::time::Instant::now() >= until) {
            return Err(ShadowFailure::PermitTimeout);
        }
        // Only the waiter owns this ticket. Dropping it (e.g. next turn)
        // abandons queued verification, but never releases a running worker.
        let ticket = deadline.map(|_| Arc::new(()));
        let request = ticket.as_ref().map(Arc::downgrade);
        *submitted = true;
        let model = Arc::clone(&self.model);
        #[cfg(test)]
        let before_model_lock = self.before_model_lock.clone();
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let pending = || {
                if deadline.is_some_and(|until| tokio::time::Instant::now() >= until) {
                    return Err(ShadowFailure::WorkerTimeout);
                }
                Ok(request
                    .as_ref()
                    .is_none_or(|ticket| ticket.upgrade().is_some()))
            };
            if !pending()? || (verify && gate.epoch() != Some(epoch)) {
                return Ok(None);
            }
            #[cfg(test)]
            if let Some(reached) = before_model_lock {
                let _ = reached.send(());
            }
            let mut model = model.lock().map_err(|_| ShadowFailure::ModelLock)?;
            if gate.epoch() != Some(epoch) || !pending()? {
                return Ok(None);
            }
            let started = Instant::now();
            let text = if verify {
                // Only the verifier receives 320 ms of silence at either end.
                // Never extend the wire payload or the retained audio.
                const PAD: usize = 4 * FRAME_SAMPLES;
                let mut padded = vec![0.; recording.samples.len() + 2 * PAD];
                padded[PAD..PAD + recording.samples.len()].copy_from_slice(&recording.samples);
                // Commit to running only after the model lock and padding.
                if gate.epoch() != Some(epoch) || !pending()? {
                    return Ok(None);
                }
                let reply = model.transcribe(&padded);
                // The worker dates the receipt, independent of the next poll.
                // A seal during inference invalidates even a timely result.
                if !pending()? || gate.epoch() != Some(epoch) {
                    return Ok(None);
                }
                reply
            } else {
                model.transcribe(&recording.samples)
            };
            let latency_ms = started.elapsed().as_millis().try_into().unwrap_or(u32::MAX);
            Ok(Some(ShadowResult {
                recording,
                text: text.map_err(|_| ShadowFailure::Model),
                latency_ms,
            }))
        })
        .await;
        drop(ticket);
        result.map_err(|_| ShadowFailure::WorkerJoin)?
    }

    async fn resolve(
        &self,
        gate: CaptureGate,
        epoch: u64,
        recording: Recording,
    ) -> Result<Option<ShadowResult>, ShadowFailure> {
        let deadline = (recording.kind == UtteranceKind::MultiRateWake)
            .then(|| tokio::time::Instant::now() + Duration::from_millis(1800));
        let mut submitted = false;
        let job = self.transcribe(gate, epoch, recording, deadline, &mut submitted);
        let Some(until) = deadline else {
            return job.await;
        };
        // A single budget covers both phases. Waiting for the quiet proof
        // remains outside the timeout and inside the priority select.
        let outcome = tokio::time::timeout_at(until, job).await;
        let Some(result) = outcome.map_err(|_| {
            if submitted {
                ShadowFailure::WorkerTimeout
            } else {
                ShadowFailure::PermitTimeout
            }
        })??
        else {
            return Ok(None);
        };
        if result.text.as_ref().map_err(|e| *e)?.trim().is_empty() {
            return Err(ShadowFailure::Empty);
        }
        let proof = result
            .recording
            .quiet_proof
            .as_ref()
            .ok_or(ShadowFailure::MissingProof)?;
        tokio::time::sleep_until(proof.through().into()).await;
        Ok(Some(result))
    }
}

#[derive(Debug)]
pub struct RoomPipeline<C, V, W> {
    source: C,
    processor: RoomProcessor<V, W>,
}

#[derive(Debug)]
struct RoomProcessor<V, W> {
    // Survives inference errors. A working mic must not be rebooted for a model fault.
    received_frame: bool,
    room: MicrophoneRoomStatus,
    inference: Arc<Mutex<(V, W)>>,
    wake_threshold: f32,
    quiet_context: bool,
    #[cfg(feature = "voice-lab")]
    lab_clock: Option<mpsc::Sender<LabClockFrame>>,
    #[cfg(feature = "voice-lab")]
    lab_settle_ms: u64,
    #[cfg(feature = "voice-lab")]
    lab_late_prefix: bool,
    #[cfg(feature = "voice-lab")]
    lab_guard_rejections: u8,
    #[cfg(feature = "voice-lab")]
    lab_rearm: Option<Arc<LabProbeRearm>>,
    #[cfg(feature = "voice-lab")]
    lab_screen: Option<Arc<LabProbeScreen>>,
    follow_up_window: Duration,
    arbiter: WakeArbiter,
}

impl<C, V, W> RoomPipeline<C, V, W>
where
    C: CaptureSource,
    V: VadEngine + 'static,
    W: WakeEngine + 'static,
{
    pub fn new(room: &RoomDefinition, source: C, vad: V, wake: W, wake_threshold: f32) -> Self {
        Self {
            source,
            processor: RoomProcessor {
                received_frame: false,
                room: MicrophoneRoomStatus {
                    room_id: room.room_id.clone(),
                    room_name: room.name.clone(),
                    usb_port: room.mic_usb_port.clone().unwrap_or_default(),
                    state: MicCaptureState::Waiting as i32,
                    wake: Some(Default::default()),
                    signal_faults: Some(Default::default()),
                    ..Default::default()
                },
                inference: Arc::new(Mutex::new((vad, wake))),
                wake_threshold,
                quiet_context: false,
                #[cfg(feature = "voice-lab")]
                lab_clock: None,
                #[cfg(feature = "voice-lab")]
                lab_settle_ms: 0,
                #[cfg(feature = "voice-lab")]
                lab_late_prefix: false,
                #[cfg(feature = "voice-lab")]
                lab_guard_rejections: 0,
                #[cfg(feature = "voice-lab")]
                lab_rearm: None,
                #[cfg(feature = "voice-lab")]
                lab_screen: None,
                follow_up_window: FOLLOW_UP_WINDOW,
                arbiter: WakeArbiter::default(),
            },
        }
    }

    /// Observe the primary lane of one synthetic room. Use a separate bounded
    /// channel per room. Missing frames invalidate the comparison.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn with_lab_clock(mut self, tx: mpsc::Sender<LabClockFrame>) -> Self {
        self.processor.lab_clock = Some(tx);
        self
    }

    /// LP5: opt into extra transcription context on a guest-free synthetic stream only.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn with_lab_late_prefix(mut self) -> Self {
        assert!(!self.processor.quiet_context);
        self.processor.lab_late_prefix = true;
        self
    }

    /// LP131. Add a verified quiet lead only to the completed winner.
    /// The daemon and the matching journey opt in explicitly.
    #[must_use]
    pub fn with_quiet_context(mut self) -> Self {
        #[cfg(feature = "voice-lab")]
        assert!(!self.processor.lab_late_prefix);
        self.processor.quiet_context = true;
        self
    }

    /// Select the end-of-speech experiment for this synthetic pipeline only.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn with_lab_settle_ms(mut self, ms: u64) -> Self {
        assert!(matches!(ms, 0 | 720 | 800 | 880));
        self.processor.lab_settle_ms = ms;
        self
    }

    /// Seed the guard once before the first frame of this synthetic wave.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn with_lab_guard_rejections(mut self, count: u8) -> Self {
        assert!(matches!(count, 0 | 3 | 9));
        self.processor.lab_guard_rejections = count;
        self
    }

    /// Opt into RA1 for a single synthetic stream. The harness authenticates
    /// the replay cache before constructing the room.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn with_lab_probe_rearm(mut self, report: Arc<LabProbeRearm>) -> Self {
        self.processor.lab_rearm = Some(report);
        self
    }

    /// Observe or veto an existing subordinate proposal in this synthetic stream.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn with_lab_probe_screen(mut self, screen: Arc<LabProbeScreen>) -> Self {
        self.processor.lab_screen = Some(screen);
        self
    }

    /// Configure the post-command follow-up listening window duration.
    #[must_use]
    pub fn with_follow_up_window(mut self, window: Duration) -> Self {
        self.processor.follow_up_window = window;
        self
    }

    /// Share a multi-room wake arbiter across all configured room pipelines.
    #[must_use]
    pub fn with_arbiter(mut self, arbiter: WakeArbiter) -> Self {
        self.processor.arbiter = arbiter;
        self
    }

    pub async fn run<A: AmpTransport, P: PlaybackOutput, S: ShadowStt + 'static>(
        mut self,
        service: Arc<AudioService<A, P>>,
        shadow: Arc<SharedShadow<S>>,
        shutdown: watch::Receiver<bool>,
    ) -> Result<(), CaptureError> {
        let (_room_open, room_closed) = watch::channel(false);
        let mut gate = CaptureGate {
            control: service.capture_controller(),
            status: service.capture_status_receiver(),
            shutdown,
            room_closed,
        };
        let mut retry = FIRST_RETRY;
        let mut attempt = 0_u32;
        let check_dead_isoch = self.source.supports_dead_isoch_watchdog();
        let mut reboot_limiter =
            RebootRateLimiter::new(MAX_WATCHDOG_REBOOTS_PER_HOUR, WATCHDOG_WINDOW);
        let mut consecutive_no_audio_failures = 0_u32;
        let mut output_guard = None;
        loop {
            if gate.epoch().is_none() {
                drop(output_guard.take());
                self.processor.room.state = MicCaptureState::Muted as i32;
                self.processor.room.last_rms = 0.0;
                update_microphone(&service, &self.processor.room);
                retry = FIRST_RETRY;
                attempt = 0;
                consecutive_no_audio_failures = 0;
            }
            let Some(epoch) = gate.wait_for_epoch().await else {
                return Ok(());
            };
            let shutdown = gate.shutdown.clone();
            let owner = match change_capture(&gate.control, move |control| {
                if *shutdown.borrow() || control.running_epoch() != Some(epoch) {
                    return Err(CaptureError::Sealed);
                }
                control.begin_capture()
            })
            .await
            {
                Err(CaptureError::Sealed) => continue,
                result => result?,
            };

            let started = Instant::now();
            self.processor.received_frame = false;
            let (mut producer, mut consumer) = capture_ring_with_frames(CAPTURE_RING_FRAMES);
            let (utterances, pending) = mpsc::channel(1);
            let capture_busy = Arc::new(AtomicBool::new(false));
            let (beam_tx, beam_rx) = watch::channel(None);
            self.processor.room.state = MicCaptureState::Waiting as i32;
            update_microphone(&service, &self.processor.room);

            let room_id = self.processor.room.room_id.clone();
            let (close_room, room_closed) = watch::channel(false);
            let room_gate = CaptureGate {
                room_closed,
                ..gate.clone()
            };

            let mut device = None;
            let mut started_ok = false;
            let start_result: Result<(), AudioError> = async {
                if gate.epoch() != Some(epoch) {
                    return Ok(());
                }
                let result = self.source.start().await;
                if attempt > 0 {
                    match &result {
                        Ok(()) => {
                            tracing::info!(%room_id, attempt, result = "ok", "XVF3800 capture reopen")
                        }
                        Err(error) => {
                            tracing::warn!(%room_id, attempt, result = "error", error = %error.cause(), "XVF3800 capture reopen")
                        }
                    }
                }
                result?;
                let (card, channels) = self.source.device();
                tracing::info!(%room_id, card, channels, "room capture opened");
                device = Some((card.to_owned(), channels));
                change_capture(&gate.control, move |control| {
                    control.acknowledge_started(owner)
                })
                .await
                .map_err(|error| unavailable("acknowledge capture start", error))?;
                started_ok = true;
                Ok(())
            }
            .await;

            // A new playback may now use the re-resolved, retuned device.
            drop(output_guard.take());
            let (capture_result, processing_result) = if start_result.is_ok()
                && started_ok
                && gate.epoch() == Some(epoch)
            {
                let dsp_probe = self.source.dsp_probe();
                let freeze_check = check_dead_isoch.then(|| FreezeCheck::new(dsp_probe.clone()));
                let output_monitor = check_dead_isoch
                    .then(|| service.output_monitor(&zone_id(&room_id), dsp_probe.clone()))
                    .flatten();
                let dsp_poller = poll_dsp(
                    dsp_probe,
                    service.ambient_demand(),
                    room_gate.clone(),
                    epoch,
                    Arc::clone(&capture_busy),
                    beam_tx,
                );
                let mut capture_gate = room_gate.clone();
                // The source may fill the ring before process_frames gets its first poll.
                let ambient_clock = AmbientClock::new(service.ambient_demand());
                consumer.compare_during(ambient_clock.generation);
                let registration = service.paired.as_ref().and_then(|hub| {
                    hub.register(
                        &mut producer,
                        &room_id,
                        epoch,
                        room_gate.room_closed.clone(),
                    )
                });
                let capture_run = async {
                    let result = tokio::select! {
                        biased;
                        _ = capture_gate.closed(epoch) => Ok(()),
                        result = self.source.run(producer, service.capture_counters()) => result,
                    };
                    // Do not drain buffered PCM once the device has failed or stopped.
                    close_room.send_replace(true);
                    result
                };
                // The two futures are polled by this same room task. A
                // successful delivery and a competing primary claim cannot
                // interleave within their synchronous sections.
                let delivered = SecondaryDelivery::default();
                let processing = async {
                    let result = process_frames(
                        &mut self.processor,
                        &service,
                        consumer,
                        ambient_clock,
                        registration.as_ref(),
                        utterances,
                        &delivered,
                        room_gate.clone(),
                        epoch,
                        Arc::clone(&capture_busy),
                        beam_rx,
                        freeze_check,
                        output_monitor,
                        &reboot_limiter,
                    )
                    .await;
                    close_room.send_replace(true);
                    result
                };
                let publish = publish_utterances(
                    &service,
                    &shadow,
                    pending,
                    &delivered,
                    room_gate.clone(),
                    epoch,
                    &room_id,
                );
                let ((), capture_res, processing_res, ()) =
                    tokio::join!(dsp_poller, capture_run, processing, publish);
                close_room.send_replace(true);
                if let Some(source) = &registration {
                    source.drain_peer().await;
                }
                (capture_res, processing_res)
            } else {
                drop((producer, consumer, utterances, pending));
                close_room.send_replace(true);
                (start_result, Ok(ProcessExit::Stopped))
            };

            // Even a failed start can have performed partial hardware I/O. Always stop before
            // retiring the capture owner or issuing a firmware reboot.
            let mut delay = FIRST_RETRY;
            while let Err(error) = self.source.stop().await {
                tracing::warn!(%room_id, error = %error.cause(), "capture stop failed; ownership retained");
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(MAX_RETRY);
            }
            if let Some((card, channels)) = device {
                tracing::info!(%room_id, %card, channels, "room capture closed");
            }
            let retired = change_capture(&gate.control, move |control| {
                control.acknowledge_stopped(owner)
            })
            .await;

            let mut session_had_error = false;
            if let Err(error) = &capture_result {
                session_had_error = true;
                tracing::warn!(%room_id, operation = "capture", error = %error.cause(), "room audio failed");
            }
            let frozen = match processing_result {
                Ok(ProcessExit::Frozen(signal)) => Some(signal),
                Ok(ProcessExit::Stopped) => None,
                Ok(ProcessExit::StalledOutput(guard)) => {
                    output_guard = Some(guard);
                    None
                }
                Err(error) => {
                    session_had_error = true;
                    tracing::warn!(%room_id, operation = "processing", error = %error.cause(), "room audio failed");
                    None
                }
            };
            retired?;

            if self.processor.received_frame || gate.epoch().is_none() {
                consecutive_no_audio_failures = 0;
            } else if frozen.is_none() && session_had_error {
                consecutive_no_audio_failures = consecutive_no_audio_failures.saturating_add(1);
            }

            if gate.epoch() == Some(epoch) {
                if output_guard.is_none() && check_dead_isoch && reboot_limiter.veto.ready() {
                    let no_audio_reboot =
                        consecutive_no_audio_failures >= REBOOT_AFTER_NO_AUDIO_FAILURES;
                    if frozen.is_some() || no_audio_reboot {
                        let slot = service.firmware_slot(&zone_id(&room_id));
                        if slot.is_err() {
                            tracing::info!(%room_id, "XVF3800 firmware reboot deferred during playback");
                        } else if reboot_limiter.try_acquire(Instant::now()) {
                            let reason = frozen
                                .map_or("consecutive_no_audio_failures", FrozenSignal::reason);
                            tracing::warn!(
                                %room_id,
                                reason,
                                consecutive_no_audio_failures,
                                "XVF3800 watchdog checking hardware reboot"
                            );
                            let reboot = self.source.reboot(gate.recovery_permit(epoch)).await;
                            drop(slot);
                            if reboot_limiter.settle(&reboot) {
                                consecutive_no_audio_failures = 0;
                            }
                            if let Err(error) = reboot {
                                tracing::warn!(
                                    %room_id,
                                    error = %error.cause(),
                                    "XVF3800 watchdog reboot failed"
                                );
                                if no_audio_reboot
                                    && gate.epoch() == Some(epoch)
                                    && reboot_limiter.available(Instant::now())
                                {
                                    output_guard = service.after_failed_reboot(&zone_id(&room_id));
                                }
                            } else if matches!(reboot, Ok(true)) {
                                service.record_watchdog_reboot();
                            } else {
                                tracing::info!(%room_id, "XVF3800 reboot withheld before hardware action");
                            }
                        } else if reboot_limiter.report_limit_once() {
                            tracing::warn!(
                                %room_id,
                                consecutive_no_audio_failures,
                                "XVF3800 watchdog reboot rate limit reached"
                            );
                        }
                    }
                }
                if output_guard.is_some() && gate.epoch() == Some(epoch) {
                    // No live PCM handle remains. Output repair shares the room's
                    // hardware budget and additionally permits just one attempt/hour.
                    if reboot_limiter.try_acquire(Instant::now()) {
                        let reset = self
                            .source
                            .reset_stalled_usb(gate.recovery_permit(epoch))
                            .await;
                        reboot_limiter.settle(&reset);
                        match reset {
                            Ok(true) => {
                                service.record_watchdog_reboot();
                                tracing::warn!(%room_id, "XVF3800 watchdog reset stalled USB device");
                            }
                            Ok(false) => {
                                tracing::info!(%room_id, "XVF3800 control fault or safe reset not confirmed; reset skipped")
                            }
                            Err(error) => {
                                tracing::warn!(%room_id, error = %error.cause(), "XVF3800 USB recovery failed")
                            }
                        }
                    } else if reboot_limiter.report_limit_once() {
                        tracing::warn!(%room_id, "XVF3800 USB recovery rate limit reached");
                    }
                }
                self.processor.room.state = MicCaptureState::Recovering as i32;
                self.processor.room.last_rms = 0.0;
                self.processor.room.recoveries = self.processor.room.recoveries.saturating_add(1);
                update_microphone(&service, &self.processor.room);
                if started.elapsed() >= STABLE_CAPTURE {
                    retry = FIRST_RETRY;
                    attempt = 0;
                }
                attempt = attempt.saturating_add(1);
                tracing::info!(%room_id, attempt, retry_ms = retry.as_millis() as u64, "room capture recovery scheduled");
                tokio::select! {
                    _ = gate.closed(epoch) => (),
                    _ = tokio::time::sleep(retry) => retry = (retry * 2).min(MAX_RETRY),
                }
            }
        }
    }
}

async fn poll_dsp(
    probe: Option<Arc<dyn DspProbe>>,
    mut ambient_demand: watch::Receiver<AmbientDemand>,
    mut gate: CaptureGate,
    epoch: u64,
    capture_busy: Arc<AtomicBool>,
    latest_azimuth: watch::Sender<Option<BeamReading>>,
) {
    let Some(probe) = probe else {
        return;
    };
    loop {
        let Some(generation) = ambient_demand.borrow_and_update().generation() else {
            latest_azimuth.send_replace(None);
            tokio::select! {
                biased;
                _ = gate.closed(epoch) => return,
                changed = ambient_demand.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
            }
            continue;
        };
        let reading = if capture_busy.load(Ordering::Acquire) {
            None
        } else {
            let started = Instant::now();
            let angle = tokio::select! {
                biased;
                _ = gate.closed(epoch) => return,
                azimuth = probe.read_azimuth() => azimuth,
            };
            angle.map(|radians| BeamReading {
                started,
                generation,
                radians,
            })
        };
        latest_azimuth.send_replace(reading);
        tokio::select! {
            biased;
            _ = gate.closed(epoch) => return,
            changed = ambient_demand.changed() => {
                if changed.is_err() {
                    return;
                }
            }
            () = tokio::time::sleep(DSP_PROBE_INTERVAL) => (),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameOrigin {
    index: u64,
    bound: AmbientStamp,
    channels: Option<channel_comparison::Frame>,
}

type PrerollFrame = ([f32; FRAME_SAMPLES], bool, Option<FrameOrigin>);

/// Disposition of this frame in the primary lane, before arbitration.
/// The optional private meter only observes it.
#[derive(Clone, Copy)]
pub(crate) enum PrimaryStep {
    Idle,
    Started,
    Capture(EndpointDecision),
}

/// A closed classification only, held until the next frame of this grant.
/// It has no effect on VAD, capture, wake arbitration or publication.
#[derive(Clone, Copy)]
pub(crate) enum AmbientStep {
    Excluded,
    Cooldown { voiced: bool },
    VadRejected,
    LevelRejected,
    Opened,
    Ongoing,
    TooShort { votes: usize },
    Published,
    Unsent,
}

/// Passive SP1 observation only. Invalid inputs break the quiet run.
fn quiet_level(occupied: bool, speech: f32, rms: f32) -> bool {
    !occupied && (0.0..0.20).contains(&speech) && (0.0..=0.004).contains(&rms)
}

fn continuous_prefix(history: &VecDeque<PrerollFrame>, start: usize) -> bool {
    consecutive(
        history
            .range(start..)
            .map(|(_, _, stamp)| stamp.map(|s| (s.index, s.bound))),
    )
}

fn consecutive(mut frames: impl Iterator<Item = Option<(u64, AmbientStamp)>>) -> bool {
    let Some(Some(first)) = frames.next() else {
        return false;
    };
    let mut last = first;
    frames.all(|origin| {
        let Some(next) = origin else { return false };
        let valid = last.0.checked_add(1) == Some(next.0)
            && next.1.accepts(last.1)
            && next.1.same_clock(first.1);
        last = next;
        valid
    })
}

#[cfg(test)]
fn wake_preroll_start(history: &VecDeque<PrerollFrame>, speaking: bool, floor: f32) -> usize {
    primary_preroll_start(history, speaking, floor, |_| false)
}

/// Keep a connected onset that crosses the usual 1.2 s boundary. Work
/// backwards from the current word, never from the oldest available frame.
/// Discard everything before the quiet gap, including previous speech.
fn primary_preroll_start(
    history: &VecDeque<PrerollFrame>,
    speaking: bool,
    floor: f32,
    confirmed_handoff: impl FnOnce(usize) -> bool,
) -> usize {
    let boundary = history.len().saturating_sub(WAKE_PREROLL_FRAMES);
    if speaking
        || history.len() < WAKE_HISTORY_FRAMES
        || !history
            .range(boundary..boundary + ONSET_GAP)
            .all(|(_, voiced, _)| *voiced)
    {
        return boundary;
    }

    // Preserve the original VAD-only rule even if background noise is
    // above the stricter limit for extending further. The prior VAD bit is
    // now in the longer history; it contributes no samples on this path.
    let old = boundary - WAKE_ONSET_FRAMES;
    let quiet = history
        .range(old..boundary)
        .take_while(|(_, v, _)| !v)
        .count();
    let fallback = if (quiet >= ONSET_GAP || (quiet == 1 && old > 0 && !history[old - 1].1))
        && quiet + ONSET_GAP <= WAKE_ONSET_FRAMES
        && history.range(old + quiet..boundary).all(|(_, v, _)| *v)
    {
        old
    } else {
        boundary
    };
    if history.len() < WAKE_LOOKBACK_FRAMES {
        return fallback;
    }

    let mut first = boundary;
    while first > 0 && history[first - 1].1 {
        first -= 1;
    }
    if boundary - first < ONSET_GAP {
        // VAD can lag the first consonant. Only bridge 160 ms of strong
        // sound immediately followed by at least 320 ms of actual speech.
        if !history
            .range(boundary..boundary + BRIDGE_SPEECH_FRAMES)
            .all(|(_, v, _)| *v)
            || !history
                .range(boundary - ONSET_GAP..boundary)
                .all(|(pcm, _, _)| frame_rms(pcm) >= (floor * 3.0).max(0.006))
        {
            return fallback;
        }
        first = boundary - ONSET_GAP;
    }
    let lead = history
        .range(..first)
        .rev()
        .take(MAX_QUIET_PREFIX)
        .take_while(|(pcm, v, _)| !v && frame_rms(pcm) < (floor * 1.8).max(0.002))
        .count();
    if lead >= ONSET_GAP && first - lead < fallback {
        let extra = first - lead;
        if continuous_prefix(history, extra) || confirmed_handoff(extra) {
            return extra;
        }
        // Never take away an existing live onset because review metadata
        // is missing. append_stamped still vetoes any unverifiable review.
        tracing::debug!("extra wake prefix dropped at a capture discontinuity");
    }
    fallback
}

/// Seed only the still-open, contiguous portion of a 240 ms voice window.
/// Different microphone triggers can straddle the same stressed syllable.
fn voice_lead(
    clock: &AmbientClock,
    history: &VecDeque<PrerollFrame>,
    start: usize,
    strong: [bool; 2],
    at: Option<FrameOrigin>,
    threshold: f32,
) -> [f32; 2] {
    let mut result = [0.; 2];
    for (offset, ((pcm, voiced, _), (slot, confirmed))) in history
        .range(start..)
        .rev()
        .zip(result.iter_mut().zip(strong).rev())
        .enumerate()
    {
        if !voiced
            || !confirmed
            || !clock
                .primary
                .through_trigger(history, history.len() - 1 - offset, clock.frame, at)
        {
            break;
        }
        let rms = frame_rms(pcm);
        if !(threshold > 0. && rms >= threshold) {
            break;
        }
        *slot = rms / threshold;
    }
    result
}

/// Strongest complete pre-trigger triple on the same uninterrupted run
/// as W0, limited to the ordinary prefix. No samples or clocks are retained.
/// Reuse the two normalized levels already proved by voice_lead.
fn earlier_voice(
    clock: &AmbientClock,
    history: &VecDeque<PrerollFrame>,
    at: Option<FrameOrigin>,
    threshold: f32,
    open: [f32; 2],
    strong_run: u8,
) -> f32 {
    let len = history.len();
    let n = usize::from(strong_run).min(WAKE_PREROLL_FRAMES).min(len);
    if n < 3
        || open.contains(&0.)
        || !clock
            .primary
            .through_trigger(history, len - n, clock.frame, at)
    {
        return 0.;
    }
    let [mut a, mut b] = open;
    let mut best = 0_f32;
    for (pcm, voiced, _) in history.range(len - n..len - 2).rev() {
        let rms = frame_rms(pcm);
        if !voiced || !(rms >= threshold && threshold > 0.) {
            break;
        }
        let level = rms / threshold;
        best = best.max(a.min(b).min(level));
        b = a;
        a = level;
    }
    best
}

// Keep the original stamp-only computation as a negative control. Neither
// channel analysis nor a secondary activation can use the primary clock.
#[cfg(test)]
fn late_voice_level(history: &VecDeque<PrerollFrame>, start: usize, quiet: bool) -> f32 {
    late_primary_level(history, start, quiet, || continuous_prefix(history, start))
}

fn late_primary_level(
    history: &VecDeque<PrerollFrame>,
    start: usize,
    quiet: bool,
    through_trigger: impl FnOnce() -> bool,
) -> f32 {
    if !quiet || start >= history.len().saturating_sub(WAKE_PREROLL_FRAMES) || !through_trigger() {
        return 0.;
    }
    recent_voice_level(history)
}

/// A late acoustic hit may land after the loudest part of the request.
/// Count sustained voiced energy from the ordinary 1.2 s only. Reject
/// isolated peaks and stop at the first pause of more than 160 ms.
fn recent_voice_level(history: &VecDeque<PrerollFrame>) -> f32 {
    let mut best = 0_f32;
    let mut previous = 0_f32;
    let mut gap = 0;
    for (pcm, voiced, _) in history.iter().rev().take(WAKE_PREROLL_FRAMES) {
        if !voiced {
            previous = 0.;
            gap += 1;
            if gap > 2 {
                break;
            }
            continue;
        }
        gap = 0;
        let rms = frame_rms(pcm);
        best = best.max(rms.min(previous));
        previous = rms;
    }
    best
}

/// Give the ordinary detector at least 240 ms of priority. Earlier hits
/// wait until 1.44 s from onset, bounded to 800 ms. A secondary view must
/// never become an ordinary command, a follow-up or a playback interruption.
#[derive(Default)]
struct SecondaryWake {
    pending: Option<(u8, f32)>,
    // A second verifier may start while the first is still running.
    // Exclude its input only on this path. Primaries await delivery.
    submitted_through: Option<u64>,
}

impl SecondaryWake {
    fn update(
        &mut self,
        available: bool,
        extra: Option<f32>,
        threshold: f32,
        history: &VecDeque<PrerollFrame>,
    ) -> Option<f32> {
        let Some(score) = extra.filter(|s| available && (0.0..=1.).contains(s)) else {
            self.pending = None;
            return None;
        };
        match self.pending.take() {
            Some((1, best)) => return Some(best.max(score)),
            Some((frames, best)) => self.pending = Some((frames - 1, best.max(score))),
            None if score >= threshold.max(0.55) => {
                let first = history.iter().position(|(_, v, stamp)| {
                    *v && self
                        .submitted_through
                        .is_none_or(|end| stamp.is_some_and(|s| s.index > end))
                })?;
                let elapsed = history.len() - first;
                let delay = 18_usize.saturating_sub(elapsed).clamp(3, 10);
                self.pending = Some((delay as u8, score));
            }
            None => (),
        }
        None
    }

    /// The full 24-frame history must still prove an independent onset.
    /// A previous verifier's trailing quiet may establish that gap, but
    /// no submitted speech counts again and no earlier PCM is copied.
    fn fresh_prefix_start(&self, history: &VecDeque<PrerollFrame>, floor: f32) -> Option<usize> {
        // Validate the entire history before consulting optional stamps.
        // A missing one must never look like the first unspent frame.
        if !independent_onset(history, floor) {
            return None;
        }
        let Some(end) = self.submitted_through else {
            return Some(0);
        };
        let spent = history
            .iter()
            .take_while(|(_, _, stamp)| stamp.is_some_and(|s| s.index <= end))
            .count();
        history
            .range(..spent)
            .all(|(_, voiced, _)| !voiced)
            .then_some(spent)
    }
}

/// Require a clean start, contiguous timestamps and sustained, recent VAD
/// speech on the original PCM. Never extract a command out of a long phrase.
fn independent_onset(history: &VecDeque<PrerollFrame>, floor: f32) -> bool {
    if history.len() != WAKE_LOOKBACK_FRAMES || !continuous_prefix(history, 0) {
        return false;
    }
    let Some(first) = history.iter().position(|(_, v, _)| *v) else {
        return false;
    };
    if first < 4
        || !history
            .range(..2)
            .all(|(pcm, _, _)| frame_rms(pcm) < (floor * 1.8).max(0.002))
        || !history.iter().rev().take(5).any(|(_, v, _)| *v)
        || history.iter().filter(|(_, v, _)| *v).count() < 4
    {
        return false;
    }
    let mut previous = false;
    let mut sustained = false;
    for (pcm, v, _) in history.range(first..) {
        let strong = *v && frame_rms(pcm) >= (floor * 3.).max(0.006);
        sustained |= strong && previous;
        previous = strong;
    }
    sustained
}

type InterruptedFrame = ([f32; FRAME_SAMPLES], Option<FrameOrigin>);

/// Only the clean, voiced lead-in to a local interruption may join the next
/// acoustic command. Never feed this buffer to ambient or non-wake segments.
#[derive(Default)]
struct InterruptedSpeech {
    stream: Option<Arc<()>>,
    stopped_at: Option<Instant>,
    audio_since_stop: Duration,
    frames: VecDeque<InterruptedFrame>,
    // A single pause can still make up part of a three-of-four stop.
    // Keep the interrupted run separate so it cannot authorize a wake.
    paused: VecDeque<InterruptedFrame>,
    consecutive: usize,
}

impl InterruptedSpeech {
    const MAX_FRAMES: usize = 8;
    const LIFETIME: Duration = Duration::from_millis(960);

    // While the speaker is active, a marginal wake can be residual output
    // plus noise. A voiced current frame or the clean onset immediately
    // before it is sufficient. Never borrow evidence from a previous stream.
    fn permits_wake(&self, current: Option<&Arc<()>>, score: f32, speech: f32) -> bool {
        current.is_none_or(|id| {
            score >= 0.85
                || (PREROLL_VAD_THRESHOLD..=1.0).contains(&speech)
                || (!self.frames.is_empty()
                    && self.stream.as_ref().is_some_and(|s| Arc::ptr_eq(s, id)))
        })
    }

    fn track(&mut self, current: Option<&Arc<()>>, stopped: bool, now: Instant) {
        if let Some(stream) = current {
            if !self
                .stream
                .as_ref()
                .is_some_and(|id| Arc::ptr_eq(stream, id))
            {
                self.clear();
                self.stream = Some(Arc::clone(stream));
            }
            if stopped {
                self.stopped_at = Some(now);
                self.audio_since_stop = Duration::ZERO;
            }
        } else if self
            .stopped_at
            .is_none_or(|t| now.saturating_duration_since(t) >= Self::LIFETIME)
        {
            self.clear();
        } else {
            // A backlog can arrive faster than real time. Bound only the
            // reusable prefix here. Keep the original stream guard intact.
            self.audio_since_stop += frame_duration(FRAME_SAMPLES);
        }
    }

    fn observe(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        origin: Option<FrameOrigin>,
        rms: f32,
        evidence: crate::barge_in::Evidence,
    ) {
        let clean = !evidence.echo
            && (PREROLL_VAD_THRESHOLD..=1.).contains(&evidence.speech)
            && rms >= evidence.floor * 1.2;
        if evidence.voiced(rms, frame_duration(FRAME_SAMPLES)) {
            self.consecutive = (self.consecutive + 1).min(3);
        } else {
            self.paused.clear();
            if !clean && !evidence.echo && self.stopped_at.is_none() && self.consecutive > 0 {
                // Move only the last one or two qualifying frames. Keep
                // timing, but never retain the gap audio or its metrics.
                std::mem::swap(&mut self.frames, &mut self.paused);
                let start = self.paused.len().saturating_sub(self.consecutive.min(2));
                self.paused.drain(..start);
                self.paused.push_back((
                    [0.; FRAME_SAMPLES],
                    origin.map(|stamp| FrameOrigin {
                        channels: None,
                        ..stamp
                    }),
                ));
            }
            self.consecutive = 0;
        }
        if clean {
            self.push(frame, origin);
        } else {
            self.frames.clear();
        }
        self.join_pause(self.consecutive);
    }

    fn on_wake(&mut self, stopped: bool, rms: f32, evidence: Evidence) {
        // Only a real stop on this stream can complete the three-of-four
        // proof. The wake itself is not voice. Its PCM is appended once by
        // the command path, so count the VAD evidence without buffering W0.
        if stopped && !self.paused.is_empty() && evidence.voiced(rms, frame_duration(FRAME_SAMPLES))
        {
            self.join_pause(self.consecutive + 1);
        }
        // An admitted wake seals this run. Only frames consumed by
        // prepend on this iteration can reach the new command.
        self.paused.clear();
        self.consecutive = 0;
    }

    fn join_pause(&mut self, voiced_after_gap: usize) {
        if self.stopped_at.is_some() && self.paused.len() + voiced_after_gap == 4 {
            self.paused.append(&mut self.frames);
            std::mem::swap(&mut self.frames, &mut self.paused);
        }
    }

    fn push(&mut self, frame: &[f32; FRAME_SAMPLES], origin: Option<FrameOrigin>) {
        if self.frames.len() == Self::MAX_FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back((*frame, origin));
    }

    fn clear(&mut self) {
        self.frames.clear();
        self.paused.clear();
        self.consecutive = 0;
        self.stopped_at = None;
        self.audio_since_stop = Duration::ZERO;
        self.stream = None;
    }

    fn recent_stop(&self) -> bool {
        self.stopped_at.is_some() && self.audio_since_stop < Self::LIFETIME
    }

    fn prepend(&mut self, recording: &mut Recording, ordinary: usize) -> usize {
        let count = if self.recent_stop() {
            self.frames
                .len()
                .min(WAKE_PREROLL_FRAMES.saturating_sub(ordinary))
        } else {
            0
        };
        for (samples, origin) in self.frames.range(self.frames.len() - count..) {
            recording.append_stamped(samples, *origin);
        }
        self.clear();
        count
    }
}

#[derive(Debug)]
struct Recording {
    id: uuid::Uuid,
    follow_up_of: Option<uuid::Uuid>,
    kind: UtteranceKind,
    samples: Vec<f32>,
    // Keep transcription context out of arbitration and earcon eligibility.
    onset_samples: usize,
    leading_speech_cut: bool,
    // A veto at publication only. Never change endpoint timing or move
    // a primary claim to another room based on a preceding secondary.
    disputed_tail_cut: bool,
    // An earlier, still pending secondary may own the omitted clause.
    // It can only retire the veto by publishing that exact endpoint.
    cut_owned_by: Option<u64>,
    ambiguous_source: bool,
    score: f32,
    quiet_proof: Option<crate::arbiter::QuietProof>,
    #[cfg(feature = "voice-lab")]
    lab_permit: Option<std::sync::Weak<()>>,
    #[cfg(feature = "voice-lab")]
    lab_screen: Option<Arc<LabProbeScreen>>,
    #[cfg(feature = "voice-lab")]
    lab_outstanding: Option<Arc<()>>,
    #[cfg(feature = "voice-lab")]
    lab_margin: Option<Box<late_prefix::Margin>>,
    quiet_lead: Option<Box<quiet_context::Lead>>,
    time: u64,
    sample_span: Option<(AmbientStamp, FrameOrigin)>,
    channels: Option<channel_comparison::Totals>,
    endpoint: Option<EndpointTelemetry>,
    uncontested_wake: bool,
    doa_azimuth_rad: f32,
    has_doa: bool,
    doa_stability: f32,
    speech_ratio: f32,
    continues_segment: bool,
}

impl Recording {
    fn new(kind: UtteranceKind, score: f32) -> Self {
        Self {
            id: uuid::Uuid::new_v4(),
            follow_up_of: None,
            kind,
            samples: Vec::new(),
            onset_samples: 0,
            leading_speech_cut: false,
            disputed_tail_cut: false,
            cut_owned_by: None,
            ambiguous_source: false,
            score,
            quiet_proof: None,
            #[cfg(feature = "voice-lab")]
            lab_permit: None,
            #[cfg(feature = "voice-lab")]
            lab_screen: None,
            #[cfg(feature = "voice-lab")]
            lab_outstanding: None,
            #[cfg(feature = "voice-lab")]
            lab_margin: None,
            quiet_lead: None,
            time: unix_ms(),
            sample_span: None,
            channels: Some(channel_comparison::Totals::default()),
            endpoint: None,
            uncontested_wake: false,
            doa_azimuth_rad: 0.0,
            has_doa: false,
            doa_stability: 0.0,
            speech_ratio: 0.0,
            continues_segment: false,
        }
    }

    // Track the whole capture, including the prefix excluded from RMS. A
    // missing stamp, even on a later trimmed tail, rules out review.
    fn append_stamped(&mut self, samples: &[f32], mut origin: Option<FrameOrigin>) {
        if let Some(lead) = self.quiet_lead.as_mut() {
            lead.account(origin, samples.len());
        }
        #[cfg(feature = "voice-lab")]
        if let Some(margin) = self.lab_margin.as_mut()
            && origin
                .and_then(|frame| margin.extend(frame, samples.len()))
                .is_none()
        {
            self.lab_margin = None;
        }
        // The stamp is a copy. Keep only timing in sample_span while
        // rolling history owns its original until it is consumed or purged.
        let frame = origin.as_mut().and_then(|stamp| stamp.channels.take());
        self.channels = self
            .channels
            .and_then(|total| total.append(frame?, samples.len()));
        self.sample_span = origin.and_then(|next| match self.sample_span {
            None if self.samples.is_empty() => Some((next.bound, next)),
            Some((first, last))
                if last.index.checked_add(1) == Some(next.index)
                    && next.bound.accepts(last.bound)
                    && next.bound.same_clock(first) =>
            {
                let mut first = first;
                first.source_bound_ms = first.source_bound_ms.min(next.bound.source_bound_ms);
                Some((first, next))
            }
            _ => None,
        });
        self.samples.extend_from_slice(samples);
    }

    fn audio_start_bound(&self, now: AmbientStamp) -> u64 {
        match self.sample_span {
            Some((first, last))
                if matches!(
                    self.kind,
                    UtteranceKind::Command
                        | UtteranceKind::RecoveredCommand
                        | UtteranceKind::MultiRateWake
                        | UtteranceKind::FollowUp
                        | UtteranceKind::Ambient
                ) && first.unix_ms <= self.time
                    && self.time <= now.unix_ms
                    && now.same_clock(last.bound)
                    && now.same_clock(first) =>
            {
                first.source_bound_ms
            }
            _ => 0,
        }
    }

    fn decision_rms(&self) -> f32 {
        frame_rms(&self.samples[self.onset_samples..])
    }

    fn clipped_prefix(&self) -> bool {
        self.leading_speech_cut || self.disputed_tail_cut
    }

    fn secondary_prefix(
        &mut self,
        mut guard: PrefixGuard,
        kept: usize,
        frame: u64,
        submitted: Option<u64>,
    ) {
        self.leading_speech_cut = guard.clipped_speech(kept);
        self.cut_owned_by = submitted.filter(|&through| {
            if !self.leading_speech_cut || through == 0 || through >= frame {
                return false;
            }
            let newer = usize::try_from(frame - through - 1).unwrap_or(usize::MAX);
            let disputed = guard.retire_secondary(newer);
            newer >= kept && !guard.clipped_speech(kept) && !disputed.clipped_tail(kept)
        });
    }

    fn confirm_secondary_prefix(&mut self, delivered: &SecondaryDelivery) {
        if self
            .cut_owned_by
            .is_some_and(|end| delivered.0.load(Ordering::Acquire) == end)
        {
            self.leading_speech_cut = false;
        }
    }

    fn into_utterance(
        self,
        room_id: &str,
        epoch: u64,
        text: String,
        latency_ms: u32,
        generation: Option<u64>,
    ) -> AudioUtterance {
        let start = self.audio_start_bound(AmbientStamp::now());
        let leading_speech_cut = self.clipped_prefix();
        AudioUtterance {
            channels: self
                .channels
                .filter(|totals| start != 0 && Some(totals.generation) == generation)
                .and_then(|totals| totals.report(self.samples.len())),
            audio_start_bound_unix_ms: start,
            utterance_id: self.id.to_string(),
            follow_up_of: match self.kind {
                UtteranceKind::Command | UtteranceKind::FollowUp => self
                    .follow_up_of
                    .map(|id| id.to_string())
                    .unwrap_or_default(),
                _ => String::new(),
            },
            room_id: room_id.to_owned(),
            kind: self.kind as i32,
            sample_rate: SAMPLE_RATE,
            rms: self.decision_rms(),
            pcm_f32le: self
                .samples
                .into_iter()
                .map(f32::to_le_bytes)
                .collect::<Vec<_>>()
                .into_flattened(),
            wake_score: self.score,
            parakeet_shadow_text: text,
            parakeet_latency_ms: latency_ms,
            captured_at_unix_ms: self.time,
            capture_epoch: epoch,
            doa_azimuth_rad: self.doa_azimuth_rad,
            has_doa: self.has_doa,
            doa_stability: self.doa_stability,
            speech_ratio: self.speech_ratio,
            continues_segment: self.continues_segment,
            uncontested_wake: self.uncontested_wake,
            leading_speech_cut,
            ambiguous_source: self.ambiguous_source,
        }
    }

    /// Count complete 20 ms windows from each end, ignoring any partial
    /// window at the opposite end. Use level_threshold before adaptation.
    /// These are signal diagnostics only. Quiet and speech are not opposites.
    fn command_levels(&self) -> Option<(u64, u64, u64)> {
        if !matches!(
            self.kind,
            UtteranceKind::Command | UtteranceKind::RecoveredCommand | UtteranceKind::MultiRateWake
        ) {
            return None;
        }
        const WINDOW: usize = SAMPLE_RATE as usize / 50;
        let level = self.endpoint?.level_threshold;
        if !level.is_finite() || level <= 0.0 || self.samples.len() < WINDOW {
            return None;
        }
        let (from_start, _) = self.samples.as_chunks::<WINDOW>();
        let (_, from_end) = self.samples.as_rchunks::<WINDOW>();
        let quiet = |frame: &&[f32; WINDOW]| frame_rms(*frame) < level;
        let head = from_start.iter().take_while(quiet).count();
        let tail = from_end.iter().rev().take_while(quiet).count();
        let near_limit = self.samples.iter().filter(|x| x.abs() >= 0.99).count();
        Some((head as u64 * 20, tail as u64 * 20, near_limit as u64))
    }

    fn log_endpoint(
        &self,
        room_id: &str,
        decision: EndpointDecision,
        parakeet_ms: u32,
        parakeet_ok: bool,
    ) {
        let stats = self.endpoint.unwrap_or_default();
        let levels = self.command_levels();
        tracing::info!(
            room_id, utterance_id = %self.id, kind = self.kind.as_str_name(),
            ?decision, duration_ms = frame_duration(self.samples.len()).as_millis() as u64,
            rms = self.decision_rms(),
            level_threshold = stats.level_threshold,
            effective_level_threshold = stats.effective_level_threshold,
            peak_voice_rms = stats.peak_voice_rms,
            peak_vad = stats.peak_vad,
            tail_rms = stats.last_rms,
            voice_ms = stats.voice_ms,
            vad_voice_ms = stats.vad_voice_ms,
            quiet_start_ms = levels.map(|x| x.0),
            quiet_end_ms = levels.map(|x| x.1),
            near_limit_samples = levels.map(|x| x.2),
            parakeet_ms, parakeet_ok,
            "utterance endpoint"
        );
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AmbientStamp {
    pub(crate) at: Instant,
    pub(crate) unix_ms: u64,
    // Lower bound for review consent, independent of wake and speech onset.
    pub(crate) source_bound_ms: u64,
}

impl AmbientStamp {
    pub(crate) fn now() -> Self {
        Self::sample(|| (Instant::now(), unix_ms(), Instant::now()))
    }

    // A scheduler preemption between the monotonic and wall readings must
    // not look like a clock adjustment. Never widen the actual skew limit.
    fn sample(mut read: impl FnMut() -> (Instant, u64, Instant)) -> Self {
        for _ in 0..3 {
            let (at, unix_ms, end) = read();
            if end
                .checked_duration_since(at)
                .is_some_and(|d| d < Duration::from_millis(1))
            {
                return Self {
                    at,
                    unix_ms,
                    source_bound_ms: unix_ms,
                };
            }
        }
        Self {
            at: Instant::now(),
            unix_ms: 0,
            source_bound_ms: 0,
        }
    }

    pub(crate) fn accepts(self, earlier: Self) -> bool {
        self.at.saturating_duration_since(earlier.at) <= FRAME_TIMEOUT && self.same_clock(earlier)
    }

    // The queue deadline applies per frame. A continuous clip can span longer.
    pub(crate) fn same_clock(self, earlier: Self) -> bool {
        let Some(elapsed) = self.at.checked_duration_since(earlier.at) else {
            return false;
        };
        self.unix_ms > 0
            && earlier.unix_ms > 0
            && self
                .unix_ms
                .checked_sub(earlier.unix_ms)
                .is_some_and(|delta| {
                    // Allow millisecond rounding between the two clocks.
                    delta.abs_diff(elapsed.as_millis() as u64) <= 2
                })
    }
}

/// A sample beyond a snapshot of the SPSC tail entered the ring after the
/// snapshot's timestamp. The frame index is local to this ring, even on reopen.
struct AmbientClock {
    span: u64,
    demand: watch::Receiver<AmbientDemand>,
    generation: Option<u64>,
    frame: u64,
    bounds: VecDeque<(u64, AmbientStamp)>,
    primary: primary_continuity::PrimaryContinuity,
}

impl AmbientClock {
    fn new(mut demand: watch::Receiver<AmbientDemand>) -> Self {
        let generation = demand.borrow_and_update().generation();
        let mut bounds = VecDeque::with_capacity(CAPTURE_RING_FRAMES + 2);
        bounds.push_back((0, AmbientStamp::now()));
        Self {
            span: 0,
            demand,
            generation,
            frame: 0,
            bounds,
            primary: primary_continuity::PrimaryContinuity::default(),
        }
    }

    // LP3 can outlive a listener count change only within the same active
    // generation. Two absent endpoints can hide a complete subscription.
    fn same_onset_generation(&self, next: Option<u64>) -> bool {
        next.is_some() && next == self.generation
    }

    // Inference can finish before the demand branch runs. Leave the watch
    // notification untouched for that branch, including all review cleanup.
    fn onset_demand_stable(&self) -> bool {
        match self.demand.has_changed() {
            Ok(false) => true,
            Ok(true) => self.same_onset_generation(self.demand.borrow().generation()),
            Err(_) => false,
        }
    }

    fn reset(&mut self, consumer: &CaptureConsumer, filled: usize) {
        self.primary = primary_continuity::PrimaryContinuity::default();
        self.restart(self.snapshot(AmbientStamp::now(), consumer, filled));
    }

    fn renew(&mut self, consumer: &CaptureConsumer, filled: usize) {
        let edge = self.snapshot(AmbientStamp::now(), consumer, filled);
        self.primary
            .remember(self.frame, edge.0, edge.1, &self.bounds);
        self.restart(edge);
    }

    fn restart(&mut self, edge: (u64, AmbientStamp)) {
        self.span = self.span.wrapping_add(1);
        self.bounds.clear();
        self.bounds.push_back(edge);
    }

    fn snapshot(
        &self,
        mut stamp: AmbientStamp,
        consumer: &CaptureConsumer,
        filled: usize,
    ) -> (u64, AmbientStamp) {
        // Read the source bound *before* the ring tail. If a read completed
        // concurrently, either the stamp includes it or the tail covers it.
        stamp.source_bound_ms = stamp.source_bound_ms.min(consumer.source_bound());
        let pending = filled + consumer.pending_samples();
        let through = self.frame + pending.div_ceil(FRAME_SAMPLES) as u64;
        (through, stamp)
    }

    fn probe(
        &self,
        source: Option<&crate::paired::Registration>,
        epoch: u64,
    ) -> Option<crate::traits::PrivateProbe> {
        let source = source?;
        let generation = self.generation?;
        let number = self.frame.checked_add(1)?;
        let (_, bound) = self
            .bounds
            .iter()
            .rev()
            .find(|(through, _)| number > *through)?;
        source.probe(
            crate::paired::Position {
                span: self.span,
                number,
                bound: *bound,
            },
            epoch,
            generation,
            &self.demand,
        )
    }

    fn finish_frame(
        &mut self,
        consumer: &CaptureConsumer,
        now: AmbientStamp,
    ) -> Option<AmbientStamp> {
        self.frame += 1;
        // A clock change invalidates review timing, not the captured PCM.
        // Actual source loss is handled at the ring read, before inference.
        if self
            .bounds
            .back()
            .is_some_and(|(_, last)| !now.accepts(*last))
        {
            self.bounds.clear();
            self.primary = primary_continuity::PrimaryContinuity::default();
        }
        self.primary.finish(self.frame, now);
        let start = self
            .bounds
            .iter()
            .rev()
            .find(|(through, _)| self.frame > *through)
            .map(|(_, stamp)| *stamp)
            .filter(|stamp| now.accepts(*stamp));
        // Take the clock reading before checking occupancy. A concurrent push
        // can only make the boundary more conservative.
        let edge = self.snapshot(now, consumer, 0);
        if self.bounds.len() == CAPTURE_RING_FRAMES + 2 {
            self.bounds.pop_front();
        }
        self.bounds.push_back(edge);
        start
    }
}

/// A delayed inference on the closing frame can already have more than
/// 500 ms of fresh PCM queued behind it. Only credit complete frames in
/// the same uninterrupted capture span. A change of subscriber or a
/// source gap leaves the original monotonic deadline in force.
struct AmbientCooldown {
    until: Instant,
    span: u64,
    closed: u64,
}

impl AmbientCooldown {
    fn elapsed(&self, now: Instant, span: u64, frame: u64) -> bool {
        now >= self.until
            || (self.span == span && frame.saturating_sub(self.closed) >= AMBIENT_COOLDOWN_FRAMES)
    }
}

/// Tracks an eligible suffix of the shared wake history without copying more audio.
#[derive(Default)]
struct AmbientHistory {
    prior: [Option<AmbientStamp>; AMBIENT_PREROLL_FRAMES],
    cap: Option<(Instant, u64)>,
}

impl AmbientHistory {
    fn prefix_for_frame(
        &mut self,
        stamp: Option<AmbientStamp>,
        now: AmbientStamp,
    ) -> Option<(usize, u64)> {
        let Some(stamp) = stamp else {
            *self = Self::default();
            return None;
        };
        let mut onset = stamp.unix_ms;
        let mut count = 0;
        for previous in self
            .prior
            .iter()
            .flatten()
            .take_while(|stamp| now.accepts(**stamp))
        {
            count += 1;
            // The wire timestamp denotes onset, excluding the prefix. Subtracting
            // the prefix at the receiver must cover every sample in this clip.
            let offset = frame_duration(count * FRAME_SAMPLES).as_millis() as u64;
            onset = onset.min(previous.unix_ms.saturating_add(offset));
        }
        self.prior.rotate_right(1);
        self.prior[0] = Some(stamp);
        Some((count, onset))
    }
}

struct NonWakeSegment {
    recording: Recording,
    channels_at_last_voice: Option<channel_comparison::Totals>,
    voiced: usize,
    total_frames: usize,
    quiet: usize,
    started: Instant,
    doa_sin_sum: f32,
    doa_cos_sum: f32,
    doa_samples: u32,
    last_doa_frame: usize,
    doa_gap: bool,
    continues_segment: bool,
}

impl NonWakeSegment {
    fn with_preroll<'a>(
        kind: UtteranceKind,
        started: Instant,
        preroll: impl IntoIterator<Item = &'a PrerollFrame>,
        continues_segment: bool,
    ) -> Self {
        let mut recording = Recording::new(kind, 0.0);
        for (frame, _, origin) in preroll {
            recording.append_stamped(frame, *origin);
        }
        Self {
            recording,
            channels_at_last_voice: None,
            voiced: 0,
            total_frames: 0,
            quiet: 0,
            started,
            doa_sin_sum: 0.0,
            doa_cos_sum: 0.0,
            doa_samples: 0,
            last_doa_frame: 0,
            doa_gap: false,
            continues_segment,
        }
    }

    fn observe(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        speaking: bool,
        auto_beam_rad: Option<f32>,
        origin: Option<FrameOrigin>,
    ) -> bool {
        self.recording.append_stamped(frame, origin);
        self.total_frames = self.total_frames.saturating_add(1);
        if speaking {
            self.voiced += 1;
            self.quiet = 0;
            self.channels_at_last_voice = self.recording.channels;
            if self.recording.kind == UtteranceKind::Ambient
                && let Some(angle) = auto_beam_rad
                && angle.is_finite()
            {
                // Cover both edges within one poll interval. Between
                // observations allow one missed poll (e.g. a brief pause).
                // Count audio time, even when queued frames drain in a burst.
                let periods = if self.doa_samples == 0 { 1 } else { 2 };
                let since = self.total_frames - self.last_doa_frame;
                self.doa_gap |= frame_duration(since * FRAME_SAMPLES)
                    > DSP_PROBE_INTERVAL * periods + frame_duration(FRAME_SAMPLES);
                self.doa_sin_sum += angle.sin();
                self.doa_cos_sum += angle.cos();
                self.doa_samples = self.doa_samples.saturating_add(1);
                self.last_doa_frame = self.total_frames;
            }
        } else {
            self.quiet += 1;
        }
        let cap = match self.recording.kind {
            UtteranceKind::FollowUp => FOLLOW_UP_MAX_FRAMES,
            _ => AMBIENT_MAX_FRAMES,
        };
        // A borrowed onset fits inside the trailing silence removed on
        // completion. It must not move the cap or split a long follow-up.
        const { assert!(FOLLOW_UP_PREROLL_FRAMES <= NON_WAKE_END_SILENCE_FRAMES) };
        self.quiet >= NON_WAKE_END_SILENCE_FRAMES
            || self.recording.samples.len() - self.recording.onset_samples >= cap * FRAME_SAMPLES
    }

    fn finish(mut self) -> Option<(Recording, bool)> {
        let capped = self.quiet < NON_WAKE_END_SILENCE_FRAMES;
        let minimum = match self.recording.kind {
            // Preserve the command rule that an incomplete, capped clip is not actionable.
            UtteranceKind::FollowUp if capped => return None,
            UtteranceKind::FollowUp => FOLLOW_UP_MIN_VOICE_FRAMES,
            _ => AMBIENT_MIN_VOICE_FRAMES,
        };
        let samples = &mut self.recording.samples;
        samples.truncate(samples.len() - self.quiet * FRAME_SAMPLES);
        // Exclude exactly the trimmed tail, never repair a gap in evidence.
        if self.recording.channels.is_some() {
            self.recording.channels = self.channels_at_last_voice;
        }
        if self.voiced < minimum {
            return None;
        }
        self.recording.speech_ratio =
            (self.voiced as f32 / self.total_frames.max(1) as f32).clamp(0.0, 1.0);
        self.recording.continues_segment = self.continues_segment;
        // One poll always has a circular concentration of 1.0. It says
        // nothing about stability. Neither a late pair nor matching polls
        // around a gap prove coverage. Ignore trimmed endpoint silence.
        let unobserved = self.total_frames - self.quiet - self.last_doa_frame;
        if self.doa_samples >= 2
            && !self.doa_gap
            && frame_duration(unobserved * FRAME_SAMPLES)
                <= DSP_PROBE_INTERVAL + frame_duration(FRAME_SAMPLES)
        {
            self.recording.doa_azimuth_rad = self.doa_sin_sum.atan2(self.doa_cos_sum);
            self.recording.doa_stability = (self.doa_sin_sum.hypot(self.doa_cos_sum)
                / self.doa_samples as f32)
                .clamp(0.0, 1.0);
            self.recording.has_doa = true;
        }
        Some((self.recording, capped))
    }
}

fn without_echo(frame: &[f32; FRAME_SAMPLES], echo: bool) -> &[f32; FRAME_SAMPLES] {
    const SILENCE: [f32; FRAME_SAMPLES] = [0.0; FRAME_SAMPLES];
    if echo { &SILENCE } else { frame }
}

fn infer_frame(
    engines: &mut (impl VadEngine, impl WakeEngine),
    frame: &[f32; FRAME_SAMPLES],
    echo: bool,
) -> Result<(f32, f32), AudioError> {
    // Both models are stateful. A matched speaker frame must not prime
    // a later trigger on unrelated noise. Keep their sample clocks intact.
    let frame = without_echo(frame, echo);
    Ok((
        engines.0.speech_probability(frame)?,
        engines.1.wake_score(frame)?,
    ))
}

async fn reset_room_models(
    inference: &Arc<Mutex<(impl VadEngine + 'static, impl WakeEngine + 'static)>>,
) -> Result<(), AudioError> {
    let reset = Arc::clone(inference);
    tokio::task::spawn_blocking(move || {
        let mut engines = reset
            .lock()
            .map_err(|error| unavailable("lock room models for reset", error))?;
        engines.0.reset();
        engines.1.reset();
        Ok::<_, AudioError>(())
    })
    .await
    .map_err(|error| unavailable("join room model reset", error))?
}

/// A provisional wake keeps its original PCM available to a priority
/// detector. Only a successful delivery spends that history. The frame
/// index belongs to this session; it does not depend on review timestamps.
/// finish_frame increments before assigning an index, leaving zero unused.
#[derive(Default)]
struct SecondaryDelivery(AtomicU64);

// Owned by the capture loop, not the verifier. Spending a receipt retires
// the PCM once but must not make a second, closely spaced claim eligible
// for extra context (including after a lost arbitration or a capture gap).
#[derive(Default)]
struct SecondaryHorizon(u64);

fn frames_between(through: u64, frame: u64) -> usize {
    usize::try_from(frame.saturating_sub(through).saturating_sub(1)).unwrap_or(usize::MAX)
}

impl SecondaryHorizon {
    fn independent(&mut self, through: u64, frame: u64) -> bool {
        self.0 = self.0.max(through);
        self.0 == 0 || PrefixGuard::past_secondary(frames_between(self.0, frame))
    }
}

impl SecondaryDelivery {
    // A pending receipt permits new level observations, never use of the
    // history by itself. The primary must also clear the entire horizon.
    // A receipt observed during a recording still cancels its extension.
    fn can_observe(&self, frame: u64, recording: bool) -> bool {
        let through = self.0.load(Ordering::Acquire);
        through == 0 || (!recording && through < frame)
    }

    fn consume_before(
        &self,
        frame: u64,
        preroll: &mut VecDeque<PrerollFrame>,
        guard: &mut PrefixGuard,
        horizon: &mut SecondaryHorizon,
    ) -> (PrefixGuard, bool) {
        let through = self.0.swap(0, Ordering::Acquire);
        let independent = horizon.independent(through, frame);
        if through == 0 {
            return (PrefixGuard::default(), independent);
        }
        // The verifier may finish many frames after the endpoint. Preserve
        // everything since then, even if a clock change removed its stamp.
        // History is contiguous and excludes the frame under inference.
        let newer = frames_between(through, frame);
        preroll.drain(..preroll.len().saturating_sub(newer));
        (guard.retire_secondary(newer), independent)
    }
}

#[allow(clippy::too_many_arguments)]
async fn process_frames<A: AmpTransport, P: PlaybackOutput>(
    processor: &mut RoomProcessor<impl VadEngine + 'static, impl WakeEngine + 'static>,
    service: &AudioService<A, P>,
    mut consumer: CaptureConsumer,
    mut ambient_clock: AmbientClock,
    registration: Option<&crate::paired::Registration>,
    utterances: mpsc::Sender<Recording>,
    delivered: &SecondaryDelivery,
    mut gate: CaptureGate,
    epoch: u64,
    capture_busy: Arc<AtomicBool>,
    mut latest_azimuth: watch::Receiver<Option<BeamReading>>,
    mut freeze_check: Option<FreezeCheck>,
    mut output_monitor: Option<crate::output_watchdog::OutputMonitor>,
    reboot_limiter: &RebootRateLimiter,
) -> Result<ProcessExit, AudioError> {
    let RoomProcessor {
        received_frame,
        room,
        inference,
        wake_threshold,
        quiet_context,
        #[cfg(feature = "voice-lab")]
        lab_clock,
        #[cfg(feature = "voice-lab")]
        lab_settle_ms,
        #[cfg(feature = "voice-lab")]
        lab_late_prefix,
        #[cfg(feature = "voice-lab")]
        lab_guard_rejections,
        #[cfg(feature = "voice-lab")]
        lab_rearm,
        #[cfg(feature = "voice-lab")]
        lab_screen,
        follow_up_window,
        arbiter,
    } = processor;
    let tails = service.command_tails.open(
        &room.room_id,
        epoch,
        gate.room_closed.clone(),
        gate.shutdown.clone(),
    );
    reset_room_models(inference).await?;

    #[cfg(feature = "voice-lab")]
    let prefix_progress = arbiter.prefix_progress(&room.room_id, epoch);
    let mut noise = NoiseFloorTracker::default();
    #[cfg(feature = "voice-lab")]
    let observe_room = arbiter.room_veto_enabled();
    let mut guard = AmbientGuard::default();
    let mut frame_stats = service.microphone_frames(&room.room_id);
    #[cfg(feature = "voice-lab")]
    seed_lab_guard(&mut guard, lab_guard_rejections);
    let mut secondary = SecondaryWake::default();
    #[cfg(feature = "voice-lab")]
    let passage = lab_screen
        .as_ref()
        .and_then(|screen| screen.begin(lab_rearm.is_some()));
    #[cfg(feature = "voice-lab")]
    let mut probe = lab_probe::Probe::new(lab_rearm.take());
    #[cfg(feature = "voice-lab")]
    if let Some(log) = &passage {
        probe.observe_stages(log.stages.clone());
    }
    let mut provisional: Option<(PostWakeEndpoint, Recording)> = None;
    let mut preroll: VecDeque<PrerollFrame> = VecDeque::with_capacity(WAKE_LOOKBACK_FRAMES);
    let mut voice_times = prefix_time::VoiceTimes::default();
    // Only the consecutive strict VAD suffix can seed the ordinary lead
    // or supply earlier evidence against an unambiguous room.
    let mut strong_run = 0_u8;
    let mut prefix_guard = PrefixGuard::default();
    let mut interrupted = InterruptedSpeech::default();
    let mut echo_tail = crate::echo::EchoTail::default();
    let mut near_wake_logged_at: Option<Instant> = None;
    let mut missing_arrivals = 0_u64;
    // A new capture epoch starts with an empty diagnostic window.
    let mut recent_scores = crate::wake_peak::RecentScores::new();
    let mut current: Option<(PostWakeEndpoint, Recording, WakeClaim)> = None;
    let mut watching_guarded: Option<(Instant, f32)> = None;
    let mut incomplete = incomplete::Boundary::default();
    let mut onset = onset_debt::Tracker::default();
    let mut evidence = quiet_context.then(quiet_context::History::default);
    let mut secondary_horizon = SecondaryHorizon::default();
    #[cfg(feature = "voice-lab")]
    let mut margin = lab_late_prefix.then(late_prefix::History::default);
    let mut standby: Option<(PendingWake, Recording)> = None;
    let mut non_wake = None::<NonWakeSegment>;
    let mut ambient_step = None::<AmbientStep>;
    let mut ambient_cooldown: Option<AmbientCooldown> = None;
    let mut ambient_history = AmbientHistory::default();
    let mut continuation: Option<(Instant, uuid::Uuid)> = None;
    let mut follow_tail = follow_up_prefix::Tail::default();
    let mut follow_prefix: Option<follow_up_prefix::Prefix> = None;
    let zone = zone_id(&room.room_id);
    // Reopening a disconnected source may reuse the capture epoch and
    // the speaker stream. Evidence from the prior device is not contiguous.
    if let Err(error) = service.reset_barge_in_after_loss(&zone, epoch) {
        tracing::warn!(room_id = %room.room_id, %error, "barge-in reset failed");
    }
    let mut frame = [0.0; FRAME_SAMPLES];
    let mut filled = 0;
    // A trickle of incomplete USB reads must not keep the room "alive" forever.
    let mut frame_deadline = None;
    let mut watchdog = SignalWatchdog::default();
    let mut compare = false;
    loop {
        let deadline =
            *frame_deadline.get_or_insert_with(|| tokio::time::Instant::now() + FRAME_TIMEOUT);
        let (count, same) = tokio::select! {
            biased;
            _ = gate.closed(epoch) => return Ok(ProcessExit::Stopped),
            Ok(()) = ambient_clock.demand.changed() => {
                #[cfg(feature = "voice-lab")]
                if let Some(history) = &mut margin {
                    *history = late_prefix::History::default();
                }
                let next = ambient_clock.demand.borrow_and_update().generation();
                if !ambient_clock.same_onset_generation(next) {
                    follow_tail.invalidate_review();
                    if let Some(prefix) = &mut follow_prefix {
                        prefix.invalidate_review();
                    }
                    onset.clear();
                }
                if next != ambient_clock.generation {
                    incomplete.exclude_through(ambient_clock.frame);
                    #[cfg(feature = "voice-lab")]
                    probe.veto();
                    // Keep the original mono command and pre-roll. Retire
                    // comparison data immediately, including a reserved turn.
                    consumer.compare_during(next);
                    for stamp in preroll.iter_mut().filter_map(|(_, _, s)| s.as_mut())
                        .chain(interrupted.frames.iter_mut().chain(interrupted.paused.iter_mut())
                            .filter_map(|(_, s)| s.as_mut()))
                    {
                        stamp.channels = None;
                    }
                    if let Some((_, clip, _)) = &mut current {
                        if let Some(lead) = &mut clip.quiet_lead {
                            lead.invalidate_review();
                        }
                        #[cfg(feature = "voice-lab")]
                        { clip.lab_margin = None; }
                        clip.channels = None;
                    }
                    if let Some((_, clip)) = &mut standby {
                        clip.channels = None;
                    }
                    if let Some((_, clip)) = &mut provisional {
                        clip.channels = None;
                    }
                    non_wake.take_if(|segment| segment.recording.kind == UtteranceKind::Ambient);
                    ambient_step = None;
                    if let Some(segment) = &mut non_wake {
                        segment.channels_at_last_voice = None;
                        segment.recording.channels = None;
                    }
                    ambient_history = AmbientHistory::default();
                    ambient_clock.generation = next;
                    ambient_clock.renew(&consumer, filled);
                }
                continue;
            }
            read = tokio::time::timeout_at(deadline, consumer.read_comparing(&mut frame[filled..], compare)) => {
                read.map_err(|error| unavailable("read capture frame", error))?
            }
            // A burst may finish before the pin read, then leave the consumer
            // waiting longer than its 250 ms validity. Never wait *on* GPIO:
            // new samples, timeouts, consent and shutdown all take priority.
            Some(signal) = FreezeCheck::completed(freeze_check.as_mut()), if filled == 0 => {
                if !capture_busy.load(Ordering::Acquire)
                    && current.is_none() && standby.is_none() && provisional.is_none()
                    && continuation.is_none_or(|(until, _)| Instant::now() >= until)
                    && !matches!(&non_wake, Some(s) if s.recording.kind == UtteranceKind::FollowUp)
                    && matches!(service.playback_frame(&zone), Ok(None))
                    && reboot_limiter.available(Instant::now())
                    && gate.epoch() == Some(epoch)
                    && consumer.between_live_frames()
                {
                    return Ok(ProcessExit::Frozen(signal));
                }
                continue;
            }
        };
        if count == 0 {
            return Ok(ProcessExit::Stopped);
        }
        compare = same;
        filled += count;
        if let Some(backlog) = consumer
            .discard_if_discontinuous()
            .map_err(|error| unavailable("discard discontinuous capture", error))?
        {
            // A lost syllable can invert a command. Drop the claim as a
            // transport failure, never as an endpoint rejection that would
            // release a competing room's reserve. Keep guard/cooldown state.
            tails.gap();
            #[cfg(feature = "voice-lab")]
            if let Some(progress) = &prefix_progress {
                progress.invalidate();
            }
            onset.clear();
            #[cfg(feature = "voice-lab")]
            probe.veto();
            let command = current.is_some() || provisional.is_some() || standby.is_some();
            let discarded_samples = filled + backlog;
            if command {
                service.drop_command(&room.room_id, WakeDrop::CaptureGap { discarded_samples });
            } else {
                tracing::warn!(room_id = %room.room_id, discarded_samples,
                    command, "capture samples lost; clearing partial speech");
            }
            current = None;
            provisional = None;
            standby = None;
            if watching_guarded.take().is_some() {
                arbiter.break_guarded_run(&room.room_id, epoch);
            }
            if let Some(history) = &mut evidence {
                *history = quiet_context::History::default();
            }
            secondary = SecondaryWake::default();
            follow_tail = follow_up_prefix::Tail::default();
            follow_prefix = None;
            continuation = None;
            non_wake = None;
            ambient_step = None;
            preroll.clear();
            strong_run = 0;
            voice_times = prefix_time::VoiceTimes::default();
            prefix_guard = PrefixGuard::default();
            interrupted.clear();
            if let Err(error) = service.reset_barge_in_after_loss(&zone, epoch) {
                tracing::warn!(room_id = %room.room_id, %error, "barge-in reset failed");
            }
            ambient_history = AmbientHistory::default();
            incomplete.exclude_through(ambient_clock.frame);
            ambient_clock.reset(&consumer, 0);
            watchdog = SignalWatchdog::default();
            if let Some(check) = &mut freeze_check {
                check.clear();
            }
            compare = false;
            filled = 0;
            // Preserve the original frame deadline even if the source
            // repeatedly reports loss instead of making useful progress.
            if tokio::time::Instant::now() >= deadline {
                return Err(AudioError::Unavailable);
            }
            reset_room_models(inference).await?;
            continue;
        }
        if filled < frame.len() {
            continue;
        }
        filled = 0;
        frame_deadline = None;
        // Retain the decision clock for all existing deadlines. If a source
        // gap broke alignment, the frame is at least here before inference.
        let queued_at = consumer.take_arrival();
        let arrived = queued_at.unwrap_or_else(|| {
            let available = Instant::now();
            missing_arrivals = missing_arrivals.saturating_add(1);
            if missing_arrivals.is_power_of_two() {
                tracing::warn!(room_id = %room.room_id, missing_arrivals,
                    "missing capture arrival, using read completion for duplicate check");
            }
            available
        });
        let channels = consumer.take_channels(ambient_clock.generation);

        let rms = frame_rms(&frame);
        if !rms.is_finite() {
            return Err(AudioError::Rejected);
        }
        room.state = MicCaptureState::Receiving as i32;
        room.last_rms = rms;
        room.frames_captured = room.frames_captured.saturating_add(1);
        room.last_frame_unix_ms = unix_ms();
        compare = true;
        let frozen = watchdog.capture(
            &frame,
            same,
            room.signal_faults.get_or_insert_default(),
            freeze_check.is_some(),
        );
        if let Err(error) = frame_stats.capture(
            room,
            // Publish the last completed inference with the next frame.
            // Capture health must not wait on the model.
            recent_scores.peak(Instant::now(), *wake_threshold),
        ) {
            tracing::warn!(room_id = %room.room_id, %error, "microphone diagnostics update failed");
        }

        // A complete frame of digital silence may be hardware mute. It
        // proves the transport is alive even if a later read fails.
        *received_frame = true;
        // A registry failure must continue to suppress ambient capture.
        let playback = service.playback_frame(&zone);
        let speaking = !matches!(playback, Ok(None));
        let playback = playback.ok().flatten();
        let follow_up_window_open =
            continuation.is_some_and(|(expires, _)| Instant::now() < expires);
        let follow_up_segment_active =
            matches!(&non_wake, Some(segment) if segment.recording.kind == UtteranceKind::FollowUp);
        capture_busy.store(
            speaking
                || current.is_some()
                || provisional.is_some()
                || standby.is_some()
                || follow_up_window_open
                || follow_up_segment_active,
            Ordering::Release,
        );
        if let Some(check) = &mut freeze_check {
            if watchdog.clipping_started() {
                service.record_clipping_run();
                tracing::warn!(room_id = %room.room_id, frames = RUN_FRAMES,
                    "XVF3800 sustained near-clipping detected");
            }
            if let Some(signal) = frozen {
                incomplete.exclude_through(ambient_clock.frame + 1);
                tails.gap();
                onset.clear();
                #[cfg(feature = "voice-lab")]
                probe.veto();
                let busy = capture_busy.load(Ordering::Acquire);
                if watchdog.freeze_started() {
                    service.record_frozen_signal(signal);
                    tracing::warn!(room_id = %room.room_id, reason = signal.reason(),
                        frames = RUN_FRAMES, busy, "XVF3800 frozen input detected");
                }
                if let Some(pending) = check.on_capture(
                    signal,
                    !busy && reboot_limiter.available(Instant::now()),
                    &mut consumer,
                    &frame,
                ) && gate.epoch() == Some(epoch)
                    && consumer.live_at(pending)
                {
                    return Ok(ProcessExit::Frozen(signal));
                }
            } else {
                check.clear();
            }
        }

        let beam = BeamReading::take(&mut latest_azimuth);
        // PC1 compares explicit-name opportunities. Do not include a
        // continuation window, even before its first voiced frame.
        let observation = if speaking
            || follow_up_window_open
            || follow_up_segment_active
            || *wake_threshold != 0.40
        {
            None
        } else {
            ambient_clock.probe(registration, epoch)
        };
        // Await an in-flight model call on seal before retiring the capture owner.
        let models = Arc::clone(inference);
        let mut inference_job = tokio::task::spawn_blocking(move || {
            let mut engines = models
                .lock()
                .map_err(|error| unavailable("lock room models for inference", error))?;
            let echo =
                echo_tail.matches(playback.as_ref().and_then(|p| p.reference.as_ref()), &frame);
            let (speech, score) = infer_frame(&mut engines, &frame, echo)?;
            let extra = engines.1.additional_score();
            #[cfg(feature = "voice-lab")]
            let extra = (extra, engines.1.lab_probe_score());
            let measured = observation.filter(|_| !echo).map(|permit| {
                let bit = if permit.active() {
                    engines.1.review_crossing(&permit)
                } else {
                    None
                };
                (permit, bit)
            });
            Ok::<_, AudioError>((speech, score, extra, playback, echo, echo_tail, measured))
        });
        let (speech, score, extra, playback, echo, tail, measured) = tokio::select! {
            biased;
            _ = gate.closed(epoch) => {
                consumer.compare_during(None);
                drop((current, standby, non_wake, provisional, follow_prefix));
                inference_job.await.map_err(|error| unavailable("join room inference worker", error))??;
                return Ok(ProcessExit::Stopped);
            }
            result = &mut inference_job => result,
        }
        .map_err(|error| unavailable("join room inference worker", error))??;
        echo_tail = tail;
        #[cfg(feature = "voice-lab")]
        let (extra, lab_score) = extra;
        // Discard matching output even on an already-open capture, preserving
        // elapsed time. Keep the raw buffer intact for in-place comparison
        // with the next read, but never pass an echo on to a segment.
        let speaking = speaking || echo;
        let frame = without_echo(&frame, echo);
        let (rms, speech) = if echo { (0.0, 0.0) } else { (rms, speech) };
        #[cfg(feature = "voice-lab")]
        if observe_room {
            arbiter.observe_room(
                &room.room_id,
                arrived,
                room.frames_captured,
                rms,
                if speaking { 0. } else { speech },
                noise.floor(),
            );
        }
        // Output in this room can mask speech even without a correlated
        // echo, including when barge-in has no playback reference.
        let rejected_parent = if let Some((expires, parent)) = continuation {
            (tails.frame_with_parent(speech, rms, speaking, Some(parent))
                && follow_up_window_open
                && !follow_up_segment_active
                && !speaking
                && current.is_none()
                && provisional.is_none()
                && standby.is_none()
                && non_wake.is_none()
                && Instant::now() < expires)
                .then_some((expires, parent))
        } else {
            tails.frame(speech, rms, speaking);
            None
        };
        // Only a follow-up opened on this frame may receive PCM.
        // A pause can preserve a short veto, never samples or stamps.
        let obscured = echo || frozen.is_some();
        // Voice can bridge a lost onset even when cooldown prevents a
        // strong frame from opening a segment. Admission is checked later.
        let audible_voice =
            !echo && (PREROLL_VAD_THRESHOLD..=1.).contains(&speech) && rms >= noise.floor() * 1.8;
        let incoming = (!speaking && audible_voice).then_some(speech);
        let adjacent_prefix =
            follow_up_prefix::Prefix::advance(&mut follow_prefix, obscured, incoming);
        let observed = AmbientStamp::now();
        let now = observed.at;
        let frame_time = FrameTime::captured(now, queued_at, arrived).in_epoch(epoch);
        frame_stats.observe(guard.observed_state(now), speech);
        let frame_stamp = ambient_clock.finish_frame(&consumer, observed);
        // Record one decision for the current frame, not a prediction from
        // the raw score. Read occupancy before cancelling any provisional
        // recording or polling a standby. No await until this observation.
        let occupied = speaking
            || current.is_some()
            || standby.is_some()
            || provisional.is_some()
            || follow_up_window_open
            || follow_up_segment_active;
        let active_low = watchdog.at_floor();
        let origin = frame_stamp.map(|bound| FrameOrigin {
            index: ambient_clock.frame,
            bound,
            channels: channels.and_then(|frame| frame.classify(speech, echo)),
        });
        let live_window = reset::LiveWindow::at(&preroll, frame, origin);
        // Report one route only between two measured observations. The
        // meter also verifies the grant, clock, generation and continuity.
        let previous_ambient = ambient_step.take();
        if measured.as_ref().is_some_and(|(_, bit)| bit.is_some()) {
            ambient_step = Some(AmbientStep::Excluded);
        }
        #[cfg(feature = "voice-lab")]
        let clock = lab_clock.as_ref().map(|tx| (tx, room.frames_captured));
        let observe_primary = move |step| {
            #[cfg(feature = "voice-lab")]
            if let Some((tx, sequence)) = clock {
                LabClockFrame {
                    epoch,
                    sequence,
                    queued_at,
                    observed_at: now,
                    rms,
                    vad: speech,
                    score,
                    speaking,
                    dispatch_at: None,
                }
                .observe(tx, step);
            }
            if let Some((permit, bit)) = measured {
                permit.after_ambient(previous_ambient).finish_observation(
                    frame_stamp,
                    score,
                    bit,
                    step,
                    quiet_level(occupied, speech, rms),
                    channels.zip(registration).map(|(frame, source)| {
                        (
                            frame.floor(active_low),
                            frame.with_private_activity(speech, echo),
                            source,
                            live_window,
                        )
                    }),
                );
            }
        };
        if speaking || follow_up_window_open || follow_up_segment_active {
            incomplete.exclude_through(ambient_clock.frame);
        }
        #[cfg(feature = "voice-lab")]
        if let Some(history) = margin.as_mut() {
            // Sample before cancellation, polling a standby or consuming a
            // secondary receipt. No substitution for a missing arrival.
            let clear = !speaking
                && !follow_up_window_open
                && !follow_up_segment_active
                && interrupted.stream.is_none()
                && interrupted.frames.is_empty()
                && provisional.is_none()
                && standby.is_none()
                && secondary.pending.is_none()
                && delivered.0.load(Ordering::Acquire) == 0
                && matches!(ambient_clock.demand.has_changed(), Ok(false))
                && !onset.active()
                && lab_score.is_none();
            if !history.observe(
                ambient_clock.span,
                queued_at.filter(|at| clear && *at <= now),
                origin,
                speech,
                rms,
            ) && let Some((_, recording, _)) = &mut current
            {
                recording.lab_margin = None;
            }
        }
        if let Some(history) = &mut evidence {
            // A pending secondary score owns no samples or claim. A
            // primary crossing cancels that timer below, before prepare.
            // Only a provisional recording, a submission or an actual
            // delivery can compete for this audio. Keep all three fences.
            let clear = !speaking
                && playback.as_ref().is_none_or(|p| p.reference.is_none())
                && !follow_up_window_open
                && !follow_up_segment_active
                && interrupted.stream.is_none()
                && interrupted.frames.is_empty()
                && provisional.is_none()
                && standby.is_none()
                && delivered.can_observe(ambient_clock.frame, current.is_some())
                && !onset.active();
            if !history.observe(
                ambient_clock.frame,
                // A blocked inference can age an entire batch after W0.
                // Its arrival is independent of any review subscription.
                queued_at.filter(|at| {
                    clear
                        && now
                            .checked_duration_since(*at)
                            .is_some_and(|age| age <= FRAME_TIMEOUT)
                }),
                speech,
                rms,
            ) && let Some((_, recording, _)) = &mut current
            {
                recording.quiet_lead = None;
            }
        }
        // Passive LP3 evidence only. Sample exclusions before a new primary
        // can retire a provisional recording or consume a delivery receipt.
        let onset_level = if onset.active() || score >= *wake_threshold {
            let clean = !speaking
                && !follow_up_window_open
                && !follow_up_segment_active
                && interrupted.stream.is_none()
                && provisional.is_none()
                && standby.is_none()
                && secondary.pending.is_none()
                && delivered.0.load(Ordering::Acquire) == 0
                && ambient_clock.onset_demand_stable();
            onset.frame(origin.filter(|_| clean).map(|o| o.index), speech, rms)
        } else {
            onset_debt::Level::Other
        };
        let monitored = playback.as_ref().filter(|p| p.reference.is_some());
        // Count frames before capture, not phrases. Retain short-circuit
        // order: a playback veto must not update the ambient guard clock.
        if current.is_none() && !echo {
            recent_scores.observe(now, score);
        }
        // Never replace the primary score. A live primary, a lost
        // sample, playback or an open continuation cancels a provisional
        // capture immediately. Keep the rolling prefix for the primary.
        // One ordered decision drives both admission and the reason for
        // cancelling an earlier provisional. All inputs belong to this frame.
        let veto = if current.is_some() {
            Some(ProvisionalVeto::Primary)
        } else if standby.is_some() {
            Some(ProvisionalVeto::Reserve)
        } else if speaking || monitored.is_some() {
            Some(if playback.is_some() {
                ProvisionalVeto::Playback
            } else if echo {
                ProvisionalVeto::Echo
            } else {
                ProvisionalVeto::PlaybackState
            })
        } else if !extra.is_some_and(|s| (0.0..=1.0).contains(&s)) {
            Some(if extra.is_none() {
                ProvisionalVeto::SecondaryScore
            } else {
                ProvisionalVeto::InvalidSecondaryScore
            })
        } else if interrupted.stream.is_some() {
            Some(ProvisionalVeto::Interruption)
        } else if origin.is_none() {
            Some(ProvisionalVeto::MissingStamp)
        } else if follow_up_window_open || follow_up_segment_active {
            Some(ProvisionalVeto::FollowUp)
        } else if !(0.0..*wake_threshold).contains(&score) {
            Some(if (0.0..=1.0).contains(&score) {
                ProvisionalVeto::PrimaryScore
            } else {
                ProvisionalVeto::InvalidPrimaryScore
            })
        } else {
            None
        };
        let available = veto.is_none();
        #[cfg(feature = "voice-lab")]
        if let Some(mut recording) = probe.step(lab_probe::Frame {
            available: available
                && provisional.is_none()
                && *wake_threshold == 0.40
                && *lab_settle_ms == 0,
            room_id: &room.room_id,
            bank: extra,
            primary: score,
            bank_pending: secondary.pending.is_some(),
            score: lab_score,
            samples: frame,
            speech,
            rms,
            floor: noise.floor(),
            history: &preroll,
            prefix: prefix_guard,
            origin,
            observed,
            time: frame_time.with_preroll(voice_times.retained(preroll.len())),
            arbiter,
            guard: &guard,
            tails: &tails,
        }) {
            recording.lab_screen.clone_from(lab_screen);
            if let Some(log) = &passage {
                log.identify(recording.id);
            }
            onset.clear();
            service.record_wake(&room.room_id, WakeEvent::Detected);
            service.record_wake(&room.room_id, WakeEvent::Selected);
            if enqueue_optional(service, &utterances, recording, &room.room_id) {
                probe.enqueued(ambient_clock.frame);
            } else if let Some(log) = &passage {
                log.finish("queue_rejected");
            }
        }
        if let Some(cause) = provisional.as_ref().and_then(|(_, rec)| {
            veto.or_else(|| match &rec.quiet_proof {
                Some(proof) if proof.current() => None,
                Some(_) => Some(ProvisionalVeto::InvalidProof),
                None => Some(ProvisionalVeto::MissingProof),
            })
        }) {
            provisional = None;
            capture_busy.store(
                speaking || follow_up_window_open || follow_up_segment_active,
                Ordering::Release,
            );
            service.drop_command(&room.room_id, WakeDrop::Provisional(cause));
        }
        let alternate = secondary
            .update(
                available && provisional.is_none(),
                extra,
                *wake_threshold,
                &preroll,
            )
            .and_then(|score| {
                let start = secondary.fresh_prefix_start(&preroll, noise.floor())?;
                // Include the trigger and any ALSA or queue backlog, even
                // when inference consumed the last frames in a burst.
                let nominal = frame_duration((preroll.len() + 1) * FRAME_SAMPLES);
                let earliest = preroll
                    .iter()
                    .filter_map(|(_, _, f)| f.map(|v| v.bound.source_bound_ms))
                    .min()?;
                let buffered = Duration::from_millis(observed.unix_ms.checked_sub(earliest)?);
                arbiter
                    .quiet_proof_for(Some(&room.room_id), now, nominal.max(buffered))
                    .map(|proof| (score, proof, start))
            });
        let candidate = current.is_none() && !echo && score >= *wake_threshold;
        let mut guarded_noted_now = false;
        let wake = if !candidate {
            false
        } else if !interrupted.permits_wake(monitored.map(|view| &view.identity), score, speech) {
            service.record_wake(&room.room_id, WakeEvent::PlaybackBlockedFrame);
            false
        } else if !guard.allow_wake(now, score) {
            if (0.0..=1.0).contains(&score) {
                frame_stats.guard_blocked();
                if !speaking && interrupted.frames.is_empty() {
                    let threshold = PostWakeEndpoint::new(noise.floor()).level_threshold();
                    let lead_start = preroll.len().saturating_sub(WAKE_PREROLL_FRAMES);
                    let lead = voice_lead(
                        &ambient_clock,
                        &preroll,
                        lead_start,
                        [strong_run >= 2, strong_run >= 1],
                        origin,
                        threshold,
                    );
                    let earlier = if (0.5..=1.).contains(&speech) && rms >= threshold {
                        earlier_voice(
                            &ambient_clock,
                            &preroll,
                            origin,
                            threshold,
                            lead,
                            strong_run,
                        )
                    } else {
                        0.
                    };
                    let prefix_at = voice_times.retained(preroll.len() - lead_start);
                    arbiter.note_guarded_wake(
                        &room.room_id,
                        frame_time.with_preroll(prefix_at),
                        rms,
                        speech,
                        threshold,
                        lead,
                        earlier,
                    );
                    watching_guarded = Some((now + crate::endpoint::MAX_CAPTURE, threshold));
                    guarded_noted_now = true;
                }
            }
            false
        } else {
            true
        };
        if speaking || wake || provisional.is_some() {
            if watching_guarded.take().is_some() {
                arbiter.break_guarded_run(&room.room_id, epoch);
            }
        } else if !guarded_noted_now
            && current.is_none()
            && let Some((until, threshold)) = watching_guarded
            && (now > until
                || !arbiter.observe_guarded_frame(
                    &room.room_id,
                    frame_time,
                    rms,
                    speech,
                    threshold,
                ))
        {
            if now > until {
                arbiter.break_guarded_run(&room.room_id, epoch);
            }
            watching_guarded = None;
        }
        // A peer can exclude this frame only once it can no longer
        // register a new primary. No use of the read-time fallback.
        #[cfg(feature = "voice-lab")]
        let resolved = || {
            if let Some(progress) = &prefix_progress {
                progress.resolved(queued_at, (PREROLL_VAD_THRESHOLD..=1.).contains(&speech));
            }
        };
        #[cfg(feature = "voice-lab")]
        if !wake {
            resolved();
        }
        let mut stopped = false;
        if let Some(view) = monitored {
            let evidence = Evidence {
                wake,
                speech,
                floor: noise.floor(),
                echo,
            };
            match service.observe_playback(&room.room_id, epoch, frame, Some((view, evidence))) {
                Ok(count) => stopped = count != 0,
                Err(error) => {
                    tracing::warn!(room_id = %room.room_id, %error, "barge-in observation failed")
                }
            }
            interrupted.track(Some(&view.identity), stopped, now);
            if current.is_none() {
                if wake {
                    interrupted.on_wake(stopped, rms, evidence);
                } else {
                    interrupted.observe(frame, origin, rms, evidence);
                }
            }
        } else {
            interrupted.track(None, false, now);
        }
        if current.is_some() {
            interrupted.clear();
        } else if speaking
            && !wake
            && follow_up_window_open
            && let Some((_, parent)) = continuation
            && (stopped || audible_voice)
        {
            // Even a single non-echo syllable just before drain or
            // cancellation can change the meaning of the next segment.
            follow_up_prefix::Prefix::masked(&mut follow_prefix, parent, stopped);
        }
        let quiet = !capture_busy.load(Ordering::Acquire)
            && non_wake.is_none()
            && speech < PREROLL_VAD_THRESHOLD
            && score < *wake_threshold;
        if reboot_limiter.available(now)
            && let Some(guard) = output_monitor
                .as_mut()
                .and_then(|monitor| monitor.observe(quiet, tokio::time::Instant::now()))
        {
            tracing::warn!(room_id = %room.room_id, "XVF3800 playback and control both failed; retiring capture");
            return Ok(ProcessExit::StalledOutput(guard));
        }
        // The reserve never pauses the capture loop, starts follow-up, or
        // substitutes another room's samples. Drop it on any new activation,
        // playback, closed epoch or backlog rather than play a stale request.
        if let Some((hold, mut clip)) = standby.take() {
            let obsolete = speaking
                || score >= *wake_threshold
                || gate.epoch() != Some(epoch)
                || utterances.capacity() == 0;
            match hold.poll(now, obsolete) {
                None => standby = Some((hold, clip)),
                Some(ArbitrationOutcome::Won) => {
                    clip.kind = UtteranceKind::RecoveredCommand;
                    clip.ambiguous_source = true;
                    service.record_wake(&room.room_id, WakeEvent::Selected);
                    service.record_wake(&room.room_id, WakeEvent::Recovered);
                    guard.record(now, CaptureOutcome::Accepted);
                    tracing::info!(room_id = %room.room_id, "complete wake recovered after peer rejected its endpoint");
                    enqueue_optional(service, &utterances, clip, &room.room_id);
                }
                Some(ArbitrationOutcome::Yielded { winner_room }) => {
                    service.record_wake(&room.room_id, WakeEvent::Yielded);
                    tracing::info!(room_id = %room.room_id, winner_room, "utterance yielded to another room");
                }
                Some(ArbitrationOutcome::Expired) => {
                    service.drop_command(&room.room_id, WakeDrop::StandbyExpired)
                }
            }
        }
        if let Some((mut endpoint, mut recording, mut claim)) = current.take() {
            let remaining = endpoint.remaining().as_millis() as usize * SAMPLE_RATE as usize / 1000;
            let used = remaining.min(frame.len());
            let cap = incomplete::Tail::capture(&recording, used, origin.as_ref(), &ambient_clock);
            recording.append_stamped(&frame[..used], origin);
            claim.observe_frame_at(rms, speech, endpoint.level_threshold(), Some(frame_time));
            // A second peak can keep a just-started word intact. It cannot
            // change the original claim, score, parent, timing or prefix.
            let decision = endpoint.observe_primary(
                rms,
                Some(speech),
                frame_duration(used),
                !speaking && !recording.leading_speech_cut && recording.follow_up_of.is_none(),
                || {
                    score >= wake_threshold.max(crate::ambient_guard::COOLDOWN_OVERRIDE)
                        && guard.permits_secondary(now, score)
                },
            );
            observe_primary(PrimaryStep::Capture(decision));
            if speaking || obscured {
                follow_tail.masked(audible_voice, stopped, obscured);
            } else {
                follow_tail.observe(
                    rms,
                    speech,
                    noise.floor(),
                    endpoint.effective_level_threshold(),
                    origin,
                );
                if used != FRAME_SAMPLES {
                    follow_tail.break_run();
                }
            }
            let closed =
                (decision != EndpointDecision::Listening).then(|| std::mem::take(&mut follow_tail));
            let cut = onset.captured(onset_level, decision, &endpoint);
            if decision == EndpointDecision::Listening {
                current = Some((endpoint, recording, claim));
            } else if decision.dispatches() {
                recording.endpoint = Some(endpoint.telemetry());
                let final_rms = recording.decision_rms();
                claim.settle_delivery(frame_time).await;
                let (decision, reserve, source, rival_cut) =
                    claim.finish_recording(final_rms, frame_time.with_prefix_cut(cut), !speaking);
                if let Some(hold) = reserve {
                    // Observe from the original endpoint, not from the later rescue.
                    tails.begin(recording.id);
                    recording.quiet_lead = None;
                    #[cfg(feature = "voice-lab")]
                    {
                        recording.lab_margin = None;
                    }
                    standby = Some((hold, recording));
                    continue;
                }
                match decision {
                    ArbitrationOutcome::Expired => {
                        service.drop_command(
                            &room.room_id,
                            WakeDrop::ArbitrationExpired {
                                age_ms: unix_ms().saturating_sub(recording.time),
                            },
                        );
                        guard.record(now, CaptureOutcome::Rejected);
                    }
                    ArbitrationOutcome::Won => {
                        tails.begin(recording.id);
                        recording.uncontested_wake = !speaking && source.alone;
                        recording.ambiguous_source = source.ambiguous;
                        // A discarded microphone can still have witnessed a
                        // missing clause. Its veto cannot be cleared by a
                        // local continuation or by matching transcriptions.
                        recording.leading_speech_cut |= rival_cut;
                        service.record_wake(&room.room_id, WakeEvent::Selected);
                        guard.record(now, CaptureOutcome::Accepted);
                        onset_debt::mark(&mut recording, cut);
                        // Arbitration, LP3 and the endpoint used the original
                        // 15 frames. Both readers now see the same single clip.
                        if let Some(lead) = recording.quiet_lead.take() {
                            lead.commit(&mut recording);
                        }
                        // Brain vetoes a cropped prefix even with two matching
                        // transcripts. It cannot be a parent. Check the final
                        // cut (including a lost onset or a disputed tail)
                        // before arming a room-local listening window.
                        continuation = (!source.ambiguous && !recording.clipped_prefix())
                            .then_some((now + *follow_up_window, recording.id));
                        if continuation.is_some() {
                            follow_prefix = closed.and_then(|tail| tail.finish(&recording));
                        }
                        tokio::select! {
                            biased;
                            _ = gate.closed(epoch) => return Ok(ProcessExit::Stopped),
                            result = utterances.send(recording) => result.map_err(|error| unavailable("enqueue utterance", error))?,
                        }
                    }
                    ArbitrationOutcome::Yielded { winner_room } => {
                        service.record_wake(&room.room_id, WakeEvent::Yielded);
                        capture_busy.store(
                            speaking || continuation.is_some_and(|(expires, _)| now < expires),
                            Ordering::Release,
                        );
                        tracing::info!(
                            room_id = %room.room_id,
                            utterance_id = %recording.id,
                            winner_room,
                            rms = final_rms,
                            peak_voice_rms = endpoint.telemetry().peak_voice_rms,
                            "utterance yielded to another room"
                        );
                    }
                }
            } else {
                if decision == EndpointDecision::NoSpeech && endpoint.telemetry().peak_vad < 0.2 {
                    claim.reject_silence_at(Some(frame_time));
                } else {
                    claim.reject_endpoint();
                }
                recording.endpoint = Some(endpoint.telemetry());
                service.record_wake(
                    &room.room_id,
                    if decision == EndpointDecision::NoSpeech {
                        WakeEvent::NoSpeech
                    } else {
                        WakeEvent::Incomplete
                    },
                );
                recording.log_endpoint(&room.room_id, decision, 0, false);
                guard.record(now, CaptureOutcome::Rejected);
                capture_busy.store(
                    speaking || continuation.is_some_and(|(expires, _)| now < expires),
                    Ordering::Release,
                );
                // After releasing the rejected claim. Never enqueue an
                // utterance, change its outcome or run the verifier here.
                if decision == EndpointDecision::IncompleteAtMax
                    && let Some(source) = registration
                    && !gate.stopping()
                    && let Some(audience) = crate::paired::Audience::observe(
                        epoch,
                        &gate.status,
                        ambient_clock.generation,
                        &ambient_clock.demand,
                    )
                    && let Some(clip) = incomplete.rejected(
                        &recording,
                        &endpoint,
                        decision,
                        ambient_clock.frame,
                        epoch,
                        AmbientStamp::now(),
                    )
                {
                    let mut clip = clip.with_cap(cap, &ambient_clock);
                    clip.audience = Some(audience);
                    let _ = source.review_incomplete(clip);
                }
            }
            continue;
        }

        observe_primary(if wake {
            PrimaryStep::Started
        } else {
            PrimaryStep::Idle
        });
        if provisional.is_none() && monitored.is_none() && !echo && speech < 0.2 {
            noise.observe(rms);
        }
        if wake {
            // Only crop when taking the primary. Until then, retain the
            // original quiet evidence for another independent onset.
            // This runs after the last await before the primary claim.
            // Re-check against the receipt actually consumed. A verifier
            // can finish between the level observation and this claim.
            let (disputed, independent_history) = delivered.consume_before(
                ambient_clock.frame,
                &mut preroll,
                &mut prefix_guard,
                &mut secondary_horizon,
            );
            service.record_wake(&room.room_id, WakeEvent::Detected);
            let (floor, source_scale) = noise.floor_and_source_scale();
            // Endpoint evidence always comes from the original 15-frame window.
            let boundary = preroll.len().saturating_sub(WAKE_PREROLL_FRAMES);
            let start = primary_preroll_start(&preroll, speaking, floor, |from| {
                ambient_clock
                    .primary
                    .confirms(&preroll, from, ambient_clock.frame)
            });
            // Only a proved late trigger, already past the loud syllable,
            // may bring earlier energy to a normal multi-room election.
            // This can rank the PCM. It does not seed any of the three
            // strong voice frames required to localize a contested source.
            let voiced_level = late_primary_level(
                &preroll,
                start,
                !speaking
                    && interrupted.frames.is_empty()
                    && rms < (floor * 1.8).max(0.006)
                    && speech < PREROLL_VAD_THRESHOLD,
                || {
                    ambient_clock.primary.through_trigger(
                        &preroll,
                        start,
                        ambient_clock.frame,
                        origin,
                    )
                },
            );
            let preroll_voiced_frames = preroll
                .range(boundary..)
                .filter(|(_, voiced, _)| *voiced)
                .count();
            let endpoint = PostWakeEndpoint::with_preroll_speech(
                floor,
                preroll_voiced_frames >= PREROLL_MIN_VOICED_FRAMES,
            )
            .with_late_onset_allowed(
                !speaking
                    && interrupted.frames.is_empty()
                    && preroll_voiced_frames == 0
                    && (0.0..0.2).contains(&speech),
            );
            #[cfg(feature = "voice-lab")]
            let endpoint = endpoint.with_lab_settle_ms(*lab_settle_ms);
            let mut recording = Recording::new(UtteranceKind::Command, score);
            #[cfg(feature = "voice-lab")]
            probe.track(&mut recording);
            let interruption_frames = interrupted.prepend(&mut recording, preroll.len() - start);
            if interruption_frames != 0 {
                incomplete.exclude_through(ambient_clock.frame);
            }
            if !speaking && interruption_frames == 0 {
                let kept = preroll.len() - start;
                recording.leading_speech_cut = prefix_guard.clipped_speech(kept);
                recording.disputed_tail_cut = disputed.clipped_tail(kept);
                if let Some(history) = evidence.as_ref()
                    && independent_history
                    && matches!(kept, WAKE_PREROLL_FRAMES | WAKE_HISTORY_FRAMES)
                    && !recording.clipped_prefix()
                    && secondary.submitted_through.is_none_or(|end| {
                        ambient_clock.frame.saturating_sub(preroll.len() as u64) > end
                    })
                {
                    recording.quiet_lead = history.prepare_for(
                        kept,
                        &preroll,
                        &ambient_clock,
                        origin,
                        (prefix_guard, disputed),
                        registration.is_some(),
                    );
                }
                #[cfg(feature = "voice-lab")]
                if let Some(history) = &margin
                    && !recording.clipped_prefix()
                    && secondary.submitted_through.is_none_or(|end| {
                        preroll
                            .front()
                            .and_then(|f| f.2)
                            .is_some_and(|first| first.index > end)
                    })
                {
                    recording.lab_margin = history.prepare(
                        &preroll,
                        start,
                        prefix_guard,
                        disputed,
                        &ambient_clock.demand,
                    );
                }
            }
            let initial_guard = std::mem::take(&mut prefix_guard);
            tracing::info!(
                room_id = %room.room_id,
                score,
                threshold = *wake_threshold,
                rms,
                interruption_frames,
                leading_speech_cut = recording.clipped_prefix(),
                initial_prefix_cause = initial_guard
                    .initial_prefix(
                        preroll.len() - start,
                        recording.leading_speech_cut,
                        recording.disputed_tail_cut,
                    )
                    .code(),
                voiced_level,
                floor,
                level_threshold = endpoint.level_threshold(),
                preroll_frames = preroll.len() - start,
                onset_frames = boundary - start,
                preroll_voiced_frames,
                "wake word detected"
            );
            non_wake = None;
            // Consume the old opportunity even if this detection later loses
            // arbitration or fails STT. Only a new winner can open another.
            recording.follow_up_of = continuation
                .take()
                .filter(|(expires, _)| now < *expires)
                .map(|(_, parent)| parent);
            ambient_history = AmbientHistory::default();
            recording.onset_samples = (interruption_frames + boundary - start) * FRAME_SAMPLES;
            let lead = if !speaking && interruption_frames == 0 && !recording.leading_speech_cut {
                voice_lead(
                    &ambient_clock,
                    &preroll,
                    start,
                    [strong_run >= 2, strong_run >= 1],
                    origin,
                    endpoint.level_threshold(),
                )
            } else {
                [0.; 2]
            };
            let earlier = if !recording.clipped_prefix()
                && (0.5..=1.).contains(&speech)
                && rms >= endpoint.level_threshold()
            {
                earlier_voice(
                    &ambient_clock,
                    &preroll,
                    origin,
                    endpoint.level_threshold(),
                    lead,
                    strong_run,
                )
            } else {
                0.
            };
            let kept = preroll.len() - start;
            let prefix_at = voice_times.take(kept);
            strong_run = 0;
            debug_assert_eq!(
                prefix_at.is_some(),
                preroll_voiced_frames >= PREROLL_MIN_VOICED_FRAMES
            );
            for (prior, _, stamp) in preroll.drain(..).skip(start) {
                recording.append_stamped(&prior, stamp);
            }
            recording.append_stamped(frame, origin);
            let claim = arbiter.begin_with_floor(
                &room.room_id,
                frame_time
                    .with_preroll(prefix_at)
                    .with_prefix_cut(recording.clipped_prefix()),
                score,
                rms.max(voiced_level),
                VoiceLead {
                    open: lead,
                    earlier,
                },
                source_scale,
            );
            #[cfg(feature = "voice-lab")]
            resolved();
            claim.observe_frame_at(rms, speech, endpoint.level_threshold(), Some(frame_time));
            onset.opened(
                onset_level,
                kept,
                preroll_voiced_frames,
                interruption_frames == 0
                    && recording.follow_up_of.is_none()
                    && !recording.clipped_prefix()
                    && recording.sample_span.is_some(),
            );
            current = Some((endpoint, recording, claim));
            capture_busy.store(true, Ordering::Release);
            continue;
        }
        onset.idle(onset_level);
        // Only the configured room has an auxiliary engine. Its endpoint
        // never holds an arbitration claim, updates primary hysteresis or
        // opens a continuation. Loss of the optional verifier is harmless.
        let mut secondary_frame = false;
        if let Some((mut endpoint, mut recording)) = provisional.take() {
            if let Some(proof) = &mut recording.quiet_proof {
                proof.extend_capture(frame_time);
                #[cfg(feature = "voice-lab")]
                proof.extend_secondary(arrived);
            }
            secondary_frame = true;
            let used = (endpoint.remaining().as_millis() as usize * SAMPLE_RATE as usize / 1000)
                .min(frame.len());
            recording.append_stamped(&frame[..used], origin);
            let decision = endpoint.observe(rms, Some(speech), frame_duration(used));
            if decision == EndpointDecision::Listening {
                provisional = Some((endpoint, recording));
            } else {
                recording.endpoint = Some(endpoint.telemetry());
                capture_busy.store(false, Ordering::Release);
                if decision.dispatches()
                    && let Some((_, last)) = recording.sample_span
                {
                    debug_assert_eq!(last.index, ambient_clock.frame);
                    tails.begin(recording.id);
                    service.record_wake(&room.room_id, WakeEvent::Selected);
                    if enqueue_optional(service, &utterances, recording, &room.room_id) {
                        secondary.submitted_through = Some(last.index);
                    }
                } else {
                    recording.log_endpoint(&room.room_id, decision, 0, false);
                    service.record_wake(
                        &room.room_id,
                        if decision == EndpointDecision::NoSpeech {
                            WakeEvent::NoSpeech
                        } else {
                            WakeEvent::Incomplete
                        },
                    );
                }
            }
        } else if let Some((score, proof, start)) = alternate
            && guard.permits_secondary(now, score)
        {
            let mut rec = Recording::new(UtteranceKind::MultiRateWake, score);
            #[cfg(feature = "voice-lab")]
            probe.track(&mut rec);
            let kept = preroll.len() - start;
            rec.secondary_prefix(
                prefix_guard,
                kept,
                ambient_clock.frame,
                secondary.submitted_through,
            );
            rec.quiet_proof =
                Some(proof.with_capture(frame_time.with_preroll(voice_times.retained(kept))));
            rec.onset_samples = kept.saturating_sub(WAKE_PREROLL_FRAMES) * FRAME_SAMPLES;
            for (prior, _, stamp) in preroll.range(start..) {
                rec.append_stamped(prior, *stamp);
            }
            rec.append_stamped(frame, origin);
            let floor = noise.floor();
            let voiced = preroll
                .iter()
                .rev()
                .take(WAKE_PREROLL_FRAMES)
                .filter(|(_, v, _)| *v)
                .count();
            let endpoint =
                PostWakeEndpoint::with_preroll_speech(floor, voiced >= PREROLL_MIN_VOICED_FRAMES);
            #[cfg(feature = "voice-lab")]
            if let Some(proof) = &mut rec.quiet_proof {
                let recent = preroll.len() - kept.min(WAKE_PREROLL_FRAMES);
                proof.enter_secondary(
                    &room.room_id,
                    arrived,
                    endpoint.level_threshold(),
                    preroll
                        .range(recent..)
                        .map(|(pcm, v, _)| if *v { frame_rms(pcm) } else { 0. }),
                );
            }
            #[cfg(feature = "voice-lab")]
            let endpoint = endpoint.with_lab_settle_ms(*lab_settle_ms);
            tracing::info!(room_id=%room.room_id,score,threshold=wake_threshold.max(0.55),rms,
                multi_rate=true,preroll_frames=kept,preroll_voiced_frames=voiced,"wake word detected");
            service.record_wake(&room.room_id, WakeEvent::Detected);
            provisional = Some((endpoint, rec));
            capture_busy.store(true, Ordering::Release);
            secondary_frame = true;
            // As for a primary, never publish the same voice as conversation.
            if non_wake.is_some() {
                tracing::info!(room_id=%room.room_id, "ambient segment retired for provisional wake");
            }
            non_wake = None;
            ambient_history = AmbientHistory::default();
        }
        if score >= NEAR_WAKE_LOG_MIN
            && near_wake_logged_at.is_none_or(|at| now.duration_since(at) >= NEAR_WAKE_LOG_INTERVAL)
        {
            near_wake_logged_at = Some(now);
            tracing::info!(
                room_id = %room.room_id,
                score,
                threshold = *wake_threshold,
                rms,
                floor = noise.floor(),
                speech,
                "near-threshold wake score"
            );
        }
        if speaking {
            // A matching reflection can still arrive in either of the
            // first two frames after a local stop. Preserve elapsed time
            // and any intervening clean speech in the wake-only prefix.
            // Do not alter the ordinary history used by the endpoint,
            // multi-room arbitration, follow-ups or ambient capture.
            if echo
                && monitored.is_none()
                && interrupted.stopped_at.is_some()
                && !interrupted.frames.is_empty()
            {
                if let Some((prior, voiced, stamp)) = preroll.back() {
                    let clean = *voiced && frame_rms(prior) >= noise.floor() * 1.2;
                    interrupted.push(without_echo(prior, !clean), *stamp);
                }
                interrupted.push(frame, origin);
            }
            // Playback also erases a weak syllable that qualified for
            // ordinary pre-roll but could not open a segment by itself.
            if follow_up_window_open
                && let Some((_, parent)) = continuation
                && let Some(gap) =
                    follow_up_prefix::dropped_onset(preroll.iter().rev(), 0, noise.floor())
            {
                follow_up_prefix::Prefix::discarded(
                    &mut follow_prefix,
                    parent,
                    gap + usize::from(!obscured),
                );
            }
            preroll.clear();
            strong_run = 0;
            voice_times = prefix_time::VoiceTimes::default();
            prefix_guard = PrefixGuard::default();
        } else {
            if preroll.len() == WAKE_LOOKBACK_FRAMES {
                preroll.pop_front();
            }
            // Require real Silero VAD speech for pre-roll voicing so non-speech clatter
            // (e.g. dishes/water in cocina) never sets preroll_voiced=true.
            let frame_voiced = (PREROLL_VAD_THRESHOLD..=1.0).contains(&speech);
            strong_run = if (0.5..=1.).contains(&speech) {
                strong_run.saturating_add(1)
            } else {
                0
            };
            prefix_guard.push(frame_voiced, rms);
            voice_times.push(frame_voiced, arrived);
            preroll.push_back((*frame, frame_voiced, origin));
        }
        if secondary_frame {
            onset.clear();
            continue;
        }

        let follow_up =
            continuation.is_some_and(|(expires, _)| now < expires) && guard.allow_follow_up(now);
        // Barge-in may stop playback, but the turn's own output must not become a new clip.
        let available = !speaking && standby.is_none();
        // Cooldown delays opening a new segment, but preserves its eligible onset.
        let ambient_prefix = ambient_history.prefix_for_frame(
            frame_stamp.filter(|_| {
                available
                    && !follow_up
                    && ambient_clock.generation.is_some()
                    && ambient_clock.generation == ambient_clock.demand.borrow().generation()
            }),
            observed,
        );
        let kind = if available && follow_up {
            Some(UtteranceKind::FollowUp)
        } else if ambient_prefix.is_some()
            && ambient_cooldown
                .as_ref()
                .is_none_or(|pause| pause.elapsed(now, ambient_clock.span, ambient_clock.frame))
        {
            ambient_cooldown = None;
            Some(UtteranceKind::Ambient)
        } else {
            None
        };
        if non_wake.as_ref().map(|segment| segment.recording.kind) != kind
            && let Some(lost) = non_wake.take()
            && lost.recording.kind == UtteranceKind::FollowUp
            && let Some((_, parent)) = continuation
        {
            // This input already advanced the prefix. Non-echo speech
            // during playback has its own, possibly longer, veto above.
            follow_up_prefix::Prefix::discarded(
                &mut follow_prefix,
                parent,
                lost.quiet + usize::from(!obscured),
            );
        }
        let vad = (0.5..=1.0).contains(&speech);
        let Some(kind) = kind else {
            if ambient_prefix.is_some()
                && let Some(step) = &mut ambient_step
            {
                *step = AmbientStep::Cooldown {
                    voiced: vad && rms >= noise.floor() * 1.8,
                };
            }
            continue;
        };
        let voiced = vad && rms >= noise.floor() * 1.8;
        let diagnostic = ambient_step
            .as_mut()
            .filter(|_| kind == UtteranceKind::Ambient);
        if non_wake.is_none() && !voiced {
            // Retire a rejected parent only at the idle end of its own
            // quiet tail. This frame keeps every follow-up veto, including
            // ambient pre-roll. Never truncate or reinterpret a segment.
            if let Some(parent) = rejected_parent
                && kind == UtteranceKind::FollowUp
                && continuation == Some(parent)
                && Instant::now() < parent.0
                && gate.epoch() == Some(epoch)
            {
                continuation = None;
                tracing::info!("idle follow-up closed after rejected wake");
            }
            if let Some(step) = diagnostic {
                *step = if vad {
                    AmbientStep::LevelRejected
                } else {
                    AmbientStep::VadRejected
                };
            }
            continue;
        }
        let mut segment = non_wake.take().unwrap_or_else(|| {
            let want = match kind {
                UtteranceKind::FollowUp => FOLLOW_UP_PREROLL_FRAMES,
                _ => ambient_prefix.map_or(0, |(count, _)| count),
            };
            let available = preroll.len().saturating_sub(1);
            let start = available.saturating_sub(want);
            let prefix = preroll.range(start..available);
            let continues = kind == UtteranceKind::Ambient
                && ambient_history
                    .cap
                    .take()
                    .is_some_and(|(until, last_voiced)| {
                        now < until
                            && ambient_clock.frame.saturating_sub(last_voiced)
                                <= (available - start) as u64
                    });
            let mut segment = NonWakeSegment::with_preroll(kind, now, prefix, continues);
            if let Some((_, onset)) = ambient_prefix {
                segment.recording.time = onset;
            }
            // Frames that stopped playback may contain the beginning
            // of a request. Only a new wake can recover that audio.
            if kind == UtteranceKind::FollowUp
                && (interrupted.recent_stop()
                    || follow_up_prefix::dropped_onset(
                        preroll.range(..available).rev(),
                        available - start,
                        noise.floor(),
                    )
                    .is_some())
            {
                segment.recording.leading_speech_cut = true;
            } else if kind == UtteranceKind::FollowUp
                && let Some(mut prefix) = adjacent_prefix
                && let Some((_, parent)) = continuation
            {
                if !ambient_clock.onset_demand_stable() {
                    prefix.invalidate_review();
                }
                prefix.apply(
                    &mut segment.recording,
                    parent,
                    frozen.is_none() && rms >= 0.002,
                );
            }
            segment
        });
        let auto_beam = beam.and_then(|b| b.for_frame(ambient_clock.generation, frame_stamp, now));
        if !segment.observe(frame, voiced, auto_beam, origin) {
            if let Some(step) = diagnostic {
                *step = if segment.total_frames == 1 {
                    AmbientStep::Opened
                } else {
                    AmbientStep::Ongoing
                };
            }
            non_wake = Some(segment);
            continue;
        }
        let latency_ms = segment.started.elapsed().as_millis();
        // finish() removes trailing quiet even at the cap. Only emitted samples overlap.
        let last_voiced = ambient_clock.frame.saturating_sub(segment.quiet as u64);
        let votes = segment.voiced;
        let quiet = segment.quiet;
        let Some((recording, capped)) = segment.finish() else {
            if kind == UtteranceKind::FollowUp
                && let Some((_, parent)) = continuation
            {
                // A capped segment is incomplete. Reopening the window
                // cannot turn its suffix into a new intact request.
                follow_up_prefix::Prefix::discarded(&mut follow_prefix, parent, quiet);
            }
            if let Some(step) = diagnostic {
                *step = AmbientStep::TooShort { votes };
            }
            continue;
        };
        onset.clear();
        if kind == UtteranceKind::FollowUp {
            let Some((_, parent)) = continuation.take() else {
                continue;
            };
            let mut recording = recording;
            recording.follow_up_of = Some(parent);
            #[cfg(feature = "voice-lab")]
            probe.track(&mut recording);
            tails.begin(recording.id);
            tokio::select! {
                biased;
                _ = gate.closed(epoch) => return Ok(ProcessExit::Stopped),
                result = utterances.send(recording) => result.map_err(|error| unavailable("enqueue follow-up", error))?,
            }
        } else if let Some(generation) = ambient_clock.generation {
            let utterance_id = recording.id;
            let duration_ms = frame_duration(recording.samples.len()).as_millis();
            let utterance =
                recording.into_utterance(&room.room_id, epoch, String::new(), 0, Some(generation));
            let room_closed = gate.room_closed.borrow();
            if *room_closed || *gate.shutdown.borrow() {
                return Ok(ProcessExit::Stopped);
            }
            let publication = service.publish_for_demand(Some(generation), utterance, None, None);
            if let Some(step) = diagnostic {
                *step = if matches!(&publication, Ok(true)) {
                    AmbientStep::Published
                } else {
                    AmbientStep::Unsent
                };
            }
            match publication {
                Ok(true) => {
                    if capped {
                        ambient_cooldown = None;
                        ambient_history.cap = Some((now + Duration::from_secs(2), last_voiced));
                    } else {
                        ambient_cooldown = Some(AmbientCooldown {
                            until: now + AMBIENT_SILENCE_COOLDOWN,
                            span: ambient_clock.span,
                            closed: ambient_clock.frame,
                        });
                        ambient_history.cap = None;
                    }
                    tracing::info!(room_id = %room.room_id, %utterance_id, duration_ms, latency_ms,
                        capped, status = "published", "Ambient segment");
                }
                Ok(false) => (),
                Err(error) => tracing::warn!(room_id = %room.room_id, %utterance_id, latency_ms,
                    status = "publication_failed", code = ?error.code(), "Ambient segment"),
            }
        }
    }
}

fn enqueue_optional<A: AmpTransport, P: PlaybackOutput>(
    service: &AudioService<A, P>,
    pending: &mpsc::Sender<Recording>,
    recording: Recording,
    room_id: &str,
) -> bool {
    let (failure, unsent) = match pending.try_send(recording) {
        Ok(()) => return true,
        Err(mpsc::error::TrySendError::Full(item)) => (QueueFailure::Full, item),
        Err(mpsc::error::TrySendError::Closed(item)) => (QueueFailure::Closed, item),
    };
    let reason = if unsent.kind == UtteranceKind::RecoveredCommand {
        WakeDrop::RecoveryQueue(failure)
    } else {
        WakeDrop::SecondaryQueue(failure)
    };
    drop(unsent);
    service.drop_command(room_id, reason);
    false
}

async fn publish_utterances<A: AmpTransport, P: PlaybackOutput, S: ShadowStt + 'static>(
    service: &AudioService<A, P>,
    shadow: &SharedShadow<S>,
    mut pending: mpsc::Receiver<Recording>,
    delivered: &SecondaryDelivery,
    mut gate: CaptureGate,
    epoch: u64,
    room_id: &str,
) {
    let mut priority = None;
    loop {
        let recording = if let Some(next) = priority.take() {
            next
        } else {
            tokio::select! {
                biased;
                _ = gate.closed(epoch) => return,
                next = pending.recv() => match next {Some(r)=>r,None=>return},
            }
        };
        let verify = recording.kind == UtteranceKind::MultiRateWake;
        #[cfg(feature = "voice-lab")]
        let passage = recording
            .lab_permit
            .as_ref()
            .and(recording.lab_screen.as_ref())
            .and_then(|screen| screen.passage());
        // A timed-out blocking verifier may keep the recording past join.
        // Keep only the diagnostic observer here. Leave the permit in place.
        #[cfg(feature = "voice-lab")]
        let (recording, diagnostic) = {
            let mut recording = recording;
            let diagnostic = passage.as_ref().and_then(|_| recording.lab_screen.take());
            (recording, diagnostic)
        };
        #[cfg(feature = "voice-lab")]
        let note = |cause: &'static str| {
            if let Some(log) = &passage {
                log.finish(cause);
            }
        };
        let inference = shadow.resolve(gate.clone(), epoch, recording);
        #[cfg(feature = "voice-lab")]
        let inference = async {
            let result = inference.await;
            if verify
                && let Ok(Some(reply)) = &result
                && let Some(proof) = &reply.recording.quiet_proof
            {
                proof.wait_prefix(room_id, epoch).await;
            }
            result
        };
        let result = if verify {
            tokio::select! {
                biased;
                _ = gate.closed(epoch) => {
                    #[cfg(feature = "voice-lab")]
                    note("capture_closed");
                    tracing::info!(room_id, cause = "capture_closed", "additional wake verification cancelled");
                    return;
                }
                next = pending.recv() => {
                    #[cfg(feature = "voice-lab")]
                    note(if next.is_some() { "next_turn" } else { "verification_queue_closed" });
                    service.drop_command(room_id, if next.is_some() {
                        WakeDrop::NextTurn
                    } else {
                        WakeDrop::VerificationQueueClosed
                    });
                    let Some(next) = next else {return};
                    priority = Some(next);
                    continue;
                }
                result = inference => result,
            }
        } else {
            inference.await
        };
        let ShadowResult {
            mut recording,
            text,
            latency_ms,
        } = match result {
            Ok(Some(result)) => result,
            Ok(None) => {
                if verify {
                    #[cfg(feature = "voice-lab")]
                    note("capture_closed");
                    tracing::info!(
                        room_id,
                        cause = "capture_closed",
                        "additional wake verification cancelled"
                    );
                }
                return;
            }
            Err(error) if verify => {
                #[cfg(feature = "voice-lab")]
                note(error.cause());
                service.drop_command(room_id, WakeDrop::Verification(error));
                continue;
            }
            Err(error) => {
                tracing::warn!(
                    room_id,
                    cause = error.cause(),
                    "Parakeet worker unavailable"
                );
                continue;
            }
        };
        #[cfg(feature = "voice-lab")]
        if let Some(margin) = recording.lab_margin.take()
            && delivered.0.load(Ordering::Acquire) == 0
        {
            margin.apply(&mut recording, AmbientStamp::now());
        }
        recording.log_endpoint(
            room_id,
            EndpointDecision::Complete,
            latency_ms,
            text.is_ok(),
        );
        let text = match text {
            Ok(text) => text,
            Err(error) => {
                tracing::warn!(
                    room_id,
                    parakeet_ms = latency_ms,
                    cause = error.cause(),
                    "Parakeet inference failed"
                );
                String::new()
            }
        };
        #[cfg(feature = "voice-lab")]
        let mut screened = None;
        let mut verified = None;
        if verify {
            #[cfg(feature = "voice-lab")]
            if recording
                .lab_permit
                .as_ref()
                .is_some_and(|p| p.strong_count() == 0)
            {
                note("permit_expired");
                service.drop_command(room_id, WakeDrop::LabPermitExpired);
                continue;
            }
            let Some(proof) = recording.quiet_proof.take() else {
                #[cfg(feature = "voice-lab")]
                note(ShadowFailure::MissingProof.cause());
                service.drop_command(room_id, WakeDrop::Verification(ShadowFailure::MissingProof));
                continue;
            };
            // A primary in ANY room wins through the entire 1.5 s overlap
            // and verification, even if it has already released its claim.
            let veto = if !proof.current() {
                Some(WakeDrop::InvalidProof)
            } else {
                match service.playback_frame(&zone_id(room_id)) {
                    Ok(None) => None,
                    Ok(Some(_)) => Some(WakeDrop::PlaybackActive),
                    Err(_) => Some(WakeDrop::PlaybackState),
                }
            };
            if let Some(cause) = veto {
                #[cfg(feature = "voice-lab")]
                note(match &cause {
                    WakeDrop::InvalidProof => "invalid_proof",
                    WakeDrop::PlaybackActive => "playback_active",
                    WakeDrop::PlaybackState => "playback_state_error",
                    _ => "other_veto",
                });
                service.drop_command(room_id, cause);
                continue;
            }
            // resolve() already requires nonblank text. Check the subordinate
            // permit, never the score or the shared MultiRateWake label. Even
            // the optional lab election below may consume a reservation.
            #[cfg(feature = "voice-lab")]
            if recording.lab_permit.is_some()
                && let Some(screen) = diagnostic.or_else(|| recording.lab_screen.take())
            {
                let Some(checked) = screen.check(&text) else {
                    service.drop_command(room_id, WakeDrop::LabLiteralVeto);
                    continue;
                };
                screened = Some(checked);
            }
            #[cfg(feature = "voice-lab")]
            let Some(alone) = proof.secondary_publication_for(room_id, Instant::now()) else {
                note("secondary_yield");
                service.drop_command(room_id, WakeDrop::LabSecondaryYield);
                continue;
            };
            #[cfg(not(feature = "voice-lab"))]
            let alone = true;
            recording.uncontested_wake = alone;
            // The verification worker publishes in order. If the earlier
            // turn failed, it cannot excuse an omitted introduction.
            recording.confirm_secondary_prefix(delivered);
            verified = Some(proof);
        }
        let secondary_end = recording
            .sample_span
            .filter(|_| verify)
            .map(|(_, last)| last.index);
        let totals = recording.channels;
        let generation = totals.map(|total| total.generation);
        // Keep the synthetic occupancy witness until publication completes.
        #[cfg(feature = "voice-lab")]
        let _outstanding = recording.lab_outstanding.take();
        let utterance = recording.into_utterance(room_id, epoch, text, latency_ms, generation);
        let room_closed = gate.room_closed.borrow();
        // The service checks the epoch and sends under the committed ingress gate.
        if !*room_closed && !*gate.shutdown.borrow() {
            match service.publish_for_demand(generation, utterance, totals, verified) {
                Ok(true) => {
                    if let Some(end) = secondary_end {
                        delivered.0.store(end, Ordering::Release);
                    }
                    #[cfg(feature = "voice-lab")]
                    if let Some(checked) = screened {
                        checked.published();
                    }
                    #[cfg(feature = "voice-lab")]
                    note("published");
                }
                #[cfg(feature = "voice-lab")]
                Ok(false) => note("not_published"),
                #[cfg(not(feature = "voice-lab"))]
                Ok(false) => (),
                Err(error) => {
                    #[cfg(feature = "voice-lab")]
                    note("publication_error");
                    tracing::warn!(room_id, code = ?error.code(), "utterance publication failed")
                }
            }
        } else {
            #[cfg(feature = "voice-lab")]
            note("room_closed");
        }
    }
}

#[cfg(feature = "voice-lab")]
fn seed_lab_guard(guard: &mut AmbientGuard, pending: &mut u8) {
    if *pending != 0 {
        let now = Instant::now();
        for _ in 0..std::mem::take(pending) {
            guard.record(now, CaptureOutcome::Rejected);
        }
    }
}

#[cfg(test)]
mod verification_tests;

#[cfg(test)]
mod onset_tests {
    use super::*;

    #[test]
    fn ambient_cooldown_credits_audio_time_only_in_the_same_unbroken_span() {
        let now = Instant::now();
        let pause = AmbientCooldown {
            until: now + AMBIENT_SILENCE_COOLDOWN,
            span: 3,
            closed: 15,
        };
        for lag in [0, 80, 499, 500, 501] {
            let observed = now + Duration::from_millis(lag);
            for frame in 0..=40 {
                for span in [2, 3, 4] {
                    assert_eq!(
                        pause.elapsed(observed, span, frame),
                        lag >= 500 || (span == 3 && frame >= 22),
                        "{lag} ms since publication, span {span}, frame {frame}",
                    );
                }
            }
        }
    }

    #[test]
    fn quiet_level_requires_an_idle_valid_frame_with_both_low_readings() {
        assert!(quiet_level(false, 0., 0.));
        assert!(quiet_level(false, 0.199, 0.004));
        assert!(!quiet_level(true, 0., 0.));
        assert!(!quiet_level(false, 0.2, 0.004));
        assert!(!quiet_level(false, 0.19, 0.004_001));
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.1] {
            assert!(!quiet_level(false, value, 0.));
            assert!(!quiet_level(false, 0., value));
        }
    }

    #[cfg(feature = "voice-lab")]
    #[test]
    fn guard_pressure_starts_each_wave_once_without_changing_the_real_floors() {
        use crate::ambient_guard::GuardState;
        for (mut count, expected, floor) in [
            (0, GuardState::Normal, 0.40),
            (3, GuardState::Strict, 0.45),
            (9, GuardState::Cooldown, 0.85),
        ] {
            let mut guard = AmbientGuard::default();
            seed_lab_guard(&mut guard, &mut count);
            assert_eq!(count, 0);
            let now = Instant::now();
            assert_eq!(guard.state(now), expected);
            for score in [0.40, 0.44, 0.45, 0.84, 0.85] {
                assert_eq!(guard.allow_wake(now, score), score >= floor);
            }
            let mut restarted = AmbientGuard::default();
            seed_lab_guard(&mut restarted, &mut count);
            assert_eq!(restarted.state(now), GuardState::Normal);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_missing_device_retries_with_backoff_and_cannot_exhaust_reset_slots() {
        use crate::hw::xvf::with_recovery_target;
        let mut limiter = RebootRateLimiter::new(4, WATCHDOG_WINDOW);
        let now = Instant::now();
        for (step, delay) in [5, 10, 20, 40, 60, 60].into_iter().enumerate() {
            assert!(limiter.try_acquire(now));
            let missing = match step {
                0 => std::io::Error::from(std::io::ErrorKind::NotFound).into(),
                1 => AudioError::Rejected,
                _ => AudioError::Unavailable,
            };
            let result = with_recovery_target(Err::<(), _>(missing), |_| panic!("missing device"));
            assert!(!limiter.settle(&result));
            assert!(!limiter.report_limit_once());
            tokio::time::advance(Duration::from_secs(delay) - Duration::from_millis(1)).await;
            assert!(!limiter.available(now));
            tokio::time::advance(Duration::from_millis(1)).await;
        }
        for _ in 0..4 {
            assert!(limiter.try_acquire(now));
            // The same error AFTER opening may mean a completed reset
            // disconnected the handle before returning an acknowledgement.
            let attempted = with_recovery_target(Ok(()), |()| Err(AudioError::Unavailable));
            assert!(limiter.settle(&attempted));
        }
        assert!(!limiter.try_acquire(now));
    }

    #[test]
    fn warning_rearms_when_a_slot_expires_without_delaying_the_next_attempt() {
        let mut limiter = RebootRateLimiter::new(1, WATCHDOG_WINDOW);
        let start = Instant::now();
        for at in [start, start + WATCHDOG_WINDOW] {
            assert!(limiter.try_acquire(at));
            assert!(limiter.settle(&Ok(true)));
            assert!(!limiter.try_acquire(at));
            assert!(limiter.report_limit_once());
            assert!(!limiter.try_acquire(at + WATCHDOG_WINDOW - Duration::from_millis(1)));
            assert!(!limiter.report_limit_once());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_unconfirmed_write_counts_but_a_last_moment_veto_does_not() {
        let mut limiter = RebootRateLimiter::new(2, WATCHDOG_WINDOW);
        let start = Instant::now();
        assert!(limiter.try_acquire(start));
        assert!(limiter.settle(&Err(AudioError::Unavailable)));
        assert!(limiter.try_acquire(start));
        assert!(!limiter.settle(&Ok(false)));
        assert!(!limiter.try_acquire(start));
        tokio::time::advance(Duration::from_secs(5)).await;
        assert!(limiter.try_acquire(start + Duration::from_secs(5)));
        assert!(limiter.settle(&Ok(true)));
        assert!(!limiter.available(start + Duration::from_secs(3599)));
        assert!(limiter.available(start + WATCHDOG_WINDOW));
    }

    fn later(start: AmbientStamp, ms: u64) -> AmbientStamp {
        AmbientStamp {
            at: start.at + Duration::from_millis(ms),
            unix_ms: start.unix_ms + ms,
            source_bound_ms: start.source_bound_ms + ms,
        }
    }

    #[test]
    fn beam_readings_are_single_use_and_expire_on_delay_loss_or_changed_demand() {
        let start = AmbientStamp::now();
        let beam = BeamReading {
            started: later(start, 1).at,
            generation: 5,
            radians: 0.7,
        };
        let (tx, mut rx) = watch::channel(None);
        let at = later(start, 80).at;
        for _ in 0..2 {
            tx.send_replace(Some(beam));
            let Some(next) = BeamReading::take(&mut rx) else {
                panic!("lost new poll")
            };
            assert_eq!(next.for_frame(Some(5), Some(start), at), Some(0.7));
            assert!(BeamReading::take(&mut rx).is_none());
        }
        let invalid = BeamReading {
            radians: f32::NAN,
            ..beam
        };
        let live = BeamReading {
            started: later(start, 700).at,
            ..beam
        };
        for (probe, generation, bound, now) in [
            (beam, None, Some(start), at),
            (beam, Some(6), Some(start), at),
            (beam, Some(5), None, at),
            (beam, Some(5), Some(later(start, 2)), at),
            (beam, Some(5), Some(start), later(start, 502).at),
            (beam, Some(5), Some(start), start.at),
            (live, Some(5), Some(start), later(start, 720).at),
            (invalid, Some(5), Some(start), at),
        ] {
            assert!(probe.for_frame(generation, bound, now).is_none());
        }
        tx.send_replace(Some(beam));
        tx.send_replace(None);
        assert!(BeamReading::take(&mut rx).is_none());
    }

    #[test]
    fn ambient_direction_requires_coverage_at_both_ends_and_across_the_clip() {
        // Two agreeing polls cannot describe a whole 12-second voice turn
        // when most of its early, middle or late samples went unobserved.
        let direction = |poll: &dyn Fn(usize) -> bool| {
            let mut segment =
                NonWakeSegment::with_preroll(UtteranceKind::Ambient, Instant::now(), &[], false);
            for index in 0..AMBIENT_MAX_FRAMES {
                let done = segment.observe(
                    &[0.025; FRAME_SAMPLES],
                    true,
                    poll(index).then_some(1.0),
                    None,
                );
                assert_eq!(done, index + 1 == AMBIENT_MAX_FRAMES);
            }
            let Some((recording, true)) = segment.finish() else {
                panic!("lost clip")
            };
            assert_eq!(recording.samples.len(), AMBIENT_MAX_FRAMES * FRAME_SAMPLES);
            if !recording.has_doa {
                assert_eq!(recording.doa_azimuth_rad, 0.);
                assert_eq!(recording.doa_stability, 0.);
            }
            recording.has_doa
        };
        let normal = |i: usize| i.is_multiple_of(6);
        assert!(direction(&normal));
        assert!(direction(&|i| normal(i) && i != 72));
        let gaps = [
            direction(&|i| matches!(i, 139 | 145)),
            direction(&|i| matches!(i, 0 | 145)),
            direction(&|i| matches!(i, 0 | 6)),
            direction(&|i| normal(i) && i >= 12),
            direction(&|i| normal(i) && !(72..=78).contains(&i)),
            direction(&|i| normal(i) && i < 144),
        ];
        assert_eq!(gaps, [false; 6]);
    }

    #[test]
    fn beam_stability_uses_fresh_voiced_polls_and_never_labels_followups() {
        let record = |kind, length, include_first| {
            let mut segment = NonWakeSegment::with_preroll(kind, Instant::now(), &[], false);
            for i in 0..length + NON_WAKE_END_SILENCE_FRAMES {
                let angle = match i {
                    0 if include_first => Some(0.),
                    6 => Some(std::f32::consts::FRAC_PI_2),
                    _ if i >= length => Some(std::f32::consts::PI),
                    _ => None,
                };
                segment.observe(&[0.03; FRAME_SAMPLES], i < length, angle, None);
            }
            let Some((recording, _)) = segment.finish() else {
                panic!("lost complete clip")
            };
            recording
        };
        let current = record(UtteranceKind::Ambient, 12, true);
        assert!(current.has_doa);
        assert!((current.doa_azimuth_rad - std::f32::consts::FRAC_PI_4).abs() < 1e-5);
        assert!((current.doa_stability - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!(!record(UtteranceKind::Ambient, 12, false).has_doa);
        assert!(!record(UtteranceKind::Ambient, 24, true).has_doa);
        assert!(!record(UtteranceKind::FollowUp, 12, true).has_doa);
    }

    #[test]
    fn voice_lead_uses_only_two_adjacent_voiced_frames_above_the_room_floor() {
        let start = AmbientStamp::now();
        let at = |index| {
            Some(FrameOrigin {
                index,
                bound: later(start, index * 80),
                channels: None,
            })
        };
        let mut history = VecDeque::from([
            ([0.75; FRAME_SAMPLES], true, at(1)),
            ([0.125; FRAME_SAMPLES], true, at(2)),
            ([0.25; FRAME_SAMPLES], true, at(3)),
        ]);
        let (_, demand) = watch::channel(AmbientDemand::for_test(1));
        let mut clock = AmbientClock::new(demand);
        clock.frame = 4;
        let voice_lead = |history: &VecDeque<_>, start, strong, at, threshold| {
            super::voice_lead(&clock, history, start, strong, at, threshold)
        };
        let lead = |h: &VecDeque<_>| voice_lead(h, 0, [true; 2], at(4), 0.0625);
        assert_eq!(lead(&history), [2., 4.]);
        assert_eq!(voice_lead(&history, 3, [true; 2], at(4), 0.0625), [0.; 2]);
        assert_eq!(voice_lead(&history, 2, [true; 2], at(4), 0.0625), [0., 4.]);
        assert_eq!(
            voice_lead(&history, 0, [true, false], at(4), 0.0625),
            [0.; 2]
        );
        assert_eq!(
            voice_lead(&history, 0, [false, true], at(4), 0.0625),
            [0., 4.]
        );
        assert_eq!(voice_lead(&history, 0, [true; 2], None, 0.0625), [0.; 2]);
        assert_eq!(voice_lead(&history, 0, [true; 2], at(5), 0.0625), [0.; 2]);
        assert_eq!(voice_lead(&history, 0, [true; 2], at(4), 0.5), [0.; 2]);
        history[1].1 = false;
        assert_eq!(lead(&history), [0., 4.]);
        history[1].1 = true;
        history[1].2 = at(1);
        assert_eq!(lead(&history), [0., 4.]);
        history[2].1 = false;
        assert_eq!(lead(&history), [0.; 2]);
        history[2].1 = true;
        history[2].2 = None;
        assert_eq!(lead(&history), [0.; 2]);
    }

    #[test]
    fn earlier_voice_needs_a_continuous_strong_suffix_through_the_trigger() {
        let (_, demand) = watch::channel(AmbientDemand::for_test(1));
        let mut clock = AmbientClock::new(demand);
        clock.frame = 7;
        let start = AmbientStamp::now();
        let at = |index| {
            Some(FrameOrigin {
                index,
                bound: later(start, index * 80),
                channels: None,
            })
        };
        let mut history: VecDeque<_> = (1..=6)
            .map(|i| {
                let level = if i <= 3 { 0.5 } else { 0.125 };
                ([level; FRAME_SAMPLES], true, at(i))
            })
            .collect();
        let read = |h: &VecDeque<_>, run, trigger| {
            let open = voice_lead(&clock, h, 0, [true; 2], trigger, 0.0625);
            earlier_voice(&clock, h, trigger, 0.0625, open, run)
        };
        assert_eq!(read(&history, 6, at(7)), 8.);
        assert_eq!(read(&history, 5, at(7)), 2.); // an isolated louder pair
        assert_eq!(read(&history, 2, at(7)), 0.);
        assert_eq!(read(&history, 6, None), 0.);
        assert_eq!(read(&history, 6, at(8)), 0.);
        history[3].0.fill(0.03125);
        assert_eq!(read(&history, 6, at(7)), 0.); // below floor despite VAD
        history[3].0.fill(0.125);
        history[1].2 = None;
        assert_eq!(read(&history, 6, at(7)), 0.);
        history[1].2 = at(1);
        assert_eq!(read(&history, 6, at(7)), 0.);
    }

    #[test]
    fn earlier_voice_cannot_bridge_a_short_lead_missing_frame_echo_or_clock_jump() {
        let (_, demand) = watch::channel(AmbientDemand::for_test(1));
        let mut clock = AmbientClock::new(demand);
        let start = AmbientStamp::now();
        let at = |index| FrameOrigin {
            index,
            bound: later(start, index * 80),
            channels: None,
        };
        clock.frame = 6;
        let history: VecDeque<_> = (1..=5)
            .map(|i| ([0.25; FRAME_SAMPLES], true, Some(at(i))))
            .collect();
        let read = |h: &VecDeque<_>, run, trigger| {
            let open = voice_lead(&clock, h, 0, [run >= 2, run >= 1], Some(trigger), 0.0625);
            earlier_voice(&clock, h, Some(trigger), 0.0625, open, run)
        };
        for n in 0..=5 {
            // Short retained history even with five strict decisions, or
            // enough PCM but only the last n VAD decisions reach 0.50.
            let suffix = history.iter().skip(5 - n).copied().collect();
            let expected = if n >= 3 { 4. } else { 0. };
            assert_eq!(read(&suffix, 5, at(6)), expected);
            assert_eq!(read(&history, n as u8, at(6)), expected);
        }
        // Missing either open frame vetoes even an older intact triple.
        for open in [[0., 0.], [0., 4.], [4., 0.]] {
            assert_eq!(
                earlier_voice(&clock, &history, Some(at(6)), 0.0625, open, 5),
                0.
            );
        }
        for i in 0..5 {
            let mut h = history.clone();
            h[i].2 = None;
            assert_eq!(read(&h, 5, at(6)), 0.);
            h[i] = history[i];
            h[i].2.as_mut().unwrap().bound.unix_ms += 3;
            assert_eq!(read(&h, 5, at(6)), 0.);
        }
        for skew in [2, 3] {
            let mut trigger = at(6);
            trigger.bound.unix_ms += skew;
            assert_eq!(read(&history, 5, trigger), if skew == 2 { 4. } else { 0. });
        }
        // Real echo clears pre-roll completely. Inject a masked frame
        // while retaining all old VAD bits to test the independent RMS veto.
        let mut h = history.clone();
        h[2].0 = *without_echo(&history[2].0, true);
        assert_eq!(read(&h, 5, at(6)), 0.);
        h[2] = history[2];
        h[2].1 = false;
        assert_eq!(read(&h, 5, at(6)), 0.);
    }

    #[test]
    fn command_bound_starts_at_retained_interruption_or_extra_onset_and_survives_long_commands() {
        let start = AmbientStamp::now();
        let frame = [0.01; FRAME_SAMPLES];
        let origin = |index| {
            Some(FrameOrigin {
                channels: None,
                index,
                bound: later(start, index * 80),
            })
        };
        for interrupted in [false, true] {
            let mut recording = Recording::new(UtteranceKind::Command, 0.9);
            recording.time = later(start, 21 * 80).unix_ms;
            let first = if interrupted {
                let mut held = InterruptedSpeech::default();
                let stream = Arc::new(());
                held.track(Some(&stream), false, start.at);
                // Only the last two frames fit alongside thirteen ordinary frames.
                held.push(&frame, None);
                held.push(&frame, origin(6));
                held.push(&frame, origin(7));
                held.track(Some(&stream), true, later(start, 560).at);
                assert_eq!(held.prepend(&mut recording, 13), 2);
                6
            } else {
                1
            };
            let next = if interrupted { 8 } else { 1 };
            for index in next..=80 {
                recording.append_stamped(&frame, origin(index));
            }
            recording.append_stamped(&frame[..FRAME_SAMPLES / 2], origin(81));
            let now = later(start, 82 * 80);
            assert_eq!(
                recording.audio_start_bound(now),
                later(start, first * 80).unix_ms
            );
            assert_eq!(recording.time, later(start, 21 * 80).unix_ms);
            for kind in [
                UtteranceKind::RecoveredCommand,
                UtteranceKind::Ambient,
                UtteranceKind::FollowUp,
            ] {
                recording.kind = kind;
                assert_eq!(
                    recording.audio_start_bound(now),
                    later(start, first * 80).unix_ms
                );
            }
        }
    }

    #[test]
    fn non_wake_segments_prove_the_entire_prefix_and_reject_a_missing_frame() {
        let start = AmbientStamp {
            at: Instant::now(),
            unix_ms: 100_000,
            source_bound_ms: 100_000,
        };
        let samples = [0.02; FRAME_SAMPLES];
        for (kind, prefix_frames) in [
            (UtteranceKind::FollowUp, FOLLOW_UP_PREROLL_FRAMES),
            (UtteranceKind::Ambient, AMBIENT_PREROLL_FRAMES),
        ] {
            let end = prefix_frames + AMBIENT_MIN_VOICE_FRAMES + NON_WAKE_END_SILENCE_FRAMES;
            // Lose a stamp at each possible position, including the prefix
            // and the quiet tail. The last run has all its stamps.
            for missing in 0..=end {
                let origin = |index: usize| {
                    let mut bound = later(start, index as u64 * 80);
                    bound.source_bound_ms -= 120;
                    (index != missing).then_some(FrameOrigin {
                        channels: None,
                        index: index as u64,
                        bound,
                    })
                };
                let prefix: Vec<_> = (0..prefix_frames)
                    .map(|i| (samples, false, origin(i)))
                    .collect();
                let mut segment = NonWakeSegment::with_preroll(kind, start.at, &prefix, false);
                let onset = later(start, prefix_frames as u64 * 80).unix_ms;
                segment.recording.time = onset;
                for i in prefix_frames..end {
                    let speaking = i < prefix_frames + AMBIENT_MIN_VOICE_FRAMES;
                    assert_eq!(
                        segment.observe(&samples, speaking, None, origin(i)),
                        i + 1 == end
                    );
                }
                let Some((mut recording, capped)) = segment.finish() else {
                    panic!("lost live segment")
                };
                assert!(!capped);
                assert_eq!(
                    recording.samples.len(),
                    (prefix_frames + AMBIENT_MIN_VOICE_FRAMES) * FRAME_SAMPLES
                );
                let now = later(start, end as u64 * 80);
                assert_eq!(
                    recording.audio_start_bound(now),
                    if missing == end {
                        onset - prefix_frames as u64 * 80 - 120
                    } else {
                        0
                    },
                    "kind={kind:?}, frame={missing}"
                );
                let mut jump = now;
                jump.unix_ms += 2000;
                assert_eq!(recording.audio_start_bound(jump), 0);
                recording.kind = UtteranceKind::Unspecified;
                assert_eq!(recording.audio_start_bound(now), 0);
            }
        }
    }

    #[test]
    fn a_read_held_before_queue_ingress_remains_covered_even_after_wake() {
        let (_, demand) = watch::channel(AmbientDemand::default());
        let mut clock = AmbientClock::new(demand);
        let start = clock.bounds[0].1;
        let (mut producer, mut consumer) = capture_ring_with_frames(2);
        let mut frame = [0.02; FRAME_SAMPLES];
        let mut recording = Recording::new(UtteranceKind::Command, 0.9);
        recording.time = later(start, 160).unix_ms;
        for (index, bound) in [(1, start.unix_ms - 321), (2, 0), (3, start.unix_ms)] {
            producer.set_source_bound(bound);
            assert!(producer.try_push(&frame).is_ok());
            assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
            let stamp = clock.finish_frame(&consumer, later(start, index * 80));
            recording.append_stamped(
                &frame,
                stamp.map(|bound| FrameOrigin {
                    channels: None,
                    index,
                    bound,
                }),
            );
            if index == 2 {
                assert_eq!(
                    recording.audio_start_bound(later(start, 160)),
                    start.unix_ms - 321
                );
            }
        }
        assert_eq!(recording.audio_start_bound(later(start, 240)), 0);
        assert_eq!(recording.samples.len(), 3 * FRAME_SAMPLES);
    }

    #[test]
    fn a_clock_jump_anywhere_in_the_command_disables_review_without_dropping_pcm() {
        for jump_at in [None, Some(1), Some(3), Some(4), Some(5)] {
            let (_, demand) = watch::channel(AmbientDemand::default());
            let mut clock = AmbientClock::new(demand);
            let start = clock.bounds[0].1;
            let (mut producer, mut consumer) = capture_ring_with_frames(1);
            let mut recording = Recording::new(UtteranceKind::Command, 0.9);
            recording.time = later(start, 3 * 80).unix_ms;
            let mut frame = [0.02; FRAME_SAMPLES];
            for index in 1..=5 {
                assert!(producer.try_push(&frame).is_ok());
                assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
                assert!(matches!(consumer.discard_if_discontinuous(), Ok(None)));
                let mut now = later(start, index * 80);
                if jump_at == Some(index) {
                    now.unix_ms += 1000;
                }
                let stamp = clock.finish_frame(&consumer, now);
                assert_eq!(clock.frame, index);
                recording.append_stamped(
                    &frame,
                    stamp.map(|bound| FrameOrigin {
                        channels: None,
                        index,
                        bound,
                    }),
                );
            }
            assert_eq!(recording.samples, vec![0.02; 5 * FRAME_SAMPLES]);
            assert_eq!(
                recording.audio_start_bound(later(start, 400)),
                if jump_at.is_none() { start.unix_ms } else { 0 }
            );
        }
    }

    #[test]
    fn queued_frames_may_share_a_bound_but_gaps_and_clock_changes_fail_closed() {
        let start = AmbientStamp::now();
        let mut recording = Recording::new(UtteranceKind::Command, 0.9);
        recording.time = later(start, 1_920).unix_ms;
        let frame = [0.1; FRAME_SAMPLES];
        for index in [1, 2] {
            recording.append_stamped(
                &frame,
                Some(FrameOrigin {
                    channels: None,
                    index,
                    bound: start,
                }),
            );
        }
        let now = later(start, 1_920);
        assert_eq!(recording.audio_start_bound(now), start.unix_ms);
        assert_eq!(recording.audio_start_bound(later(now, 1)), start.unix_ms);
        let mut jump = later(now, 80);
        jump.unix_ms += 10;
        assert_eq!(recording.audio_start_bound(jump), 0);
        recording.append_stamped(
            &frame,
            Some(FrameOrigin {
                channels: None,
                index: 4,
                bound: now,
            }),
        );
        assert_eq!(recording.audio_start_bound(now), 0);
    }

    #[test]
    fn generation_boundary_excludes_queued_and_mixed_frames_without_draining_commands() {
        let (_, demand) = watch::channel(AmbientDemand::default());
        let mut clock = AmbientClock::new(demand);
        let (mut producer, mut consumer) = capture_ring_with_frames(2);
        assert!(producer.try_push(&[0.2; 2 * FRAME_SAMPLES]).is_ok());
        clock.reset(&consumer, FRAME_SAMPLES / 2);
        let start = clock.bounds[0].1;
        let mut frame = [0.0; FRAME_SAMPLES];
        assert_eq!(
            consumer.try_read(&mut frame[FRAME_SAMPLES / 2..]),
            FRAME_SAMPLES / 2
        );
        assert!(clock.finish_frame(&consumer, later(start, 20)).is_none());
        assert!(producer.try_push(&[0.4; FRAME_SAMPLES / 2]).is_ok());
        for ms in [100, 180] {
            assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
            assert!(clock.finish_frame(&consumer, later(start, ms)).is_none());
        }
        assert_eq!(frame[..FRAME_SAMPLES / 2], [0.2; FRAME_SAMPLES / 2]);
        assert_eq!(frame[FRAME_SAMPLES / 2..], [0.4; FRAME_SAMPLES / 2]);
        assert!(producer.try_push(&[0.3; FRAME_SAMPLES]).is_ok());
        assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
        assert!(clock.finish_frame(&consumer, later(start, 260)).is_some());
    }

    #[test]
    fn a_preempted_clock_read_retries_but_persistent_skew_invalidates_the_bound() {
        let start = AmbientStamp::now();
        let mut calls = 0;
        let retry = AmbientStamp::sample(|| {
            calls += 1;
            let stamp = later(start, 80 * calls);
            let delay = if calls == 1 { 8 } else { 0 };
            (
                stamp.at,
                stamp.unix_ms + delay,
                stamp.at + Duration::from_millis(delay),
            )
        });
        assert_eq!(calls, 2);
        assert!(retry.accepts(start));
        let invalid = AmbientStamp::sample(|| {
            let stamp = later(start, 240);
            (
                stamp.at,
                stamp.unix_ms,
                stamp.at + Duration::from_millis(10),
            )
        });
        assert_eq!(invalid.unix_ms, 0);
        assert!(!invalid.accepts(start));
        assert!(!later(start, 320).accepts(invalid));
    }

    #[test]
    fn initial_backlog_keeps_its_time_and_a_stalled_inference_invalidates_pending_samples() {
        let (_, demand) = watch::channel(AmbientDemand::default());
        let mut clock = AmbientClock::new(demand);
        let start = clock.bounds[0].1;
        let (mut producer, mut consumer) = capture_ring_with_frames(CAPTURE_RING_FRAMES);
        let mut frame = [0.0; FRAME_SAMPLES];
        for _ in 0..CAPTURE_RING_FRAMES {
            assert!(producer.try_push(&frame).is_ok());
        }
        for i in 1..=CAPTURE_RING_FRAMES {
            assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
            assert_eq!(
                clock
                    .finish_frame(&consumer, later(start, 80 * i as u64))
                    .map(|stamp| stamp.unix_ms),
                Some(start.unix_ms)
            );
        }
        assert!(producer.try_push(&[0.4; 2 * FRAME_SAMPLES]).is_ok());
        for ms in [4_000, 4_080] {
            assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
            assert!(clock.finish_frame(&consumer, later(start, ms)).is_none());
        }
        assert!(producer.try_push(&frame).is_ok());
        assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
        assert!(clock.finish_frame(&consumer, later(start, 4_160)).is_some());
    }

    #[test]
    fn hf76_onset_only_ignores_notifications_with_a_proven_same_generation() {
        let absent = AmbientDemand::default();
        let active = AmbientDemand::for_test(1);
        let renewed = AmbientDemand::for_test(2);
        for (before, after, stable) in [
            (active, active, true),
            (active, renewed, false),
            (active, absent, false),
            (absent, active, false),
            (absent, absent, false),
        ] {
            let (tx, rx) = watch::channel(before);
            let clock = AmbientClock::new(rx);
            assert!(clock.onset_demand_stable());
            tx.send_replace(after);
            assert_eq!(clock.onset_demand_stable(), stable);
            assert!(matches!(clock.demand.has_changed(), Ok(true)));
            drop(tx);
            assert!(!clock.onset_demand_stable());
        }
    }

    #[test]
    fn ambient_clock_jump_and_loss_break_the_chain_but_not_a_retried_write() {
        let (_, demand) = watch::channel(AmbientDemand::default());
        let mut clock = AmbientClock::new(demand);
        let start = clock.bounds[0].1;
        let (mut producer, mut consumer) = capture_ring_with_frames(1);
        let mut frame = [0.1; FRAME_SAMPLES];
        assert!(producer.try_push(&frame).is_ok());
        assert_eq!(producer.try_push(&frame), Err(crate::ring::PushError::Full));
        assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
        assert!(matches!(consumer.discard_if_discontinuous(), Ok(None)));
        assert!(producer.try_push(&frame).is_ok());
        assert!(clock.finish_frame(&consumer, later(start, 80)).is_some());
        assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
        assert!(clock.finish_frame(&consumer, later(start, 160)).is_some());
        assert!(producer.try_push(&frame).is_ok());
        producer.mark_discontinuity();
        assert!(matches!(
            consumer.discard_if_discontinuous(),
            Ok(Some(FRAME_SAMPLES))
        ));
        assert_eq!(consumer.pending_samples(), 0);
        clock.reset(&consumer, 0);
        assert!(producer.try_push(&frame).is_ok());
        assert_eq!(consumer.try_read(&mut frame), FRAME_SAMPLES);
        assert!(matches!(consumer.discard_if_discontinuous(), Ok(None)));
        assert!(clock.finish_frame(&consumer, later(start, 320)).is_some());
        let mut jump = later(start, 400);
        jump.unix_ms += 1_000;
        assert!(clock.finish_frame(&consumer, jump).is_none());
        assert!(clock.finish_frame(&consumer, later(start, 480)).is_none());
    }

    #[test]
    fn a_delayed_prefix_bounds_the_onset_and_never_survives_an_interruption() {
        let mut history = AmbientHistory::default();
        let start = AmbientStamp::now();
        let now = later(start, 900);
        assert_eq!(
            history.prefix_for_frame(Some(start), now),
            Some((0, start.unix_ms))
        );
        assert_eq!(
            history.prefix_for_frame(Some(now), now),
            Some((1, start.unix_ms + 80))
        );
        history.cap = Some((start.at, 1));
        assert_eq!(history.prefix_for_frame(None, now), None);
        assert!(history.cap.is_none());
        assert_eq!(
            history.prefix_for_frame(Some(now), now),
            Some((0, now.unix_ms))
        );
        let stale = later(now, 2_001);
        assert_eq!(
            history.prefix_for_frame(Some(stale), stale),
            Some((0, stale.unix_ms))
        );
    }

    #[test]
    fn matching_echo_advances_both_models_with_silence_before_the_next_frame() {
        // Model outputs depend on the previous frame. Filtering the result
        // after inference would still prime both detectors for a false hit.
        #[derive(Default)]
        struct Delayed(f32, usize);
        impl Delayed {
            fn score(&mut self, frame: &[f32]) -> f32 {
                assert_eq!(frame.len(), FRAME_SAMPLES);
                self.1 += 1;
                std::mem::replace(&mut self.0, frame_rms(frame))
            }
        }
        impl VadEngine for Delayed {
            fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
                Ok(self.score(frame))
            }
        }
        impl WakeEngine for Delayed {
            fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
                Ok(self.score(frame))
            }
        }
        let mut engines = (Delayed::default(), Delayed::default());
        let mut send =
            |level, echo| infer_frame(&mut engines, &[level; FRAME_SAMPLES], echo).unwrap();
        assert_eq!(send(1.0, true), (0.0, 0.0));
        assert_eq!(send(0.5, false), (0.0, 0.0));
        assert_eq!(send(0.0, false), (0.5, 0.5));
        let (vad, wake) = engines;
        assert_eq!((vad.1, wake.1), (3, 3));
    }

    #[tokio::test]
    async fn masked_echo_never_counts_as_raw_silence_or_corrupts_the_next_comparison() {
        let (mut tx, mut rx) = capture_ring_with_frames(1);
        let mut raw = [0.; FRAME_SAMPLES];
        let mut watchdog = SignalWatchdog::default();
        for i in 0..RUN_FRAMES * 2 {
            let echo = i < RUN_FRAMES;
            let level = if echo { 0.035 } else { 0. };
            assert!(tx.try_push(&[level; FRAME_SAMPLES]).is_ok());
            let (n, same) = rx.read_comparing(&mut raw, i > 0).await;
            assert_eq!(n, FRAME_SAMPLES);
            assert_eq!(same, i % RUN_FRAMES != 0);
            let result = watchdog.observe(&raw, same);
            assert_eq!(
                result,
                match i + 1 {
                    RUN_FRAMES => Some(FrozenSignal::Dc),
                    n if n == 2 * RUN_FRAMES => Some(FrozenSignal::Zeros),
                    _ => None,
                }
            );
            assert!(without_echo(&raw, echo).iter().all(|&s| s == 0.));
        }
    }

    #[test]
    fn only_during_local_output_a_weak_activation_needs_voice_from_the_same_stream() {
        let mut held = InterruptedSpeech::default();
        let first = Arc::new(());
        let other = Arc::new(());
        let now = Instant::now();
        assert!(held.permits_wake(None, 0.52, 0.10));
        assert!(held.permits_wake(Some(&first), 0.85, 0.10));
        assert!(held.permits_wake(Some(&first), 0.5747, 0.42));
        assert!(!held.permits_wake(Some(&first), 0.52, 0.19));
        held.track(Some(&first), false, now);
        held.observe(
            &[0.012; FRAME_SAMPLES],
            None,
            0.012,
            crate::barge_in::Evidence {
                speech: 0.86,
                floor: 0.002,
                ..Default::default()
            },
        );
        assert!(held.permits_wake(Some(&first), 0.5747, 0.11));
        assert!(!held.permits_wake(Some(&other), 0.5747, 0.11));
        held.observe(&[0.0; FRAME_SAMPLES], None, 0., Default::default());
        assert!(!held.paused.is_empty());
        assert!(!held.permits_wake(Some(&first), 0.5747, 0.11));
        held.track(Some(&other), false, now);
        assert!(held.paused.is_empty());
    }

    #[test]
    fn coincident_wake_needs_three_voices_one_gap_and_a_matching_stop() {
        let now = Instant::now();
        let stream = Arc::new(());
        let other = Arc::new(());
        let voice = Evidence {
            speech: 0.85,
            floor: 0.002,
            ..Default::default()
        };
        let trigger = Evidence {
            wake: true,
            ..voice
        };
        let weak = Evidence {
            speech: 0.85_f32.next_down(),
            ..trigger
        };
        let absent = Evidence {
            speech: 0.,
            ..trigger
        };
        let echo = Evidence {
            echo: true,
            ..trigger
        };
        // A loud wake can be admitted without enough VAD for onset recovery.
        // Conversely, neither the pending run nor its silent placeholder
        // may lend voice to a marginal wake.
        for (prior, gaps, observed, stopped, proof, rms, expected) in [
            (2, 1, &stream, true, trigger, 0.004, 3),
            (2, 1, &stream, true, weak, 0.004, 0),
            (2, 1, &stream, true, absent, 0.004, 0),
            (2, 1, &stream, true, echo, 0.004, 0),
            (2, 1, &stream, true, trigger, 0.004_f32.next_down(), 0),
            (1, 1, &stream, true, trigger, 0.004, 0),
            (2, 2, &stream, true, trigger, 0.004, 0),
            (2, 1, &other, true, trigger, 0.004, 0),
            (2, 1, &stream, false, trigger, 0.004, 0),
        ] {
            let mut held = InterruptedSpeech::default();
            held.track(Some(&stream), false, now);
            for _ in 0..prior {
                held.observe(&[0.015; FRAME_SAMPLES], None, 0.015, voice);
            }
            for _ in 0..gaps {
                held.observe(&[-0.008; FRAME_SAMPLES], None, 0.008, Evidence::default());
            }
            assert!(!held.permits_wake(Some(observed), 0.75, 0.));
            assert!(held.permits_wake(Some(observed), 0.85, 0.));
            held.track(Some(observed), stopped, now);
            held.on_wake(stopped, rms, proof);
            assert!(held.paused.is_empty());
            assert_eq!(held.consecutive, 0);
            assert_eq!(held.frames.len(), expected);
            let mut rec = Recording::new(UtteranceKind::Command, 0.85);
            assert_eq!(held.prepend(&mut rec, 0), expected);
            assert_eq!(held.prepend(&mut rec, 0), 0);
            rec.append_stamped(&[rms; FRAME_SAMPLES], None);
            assert_eq!(rec.samples.len(), (expected + 1) * FRAME_SAMPLES);
            if expected != 0 {
                assert!(rec.samples[..2 * FRAME_SAMPLES].iter().all(|&x| x == 0.015));
                assert!(
                    rec.samples[2 * FRAME_SAMPLES..3 * FRAME_SAMPLES]
                        .iter()
                        .all(|&x| x == 0.)
                );
            }
        }
    }

    #[test]
    fn coincident_wake_with_one_voice_after_the_gap_cannot_reuse_a_failed_bridge() {
        let start = Instant::now();
        let stream = Arc::new(());
        let other = Arc::new(());
        let voice = Evidence {
            speech: 0.86,
            floor: 0.002,
            ..Default::default()
        };
        let wake = Evidence {
            wake: true,
            ..voice
        };
        for (observed, stopped, proof, rms, held_frames, appended) in [
            (&stream, true, wake, 0.004, 3, 3),
            (
                &stream,
                true,
                Evidence {
                    speech: 0.85_f32.next_down(),
                    ..wake
                },
                0.004,
                1,
                1,
            ),
            (&stream, true, Evidence { speech: 0., ..wake }, 0.004, 1, 1),
            (&stream, true, Evidence { echo: true, ..wake }, 0.004, 1, 1),
            (&stream, true, wake, 0.004_f32.next_down(), 1, 1),
            (&stream, false, wake, 0.004, 1, 0),
            (&other, true, wake, 0.004, 0, 0),
        ] {
            let mut held = InterruptedSpeech::default();
            held.track(Some(&stream), false, start);
            held.observe(&[0.018; FRAME_SAMPLES], None, 0.018, voice);
            held.observe(&[-0.03; FRAME_SAMPLES], None, 0.03, Evidence::default());
            held.observe(&[0.015; FRAME_SAMPLES], None, 0.015, voice);
            assert_eq!(
                (held.paused.len(), held.frames.len(), held.consecutive),
                (2, 1, 1)
            );
            held.track(Some(observed), stopped, start);
            held.on_wake(stopped, rms, proof);
            assert!(held.paused.is_empty());
            assert_eq!((held.frames.len(), held.consecutive), (held_frames, 0));
            let mut rec = Recording::new(UtteranceKind::Command, 0.9);
            assert_eq!(held.prepend(&mut rec, 0), appended);
            if appended == 1 {
                assert!(rec.samples.iter().all(|&x| x == 0.015));
            }
            // A new run cannot borrow the masked syllable of the first.
            held.track(Some(&stream), false, start);
            held.observe(&[0.019; FRAME_SAMPLES], None, 0.019, voice);
            assert!(held.paused.is_empty());
            assert_eq!(held.frames.len(), 1);
        }
    }

    #[test]
    fn coincident_wake_keeps_the_actual_start_and_cannot_repair_a_missing_stamp() {
        let start = AmbientStamp::now();
        let stream = Arc::new(());
        let voice = Evidence {
            speech: 0.86,
            floor: 0.002,
            ..Default::default()
        };
        for missing in [None, Some(0), Some(1), Some(2), Some(3)] {
            let origin = |index| {
                (missing != Some(index)).then_some(FrameOrigin {
                    index,
                    bound: later(start, index * 80),
                    channels: Some(channel_comparison::Frame::default()),
                })
            };
            let mut held = InterruptedSpeech::default();
            held.track(Some(&stream), false, start.at);
            held.observe(&[0.051; FRAME_SAMPLES], origin(0), 0.051, voice);
            held.observe(
                &[-0.008; FRAME_SAMPLES],
                origin(1),
                0.008,
                Evidence::default(),
            );
            held.observe(&[0.016; FRAME_SAMPLES], origin(2), 0.016, voice);
            let wake = later(start, 240);
            held.track(Some(&stream), true, wake.at);
            held.on_wake(
                true,
                0.017,
                Evidence {
                    wake: true,
                    ..voice
                },
            );
            let mut rec = Recording::new(UtteranceKind::Command, 0.75);
            rec.time = wake.unix_ms;
            assert_eq!(held.prepend(&mut rec, 0), 3);
            assert!(rec.samples[..FRAME_SAMPLES].iter().all(|&x| x == 0.051));
            assert!(
                rec.samples[FRAME_SAMPLES..2 * FRAME_SAMPLES]
                    .iter()
                    .all(|&x| x == 0.)
            );
            assert!(rec.samples[2 * FRAME_SAMPLES..].iter().all(|&x| x == 0.016));
            rec.onset_samples = 3 * FRAME_SAMPLES;
            rec.append_stamped(&[0.017; FRAME_SAMPLES], origin(3));
            assert_eq!(
                rec.audio_start_bound(later(start, 320)),
                if missing.is_some() {
                    0
                } else {
                    start.source_bound_ms
                }
            );
            assert_eq!(rec.decision_rms(), 0.017);
            assert!(rec.channels.is_none());
            assert!(!rec.uncontested_wake);
        }
    }

    #[test]
    fn interruption_audio_cannot_outlive_its_sample_clock_in_a_burst() {
        let now = Instant::now();
        let stream = Arc::new(());
        for elapsed in [11, 12, 13] {
            let mut held = InterruptedSpeech::default();
            held.track(Some(&stream), true, now);
            held.push(&[0.021; FRAME_SAMPLES], None);
            // A backlog can deliver over 960 ms of audio in a few milliseconds.
            // The last of these frames is the incoming wake itself.
            for _ in 0..elapsed {
                held.track(None, false, now);
            }
            let mut recording = Recording::new(UtteranceKind::Command, 0.8);
            assert_eq!(
                held.prepend(&mut recording, elapsed - 1),
                usize::from(elapsed < 12),
                "post-stop audio frames = {elapsed}"
            );
        }
    }

    #[test]
    fn interruption_audio_is_bounded_and_expires_on_no_stop_echo_age_or_replacement() {
        let now = Instant::now();
        let first = Arc::new(());
        let other = Arc::new(());
        for (mode, expected) in [(0, 8), (1, 0), (2, 0), (3, 0), (4, 0), (5, 1)] {
            let mut held = InterruptedSpeech::default();
            let mut recording = Recording::new(UtteranceKind::Command, 0.8);
            held.track(Some(&first), false, now);
            for _ in 0..30 {
                held.push(&[0.008; FRAME_SAMPLES], None);
            }
            assert_eq!(held.frames.len(), 8);
            held.track(Some(&first), mode != 1, now);
            match mode {
                1 => held.track(None, false, now),
                2 => held.observe(
                    &[0.; FRAME_SAMPLES],
                    None,
                    0.,
                    crate::barge_in::Evidence {
                        echo: true,
                        ..Default::default()
                    },
                ),
                3 => held.track(None, false, now + InterruptedSpeech::LIFETIME),
                4 => held.track(Some(&other), true, now),
                _ => held.track(None, false, now + Duration::from_millis(40)),
            }
            assert_eq!(
                held.prepend(&mut recording, if mode == 5 { 14 } else { 0 }),
                expected
            );
            assert_eq!(recording.samples.len(), expected * FRAME_SAMPLES);
            assert_eq!(held.prepend(&mut recording, 0), 0);
        }
    }

    #[test]
    fn command_diagnostics_include_the_onset_and_never_change_the_sample_payload() {
        let mut r = Recording::new(UtteranceKind::Command, 0.82);
        assert_eq!(r.command_levels(), None);
        r.endpoint = Some(EndpointTelemetry {
            level_threshold: 0.01,
            ..Default::default()
        });
        r.onset_samples = FRAME_SAMPLES;
        r.samples = vec![0.002; FRAME_SAMPLES * 4];
        r.samples[FRAME_SAMPLES..FRAME_SAMPLES * 2].fill(0.05);
        r.samples[FRAME_SAMPLES] = -0.99;
        r.samples[FRAME_SAMPLES + 1] = 1.0;
        let before = r.samples.clone();
        assert_eq!(r.command_levels(), Some((80, 160, 2)));
        r.kind = UtteranceKind::RecoveredCommand;
        assert_eq!(r.command_levels(), Some((80, 160, 2)));
        for kind in [UtteranceKind::Ambient, UtteranceKind::FollowUp] {
            r.kind = kind;
            assert_eq!(r.command_levels(), None);
        }
        assert_eq!(r.samples, before);
        r.kind = UtteranceKind::Command;
        r.samples.fill(0.03);
        assert_eq!(r.command_levels(), Some((0, 0, 0)));
        r.samples.fill(0.0);
        assert_eq!(r.command_levels(), Some((320, 320, 0)));
    }

    #[test]
    fn command_diagnostics_require_valid_threshold_and_whole_windows() {
        const WINDOW: usize = SAMPLE_RATE as usize / 50;
        let mut r = Recording::new(UtteranceKind::Command, 0.82);
        r.samples = vec![0.0; 2 * WINDOW + 1];
        r.samples[WINDOW] = 0.99;
        for level_threshold in [f32::NAN, f32::INFINITY, 0.0, -0.1] {
            r.endpoint = Some(EndpointTelemetry {
                level_threshold,
                ..Default::default()
            });
            assert_eq!(r.command_levels(), None);
        }
        r.endpoint = Some(EndpointTelemetry {
            level_threshold: 0.01,
            ..Default::default()
        });
        assert_eq!(r.command_levels(), Some((20, 20, 1)));
        r.samples.truncate(WINDOW - 1);
        assert_eq!(r.command_levels(), None);
    }

    fn onset_fixture(start: AmbientStamp, first: usize) -> VecDeque<PrerollFrame> {
        (0..WAKE_LOOKBACK_FRAMES)
            .map(|i| {
                (
                    [if i < first { 0. } else { 0.04 }; FRAME_SAMPLES],
                    i >= first,
                    Some(FrameOrigin {
                        channels: None,
                        index: i as u64,
                        bound: later(start, i as u64 * 80),
                    }),
                )
            })
            .collect()
    }

    #[test]
    fn longest_prefix_cannot_stack_with_barge_in_and_preserves_the_original_bound() {
        let start = AmbientStamp::now();
        let history = onset_fixture(start, 2);
        assert_eq!(wake_preroll_start(&history, false, 0.002), 0);
        assert_eq!(wake_preroll_start(&history, true, 0.002), 9);
        let mut r = Recording::new(UtteranceKind::Command, 0.65);
        r.time = later(start, 24 * 80).unix_ms;
        let mut held = InterruptedSpeech::default();
        let stream = Arc::new(());
        held.track(Some(&stream), false, start.at);
        for _ in 0..5 {
            held.push(&[0.7; FRAME_SAMPLES], None);
        }
        held.track(Some(&stream), true, start.at);
        assert_eq!(held.prepend(&mut r, history.len()), 0);
        for (pcm, _, origin) in &history {
            r.append_stamped(pcm, *origin);
        }
        for index in 24..=87 {
            let n = if index == 87 {
                FRAME_SAMPLES / 2
            } else {
                FRAME_SAMPLES
            };
            r.append_stamped(
                &[0.04; FRAME_SAMPLES][..n],
                Some(FrameOrigin {
                    channels: None,
                    index,
                    bound: later(start, index * 80),
                }),
            );
        }
        assert_eq!(r.samples.len(), 7 * SAMPLE_RATE as usize);
        assert_eq!(r.audio_start_bound(later(start, 7000)), start.unix_ms);
        assert!(!r.samples.contains(&0.7));
    }

    #[test]
    fn a_late_hit_competes_with_recent_sustained_speech_but_not_spikes_or_extra_context() {
        let start = AmbientStamp::now();
        let mut h = onset_fixture(start, 4);
        h[6].0.fill(0.8);
        h[7].0.fill(0.8);
        h[19].0.fill(0.9);
        h[21].0.fill(0.068);
        h[22].0.fill(0.054);
        h[23].1 = false;
        let start_index = wake_preroll_start(&h, false, 0.002);
        let level = late_voice_level(&h, start_index, true);
        assert_eq!(late_voice_level(&h, start_index, false), 0.);
        assert_eq!(
            late_voice_level(&h, WAKE_ONSET_FRAMES + MAX_QUIET_PREFIX, true),
            0.
        );
        let mut on_time = onset_fixture(start, 11);
        on_time[20].0.fill(0.8);
        on_time[21].0.fill(0.8);
        assert_eq!(
            late_voice_level(&on_time, wake_preroll_start(&on_time, false, 0.002), true),
            0.
        );
        assert_eq!(level, 0.054);
        let arbiter = WakeArbiter::default();
        let peer = arbiter.begin("hall", start.at, 0.69, 0.027);
        let local = arbiter.begin("escritorio", start.at, 0.56, 0.001_f32.max(level));
        assert!(matches!(
            peer.finish(0.017, start.at),
            ArbitrationOutcome::Yielded { .. }
        ));
        assert_eq!(local.finish(0.018, start.at), ArbitrationOutcome::Won);
        h[22].1 = false;
        assert_eq!(recent_voice_level(&h), 0.04);
        h[21].1 = false;
        assert_eq!(recent_voice_level(&h), 0.);
    }

    #[test]
    fn missing_stamps_cannot_let_spent_pcm_enter_a_secondary() {
        let mut history = onset_fixture(AmbientStamp::now(), 6);
        let secondary = SecondaryWake {
            submitted_through: Some(5),
            ..Default::default()
        };
        assert_eq!(secondary.fresh_prefix_start(&history, 0.002), Some(6));
        for i in 0..history.len() {
            let saved = history[i].2.take();
            assert_eq!(
                secondary.fresh_prefix_start(&history, 0.002),
                None,
                "missing {i}"
            );
            history[i].2 = saved;
        }
        for (_, _, stamp) in history.range_mut(..6) {
            *stamp = None;
        }
        assert_eq!(secondary.fresh_prefix_start(&history, 0.002), None);
    }

    #[test]
    fn only_an_exact_published_secondary_retires_its_own_introduction() {
        let mut guard = PrefixGuard::default();
        for pos in 1..=48 {
            guard.push(matches!(pos, 1..=12 | 25..=48), 0.04);
        }
        let delivered = SecondaryDelivery::default();
        for (submitted, published, veto) in [
            (None, 20, true),
            (Some(20), 0, true),
            (Some(20), 19, true),
            (Some(20), 20, false),
            (Some(20), 21, true),
            (Some(6), 6, true),   // More than one clause was omitted.
            (Some(25), 25, true), // Overlaps the new prefix.
            (Some(49), 49, true),
        ] {
            let mut clip = Recording::new(UtteranceKind::MultiRateWake, 0.8);
            clip.secondary_prefix(guard, 24, 49, submitted);
            assert!(clip.leading_speech_cut);
            delivered.0.store(published, Ordering::Release);
            clip.confirm_secondary_prefix(&delivered);
            assert_eq!(clip.leading_speech_cut, veto, "{submitted:?}, {published}");
        }
    }

    #[test]
    fn only_a_fully_retired_secondary_lets_a_primary_reuse_fresh_evidence() {
        let delivered = SecondaryDelivery::default();
        let mut guard = PrefixGuard::default();
        let mut frames = VecDeque::new();
        const W: u64 = 200;
        // Freeze the 24-frame PCM ring plus all 36 earlier guard marks.
        // Acknowledgements are inclusive and W itself is not in the ring.
        for through in (0..=W + 1).chain([u64::MAX]) {
            delivered.0.store(through, Ordering::Release);
            assert_eq!(delivered.can_observe(W, false), through < W);
            assert_eq!(delivered.can_observe(W, true), through == 0);
            assert_eq!(delivered.0.load(Ordering::Acquire), through);
            let (_, independent) = delivered.consume_before(
                W,
                &mut frames,
                &mut guard,
                &mut SecondaryHorizon::default(),
            );
            assert_eq!(independent, through < W - 60, "through={through}");
            assert!(delivered.can_observe(W, true));
        }
        // Verification of a more recent submission completes after W was
        // observed. Its receipt must still veto the extension at claim time.
        delivered.0.store(W - 100, Ordering::Release);
        assert!(delivered.can_observe(W, false));
        let mut horizon = SecondaryHorizon::default();
        delivered.0.store(W - 24, Ordering::Release);
        for frame in W..=W + 44 {
            let (_, independent) =
                delivered.consume_before(frame, &mut frames, &mut guard, &mut horizon);
            assert_eq!(independent, frame > W + 36);
            assert_eq!(delivered.0.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn delivery_cut_keeps_every_new_frame_even_without_review_stamps() {
        let delivered = SecondaryDelivery::default();
        // Frame 100 is under inference. The history ends at 99, so an
        // acknowledgement through 99 removes all of it and through 98
        // leaves exactly the first frame of the new utterance.
        for newer in 0..=WAKE_LOOKBACK_FRAMES + 1 {
            let mut history = onset_fixture(AmbientStamp::now(), 0);
            let mut guard = PrefixGuard::default();
            for (i, (pcm, _, stamp)) in history.iter_mut().enumerate() {
                pcm.fill((i + 1) as f32 / 32.);
                *stamp = None;
                guard.push(true, pcm[0]);
            }
            let markers: Vec<_> = history.iter().map(|(pcm, _, _)| pcm[0]).collect();
            delivered.0.store(99 - newer as u64, Ordering::Release);
            delivered.consume_before(
                100,
                &mut history,
                &mut guard,
                &mut SecondaryHorizon::default(),
            );
            let start = markers.len().saturating_sub(newer);
            assert_eq!(history.len(), markers.len() - start);
            assert!(
                history
                    .iter()
                    .map(|(pcm, _, _)| pcm[0])
                    .eq(markers[start..].iter().copied())
            );
            // A consumed acknowledgement cannot affect a later primary.
            assert_eq!(delivered.0.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn an_unstamped_primary_keeps_local_tail_evidence_but_never_crosses_a_capture_gap() {
        for (receipt, gap) in [(0, false), (9, false), (9, true)] {
            let mut history = VecDeque::new();
            let mut guard = PrefixGuard::default();
            // Four audible frames at the old endpoint, then 15 quiet
            // frames. The last trial starts afresh after a capture loss.
            for index in (if gap { 10 } else { 1 })..=24 {
                let voiced = (6..=9).contains(&index);
                let level = if voiced { 0.012 } else { 0.001 };
                history.push_back(([level; FRAME_SAMPLES], voiced, None));
                guard.push(voiced, level);
            }
            let delivered = SecondaryDelivery::default();
            delivered.0.store(receipt, Ordering::Release);
            let (tail, _) = delivered.consume_before(
                25,
                &mut history,
                &mut guard,
                &mut SecondaryHorizon::default(),
            );
            assert_eq!(history.len(), if receipt == 0 { 24 } else { 15 });
            assert_eq!(guard.clipped_speech(15), receipt == 0);
            assert_eq!(tail.clipped_tail(15), receipt == 9 && !gap);
            assert_eq!(delivered.0.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn a_previous_verifier_can_supply_quiet_context_but_no_speech_or_priority() {
        let mut history = onset_fixture(AmbientStamp::now(), 6);
        let mut secondary = SecondaryWake::default();
        assert_eq!(secondary.fresh_prefix_start(&history, 0.002), Some(0));
        secondary.submitted_through = Some(5);
        assert_eq!(secondary.fresh_prefix_start(&history, 0.002), Some(6));
        secondary.submitted_through = Some(6);
        assert_eq!(secondary.fresh_prefix_start(&history, 0.002), None);
        secondary.submitted_through = Some(23);
        assert_eq!(secondary.update(true, Some(0.9), 0.4, &history), None);
        assert!(secondary.pending.is_none());
        // Older samples cannot reduce the wait for the primary detector.
        history = onset_fixture(AmbientStamp::now(), 0);
        secondary.submitted_through = Some(13);
        assert_eq!(secondary.update(true, Some(0.9), 0.4, &history), None);
        assert_eq!(secondary.pending, Some((8, 0.9)));
    }

    #[test]
    fn multi_rate_wake_requires_recent_contiguous_independent_speech() {
        let start = AmbientStamp::now();
        let h = onset_fixture(start, 6);
        assert!(independent_onset(&h, 0.002));
        assert!(!independent_onset(&onset_fixture(start, 3), 0.002));
        assert!(!independent_onset(&onset_fixture(start, 21), 0.002));
        let mut noise = h.clone();
        for (pcm, _, _) in &mut noise {
            pcm.fill(0.001);
        }
        assert!(!independent_onset(&noise, 0.002));
        for index in 0..h.len() {
            let mut gap = h.clone();
            gap[index].2 = None;
            assert!(!independent_onset(&gap, 0.002));
        }
        let mut ended = h.clone();
        for (_, v, _) in ended.range_mut(19..) {
            *v = false;
        }
        assert!(!independent_onset(&ended, 0.002));
        let mut pending = SecondaryWake::default();
        for cancel in [None, Some(0.9), Some(f32::NAN)] {
            assert_eq!(pending.update(true, Some(0.55), 0.4, &h), None);
            assert_eq!(pending.update(false, cancel, 0.4, &h), None);
            for _ in 0..12 {
                assert_eq!(pending.update(true, Some(0.549), 0.4, &h), None);
            }
        }
        for _ in 0..12 {
            assert_eq!(pending.update(true, Some(0.6), 0.7, &h), None);
        }
        assert_eq!(pending.update(true, Some(0.7), 0.7, &h), None);
        assert_eq!(pending.update(true, Some(0.8), 0.7, &h), None);
        assert_eq!(pending.update(true, Some(0.), 0.7, &h), None);
        assert_eq!(pending.update(true, Some(0.), 0.7, &h), Some(0.8));
    }

    #[test]
    fn no_extended_onset_across_missing_frames_or_clock_changes() {
        let start = AmbientStamp::now();
        for loss in [0, 1, 3, 8, 9, 23] {
            let mut history = onset_fixture(start, 2);
            history[loss].2 = None;
            assert_eq!(wake_preroll_start(&history, false, 0.002), 9);
            let mut r = Recording::new(UtteranceKind::Command, 0.7);
            r.time = later(start, 1920).unix_ms;
            for (pcm, _, stamp) in &history {
                r.append_stamped(pcm, *stamp);
            }
            assert_eq!(r.audio_start_bound(later(start, 2020)), 0);
            assert_eq!(r.samples.len(), 24 * FRAME_SAMPLES);
            history[loss].2 = Some(FrameOrigin {
                channels: None,
                index: 1000,
                bound: later(start, loss as u64 * 80),
            });
            assert_eq!(wake_preroll_start(&history, false, 0.002), 9);
            let mut skew = later(start, loss as u64 * 80);
            skew.unix_ms += 200;
            history[loss].2 = Some(FrameOrigin {
                channels: None,
                index: loss as u64,
                bound: skew,
            });
            assert_eq!(wake_preroll_start(&history, false, 0.002), 9);
        }
    }

    #[test]
    fn an_unverifiable_extension_keeps_the_ordinary_live_onset_only() {
        for missing in [3, 4, 7, 19, 23] {
            let start = AmbientStamp::now();
            let mut h = onset_fixture(start, 7);
            assert_eq!(wake_preroll_start(&h, false, 0.002), 3);
            h[missing].2 = None;
            let from = wake_preroll_start(&h, false, 0.002);
            assert_eq!(from, 4);
            let mut recording = Recording::new(UtteranceKind::Command, 0.6);
            recording.time = later(start, 1920).unix_ms;
            for (frame, _, stamp) in h.range(from..) {
                recording.append_stamped(frame, *stamp);
            }
            let expected = if missing < from {
                later(start, 320).unix_ms
            } else {
                0
            };
            assert_eq!(recording.audio_start_bound(later(start, 2000)), expected);
        }
    }

    #[test]
    fn energetic_bridge_needs_a_quiet_gap_and_four_adjacent_voice_frames() {
        let start = AmbientStamp::now();
        let mut h = onset_fixture(start, 8);
        h[7].0.fill(0.005);
        assert_eq!(wake_preroll_start(&h, false, 0.0006), 9);
        h[7].0.fill(0.012);
        assert_eq!(wake_preroll_start(&h, false, 0.005), 9);
        assert_eq!(wake_preroll_start(&h, false, 0.003), 3);
        h[6].0.fill(0.005);
        assert_eq!(wake_preroll_start(&h, false, 0.003), 3);
        assert_eq!(wake_preroll_start(&h, false, 0.002), 9);
        h[11].1 = false;
        assert_eq!(wake_preroll_start(&h, false, 0.003), 9);
        h[11].1 = true;
        h[8].1 = false;
        h[9].1 = false;
        assert_eq!(wake_preroll_start(&h, false, 0.003), 9);
        let mut background = onset_fixture(start, 6);
        for (pcm, _, _) in background.range_mut(..6) {
            pcm.fill(0.005);
        }
        assert_eq!(wake_preroll_start(&background, false, 0.001), 4);
    }

    #[test]
    fn extra_onset_never_survives_playback_or_decides_which_room_wins() {
        let stamp = AmbientStamp::now();
        let mut history: VecDeque<PrerollFrame> = (0..WAKE_HISTORY_FRAMES)
            .map(|i| {
                (
                    [if i < 2 {
                        0.0
                    } else if i < WAKE_ONSET_FRAMES {
                        1.0
                    } else {
                        0.02
                    }; FRAME_SAMPLES],
                    i >= 2,
                    Some(FrameOrigin {
                        channels: None,
                        index: i as u64,
                        bound: later(stamp, i as u64 * 80),
                    }),
                )
            })
            .collect();
        assert_eq!(wake_preroll_start(&history, false, 0.002), 0);
        assert_eq!(wake_preroll_start(&history, true, 0.002), WAKE_ONSET_FRAMES);
        let mut capture = Recording::new(UtteranceKind::Command, 0.83);
        capture.onset_samples = WAKE_ONSET_FRAMES * FRAME_SAMPLES;
        for (frame, _, _) in &history {
            capture.samples.extend_from_slice(frame);
        }
        let t = Instant::now();
        let arb = WakeArbiter::default();
        let steady = arb.begin("living", t, 0.71, 0.08);
        let quiet = arb.begin("hall", t, 0.83, 0.02);
        assert!(frame_rms(&capture.samples) > 0.08);
        let rms = capture.decision_rms();
        assert!((rms - 0.02).abs() < 0.0001);
        let (_, hold, _) = quiet.finish_or_wait(rms, t);
        assert_eq!(steady.finish(0.08, t), ArbitrationOutcome::Won);
        assert!(matches!(
            hold.and_then(|h| h.poll(t, false)),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
        history.pop_front();
        assert_eq!(
            wake_preroll_start(&history, false, 0.002),
            WAKE_ONSET_FRAMES - 1
        );
    }
}
