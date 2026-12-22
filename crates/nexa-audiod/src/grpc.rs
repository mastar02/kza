//! Portable AudioService with injected amplifier and playback adapters.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nexa_proto::v1::audio_service_server::AudioService as AudioServiceRpc;
use nexa_proto::v1::{
    ActorContext, AudioUtterance, CancelPlaybackRequest, CaptureControlStatus, CommandTailResult,
    Empty, ForgetCarriedOwnersRequest, ForgetCarriedOwnersResponse, HealthResponse, HealthState,
    MicCaptureState, MicrophoneRoomStatus, MicrophonesSnapshot, Permission, PlayAudioChunk,
    PlayAudioReceipt, PrivateWakeCoverage, Role, SetCaptureMuteRequest, SetZoneVolumeRequest,
    SubscribeUtterancesRequest, UtteranceKind, WaitForCommandTailRequest, WakeCounters, ZoneState,
    ZonesSnapshot,
};
use tokio::sync::{Mutex as AsyncMutex, broadcast, watch};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use tokio_stream::{Stream, StreamExt};
use tonic::{Request, Response, Status, Streaming};

use crate::arbiter::QuietProof;
use crate::barge_in::{BargeIn, Evidence};
use crate::capture_seal::{
    CaptureError, CapturePhase, SharedCapture, change_capture, running_epoch,
};
use crate::command_tail::CommandTails;
use crate::dsp::{frame_duration, frame_rms};
use crate::echo::{EchoReference, EchoWriter};
use crate::ma1260::{Command, CommandFrame, LAST_ZONE, percent_to_step, step_to_percent};
use crate::output_watchdog::{OutputMonitor, OutputWatchdog};
use crate::signal_watchdog::FrozenSignal;
use crate::traits::{
    AmpTransport, AudioError, CaptureCounters, PlaybackOutput, PlaybackSession, PlaybackSpec,
};
use crate::wake_drop::WakeDrop;

mod microphone_frames;
use microphone_frames::MicrophoneFrames;

const PLAYBACK_SAMPLE_RATE: u32 = 24_000;
const UTTERANCE_QUEUE: usize = 64;
const PLAYBACK_OPEN_RETRY: Duration = Duration::from_millis(120);

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AmbientDemand {
    subscribers: usize,
    generation: u64,
}

impl AmbientDemand {
    #[cfg(test)]
    pub(crate) fn for_test(generation: u64) -> Self {
        Self {
            subscribers: 1,
            generation,
        }
    }

    pub(crate) fn generation(self) -> Option<u64> {
        (self.subscribers != 0).then_some(self.generation)
    }
}

struct AmbientSubscription(watch::Sender<AmbientDemand>);

impl Drop for AmbientSubscription {
    fn drop(&mut self) {
        self.0.send_modify(|demand| demand.subscribers -= 1);
    }
}

#[derive(Debug)]
struct Zone {
    room_id: String,
    amp_zone: u8,
    volume: AsyncMutex<ZoneState>,
    output: Mutex<OutputHealth>,
    watchdog: Arc<OutputWatchdog>,
}

#[derive(Debug, Default)]
struct OutputHealth {
    failures: u64,
    open_retries: u64,
    last_failure: u64,
    last_success: u64,
    degraded: bool,
}

impl OutputHealth {
    fn record(&mut self, completed: bool) {
        self.degraded = !completed;
        if completed {
            self.last_success = crate::runtime::unix_ms();
        } else {
            self.failures = self.failures.saturating_add(1);
            self.last_failure = crate::runtime::unix_ms();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopReason {
    Cancelled,
    BargeIn,
}

/// Captured before inference. The opaque identity cannot be reused by the
/// next stream, even if a client reuses the zone, token or public playback ID.
pub(crate) struct PlaybackFrame {
    pub identity: Arc<()>,
    pub reference: Option<EchoReference>,
}

struct ActivePlayback {
    identity: Arc<()>,
    echo: Option<EchoWriter>,
    log_id: String,
    token: String,
    stop: watch::Sender<Option<StopReason>>,
    speaking: bool,
    capture_epoch: Option<u64>,
    detector: BargeIn,
}

impl ActivePlayback {
    fn snapshot(&self) -> PlaybackFrame {
        PlaybackFrame {
            identity: Arc::clone(&self.identity),
            reference: self.echo.as_ref().map(EchoWriter::snapshot),
        }
    }

    fn begin_packet(&mut self, packet: &[f32]) -> bool {
        // A ready write can finish without yielding to the stop branch.
        if self.stop.borrow().is_some() {
            return false;
        }
        self.speaking = true;
        if let Some(writer) = self.echo.as_mut() {
            writer.push(packet);
        }
        true
    }

    fn stop(&mut self, reason: StopReason) -> bool {
        // Drop the writer before reporting silence, even if the output task
        // has not retired. Normal drain or RPC cancellation drops it with
        // the slot under the same registry lock.
        self.echo = None;
        self.stop.send_if_modified(|state| {
            if state.is_some() {
                return false;
            }
            *state = Some(reason);
            true
        })
    }
}

type PlaybackRegistry = Mutex<BTreeMap<String, ActivePlayback>>;

struct PlaybackSlot<'a> {
    registry: &'a PlaybackRegistry,
    zone_id: Option<&'a str>,
}

impl PlaybackSlot<'_> {
    #[allow(clippy::result_large_err)]
    fn retire(mut self) -> Result<Option<StopReason>, Status> {
        let mut active = lock(self.registry)?;
        let playback = self
            .zone_id
            .take()
            .and_then(|id| active.remove(id))
            .ok_or_else(|| Status::internal("playback slot disappeared"))?;
        Ok(*playback.stop.borrow())
    }
}

impl Drop for PlaybackSlot<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.zone_id {
            match self.registry.lock() {
                Ok(mut active) => {
                    active.remove(id);
                }
                Err(error) => tracing::warn!(zone_id = id, %error, "playback slot cleanup failed"),
            }
        }
    }
}

#[derive(Default)]
struct AudioDiagnostics {
    utterances_published: AtomicU64,
    utterances_dropped: AtomicU64,
    utterances_lagged: AtomicU64,
    playbacks_failed: AtomicU64,
    watchdog_reboots: AtomicU64,
    capture_zero_runs: AtomicU64,
    capture_dc_runs: AtomicU64,
    capture_repeated_runs: AtomicU64,
    capture_clipping_runs: AtomicU64,
    capture: Arc<CaptureCounters>,
}

pub(crate) enum WakeEvent {
    PlaybackBlockedFrame,
    Detected,
    NoSpeech,
    Incomplete,
    Yielded,
    Selected,
    Recovered,
    Published,
}

struct PlaybackTrace<'a> {
    diagnostics: &'a AudioDiagnostics,
    output: &'a Mutex<OutputHealth>,
    spec: &'a PlaybackSpec,
    id: String,
    card: String,
    started: Instant,
    first_audio: Option<Instant>,
    stop_reason: Option<StopReason>,
    completed: bool,
    error: Option<String>,
}

impl PlaybackTrace<'_> {
    fn ttfa_ms(&self) -> u32 {
        self.first_audio
            .map_or(0, |first| millis_u32(first.duration_since(self.started)))
    }

    fn adapter_error(&mut self, operation: &str, error: AudioError) -> Status {
        self.output
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record(false);
        self.error = Some(format!("{operation}: {}", error.cause()));
        audio_status(error)
    }
}

impl Drop for PlaybackTrace<'_> {
    fn drop(&mut self) {
        let PlaybackSpec {
            zone_id,
            sample_rate,
            ..
        } = self.spec;
        let ttfa_ms = self.ttfa_ms();
        let total_ms = millis_u32(self.started.elapsed());
        let playback_id = &self.id;
        let card = &self.card;
        if let Some(error) = &self.error {
            self.diagnostics.playbacks_failed.fetch_add(1, Relaxed);
            tracing::warn!(%zone_id, %playback_id, %card, sample_rate, ttfa_ms, total_ms, %error, "playback error");
        } else if self.completed {
            tracing::info!(%zone_id, %playback_id, %card, sample_rate, ttfa_ms, total_ms, "playback complete");
        } else {
            let reason = match self.stop_reason {
                Some(StopReason::BargeIn) => "barge_in",
                Some(StopReason::Cancelled) => "requested",
                None => "rpc_dropped",
            };
            tracing::info!(%zone_id, %playback_id, %card, sample_rate, ttfa_ms, total_ms, reason, "playback cancelled");
        }
    }
}

fn playback_log_id(request_id: &str, token: &str) -> String {
    // The brain can reuse the playback ID as its cancellation capability.
    // Unknown client formats can also contain arbitrary text.
    if request_id != token
        && let Ok(id) = uuid::Uuid::parse_str(request_id)
    {
        return id.to_string();
    }
    uuid::Uuid::new_v4().to_string()
}

pub struct AudioService<A, P> {
    capture: SharedCapture,
    capture_status: watch::Receiver<CaptureControlStatus>,
    pub(crate) command_tails: CommandTails,
    amp: A,
    output: P,
    zones: BTreeMap<String, Zone>,
    microphones: Mutex<MicrophonesSnapshot>,
    playbacks: PlaybackRegistry,
    utterances: broadcast::Sender<AudioUtterance>,
    ambient_utterances: broadcast::Sender<AudioUtterance>,
    ambient_demand: watch::Sender<AmbientDemand>,
    pub(crate) paired: Option<crate::paired::Hub>,
    diagnostics: Arc<AudioDiagnostics>,
    started: Instant,
    barge_in_enabled: bool,
}

impl<A, P> fmt::Debug for AudioService<A, P> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AudioService")
            .field("zone_count", &self.zones.len())
            .finish_non_exhaustive()
    }
}

#[allow(clippy::result_large_err)] // Tonic's public error type carries gRPC metadata.
impl<A: AmpTransport, P: PlaybackOutput> AudioService<A, P> {
    pub fn new(
        capture: SharedCapture,
        amp: A,
        output: P,
        zones: impl IntoIterator<Item = ZoneState>,
    ) -> Result<Self, Status> {
        let mut configured = BTreeMap::new();
        let mut amplifier_zones = BTreeSet::new();
        for mut zone in zones {
            let amp_zone = u8::try_from(zone.ma1260_zone)
                .ok()
                .filter(|zone| (1..=LAST_ZONE).contains(zone))
                .ok_or_else(|| Status::invalid_argument("invalid amplifier zone"))?;
            if zone.zone_id.is_empty()
                || zone.room_id.is_empty()
                || zone.volume_pct > 100
                || configured.contains_key(&zone.zone_id)
            {
                return Err(Status::invalid_argument("invalid or duplicate audio zone"));
            }
            if !amplifier_zones.insert(amp_zone) {
                return Err(Status::invalid_argument("duplicate amplifier zone mapping"));
            }
            zone.speaking = false;
            configured.insert(
                zone.zone_id.clone(),
                Zone {
                    room_id: zone.room_id.clone(),
                    amp_zone,
                    volume: AsyncMutex::new(zone),
                    output: Mutex::default(),
                    watchdog: Arc::default(),
                },
            );
        }
        let capture_status = lock(&capture)?.watch_status();
        Ok(Self {
            capture,
            capture_status,
            command_tails: CommandTails::default(),
            amp,
            output,
            zones: configured,
            microphones: Mutex::new(MicrophonesSnapshot {
                stale: true,
                ..MicrophonesSnapshot::default()
            }),
            playbacks: Mutex::default(),
            utterances: broadcast::channel(UTTERANCE_QUEUE).0,
            ambient_utterances: broadcast::channel(UTTERANCE_QUEUE).0,
            ambient_demand: watch::Sender::default(),
            paired: None,
            diagnostics: Arc::default(),
            started: Instant::now(),
            barge_in_enabled: true,
        })
    }

    pub fn with_barge_in(mut self, enabled: bool) -> Self {
        self.barge_in_enabled = enabled;
        self
    }

    /// Install the transport only for an opted-in real daemon. This
    /// never grants access to a frame: each grant also needs the private
    /// session, a live subscription and the current ingress epoch.
    pub fn with_private_comparison(mut self, enabled: bool) -> Self {
        self.paired = enabled.then(crate::paired::Hub::default);
        self
    }

    /// Only a real private transport can host this optional CPU comparison.
    /// This does not open a session, create a subscriber or load a model.
    #[cfg(all(target_os = "linux", feature = "hardware"))]
    pub fn with_private_peer_vad(mut self, path: std::path::PathBuf) -> Self {
        if let Some(hub) = self.paired.as_mut() {
            hub.with_peer_meter(path);
        }
        self
    }

    pub(crate) fn capture_status_receiver(&self) -> watch::Receiver<CaptureControlStatus> {
        self.capture_status.clone()
    }

    pub(crate) fn capture_controller(&self) -> SharedCapture {
        Arc::clone(&self.capture)
    }

    pub(crate) fn ambient_demand(&self) -> watch::Receiver<AmbientDemand> {
        self.ambient_demand.subscribe()
    }

    pub(crate) fn publish_for_demand(
        &self,
        generation: Option<u64>,
        mut utterance: AudioUtterance,
        totals: Option<crate::channel_comparison::Totals>,
        verified: Option<QuietProof>,
    ) -> Result<bool, Status> {
        let demand = self.ambient_demand.borrow();
        if generation.is_none() || demand.generation() != generation {
            if utterance.kind() == UtteranceKind::Ambient {
                return Ok(false);
            }
            // An expired comparison must not suppress the command.
            utterance.channels = None;
        } else if let (Some(hub), Some(pair)) = (&self.paired, totals) {
            hub.note(&utterance, pair);
        }
        self.publish_checked(utterance, verified)
    }

    pub(crate) fn capture_counters(&self) -> Arc<CaptureCounters> {
        Arc::clone(&self.diagnostics.capture)
    }

    pub(crate) fn record_watchdog_reboot(&self) {
        self.diagnostics.watchdog_reboots.fetch_add(1, Relaxed);
    }

    pub(crate) fn record_frozen_signal(&self, signal: FrozenSignal) {
        let count = match signal {
            FrozenSignal::Zeros => &self.diagnostics.capture_zero_runs,
            FrozenSignal::Dc => &self.diagnostics.capture_dc_runs,
            FrozenSignal::Repeated => &self.diagnostics.capture_repeated_runs,
        };
        count.fetch_add(1, Relaxed);
    }

    pub(crate) fn record_clipping_run(&self) {
        self.diagnostics.capture_clipping_runs.fetch_add(1, Relaxed);
    }

    // A capture-only room has no playback path to lock.
    pub(crate) fn firmware_slot(
        &self,
        zone: &str,
    ) -> Result<Option<tokio::sync::OwnedRwLockWriteGuard<()>>, tokio::sync::TryLockError> {
        self.zones
            .get(zone)
            .map(|zone| zone.watchdog.firmware_slot())
            .transpose()
    }

    pub(crate) fn after_failed_reboot(
        &self,
        zone: &str,
    ) -> Option<tokio::sync::OwnedRwLockWriteGuard<()>> {
        self.zones
            .get(zone)?
            .watchdog
            .after_failed_reboot(tokio::time::Instant::now())
    }

    pub(crate) fn output_monitor(
        &self,
        zone: &str,
        probe: Option<Arc<dyn crate::traits::DspProbe>>,
    ) -> Option<OutputMonitor> {
        let zone = self.zones.get(zone)?;
        Some(OutputMonitor::new(Arc::clone(&zone.watchdog), probe?))
    }

    pub(crate) fn drop_command(&self, room_id: &str, reason: WakeDrop) {
        // The journal must describe a registered microphone only. Release
        // the snapshot lock before tracing, including on a slow log sink.
        let counted = self.increment_wake(room_id, |counts| &mut counts.dropped);
        self.diagnostics.utterances_dropped.fetch_add(1, Relaxed);
        if counted {
            reason.report(room_id);
        } else {
            // Keep global-only drops visible without printing an unchecked
            // room name or passing them off as per-microphone increments.
            tracing::warn!(wake_drop_unattributed = true, "wake counter unavailable");
        }
    }

    pub(crate) fn record_wake(&self, room_id: &str, event: WakeEvent) {
        self.increment_wake(room_id, |counts| match event {
            WakeEvent::PlaybackBlockedFrame => &mut counts.playback_blocked_frames,
            WakeEvent::Detected => &mut counts.detected,
            WakeEvent::NoSpeech => &mut counts.no_speech,
            WakeEvent::Incomplete => &mut counts.incomplete,
            WakeEvent::Yielded => &mut counts.yielded,
            WakeEvent::Selected => &mut counts.selected,
            WakeEvent::Recovered => &mut counts.recovered,
            WakeEvent::Published => &mut counts.published,
        });
    }

    fn increment_wake(
        &self,
        room_id: &str,
        counter: impl FnOnce(&mut WakeCounters) -> &mut u64,
    ) -> bool {
        let Ok(mut snapshot) = lock(&self.microphones) else {
            return false;
        };
        let Some(mic) = snapshot
            .microphones
            .iter_mut()
            .find(|mic| mic.room_id == room_id)
        else {
            return false;
        };
        let count = counter(mic.wake.get_or_insert_default());
        *count = count.saturating_add(1);
        true
    }

    pub(crate) fn microphone_frames<'a>(&'a self, room_id: &'a str) -> MicrophoneFrames<'a> {
        MicrophoneFrames::new(&self.microphones, room_id)
    }

    pub(crate) fn update_microphone(&self, microphone: MicrophoneRoomStatus) -> Result<(), Status> {
        let mut snapshot = lock(&self.microphones)?;
        snapshot.observed_at_unix_ms = crate::runtime::unix_ms();
        snapshot.stale = false;
        if let Some(current) = snapshot
            .microphones
            .iter_mut()
            .find(|status| status.room_id == microphone.room_id)
        {
            // The capture loop refreshes connection state on every recovery.
            // Keep the independent wake totals across those updates.
            let wake = current.wake.take();
            *current = microphone;
            current.wake = wake.or(current.wake);
        } else {
            snapshot.microphones.push(microphone);
        }
        Ok(())
    }

    pub fn update_microphones(&self, microphones: Vec<MicrophoneRoomStatus>) -> Result<(), Status> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Status::internal("system clock precedes the Unix epoch"))?;
        *lock(&self.microphones)? = MicrophonesSnapshot {
            observed_at_unix_ms: u64::try_from(now.as_millis()).unwrap_or(u64::MAX),
            stale: false,
            stale_after_ms: 0,
            command_subscribers: None,
            microphones,
        };
        Ok(())
    }

    /// Compute age per room, so a healthy device cannot keep its neighbours fresh.
    fn microphone_snapshot(
        &self,
        capture: &CaptureControlStatus,
    ) -> Result<MicrophonesSnapshot, Status> {
        let mut snapshot = lock(&self.microphones)?.clone();
        let now = crate::runtime::unix_ms();
        snapshot.command_subscribers = Some(
            self.utterances
                .receiver_count()
                .try_into()
                .unwrap_or(u32::MAX),
        );
        snapshot.stale_after_ms =
            u64::try_from(crate::runtime::FRAME_TIMEOUT.as_millis()).unwrap_or(u64::MAX);
        for zone in self.zones.values() {
            if !snapshot
                .microphones
                .iter()
                .any(|mic| mic.room_id == zone.room_id)
            {
                snapshot.microphones.push(MicrophoneRoomStatus {
                    room_id: zone.room_id.clone(),
                    room_name: zone.room_id.clone(),
                    state: MicCaptureState::Waiting as i32,
                    ..Default::default()
                });
            }
        }
        for mic in &mut snapshot.microphones {
            // Never retain private counts between RPCs, even in fixtures.
            mic.private_coverage = None;
            mic.frame_age_ms = now
                .checked_sub(mic.last_frame_unix_ms)
                .filter(|_| mic.last_frame_unix_ms != 0);
            mic.stale = !capture.ingress_sealed
                && mic
                    .frame_age_ms
                    .is_none_or(|age| age >= snapshot.stale_after_ms);
            if capture.ingress_sealed {
                mic.state = match capture.phase() {
                    CapturePhase::Muted if capture.total_mute_confirmed => MicCaptureState::Muted,
                    CapturePhase::Unspecified => MicCaptureState::Offline,
                    _ => MicCaptureState::Waiting,
                } as i32;
                mic.last_rms = 0.0;
            } else if mic.stale && mic.state() == MicCaptureState::Receiving {
                mic.state = MicCaptureState::Waiting as i32;
                mic.last_rms = 0.0;
            }
            mic.wake_peak = mic.wake_peak.take().and_then(|mut peak| {
                if capture.ingress_sealed || mic.stale || mic.state() != MicCaptureState::Receiving
                {
                    return None;
                }
                peak.age_ms = peak.age_ms.checked_add(mic.frame_age_ms?)?;
                (peak.age_ms < crate::wake_peak::WINDOW_MS).then_some(peak)
            });
            for zone in self
                .zones
                .values()
                .filter(|zone| zone.room_id == mic.room_id)
            {
                let output = lock(&zone.output)?;
                mic.playback_failures = mic.playback_failures.saturating_add(output.failures);
                mic.playback_open_retries = mic
                    .playback_open_retries
                    .saturating_add(output.open_retries);
                mic.last_playback_failure_unix_ms =
                    mic.last_playback_failure_unix_ms.max(output.last_failure);
                mic.last_playback_success_unix_ms =
                    mic.last_playback_success_unix_ms.max(output.last_success);
                mic.playback_degraded |= output.degraded;
            }
        }
        snapshot.stale = !capture.ingress_sealed
            && (snapshot.microphones.is_empty() || snapshot.microphones.iter().any(|m| m.stale));
        Ok(snapshot)
    }

    /// Publish only while the capture's original ingress epoch remains open.
    pub fn publish_utterance(&self, utterance: AudioUtterance) -> Result<bool, Status> {
        self.publish_checked(utterance, None)
    }

    fn publish_checked(
        &self,
        utterance: AudioUtterance,
        verified: Option<QuietProof>,
    ) -> Result<bool, Status> {
        let room_id = utterance.room_id.clone();
        let utterance_id = utterance.utterance_id.clone();
        let origin = utterance.kind();
        let is_command = matches!(
            origin,
            UtteranceKind::Command | UtteranceKind::RecoveredCommand | UtteranceKind::MultiRateWake
        );
        let kind = origin.as_str_name();
        let capture = self.capture_status.borrow();
        if running_epoch(&capture) != Some(utterance.capture_epoch) {
            drop(capture);
            if is_command {
                self.drop_command(&room_id, WakeDrop::EpochClosed(origin));
            } else {
                self.diagnostics.utterances_dropped.fetch_add(1, Relaxed);
                tracing::warn!(%room_id, %utterance_id, kind, reason = "capture_epoch_closed", "utterance publication skipped");
            }
            return Ok(false);
        }
        let channel = if utterance.kind() == UtteranceKind::Ambient {
            &self.ambient_utterances
        } else {
            &self.utterances
        };
        let sent = if let Some(proof) = verified {
            let Some(result) = proof.send_if_current(&room_id, utterance.capture_epoch, || {
                channel.send(utterance)
            }) else {
                drop(capture);
                self.drop_command(&room_id, WakeDrop::InvalidProof);
                return Ok(false);
            };
            result
        } else {
            channel.send(utterance)
        };
        drop(capture);
        match sent {
            Ok(subscribers) => {
                if is_command {
                    self.record_wake(&room_id, WakeEvent::Published);
                }
                self.diagnostics.utterances_published.fetch_add(1, Relaxed);
                tracing::info!(%room_id, %utterance_id, kind, subscribers, "utterance published");
                Ok(true)
            }
            Err(_) if is_command => {
                self.drop_command(&room_id, WakeDrop::NoSubscribers(origin));
                Ok(false)
            }
            Err(error) => {
                self.diagnostics.utterances_dropped.fetch_add(1, Relaxed);
                // SendError's Display omits the unsent utterance.
                tracing::warn!(%room_id, %utterance_id, kind, reason = "no_subscribers", %error, "utterance publication skipped");
                Ok(false)
            }
        }
    }

    /// Feed audio from the currently admitted capture epoch into matching zones' barge-in detectors.
    /// The room association comes from the configured zones, never from a playback client claim.
    pub fn observe_capture_frame(
        &self,
        room_id: &str,
        epoch: u64,
        frame: &[f32],
    ) -> Result<usize, Status> {
        self.observe_playback(room_id, epoch, frame, None)
    }

    pub(crate) fn playback_frame(&self, zone_id: &str) -> Result<Option<PlaybackFrame>, Status> {
        Ok(lock(&self.playbacks)?
            .get(zone_id)
            .filter(|playback| playback.speaking && playback.stop.borrow().is_none())
            .map(ActivePlayback::snapshot))
    }

    /// Speech on opposite sides of a capture gap is not continuous evidence
    /// for interrupting output. Never cancel playback because of a gap.
    pub(crate) fn reset_barge_in_after_loss(&self, zone: &str, epoch: u64) -> Result<(), Status> {
        if let Some(playback) = lock(&self.playbacks)?.get_mut(zone)
            && playback.capture_epoch == Some(epoch)
        {
            playback.detector = BargeIn::default();
        }
        Ok(())
    }

    pub(crate) fn observe_playback(
        &self,
        room_id: &str,
        epoch: u64,
        frame: &[f32],
        observed: Option<(&PlaybackFrame, Evidence)>,
    ) -> Result<usize, Status> {
        if !self.barge_in_enabled {
            return Ok(0);
        }
        let rms = frame_rms(frame);
        let duration = frame_duration(frame.len());
        let capture = self.capture_status.borrow();
        if running_epoch(&capture) != Some(epoch) {
            return Ok(0);
        }

        let mut active = lock(&self.playbacks)?;
        let mut interrupted = 0;
        for (zone_id, playback) in &mut *active {
            if !self
                .zones
                .get(zone_id)
                .is_some_and(|zone| zone.room_id == room_id)
                || playback.stop.borrow().is_some()
                || observed
                    .is_some_and(|(view, _)| !Arc::ptr_eq(&view.identity, &playback.identity))
            {
                continue;
            }
            if playback.capture_epoch != Some(epoch) {
                playback.capture_epoch = Some(epoch);
                playback.detector = BargeIn::default();
            }
            let evidence = observed.map(|(_, e)| e).unwrap_or_default();
            if let Some(reason) =
                playback
                    .detector
                    .interrupt(playback.speaking, rms, duration, evidence)
                && playback.stop(StopReason::BargeIn)
            {
                interrupted += 1;
                tracing::info!(%zone_id, playback_id = %playback.log_id, reason, "barge-in triggered");
            }
        }
        Ok(interrupted)
    }

    fn zone(&self, id: &str) -> Result<&Zone, Status> {
        self.zones
            .get(id)
            .ok_or_else(|| Status::not_found("unknown audio zone"))
    }

    pub(crate) fn speaking(&self, zone_id: &str) -> Result<bool, Status> {
        Ok(lock(&self.playbacks)?
            .get(zone_id)
            .is_some_and(|playback| playback.speaking && playback.stop.borrow().is_none()))
    }

    fn reserve_playback<'a>(
        &'a self,
        zone_id: &'a str,
        token: &str,
        log_id: &str,
    ) -> Result<(PlaybackSlot<'a>, watch::Receiver<Option<StopReason>>), Status> {
        let mut active = lock(&self.playbacks)?;
        if active.contains_key(zone_id) {
            return Err(Status::already_exists("audio zone already has a playback"));
        }
        let (stop, receiver) = watch::channel(None);
        active.insert(
            zone_id.to_owned(),
            ActivePlayback {
                log_id: log_id.to_owned(),
                token: token.to_owned(),
                stop,
                speaking: false,
                identity: Arc::new(()),
                echo: self.barge_in_enabled.then(EchoWriter::default),
                capture_epoch: None,
                detector: BargeIn::default(),
            },
        );
        let slot = PlaybackSlot {
            registry: &self.playbacks,
            zone_id: Some(zone_id),
        };
        Ok((slot, receiver))
    }

    async fn play_to_output(
        &self,
        spec: &PlaybackSpec,
        token: &str,
        mut chunks: impl Stream<Item = Result<PlayAudioChunk, Status>> + Unpin + Send,
        trace: &mut PlaybackTrace<'_>,
    ) -> Result<(), Status> {
        // Reserve the cancellation token before waiting for a concurrent device reset.
        let zone = self.zone(&spec.zone_id)?;
        let _access = tokio::time::timeout(Duration::from_secs(3), zone.watchdog.playback())
            .await
            .map_err(|_| Status::unavailable("audio zone is recovering"))?;
        // Only retry the open. Repeating write or drain could play the same words twice.
        // The caller's stop branch can cancel the delay and the second open.
        let mut first_protocol_error = false;
        let opened = match self.output.open(spec).await {
            Err(error @ (AudioError::TransientAdapter(_) | AudioError::UsbProtocol(_))) => {
                first_protocol_error = matches!(error, AudioError::UsbProtocol(_));
                tracing::warn!(zone_id = %spec.zone_id, playback_id = %trace.id, %error,
                    retry_ms = PLAYBACK_OPEN_RETRY.as_millis(), "retrying playback open before first sample");
                tokio::time::sleep(PLAYBACK_OPEN_RETRY).await;
                {
                    let mut health = lock(trace.output)?;
                    health.open_retries = health.open_retries.saturating_add(1);
                }
                self.output.open(spec).await
            }
            result => result,
        };
        zone.watchdog.opened(
            first_protocol_error && matches!(opened, Err(AudioError::UsbProtocol(_))),
            tokio::time::Instant::now(),
        );
        let mut session = opened.map_err(|error| trace.adapter_error("open", error))?;
        trace.card = session.card().to_owned();
        tracing::info!(
            zone_id = %spec.zone_id, playback_id = %trace.id, card = %trace.card,
            sample_rate = spec.sample_rate, open_ms = millis_u32(trace.started.elapsed()), "playback opened"
        );
        let mut pcm = Vec::new();
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk.inspect_err(|status| {
                if status.code() != tonic::Code::Cancelled {
                    trace.error = Some(format!("read playback stream: {}", status.code()));
                }
            })?;
            if chunk.playback_id != spec.playback_id
                || chunk.zone_id != spec.zone_id
                || chunk.sample_rate != spec.sample_rate
                || chunk.priority != spec.priority
                || chunk.barge_in_token != token
            {
                return Err(Status::invalid_argument(
                    "playback metadata changed midstream",
                ));
            }

            let (words, remainder) = chunk.pcm_f32le.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(Status::invalid_argument("playback PCM must be f32le"));
            }
            pcm.clear();
            pcm.extend(words.iter().copied().map(f32::from_le_bytes));
            if pcm.iter().any(|sample| !sample.is_finite()) {
                return Err(Status::invalid_argument(
                    "playback PCM contains non-finite samples",
                ));
            }
            // A TTS chunk can be several seconds long. Advance the echo
            // reference with the actual writes, at most 40 ms ahead of ALSA.
            for packet in pcm.chunks(PLAYBACK_SAMPLE_RATE as usize / 25) {
                if let Some(playback) = lock(&self.playbacks)?.get_mut(&spec.zone_id)
                    && !playback.begin_packet(packet)
                {
                    return Ok(());
                }
                session
                    .write(packet)
                    .await
                    .map_err(|error| trace.adapter_error("write", error))?;
                trace.first_audio.get_or_insert_with(Instant::now);
            }
            if chunk.is_final {
                if trace.first_audio.is_none() {
                    return Err(Status::invalid_argument("playback stream has no samples"));
                }
                session
                    .finish()
                    .await
                    .map_err(|error| trace.adapter_error("drain", error))?;
                // Record the result before releasing the zone to a subsequent stream.
                lock(trace.output)?.record(true);
                return Ok(());
            }
        }
        Err(Status::invalid_argument(
            "playback stream ended before its final chunk",
        ))
    }
}

#[tonic::async_trait]
impl<A: AmpTransport + 'static, P: PlaybackOutput + 'static> AudioServiceRpc
    for AudioService<A, P>
{
    async fn get_health(&self, _: Request<Empty>) -> Result<Response<HealthResponse>, Status> {
        let capture = *self.capture_status.borrow();
        let snapshot = self.microphone_snapshot(&capture)?;
        let stale = snapshot
            .microphones
            .iter()
            .filter(|room| room.stale)
            .count();
        let playback_degraded = snapshot
            .microphones
            .iter()
            .filter(|room| room.playback_degraded)
            .count();
        let (state, detail) = if !capture.supported {
            (HealthState::Degraded, "capture control is unavailable")
        } else {
            match capture.phase() {
                CapturePhase::Running => {
                    let starting = self.started.elapsed() < crate::runtime::FRAME_TIMEOUT;
                    let unhealthy = snapshot.microphones.iter().any(|mic| {
                        let awaiting_first = starting
                            && mic.last_frame_unix_ms == 0
                            && mic.frames_captured == 0
                            && mic.recoveries == 0
                            && mic.state() == MicCaptureState::Waiting;
                        !awaiting_first && (mic.stale || mic.state() != MicCaptureState::Receiving)
                    });
                    if unhealthy || (!starting && snapshot.microphones.is_empty()) {
                        (HealthState::Degraded, "room capture stale or recovering")
                    } else if playback_degraded > 0 {
                        (HealthState::Degraded, "room playback unavailable")
                    } else {
                        (HealthState::Ok, "ready")
                    }
                }
                CapturePhase::Muted if capture.total_mute_confirmed => {
                    if playback_degraded > 0 {
                        (
                            HealthState::Degraded,
                            "capture muted, room playback unavailable",
                        )
                    } else {
                        (HealthState::Ok, "capture muted")
                    }
                }
                _ => (
                    HealthState::Degraded,
                    "capture sealed, awaiting confirmation",
                ),
            }
        };
        Ok(Response::new(HealthResponse {
            service: "nexa-audiod".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            state: state as i32,
            uptime_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            detail: format!(
                "{detail}; amp_mode={}; utterance_subscribers={}; utterances_published={}; utterances_dropped={}; utterances_lagged={}; playbacks_failed={}; capture_xruns={}; ring_overruns={}; watchdog_reboots={}; stale_rooms={stale}; playback_degraded_rooms={playback_degraded}; capture_zero_runs={}; capture_dc_runs={}; capture_repeated_runs={}; capture_clipping_runs={}",
                self.amp.mode(),
                self.utterances.receiver_count(),
                self.diagnostics.utterances_published.load(Relaxed),
                self.diagnostics.utterances_dropped.load(Relaxed),
                self.diagnostics.utterances_lagged.load(Relaxed),
                self.diagnostics.playbacks_failed.load(Relaxed),
                self.diagnostics.capture.xruns.load(Relaxed),
                self.diagnostics.capture.ring_overruns.load(Relaxed),
                self.diagnostics.watchdog_reboots.load(Relaxed),
                self.diagnostics.capture_zero_runs.load(Relaxed),
                self.diagnostics.capture_dc_runs.load(Relaxed),
                self.diagnostics.capture_repeated_runs.load(Relaxed),
                self.diagnostics.capture_clipping_runs.load(Relaxed),
            ),
        }))
    }

    async fn get_microphones(
        &self,
        request: Request<Empty>,
    ) -> Result<Response<MicrophonesSnapshot>, Status> {
        let capture = *self.capture_status.borrow();
        let mut snapshot = self.microphone_snapshot(&capture)?;
        // The opt-in header chooses the local metric. Access itself requires
        // the owner's Unix peer credentials and a live review grant.
        let choices = request.metadata().get_all("x-nexa-probe-coverage");
        let mut modes = choices.iter();
        let mode = modes.next().and_then(|v| v.to_str().ok());
        if let Some(
            mode @ ("pc1" | "pc2" | "am1" | "hf4" | "hf5" | "hf6" | "hf9" | "hf10" | "hf12"
            | "hf16" | "hf18" | "hf20"),
        ) = mode
            && modes.next().is_none()
            && request
                .extensions()
                .get::<tonic::transport::server::UdsConnectInfo>()
                .and_then(|p| p.peer_cred.as_ref())
                .is_some_and(|p| p.uid() == rustix::process::geteuid().as_raw())
            && let Some(hub) = self.paired.as_ref()
            && let Some(epoch) = running_epoch(&capture)
            && let Some(generation) = self.ambient_demand.borrow().generation()
        {
            for mic in &mut snapshot.microphones {
                if !mic.stale && mic.state() == MicCaptureState::Receiving {
                    mic.private_coverage = hub
                        .coverage(&mic.room_id, epoch, generation)
                        .and_then(|counts| project_coverage(counts, mode));
                }
            }
        }
        Ok(Response::new(snapshot))
    }

    async fn get_zones(&self, _: Request<Empty>) -> Result<Response<ZonesSnapshot>, Status> {
        let mut zones = Vec::with_capacity(self.zones.len());
        for (id, zone) in &self.zones {
            let mut state = zone.volume.lock().await.clone();
            state.speaking = self.speaking(id)?;
            zones.push(state);
        }
        Ok(Response::new(ZonesSnapshot { zones }))
    }

    async fn set_zone_volume(
        &self,
        request: Request<SetZoneVolumeRequest>,
    ) -> Result<Response<ZoneState>, Status> {
        let request = request.into_inner();
        require_permission(request.actor.as_ref(), Permission::HomeControl)?;
        if request.volume_pct > 100 {
            return Err(Status::invalid_argument("volume must be between 0 and 100"));
        }
        let zone = self.zone(&request.zone_id)?;
        let step = percent_to_step(request.volume_pct);
        let command = CommandFrame::new(zone.amp_zone, Command::Volume, step).map_err(|error| {
            tracing::warn!(zone_id = %request.zone_id, %error, "invalid amplifier command");
            Status::internal("invalid configured amplifier zone")
        })?;
        let mut state = zone.volume.lock().await;
        self.amp.send(command).await.map_err(|error| {
            tracing::warn!(zone_id = %request.zone_id, amp_mode = self.amp.mode(), error = %error.cause(), "amplifier command failed");
            audio_status(error)
        })?;
        state.volume_pct = step_to_percent(step);
        let mut response = state.clone();
        response.speaking = self.speaking(&request.zone_id)?;
        Ok(Response::new(response))
    }

    async fn get_capture_control(
        &self,
        _: Request<Empty>,
    ) -> Result<Response<CaptureControlStatus>, Status> {
        Ok(Response::new(*self.capture_status.borrow()))
    }

    async fn set_capture_mute(
        &self,
        request: Request<SetCaptureMuteRequest>,
    ) -> Result<Response<CaptureControlStatus>, Status> {
        let request = request.into_inner();
        require_permission(request.actor.as_ref(), Permission::AdminManage)?;
        let status = change_capture(&self.capture, move |control| {
            control.set_muted(request.muted, request.expected_revision)?;
            Ok(control.status())
        })
        .await
        .map_err(capture_status)?;
        Ok(Response::new(status))
    }

    async fn forget_carried_owners(
        &self,
        request: Request<ForgetCarriedOwnersRequest>,
    ) -> Result<Response<ForgetCarriedOwnersResponse>, Status> {
        let request = request.into_inner();
        require_permission(request.actor.as_ref(), Permission::AdminManage)?;
        let (forgotten, status) = change_capture(&self.capture, move |control| {
            let forgotten = control
                .forget_carried_owners(request.expected_carried, request.no_capture_running)?;
            Ok((forgotten, control.status()))
        })
        .await
        .map_err(capture_status)?;
        if forgotten != 0 {
            tracing::warn!(
                forgotten_capture_owners = forgotten,
                "operator affirmed that no carried owner is still capturing"
            );
        }
        Ok(Response::new(ForgetCarriedOwnersResponse {
            status: Some(status),
            forgotten_capture_owners: forgotten,
        }))
    }

    type SubscribeUtterancesStream =
        Pin<Box<dyn Stream<Item = Result<AudioUtterance, Status>> + Send>>;

    async fn subscribe_utterances(
        &self,
        request: Request<SubscribeUtterancesRequest>,
    ) -> Result<Response<Self::SubscribeUtterancesStream>, Status> {
        let commands = BroadcastStream::new(self.utterances.subscribe());
        let include_ambient = request.get_ref().include_ambient;
        let stream: Pin<Box<dyn Stream<Item = _> + Send>> = if include_ambient {
            let witness = self
                .paired
                .as_ref()
                .and_then(|hub| hub.subscriber(&request));
            let ambient = BroadcastStream::new(self.ambient_utterances.subscribe());
            self.ambient_demand.send_modify(|demand| {
                if demand.subscribers == 0 {
                    demand.generation = demand.generation.wrapping_add(1);
                }
                demand.subscribers += 1;
            });
            let subscription = AmbientSubscription(self.ambient_demand.clone());
            Box::pin(commands.merge(ambient).map(move |item| {
                let _ = (&subscription, &witness);
                item
            }))
        } else {
            Box::pin(commands)
        };
        let capture = self.capture_status.clone();
        let diagnostics = Arc::clone(&self.diagnostics);
        let stream = stream.filter_map(move |result| match result {
            Ok(mut utterance) => {
                if !include_ambient {
                    utterance.channels = None;
                }
                (running_epoch(&capture.borrow()) == Some(utterance.capture_epoch))
                    .then_some(Ok(utterance))
            }
            Err(BroadcastStreamRecvError::Lagged(missed)) => {
                diagnostics.utterances_lagged.fetch_add(missed, Relaxed);
                tracing::warn!(missed, "utterance subscriber fell behind");
                Some(Err(Status::resource_exhausted(
                    "utterance subscriber fell behind",
                )))
            }
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn release_rejected_wake(
        &self,
        request: Request<nexa_proto::v1::ReleaseRejectedWakeRequest>,
    ) -> Result<Response<Empty>, Status> {
        let marked = self
            .command_tails
            .rejected_wake(request.get_ref(), &self.capture_status);
        tracing::info!(marked, "negative wake receipt");
        Ok(Response::new(Empty {}))
    }

    async fn wait_for_command_tail(
        &self,
        request: Request<WaitForCommandTailRequest>,
    ) -> Result<Response<CommandTailResult>, Status> {
        let state = self
            .command_tails
            .wait(request.get_ref(), self.capture_status.clone())
            .await;
        Ok(Response::new(CommandTailResult {
            state: state as i32,
        }))
    }

    async fn play_audio_stream(
        &self,
        request: Request<Streaming<PlayAudioChunk>>,
    ) -> Result<Response<PlayAudioReceipt>, Status> {
        let started = Instant::now();
        let mut stream = request.into_inner();
        let first = stream
            .message()
            .await
            .inspect_err(
                |status| tracing::warn!(error = %status.code(), "read playback header failed"),
            )?
            .ok_or_else(|| {
                tracing::warn!(error = "empty_stream", "invalid playback header");
                Status::invalid_argument("empty playback stream")
            })?;
        if first.playback_id.is_empty()
            || first.barge_in_token.is_empty()
            || first.sample_rate != PLAYBACK_SAMPLE_RATE
        {
            tracing::warn!(
                sample_rate = first.sample_rate,
                error = "invalid_metadata",
                "invalid playback header"
            );
            return Err(Status::invalid_argument("invalid 24 kHz playback header"));
        }
        let spec = PlaybackSpec {
            playback_id: first.playback_id.clone(),
            zone_id: first.zone_id.clone(),
            sample_rate: first.sample_rate,
            priority: first.priority,
        };
        let token = first.barge_in_token.clone();
        // Resolve the zone before attaching it to logs.
        let zone = self
            .zone(&spec.zone_id)
            .inspect_err(|_| tracing::warn!(error = "unknown_zone", "playback rejected"))?;
        let mut trace = PlaybackTrace {
            diagnostics: &self.diagnostics,
            output: &zone.output,
            spec: &spec,
            id: playback_log_id(&spec.playback_id, &token),
            card: "unopened".into(),
            started,
            first_audio: None,
            stop_reason: None,
            completed: false,
            error: None,
        };
        let stopped = async {
            let (slot, mut stop) = self.reserve_playback(&spec.zone_id, &token, &trace.id)?;
            tokio::select! {
                biased;
                changed = stop.changed() => {
                    changed.map_err(|error| Status::unavailable(format!("playback state closed: {error}")))?;
                }
                result = self.play_to_output(
                    &spec,
                    &token,
                    tokio_stream::iter([Ok(first)]).chain(stream),
                    &mut trace,
                ) => result?,
            }
            slot.retire()
        }.await.inspect_err(|status| {
            if status.code() != tonic::Code::Cancelled {
                trace.error.get_or_insert_with(|| status.message().to_owned());
            }
        })?;
        trace.stop_reason = stopped;
        trace.completed = stopped.is_none();
        Ok(Response::new(PlayAudioReceipt {
            playback_id: spec.playback_id.clone(),
            completed: trace.completed,
            interrupted_by_barge_in: stopped == Some(StopReason::BargeIn),
            ttfa_ms: trace.ttfa_ms(),
            total_ms: millis_u32(started.elapsed()),
        }))
    }

    async fn cancel_playback(
        &self,
        request: Request<CancelPlaybackRequest>,
    ) -> Result<Response<Empty>, Status> {
        let request = request.into_inner();
        self.zone(&request.zone_id)?;
        if request.barge_in_token.is_empty() {
            return Err(Status::invalid_argument(
                "playback cancellation token required",
            ));
        }
        if let Some(playback) = lock(&self.playbacks)?.get_mut(&request.zone_id)
            && playback.token == request.barge_in_token
        {
            playback.stop(StopReason::Cancelled);
        }
        Ok(Response::new(Empty {}))
    }
}

#[allow(clippy::result_large_err)]
fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, Status> {
    mutex.lock().map_err(|error| {
        tracing::warn!(%error, "audio service state lock failed");
        Status::internal("audio service state is unavailable")
    })
}

#[allow(clippy::result_large_err)]
fn require_permission(actor: Option<&ActorContext>, permission: Permission) -> Result<(), Status> {
    // The mode-0600 control-plane UDS supplies verified actor context.
    let actor = actor
        .filter(|actor| !actor.subject.is_empty())
        .ok_or_else(|| Status::unauthenticated("verified actor required"))?;
    let role_allowed = actor.role() == Role::Operator
        || (permission == Permission::HomeControl && actor.role() == Role::Home);
    if role_allowed && actor.permissions.contains(&(permission as i32)) {
        Ok(())
    } else {
        Err(Status::permission_denied(
            "audio control permission required",
        ))
    }
}

fn capture_status(error: CaptureError) -> Status {
    match error {
        CaptureError::Unsupported => Status::unavailable(error.to_string()),
        CaptureError::RevisionConflict { .. } | CaptureError::CarriedCountConflict { .. } => {
            Status::aborted(error.to_string())
        }
        CaptureError::ConfirmationRequired => Status::invalid_argument(error.to_string()),
        CaptureError::Exhausted => Status::resource_exhausted(error.to_string()),
        CaptureError::Persistence => Status::unavailable(error.to_string()),
        CaptureError::InvalidState => Status::internal(error.to_string()),
        CaptureError::Busy | CaptureError::Sealed | CaptureError::StaleAcknowledgment => {
            Status::failed_precondition(error.to_string())
        }
    }
}

fn audio_status(error: AudioError) -> Status {
    match error {
        AudioError::Rejected => Status::failed_precondition(error.to_string()),
        AudioError::Unavailable | AudioError::Io(_) => Status::unavailable(error.to_string()),
        AudioError::Adapter(_) | AudioError::TransientAdapter(_) | AudioError::UsbProtocol(_) => {
            Status::unavailable("audio adapter unavailable")
        }
    }
}

// HF12 compares S16 and the post-ring flag rather than requiring agreement.
// Widen before every sum or product. The differences below are guarded by
// the joint bounds on frames and by component-wise subset checks.
fn valid_raw_pairs(floor: &nexa_proto::v1::PrivateChannelFloor) -> bool {
    let Some(r) = floor.raw_pairs.as_ref() else {
        return false;
    };
    let [t, low, z, unit, pz, pu, both, mismatch] = [
        floor.paired_frames,
        floor.low_frames,
        r.live_zero,
        r.live_unit,
        r.peer_zero,
        r.peer_unit,
        r.both_floor,
        r.mismatch,
    ]
    .map(u128::from);
    let live = z + unit;
    let peer = pz + pu;
    if t == 0
        || low > t
        || live > t
        || peer > t
        || both > live.min(peer)
        || live + peer > t + both
        || mismatch < live.abs_diff(low)
        || mismatch > (live + low).min(2 * t - live - low)
        || mismatch % 2 != (live + low) % 2
    {
        return false;
    }
    let possible = |[varying, raised, strong]: [u128; 3], nonzero: u128, above: u128| {
        strong <= raised && raised <= varying && varying <= 4 * nonzero && raised <= 4 * above
    };
    let left = [r.live_varying, r.live_raised, r.live_strong].map(u128::from);
    let all = [r.peer_varying, r.peer_raised, r.peer_strong].map(u128::from);
    let inside = [
        r.during_floor_varying,
        r.during_floor_raised,
        r.during_floor_strong,
    ]
    .map(u128::from);
    if !possible(left, t - z, t - live)
        || !possible(all, t - pz, t - peer)
        || !possible(inside, live, live - both)
        || inside.iter().zip(all).any(|(&i, n)| i > n)
    {
        return false;
    }
    let outside = std::array::from_fn(|i| all[i] - inside[i]);
    let during_zero = u128::from(r.during_zero_varying);
    if !possible(outside, t - live, t - live - (peer - both))
        || during_zero > 4 * z
        || during_zero > inside[0]
        || inside[0] - during_zero > 4 * unit
    {
        return false;
    }

    // The number of zero peer frames inside the live floor is unknown.
    // Bound it from both sides. Variable blocks during zero and unit live
    // frames need disjoint nonzero peer frames, even at partial occupancy.
    // These tests are necessary conditions, not a full reconstruction.
    let lower = both
        .saturating_sub(pu)
        .max((pz + outside[0].div_ceil(4)).saturating_sub(t - live));
    let during_unit = inside[0] - during_zero;
    let required = during_zero.div_ceil(4) + during_unit.div_ceil(4);
    if required > live || lower > both.min(pz).min(live - required) {
        return false;
    }

    // Raised blocks need peers above the floor. Fill those frames with
    // groups of four, then at most one remainder from each live stratum.
    let slots = live - both;
    let full = during_zero / 4 + during_unit / 4;
    let capacity = if slots <= full {
        4 * slots
    } else if slots == full + 1 {
        4 * full + (during_zero % 4).max(during_unit % 4)
    } else {
        inside[0]
    };
    inside[1] <= capacity
}

// Shared PC1 reader checks for AM1 and HF16+. Widen all arithmetic before
// combining counters, even on malformed input.
fn valid_wake_block(c: &PrivateWakeCoverage) -> bool {
    let [frames, primary, probe, both] = [
        c.measured_frames,
        c.primary_frames,
        c.probe_frames,
        c.both_frames,
    ]
    .map(u128::from);
    let left = u128::from(c.primary_alone) + u128::from(c.censored_primary);
    let right = u128::from(c.probe_alone) + u128::from(c.censored_probe);
    let joint = u128::from(c.together) + u128::from(c.censored_both);
    frames != 0
        && frames.is_multiple_of(750)
        && both <= primary.min(probe)
        && primary + probe <= frames + both
        && left + both <= primary
        && right + both <= probe
        && left + joint <= primary
        && right + joint <= probe
}

fn valid_ambient_block(c: &PrivateWakeCoverage) -> bool {
    let Some(a) = c.ambient.as_ref() else {
        return false;
    };
    let frames: u128 = [
        a.unknown,
        a.excluded,
        a.cooldown,
        a.vad_rejected,
        a.level_rejected,
        a.opened,
        a.ongoing,
    ]
    .into_iter()
    .map(u128::from)
    .sum();
    // A short closure costs at least eight quiet frames after its opening.
    // Extra voice votes certified by near counts and pairs can overlap.
    // A complete one needs nine more votes plus eight quiet frames, or
    // the much longer 150-frame cap. An interruption uses an excluded step.
    let short = u128::from(a.too_short);
    let complete = u128::from(a.published) + u128::from(a.unsent);
    let near = u128::from(a.near_minimum);
    let pairs = u128::from(a.bridgeable_pairs);
    // Paired closures need at least eight extra votes per pair. Each
    // near closure beyond one per pair costs at least four more votes
    // (7+7 instead of 7+3). Unpaired near closures require six more.
    let extra = (6 * near).max(8 * pairs).max(4 * (near + pairs));
    let closed = short + complete;
    let terminals = closed + u128::from(a.interrupted) + u128::from(a.censored);
    valid_wake_block(c)
        && frames == u128::from(c.measured_frames)
        && a.unknown > 0
        && a.cooldown_voice <= a.cooldown
        && a.near_minimum <= a.too_short
        && a.bridgeable_pairs <= a.too_short / 2
        && a.interrupted <= a.excluded
        && (terminals..=terminals + 1).contains(&u128::from(a.opened))
        && 8 * short + extra + 17 * complete <= u128::from(a.ongoing)
        && a.censored < a.unknown
}

fn valid_mixed_voice(floor: &nexa_proto::v1::PrivateChannelFloor) -> bool {
    let (Some(peer), Some(early), Some(soft), Some(soft_voice), Some(mixed)) = (
        floor.peer_voice,
        floor.early_voice,
        floor.soft,
        floor.soft_voice,
        floor.mixed_voice,
    ) else {
        return false;
    };
    if [peer, early, soft_voice, mixed]
        .iter()
        .any(|v| v.assessed > v.opportunities || v.speech_like > v.assessed)
    {
        return false;
    }
    let [low, sustained, runs, quiet, raised, late, first, soft_count] = [
        floor.low_frames,
        floor.sustained,
        floor.runs,
        floor.peer_quiet,
        floor.peer_raised,
        peer.opportunities,
        early.opportunities,
        soft_voice.opportunities,
    ]
    .map(u128::from);

    // Each run reaching frame 75 contributes two early opportunities.
    // Shorter runs may spend more, even if the worker was unavailable.
    let Some(short) = low.checked_sub(sustained + 74 * runs) else {
        return false;
    };
    if runs > sustained
        || (sustained > 0 && runs == 0)
        || quiet + raised > sustained
        || floor.peer_strong > floor.peer_raised
        || late < runs.max(sustained.div_ceil(25))
        || late > runs + (sustained - runs) / 25
        || first < 2 * runs
        || first > 2 * runs + short / 25
    {
        return false;
    }

    // Every mixed window spends at least one frame of each band, and 25
    // in total. Use the live floor flag, which may differ from the S16 flag.
    let Some(f) = low.checked_sub(25 * (late + first)) else {
        return false;
    };
    let Some(s) = u128::from(soft.frames).checked_sub(25 * soft_count) else {
        return false;
    };
    u128::from(mixed.opportunities) <= f.min(s).min((f + s) / 25)
}

// HF18 partitions assessments by live evidence. Each row must fit both
// peer outcomes, including the unclassified live windows. Signed widening
// makes negative residuals observable even with arbitrary u64 marginals.
fn valid_voice_match(
    voice: &nexa_proto::v1::PrivatePeerVoice,
    pair: &nexa_proto::v1::PrivateVoiceMatch,
) -> bool {
    let [assessed, positive] = [voice.assessed, voice.speech_like].map(i128::from);
    let [known, quiet, sustained, peer_known, peer_quiet, both] = [
        pair.known,
        pair.quiet,
        pair.sustained,
        pair.peer_known,
        pair.peer_quiet,
        pair.both,
    ]
    .map(i128::from);
    [
        (quiet, peer_quiet),
        (sustained, both),
        (known - quiet - sustained, peer_known - peer_quiet - both),
        (assessed - known, positive - peer_known),
    ]
    .into_iter()
    .all(|(total, with_peer)| 0 <= with_peer && with_peer <= total)
}

// HF20 splits each HF18 peer column by positive, negative and absent
// reset. Widen before subtraction so no missing assessment becomes quiet.
fn valid_reset_cell(n: u64, p: u64, cell: &nexa_proto::v1::PrivateResetCell) -> bool {
    let [total, positive, known, peer, active, both] =
        [n, p, cell.known, cell.peer_known, cell.active, cell.both].map(i128::from);
    [
        both,
        active - both,
        peer - both,
        known - active - peer + both,
        positive - peer,
        total - positive - known + peer,
    ]
    .into_iter()
    .all(|count| count >= 0)
}

fn valid_reset_match(
    live: &nexa_proto::v1::PrivateVoiceMatch,
    reset: &nexa_proto::v1::PrivateResetMatch,
) -> bool {
    let rest = |n: u64, quiet, sustained| n.checked_sub(quiet)?.checked_sub(sustained);
    let (Some(brief), Some(peer_brief)) = (
        rest(live.known, live.quiet, live.sustained),
        rest(live.peer_known, live.peer_quiet, live.both),
    ) else {
        return false;
    };
    [
        (live.quiet, live.peer_quiet, reset.quiet.as_ref()),
        (brief, peer_brief, reset.brief.as_ref()),
        (live.sustained, live.both, reset.sustained.as_ref()),
    ]
    .into_iter()
    .all(|(n, p, cell)| cell.is_some_and(|c| valid_reset_cell(n, p, c)))
}

// Only project the requested extension of the shared private block.
// An explicit empty peer message witnesses a measurement with zero opportunities.
fn project_coverage(mut counts: PrivateWakeCoverage, mode: &str) -> Option<PrivateWakeCoverage> {
    // AM1 adds only the ambient partition to PC1. Other projections never
    // depend on it, even when it is malformed or absent.
    let mode = if mode == "am1" {
        if !valid_ambient_block(&counts) {
            return None;
        }
        "pc1"
    } else {
        counts.ambient = None;
        mode
    };
    // Each opt-in requires its full predecessor. Strip newer fields without
    // validating them when an older view was requested.
    let mode = if mode == "hf20" {
        let f = counts.channel_floor.as_ref()?;
        let p = f.voice_pairs.as_ref()?;
        let r = f.reset_pairs.as_ref()?;
        if !valid_reset_match(p.early.as_ref()?, r.early.as_ref()?)
            || !valid_reset_match(p.sustained.as_ref()?, r.sustained.as_ref()?)
            || !valid_reset_match(p.soft.as_ref()?, r.soft.as_ref()?)
        {
            return None;
        }
        "hf18"
    } else {
        if let Some(floor) = &mut counts.channel_floor {
            floor.reset_pairs = None;
        }
        mode
    };
    if mode == "hf18" {
        let f = counts.channel_floor.as_ref()?;
        let p = f.voice_pairs.as_ref()?;
        if !valid_voice_match(f.early_voice.as_ref()?, p.early.as_ref()?)
            || !valid_voice_match(f.peer_voice.as_ref()?, p.sustained.as_ref()?)
            || !valid_voice_match(f.soft_voice.as_ref()?, p.soft.as_ref()?)
            || !valid_voice_match(f.mixed_voice.as_ref()?, p.mixed.as_ref()?)
        {
            return None;
        }
    } else if let Some(floor) = &mut counts.channel_floor {
        floor.voice_pairs = None;
    }
    let mode = if matches!(mode, "hf16" | "hf18") {
        if counts.measured_frames >= 270_000
            || !valid_wake_block(&counts)
            || !valid_mixed_voice(counts.channel_floor.as_ref()?)
        {
            return None;
        }
        "hf12"
    } else {
        if let Some(floor) = &mut counts.channel_floor {
            floor.mixed_voice = None;
        }
        mode
    };
    if mode != "pc2" {
        counts.starts = None;
    }
    if let Some(floor) = &mut counts.channel_floor
        && mode != "hf12"
    {
        floor.raw_pairs = None;
        if mode != "hf10" {
            floor.soft_voice = None;
            if mode != "hf9" {
                floor.soft = None;
            }
        }
    }
    match mode {
        "pc1" | "pc2" => counts.channel_floor = None,
        "hf4" => {
            if let Some(floor) = &mut counts.channel_floor {
                floor.peer_voice = None;
                floor.early_voice = None;
            }
        }
        "hf5" | "hf6" | "hf9" | "hf10" | "hf12" => {
            let floor = counts.channel_floor.as_mut()?;
            floor.peer_voice.as_ref()?;
            if mode == "hf5" {
                floor.early_voice = None;
            } else {
                floor.early_voice.as_ref()?;
            }
            if matches!(mode, "hf9" | "hf10" | "hf12") {
                let soft = floor.soft.as_ref()?;
                if floor.paired_frames == 0
                    || floor.paired_frames > counts.measured_frames
                    || soft.frames > floor.paired_frames.checked_sub(floor.low_frames)?
                    || soft.peer_raised > soft.frames
                    || soft.peer_strong > soft.peer_raised
                {
                    return None;
                }
                if matches!(mode, "hf10" | "hf12") {
                    // Every window spends 25 different soft pairs. A
                    // discontinuity can discard a partially filled window.
                    let voice = floor.soft_voice.as_ref()?;
                    if voice.opportunities > soft.frames / 25
                        || voice.assessed > voice.opportunities
                        || voice.speech_like > voice.assessed
                        || (mode == "hf12" && !valid_raw_pairs(floor))
                    {
                        return None;
                    }
                }
            }
        }
        _ => return None,
    }
    Some(counts)
}

fn millis_u32(duration: Duration) -> u32 {
    u32::try_from(duration.as_millis()).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::capture_seal::{CaptureControl, CaptureState};
    use crate::hw::{amp::Ma1260, simulation::Simulation};
    use nexa_config::Ma1260Connection;

    mod am1;
    mod hf16;
    mod hf18;
    mod hf20;

    #[test]
    fn peer_voice_requires_an_explicit_hf5_view_and_measurement() {
        use nexa_proto::v1::{PrivateChannelFloor, PrivatePeerVoice, PrivateWakeStarts};
        let common = PrivateWakeCoverage {
            measured_frames: 750,
            primary_frames: 4,
            ..Default::default()
        };
        let pc2 = PrivateWakeCoverage {
            starts: Some(PrivateWakeStarts {
                observed: 3,
                ..Default::default()
            }),
            ..common
        };
        let floor = PrivateChannelFloor {
            paired_frames: 750,
            low_frames: 125,
            sustained: 51,
            runs: 1,
            ..Default::default()
        };
        let hf4 = PrivateWakeCoverage {
            channel_floor: Some(floor),
            ..common
        };
        let full = PrivateWakeCoverage {
            channel_floor: Some(PrivateChannelFloor {
                peer_voice: Some(PrivatePeerVoice {
                    opportunities: 3,
                    assessed: 2,
                    speech_like: 1,
                }),
                ..floor
            }),
            ..pc2
        };
        for (mode, expected) in [("pc1", common), ("pc2", pc2), ("hf4", hf4)] {
            assert_eq!(project_coverage(full, mode), Some(expected));
        }
        assert_eq!(
            project_coverage(full, "hf5"),
            Some(PrivateWakeCoverage {
                starts: None,
                ..full
            })
        );
        assert_eq!(project_coverage(full, "unknown"), None);
        for absent in [pc2, hf4] {
            assert_eq!(project_coverage(absent, "hf5"), None);
        }
        let zero = PrivateWakeCoverage {
            channel_floor: Some(PrivateChannelFloor {
                peer_voice: Some(Default::default()),
                ..Default::default()
            }),
            ..common
        };
        assert_eq!(project_coverage(zero, "hf5"), Some(zero));

        let with_early = |mut report: PrivateWakeCoverage, early: PrivatePeerVoice| {
            report.channel_floor.as_mut().unwrap().early_voice = Some(early);
            report
        };
        let both = with_early(
            full,
            PrivatePeerVoice {
                opportunities: 2,
                assessed: 1,
                speech_like: 0,
            },
        );
        for mode in ["pc1", "pc2", "hf4", "hf5", "unknown"] {
            assert_eq!(project_coverage(both, mode), project_coverage(full, mode));
        }
        assert_eq!(
            project_coverage(both, "hf6"),
            Some(PrivateWakeCoverage {
                starts: None,
                ..both
            })
        );
        let early_only = with_early(hf4, PrivatePeerVoice::default());
        for absent in [pc2, hf4, full, zero, early_only] {
            assert_eq!(project_coverage(absent, "hf6"), None);
        }
        assert_eq!(project_coverage(early_only, "hf5"), None);
        assert_eq!(project_coverage(early_only, "hf4"), Some(hf4));
        let measured_zero = with_early(zero, PrivatePeerVoice::default());
        assert_eq!(project_coverage(measured_zero, "hf6"), Some(measured_zero));
    }

    #[test]
    fn hf9_requires_the_complete_private_prefix_and_never_changes_older_views() {
        use nexa_proto::v1::{PrivateChannelFloor, PrivateSoftPairs};
        let baseline = PrivateWakeCoverage {
            measured_frames: 750,
            starts: Some(Default::default()),
            channel_floor: Some(PrivateChannelFloor {
                paired_frames: 60,
                low_frames: 10,
                peer_voice: Some(Default::default()),
                early_voice: Some(Default::default()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(project_coverage(baseline, "hf9"), None);
        let with_soft = |frames, peer_raised, peer_strong| {
            let mut counts = baseline;
            counts.channel_floor.as_mut().unwrap().soft = Some(PrivateSoftPairs {
                frames,
                peer_raised,
                peer_strong,
            });
            counts
        };
        for counts in [with_soft(50, 10, 3), with_soft(0, 0, 0)] {
            for mode in ["pc1", "pc2", "hf4", "hf5", "hf6", "unknown"] {
                assert_eq!(
                    project_coverage(counts, mode),
                    project_coverage(baseline, mode)
                );
            }
            assert_eq!(
                project_coverage(counts, "hf9"),
                Some(PrivateWakeCoverage {
                    starts: None,
                    ..counts
                })
            );
            let mut missing_late = counts;
            missing_late.channel_floor.as_mut().unwrap().peer_voice = None;
            assert_eq!(project_coverage(missing_late, "hf9"), None);
            let mut missing_early = counts;
            missing_early.channel_floor.as_mut().unwrap().early_voice = None;
            assert_eq!(project_coverage(missing_early, "hf9"), None);
        }
        for counts in [with_soft(51, 0, 0), with_soft(2, 3, 0), with_soft(2, 1, 2)] {
            assert_eq!(project_coverage(counts, "hf9"), None);
        }
        for paired_frames in [0, 9, 751] {
            let mut counts = with_soft(0, 0, 0);
            counts.channel_floor.as_mut().unwrap().paired_frames = paired_frames;
            assert_eq!(project_coverage(counts, "hf9"), None);
        }
    }

    #[test]
    fn hf10_discloses_only_the_requested_private_aggregate() {
        use nexa_proto::v1::{PrivateChannelFloor, PrivatePeerVoice, PrivateSoftPairs};
        let base = PrivateChannelFloor {
            paired_frames: 650,
            low_frames: 50,
            peer_voice: Some(Default::default()),
            early_voice: Some(Default::default()),
            soft: Some(PrivateSoftPairs {
                frames: 600,
                peer_raised: 200,
                peer_strong: 100,
            }),
            ..Default::default()
        };
        let counts = |floor| PrivateWakeCoverage {
            measured_frames: 750,
            starts: Some(Default::default()),
            channel_floor: Some(floor),
            ..Default::default()
        };
        assert_eq!(project_coverage(counts(base), "hf10"), None);
        let candidate = |o, a, n| PrivateChannelFloor {
            soft_voice: Some(PrivatePeerVoice {
                opportunities: o,
                assessed: a,
                speech_like: n,
            }),
            ..base
        };
        for floor in [
            candidate(0, 0, 0),
            candidate(24, 24, 24),
            candidate(20, 17, 3),
            candidate(1, 0, 0),
        ] {
            assert_eq!(
                project_coverage(counts(floor), "hf10"),
                Some(PrivateWakeCoverage {
                    starts: None,
                    ..counts(floor)
                })
            );
            for mode in ["pc1", "pc2", "hf4", "hf5", "hf6", "hf9", "unknown"] {
                assert_eq!(
                    project_coverage(counts(floor), mode),
                    project_coverage(counts(base), mode)
                );
            }
        }
        let valid = candidate(24, 10, 2);
        let zeros = PrivateChannelFloor {
            soft: Some(Default::default()),
            ..candidate(0, 0, 0)
        };
        assert_eq!(
            project_coverage(counts(zeros), "hf10")
                .unwrap()
                .channel_floor,
            Some(zeros)
        );
        for invalid in [
            candidate(25, 0, 0),
            candidate(1, 2, 0),
            candidate(2, 1, 2),
            candidate(u64::MAX, 0, 0),
            PrivateChannelFloor {
                soft: None,
                ..valid
            },
            PrivateChannelFloor {
                early_voice: None,
                ..valid
            },
            PrivateChannelFloor {
                peer_voice: None,
                ..valid
            },
            PrivateChannelFloor {
                paired_frames: 649,
                ..valid
            },
            PrivateChannelFloor {
                paired_frames: 751,
                ..valid
            },
            PrivateChannelFloor {
                paired_frames: 0,
                ..zeros
            },
            PrivateChannelFloor {
                soft: Some(PrivateSoftPairs {
                    frames: 599,
                    ..Default::default()
                }),
                ..valid
            },
            PrivateChannelFloor {
                soft: Some(PrivateSoftPairs {
                    frames: 600,
                    peer_raised: 601,
                    peer_strong: 0,
                }),
                ..valid
            },
            PrivateChannelFloor {
                soft: Some(PrivateSoftPairs {
                    frames: 600,
                    peer_raised: 3,
                    peer_strong: 4,
                }),
                ..valid
            },
        ] {
            assert_eq!(project_coverage(counts(invalid), "hf10"), None);
        }
        assert_eq!(
            project_coverage(PrivateWakeCoverage::default(), "hf10"),
            None
        );
    }

    fn hf12_report() -> PrivateWakeCoverage {
        use nexa_proto::v1::{PrivateChannelFloor, PrivateRawPairs};
        PrivateWakeCoverage {
            measured_frames: 750,
            starts: Some(Default::default()),
            channel_floor: Some(PrivateChannelFloor {
                paired_frames: 6,
                low_frames: 4,
                peer_voice: Some(Default::default()),
                early_voice: Some(Default::default()),
                soft: Some(Default::default()),
                soft_voice: Some(Default::default()),
                // Same hand-counted aggregate as the mixed S16 meter test.
                raw_pairs: Some(PrivateRawPairs {
                    live_zero: 2,
                    live_unit: 2,
                    peer_zero: 2,
                    peer_unit: 1,
                    both_floor: 2,
                    mismatch: 2,
                    live_varying: 10,
                    live_raised: 2,
                    live_strong: 1,
                    peer_varying: 12,
                    peer_raised: 9,
                    peer_strong: 6,
                    during_floor_varying: 8,
                    during_floor_raised: 5,
                    during_floor_strong: 2,
                    during_zero_varying: 3,
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn hf12_is_opt_in_only_and_requires_all_hf10_fields_and_checks() {
        let full = hf12_report();
        let mut previous = full;
        previous.channel_floor.as_mut().unwrap().raw_pairs = None;
        assert!(project_coverage(previous, "hf12").is_none());
        assert_eq!(
            project_coverage(full, "hf12"),
            Some(PrivateWakeCoverage {
                starts: None,
                ..full
            })
        );
        for mode in ["pc1", "pc2", "hf4", "hf5", "hf6", "hf9", "hf10"] {
            let old = project_coverage(previous, mode).unwrap();
            assert_eq!(project_coverage(full, mode), Some(old));
        }
        assert_eq!(project_coverage(full, "hf11"), None);
        for i in 0..8 {
            let mut broken = full;
            let f = broken.channel_floor.as_mut().unwrap();
            match i {
                0 => f.peer_voice = None,
                1 => f.early_voice = None,
                2 => f.soft = None,
                3 => f.soft_voice = None,
                4 => f.soft_voice.as_mut().unwrap().opportunities = 1,
                5 => f.paired_frames = 751,
                6 => f.soft.as_mut().unwrap().frames = 3,
                _ => broken.channel_floor = None,
            }
            assert_eq!(project_coverage(broken, "hf12"), None);
        }
        // A measured all-zero message is retained only with a denominator.
        let mut empty = full;
        let f = empty.channel_floor.as_mut().unwrap();
        f.raw_pairs = Some(Default::default());
        f.low_frames = 0;
        assert!(project_coverage(empty, "hf12").is_some());
        empty.channel_floor.as_mut().unwrap().paired_frames = 0;
        assert!(project_coverage(empty, "hf12").is_none());
    }

    #[test]
    fn hf12_rejects_impossible_raw_partitions_without_hiding_older_views() {
        let full = hf12_report();
        for i in 0..22 {
            let mut broken = full;
            let f = broken.channel_floor.as_mut().unwrap();
            let r = f.raw_pairs.as_mut().unwrap();
            match i {
                0 => r.live_unit = u64::MAX,
                1 => r.peer_zero = u64::MAX,
                2 => r.both_floor = 0,
                3 => r.both_floor = 4,
                4 => r.mismatch = 1, // incompatible parity
                5 => r.mismatch = 6, // intersection too small
                6 => {
                    f.low_frames = 2;
                    r.mismatch = 0;
                }
                7 => r.live_strong = 3,
                8 => r.live_raised = 9,
                9 => r.live_varying = 17,
                10 => r.peer_strong = 10,
                11 => r.peer_raised = 13,
                12 => r.peer_varying = 17,
                13 => r.during_floor_varying = 13,
                14 => r.during_floor_raised = 4, // five raised blocks outside, at most four
                15 => r.during_floor_strong = 0, // more strong than raised outside
                16 => r.during_floor_strong = 6,
                17 => r.during_zero_varying = 9,
                18 => r.during_floor_varying = 10, // outside: two varying, four raised
                19 => {
                    r.live_zero = 0;
                    r.live_unit = 4;
                    r.live_raised = 0;
                    r.live_strong = 0;
                }
                20 => {
                    r.live_zero = 3;
                    r.live_unit = 1;
                } // five varying during one unit frame
                _ => r.during_floor_raised = u64::MAX,
            }
            assert_eq!(project_coverage(broken, "hf12"), None, "mutation {i}");
            let mut legacy = broken;
            legacy.channel_floor.as_mut().unwrap().raw_pairs = None;
            assert_eq!(
                project_coverage(broken, "hf10"),
                project_coverage(legacy, "hf10")
            );
            assert!(project_coverage(broken, "hf10").is_some());
        }
    }

    #[test]
    fn hf12_zeros_and_variable_blocks_must_fit_the_same_joint_partition() {
        use nexa_proto::v1::PrivateRawPairs;
        let check = |total, live, units, during, zero, outside| {
            let mut report = hf12_report();
            let f = report.channel_floor.as_mut().unwrap();
            f.paired_frames = total;
            f.low_frames = live;
            f.raw_pairs = Some(PrivateRawPairs {
                live_zero: 1,
                live_unit: live - 1,
                peer_zero: 1,
                peer_unit: units,
                both_floor: 1,
                peer_varying: during + outside,
                during_floor_varying: during,
                during_zero_varying: zero,
                ..Default::default()
            });
            project_coverage(report, "hf12").is_some()
        };
        // The only shared floor must have a zero peer, unless a unit exists.
        assert!(!check(2, 1, 0, 1, 1, 0));
        assert!(check(2, 1, 1, 1, 1, 0));
        // Two blocks may fit one frame, except across the zero/unit split.
        assert!(check(3, 2, 0, 2, 0, 0));
        assert!(check(3, 2, 0, 2, 2, 0));
        assert!(!check(3, 2, 0, 2, 1, 0));
        // A fifth block outside rules out the last placement of the zero.
        assert!(check(4, 2, 1, 2, 1, 4));
        assert!(!check(4, 2, 1, 2, 1, 5));
    }

    #[test]
    fn hf12_raised_blocks_cannot_borrow_a_slot_across_zero_and_unit_frames() {
        use nexa_proto::v1::PrivateRawPairs;
        let check = |raised, both| {
            let mut report = hf12_report();
            let f = report.channel_floor.as_mut().unwrap();
            f.paired_frames = 2;
            f.low_frames = 2;
            f.raw_pairs = Some(PrivateRawPairs {
                live_zero: 1,
                live_unit: 1,
                peer_unit: both,
                both_floor: both,
                peer_varying: 2,
                peer_raised: raised,
                during_floor_varying: 2,
                during_floor_raised: raised,
                during_zero_varying: 1,
                ..Default::default()
            });
            project_coverage(report, "hf12").is_some()
        };
        assert!(check(1, 1));
        assert!(!check(2, 1));
        assert!(check(2, 0));
    }

    #[test]
    fn hf12_accepts_maximum_intersections_and_uses_widened_frame_bounds() {
        use nexa_proto::v1::PrivateRawPairs;
        let mut full = hf12_report();
        full.measured_frames = u64::MAX;
        let f = full.channel_floor.as_mut().unwrap();
        f.paired_frames = u64::MAX;
        f.low_frames = u64::MAX;
        f.raw_pairs = Some(PrivateRawPairs {
            live_unit: u64::MAX,
            peer_unit: u64::MAX,
            both_floor: u64::MAX,
            live_varying: u64::MAX,
            peer_varying: u64::MAX,
            during_floor_varying: u64::MAX,
            ..Default::default()
        });
        assert!(project_coverage(full, "hf12").is_some());
        let f = full.channel_floor.as_mut().unwrap();
        let r = f.raw_pairs.as_mut().unwrap();
        r.both_floor -= 1;
        assert!(project_coverage(full, "hf12").is_none());
    }

    #[test]
    fn late_echo_is_visible_only_after_stop_or_retirement_and_never_crosses_streams() {
        use crate::{dsp::FRAME_SAMPLES, echo::EchoTail};

        let start = || ActivePlayback {
            identity: Arc::new(()),
            echo: Some(EchoWriter::default()),
            log_id: "same".into(),
            token: "same".into(),
            stop: watch::channel(None).0,
            speaking: false,
            capture_epoch: None,
            detector: BargeIn::default(),
        };
        // Two 40 ms packets at 24 kHz, with a single late pulse at 62.5 ms.
        let mut late = [0.; 960];
        late[540..546].fill(0.2);
        let mut mic = [0.; FRAME_SAMPLES];
        mic[1000..1004].fill(-0.1);
        for reason in [None, Some(StopReason::Cancelled), Some(StopReason::BargeIn)] {
            let mut active = start();
            assert!(active.begin_packet(&[0.; 960]));
            let snapshot = active.snapshot();
            assert!(active.begin_packet(&late));
            // Either the RPC retires during inference or stop becomes
            // observable before the output task has retired its slot.
            let pending = if let Some(reason) = reason {
                assert!(active.stop(reason));
                assert!(!active.begin_packet(&late));
                assert!(!active.stop(StopReason::Cancelled));
                assert_eq!(*active.stop.borrow(), Some(reason));
                Some(active)
            } else {
                drop(active);
                None
            };
            let mut tail = EchoTail::default();
            assert!(!tail.matches(snapshot.reference.as_ref(), &mic));
            assert!(tail.matches(None, &mic));
            drop(pending);

            let mut successor = start();
            assert!(successor.begin_packet(&[0.; 960]));
            assert!(!tail.matches(successor.snapshot().reference.as_ref(), &mic));
            drop(successor);
            assert!(!tail.matches(None, &mic));
        }
    }

    #[test]
    fn stale_voice_evidence_cannot_interrupt_reused_stream_ids_other_rooms_or_muted_epochs() {
        for enabled in [true, false] {
            let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
            capture.acknowledge_resumed(0).unwrap();
            let service = AudioService::new(
                Arc::new(Mutex::new(capture)),
                Ma1260::new(Ma1260Connection::Simulation),
                Simulation,
                [ZoneState {
                    zone_id: "zone_living".into(),
                    room_id: "living".into(),
                    ma1260_zone: 1,
                    ..Default::default()
                }],
            )
            .unwrap()
            .with_barge_in(enabled);
            let start = || {
                let (slot, _rx) = service
                    .reserve_playback("zone_living", "reused", "reused")
                    .unwrap();
                service
                    .playbacks
                    .lock()
                    .unwrap()
                    .get_mut("zone_living")
                    .unwrap()
                    .speaking = true;
                let frame = service.playback_frame("zone_living").unwrap().unwrap();
                assert_eq!(frame.reference.is_some(), enabled);
                (slot, frame)
            };
            let (old, stale) = start();
            drop(old);
            let (slot, current) = start();
            let check = |room: &str, epoch, view: &PlaybackFrame, echo| {
                service
                    .observe_playback(
                        room,
                        epoch,
                        &[0.003; crate::dsp::FRAME_SAMPLES],
                        Some((
                            view,
                            Evidence {
                                wake: true,
                                echo,
                                ..Default::default()
                            },
                        )),
                    )
                    .unwrap()
            };
            assert_eq!(check("hall", 0, &current, false), 0);
            assert_eq!(check("living", 9, &current, false), 0);
            assert_eq!(check("living", 0, &stale, false), 0);
            assert_eq!(check("living", 0, &current, true), 0);
            assert!(service.speaking("zone_living").unwrap());
            assert_eq!(check("living", 0, &current, false), usize::from(enabled));
            assert_eq!(check("living", 0, &current, false), 0);
            assert_eq!(
                slot.retire().unwrap(),
                enabled.then_some(StopReason::BargeIn)
            );

            // Two loud frames before loss and one after it do not form
            // sustained evidence. A different room or epoch cannot reset
            // the new run of three loud frames in the active stream.
            let (slot, _) = start();
            let loud = || {
                service
                    .observe_capture_frame("living", 0, &[0.05; crate::dsp::FRAME_SAMPLES])
                    .unwrap()
            };
            assert_eq!(loud(), 0);
            assert_eq!(loud(), 0);
            service.reset_barge_in_after_loss("zone_living", 0).unwrap();
            assert_eq!(loud(), 0);
            service.reset_barge_in_after_loss("zone_hall", 0).unwrap();
            assert_eq!(loud(), 0);
            service.reset_barge_in_after_loss("zone_living", 9).unwrap();
            assert_eq!(loud(), usize::from(enabled));
            assert_eq!(
                slot.retire().unwrap(),
                enabled.then_some(StopReason::BargeIn)
            );
        }
    }

    #[test]
    fn playback_log_ids_keep_safe_uuids_and_replace_tokens_and_untrusted_strings() {
        let id = uuid::Uuid::new_v4().to_string();
        assert_eq!(playback_log_id(&id, "separate-token"), id);
        assert_ne!(playback_log_id(&id, &id), id);
        let id = playback_log_id("customer name\n", "separate-token");
        assert!(uuid::Uuid::parse_str(&id).is_ok());
    }

    #[tokio::test]
    async fn private_comparison_is_opt_in_without_a_dormant_capture_ring() {
        let capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
        let service = AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap();
        assert!(service.paired.is_none());
        let service = service.with_private_comparison(true);
        assert!(service.paired.is_some());
        assert!(service.with_private_comparison(false).paired.is_none());
    }

    #[tokio::test]
    async fn publication_counts_missing_subscribers_and_lag_separately() {
        let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
        capture.acknowledge_resumed(0).unwrap();
        let service = AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap();
        let event = || AudioUtterance {
            capture_epoch: 0,
            kind: UtteranceKind::Command as i32,
            ..Default::default()
        };
        assert!(!service.publish_utterance(event()).unwrap());

        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        for _ in 0..UTTERANCE_QUEUE + 2 {
            assert!(service.publish_utterance(event()).unwrap());
        }
        assert_eq!(
            stream.next().await.unwrap().unwrap_err().code(),
            tonic::Code::ResourceExhausted
        );

        let diagnostics = &service.diagnostics;
        assert_eq!(diagnostics.utterances_dropped.load(Relaxed), 1);
        assert_eq!(
            diagnostics.utterances_published.load(Relaxed),
            (UTTERANCE_QUEUE + 2) as u64
        );
        assert_eq!(diagnostics.utterances_lagged.load(Relaxed), 2);
        let health = || service.get_health(Request::new(Empty {}));
        assert!(
            health()
                .await
                .unwrap()
                .into_inner()
                .detail
                .contains("utterance_subscribers=1;")
        );
        drop(stream);
        assert!(
            health()
                .await
                .unwrap()
                .into_inner()
                .detail
                .contains("utterance_subscribers=0;")
        );
    }
}
