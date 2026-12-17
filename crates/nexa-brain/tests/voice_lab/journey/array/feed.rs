//! One absolute clock for four mono producers. EOF is a pause, never PCM.
use super::*;
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::traits::{CaptureCounters, CaptureSource};
use std::sync::OnceLock;
use tokio::sync::Barrier;
use tokio::time::{sleep_until, timeout_at};

pub(super) const PERIOD: Duration = Duration::from_millis(80);
// Strictly below the 2 s FRAME_TIMEOUT. Shutdown invalidates outstanding
// command-tail readers, even with an Arc to the service still alive.
pub(super) const DRAIN: Duration = Duration::from_millis(1800);

pub(super) fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

pub(super) fn validate(waves: &Waves) -> LabResult<u32> {
    let n = waves[0].len();
    if n == 0
        || !n.is_multiple_of(FRAME_SAMPLES)
        || waves
            .iter()
            .any(|w| w.len() != n || w.iter().any(|v| !v.is_finite()))
    {
        return Err("FJ1 invalid wave geometry".into());
    }
    Ok(u32::try_from(n / FRAME_SAMPLES)?)
}

pub(super) struct Launch {
    gate: Barrier,
    origin: OnceLock<Instant>,
    first_end: OnceLock<Instant>,
    eof: Notify,
}

impl Launch {
    pub(super) fn new() -> Self {
        Self {
            gate: Barrier::new(ROOMS.len() + 1),
            origin: OnceLock::new(),
            first_end: OnceLock::new(),
            eof: Notify::new(),
        }
    }

    async fn start(&self) -> Instant {
        self.gate.wait().await;
        *self.origin.get_or_init(Instant::now)
    }

    fn finished(&self, end: Instant) {
        if self.first_end.set(end).is_ok() {
            self.eof.notify_one();
        }
    }

    pub(super) async fn observe(&self, frames: u32) -> LabResult<Instant> {
        let origin = timeout(Duration::from_secs(2), self.start()).await?;
        timeout_at(
            origin + PERIOD * frames + Duration::from_secs(2),
            self.eof.notified(),
        )
        .await?;
        let end = *self.first_end.get().ok_or("FJ1 missing EOF")?;
        sleep_until(end + DRAIN).await;
        Ok(end)
    }
}

#[derive(Default)]
struct Counts {
    lag_us: Vec<u64>,
    wake_us: Vec<u64>,
    extra_frames: usize,
    primary_high: usize,
    extra_high: usize,
}

#[derive(Default)]
pub(super) struct Meter {
    pub(super) ready: Notify,
    counts: Mutex<Counts>,
}

impl Meter {
    pub(super) fn inferred(
        &self,
        primary: f32,
        extra: Option<f32>,
        cost: Duration,
    ) -> Result<(), AudioError> {
        if !(0.0..=1.0).contains(&primary) || extra.is_some_and(|s| !(0.0..=1.0).contains(&s)) {
            return Err(AudioError::Rejected);
        }
        let mut c = self.counts.lock().map_err(|_| AudioError::Unavailable)?;
        c.wake_us.push(micros(cost));
        c.extra_frames += usize::from(extra.is_some());
        c.primary_high += usize::from(primary >= THRESHOLD);
        c.extra_high += usize::from(extra.is_some_and(|s| s >= 0.55));
        Ok(())
    }

    pub(super) fn report(
        &self,
        mic: &MicrophoneRoomStatus,
        frames: u32,
        desk: bool,
    ) -> LabResult<Value> {
        let c = self.counts.lock().map_err(|_| "FJ1 meter unavailable")?;
        let w = mic.wake.as_ref().ok_or("FJ1 missing counters")?;
        let observed = w.guard_normal_frames + w.guard_strict_frames + w.guard_cooldown_frames;
        let complete = mic.recoveries == 0
            && observed == u64::from(frames)
            && mic.frames_captured == observed
            && c.lag_us.len() == frames as usize
            && c.wake_us.len() == frames as usize
            && c.extra_frames == if desk { frames as usize } else { 0 };
        // Public drops may occur before selection. Neither a balanced ledger
        // nor complete consumption certifies a Quiet tail or a subscriber read.
        let resolved = w.published + w.dropped + w.no_speech + w.incomplete + w.yielded;
        Ok(json!({
            "id":mic.room_id, "frames":mic.frames_captured,
            "submitted":c.lag_us.len(), "inferred":c.wake_us.len(), "observed":observed,
            "frames_complete":complete, "recoveries":mic.recoveries,
            "lag_us":c.lag_us, "wake_us":c.wake_us, "extra_frames":c.extra_frames,
            "primary_high":c.primary_high, "extra_high":c.extra_high,
            "detected":w.detected, "selected":w.selected, "published":w.published,
            "dropped":w.dropped, "no_speech":w.no_speech, "incomplete":w.incomplete,
            "yielded":w.yielded, "recovered":w.recovered,
            "guard_blocked_frames":w.guard_blocked_frames,
            "playback_blocked_frames":w.playback_blocked_frames,
            "selected_unpublished":w.selected.saturating_sub(w.published),
            "unresolved_min":w.detected.saturating_sub(resolved),
        }))
    }
}

pub(super) struct Feed {
    launch: Arc<Launch>,
    meter: Arc<Meter>,
    pcm: Arc<[f32]>,
}

impl Feed {
    pub(super) fn new(launch: Arc<Launch>, meter: Arc<Meter>, pcm: Arc<[f32]>) -> Self {
        Self { launch, meter, pcm }
    }
}

impl CaptureSource for Feed {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut tx: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        // The runtime invokes reset on both models before reading any frame.
        self.meter.ready.notified().await;
        let origin = self.launch.start().await;
        let frames = self.pcm.as_chunks::<FRAME_SAMPLES>().0;
        for (i, frame) in frames.iter().enumerate() {
            let due = origin + PERIOD * (i + 1) as u32;
            sleep_until(due).await;
            tx.push(frame).await.map_err(|_| AudioError::Unavailable)?;
            let now = Instant::now();
            if i + 1 == frames.len() {
                self.launch.finished(now);
            }
            self.meter
                .counts
                .lock()
                .map_err(|_| AudioError::Unavailable)?
                .lag_us
                .push(micros(now.saturating_duration_since(due)));
        }
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}
