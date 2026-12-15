//! XVF input health from complete, consecutive raw PCM frames.

use crate::dsp::{FRAME_SAMPLES, SAMPLE_RATE};
use crate::traits::DspProbe;
use std::sync::Arc;
use tokio::task::JoinSet;
use tokio::time::{Duration, Instant};

mod repetition;

pub(crate) const RUN_FRAMES: usize = (6 * SAMPLE_RATE as usize).div_ceil(FRAME_SAMPLES);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrozenSignal {
    Zeros,
    Dc,
    Repeated,
}

impl FrozenSignal {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::Zeros => "dead_isoch_zeros",
            Self::Dc => "dead_isoch_dc",
            Self::Repeated => "repeated_pcm",
        }
    }
}

#[derive(Default)]
pub(crate) struct SignalWatchdog {
    identical: usize,
    clipped: usize,
    repetition: repetition::Repetition,
}

/// Space unavailable hardware checks even when the input produces a
/// burst of frames or the PCM stream repeatedly fails to open.
#[derive(Default, Debug)]
pub(crate) struct RecoveryBackoff {
    next: Option<(Instant, Duration)>,
}

impl RecoveryBackoff {
    const FIRST: Duration = Duration::from_secs(5);
    const MAX: Duration = Duration::from_secs(60);

    pub(crate) fn ready(&self) -> bool {
        self.next.is_none_or(|(due, _)| Instant::now() >= due)
    }

    pub(crate) fn defer(&mut self) -> Instant {
        let now = Instant::now();
        let delay = self
            .next
            .map_or(Self::FIRST, |(_, delay)| (delay * 2).min(Self::MAX));
        self.next = Some((now + delay, delay));
        now
    }
}

/// Never retire an otherwise live stream for digital silence or a stuck
/// block without checking physical mute first. A failed or stale read leaves
/// the PCM owner in place and retries with backoff only while still frozen.
pub(crate) struct FreezeCheck {
    probe: Option<Arc<dyn DspProbe>>,
    retry: RecoveryBackoff,
    task: JoinSet<Option<Instant>>,
}

impl FreezeCheck {
    pub(crate) fn new(probe: Option<Arc<dyn DspProbe>>) -> Self {
        Self {
            probe,
            retry: RecoveryBackoff::default(),
            task: JoinSet::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.retry = RecoveryBackoff::default();
        if !self.task.is_empty() {
            self.task = JoinSet::new();
        }
    }

    pub(crate) fn permitted(&mut self, idle: bool) -> bool {
        if !idle {
            // Even a completed read must be discarded across a busy turn.
            // Keep the cooldown so toggling busy cannot drive USB traffic.
            if !self.task.is_empty() {
                self.task = JoinSet::new();
            }
            return false;
        }
        if let Some(result) = self.task.try_join_next() {
            return matches!(result, Ok(Some(at)) if at.elapsed() < Duration::from_millis(250));
        }
        if self.task.is_empty()
            && self.retry.ready()
            && let Some(probe) = &self.probe
        {
            let now = self.retry.defer();
            let probe = Arc::clone(probe);
            self.task.spawn(async move {
                // Bound the entire read including dispatch and both pin arrays.
                probe.unmuted_for_recovery().await.then_some(now)
            });
        }
        false
    }
}

impl SignalWatchdog {
    /// `same` is the bitwise result over *all* pieces of one frame.
    /// Eligible to recover only while the fault persists. An active turn
    /// can safely defer recovery without queuing up a stale reboot.
    pub(crate) fn observe(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        same: bool,
    ) -> Option<FrozenSignal> {
        self.identical = if same {
            self.identical.saturating_add(1)
        } else {
            1
        };
        // At least 1% near the rails in every frame. Diagnostic only:
        // neither clipping nor a low RMS is a reason to restart capture.
        let near_rails = frame.iter().filter(|s| s.abs() >= 0.99).count();
        // A periodic digital source can be genuine. This observer has no
        // return channel to the clipping counters or recovery decision.
        self.repetition.observe(frame, same || near_rails > 0);
        self.clipped = if near_rails >= FRAME_SAMPLES.div_ceil(100) {
            self.clipped.saturating_add(1)
        } else {
            0
        };

        if self.identical < RUN_FRAMES {
            return None;
        }
        if !frame.iter().all(|s| s.to_bits() == frame[0].to_bits()) {
            Some(FrozenSignal::Repeated)
        } else if frame[0] == 0.0 {
            Some(FrozenSignal::Zeros)
        } else {
            Some(FrozenSignal::Dc)
        }
    }

    pub(crate) fn freeze_started(&self) -> bool {
        self.identical == RUN_FRAMES
    }

    pub(crate) fn clipping_started(&self) -> bool {
        self.clipped == RUN_FRAMES
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{PushError, capture_ring_with_frames};
    use std::hint::black_box;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    #[derive(Default)]
    struct Pins {
        reads: AtomicUsize,
        unmuted: AtomicBool,
    }

    #[tonic::async_trait]
    impl DspProbe for Pins {
        async fn read_azimuth(&self) -> Option<f32> {
            None
        }

        async fn unmuted_for_recovery(&self) -> bool {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.unmuted.load(Ordering::Relaxed)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_single_freeze_recovers_after_a_denied_stale_or_interrupted_check() {
        for (name, positive, age_ms, idle) in [
            ("read error or physical mute", false, 80, true),
            ("stale", true, 250, true),
            ("busy", true, 80, false),
        ] {
            let probe = Arc::new(Pins::default());
            probe.unmuted.store(positive, Ordering::Relaxed);
            let mut check = FreezeCheck::new(Some(probe.clone()));
            assert!(!check.permitted(true));
            tokio::task::yield_now().await;
            assert_eq!(probe.reads.load(Ordering::Relaxed), 1);
            tokio::time::advance(Duration::from_millis(age_ms)).await;
            assert!(!check.permitted(idle), "{name}");
            probe.unmuted.store(true, Ordering::Relaxed);
            tokio::time::advance(Duration::from_millis(4999 - age_ms)).await;
            assert!(!check.permitted(true));
            tokio::task::yield_now().await;
            assert_eq!(probe.reads.load(Ordering::Relaxed), 1, "{name}");
            tokio::time::advance(Duration::from_millis(1)).await;
            assert!(!check.permitted(true));
            tokio::task::yield_now().await;
            assert_eq!(probe.reads.load(Ordering::Relaxed), 2, "{name}");
            assert!(check.permitted(true), "{name}");
            assert!(!check.permitted(true), "a result cannot be reused");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn persistent_mute_limits_freeze_checks_and_never_grants_a_restart() {
        let probe = Arc::new(Pins::default());
        let mut check = FreezeCheck::new(Some(probe.clone()));
        let mut polls = Vec::new();
        // An accelerated hour at 12.5 complete frames per second, no GPIO
        // response ever proves it is safe to retire this PCM owner.
        for frame in 0..45_000 {
            assert!(!check.permitted(true));
            tokio::time::advance(Duration::from_millis(80)).await;
            if probe.reads.load(Ordering::Relaxed) > polls.len() {
                polls.push(frame * 80);
            }
        }
        assert_eq!(polls.len(), 63);
        assert_eq!(&polls[..6], &[0, 5040, 15040, 35040, 75040, 135040]);
        assert!(polls[4..].windows(2).all(|p| p[1] - p[0] >= 60_000));
        assert!(!check.permitted(false));
        tokio::time::advance(Duration::from_secs(80)).await;
        assert!(!check.permitted(false));
        tokio::task::yield_now().await;
        assert_eq!(probe.reads.load(Ordering::Relaxed), 63);
        eprintln!(
            "freeze_checks_per_hour={} first_ms={:?}",
            polls.len(),
            &polls[..6]
        );
    }

    /// Same full queue and input with the previous zero-only check and
    /// the new supervisor. Timings are diagnostic, never a CI threshold.
    #[tokio::test]
    async fn saturated_capture_queue_preserves_exact_runs() {
        const QUEUE: usize = 24;
        const BURSTS: usize = 64;
        const LAST: usize = FRAME_SAMPLES - 1;
        for (name, peak, varying) in [
            ("first", 0.002, Some(0)),
            ("last", 0.002, Some(LAST)),
            ("clipping", 0.999, Some(LAST)),
            ("dc", 0.002, None),
        ] {
            for enabled in [false, true] {
                let (mut tx, mut rx) = capture_ring_with_frames(QUEUE);
                let mut input = [peak; FRAME_SAMPLES];
                let mut frame = [0.; FRAME_SAMPLES];
                let mut watch = SignalWatchdog::default();
                let mut alerts = (0, 0);
                let started = Instant::now();
                for _ in 0..BURSTS {
                    for _ in 0..QUEUE {
                        if let Some(index) = varying {
                            input[index] = -input[index];
                        }
                        assert!(tx.try_push(black_box(&input)).is_ok());
                    }
                    assert_eq!(tx.try_push(&input), Err(PushError::Full));
                    for _ in 0..QUEUE {
                        let (n, same) = rx.read_comparing(&mut frame, enabled).await;
                        assert_eq!(n, FRAME_SAMPLES);
                        if enabled {
                            black_box(watch.observe(&frame, same));
                            alerts.0 += usize::from(watch.freeze_started());
                            alerts.1 += usize::from(watch.clipping_started());
                        } else {
                            black_box(frame.iter().all(|&s| s == 0.));
                        }
                    }
                }
                let elapsed = started.elapsed();
                assert_eq!(alerts.0, usize::from(enabled && varying.is_none()));
                assert_eq!(alerts.1, usize::from(enabled && peak >= 0.99));
                eprintln!(
                    "{name} enabled={enabled} frames={} ns_per_frame={} state_bytes={}",
                    BURSTS * QUEUE,
                    elapsed.as_nanos() / (BURSTS * QUEUE) as u128,
                    std::mem::size_of::<SignalWatchdog>()
                );
            }
        }
    }
}

#[cfg(test)]
mod repetition_tests;
