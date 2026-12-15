//! XVF input health from complete, consecutive raw PCM frames.

use crate::dsp::{FRAME_SAMPLES, SAMPLE_RATE};
use crate::traits::DspProbe;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::task::JoinSet;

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
}

/// Never retire an otherwise live stream for digital silence or a stuck
/// block without checking physical mute first. One background preflight per
/// uninterrupted run. A failed read leaves the current PCM owner in place.
pub(crate) struct FreezeCheck {
    probe: Option<Arc<dyn DspProbe>>,
    requested: bool,
    task: JoinSet<Option<Instant>>,
}

impl FreezeCheck {
    pub(crate) fn new(probe: Option<Arc<dyn DspProbe>>) -> Self {
        Self {
            probe,
            requested: false,
            task: JoinSet::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        if self.requested {
            self.requested = false;
            self.task = JoinSet::new();
        }
    }

    pub(crate) fn permitted(&mut self, idle: bool) -> bool {
        if !idle {
            if !self.task.is_empty() {
                self.task = JoinSet::new();
            }
            return false;
        }
        if let Some(result) = self.task.try_join_next() {
            return matches!(result, Ok(Some(at)) if at.elapsed() < Duration::from_millis(250));
        }
        if !self.requested
            && let Some(probe) = &self.probe
        {
            self.requested = true;
            let probe = Arc::clone(probe);
            self.task
                .spawn(async move { probe.unmuted_for_recovery().await.then(Instant::now) });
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
    use std::time::Instant;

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
