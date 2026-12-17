//! Recover an XVF whose capture stream is live but whose USB control endpoint is stuck.
//! A failed playback is evidence for a probe, never a request to replay audio.
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{OwnedRwLockWriteGuard, RwLock, RwLockReadGuard};
use tokio::task::JoinSet;
use tokio::time::Instant;

use crate::traits::DspProbe;

const SETTLE: Duration = Duration::from_secs(30);
const QUIET: Duration = Duration::from_secs(5);
const EXPIRY: Duration = Duration::from_secs(300);
const COOLDOWN: Duration = Duration::from_secs(3600);

#[derive(Debug, Default)]
struct Evidence {
    failed: Option<Instant>,
    attempted: Option<Instant>,
}

/// One per playback zone. A new open invalidates the previous diagnosis.
#[derive(Debug, Default)]
pub(crate) struct OutputWatchdog {
    evidence: Mutex<Evidence>,
    access: Arc<RwLock<()>>,
}

impl OutputWatchdog {
    pub(crate) async fn playback(&self) -> RwLockReadGuard<'_, ()> {
        self.access.read().await
    }

    pub(crate) fn firmware_slot(
        &self,
    ) -> Result<OwnedRwLockWriteGuard<()>, tokio::sync::TryLockError> {
        Arc::clone(&self.access).try_write_owned()
    }

    pub(crate) fn opened(&self, repeated_protocol_error: bool, now: Instant) {
        let mut evidence = self
            .evidence
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        evidence.failed = repeated_protocol_error.then_some(now);
    }

    /// A stalled device may already be unable to start capture after a restart.
    /// This fallback shares the same lease and hourly budget as playback recovery.
    pub(crate) fn after_failed_reboot(&self, now: Instant) -> Option<OwnedRwLockWriteGuard<()>> {
        let guard = Arc::clone(&self.access).try_write_owned().ok()?;
        let mut evidence = self.evidence.lock().ok()?;
        if evidence
            .attempted
            .is_some_and(|at| now.saturating_duration_since(at) < COOLDOWN)
        {
            return None;
        }
        evidence.failed = None;
        evidence.attempted = Some(now);
        Some(guard)
    }

    fn pending(&self, now: Instant) -> Option<Instant> {
        let evidence = self.evidence.lock().ok()?;
        let failed = evidence.failed?;
        let age = now.saturating_duration_since(failed);
        ((SETTLE..EXPIRY).contains(&age)
            && evidence
                .attempted
                .is_none_or(|at| now.saturating_duration_since(at) >= COOLDOWN))
        .then_some(failed)
    }

    fn finish_probe(
        &self,
        failed: Instant,
        stalled: bool,
        now: Instant,
    ) -> Option<OwnedRwLockWriteGuard<()>> {
        let guard = Arc::clone(&self.access).try_write_owned().ok()?;
        if self.pending(now) != Some(failed) {
            return None;
        }
        let mut evidence = self.evidence.lock().ok()?;
        evidence.failed = None;
        if !stalled {
            return None;
        }
        evidence.attempted = Some(now);
        Some(guard)
    }
}

/// Session-local probe. The frame loop only polls completion and never waits for USB.
pub(crate) struct OutputMonitor {
    watchdog: Arc<OutputWatchdog>,
    probe: Arc<dyn DspProbe>,
    check: JoinSet<(Instant, bool)>,
    active_at: Instant,
}

impl OutputMonitor {
    pub(crate) fn new(watchdog: Arc<OutputWatchdog>, probe: Arc<dyn DspProbe>) -> Self {
        Self {
            watchdog,
            probe,
            check: JoinSet::new(),
            active_at: Instant::now(),
        }
    }

    pub(crate) fn observe(
        &mut self,
        quiet: bool,
        now: Instant,
    ) -> Option<OwnedRwLockWriteGuard<()>> {
        if !quiet {
            self.active_at = now;
            if !self.check.is_empty() {
                // A wake or speech during the read invalidates its result, even if it finished.
                self.check = JoinSet::new();
            }
            return None;
        }
        if now.saturating_duration_since(self.active_at) < QUIET {
            return None;
        }
        if let Some(result) = self.check.try_join_next() {
            return match result {
                Ok((failed, stalled)) => self.watchdog.finish_probe(failed, stalled, now),
                Err(error) => {
                    tracing::warn!(%error, "XVF control probe task failed");
                    self.active_at = now;
                    None
                }
            };
        }
        if self.check.is_empty()
            && let Some(failed) = self.watchdog.pending(now)
            && self.watchdog.access.try_write().is_ok()
        {
            let probe = Arc::clone(&self.probe);
            self.check.spawn(async move {
                // An unreadable mute state is not permission to retire
                // working capture, even with proven playback trouble.
                let ready = probe.control_stalled().await && probe.unmuted_for_recovery().await;
                (failed, ready)
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    mod floor;

    struct Probe {
        reads: AtomicUsize,
        stalled: bool,
        unmuted: bool,
    }

    #[tonic::async_trait]
    impl DspProbe for Probe {
        async fn read_azimuth(&self) -> Option<f32> {
            None
        }

        async fn control_stalled(&self) -> bool {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.stalled
        }

        async fn unmuted_for_recovery(&self) -> bool {
            self.unmuted
        }
    }

    #[tokio::test]
    async fn probe_requires_quiet_and_two_independent_faults() {
        for (stalled, unmuted) in [(true, true), (true, false), (false, true)] {
            let watchdog = Arc::new(OutputWatchdog::default());
            let probe = Arc::new(Probe {
                reads: AtomicUsize::new(0),
                stalled,
                unmuted,
            });
            let mut monitor = OutputMonitor::new(Arc::clone(&watchdog), probe.clone());
            let now = Instant::now();
            watchdog.opened(true, now);
            assert!(
                monitor
                    .observe(true, now + SETTLE - Duration::from_secs(1))
                    .is_none()
            );
            assert!(monitor.check.is_empty());
            let due = now + SETTLE;
            assert!(monitor.observe(true, due).is_none());
            tokio::task::yield_now().await;
            assert_eq!(probe.reads.load(Ordering::Relaxed), 1);
            // A wake arriving between a completed read and the next frame vetoes the reset.
            assert!(monitor.observe(false, due).is_none());
            assert!(monitor.observe(true, due + QUIET / 2).is_none());
            assert!(monitor.check.is_empty());
            assert!(monitor.observe(true, due + QUIET).is_none());
            tokio::task::yield_now().await;
            assert_eq!(probe.reads.load(Ordering::Relaxed), 2);
            let guard = monitor.observe(true, due + QUIET);
            assert_eq!(guard.is_some(), stalled && unmuted);
            assert!(watchdog.pending(due + QUIET).is_none());
            assert_eq!(watchdog.access.try_read().is_err(), stalled && unmuted);
            drop(guard);
            assert!(watchdog.access.try_read().is_ok());
        }
    }

    #[tokio::test]
    async fn active_playback_stale_probe_and_cooldown_never_reset_an_output() {
        let watchdog = OutputWatchdog::default();
        let now = Instant::now();
        watchdog.opened(true, now);
        let playing = watchdog.playback().await;
        assert!(watchdog.firmware_slot().is_err());
        assert!(watchdog.after_failed_reboot(now).is_none());
        assert!(watchdog.finish_probe(now, true, now + SETTLE).is_none());
        watchdog.opened(false, now + SETTLE);
        drop(playing);
        assert!(watchdog.finish_probe(now, true, now + SETTLE).is_none());
        let failed = now + SETTLE;
        watchdog.opened(true, failed);
        assert!(watchdog.finish_probe(now, true, failed + SETTLE).is_none());
        assert!(watchdog.pending(failed + EXPIRY).is_none());
        let attempt = failed + SETTLE;
        assert!(watchdog.finish_probe(failed, true, attempt).is_some());
        assert!(watchdog.after_failed_reboot(attempt + SETTLE).is_none());
        watchdog.opened(true, attempt + SETTLE);
        assert!(watchdog.pending(attempt + SETTLE * 2).is_none());
        watchdog.opened(true, attempt + COOLDOWN - SETTLE);
        assert!(watchdog.pending(attempt + COOLDOWN).is_some());
        assert!(watchdog.after_failed_reboot(attempt + COOLDOWN).is_some());
        assert!(watchdog.pending(attempt + COOLDOWN).is_none());
    }
}
