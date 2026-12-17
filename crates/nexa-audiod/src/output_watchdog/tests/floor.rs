//! HF11. Characterize the preflight only. No hardware, VAD, recovery
//! permission, capture retirement or USB operation is simulated here.
use super::*;
use crate::dsp::FRAME_SAMPLES;
use crate::ring::capture_ring_with_frames;
use crate::signal_watchdog::SignalWatchdog;
use nexa_proto::v1::SignalFaultFrames;

const TICK: Duration = Duration::from_millis(80);

fn pins(stalled: bool, unmuted: bool) -> Arc<Probe> {
    Arc::new(Probe {
        reads: AtomicUsize::new(0),
        stalled,
        unmuted,
    })
}

#[tokio::test(start_paused = true)]
async fn repeated_failed_opens_defer_the_first_probe_while_frames_stay_at_floor() {
    // One event is the result of *both* opens returning EPROTO. Give the
    // monitor the most favorable conditions: quiet, no playback lock held,
    // hardware budget available, and a probe which would corroborate.
    // At 20 s intervals the final pair is at 340 s, then stop retrying.
    for (pairs, last, probe_at) in [(0, 4499, None), (1, 376, Some(375)), (18, 4626, Some(4625))] {
        let probe = pins(true, true);
        let mut monitor = OutputMonitor::new(Arc::default(), probe.clone());
        let start = Instant::now();
        let (mut tx, mut rx) = capture_ring_with_frames(1);
        let mut watch = SignalWatchdog::default();
        let mut faults = SignalFaultFrames::default();
        let mut raw = [0.; FRAME_SAMPLES];
        let mut block = [0.; FRAME_SAMPLES];
        let mut failures = 0;
        for i in 0_u32..=last {
            // Flip the sign of one sample at one LSB. Keep energy fixed
            // and let the actual ring determine bitwise equality.
            let value = if i.is_multiple_of(2) { 1. } else { -1. };
            block[FRAME_SAMPLES - 1] = value / 32768.;
            assert!(tx.try_push(&block).is_ok());
            let (n, same) = rx.read_comparing(&mut raw, i > 0).await;
            assert_eq!((n, same), (FRAME_SAMPLES, false));
            assert_eq!(watch.capture(&raw, same, &mut faults, true), None);
            assert!(watch.at_floor());

            let now = start + TICK * i;
            if i.is_multiple_of(250) && failures < pairs {
                monitor.watchdog.opened(true, now);
                failures += 1;
            }
            let slot = monitor.observe(true, now);
            // A pending task would refute the absence of a probe, even
            // before its first poll. Resolve the immediate double before
            // checking the preflight on the following frame.
            assert_eq!(!monitor.check.is_empty(), Some(i) == probe_at);
            if Some(i) == probe_at {
                tokio::task::yield_now().await;
                assert_eq!(probe.reads.load(Ordering::Relaxed), 1);
            }
            assert_eq!(slot.is_some(), probe_at.is_some() && i == last);
            if i == 4499 {
                assert_eq!(faults.near_zero, 4426);
                assert_eq!(probe.reads.load(Ordering::Relaxed), 0);
            }
        }
        assert_eq!(failures, pairs);
        assert_eq!(faults.frozen, 0);
        assert_eq!(faults.near_zero, u64::from(last + 1 - 74));
        assert_eq!(
            probe.reads.load(Ordering::Relaxed),
            usize::from(probe_at.is_some())
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_denied_probe_requires_a_fresh_double_failure_before_a_retry() {
    for (stalled, unmuted) in [(true, false), (false, true)] {
        let probe = pins(stalled, unmuted);
        let mut monitor = OutputMonitor::new(Arc::default(), probe.clone());
        let start = Instant::now();
        monitor.watchdog.opened(true, start);
        let due = start + Duration::from_secs(30);
        assert!(monitor.observe(true, due).is_none());
        tokio::task::yield_now().await;
        assert!(monitor.observe(true, due + TICK).is_none());
        assert_eq!(probe.reads.load(Ordering::Relaxed), 1);

        // Same output zone, newly readable pins and a corroborating probe.
        // Replacing only the double cannot grant a second try on stale evidence.
        let fresh = pins(true, true);
        monitor.probe = fresh.clone();
        let later = start + Duration::from_secs(120);
        assert!(monitor.observe(true, later).is_none());
        assert!(monitor.check.is_empty());
        assert_eq!(fresh.reads.load(Ordering::Relaxed), 0);

        // A fresh double failure can schedule a new preflight. Neither
        // the prior veto nor elapsed time alone spends an hourly attempt.
        monitor.watchdog.opened(true, later);
        let next = later + Duration::from_secs(30);
        assert!(monitor.observe(true, next).is_none());
        tokio::task::yield_now().await;
        assert_eq!(fresh.reads.load(Ordering::Relaxed), 1);
        assert!(monitor.observe(true, next + TICK).is_some());
    }
}
