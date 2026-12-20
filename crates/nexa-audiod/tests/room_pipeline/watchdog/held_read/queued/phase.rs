//! HF65-E. Leave the same partial period at three successive frontiers.
//! Unlike pressure.rs, the ring never empties during the fresh GPIO check.
use super::*;

const REST: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Frozen,
    LastChanged,
    PhaseShift,
    Expired,
    Muted,
    Busy,
    Disconnect,
}

struct Witness {
    case: Case,
    level: f32,
    inferred: Arc<AtomicUsize>,
    resume: blocking::Receiver<usize>,
}

impl WakeEngine for Witness {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let n = self.inferred.load(Ordering::Relaxed) + 1;
        assert_eq!(samples.len(), FRAME_SAMPLES);
        let change = if self.case == Case::LastChanged {
            REST - 1
        } else {
            FRAME_SAMPLES - 1
        };
        for (i, sample) in samples.iter().enumerate() {
            let expected = if n == 79 && i == change {
                LSB
            } else {
                self.level
            };
            assert_eq!(
                sample.to_bits(),
                expected.to_bits(),
                "frame {n}, sample {i}"
            );
        }
        self.inferred.store(n, Ordering::Release);
        // The real consumer already checked the ring and can't take another
        // sample until the producer has fenced all four following writes.
        if (75..=77).contains(&n) {
            assert_eq!(
                self.resume.recv_timeout(Duration::from_secs(10)).unwrap(),
                n
            );
        }
        Ok(if n == 77 && self.case == Case::Busy {
            0.9
        } else {
            0.
        })
    }
}

async fn phase(case: Case) {
    let seen = Arc::new(AtomicUsize::new(0));
    let (resume, held) = blocking::channel();
    let level = if case == Case::Busy { 0.02 } else { 0. };
    let rig = Rig::start(
        Detector,
        Witness {
            case,
            level,
            inferred: seen.clone(),
            resume: held,
        },
    );
    let events = &rig.events;
    events
        .allow_recovery
        .store(case != Case::Muted, Ordering::Relaxed);
    let (release, wait) = oneshot::channel();
    let (answered, mut reply) = oneshot::channel();
    *events.held.lock().unwrap() = Some(Pins {
        release: wait,
        answered,
    });
    let inferred = || seen.load(Ordering::Acquire);
    let stopped = || events.stops.load(Ordering::Relaxed) != 0;

    rig.send(Wave::Dc(level), 75).await;
    until(|| inferred() == 75 && events.checks.load(Ordering::Relaxed) == 1).await;
    let dispatch = Clock::now();
    // #75 had no residue when it started the check. Establish it during
    // inference, then feed exactly four 20 ms periods per complete frame.
    enqueue(&rig, Wave::Fragment(level, REST)).await;
    advance(Duration::from_millis(20)).await;
    release.send(()).unwrap();
    until(|| reply.try_recv().is_ok()).await;
    for n in 76..=78 {
        for period in 1..=4 {
            if (n, period) != (76, 1) {
                advance(Duration::from_millis(20)).await;
            }
            if (n, period, case) == (78, 4, Case::LastChanged) {
                enqueue(&rig, Wave::Fragment(level, PERIOD - 1)).await;
                enqueue(&rig, Wave::Fragment(LSB, 1)).await;
            } else {
                enqueue(&rig, Wave::Fragment(level, PERIOD)).await;
            }
        }
        if n == 78 {
            match case {
                Case::PhaseShift => enqueue(&rig, Wave::Fragment(level, 1)).await,
                Case::Expired => advance(Duration::from_millis(10)).await,
                Case::Disconnect => {
                    // Lose the transport with #78 and its prefix queued.
                    // This causes a reopen, never a firmware recovery.
                    rig.tx.send(None).await.unwrap();
                    until(|| rig.tx.capacity() == rig.tx.max_capacity()).await;
                }
                _ => {}
            }
        }
        assert_eq!(rig.status().await.frames_captured, (n - 1) as u64);
        assert!(!stopped());
        resume.send(n - 1).unwrap();
        until(|| stopped() || inferred() == n).await;
        if n < 78 {
            assert!(
                !stopped(),
                "retired after only {} partial frontiers",
                n - 75
            );
        }
    }

    let age = Duration::from_millis(if case == Case::Expired { 250 } else { 240 });
    assert_eq!(dispatch.elapsed(), age);
    if stopped() {
        let deadline = Instant::now() + Duration::from_secs(10);
        while rig.status().await.recoveries == 0 {
            assert!(Instant::now() < deadline, "no recovery status");
            tokio::task::yield_now().await;
        }
    } else if !matches!(case, Case::Frozen | Case::Disconnect) {
        // Complete #79 with exactly one differing sample. In LastChanged
        // it must still be at the last position of the previously inspected
        // prefix. This also fences the negative result past #78 inference.
        if case == Case::LastChanged {
            rig.send(Wave::Fragment(level, FRAME_SAMPLES - REST), 1)
                .await;
        } else {
            let pending = REST + usize::from(case == Case::PhaseShift);
            enqueue(&rig, Wave::Fragment(level, FRAME_SAMPLES - pending - 1)).await;
            rig.send(Wave::Fragment(LSB, 1), 1).await;
        }
        until(|| stopped() || inferred() == 79).await;
    }
    let status = rig.status().await;
    let attempts = events.attempts.lock().unwrap().clone();
    let result = (
        status.frames_captured,
        inferred(),
        status.signal_faults.unwrap().frozen,
        events.stops.load(Ordering::Relaxed),
        attempts.len(),
        events.reboots.load(Ordering::Relaxed),
        status.recoveries,
    );
    assert_eq!(dispatch.elapsed(), age);
    assert_eq!(events.checks.load(Ordering::Relaxed), 1);
    assert_eq!(status.wake.unwrap().detected, u64::from(case == Case::Busy));
    rig.stop().await;
    let expected = match case {
        Case::Frozen => (78, 77, 4, 1, 1, 1, 1),
        Case::Disconnect => (77, 77, 3, 1, 0, 0, 1),
        _ => (79, 79, 4, 0, 0, 0, 0),
    };
    assert_eq!(result, expected, "{case:?} at {age:?}");
    if case == Case::Frozen {
        assert_eq!(attempts, [dispatch + age]);
    }
}

#[tokio::test(start_paused = true)]
async fn three_identical_partial_frontiers_recover_before_gpio_expires() {
    phase(Case::Frozen).await;
}

#[tokio::test(start_paused = true)]
async fn a_difference_at_the_last_pending_sample_vetoes_recovery() {
    phase(Case::LastChanged).await;
}

#[tokio::test(start_paused = true)]
async fn the_third_frontier_must_preserve_the_exact_phase() {
    phase(Case::PhaseShift).await;
}

#[tokio::test(start_paused = true)]
async fn a_stable_phase_does_not_renew_gpio_at_250_ms() {
    phase(Case::Expired).await;
}

#[tokio::test(start_paused = true)]
async fn a_stable_phase_does_not_override_a_muted_pin() {
    phase(Case::Muted).await;
}

#[tokio::test(start_paused = true)]
async fn a_turn_started_between_frontiers_vetoes_recovery() {
    phase(Case::Busy).await;
}

#[tokio::test(start_paused = true)]
async fn transport_loss_with_a_pending_prefix_is_not_a_frozen_reboot() {
    phase(Case::Disconnect).await;
}
