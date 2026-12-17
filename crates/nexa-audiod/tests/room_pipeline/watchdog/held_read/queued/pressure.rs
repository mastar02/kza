//! HW17-Q. Hold two consecutive inferences. The second starts *after*
//! the watchdog has measured the backlog, while the producer is still live.
use super::*;
use tracing_subscriber::layer::SubscriberExt;

#[derive(Debug, Clone, Copy)]
enum Refill {
    Frozen,
    LastSampleChanged,
    FrozenPeriod,
    LastPeriodSampleChanged,
}

struct HoldBoth {
    seen: Arc<AtomicUsize>,
    resume: blocking::Receiver<usize>,
    changed_at: Option<usize>,
}

impl WakeEngine for HoldBoth {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let n = self.seen.load(Ordering::Relaxed) + 1;
        assert_eq!(samples.len(), FRAME_SAMPLES);
        for (i, sample) in samples.iter().enumerate() {
            let expected = if n == 78 && self.changed_at == Some(i) {
                LSB
            } else {
                0.
            };
            assert_eq!(
                sample.to_bits(),
                expected.to_bits(),
                "frame {n}, sample {i}"
            );
        }
        self.seen.store(n, Ordering::Release);
        if matches!(n, 75 | 76) {
            assert_eq!(
                self.resume.recv_timeout(Duration::from_secs(10)).unwrap(),
                n
            );
        }
        // As in held_read::Marker, fence the last call back on the room task.
        Ok(if n == 78 { 0.2 } else { 0. })
    }
}

async fn replenish(refill: Refill) {
    let processed = Arc::new(AtomicBool::new(false));
    let reporter = tracing_subscriber::registry().with(Processed(processed.clone()));
    let _guard = tracing::subscriber::set_default(reporter);
    let seen = Arc::new(AtomicUsize::new(0));
    let (resume, held) = blocking::channel();
    let changed_at = match refill {
        Refill::Frozen | Refill::FrozenPeriod => None,
        Refill::LastSampleChanged => Some(FRAME_SAMPLES - 1),
        Refill::LastPeriodSampleChanged => Some(PERIOD - 1),
    };
    let rig = Rig::start(
        Simulation,
        HoldBoth {
            seen: seen.clone(),
            resume: held,
            changed_at,
        },
    );
    let events = &rig.events;
    let stopped = || events.stops.load(Ordering::Relaxed) != 0;
    let inferred = || seen.load(Ordering::Acquire);
    let (release, wait) = oneshot::channel();
    let (answered, mut reply) = oneshot::channel();
    *events.held.lock().unwrap() = Some(Pins {
        release: wait,
        answered,
    });

    rig.send(ZERO, 75).await;
    until(|| inferred() == 75 && events.checks.load(Ordering::Relaxed) == 1).await;
    let dispatch = Clock::now();
    advance(Duration::from_millis(20)).await;
    release.send(()).unwrap();
    until(|| reply.try_recv().is_ok()).await;
    advance(Duration::from_millis(60)).await;
    enqueue(&rig, ZERO).await; // #76
    advance(Duration::from_millis(80)).await;
    enqueue(&rig, ZERO).await; // #77
    assert_eq!(rig.status().await.frames_captured, 75);

    resume.send(75).unwrap();
    until(|| stopped() || inferred() == 76).await;
    assert!(!stopped());
    assert_eq!(dispatch.elapsed(), Duration::from_millis(160));
    // #76 took its snapshot with #77 still queued. Refill behind #77
    // after the snapshot but before #77 can be consumed.
    let fragment = matches!(
        refill,
        Refill::FrozenPeriod | Refill::LastPeriodSampleChanged
    );
    if fragment {
        advance(Duration::from_millis(20)).await;
        enqueue(&rig, Wave::Fragment(0., PERIOD - 1)).await;
        let last = if changed_at.is_some() { LSB } else { 0. };
        enqueue(&rig, Wave::Fragment(last, 1)).await;
    } else {
        advance(Duration::from_millis(80)).await;
        enqueue(
            &rig,
            if changed_at.is_some() {
                Wave::Quiet
            } else {
                ZERO
            },
        )
        .await;
        advance(Duration::from_millis(9)).await;
    }
    assert_eq!(rig.status().await.frames_captured, 76);
    assert!(!stopped());
    resume.send(76).unwrap();

    if fragment {
        // An incomplete tail cannot corroborate even an identical prefix.
        until(|| stopped() || inferred() == 77).await;
        assert!(!stopped());
        assert_eq!(rig.status().await.frames_captured, 77);
        advance(Duration::from_millis(60)).await;
        // The final write itself can retire the producer. Fence on the
        // room outcome below, not a subsequent message to the source.
        rig.send(Wave::Fragment(0., FRAME_SAMPLES - PERIOD), 1)
            .await;
    }
    until(|| stopped() || processed.load(Ordering::Acquire)).await;
    if stopped() {
        until(|| events.reboots.load(Ordering::Relaxed) == 1).await;
    }
    // Neither expiry at 250 ms nor the unrelated read timeout can intervene.
    let age = Duration::from_millis(if fragment { 240 } else { 249 });
    assert_eq!(dispatch.elapsed(), age);
    assert!(!rig.tx.is_closed());
    let status = rig.status().await;
    let faults = status.signal_faults.unwrap();
    // Whole identical refill: retire on #77, with #78 still on the ring.
    // An identical fragment can only prove a freeze after completing #78.
    // A one-sample difference must traverse inference exactly once.
    let expected = match refill {
        Refill::Frozen => (77, 76, 3, 1),
        Refill::FrozenPeriod => (78, 77, 4, 1),
        Refill::LastSampleChanged | Refill::LastPeriodSampleChanged => (78, 78, 3, 0),
    };
    assert_eq!(
        (
            status.frames_captured,
            inferred(),
            faults.frozen,
            status.recoveries
        ),
        expected,
        "{refill:?}"
    );
    assert_eq!(processed.load(Ordering::Acquire), changed_at.is_some());
    assert_eq!(faults.near_zero, status.frames_captured - 74);
    let count = expected.3 as usize;
    assert_eq!(events.checks.load(Ordering::Relaxed), 1);
    assert_eq!(events.stops.load(Ordering::Relaxed), count);
    assert_eq!(events.attempts.lock().unwrap().len(), count);
    assert_eq!(events.reboots.load(Ordering::Relaxed), count);
    assert_eq!(status.wake.unwrap().detected, 0);
    rig.stop().await;
}

#[tokio::test(start_paused = true)]
async fn an_identical_refill_does_not_extend_the_original_drain() {
    replenish(Refill::Frozen).await;
}

#[tokio::test(start_paused = true)]
async fn a_change_in_the_last_sample_of_the_refill_vetoes_recovery() {
    replenish(Refill::LastSampleChanged).await;
}

#[tokio::test(start_paused = true)]
async fn an_identical_refill_period_must_wait_for_a_whole_frame() {
    replenish(Refill::FrozenPeriod).await;
}

#[tokio::test(start_paused = true)]
async fn a_change_in_the_first_refill_period_vetoes_recovery() {
    replenish(Refill::LastPeriodSampleChanged).await;
}
