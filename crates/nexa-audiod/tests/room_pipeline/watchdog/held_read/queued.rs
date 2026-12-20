//! HW17-E. GPIO finishes while inference on #75 is blocked. The real
//! producer can still enqueue #76 and part or all of #77 in the meantime.
//! A fresh result must not outrun the newer PCM on the synchronous path.

use super::*;
use std::sync::mpsc as blocking;

const ZERO: Wave = Wave::Dc(0.);
const LSB: f32 = 1. / 32768.;
const PERIOD: usize = 320;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum Tail {
    Gap,
    StillFrozen,
    Changed,
    ChangedFirstPeriod,
}

struct Hold75 {
    seen: Arc<AtomicUsize>,
    resume: blocking::Receiver<()>,
    last: f32,
}

impl WakeEngine for Hold75 {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let n = self.seen.load(Ordering::Relaxed) + 1;
        let level = if n == 77 { self.last } else { 0. };
        assert_eq!(samples, &[level; FRAME_SAMPLES]);
        self.seen.store(n, Ordering::Release);
        if n == 75 {
            self.resume.recv_timeout(Duration::from_secs(10)).unwrap();
        }
        Ok(0.)
    }
}

// Frames consumes its next message only after writing every chunk of
// the previous one. A zero-count message is a fence, never a PCM write.
async fn enqueue(rig: &Rig, wave: Wave) {
    rig.send(wave, 1).await;
    rig.send(ZERO, 0).await;
    until(|| rig.tx.capacity() == rig.tx.max_capacity()).await;
    assert!(!rig.tx.is_closed());
}

async fn exercise_queue(tail: Tail) {
    let changed = matches!(tail, Tail::Changed | Tail::ChangedFirstPeriod);
    let seen = Arc::new(AtomicUsize::new(0));
    let (resume, held) = blocking::channel();
    let wake = Hold75 {
        seen: seen.clone(),
        resume: held,
        last: if changed { LSB } else { 0. },
    };
    let rig = Rig::start(Simulation, wake);
    let events = &rig.events;
    let (release, wait) = oneshot::channel();
    let (answered, mut reply) = oneshot::channel();
    *events.held.lock().unwrap() = Some(Pins {
        release: wait,
        answered,
    });

    rig.send(ZERO, 75).await;
    until(|| seen.load(Ordering::Acquire) == 75 && events.checks.load(Ordering::Relaxed) == 1)
        .await;
    let dispatch = Clock::now();
    advance(Duration::from_millis(20)).await;
    release.send(()).unwrap();
    until(|| reply.try_recv().is_ok()).await;
    advance(Duration::from_millis(60)).await;
    enqueue(&rig, ZERO).await;
    let (extra_ms, next) = match tail {
        Tail::Gap => (0, None),
        Tail::ChangedFirstPeriod => (20, Some(Wave::Fragment(LSB, PERIOD))),
        Tail::Changed => (80, Some(Wave::Dc(LSB))),
        Tail::StillFrozen => (80, Some(ZERO)),
    };
    if let Some(wave) = next {
        advance(Duration::from_millis(extra_ms)).await;
        enqueue(&rig, wave).await;
    }
    assert_eq!(rig.status().await.frames_captured, 75);
    assert_eq!(events.stops.load(Ordering::Relaxed), 0);
    assert_eq!(dispatch.elapsed(), Duration::from_millis(80 + extra_ms));
    resume.send(()).unwrap();

    let stopped = || events.stops.load(Ordering::Relaxed) != 0;
    if tail == Tail::ChangedFirstPeriod {
        until(|| stopped() || seen.load(Ordering::Acquire) >= 76).await;
        advance(Duration::from_millis(60)).await;
        if !stopped() {
            assert_eq!(rig.status().await.frames_captured, 76);
            enqueue(&rig, Wave::Fragment(LSB, FRAME_SAMPLES - PERIOD)).await;
        }
    }

    let last = if tail == Tail::Gap { 76 } else { 77 };
    until(|| stopped() || seen.load(Ordering::Acquire) == last).await;
    // Leave the source open without another frame. The ordinary two-second
    // read timeout must not supply a false positive for either control.
    tokio::time::sleep(Duration::from_millis(500)).await;
    if stopped() {
        until(|| events.reboots.load(Ordering::Relaxed) == 1).await;
    }
    assert!(dispatch.elapsed() < Duration::from_secs(1));
    assert!(!rig.tx.is_closed());
    let status = rig.status().await;
    let restart = usize::from(!changed);
    assert_eq!(events.checks.load(Ordering::Relaxed), 1);
    assert_eq!(
        (
            events.stops.load(Ordering::Relaxed),
            events.attempts.lock().unwrap().len(),
            events.reboots.load(Ordering::Relaxed),
            status.recoveries,
            status.frames_captured
        ),
        (restart, restart, restart, restart as u64, last as u64),
        "{tail:?}"
    );
    assert_eq!(status.wake.unwrap().detected, 0);
    assert_eq!(
        status.signal_faults.unwrap().frozen,
        if tail == Tail::StillFrozen { 3 } else { 2 }
    );
    if changed {
        assert_eq!(seen.load(Ordering::Acquire), 77);
    }
    rig.stop().await;
}

#[tokio::test(start_paused = true)]
async fn ready_reply_yields_to_a_changed_frame_already_queued() {
    exercise_queue(Tail::Changed).await;
}

#[tokio::test(start_paused = true)]
async fn ready_reply_yields_to_one_queued_period_of_a_changed_frame() {
    exercise_queue(Tail::ChangedFirstPeriod).await;
}

#[tokio::test(start_paused = true)]
async fn ready_reply_can_recover_after_76_when_the_ring_is_empty() {
    exercise_queue(Tail::Gap).await;
}

#[tokio::test(start_paused = true)]
async fn ready_reply_still_recovers_after_consuming_queued_identical_pcm() {
    exercise_queue(Tail::StillFrozen).await;
}

#[path = "queued/pressure.rs"]
mod pressure;

#[path = "queued/phase.rs"]
mod phase;
