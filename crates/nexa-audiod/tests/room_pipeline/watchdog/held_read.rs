//! HW17-B. Keep the input open after the last frame. The pin preflight
//! must be able to finish between frames, but cannot confirm itself.

use super::*;
use tokio::sync::oneshot;
use tokio::time::{Instant as Clock, advance};
use tracing_subscriber::{Layer, layer::Context, prelude::*};

pub(super) struct Pins {
    release: oneshot::Receiver<()>,
    answered: oneshot::Sender<()>,
}

impl Pins {
    pub(super) async fn answer(self) {
        self.release.await.unwrap();
        self.answered.send(()).unwrap();
    }
}

// The capture heartbeat precedes both the pin poll and inference. Instead,
// mark just the last requested frame with a subthreshold score. Its diagnostic
// runs back on the room task *after* inference, with no primary or extra wake.
struct Marker {
    frame: usize,
    last: usize,
}

impl WakeEngine for Marker {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.frame += 1;
        Ok(if self.frame == self.last { 0.2 } else { 0. })
    }
}

struct Processed(Arc<AtomicBool>);

impl<S: tracing::Subscriber> Layer<S> for Processed {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let meta = event.metadata();
        if meta.target() == "nexa_audiod::runtime"
            && ["score", "threshold", "rms", "floor", "speech"]
                .iter()
                .all(|key| meta.fields().field(key).is_some())
        {
            self.0.store(true, Ordering::Release);
        }
    }
}

// Keep paused time fixed across spawn_blocking handoffs. The wall clock
// is a hang guard only and cannot determine freshness or the result.
async fn until(mut reached: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !reached() {
        assert!(Instant::now() < deadline, "test barrier did not open");
        tokio::task::yield_now().await;
    }
}

async fn exercise(last: usize, reply_ms: u64, expect_restart: bool) {
    let processed = Arc::new(AtomicBool::new(false));
    let reporter = tracing_subscriber::registry().with(Processed(processed.clone()));
    let _guard = tracing::subscriber::set_default(reporter);
    let rig = Rig::start(Simulation, Marker { frame: 0, last });
    let events = &rig.events;
    let (release, wait) = oneshot::channel();
    let (answered, mut reply) = oneshot::channel();
    *events.held.lock().unwrap() = Some(Pins {
        release: wait,
        answered,
    });

    rig.send(Wave::Dc(0.), 75).await;
    until(|| events.checks.load(Ordering::Relaxed) == 1).await;
    let dispatch = Clock::now();
    for n in 76..=last {
        advance(Duration::from_millis(80)).await;
        let wave = if n == 77 { Wave::Quiet } else { Wave::Dc(0.) };
        rig.send(wave, 1).await;
    }
    until(|| processed.load(Ordering::Acquire)).await;
    let status = rig.status().await;
    assert_eq!(status.frames_captured, last as u64);
    assert_eq!(status.wake.unwrap().detected, 0);
    assert_eq!(
        status.signal_faults.unwrap().frozen,
        if last == 75 { 1 } else { 2 }
    );
    assert_eq!(events.stops.load(Ordering::Relaxed), 0);

    let age = Duration::from_millis(reply_ms);
    advance(age - dispatch.elapsed()).await;
    if last == 77 {
        // The changed raw block retires the in-flight check before release.
        until(|| release.is_closed()).await;
        assert!(release.send(()).is_err());
        assert_eq!(reply.try_recv(), Err(oneshot::error::TryRecvError::Closed));
    } else {
        release.send(()).unwrap();
        until(|| reply.try_recv().is_ok()).await;
    }
    assert_eq!(dispatch.elapsed(), age);
    // No more input. Let ready tasks drain and cover a virtual half-second,
    // well before the 2 s read timeout could cause an unrelated reopen.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(dispatch.elapsed() < Duration::from_secs(1));
    assert!(!rig.tx.is_closed());
    let count = usize::from(expect_restart);
    assert_eq!(events.stops.load(Ordering::Relaxed), count);
    if expect_restart {
        until(|| events.reboots.load(Ordering::Relaxed) == 1).await;
    }
    assert_eq!(events.checks.load(Ordering::Relaxed), 1);
    assert_eq!(events.attempts.lock().unwrap().len(), count);
    assert_eq!(events.reboots.load(Ordering::Relaxed), count);
    let status = rig.status().await;
    assert_eq!(status.frames_captured, last as u64);
    assert_eq!(status.recoveries, count as u64);
    rig.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_fresh_reply_after_frame_76_does_not_need_frame_77() {
    exercise(76, 100, true).await;
}

#[tokio::test(start_paused = true)]
async fn frame_75_alone_cannot_confirm_the_freeze() {
    exercise(75, 100, false).await;
}

#[tokio::test(start_paused = true)]
async fn a_changed_frame_77_cancels_the_held_reply() {
    exercise(77, 180, false).await;
}

#[tokio::test(start_paused = true)]
async fn exactly_250_ms_is_too_late_even_after_frame_76() {
    exercise(76, 250, false).await;
}

#[path = "held_read/queued.rs"]
mod queued;
