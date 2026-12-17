//! PC6-Q. Test-only interval witness. No access to scores, recordings or
//! capture control. See tests-v2/voice_lab/PRIVATE_PROBE_QUEUE.md.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use crate::command_tail::{CommandTails, FRAMES, Monitor};
use futures_util::FutureExt;
use nexa_proto::v1::{
    CaptureControlStatus, CapturePhase, CommandTailState as State, WaitForCommandTailRequest,
};
use tokio::sync::{mpsc, oneshot, watch};
use uuid::Uuid;

mod union;

// One room, starting before any admission. High bits count starts, low
// bits count owners. An unobservable transition permanently spoils the
// proof. Never reuse or reset a counter to recover from overflow.
const START: u64 = 1 << 8;
const COUNT: u64 = START - 1;
const UNKNOWN: u64 = u64::MAX;

#[derive(Default)]
struct Queue(Arc<AtomicU64>);

// A move-only marker follows the delivery into the worker if dispatched,
// back in the result and through publication. Its drop is the last owner,
// independently of the verifier's caller or a particular review grant.
#[must_use]
struct Work(Arc<AtomicU64>);

impl Queue {
    fn begin(&self) -> Work {
        let _ = self.0.try_update(SeqCst, SeqCst, |word| {
            if word == UNKNOWN {
                return None;
            }
            Some(if word & COUNT == COUNT {
                UNKNOWN
            } else {
                word.saturating_add(START + 1)
            })
        });
        Work(Arc::clone(&self.0))
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = self.0.try_update(SeqCst, SeqCst, |word| {
            if word == UNKNOWN {
                return None;
            }
            Some(if word & COUNT == 0 { UNKNOWN } else { word - 1 })
        });
    }
}

// Dropping a delivery is a known end. Losing the observer of a command
// tail, on the other hand, cannot establish that the tail ended.
struct Tail(Option<Work>);

impl Tail {
    fn finish(mut self, verdict: State) {
        if matches!(verdict, State::Continued | State::Quiet) {
            drop(self.0.take());
        }
    }
}

impl Drop for Tail {
    fn drop(&mut self) {
        if let Some(work) = &self.0 {
            work.0.store(UNKNOWN, SeqCst);
        }
    }
}

// Opaque synthetic lifetime of one source/epoch/generation. The caller
// supplies it only while PC5-V's separate identity and freshness checks
// pass. A repeated numeric epoch cannot bring a revoked lifetime back.
#[derive(Default)]
struct Grant(Arc<AtomicBool>);

impl Grant {
    fn revoke(&self) {
        self.0.store(true, SeqCst);
    }
}

struct Witness {
    room: Arc<AtomicU64>,
    revoked: Arc<AtomicBool>,
    previous: Option<(u64, u64)>,
}

impl Witness {
    fn new(queue: &Queue, grant: &Grant, index: u64) -> Self {
        let word = queue.0.load(SeqCst);
        Self {
            room: Arc::clone(&queue.0),
            revoked: Arc::clone(&grant.0),
            previous: (word != UNKNOWN && !grant.0.load(SeqCst)).then_some((index, word)),
        }
    }

    // A single snapshot covers both starts (including complete ABA cycles)
    // and work that was already pending. An invalid cut ends this witness.
    fn observe(&mut self, queue: &Queue, live: Option<&Grant>, frame: u64) -> Option<bool> {
        let (prior, before) = self.previous.take()?;
        if prior.checked_add(1)? != frame
            || !Arc::ptr_eq(&self.room, &queue.0)
            || !Arc::ptr_eq(&self.revoked, &live?.0)
            || self.revoked.load(SeqCst)
        {
            return None;
        }
        let after = self.room.load(SeqCst);
        if after == UNKNOWN || self.revoked.load(SeqCst) {
            return None;
        }
        self.previous = Some((frame, after));
        Some(before != after || after & COUNT != 0)
    }
}

#[derive(Default)]
struct Lab {
    queue: Queue,
    grant: Grant,
    tails: CommandTails,
    closed: watch::Sender<bool>,
    shutdown: watch::Sender<bool>,
}

impl Lab {
    fn measure(&self) -> impl FnMut() -> Option<bool> + '_ {
        let mut w = Witness::new(&self.queue, &self.grant, 0);
        let mut i = 0;
        move || {
            i += 1;
            w.observe(&self.queue, Some(&self.grant), i)
        }
    }

    fn open(&self) -> Monitor<'_> {
        self.tails.open(
            "fixture",
            7,
            self.closed.subscribe(),
            self.shutdown.subscribe(),
        )
    }

    // The test owns begin() and supplies a unique synthetic ID. This is
    // not a claim that the public API can enumerate all pending tails.
    fn start_tail(&self, monitor: &Monitor<'_>, n: u128) -> impl Future<Output = State> + '_ {
        let guard = Tail(Some(self.queue.begin()));
        let id = Uuid::from_u128(n);
        monitor.begin(id);
        async move {
            let request = WaitForCommandTailRequest {
                room_id: "fixture".to_owned(),
                capture_epoch: 7,
                utterance_id: id.to_string(),
            };
            let (_sender, status) = watch::channel(CaptureControlStatus {
                phase: CapturePhase::Running as i32,
                revision: 7,
                ..Default::default()
            });
            let verdict = self.tails.wait(&request, status).await;
            guard.finish(verdict);
            verdict
        }
    }
}

const BUSY: Option<bool> = Some(true);
const FREE: Option<bool> = Some(false);

#[tokio::test(start_paused = true)]
async fn capacity_loses_the_reader_the_publication_and_the_pending_tail() {
    let lab = Lab::default();
    let monitor = lab.open();
    let (tx, mut rx) = mpsc::channel(1);
    let mut cue = lab.measure();
    assert_eq!(cue(), FREE);
    let mut tail = std::pin::pin!(lab.start_tail(&monitor, 1));
    assert!(tail.as_mut().now_or_never().is_none());
    assert!(tx.send(lab.queue.begin()).await.is_ok());
    let mut false_free = [0, 0];
    let mut occupied = || {
        let reading = cue();
        false_free[0] += usize::from(tx.capacity() == tx.max_capacity());
        false_free[1] += usize::from(reading == FREE);
        assert_eq!(reading, BUSY);
    };
    occupied(); // in the channel
    let Some(verifying) = rx.recv().await else {
        panic!("missing delivery")
    };
    occupied(); // dequeued
    let publishing = verifying;
    occupied(); // before publication returns
    drop(publishing);
    for _ in 1..FRAMES {
        monitor.frame(0., 0.001, false);
    }
    assert!(tail.as_mut().now_or_never().is_none());
    occupied(); // only the tail remains
    assert_eq!(false_free, [3, 0]);
    monitor.frame(0., 0.001, false);
    assert_eq!(tail.await, State::Quiet);
    assert_eq!(cue(), BUSY); // occupied at the earlier cut
    assert_eq!(cue(), FREE); // even while the terminal decision is retained
}

#[tokio::test(start_paused = true)]
async fn failed_send_does_not_cancel_a_tail_and_a_terminal_tail_does_not_pin_a_delivery() {
    let lab = Lab::default();
    let mut cue = lab.measure();
    let monitor = lab.open();
    let (tx, mut rx) = mpsc::channel(1);
    assert!(tx.try_send(lab.queue.begin()).is_ok());
    let tail = lab.start_tail(&monitor, 2);
    assert!(matches!(
        tx.try_send(lab.queue.begin()),
        Err(mpsc::error::TrySendError::Full(_))
    ));
    let Some(first) = rx.recv().await else {
        panic!("missing first delivery")
    };
    drop(first);
    monitor.frame(0.8, 0.02, false);
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), BUSY);
    let next = lab.queue.begin();
    monitor.frame(0.8, 0.02, false);
    assert_eq!(tail.await, State::Continued);
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), BUSY);
    drop(next);
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), FREE);
}

#[tokio::test(start_paused = true)]
async fn failed_cancelled_and_closed_sends_retire_only_their_own_marker() {
    let lab = Lab::default();
    let mut cue = lab.measure();
    let (tx, mut rx) = mpsc::channel(1);
    assert!(tx.try_send(lab.queue.begin()).is_ok());
    {
        let mut blocked = std::pin::pin!(tx.send(lab.queue.begin()));
        assert!(blocked.as_mut().now_or_never().is_none());
        assert_eq!(lab.queue.0.load(SeqCst) & COUNT, 2);
        assert_eq!(cue(), BUSY);
    }
    assert_eq!(lab.queue.0.load(SeqCst) & COUNT, 1);
    assert_eq!(cue(), BUSY);
    let Some(job) = rx.recv().await else {
        panic!("missing queued job")
    };
    drop(job);
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), FREE);
    drop(rx);
    assert!(matches!(
        tx.try_send(lab.queue.begin()),
        Err(mpsc::error::TrySendError::Closed(_))
    ));
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), FREE);
    assert!(tx.send(lab.queue.begin()).await.is_err());
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), FREE);
}

#[tokio::test]
async fn a_preempted_blocking_verifier_outlives_its_waiter_and_its_grant() {
    let lab = Lab::default();
    let mut cue = lab.measure();
    let (tx, mut rx) = mpsc::channel(1);
    assert!(tx.try_send(lab.queue.begin()).is_ok());
    let Some(job) = rx.recv().await else {
        panic!("missing verifier job")
    };
    let (dispatched, started) = oneshot::channel();
    let (release, can_finish) = oneshot::channel();
    let (retired, done) = oneshot::channel();
    // As in SharedShadow::transcribe, a submitted worker owns the permit. Cancelling
    // its caller at the priority select must not end the proof of occupancy.
    let permits = Arc::new(tokio::sync::Semaphore::new(1));
    let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
        panic!("missing permit")
    };
    let mut verifier = tokio::task::spawn_blocking(move || {
        let _ = dispatched.send(());
        let _ = can_finish.blocking_recv();
        drop(permit);
        drop(job);
        let _ = retired.send(());
    });
    assert!(started.await.is_ok());
    assert_eq!(tx.capacity(), 1);
    assert_eq!(cue(), BUSY);
    assert!(tx.try_send(lab.queue.begin()).is_ok());
    let next = tokio::select! {
        biased;
        next = rx.recv() => next,
        _ = &mut verifier => panic!("verifier finished before release"),
    };
    let Some(priority) = next else {
        panic!("missing priority delivery")
    };
    drop(verifier);
    assert_eq!(lab.queue.0.load(SeqCst) & COUNT, 2);
    assert_eq!(tx.capacity(), 1);
    drop(priority);
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), BUSY);
    assert_eq!(permits.available_permits(), 0);
    lab.grant.revoke();
    assert_eq!(cue(), None);
    let fresh = Grant::default();
    let mut reader = Witness::new(&lab.queue, &fresh, 0);
    assert_eq!(reader.observe(&lab.queue, Some(&fresh), 1), BUSY);
    assert!(release.send(()).is_ok());
    assert!(done.await.is_ok());
    assert_eq!(permits.available_permits(), 1);
    assert_eq!(reader.observe(&lab.queue, Some(&fresh), 2), BUSY);
    assert_eq!(reader.observe(&lab.queue, Some(&fresh), 3), FREE);
    assert_eq!(cue(), None);
}

#[tokio::test(start_paused = true)]
async fn a_lost_tail_cannot_prove_idle_even_after_reopen_at_the_same_epoch() {
    enum Loss {
        Gap,
        Echo,
        Digital,
        Timeout,
        Closed,
        Shutdown,
        Replaced,
    }
    use Loss::*;
    for loss in [Gap, Echo, Digital, Timeout, Closed, Shutdown, Replaced] {
        let lab = Lab::default();
        let mut cue = lab.measure();
        let monitor = lab.open();
        let mut tail = std::pin::pin!(lab.start_tail(&monitor, 1));
        assert!(tail.as_mut().now_or_never().is_none());
        assert_eq!(cue(), BUSY);
        match loss {
            Gap => monitor.gap(),
            Echo => monitor.frame(0., 0.001, true),
            Digital => {
                monitor.frame(0., 0., false);
                for _ in 1..FRAMES {
                    monitor.frame(0., 0.001, false);
                }
            }
            Timeout => tokio::time::advance(std::time::Duration::from_millis(2500)).await,
            Closed => {
                lab.closed.send_replace(true);
            }
            Shutdown => {
                lab.shutdown.send_replace(true);
            }
            Replaced => {
                let new_source = lab.open();
                // Even a terminal verdict for an identical ID on the new
                // source cannot end the original wait with a valid result.
                let new_tail = lab.start_tail(&new_source, 1);
                for _ in 0..FRAMES {
                    new_source.frame(0., 0.001, false);
                }
                assert_eq!(new_tail.await, State::Quiet);
            }
        }
        assert_eq!(tail.await, State::Unspecified);
        assert_eq!(cue(), None);
        assert_eq!(lab.measure()(), None);
    }
}

#[tokio::test(start_paused = true)]
async fn abandoned_wait_and_unconfirmed_registration_spoil_the_proof() {
    let lab = Lab::default();
    let monitor = lab.open();
    let mut cue = lab.measure();
    drop(lab.start_tail(&monitor, 1));
    assert_eq!(cue(), None);

    let lab = Lab::default();
    let monitor = lab.open();
    let mut cue = lab.measure();
    let pending: Vec<_> = (1..=32).map(|n| lab.start_tail(&monitor, n)).collect();
    assert_eq!(cue(), BUSY);
    assert_eq!(lab.start_tail(&monitor, 33).await, State::Unspecified);
    assert_eq!(cue(), None);
    // The registered entries still get their own terminal results.
    for _ in 0..FRAMES {
        monitor.frame(0., 0.001, false);
    }
    for tail in pending {
        assert_eq!(tail.await, State::Quiet);
    }
    assert_eq!(lab.measure()(), None);
}

fn orders() -> impl Iterator<Item = [usize; 6]> {
    (0..3_usize.pow(6)).filter_map(|mut code| {
        let mut counts = [0; 3];
        let order = [(); 6].map(|()| {
            let owner = code % 3;
            code /= 3;
            counts[owner] += 1;
            owner
        });
        (counts == [2; 3]).then_some(order)
    })
}

#[test]
fn compare_all_three_owner_interleavings_with_an_independent_interval_oracle() {
    let mut schedules = 0;
    let mut intervals = 0;
    for order in orders() {
        schedules += 1;
        // Every owner's first event starts a task and its second ends it.
        // With stride six an entire ABA cycle passes between observations.
        for stride in [1, 2, 6] {
            let lab = Lab::default();
            let mut cue = lab.measure();
            let mut slots = [None, None, None];
            let mut live = [false; 3];
            assert_eq!(cue(), FREE);
            for chunk in order.chunks(stride) {
                let mut occupied = live.contains(&true);
                for &id in chunk {
                    if live[id] {
                        drop(slots[id].take());
                    } else {
                        slots[id] = Some(lab.queue.begin());
                    }
                    live[id] = !live[id];
                    occupied |= live.contains(&true);
                }
                assert_eq!(cue(), Some(occupied), "{order:?} at stride {stride}");
                assert_eq!(cue(), Some(live.contains(&true)));
                intervals += 2;
            }
        }
    }
    assert_eq!((schedules, intervals), (90, 1800));
}

#[test]
fn missing_boundaries_or_reused_numbers_cannot_resume_an_old_witness() {
    let lab = Lab::default();
    let other = Lab::default();
    let live = Some(&lab.grant);
    for (queue, grant, frame) in [
        (&lab.queue, live, 9),
        (&lab.queue, live, 11),
        (&lab.queue, None, 10),
        (&lab.queue, Some(&other.grant), 10),
        (&other.queue, live, 10),
    ] {
        let mut reader = Witness::new(&lab.queue, &lab.grant, 9);
        assert_eq!(reader.observe(queue, grant, frame), None);
        assert_eq!(reader.observe(&lab.queue, live, 10), None);
    }
    let mut reader = Witness::new(&lab.queue, &lab.grant, u64::MAX);
    assert_eq!(reader.observe(&lab.queue, live, 0), None);
    let mut old = lab.measure();
    lab.grant.revoke();
    assert_eq!(old(), None);
    assert_eq!(lab.measure()(), None);
}

#[test]
fn owner_and_start_counter_overflow_are_sticky_even_after_late_releases() {
    let lab = Lab::default();
    let mut cue = lab.measure();
    let jobs: Vec<_> = (0..COUNT).map(|_| lab.queue.begin()).collect();
    assert_eq!(cue(), BUSY);
    drop(lab.queue.begin());
    assert_eq!(cue(), None);
    drop(jobs);
    assert_eq!(lab.measure()(), None);

    let lab = Lab::default();
    lab.queue.0.store(!COUNT, SeqCst);
    let mut cue = lab.measure();
    assert_eq!(cue(), FREE);
    drop(lab.queue.begin());
    assert_eq!(cue(), None);
    assert_eq!(lab.measure()(), None);
}

#[test]
fn simultaneous_starts_and_releases_do_not_erase_hidden_work() {
    let lab = Lab::default();
    let mut cue = lab.measure();
    let together = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                for _ in 0..16 {
                    together.wait();
                    let task = lab.queue.begin();
                    together.wait();
                    drop(task);
                }
            });
        }
    });
    assert_eq!(lab.queue.0.load(SeqCst), 48 * START);
    assert_eq!(cue(), BUSY);
    assert_eq!(cue(), FREE);
}
