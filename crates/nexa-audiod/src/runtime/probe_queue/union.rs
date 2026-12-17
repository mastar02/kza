//! PC8. A common cut of the PC6 delivery and PC7 terminal observation.
//! Only a test of the two instruments, never an admission decision.
use super::*;
use crate::command_tail::probe_tails::Meter;
use tokio::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Before,
    After,
}

struct Joint {
    delivery: Witness,
    tails: Meter,
    live: bool,
}

impl Joint {
    fn register<'a>(
        lab: &'a Lab,
        source: &watch::Sender<CaptureControlStatus>,
        after_open: impl FnOnce(),
    ) -> Option<(Monitor<'a>, Self)> {
        let monitor = lab.tails.open_metered(
            "fixture",
            7,
            source,
            lab.closed.subscribe(),
            lab.shutdown.subscribe(),
        )?;
        after_open();
        let mut reader = Self {
            tails: Meter::attach(&monitor, source.subscribe())?,
            delivery: Witness::new(&lab.queue, &lab.grant, 0),
            live: true,
        };
        // Setup was sequential. Discard its first interval and establish
        // the same starting boundary for both readers before returning.
        reader.sample(lab, 1)?;
        Some((monitor, reader))
    }

    fn sample(&mut self, lab: &Lab, frame: u64) -> Option<bool> {
        self.observe(&lab.queue, Some(&lab.grant), frame, |_| {})
    }

    fn observe(
        &mut self,
        queue: &Queue,
        grant: Option<&Grant>,
        frame: u64,
        mut inject: impl FnMut(Side),
    ) -> Option<bool> {
        if !std::mem::take(&mut self.live) {
            return None;
        }
        let mut occupied = None;
        // Injected work models other actors. PC7 certifies the same word
        // on both sides of the PC6 load (the common boundary), or abstains.
        let (_, pending) = self.tails.observe(frame, || {
            inject(Side::Before);
            occupied = self.delivery.observe(queue, grant, frame);
            inject(Side::After);
            Instant::now()
        })?;
        let occupied = occupied?;
        if self.delivery.revoked.load(SeqCst) || self.delivery.room.load(SeqCst) == UNKNOWN {
            return None;
        }
        self.live = true;
        Some(occupied || pending)
    }
}

fn source() -> watch::Sender<CaptureControlStatus> {
    watch::channel(CaptureControlStatus {
        phase: CapturePhase::Running as i32,
        revision: 7,
        ..Default::default()
    })
    .0
}

fn pair<'a>(lab: &'a Lab, source: &watch::Sender<CaptureControlStatus>) -> (Monitor<'a>, Joint) {
    let Some(pair) = Joint::register(lab, source, || {}) else {
        panic!("initial joint cut failed");
    };
    pair
}

fn sequential_tail(
    monitor: &Monitor<'_>,
    source: &watch::Sender<CaptureControlStatus>,
) -> impl FnMut(u64) -> Option<bool> + use<> {
    let Some(mut meter) = Meter::attach(monitor, source.subscribe()) else {
        panic!("initial sequential cut failed");
    };
    assert_eq!(meter.observe(1, Instant::now), Some((0, false)));
    move |i| meter.observe(i, Instant::now).map(|(_, busy)| busy)
}

fn quiet(monitor: &Monitor<'_>, frames: u8) {
    for _ in 0..frames {
        monitor.frame(0., 0.001, false);
    }
}

#[tokio::test(start_paused = true)]
async fn either_sequential_order_can_report_free_over_a_complete_cycle() {
    let lab = Lab::default();
    let source = source();
    let (monitor, mut joint) = pair(&lab, &source);
    let mut voice = sequential_tail(&monitor, &source);
    let mut delivery = lab.measure();

    assert_eq!(voice(2), FREE);
    monitor.begin(Uuid::from_u128(1));
    quiet(&monitor, FRAMES);
    assert_eq!(delivery(), FREE);
    assert_eq!(joint.sample(&lab, 2), BUSY);
    // The deferred veto lands on a truly empty interval.
    assert_eq!(voice(3), BUSY);
    assert_eq!(delivery(), FREE);
    assert_eq!(joint.sample(&lab, 3), FREE);

    assert_eq!(delivery(), FREE);
    drop(lab.queue.begin());
    assert_eq!(voice(4), FREE);
    assert_eq!(joint.sample(&lab, 4), BUSY);
    assert_eq!(delivery(), BUSY);
    assert_eq!(voice(5), FREE);
    assert_eq!(joint.sample(&lab, 5), FREE);
}

#[derive(Default)]
struct Actors {
    jobs: [Option<Work>; 2],
    tail_started: bool,
}

impl Actors {
    fn run(&mut self, lab: &Lab, monitor: &Monitor<'_>, events: &[usize]) {
        for &id in events {
            if id == 2 {
                if self.tail_started {
                    quiet(monitor, FRAMES);
                } else {
                    monitor.begin(Uuid::from_u128(1));
                    self.tail_started = true;
                }
            } else if self.jobs[id].take().is_none() {
                self.jobs[id] = Some(lab.queue.begin());
            }
        }
    }
}

// Owner i occurs exactly twice. Its lifetime intersects [left,right] iff
// it began by right and did not end by left. No access to either meter.
fn oracle(order: &[usize; 6], left: usize, right: usize) -> bool {
    order[..right].iter().any(|id| order[left..].contains(id))
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    free: usize,
    busy: usize,
    false_free: usize,
    false_busy: usize,
    unknown: usize,
}

impl Counts {
    fn add(&mut self, expected: bool, result: Option<bool>) {
        match (expected, result) {
            (_, None) => self.unknown += 1,
            (true, FREE) => self.false_free += 1,
            (false, BUSY) => self.false_busy += 1,
            (false, FREE) => self.free += 1,
            (true, BUSY) => self.busy += 1,
        }
    }
}

#[derive(Debug, Default)]
struct Totals {
    schedules: usize,
    collisions: usize,
    oracle_busy: usize,
    sequential: Counts,
    joint: Counts,
}

fn scenario(order: &[usize; 6], [a, b, c, d]: [usize; 4], totals: &mut Totals) {
    let lab = Lab::default();
    let source = source();
    let (monitor, mut joint) = pair(&lab, &source);
    let mut voice = sequential_tail(&monitor, &source);
    let mut delivery = lab.measure();
    let mut actors = Actors::default();
    actors.run(&lab, &monitor, &order[..a]);
    let first = voice(2);
    actors.run(&lab, &monitor, &order[a..b]);
    let mut second = None;
    let guarded = joint.observe(&lab.queue, Some(&lab.grant), 2, |side| match side {
        Side::Before => {
            actors.run(&lab, &monitor, &order[b..c]);
            second = delivery(); // No event between the two PC6 reads.
        }
        Side::After => actors.run(&lab, &monitor, &order[c..d]),
    });
    let collision = order[b..d].contains(&2);
    totals.schedules += 1;
    totals.collisions += usize::from(collision);
    actors.run(&lab, &monitor, &order[d..]);
    for (left, right, t, q, actual) in [
        (0, c, first, second, guarded),
        (c, 6, voice(3), delivery(), joint.sample(&lab, 3)),
        (6, 6, voice(4), delivery(), joint.sample(&lab, 4)),
    ] {
        let expected = oracle(order, left, right);
        let sequential = t.zip(q).map(|(a, b)| a || b);
        assert!(sequential.is_some());
        assert_eq!(
            actual,
            (!collision).then_some(expected),
            "{order:?} at {a},{b},{c},{d} over {left}..={right}"
        );
        totals.oracle_busy += usize::from(expected);
        totals.sequential.add(expected, sequential);
        totals.joint.add(expected, actual);
    }
}

#[tokio::test(start_paused = true)]
async fn common_interval_matches_the_lifetime_oracle_or_abstains_on_every_collision() {
    let mut totals = Totals::default();
    for order in orders() {
        for a in 0..=6 {
            for b in a..=6 {
                for c in b..=6 {
                    for d in c..=6 {
                        scenario(&order, [a, b, c, d], &mut totals);
                    }
                }
            }
        }
    }
    let lost_after_collision = totals.joint.unknown - totals.collisions;
    eprintln!("PC8 {totals:?} lost_after_collision={lost_after_collision}");
    assert_eq!(totals.schedules, 90 * 210);
    assert_eq!(totals.oracle_busy, 34_650);
    assert_eq!((totals.collisions, lost_after_collision), (11_340, 22_680));
    assert_eq!(
        totals.sequential,
        Counts {
            free: 19_950,
            busy: 34_200,
            false_free: 450,
            false_busy: 2_100,
            unknown: 0,
        }
    );
    assert_eq!(
        totals.joint,
        Counts {
            free: 9_030,
            busy: 13_650,
            false_free: 0,
            false_busy: 0,
            unknown: 34_020,
        }
    );
}

#[tokio::test(start_paused = true)]
async fn last_owner_survives_dequeue_cancel_and_either_order_of_completion() {
    let lab = Lab::default();
    let source = source();
    let (monitor, mut joint) = pair(&lab, &source);
    let (tx, mut rx) = mpsc::channel(1);
    assert!(tx.try_send(lab.queue.begin()).is_ok());
    {
        let mut waiting = std::pin::pin!(tx.send(lab.queue.begin()));
        assert!(waiting.as_mut().now_or_never().is_none());
        assert_eq!(joint.sample(&lab, 2), BUSY);
    }
    let Ok(delivery) = rx.try_recv() else {
        panic!("first delivery lost");
    };
    assert_eq!(tx.capacity(), tx.max_capacity());
    assert_eq!(joint.sample(&lab, 3), BUSY);
    monitor.begin(Uuid::from_u128(1));
    drop(delivery);
    assert_eq!(joint.sample(&lab, 4), BUSY);
    quiet(&monitor, FRAMES - 1);
    assert_eq!(joint.sample(&lab, 5), BUSY); // Only the tail remains.
    quiet(&monitor, 1);
    assert_eq!(joint.sample(&lab, 6), BUSY);
    monitor.begin(Uuid::from_u128(1)); // Retained result, ID already in use.
    assert_eq!(joint.sample(&lab, 7), FREE);

    monitor.begin(Uuid::from_u128(2));
    let job = lab.queue.begin();
    monitor.frame(0.8, 0.02, false);
    monitor.frame(0.8, 0.02, false);
    assert_eq!(joint.sample(&lab, 8), BUSY);
    assert_eq!(joint.sample(&lab, 9), BUSY); // Only the delivery remains.
    drop(job);
    assert_eq!(joint.sample(&lab, 10), BUSY);
    assert_eq!(joint.sample(&lab, 11), FREE);
}

#[tokio::test(start_paused = true)]
async fn later_work_is_in_the_next_interval_and_a_contested_terminal_cut_is_unknown() {
    let lab = Lab::default();
    let source = source();
    let (monitor, mut joint) = pair(&lab, &source);
    let now = joint.observe(&lab.queue, Some(&lab.grant), 2, |side| {
        if side == Side::After {
            drop(lab.queue.begin());
        }
    });
    assert_eq!(now, FREE);
    assert_eq!(joint.sample(&lab, 3), BUSY);
    assert_eq!(joint.sample(&lab, 4), FREE);
    let last = joint.observe(&lab.queue, Some(&lab.grant), 5, |side| {
        if side == Side::After {
            monitor.begin(Uuid::from_u128(1));
            quiet(&monitor, FRAMES);
        }
    });
    assert_eq!(last, None);
    assert_eq!(joint.sample(&lab, 6), None);
}

#[tokio::test(start_paused = true)]
async fn a_cancelled_registration_or_lost_watch_never_yields_a_free_interval() {
    let lab = Lab::default();
    let source = source();
    assert!(
        Joint::register(&lab, &source, || {
            lab.closed.send_replace(true);
            lab.closed.send_replace(false);
        })
        .is_none()
    );
    let (monitor, mut joint) = pair(&lab, &source);
    drop(monitor);
    assert_eq!(joint.sample(&lab, 2), None);
    let (_monitor, mut reader) = pair(&lab, &source);
    drop(source);
    assert_eq!(reader.sample(&lab, 2), None);
    assert_eq!(joint.sample(&lab, 3), None);
}

#[tokio::test(start_paused = true)]
async fn missed_frames_or_uncertain_delivery_cannot_be_masked_by_a_busy_tail() {
    let lab = Lab::default();
    let other = Lab::default();
    let source = source();
    let live = Some(&lab.grant);
    for (queue, grant, frame) in [
        (&lab.queue, live, 1),
        (&lab.queue, live, 3),
        (&lab.queue, None, 2),
        (&lab.queue, Some(&other.grant), 2),
        (&other.queue, live, 2),
    ] {
        let (monitor, mut joint) = pair(&lab, &source);
        monitor.begin(Uuid::from_u128(1));
        assert_eq!(joint.observe(queue, grant, frame, |_| {}), None);
        quiet(&monitor, FRAMES);
        assert_eq!(joint.sample(&lab, 2), None);
        assert_eq!(joint.sample(&lab, 3), None);
    }
}

#[tokio::test(start_paused = true)]
async fn expiry_blocks_without_a_driver_or_a_waiter() {
    let lab = Lab::default();
    let source = source();
    let (monitor, mut joint) = pair(&lab, &source);
    monitor.begin(Uuid::from_u128(1));
    tokio::time::advance(std::time::Duration::from_millis(2499)).await;
    assert_eq!(joint.sample(&lab, 2), BUSY);
    tokio::time::advance(std::time::Duration::from_millis(1)).await;
    assert_eq!(joint.sample(&lab, 3), None);
    quiet(&monitor, FRAMES);
    assert_eq!(joint.sample(&lab, 4), None);
}

#[tokio::test(start_paused = true)]
async fn either_side_of_the_cut_rejects_loss_even_with_a_known_delivery() {
    for edge in [Side::Before, Side::After] {
        for loss in [
            "grant", "close", "shutdown", "capture", "gap", "mask", "replace", "overflow",
        ] {
            let lab = Lab::default();
            let source = source();
            let (monitor, mut joint) = pair(&lab, &source);
            let delivery = lab.queue.begin();
            monitor.begin(Uuid::from_u128(1));
            let cut = joint.observe(&lab.queue, Some(&lab.grant), 2, |side| {
                if side != edge {
                    return;
                }
                match loss {
                    "grant" => lab.grant.revoke(),
                    "close" => {
                        lab.closed.send_replace(true);
                        lab.closed.send_replace(false);
                    }
                    "shutdown" => {
                        lab.shutdown.send_replace(true);
                    }
                    "capture" => {
                        source.send_modify(|s| s.phase = CapturePhase::Muting as i32);
                        source.send_modify(|s| s.phase = CapturePhase::Running as i32);
                    }
                    "gap" => monitor.gap(),
                    "mask" => monitor.frame(0., 0.001, true),
                    "replace" => drop(lab.open()),
                    "overflow" => {
                        let jobs: Vec<_> = (0..COUNT).map(|_| lab.queue.begin()).collect();
                        drop(jobs);
                    }
                    _ => unreachable!(),
                }
            });
            assert_eq!(cut, None, "{loss}");
            drop(delivery);
            quiet(&monitor, FRAMES);
            assert_eq!(joint.sample(&lab, 3), None, "{loss}");
        }
    }
}
