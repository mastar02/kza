//! PC8. A common cut of the PC6 delivery and PC7 terminal observation.
//! Only a test of the two instruments, never an admission decision.
use super::*;
use crate::command_tail::probe_tails::Meter;
use tokio::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Before,
    After,
}

type Source = watch::Sender<CaptureControlStatus>;

struct Joint {
    delivery: Witness,
    tails: Meter,
    live: bool,
}

impl Joint {
    // Build both sides here from a single Lab and a fresh source. No
    // external monitor or sender can be substituted at setup. This binds
    // the fixture only, not the identity or authorization of a live room.
    fn register(
        lab: &Lab,
        after_open: impl FnOnce(&Source),
    ) -> Option<(Monitor<'_>, Self, Source)> {
        let source = watch::channel(CaptureControlStatus {
            phase: CapturePhase::Running as i32,
            revision: 7,
            ..Default::default()
        })
        .0;
        let monitor = lab.tails.open_metered(
            "fixture",
            7,
            &source,
            lab.closed.subscribe(),
            lab.shutdown.subscribe(),
        )?;
        after_open(&source);
        let mut reader = Self {
            tails: Meter::attach(&monitor, source.subscribe())?,
            delivery: Witness::new(&lab.queue, &lab.grant, 0),
            live: true,
        };
        // Setup was sequential. Discard its first interval and establish
        // the same starting boundary for both readers before returning.
        reader.sample(lab, 1)?;
        Some((monitor, reader, source))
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
        let (_, tail_occupied) = self.tails.observe(frame, || {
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
        Some(occupied || tail_occupied)
    }
}

fn pair(lab: &Lab) -> (Monitor<'_>, Joint, Source) {
    let Some(pair) = Joint::register(lab, |_| {}) else {
        panic!("initial joint cut failed");
    };
    pair
}

fn sequential_tail(
    monitor: &Monitor<'_>,
    source: &Source,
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
    let (monitor, mut joint, source) = pair(&lab);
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
    let (monitor, mut joint, source) = pair(&lab);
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
    let (monitor, mut joint, _source) = pair(&lab);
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
    let (monitor, mut joint, _source) = pair(&lab);
    let now = joint.observe(&lab.queue, Some(&lab.grant), 2, |side| {
        if side == Side::After {
            drop(lab.queue.begin());
        }
    });
    assert_eq!(now, FREE);
    assert_eq!(joint.sample(&lab, 3), BUSY);
    assert_eq!(joint.sample(&lab, 4), FREE);
    // The final ticket closes normally, but exactly across the two
    // ledger loads. Even a clean end cannot certify that contested cut.
    monitor.begin(Uuid::from_u128(1));
    quiet(&monitor, FRAMES - 1);
    let last = joint.observe(&lab.queue, Some(&lab.grant), 5, |side| {
        if side == Side::After {
            quiet(&monitor, 1);
        }
    });
    assert_eq!(last, None);
    assert_eq!(joint.sample(&lab, 6), None);
}

#[tokio::test(start_paused = true)]
async fn registration_rejects_cancellation_even_if_the_value_returns_to_normal() {
    for loss in ["close", "shutdown", "pause", "revision", "grant", "replace"] {
        let lab = Lab::default();
        let result = Joint::register(&lab, |source| match loss {
            "close" => {
                lab.closed.send_replace(true);
                lab.closed.send_replace(false);
            }
            "shutdown" => {
                lab.shutdown.send_replace(true);
                lab.shutdown.send_replace(false);
            }
            "pause" => {
                source.send_modify(|s| s.phase = CapturePhase::Muting as i32);
                source.send_modify(|s| s.phase = CapturePhase::Running as i32);
            }
            "revision" => {
                source.send_modify(|s| s.revision = 8);
                source.send_modify(|s| s.revision = 7);
            }
            "grant" => lab.grant.revoke(),
            "replace" => drop(lab.open()),
            _ => unreachable!(),
        });
        assert!(result.is_none(), "{loss}");
    }
}

#[tokio::test(start_paused = true)]
async fn losing_either_the_monitor_or_the_only_sender_is_terminal() {
    let lab = Lab::default();
    let (monitor, mut joint, _source) = pair(&lab);
    drop(monitor);
    assert_eq!(joint.sample(&lab, 2), None);
    assert_eq!(joint.sample(&lab, 3), None);
    let (_monitor, mut reader, source) = pair(&lab);
    assert_eq!(reader.sample(&lab, 2), FREE);
    drop(source);
    assert_eq!(reader.sample(&lab, 3), None);
    assert_eq!(reader.sample(&lab, 4), None);
}

#[tokio::test(start_paused = true)]
async fn same_room_and_epoch_cannot_bridge_different_sources_or_deliveries() {
    let lab = Lab::default();
    let other = Lab::default();
    let (monitor, mut joint, source) = pair(&lab);
    let (peer, mut foreign, second) = pair(&other);
    let delivery = lab.queue.begin();
    assert!(Meter::attach(&monitor, second.subscribe()).is_none());
    assert!(Meter::attach(&peer, source.subscribe()).is_none());
    assert_eq!(joint.sample(&lab, 2), BUSY);
    assert_eq!(foreign.sample(&other, 2), FREE);
    drop(delivery);
    assert_eq!(joint.sample(&lab, 3), BUSY);
    peer.begin(Uuid::from_u128(1));
    assert_eq!(foreign.sample(&other, 3), BUSY);
    assert_eq!(joint.sample(&lab, 4), FREE);
    assert_eq!(foreign.sample(&lab, 4), None);
    assert_eq!(foreign.sample(&other, 5), None);
}

#[tokio::test(start_paused = true)]
async fn missed_frames_or_uncertain_delivery_cannot_be_masked_by_a_busy_tail() {
    let lab = Lab::default();
    let other = Lab::default();
    let live = Some(&lab.grant);
    for (queue, grant, frame) in [
        (&lab.queue, live, 1),
        (&lab.queue, live, 3),
        (&lab.queue, None, 2),
        (&lab.queue, Some(&other.grant), 2),
        (&other.queue, live, 2),
    ] {
        let (monitor, mut joint, _source) = pair(&lab);
        monitor.begin(Uuid::from_u128(1));
        assert_eq!(joint.observe(queue, grant, frame, |_| {}), None);
        quiet(&monitor, FRAMES);
        assert_eq!(joint.sample(&lab, 2), None);
        assert_eq!(joint.sample(&lab, 3), None);
    }
}

#[tokio::test(start_paused = true)]
async fn expiry_blocks_even_if_delivery_occupancy_is_already_known() {
    for occupied in [false, true] {
        let lab = Lab::default();
        let (monitor, mut joint, _source) = pair(&lab);
        let delivery = occupied.then(|| lab.queue.begin());
        monitor.begin(Uuid::from_u128(1));
        tokio::time::advance(std::time::Duration::from_millis(2499)).await;
        assert_eq!(joint.sample(&lab, 2), BUSY);
        tokio::time::advance(std::time::Duration::from_millis(1)).await;
        assert_eq!(joint.sample(&lab, 3), None);
        drop(delivery);
        quiet(&monitor, FRAMES);
        assert_eq!(joint.sample(&lab, 4), None);
    }
}

#[tokio::test(start_paused = true)]
async fn partial_frames_inside_the_bracket_are_valid_until_a_ticket_changes() {
    let lab = Lab::default();
    let (monitor, mut joint, _source) = pair(&lab);
    monitor.begin(Uuid::from_u128(1));
    quiet(&monitor, FRAMES - 3);
    monitor.begin(Uuid::from_u128(2));
    let cut = joint.observe(&lab.queue, Some(&lab.grant), 2, |_| quiet(&monitor, 1));
    assert_eq!(cut, BUSY); // 23/24 and 2/24. No membership change.
    quiet(&monitor, 1);
    assert_eq!(joint.sample(&lab, 3), BUSY); // First closes.
    quiet(&monitor, FRAMES - 4);
    assert_eq!(joint.sample(&lab, 4), BUSY); // Only second at 23/24.
    quiet(&monitor, 1);
    assert_eq!(joint.sample(&lab, 5), BUSY);
    assert_eq!(joint.sample(&lab, 6), FREE);
}

#[tokio::test(start_paused = true)]
async fn the_delivery_cut_must_be_bracketed_by_the_two_ledger_loads() {
    for edge in [Side::Before, Side::After] {
        let lab = Lab::default();
        let (monitor, mut joint, _source) = pair(&lab);
        let cut = joint.observe(&lab.queue, Some(&lab.grant), 2, |side| {
            if side == edge {
                // Valid start and finish. Sampling the clock outside the
                // ledger loads would miss contention and certify a cut.
                monitor.begin(Uuid::from_u128(1));
                quiet(&monitor, FRAMES);
            }
        });
        assert_eq!(cut, None, "{edge:?}");
        assert_eq!(joint.sample(&lab, 3), None);
    }
}

#[tokio::test(start_paused = true)]
async fn loss_between_samples_or_inside_the_cut_beats_a_known_delivery() {
    for edge in [None, Some(Side::Before), Some(Side::After)] {
        for loss in [
            "grant",
            "close",
            "shutdown",
            "capture",
            "gap",
            "mask",
            "replace",
            "overflow",
            "abandoned",
        ] {
            let lab = Lab::default();
            let (monitor, mut joint, source) = pair(&lab);
            let delivery = lab.queue.begin();
            monitor.begin(Uuid::from_u128(1));
            assert_eq!(joint.sample(&lab, 2), BUSY);
            let lose = || match loss {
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
                // The ID is in use. The PC6 future never polled cannot
                // confirm its registration, even if PC7 stays unchanged.
                "abandoned" => drop(lab.start_tail(&monitor, 1)),
                "overflow" => {
                    let jobs: Vec<_> = (0..COUNT).map(|_| lab.queue.begin()).collect();
                    drop(jobs);
                }
                _ => unreachable!(),
            };
            let cut = if let Some(edge) = edge {
                joint.observe(&lab.queue, Some(&lab.grant), 3, |side| {
                    if side == edge {
                        lose();
                    }
                })
            } else {
                lose();
                joint.sample(&lab, 3)
            };
            assert_eq!(cut, None, "{loss} at {edge:?}");
            drop(delivery);
            quiet(&monitor, FRAMES);
            assert_eq!(joint.sample(&lab, 4), None, "{loss} at {edge:?}");
        }
    }
}
