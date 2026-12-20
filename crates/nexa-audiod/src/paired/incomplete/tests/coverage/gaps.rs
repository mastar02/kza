//! HF111. Distinguish skipped reads, excluded positions and unanswered
//! probes at the private meter. No RPC, model, playback or capture device.
use super::*;
use crate::{channel_comparison::Frame as Stereo, dsp::FRAME_SAMPLES, runtime::PrimaryStep};
use nexa_proto::v1::{PrivateRawPairs, PrivateWakeCoverage};

const FRAME_MS: u64 = 80;
const NINETY_SECONDS: u64 = 1_125;
const POLL: u64 = 125;
const BLOCK: u64 = 750;
const WARM: u64 = 32;

fn current(source: &Registration) -> Arc<Permit> {
    source.incomplete.0.try_lock().unwrap().upgrade().unwrap()
}

fn read(c: &Case) -> Option<PrivateWakeCoverage> {
    c.window.hub.coverage(ROOMS[0], 42, 3)
}

// A constant active channel above both bands and a zero peer. Every
// admitted pair contributes exactly one HF12 count and no inference.
fn stereo() -> Stereo {
    let (mut tx, mut rx) = capture_ring();
    rx.compare_during(Some(3));
    let mono = [1. / 32.; FRAME_SAMPLES];
    let channels = [[1024, 0]; FRAME_SAMPLES];
    tx.try_push_stereo(&mono, channels.as_flattened(), 0, Some(3))
        .unwrap();
    assert_eq!(rx.try_read(&mut [0.; FRAME_SAMPLES]), FRAME_SAMPLES);
    rx.take_channels(Some(3)).unwrap()
}

fn assert_pairs(block: &PrivateWakeCoverage, expected: u64) {
    let floor = block.channel_floor.unwrap();
    assert_eq!(floor.paired_frames, expected);
    assert_eq!(floor.low_frames, 0);
    assert_eq!(
        floor.raw_pairs,
        Some(PrivateRawPairs {
            peer_zero: expected,
            ..Default::default()
        })
    );
}

// Like the renewal fixture, accelerate positions under a live grant. These
// are frame counts, not simulated changes to the actual permit deadline.
struct Feed {
    case: Case,
    demand: watch::Receiver<AmbientDemand>,
    frame: Stereo,
    number: u64,
}

impl Feed {
    fn new(remainder: u64) -> Self {
        let mut case = Case::new();
        case.source.hub.peer = Some(Arc::new(|_, _| unreachable!()));
        case.open();
        let mut feed = Self {
            demand: case.audience.subscribe(),
            case,
            frame: stereo(),
            number: 0,
        };
        for n in 1..=WARM + BLOCK + remainder {
            assert_eq!(feed.next(Some(false)), n > WARM);
        }
        let old = read(&feed.case).unwrap();
        assert_eq!(old.measured_frames, BLOCK);
        assert_pairs(&old, BLOCK);
        let before = current(&feed.case.source);
        feed.case.renew(0);
        let after = current(&feed.case.source);
        assert!(!Arc::ptr_eq(&before, &after));
        assert!(Arc::ptr_eq(&before.coverage, &after.coverage));
        assert_eq!(read(&feed.case), Some(old));
        feed
    }

    fn next(&mut self, result: Option<bool>) -> bool {
        self.number += 1;
        let p = position(&self.case, self.number);
        let source = &self.case.source;
        let work = source.probe(p, 42, 3, &self.demand).unwrap();
        let active = work.active();
        work.finish_frame(
            Some(p.bound),
            // A primary hit on an unanswered attempt must never be counted.
            if result.is_none() { 1. } else { 0. },
            result,
            PrimaryStep::Idle,
            false,
            Some((self.frame.floor(false), self.frame, source)),
        );
        active
    }

    fn block(&self, measured: u64, probes: u64) -> PrivateWakeCoverage {
        let view = read(&self.case).unwrap();
        assert_eq!(
            (view.measured_frames, view.probe_frames),
            (measured, probes)
        );
        assert_eq!((view.primary_frames, view.both_frames), (0, 0));
        assert_pairs(&view, measured);
        view
    }
}

#[test]
fn nine_busy_reads_hide_one_or_two_new_blocks_on_opposite_sides_of_the_boundary() {
    for (remainder, closed) in [(374, 1_500), (375, 2_250)] {
        // Compare nine consecutive misses with a run inspecting each release.
        for inspect in [false, true] {
            let mut feed = Feed::new(remainder);
            let permit = current(&feed.case.source);
            for poll in 1..=9 {
                for _ in 0..POLL {
                    assert!(feed.next(Some(true)));
                }
                let busy = permit.coverage.try_lock().unwrap();
                assert_eq!(read(&feed.case), None);
                drop(busy);
                if inspect {
                    let expected = BLOCK + (remainder + poll * POLL) / BLOCK * BLOCK;
                    feed.block(expected, expected.saturating_sub(BLOCK + remainder));
                }
            }
            let visible = feed.block(closed, closed - BLOCK - remainder);
            // At 374 this closes a block. At 375 the first pair of the next
            // block must leave every published counter unchanged.
            assert!(feed.next(Some(true)));
            let next = feed.block(2_250, 1_500 - remainder);
            if remainder == 375 {
                assert_eq!(next, visible);
            }
            feed.case.listener.revoke();
            assert_eq!(read(&feed.case), None);
            let p = position(&feed.case, feed.number + 1);
            assert!(feed.case.source.probe(p, 42, 3, &feed.demand).is_none());
        }
    }
}

#[test]
fn busy_at_completion_instead_loses_the_position_and_restarts_warmup() {
    let mut feed = Feed::new(BLOCK - 1);
    let old = feed.block(BLOCK, 0);
    let source = &feed.case.source;
    let permit = current(source);
    feed.number += 1;
    let p = position(&feed.case, feed.number);
    let work = source.probe(p, 42, 3, &feed.demand).unwrap();
    assert!(work.active());
    let reader = permit.coverage.try_lock().unwrap();
    work.finish_frame(
        Some(p.bound),
        1.,
        Some(true),
        PrimaryStep::Idle,
        false,
        Some((feed.frame.floor(false), feed.frame, source)),
    );
    drop(reader);
    assert_eq!(read(&feed.case), Some(old));
    for _ in 0..WARM {
        assert!(!feed.next(None));
        assert_eq!(read(&feed.case), Some(old));
    }
    assert!(feed.next(Some(true)));
    feed.block(1_500, 1);
}

#[test]
fn unanswered_probes_keep_the_old_block_visible_without_measuring_silence() {
    let mut feed = Feed::new(BLOCK - 1);
    let old = read(&feed.case).unwrap();
    let mut attempts = 0;
    for i in 1..=NINETY_SECONDS {
        let active = feed.next(None);
        assert_eq!(active, (i - 1).is_multiple_of(WARM + 1));
        attempts += u64::from(active);
        if i.is_multiple_of(POLL) {
            assert_eq!(read(&feed.case), Some(old));
        }
    }
    // 34 cycles of one missing result and 32 warm-up frames, then one
    // missing result and two warm-up frames. One valid pair is still due.
    assert_eq!(attempts, 35);
    for _ in 0..30 {
        assert!(!feed.next(Some(true)));
        assert_eq!(read(&feed.case), Some(old));
    }
    assert!(feed.next(Some(true)));
    feed.block(1_500, 1);
}

#[test]
fn the_last_position_is_fresh_for_two_seconds_inclusive() {
    // Check exactly the stamp predicate used by Hub::coverage. Polling a
    // live permit at the deadline would include the scheduler's own delay.
    let now = AmbientStamp::now();
    for (ms, fresh) in [
        (1_920, true),
        (2_000, true),
        (2_001, false),
        (2_080, false),
        (89_920, false),
        (90_000, false),
    ] {
        assert_eq!(now.accepts(prior(now, ms)), fresh, "age={ms}");
    }
}

#[test]
fn ninety_seconds_without_observation_hide_the_block_until_the_first_warm_frame() {
    for gap in [1, 26, NINETY_SECONDS - 1, NINETY_SECONDS] {
        compare_rooms(gap);
    }
}

fn compare_rooms(gap: u64) {
    let mut c = Case::new();
    c.source.hub.peer = Some(Arc::new(|_, _| unreachable!()));
    let frame = stereo();
    let demand = c.audience.subscribe();
    let (mut producer, _rx) = capture_ring();
    let other = c
        .window
        .hub
        .register(&mut producer, ROOMS[1], 42, c.room.subscribe())
        .unwrap();
    let last = WARM + 2 * BLOCK - 1;
    let end = last + gap;
    let oldest_grant = ((end - 1) * FRAME_MS).next_multiple_of(1_000);
    let since = c.end.unix_ms.checked_sub(oldest_grant + 1).unwrap();
    // Backdate the complete history, including one renewal per second.
    // As in access.rs, past frames cannot be submitted to a live permit.
    let mut previous = None;
    for n in 1..=end {
        let ms = (end - n) * FRAME_MS;
        let age = ms.next_multiple_of(1_000);
        if previous != Some(age) {
            let mut grant = c.grant(age);
            grant.since_unix_ms = since;
            let _keys = incomplete::issue(&mut grant).unwrap();
            let at = prior(c.end, age);
            c.window.refresh_at(grant, at.unix_ms, at).unwrap();
            previous = Some(age);
        }
        let mut p = position(&c, n);
        p.bound = prior(c.end, ms);
        p.bound.source_bound_ms = p.bound.unix_ms;
        let pair = (n <= last).then_some((n == 50, false));
        // Identical histories, then no observation here vs observations
        // without a result there. Neither room has a new measured pair.
        if pair.is_some() {
            current(&c.source)
                .coverage
                .try_lock()
                .unwrap()
                .advance(3, p, pair);
        }
        // For the last five fresh positions also verify the expected
        // attempt cadence through the live ticket (including attempt 35).
        if n > last && ms <= 4 * FRAME_MS {
            let work = other.probe(p, 42, 3, &demand).unwrap();
            assert_eq!(work.active(), (n - last - 1).is_multiple_of(WARM + 1));
            work.finish_frame(
                Some(p.bound),
                1.,
                None,
                PrimaryStep::Idle,
                false,
                Some((frame.floor(false), frame, &other)),
            );
        } else {
            current(&other)
                .coverage
                .try_lock()
                .unwrap()
                .advance(3, p, pair);
        }
    }
    assert!(current(&c.source).valid());
    let old = c.window.hub.coverage(ROOMS[1], 42, 3).unwrap();
    assert_eq!((old.measured_frames, old.primary_frames), (750, 1));
    assert_eq!(read(&c), (gap == 1).then_some(old), "gap={gap}");
    let mut feed = Feed {
        case: c,
        demand,
        frame,
        number: end,
    };
    for _ in 0..WARM {
        assert!(!feed.next(None));
        assert_eq!(read(&feed.case), Some(old));
    }
    assert!(feed.next(Some(true)));
    let new = read(&feed.case).unwrap();
    // Only the resumed active position has stereo metadata. The seeded
    // history counted primary/probe pairs without claiming HF12 data.
    assert_pairs(&new, 1);
    assert_eq!(
        (new.measured_frames, new.primary_frames, new.probe_frames),
        (1_500, 1, 1)
    );
}
