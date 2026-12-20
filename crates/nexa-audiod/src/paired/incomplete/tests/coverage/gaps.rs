//! HF111. Distinguish skipped reads, excluded positions and unanswered
//! probes at the private meter. No RPC, model, playback or capture device.
use super::*;
use crate::{channel_comparison::Frame as Stereo, dsp::FRAME_SAMPLES, runtime::PrimaryStep};
use nexa_proto::v1::PrivateWakeCoverage;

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
        // One synthetic pair above both low bands exercises the HF12
        // denominator without scheduling a peer inference.
        case.source.hub.peer = Some(Arc::new(|_, _| unreachable!()));
        let (mut tx, mut rx) = capture_ring();
        rx.compare_during(Some(3));
        let mono = [1. / 32.; FRAME_SAMPLES];
        tx.try_push_stereo(&mono, &[1024; 2 * FRAME_SAMPLES], 0, Some(3))
            .unwrap();
        assert_eq!(rx.try_read(&mut [0.; FRAME_SAMPLES]), FRAME_SAMPLES);
        case.open();
        let mut feed = Self {
            demand: case.audience.subscribe(),
            case,
            frame: rx.take_channels(Some(3)).unwrap(),
            number: 0,
        };
        for n in 1..=WARM + BLOCK + remainder {
            assert_eq!(feed.next(Some(false)), n > WARM);
        }
        let old = read(&feed.case).unwrap();
        assert_eq!(old.measured_frames, BLOCK);
        assert!(old.channel_floor.unwrap().raw_pairs.is_some());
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
            0.,
            result,
            PrimaryStep::Idle,
            false,
            Some((self.frame.floor(false), self.frame, source)),
        );
        active
    }
}

#[test]
fn nine_busy_reads_hide_one_or_two_new_blocks_on_opposite_sides_of_the_boundary() {
    for (remainder, closed) in [(374, 1_500), (375, 2_250)] {
        let mut feed = Feed::new(remainder);
        let permit = current(&feed.case.source);
        for poll in 1..=9 {
            for _ in 0..POLL {
                assert!(feed.next(Some(true)));
            }
            // Only the diagnostic read coincides with the writer's lock.
            let busy = permit.coverage.try_lock().unwrap();
            assert_eq!(read(&feed.case), None);
            drop(busy);
            // Inspect the same position, without feeding another frame.
            let visible = read(&feed.case).unwrap();
            let expected = BLOCK + (remainder + poll * POLL) / BLOCK * BLOCK;
            assert_eq!(visible.measured_frames, expected);
            assert_eq!(
                visible.probe_frames,
                expected.saturating_sub(BLOCK + remainder)
            );
            assert_eq!(visible.channel_floor.unwrap().paired_frames, expected);
        }
        assert_eq!(read(&feed.case).unwrap().measured_frames, closed);
        // With 374 in reserve, the very next pair closes the second block.
        assert!(feed.next(Some(true)));
        assert_eq!(read(&feed.case).unwrap().measured_frames, 2_250);
        feed.case.listener.revoke();
        assert_eq!(read(&feed.case), None);
    }
}

#[test]
fn unanswered_probes_keep_the_old_block_visible_without_measuring_silence() {
    let mut feed = Feed::new(BLOCK - 1);
    let old = read(&feed.case).unwrap();
    let mut attempts = 0;
    for i in 1..=NINETY_SECONDS {
        attempts += u64::from(feed.next(None));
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
    let new = read(&feed.case).unwrap();
    assert_eq!((new.measured_frames, new.probe_frames), (1_500, 1));
    assert_eq!(new.channel_floor.unwrap().paired_frames, 1_500);
}

#[test]
fn ninety_seconds_without_observation_hide_the_block_until_the_first_warm_frame() {
    let mut c = Case::new();
    let demand = c.audience.subscribe();
    let (mut producer, _rx) = capture_ring();
    let other = c
        .window
        .hub
        .register(&mut producer, ROOMS[1], 42, c.room.subscribe())
        .unwrap();
    let last = WARM + 2 * BLOCK - 1;
    let end = last + NINETY_SECONDS;
    // Backdate the complete history, including one renewal per second.
    // As in access.rs, past frames cannot be submitted to a live permit.
    let mut previous = None;
    for n in 1..=end {
        let ms = (end - n) * 80;
        let age = ms.next_multiple_of(1_000);
        if previous != Some(age) {
            let mut grant = c.grant(age);
            grant.since_unix_ms = c.end.unix_ms - 220_000;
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
        current(&other)
            .coverage
            .try_lock()
            .unwrap()
            .advance(3, p, pair);
    }
    assert!(current(&c.source).valid());
    assert_eq!(read(&c), None);
    let old = c.window.hub.coverage(ROOMS[1], 42, 3).unwrap();
    assert_eq!((old.measured_frames, old.primary_frames), (750, 1));
    for i in 1..=WARM + 1 {
        let p = position(&c, end + i);
        let work = c.source.probe(p, 42, 3, &demand).unwrap();
        assert_eq!(work.active(), i > WARM);
        work.finish(Some(p.bound), 0., Some(true));
        if i <= WARM {
            assert_eq!(read(&c), Some(old));
        }
    }
    let new = read(&c).unwrap();
    assert_eq!(
        (new.measured_frames, new.primary_frames, new.probe_frames),
        (1_500, 1, 1)
    );
}
