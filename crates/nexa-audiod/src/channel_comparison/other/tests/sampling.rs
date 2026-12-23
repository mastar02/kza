//! Synthetic clock pairs. No sleeping, scheduler assumptions or global hook.
use super::*;

const MS: Duration = Duration::from_millis(1);
const NS: Duration = Duration::from_nanos(1);

fn after(base: ClockSample, elapsed: Duration) -> ClockSample {
    ClockSample::sample(|| {
        let at = base.monotonic + elapsed;
        (at, base.wall + elapsed, at)
    })
    .unwrap()
}

fn paused(base: ClockSample, delay: Duration, attempts: u32) -> Option<ClockSample> {
    let mut calls = 0;
    let result = ClockSample::sample(|| {
        let at = base.monotonic + delay * calls;
        let duration = if calls < attempts { delay } else { NS };
        calls += 1;
        (
            at,
            base.wall + (at - base.monotonic) + duration,
            at + duration,
        )
    });
    assert_eq!(calls, if delay < MS { 1 } else { (attempts + 1).min(3) });
    result
}

#[test]
fn a_descheduled_pair_does_not_revoke_an_existing_peer() {
    let (ring, mut tx, mut rx) = setup();
    let t = totals(&[write(&mut tx, &mut rx, -25)]);
    let before = ring.read(t, LEASE).unwrap();
    let mut state = ring.0.state.lock().unwrap();
    let reference = state.window.unwrap().1;
    let base = after(reference, 20 * MS);
    for delay in [MS - NS, MS, 2 * MS + NS, 8 * MS] {
        // The previous two-read implementation paired the first instant with
        // the late wall read and could lose all retained frames.
        let split = Clock {
            monotonic: base.monotonic,
            wall: base.wall + delay,
        };
        assert_eq!(split.since(reference.clock()).is_none(), delay > 2 * MS);
        let now = state
            .current_with(&ring, || paused(base, delay, 2))
            .unwrap();
        assert_eq!(now.started, base.monotonic);
        assert_eq!(now.issuance().is_some(), delay < MS);
    }
    drop(state);
    assert!(ring.still_current(&t));
    assert_eq!(ring.read(t, LEASE).unwrap().as_slice(), before.as_slice());
}

#[test]
fn three_slow_pairs_retire_the_lease_and_cannot_reuse_a_good_read() {
    let (ring, mut tx, mut rx) = setup();
    let t = totals(&[write(&mut tx, &mut rx, -12)]);
    let in_flight = ring.access(LEASE).unwrap();
    let base = ring.0.state.lock().unwrap().window.unwrap().1;
    assert!(!ring.grant_with(LEASE, || paused(base, MS, 3)));
    assert!(!ring.still_current(&t));
    assert!(in_flight.current(&ring, &t).is_none());
    assert!(ring.snapshot(0).is_none() && ring.read(t, LEASE).is_none());
    assert!(!ring.grant(LEASE));
    assert!(!ring.grant_with(LEASE + 1, || paused(base, 8 * MS, 3)));
    let state = ring.0.state.lock().unwrap();
    assert!(state.key.is_none() && state.window.is_none() && state.slots.is_empty());
    drop(state);
    assert!(!ring.grant(LEASE + 1));
    assert!(ring.grant(LEASE + 2));
    assert!(ring.read(t, LEASE + 2).is_none());
}

#[test]
fn delays_never_buy_a_ticket_or_extra_lifetime() {
    let start = ClockSample::now().unwrap();
    let mark = after(start, 20 * MS);
    let late = paused(mark, 8 * MS, 1).unwrap();
    assert_eq!(late.earliest(start.monotonic, 20), Some(start.monotonic));
    assert!(late.earliest(start.monotonic, 21).is_none());
    let live_limit = mark.monotonic + 500 * MS;
    let before = live_limit - NS;
    let wall = mark.wall + 500 * MS - NS;
    let last = ClockSample::sample(|| (before, wall, before)).unwrap();
    let edge = ClockSample::sample(|| (before, wall, live_limit)).unwrap();
    assert!(last.live_for(mark));
    assert!(!edge.live_for(mark));
    let deadline = mark.monotonic + TTL;
    let age = deadline - late.monotonic;
    assert!(after(late, age - NS).current_since(late));
    assert!(!after(late, age).current_since(late));
    let mut wall_expired = after(mark, TTL - MS);
    wall_expired.wall = mark.wall + TTL;
    assert!(!wall_expired.current_since(mark));
    let near = after(mark, TTL - 8 * MS);
    assert!(!paused(near, 8 * MS, 1).unwrap().current_since(mark));
    let edge = after(start, HISTORY - 8 * MS);
    assert!(
        paused(edge, 8 * MS, 1)
            .unwrap()
            .earliest(start.monotonic, 11_992)
            .is_none()
    );
    let old = after(start, HISTORY);
    assert!(old.earliest(start.monotonic, 12_000).is_none());
    assert!(old.earliest(start.monotonic, 11_999).is_some());
}

#[test]
fn a_clock_jump_in_a_fast_pair_is_never_retried() {
    for offset in [2 * MS, 2 * MS + NS] {
        for ahead in [false, true] {
            let (ring, _, _) = setup();
            let mut state = ring.0.state.lock().unwrap();
            let base = after(state.window.unwrap().1, Duration::ZERO);
            state.window.as_mut().unwrap().1 = base;
            let wall = base.wall + 20 * MS;
            let at = base.monotonic + 20 * MS;
            let mut calls = 0;
            let now = state.current_with(&ring, || {
                ClockSample::sample(|| {
                    calls += 1;
                    (at, if ahead { wall + offset } else { wall - offset }, at)
                })
            });
            assert_eq!(calls, 1);
            assert_eq!(now.is_some(), offset == 2 * MS);
            assert_eq!(state.key.is_some(), offset == 2 * MS);
        }
    }
}

#[test]
fn even_a_short_final_pair_must_not_mask_a_clock_jump() {
    let start = after(ClockSample::now().unwrap(), Duration::ZERO);
    let at = start.monotonic + 20 * MS;
    let wall = start.wall + 20 * MS;
    let lag = Duration::from_micros(300);
    // A forward jump just outside the limit could look safe if checked
    // only against the final instant. The opposite applies at renewal.
    let mut pairs = [(at - 8 * MS, wall, at), (at, wall + 2 * MS + NS, at + lag)].into_iter();
    let reading = ClockSample::sample(|| pairs.next().unwrap()).unwrap();
    assert!(!reading.current_since(start));
    assert!(!reading.live_for(start));
    let refresh =
        ClockSample::sample(|| (start.monotonic, start.wall, start.monotonic + lag)).unwrap();
    let reading = ClockSample::sample(|| (at, wall - 2 * MS - NS, at)).unwrap();
    assert!(!reading.current_since(refresh));
}

#[test]
fn live_read_checks_both_ends_of_the_issuance_sample() {
    let origin = after(ClockSample::now().unwrap(), Duration::ZERO);
    let issued_at = origin.monotonic + 10 * MS;
    let issue = ClockSample::sample(|| {
        (
            issued_at,
            origin.wall + Duration::from_micros(10_050),
            issued_at + Duration::from_micros(300),
        )
    })
    .unwrap();
    let read_at = origin.monotonic + 30 * MS;
    let read = |us| {
        ClockSample::sample(|| (read_at, origin.wall + Duration::from_micros(us), read_at)).unwrap()
    };
    // All three readings agree with the lease origin. Using only the
    // first issuance instant would miss 2.15 ms of drift in the last pair.
    assert!(issue.current_since(origin));
    assert!(read(31_900).current_since(origin));
    let issued = issue.issuance().unwrap();
    assert!(read(31_750).live_for(issued));
    assert!(!read(31_751).live_for(issued));
    assert!(!read(31_900).live_for(issued));
}

#[test]
fn a_reversed_or_expired_sample_cannot_start_a_lease() {
    let (ring, _, _) = setup();
    let at = Instant::now();
    let wall = SystemTime::now();
    for (lease, observations) in [
        (LEASE + 1, vec![(at, wall, at - NS)]),
        (LEASE + 2, vec![(at, wall, at + MS), (at, wall, at)]),
        (LEASE + 3, vec![(at, wall, at + TTL)]),
    ] {
        let mut pairs = observations.into_iter();
        assert!(!ring.grant_with(lease, || ClockSample::sample(|| pairs.next().unwrap())));
        assert!(ring.snapshot(0).is_none());
    }
}

#[test]
fn retrying_a_new_grant_does_not_admit_the_lost_interval() {
    let (ring, _, _) = setup();
    let last = ring.0.state.lock().unwrap().window.unwrap().1;
    let base = after(last, MS);
    assert!(ring.grant_with(LEASE + 1, || paused(base, 8 * MS, 1)));
    let (opened, granted) = ring.0.state.lock().unwrap().window.unwrap();
    assert_eq!(granted.started, base.monotonic);
    assert_eq!(opened, base.monotonic + 8 * MS + NS);
    assert!(granted.earliest(opened, 0).is_none());
    assert!(granted.issuance().is_none());
    let next = after(granted, MS);
    assert_eq!(next.earliest(opened, 1), Some(opened));
    assert!(next.earliest(opened, 2).is_none());

    // A fresh pair can verify a later read. It cannot move the start
    // of the 3 s renewal deadline past the initial sampling attempt.
    let deadline = after(base, TTL);
    assert!(!ring.grant_with(LEASE + 1, || Some(deadline)));
    assert!(ring.snapshot(0).is_none());
}

#[test]
fn a_retry_that_straddles_the_reference_cannot_prove_ordering() {
    let (ring, _, _) = setup();
    let last = ring.0.state.lock().unwrap().window.unwrap().1;
    let start = after(last, MS);
    let issued = after(start, 4 * MS);
    let crossing = paused(start, 8 * MS, 1).unwrap();
    // The final pair alone would look recent and consistent.
    assert!(issued.clock().live_at(crossing.clock()));
    assert!(!crossing.live_for(issued));
    assert!(!crossing.current_since(issued));
    assert!(ring.grant_with(LEASE, || Some(issued)));
    assert!(!ring.grant_with(LEASE, || Some(crossing)));
    assert!(ring.snapshot(0).is_none());
}

impl OtherRing {
    // Enter the same terminal state as three consecutively stalled clock
    // reads. Keep the injected clock local to this synthetic source.
    pub(crate) fn stall_renewal_for_test(&self, lease: u64) {
        let base = {
            let state = self.0.state.lock().unwrap();
            assert_eq!(state.lease, lease);
            state.window.unwrap().1
        };
        assert!(!self.grant_with(lease, || paused(base, MS, 3)));
        assert!(self.snapshot(0).is_none());
    }
}
