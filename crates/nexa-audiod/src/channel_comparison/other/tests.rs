#![allow(clippy::unwrap_used)]

use super::*;
use crate::ring::{CaptureConsumer, CaptureProducer, PushError, StereoSnapshot, capture_ring};

mod hf20;
mod overlap;
mod sampling;

const LEASE: u64 = 41;
const DEMAND: Option<u64> = Some(12);
const N: usize = FRAME_SAMPLES;

impl ClockSample {
    // Simulate elapsed time without distorting either sampling interval.
    fn age_monotonic(&mut self, elapsed: Duration) {
        self.started -= elapsed;
        self.before -= elapsed;
        self.monotonic -= elapsed;
    }
}

fn setup() -> (OtherRing, CaptureProducer, CaptureConsumer) {
    let (mut tx, mut rx) = capture_ring();
    let ring = OtherRing::default();
    tx.set_other(ring.clone());
    rx.compare_during(DEMAND);
    assert!(ring.grant(LEASE));
    (ring, tx, rx)
}

fn push(
    tx: &mut CaptureProducer,
    before: StereoSnapshot,
    value: i16,
    count: usize,
) -> Result<(), PushError> {
    let raw = [123, value].repeat(count);
    let mono = [123. / 32768.; N];
    tx.try_push_compared(&mono[..count], &raw, 0, before)
}

fn take(rx: &mut CaptureConsumer) -> Frame {
    let mut out = [0.; N];
    assert_eq!(rx.try_read(&mut out), N);
    assert_eq!(out, [123. / 32768.; N]);
    let frame = rx.take_channels(DEMAND).unwrap();
    assert_eq!(frame.energy[0], 123 * 123 * STEP);
    frame.classify(0.9, false).unwrap()
}

fn write(tx: &mut CaptureProducer, rx: &mut CaptureConsumer, value: i16) -> Frame {
    let before = tx.stereo_snapshot(Some(0));
    push(tx, before, value, N).unwrap();
    take(rx)
}

fn totals(frames: &[Frame]) -> Totals {
    frames
        .iter()
        .fold(Totals::default(), |t, &f| t.append(f, N).unwrap())
}

#[test]
fn both_orientations_partial_reads_crossing_frame_boundaries_recover_exact_s16() {
    for live in 0..2 {
        let (mut tx, mut rx) = crate::ring::capture_ring_with_frames(2);
        let ring = OtherRing::default();
        tx.set_other(ring.clone());
        rx.compare_during(DEMAND);
        assert!(ring.grant(LEASE));
        let a = [i16::MIN, i16::MAX, -56, 0, 1, 32701];
        let raw: Vec<_> = (0..2 * N).map(|i| [a[i % 6], a[(i + 1) % 6]]).collect();
        let mono: Vec<_> = raw.iter().map(|p| f32::from(p[live]) / 32768.).collect();
        let expected: Vec<_> = raw.iter().flat_map(|p| p[1 - live].to_le_bytes()).collect();
        for (i, (begin, end)) in [(0, 319), (319, N + 3), (N + 3, 2 * N)]
            .into_iter()
            .enumerate()
        {
            let before = tx.stereo_snapshot(Some(0));
            tx.try_push_compared(
                &mono[begin..end],
                raw[begin..end].as_flattened(),
                live,
                before,
            )
            .unwrap();
            let s = ring.0.state.lock().unwrap();
            assert_eq!(s.counter, [1, 3, 4][i]);
            if i == 0 {
                assert_ne!(s.slots[1].sealed[..638], expected[..638]);
            }
        }
        let mut received = [0.; N];
        let mut stats = Totals::default();
        for block in mono.as_chunks::<N>().0 {
            assert_eq!(rx.try_read(&mut received), N);
            assert_eq!(&received, block);
            let f = rx
                .take_channels(DEMAND)
                .unwrap()
                .classify(0.9, false)
                .unwrap();
            stats = stats.append(f, N).unwrap();
        }
        assert_eq!(stats.report(2 * N).unwrap().live_channel, Some(live as u32));
        assert_eq!(*ring.read(stats, LEASE).unwrap(), expected);
        assert!(ring.read(stats, 0).is_none() && ring.read(stats, LEASE + 1).is_none());
    }
}

#[test]
fn missing_lease_margin_demand_or_pre_read_snapshot_disables_only_the_peer() {
    let (mut tx, mut rx) = capture_ring();
    let ring = OtherRing::default();
    tx.set_other(ring.clone());
    rx.compare_during(DEMAND);
    assert!(!ring.grant(0));
    let unsigned = write(&mut tx, &mut rx, 12);
    assert!(unsigned.other.is_none());
    assert!(ring.0.state.lock().unwrap().slots.is_empty());
    let late = tx.stereo_snapshot(Some(0));
    assert!(ring.grant(LEASE));
    let old = tx.stereo_snapshot(Some(60_000));
    let unknown = tx.stereo_snapshot(None);
    for before in [late, old, unknown] {
        push(&mut tx, before, 12, N).unwrap();
        assert!(take(&mut rx).other.is_none());
    }
    tx.try_push_stereo(&[123. / 32768.; N], &[123, -99].repeat(N), 0, DEMAND)
        .unwrap();
    assert!(take(&mut rx).other.is_none());
    rx.compare_during(None);
    let before = tx.stereo_snapshot(Some(0));
    rx.compare_during(DEMAND);
    push(&mut tx, before, 14, N).unwrap();
    assert_eq!(rx.try_read(&mut [0.; N]), N);
    assert!(rx.take_channels(DEMAND).is_none());
    assert_eq!(ring.0.state.lock().unwrap().counter, 0);
    let before = tx.stereo_snapshot(Some(0));
    rx.compare_during(None);
    rx.compare_during(DEMAND);
    push(&mut tx, before, -45, N).unwrap();
    assert!(take(&mut rx).other.is_none());
    let good = totals(&[write(&mut tx, &mut rx, -45)]);
    assert!(ring.read(good, LEASE).is_some());
    rx.compare_during(None);
    assert!(ring.read(good, LEASE).is_none());
}

#[test]
fn revoke_rekey_renew_and_expire_never_resurrect_an_old_partial_or_lease() {
    let (ring, mut tx, mut rx) = setup();
    let t = totals(&[write(&mut tx, &mut rx, -1)]);
    assert!(ring.grant(LEASE));
    assert!(ring.read(t, LEASE).is_some());
    let partial = tx.stereo_snapshot(Some(0));
    push(&mut tx, partial, 1, 201).unwrap();
    let blocked = tx.stereo_snapshot(Some(0));
    ring.clear();
    {
        let s = ring.0.state.lock().unwrap();
        assert!(s.slots.is_empty() && s.window.is_none() && s.key.is_none());
        assert!(
            ring.0
                .live
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .key
                .upgrade()
                .is_none()
        );
    }
    assert!(!ring.grant(LEASE) && ring.read(t, LEASE).is_none());
    assert!(ring.grant(42));
    push(&mut tx, blocked, 2, N - 201).unwrap();
    assert!(take(&mut rx).other.is_none());
    assert!(ring.read(t, 42).is_none());
    let before = tx.stereo_snapshot(Some(0));
    push(&mut tx, before, 3, 471).unwrap();
    assert!(ring.grant(43));
    let after = tx.stereo_snapshot(Some(0));
    push(&mut tx, after, 3, N - 471).unwrap();
    let mixed = take(&mut rx);
    assert!(mixed.other.is_none() && totals(&[mixed]).report(N).is_some());
    let new = totals(&[write(&mut tx, &mut rx, 55)]);
    assert!(ring.read(new, 43).is_some());
    {
        let mut state = ring.0.state.lock().unwrap();
        let (_, refresh) = state.window.as_mut().unwrap();
        refresh.age_monotonic(TTL);
        refresh.wall -= TTL;
    }
    assert!(!ring.grant(43));
    assert!(ring.read(new, 43).is_none());
    assert!(ring.grant(44));
    let now = totals(&[write(&mut tx, &mut rx, 56)]);
    ring.0.state.lock().unwrap().window.as_mut().unwrap().1.wall += Duration::from_secs(10);
    assert!(ring.read(now, 44).is_none() && !ring.grant(44));
}

#[test]
fn totals_cannot_join_sources_noncontiguous_frames_or_different_keys() {
    let (ring, mut tx, mut rx) = setup();
    let (other, mut tx2, mut rx2) = setup();
    let first = write(&mut tx, &mut rx, 23);
    let second = write(&mut tx, &mut rx, 24);
    let third = write(&mut tx, &mut rx, 25);
    let _x = write(&mut tx2, &mut rx2, 21);
    let y = write(&mut tx2, &mut rx2, 22);
    let ordered = totals(&[first, second, third]);
    assert!(ring.read(ordered, LEASE).is_some());
    assert!(other.read(ordered, LEASE).is_none());
    for pair in [[first, first], [second, first], [first, third], [first, y]] {
        let report = totals(&pair);
        assert!(report.report(2 * N).is_some());
        assert!(ring.read(report, LEASE).is_none() && other.read(report, LEASE).is_none());
    }
    assert!(ring.grant(43));
    let fourth = write(&mut tx, &mut rx, 26);
    assert!(ring.read(totals(&[third, fourth]), 43).is_none());
    assert!(ring.read(totals(&[fourth]), 43).is_some());
    drop(tx);
    assert!(ring.read(totals(&[fourth]), 43).is_none());
}

#[test]
fn full_pcm_queue_xrun_and_misalignment_do_not_shift_future_reads() {
    let (ring, mut tx, mut rx) = setup();
    let first = tx.stereo_snapshot(Some(0));
    push(&mut tx, first, 199, N).unwrap();
    let full = tx.stereo_snapshot(Some(0));
    assert_eq!(push(&mut tx, full, 201, N), Err(PushError::Full));
    let old = totals(&[take(&mut rx)]);
    assert_eq!(
        *ring.read(old, LEASE).unwrap(),
        199_i16.to_le_bytes().repeat(N)
    );
    let half = tx.stereo_snapshot(Some(0));
    push(&mut tx, half, -302, 371).unwrap();
    assert_eq!(rx.try_read(&mut [0.; 44]), 44);
    let stale = tx.stereo_snapshot(Some(0));
    tx.mark_discontinuity();
    assert!(ring.read(old, LEASE).is_none());
    assert_eq!(rx.discard_if_discontinuous(), Ok(Some(371 - 44)));
    push(&mut tx, stale, -301, N).unwrap();
    assert!(take(&mut rx).other.is_none());
    let fresh = totals(&[write(&mut tx, &mut rx, -300)]);
    assert_eq!(
        *ring.read(fresh, LEASE).unwrap(),
        (-300_i16).to_le_bytes().repeat(N)
    );
    let before = tx.stereo_snapshot(Some(0));
    tx.try_push_compared(&[123. / 32768.; N], &[124, -99].repeat(N), 0, before)
        .unwrap();
    assert_eq!(rx.try_read(&mut [0.; N]), N);
    assert!(rx.take_channels(DEMAND).is_none());
}

#[test]
fn busy_or_exhausted_sealer_never_blocks_totals_or_pcm() {
    let (ring, mut tx, mut rx) = setup();
    let before = tx.stereo_snapshot(Some(0));
    let mut state = ring.0.state.lock().unwrap();
    push(&mut tx, before, -723, N).unwrap();
    assert!(take(&mut rx).other.is_none());
    let absent = tx.stereo_snapshot(Some(0));
    drop(state);
    push(&mut tx, absent, -724, N).unwrap();
    assert!(take(&mut rx).other.is_none());
    state = ring.0.state.lock().unwrap();
    state.counter = u64::MAX;
    drop(state);
    let frame = write(&mut tx, &mut rx, 44);
    assert!(frame.other.is_none());
    assert_eq!(
        totals(&[frame]).report(N).unwrap().energy[1],
        44 * 44 * STEP
    );
}

#[test]
fn limit_wrap_staleness_and_authentication_fail_closed() {
    let (ring, mut tx, mut rx) = setup();
    let mut frames = vec![];
    assert!(ring.read(Totals::default(), LEASE).is_none());
    for i in 0..CAPACITY {
        frames.push(write(&mut tx, &mut rx, i as i16));
    }
    let full = totals(&frames[..87]);
    let expected: Vec<_> = (0..87_i16)
        .flat_map(|v| v.to_le_bytes().repeat(N))
        .collect();
    assert_eq!(*ring.read(full, LEASE).unwrap(), expected);
    assert!(ring.read(totals(&frames[..88]), LEASE).is_none());
    let last = write(&mut tx, &mut rx, 150);
    assert!(ring.read(full, LEASE).is_none());
    assert!(ring.read(totals(&[last]), LEASE).is_some());
    let pair = totals(&[frames[1], frames[2]]);
    for forged in [
        Totals { live: 1, ..pair },
        Totals {
            generation: 15,
            ..pair
        },
    ] {
        assert!(ring.read(forged, LEASE).is_none());
    }
    {
        let mut state = ring.0.state.lock().unwrap();
        state.slots.swap(2, 3);
    }
    assert!(ring.read(pair, LEASE).is_none());
    {
        let mut state = ring.0.state.lock().unwrap();
        state.slots.swap(2, 3);
        state.slots[3].sealed[0] ^= 1;
    }
    assert!(ring.read(pair, LEASE).is_none());
    ring.0.state.lock().unwrap().slots[2].earliest = Some(Instant::now() - HISTORY);
    assert!(ring.read(totals(&[frames[1]]), LEASE).is_none());
    assert!(ring.grant(LEASE));
    assert!(ring.0.state.lock().unwrap().slots[2].earliest.is_none());
    assert!(ring.read(totals(&[last]), LEASE).is_some());
}

#[test]
fn measurement_queue_overflow_does_not_relabel_slots_or_advance_missing_frames() {
    let (ring, mut tx, mut rx) = setup();
    for i in 1..=3_i16 {
        let before = tx.stereo_snapshot(Some(0));
        push(&mut tx, before, i, N).unwrap();
        assert_eq!(rx.try_read(&mut [0.; N]), N);
    }
    // capture_ring() allocates two diagnostic slots for its one mono frame.
    assert!(rx.take_channels(DEMAND).is_none());
    assert_eq!(ring.0.state.lock().unwrap().counter, 2);
    let recovered = totals(&[write(&mut tx, &mut rx, 4)]);
    assert_eq!(
        *ring.read(recovered, LEASE).unwrap(),
        4_i16.to_le_bytes().repeat(N)
    );
}

#[test]
fn synthetic_cost_per_eighty_ms_of_both_capture_paths() {
    const CASES: usize = 384;
    let data = [123, -7].repeat(N);
    let mono = [123. / 32768.; N];
    for block in [N, N / 4] {
        for seal in [false, true] {
            let (ring, mut tx, mut rx) = setup();
            if !seal {
                ring.clear();
            }
            let mut times = [0_u128; CASES];
            let storage = ring.0.state.lock().unwrap().slots.as_ptr();
            for ns in &mut times {
                let start = Instant::now();
                for (part, raw) in mono.chunks(block).zip(data.chunks(2 * block)) {
                    let before = tx.stereo_snapshot(Some(0));
                    tx.try_push_compared(part, raw, 0, before).unwrap();
                }
                *ns = start.elapsed().as_nanos();
                assert_eq!(take(&mut rx).other.is_some(), seal);
            }
            assert_eq!(storage, ring.0.state.lock().unwrap().slots.as_ptr());
            times.sort_unstable();
            let [p50, p95, p99] = [50, 95, 99].map(|p| times[(p * CASES).div_ceil(100) - 1]);
            eprintln!(
                "stereo synthetic n={CASES} block={block} sealed={seal} ns_per_frame={p50}/{p95}/{p99} slot_bytes={}",
                std::mem::size_of::<Slot>() * CAPACITY
            );
        }
    }
}

impl OtherRing {
    /// Shift only the producer reference. Leave the actual validity
    /// decision to the next snapshot or read, without a probe of our own.
    pub(crate) fn backdate_refresh_for_test(&self, monotonic: Duration, wall: Duration) {
        let mut state = self.0.state.lock().unwrap();
        assert!(state.key.is_some());
        let refresh = &mut state.window.as_mut().unwrap().1;
        refresh.age_monotonic(monotonic);
        refresh.wall -= wall;
    }

    /// Expire only the producer credential while an already opened read
    /// is in flight. Let snapshot perform the actual retirement.
    pub(crate) fn expire_producer_for_test(&self) {
        {
            let mut state = self.0.state.lock().unwrap();
            assert!(state.key.is_some());
            let refresh = &mut state.window.as_mut().unwrap().1;
            refresh.age_monotonic(TTL);
            refresh.wall -= TTL;
        }
        assert!(self.snapshot(0).is_none());
        assert!(self.0.state.lock().unwrap().key.is_none());
    }
}
