//! HF25-A. Test the real aligned stereo writer without opening any audio.
#![allow(clippy::unwrap_used)]

use super::{Completed, FRAME_SAMPLES as N, Frame, OtherRing, Totals};
use crate::ring::{CaptureConsumer, CaptureProducer, capture_ring};
use std::{hint::black_box, time::Instant};

const HALF: usize = N / 2;
const GENERATION: u64 = 47;
const LEASE: u64 = 18;
type Stereo = [[i16; 2]; N];

struct Rig {
    ring: OtherRing,
    tx: CaptureProducer,
    rx: CaptureConsumer,
}

impl Rig {
    fn new() -> Self {
        let (mut tx, mut rx) = capture_ring();
        let ring = OtherRing::default();
        tx.set_other(ring.clone());
        rx.compare_during(Some(GENERATION));
        assert!(ring.grant(LEASE));
        Self { ring, tx, rx }
    }

    fn push(&mut self, samples: &[[i16; 2]], live: usize) {
        let ticket = self.tx.stereo_snapshot(Some(0));
        let mut mono = [0.; N];
        for (dst, pair) in mono.iter_mut().zip(samples) {
            *dst = f32::from(pair[live]) / 32768.;
        }
        self.tx
            .try_push_compared(&mono[..samples.len()], samples.as_flattened(), live, ticket)
            .unwrap();
    }

    fn take(&mut self) -> Frame {
        assert_eq!(self.rx.try_read(&mut [0.; N]), N);
        self.rx.take_channels(Some(GENERATION)).unwrap()
    }

    fn frame(&mut self, samples: &Stereo, live: usize, split: usize) -> Frame {
        self.push(&samples[..split], live);
        if split < N {
            self.push(&samples[split..], live);
        }
        self.take().classify(0.75, false).unwrap()
    }

    fn prefix(&mut self, live: usize) -> Totals {
        let mut totals = Totals::default();
        for _ in 0..63 {
            totals = totals.append(self.frame(&[[0, 0]; N], live, N), N).unwrap();
        }
        totals
    }
}

fn energy(samples: &[[i16; 2]]) -> [u64; 2] {
    [0, 1].map(|side| {
        samples
            .iter()
            .map(|p| i64::from(p[side]).pow(2) as u64)
            .sum()
    })
}

#[test]
fn hf25_all_prefixes_both_orientations_and_renewals_are_sample_exact() {
    for live in [0, 1] {
        let mut rig = Rig::new();
        let mut totals = Totals::default();
        let mut expected = [0; 2];
        for k in 0..=87 {
            if k % 12 == 0 {
                assert!(rig.ring.grant(LEASE));
            }
            let stereo: Stereo = std::array::from_fn(|i| {
                [
                    ((k * N + i) * 179) as i16,
                    if i == HALF - 1 {
                        i16::MIN
                    } else {
                        (i as i16).wrapping_mul(-37)
                    },
                ]
            });
            let tail = rig.frame(&stereo, live, [1, 319, 320, 639, 640, 641, 1279, N][k % 8]);
            if k >= 63 {
                let half = energy(&stereo[..HALF]);
                let sum = std::array::from_fn(|i| expected[i] + half[i]);
                assert_eq!(
                    totals.capped_energy(tail, k * N, HALF),
                    Some((GENERATION, live as u8, sum))
                );
                assert!(totals.append(tail, HALF).is_none());
                assert!(totals.report(k * N + HALF).is_none());
            }
            totals = totals.append(tail, N).unwrap();
            let all = energy(&stereo);
            expected = std::array::from_fn(|i| expected[i] + all[i]);
            assert_eq!(totals.report((k + 1) * N).unwrap().energy, expected);
        }
    }
}

#[test]
fn hf25_silence_extremes_and_unused_tail_do_not_borrow_vad_or_power() {
    for live in [0, 1] {
        for (early, late) in [
            ([0, 0], [0, 0]),
            ([0, 0], [i16::MIN, i16::MAX]),
            ([i16::MAX, i16::MIN], [0, 0]),
            ([i16::MAX, i16::MIN], [i16::MIN, i16::MAX]),
        ] {
            let mut rig = Rig::new();
            let totals = rig.prefix(live);
            let mut stereo = [late; N];
            stereo[..HALF].fill(early);
            let tail = rig.frame(&stereo, live, HALF);
            for vad in [0., 0.23, 1.] {
                let t = tail.classify(vad, false).unwrap();
                assert_eq!(
                    totals.capped_energy(t, 63 * N, HALF),
                    Some((GENERATION, live as u8, energy(&stereo[..HALF])))
                );
            }
        }
    }
}

#[test]
fn hf25_every_single_split_including_both_sides_of_the_midpoint() {
    let stereo: Stereo = std::array::from_fn(|i| {
        [
            (i as i16).wrapping_mul(-33),
            if i >= HALF { i16::MIN } else { 37 },
        ]
    });
    let whole = energy(&stereo);
    let head = energy(&stereo[..HALF]);
    let expected = std::array::from_fn(|i| 63 * whole[i] + head[i]);
    for live in [0, 1] {
        let mut rig = Rig::new();
        let mut previous = std::collections::VecDeque::new();
        for _ in 0..63 {
            previous.push_back(rig.frame(&stereo, live, N));
        }
        for split in 1..N {
            if split % 64 == 0 {
                assert!(rig.ring.grant(LEASE));
            }
            let totals = previous
                .iter()
                .fold(Totals::default(), |t, f| t.append(*f, N).unwrap());
            let tail = rig.frame(&stereo, live, split);
            assert_eq!(
                totals.capped_energy(tail, 63 * N, HALF),
                Some((GENERATION, live as u8, expected)),
                "split {split}"
            );
            previous.pop_front();
            previous.push_back(tail);
        }
    }
}

#[test]
fn hf25_wrong_counts_unsealed_frames_and_impossible_totals_fail_closed() {
    let mut rig = Rig::new();
    let t = rig.prefix(0);
    let tail = rig.frame(&[[0, 0]; N], 0, HALF);
    assert_eq!(
        t.capped_energy(tail, 63 * N, HALF),
        Some((GENERATION, 0, [0, 0]))
    );
    for count in [0, 62 * N, 63 * N - 1, 63 * N + 1, 64 * N, usize::MAX] {
        assert!(t.capped_energy(tail, count, HALF).is_none());
    }
    for length in [0, HALF - 1, HALF + 1, N, usize::MAX] {
        assert!(t.capped_energy(tail, 63 * N, length).is_none());
    }
    for frames in [0, 62, 88, 150] {
        assert!(
            Totals { frames, ..t }
                .capped_energy(tail, frames as usize * N, HALF)
                .is_none()
        );
    }
    for bad in [
        Frame {
            generation: GENERATION + 1,
            ..tail
        },
        Frame { live: 1, ..tail },
        Frame {
            other: None,
            ..tail
        },
        Frame { half: None, ..tail },
        Frame {
            half: Some(super::HalfEnergy([Frame::FULL / 2 + 1, 0])),
            ..tail
        },
    ] {
        assert!(t.capped_energy(bad, 63 * N, HALF).is_none());
    }
    for (total, end) in [
        (
            Totals { generation: 0, ..t },
            Frame {
                generation: 0,
                ..tail
            },
        ),
        (Totals { live: 2, ..t }, Frame { live: 2, ..tail }),
        (
            Totals {
                energy: [0, 63 * Frame::FULL + 1],
                ..t
            },
            tail,
        ),
        (Totals { other: None, ..t }, tail),
    ] {
        assert!(total.capped_energy(end, 63 * N, HALF).is_none());
    }
}

#[test]
fn hf25_rejects_gaps_duplicate_order_channel_switch_and_unrelated_lease() {
    let zero = [[0; 2]; N];
    let mut rig = Rig::new();
    let prefix = rig.prefix(0);
    let first = rig.frame(&zero, 0, N);
    let skipped = rig.frame(&zero, 0, N);
    assert!(prefix.capped_energy(skipped, 63 * N, HALF).is_none());
    let mut duplicate = prefix.append(first, N).unwrap();
    assert!(duplicate.capped_energy(first, 64 * N, HALF).is_none());
    duplicate = duplicate.append(first, N).unwrap();
    assert!(duplicate.capped_energy(skipped, 65 * N, HALF).is_none());
    let mut foreign = Rig::new();
    foreign.prefix(0);
    let unrelated = foreign.frame(&zero, 0, N);
    assert!(prefix.capped_energy(unrelated, 63 * N, HALF).is_none());

    for fault in 0..5 {
        let mut r = Rig::new();
        let before = r.prefix(0);
        match fault {
            0 => assert!(r.ring.grant(LEASE + 1)),
            1 => r.ring.clear(),
            2 => {
                r.tx.mark_discontinuity();
                assert_eq!(r.rx.discard_if_discontinuous(), Ok(Some(0)));
            }
            3 => r.rx.compare_during(Some(GENERATION)),
            _ => r.ring.expire_producer_for_test(),
        }
        let end = r.frame(&zero, 0, N);
        if matches!(fault, 1 | 4) {
            assert!(end.half.is_none());
        }
        assert!(before.capped_energy(end, 63 * N, HALF).is_none());
    }
    let mut r = Rig::new();
    let prior = r.prefix(1);
    let switched = r.frame(&zero, 0, N);
    assert!(prior.capped_energy(switched, 63 * N, HALF).is_none());
}

#[test]
fn hf25_partial_or_inconsistent_ingress_never_publishes_a_midpoint() {
    let zero = [[0; 2]; N];
    for fault in 0..5 {
        let mut r = Rig::new();
        let before = r.prefix(0);
        r.push(&zero[..HALF], 0);
        assert!(r.rx.take_channels(Some(GENERATION)).is_none());
        match fault {
            0 => r.push(&zero[HALF..], 1),
            1 => {
                r.rx.compare_during(Some(GENERATION + 1));
                r.push(&zero[HALF..], 0);
            }
            2 => {
                let ticket = r.tx.stereo_snapshot(Some(0));
                // Even a mismatch after the endpoint vetoes a frame. Its
                // second half never contributes power to an accepted cap.
                r.tx.try_push_compared(&[0.25; HALF], zero[..HALF].as_flattened(), 0, ticket)
                    .unwrap();
            }
            3 => {
                assert!(r.ring.grant(LEASE + 1));
                r.push(&zero[HALF..], 0);
                let end = r.take();
                assert!(end.half.is_none() && before.capped_energy(end, 63 * N, HALF).is_none());
                continue;
            }
            _ => {
                drop(r.tx);
                assert_eq!(r.rx.try_read(&mut [0.; N]), HALF);
                assert!(r.rx.take_channels(Some(GENERATION)).is_none());
                continue;
            }
        }
        assert_eq!(r.rx.try_read(&mut [0.; N]), N);
        let generation = if fault == 1 {
            GENERATION + 1
        } else {
            GENERATION
        };
        assert!(r.rx.take_channels(Some(generation)).is_none());
    }
}

#[test]
fn hf25_maximum_s16_sum_and_cost_of_a_sealed_cap() {
    let mut rig = Rig::new();
    let mut totals = Totals::default();
    let stereo = [[i16::MIN; 2]; N];
    for _ in 0..87 {
        totals = totals.append(rig.frame(&stereo, 1, N), N).unwrap();
    }
    let tail = rig.frame(&stereo, 1, HALF + 1);
    assert_eq!(
        totals.capped_energy(tail, 87 * N, HALF),
        Some((GENERATION, 1, [112_000 * 32768_u64.pow(2); 2]))
    );
    const RUNS: usize = 512;
    const BATCH: usize = 64;
    let mut times = [0; RUNS];
    for value in &mut times {
        let start = Instant::now();
        for _ in 0..BATCH {
            let measured = black_box(totals).capped_energy(
                black_box(tail),
                black_box(87 * N),
                black_box(HALF),
            );
            assert!(black_box(measured).is_some());
        }
        *value = start.elapsed().as_nanos() / BATCH as u128;
    }
    times.sort_unstable();
    let [p50, p95, p99] = [50, 95, 99].map(|q| times[(q * RUNS).div_ceil(100) - 1]);
    eprintln!(
        "synthetic hf25 n={RUNS} batch={BATCH} ns_per_check={p50}/{p95}/{p99} frame={} completed={} totals={} meter={}",
        size_of::<Frame>(),
        size_of::<Completed>(),
        size_of::<Totals>(),
        size_of::<super::s16::Meter>()
    );
}
