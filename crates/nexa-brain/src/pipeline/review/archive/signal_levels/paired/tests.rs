//! Constructed S16 only. No fixtures, inference, playback or archive access.
#![allow(clippy::unwrap_used)]

use super::super::{Levels, tests::encode};
use super::{PairWindows, Phase};
use serde_json::{json, to_value};

fn s16(samples: &[i16]) -> Vec<u8> {
    samples.iter().copied().flat_map(i16::to_le_bytes).collect()
}

fn measure(a: &[i16], b: &[i16]) -> PairWindows {
    PairWindows::measure(&encode(a), &s16(b)).unwrap()
}

fn counts(p: Phase) -> [u16; 6] {
    [
        p.blocks,
        p.both_quiet,
        p.live_quiet_other_strong,
        p.other_quiet_live_strong,
        p.live_gap,
        p.other_gap,
    ]
}

fn energy(x: &[i16]) -> i64 {
    x.iter().map(|&s| i64::from(s).pow(2)).sum()
}

// Direct scan of each candidate, using the nearest non-quiet block in
// either direction and individual half-blocks of the opposite waveform.
// No shared classifier, thresholds, rolling mask or delayed run closure.
fn reference(a: &[i16], b: &[i16], offset: usize) -> [u16; 6] {
    const Q: i64 = 320 * 32 * 32;
    const S: i64 = 320 * 512 * 512;
    let a = &a[offset..];
    let b = &b[offset..];
    let blocks: Vec<_> = a
        .as_chunks::<320>()
        .0
        .iter()
        .zip(b.as_chunks::<320>().0)
        .map(|(x, y)| [energy(x), energy(y)])
        .collect();
    let mut out = [0; 6];
    out[0] = blocks.len() as u16;
    for (i, p) in blocks.iter().enumerate() {
        out[1] += u16::from(p[0] <= Q && p[1] <= Q);
        for side in [0, 1] {
            if p[side] > Q || p[1 - side] < S {
                continue;
            }
            out[2 + side] += 1;
            if i < 2 || i + 2 >= blocks.len() {
                continue;
            }
            let left = blocks[..i].iter().rev().find(|p| p[side] > Q);
            let right = blocks[i + 1..].iter().find(|p| p[side] > Q);
            let (Some(l), Some(r)) = (left, right) else {
                continue;
            };
            if l[side] < S
                || r[side] < S
                || ![l, r]
                    .into_iter()
                    .any(|p| p[0] >= S && p[1] >= S && p[0] <= 4 * p[1] && p[1] <= 4 * p[0])
            {
                continue;
            }
            let witness = &[b, a][side][(i - 2) * 320..(i + 3) * 320];
            if witness
                .as_chunks::<160>()
                .0
                .iter()
                .all(|x| energy(x) >= 160 * 512 * 512)
            {
                out[4 + side] += 1;
            }
        }
    }
    out
}

fn compare(a: &[i16], b: &[i16]) -> PairWindows {
    let ab = measure(a, b);
    let ba = measure(b, a);
    for (forward, reverse, offset) in [(ab.aligned, ba.aligned, 0), (ab.shifted, ba.shifted, 160)] {
        let [n, qq, qs, sq, ga, gb] = reference(a, b, offset);
        assert_eq!(counts(forward), [n, qq, qs, sq, ga, gb]);
        assert_eq!(counts(reverse), [n, qq, sq, qs, gb, ga]);
        assert!(qq + qs + sq <= n && ga <= qs && gb <= sq);
        assert!(ga + gb <= n.saturating_sub(4));
    }
    ab
}

fn crop(start: usize, quiet: i16) -> Vec<i16> {
    (0_usize..12 * 1280)
        .map(|i| {
            let frame = i / 1280;
            let x = if frame % 3 == 1 && (start..start + 2).contains(&(i / 320 % 4)) {
                quiet
            } else {
                1024
            };
            if (frame + i).is_multiple_of(2) { x } else { -x }
        })
        .collect()
}

#[test]
fn same_levels_and_frame_powers_can_hide_opposite_timing() {
    fn levels(samples: &[i16]) -> serde_json::Value {
        to_value(Levels::measure(&encode(samples)).unwrap()).unwrap()
    }
    for q in [0, 16] {
        let live = crop(0, q);
        let stats = levels(&live);
        for (start, expected) in [
            (0, [48, 8, 0, 0, 0, 0]),
            (1, [48, 4, 4, 4, 0, 0]),
            (2, [48, 0, 8, 8, 0, 0]),
        ] {
            let other = crop(start, q);
            assert_eq!(levels(&other), stats);
            for (a, b) in live
                .as_chunks::<1280>()
                .0
                .iter()
                .zip(other.as_chunks::<1280>().0)
            {
                assert_eq!(energy(a), energy(b));
                assert_ne!(energy(a), 0);
            }
            assert_eq!(counts(compare(&live, &other).aligned), expected);
        }
        assert_eq!(
            counts(compare(&live, &crop(4, q)).aligned),
            [48, 0, 8, 0, 8, 0]
        );
    }
}

#[test]
fn second_phase_separates_equal_block_energies_without_double_counting() {
    let constant = crop(4, 0);
    let insert = |halves: [i16; 4]| {
        let mut samples = constant.clone();
        for (i, x) in samples[1280..1920].iter_mut().enumerate() {
            *x = x.signum() * halves[i / 160];
        }
        samples
    };
    let dip = insert([1024, 24, 24, 1024]);
    let flat = insert([744, 704, 704, 744]);
    assert_eq!(
        to_value(Levels::measure(&encode(&dip))).unwrap(),
        to_value(Levels::measure(&encode(&flat))).unwrap()
    );
    for (a, b) in dip
        .as_chunks::<320>()
        .0
        .iter()
        .zip(flat.as_chunks::<320>().0)
    {
        assert_eq!(energy(a), energy(b));
    }
    let d = compare(&dip, &constant);
    let f = compare(&flat, &constant);
    assert_eq!(counts(d.aligned), [48, 0, 0, 0, 0, 0]);
    assert_eq!(counts(f.aligned), counts(d.aligned));
    assert_eq!(counts(d.shifted), [47, 0, 1, 0, 1, 0]);
    assert_eq!(counts(f.shifted), [47, 0, 0, 0, 0, 0]);
}

#[test]
fn a_zero_count_does_not_prove_continuity_below_thirty_milliseconds() {
    let other = vec![1024_i16; 3 * 1280];
    for (duration_ms, expected) in [(19, 0), (20, 2), (25, 162), (30, 320), (40, 320)] {
        let mut live = other.clone();
        let mut detected = 0;
        for offset in 0..320 {
            let start = 1280 + offset;
            let dip = start..start + duration_ms * 16;
            live[dip.clone()].fill(16);
            let pair = measure(&live, &other);
            // Count positions once, even when both phases see the event.
            detected += usize::from(pair.aligned.live_gap > 0 || pair.shifted.live_gap > 0);
            assert_eq!((pair.aligned.other_gap, pair.shifted.other_gap), (0, 0));
            live[dip].fill(1024);
        }
        assert_eq!(detected, expected, "duration_ms={duration_ms}");
    }
}

#[test]
fn a_fixed_gain_on_a_dynamic_signal_is_insufficient() {
    let low: Vec<i16> = crop(0, 32).iter().map(|&x| x / 2).collect();
    let high: Vec<i16> = low.iter().map(|&x| x * 32).collect();
    assert_eq!(counts(compare(&low, &high).aligned), [48, 0, 8, 0, 0, 0]);
}

#[test]
fn delayed_dips_including_fractional_blocks_do_not_look_unilateral() {
    let mut a = vec![1024; 3 * 1280];
    a[1600..1920].fill(16);
    let mut b = vec![1024; a.len()];
    assert_eq!(measure(&a, &b).aligned.live_gap, 1);
    let mut misleading = 0;
    for start in 960..=2240 {
        b[start..start + 320].fill(16);
        // If each complete window alone had to be strong, a delayed copy
        // could pass the witness test when its dip straddles a boundary.
        if b[960..2560]
            .as_chunks::<320>()
            .0
            .iter()
            .all(|x| energy(x) >= 320 * 512 * 512)
        {
            misleading += 1;
        }
        let measured = measure(&a, &b);
        for p in [measured.aligned, measured.shifted] {
            assert_eq!((p.live_gap, p.other_gap), (0, 0), "start={start}");
        }
        b[start..start + 320].fill(1024);
    }
    assert_eq!(misleading, 644);
}

#[test]
fn exact_integer_power_limits_and_either_comparable_border() {
    let mut a = vec![512; 2560];
    let mut b = vec![1024; 2560];
    a[960..1280].fill(32);
    fn supported(a: &[i16], b: &[i16]) -> u16 {
        compare(a, b).aligned.live_gap
    }
    assert_eq!(supported(&a, &b), 1);
    // One energy unit above the quiet limit.
    a[960..964].copy_from_slice(&[0, 0, 64, 1]);
    assert_eq!(supported(&a, &b), 0);
    a[960..964].fill(32);
    // Increment the 4:1 energy ratio by one unit on either or both sides.
    for left in [false, true] {
        for right in [false, true] {
            for (start, over) in [(640, left), (1280, right)] {
                b[start..start + 4].copy_from_slice(&[0, 0, 2048, i16::from(over)]);
            }
            assert_eq!(supported(&a, &b), u16::from(!left || !right));
        }
    }
    b.fill(512);
    assert_eq!(supported(&a, &b), 1);
    for start in (320..1920).step_by(160) {
        // One unit short in any supporting half, even if its neighbor is loud.
        b[start..start + 4].copy_from_slice(&[1023, 43, 14, 1]);
        let adjacent = ((start / 160) ^ 1) * 160;
        b[adjacent..adjacent + 160].fill(1024);
        assert_eq!(supported(&a, &b), 0);
        b.fill(512);
    }
}

fn noise(n: usize, mut seed: u32) -> Vec<i16> {
    let values = [
        i16::MIN,
        -1024,
        -512,
        -511,
        -33,
        -32,
        0,
        16,
        32,
        33,
        511,
        512,
        513,
        1024,
        8192,
        i16::MAX,
    ];
    let mut base = 0;
    (0..n)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if i.is_multiple_of(320) {
                base = values[(seed >> 28) as usize];
            }
            if seed.is_multiple_of(97) {
                base.saturating_add(((seed >> 16) % 9) as i16 - 4)
            } else {
                base
            }
        })
        .collect()
}

#[test]
fn independent_oracle_agrees_for_noise_runs_edges_and_full_scale() {
    for frames in [1, 2, 3, 4, 5, 11, 25, 59, 86, 87] {
        let n = frames * 1280;
        let a = noise(n, 1);
        let b = noise(n, 73);
        compare(&a, &b);
        compare(&a, &vec![512; n]);
    }
    for blocks in [
        [0, 0, 0, 512, 0, 0, 0, 0],
        [512, 0, 0, 0, 0, 0, 0, 512],
        [512, 32, 32, 33, 32, 32, 512, 0],
        [512, 512, 0, 512, 0, 512, 0, 512],
        [33, 32, 512, 0, 511, 32, 512, 32],
        [512, 0, 0, 0, 0, 512, 0, 0],
    ] {
        let a: Vec<_> = blocks.into_iter().flat_map(|x| [x; 320]).collect();
        compare(&a, &[512; 2560]);
    }
    let quiet = vec![0; 87 * 1280];
    let loud = vec![i16::MIN; quiet.len()];
    assert_eq!(
        counts(compare(&quiet, &loud).aligned),
        [348, 0, 348, 0, 0, 0]
    );
    let pause = compare(&quiet, &quiet);
    assert_eq!(counts(pause.aligned), [348, 348, 0, 0, 0, 0]);
    assert_eq!(counts(pause.shifted), [347, 347, 0, 0, 0, 0]);
}

#[test]
fn only_canonical_exactly_paired_whole_frames_are_accepted() {
    let live = encode(&[0; 1280]);
    let other = s16(&[0; 1280]);
    for (l, r) in [
        (0, 0),
        (4, 2),
        (1280, 640),
        (5116, 2558),
        (5119, 2560),
        (5120, 2559),
        (5120, 2558),
    ] {
        assert!(PairWindows::measure(&live[..l], &other[..r]).is_none());
    }
    for samples in [112000, 88 * 1280] {
        assert!(PairWindows::measure(&vec![0; samples * 4], &vec![0; samples * 2]).is_none());
    }
    for bad in [-0.0_f32, 1.0, -1.01, 0.5 / 32768.0, f32::NAN, f32::INFINITY] {
        for index in [0, 159, 160, 1279] {
            let mut corrupt = live.clone();
            corrupt[index * 4..index * 4 + 4].copy_from_slice(&bad.to_le_bytes());
            assert!(PairWindows::measure(&corrupt, &other).is_none());
        }
    }
}

#[test]
fn serialization_is_only_two_small_aggregates() {
    assert_eq!(size_of::<PairWindows>(), 24);
    assert_eq!(size_of::<Option<PairWindows>>(), 26);
    let pair = measure(&[0; 1280], &[i16::MAX; 1280]);
    let expected = |n| {
        json!({
            "blocks": n, "both_quiet": 0, "live_quiet_other_strong": n,
            "other_quiet_live_strong": 0, "live_gap": 0, "other_gap": 0
        })
    };
    assert_eq!(
        to_value(pair).unwrap(),
        json!({"aligned":expected(4),"shifted":expected(3)})
    );
}

#[test]
#[ignore = "synthetic release benchmark, no model or encrypted archive"]
fn paired_window_cost() {
    use std::{hint::black_box, time::Instant};
    const N: usize = 87 * 1280;
    for (name, a, b) in [
        ("silence", vec![0; N], vec![0; N]),
        ("rails", vec![i16::MIN; N], vec![i16::MAX; N]),
        ("noise", noise(N, 1), noise(N, 73)),
        (
            "gaps",
            [vec![0; 320], vec![512; 320]].concat().repeat(N / 640),
            vec![512; N],
        ),
    ] {
        let live = encode(&a);
        let other = s16(&b);
        let sample = || PairWindows::measure(black_box(&live), black_box(&other)).unwrap();
        for _ in 0..10 {
            black_box(sample());
        }
        let mut times = [0_u128; 201];
        for t in &mut times {
            let start = Instant::now();
            let result = black_box(sample());
            *t = start.elapsed().as_nanos();
            assert_eq!(result.aligned.blocks, 348);
        }
        times.sort_unstable();
        eprintln!(
            "{name} samples={N} n=201 p50_ns={} p95_ns={} p99_ns={} max_ns={} bytes={} optional_bytes={}",
            times[100],
            times[190],
            times[198],
            times[200],
            size_of::<PairWindows>(),
            size_of::<Option<PairWindows>>()
        );
    }
}
