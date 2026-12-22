#![allow(clippy::unwrap_used)]

use super::super::{Levels, tests::encode};
use super::*;

fn observed(samples: u32, blocks: impl IntoIterator<Item = u64>) -> Accumulator {
    let mut acc = Accumulator::new(samples).unwrap();
    for power in blocks {
        acc.observe(power);
    }
    acc
}

fn result(level: &Option<Level<'_>>) -> Option<(u8, u16)> {
    level
        .as_ref()
        .map(|l| (l.frames, (*l.power / l.samples()).isqrt() as u16))
}

#[test]
fn scratch_has_bounded_storage_drop_glue_and_early_release_on_invalid_input() {
    assert_eq!(size_of::<[u64; CAPACITY]>(), 696);
    assert!(size_of::<Accumulator>() <= 3 * size_of::<usize>());
    assert!(std::mem::needs_drop::<Accumulator>());
    assert!(size_of::<Phases>() <= 18);
    assert!(std::mem::needs_drop::<Phases>());
    let mut acc = observed(1_280, [1, 2]);
    acc.observe(MAX_POWER + 1);
    assert!(acc.powers.is_none());
    acc.observe(0);
    acc.observe(0);
    assert!(acc.finish(1, 1).is_none());
}

#[test]
fn inclusive_endpoints_and_three_frame_minimum_are_independent() {
    for first in 1..=9 {
        for last in first..=9 {
            let phases = observed(9 * 1_280, [0; 36]).finish(first, last).unwrap();
            let [before, during, after] = phases.levels();
            let expected = |n| (n >= 3).then_some((n, 0));
            assert_eq!(result(&before), expected(first - 1));
            assert_eq!(result(&during), expected(last - first + 1));
            assert_eq!(result(&after), expected(9 - last));
        }
    }
    let single = observed(1_280, [0; 4]).finish(1, 1).unwrap();
    assert!(single.levels().iter().all(Option::is_none));
    let short = observed(6 * 1_280, [MAX_POWER; 24]).finish(3, 4).unwrap();
    assert!(short.levels().iter().all(Option::is_none));
    assert!(short.sums.iter().all(|x| *x == 0));
}

#[test]
fn noise_and_interior_gaps_match_clip_level_integer_oracle() {
    let mut state = 7_u32;
    let mut pcm: Vec<i16> = (0..14 * 1_280 + 959)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as i16
        })
        .collect();
    pcm[..3 * 1_280].fill(0);
    pcm[5 * 1_280..7 * 1_280].fill(0);
    pcm[14 * 1_280..].fill(i16::MIN);
    let blocks = pcm.as_chunks::<320>().0.iter().map(|block| {
        block
            .iter()
            .map(|&x| u64::from(x.unsigned_abs()).pow(2))
            .sum()
    });
    let phases = observed(pcm.len() as u32, blocks).finish(4, 10).unwrap();
    let [before, during, after] = phases.levels();
    for (level, begin, end) in [(&before, 0, 3), (&during, 3, 10), (&after, 10, 14)] {
        let region = &pcm[begin * 1_280..end * 1_280];
        let stats = Levels::measure(&encode(region)).unwrap();
        let exact: u64 = region
            .iter()
            .map(|&s| u64::from(s.unsigned_abs()).pow(2))
            .sum();
        assert_eq!(*level.as_ref().unwrap().power, exact);
        assert_eq!(
            result(level),
            Some(((end - begin) as u8, stats.rms_floor as u16))
        );
    }
}

#[test]
fn exact_full_scale_and_one_missing_unit_of_power_are_not_rounded_up() {
    let mut powers = [MAX_POWER; 350];
    powers[348..].fill(0);
    let full = observed(112_000, powers).finish(1, 87).unwrap();
    assert_eq!(result(&full.levels()[1]), Some((87, 32_768)));
    let mut ones = [320; 12];
    ones[11] -= 1;
    let below = observed(3 * 1_280, ones).finish(1, 3).unwrap();
    assert_eq!(result(&below.levels()[1]), Some((3, 0)));
}

#[test]
fn partial_frame_must_be_accounted_for_but_cannot_change_a_level() {
    for tail in 0..1_280 {
        let samples = 3 * 1_280 + tail;
        let blocks = [0; 12].into_iter().chain([MAX_POWER; 3]);
        let n = (samples / 320) as usize;
        let valid = observed(samples, blocks.clone().take(n))
            .finish(1, 3)
            .unwrap();
        assert_eq!(result(&valid.levels()[1]), Some((3, 0)));
        assert!(observed(samples, blocks.take(n - 1)).finish(1, 3).is_none());
    }
    let mut acc = observed(112_000, [0; 349]);
    acc.observe(u64::MAX);
    assert!(acc.finish(1, 87).is_none());
}

#[test]
fn bad_lengths_extra_blocks_and_missing_or_foreign_bounds_are_rejected() {
    for samples in [0, 1_279, 112_001, u32::MAX] {
        assert!(Accumulator::new(samples).is_none());
    }
    assert!(observed(1_599, [0; 5]).finish(1, 1).is_none());
    assert!(observed(112_000, [0; 351]).finish(1, 87).is_none());
    for (first, last) in [(0, 0), (1, 0), (0, 1), (7, 6), (1, 88), (255, 255)] {
        assert!(observed(112_000, [0; 350]).finish(first, last).is_none());
    }
}

// A block with three 2s and one 0 per four samples has mean square 3.
// For 3*k², replace one 2k by (2k - 1) and 4k - 1 ones in spare zeros.
// Toggling a single one or zero realizes either one-unit perturbation.
fn contrast_at(inner_mean_square: u64, delta: i64) -> [&'static str; 2] {
    let mut powers = [320 * 3; 15 * 4];
    powers[3 * 4..8 * 4].fill(320 * inner_mean_square);
    powers[3 * 4] = powers[3 * 4].checked_add_signed(delta).unwrap();
    let phases = observed(15 * 1_280, powers).finish(4, 8).unwrap();
    contrast::Contrast::from_phases(phases).unwrap().labels()
}

#[test]
fn fractional_outer_rms_does_not_promote_the_inner_level() {
    assert_eq!(
        [contrast_at(1, 0), contrast_at(4, 0)],
        [["below"; 2], ["under_two"; 2]]
    );
}

#[test]
fn unequal_spans_resolve_one_unit_of_power_around_every_ratio() {
    for (k, below, at) in [
        (1, "below", "under_two"),
        (2, "under_two", "under_four"),
        (4, "under_four", "under_eight"),
        (8, "under_eight", "eight_up"),
    ] {
        let mean = 3 * k * k;
        assert_eq!(contrast_at(mean, -1), [below; 2], "k={k}");
        assert_eq!(contrast_at(mean, 0), [at; 2], "k={k}");
        assert_eq!(contrast_at(mean, 1), [at; 2], "k={k}");
        // Shift each denominator independently at unequal lengths.
        for (leading, trailing, expected) in [(1, -1, [below, at]), (-1, 1, [at, below])] {
            let mut blocks = [320_u64 * 3; 15 * 4];
            blocks[3 * 4..8 * 4].fill(320 * mean);
            blocks[0] = blocks[0].checked_add_signed(leading).unwrap();
            blocks[8 * 4] = blocks[8 * 4].checked_add_signed(trailing).unwrap();
            let phases = observed(15 * 1_280, blocks).finish(4, 8).unwrap();
            let got = contrast::Contrast::from_phases(phases).unwrap();
            assert_eq!(got.labels(), expected);
        }
    }
}

#[test]
fn one_unit_of_power_separates_subunit_floor_from_measurable_rms() {
    let read = |deltas: [i64; 3]| {
        let mut blocks = [320_u64; 15 * 4];
        for (i, delta) in [0, 3 * 4, 8 * 4].into_iter().zip(deltas) {
            blocks[i] = blocks[i].checked_add_signed(delta).unwrap();
        }
        let phases = observed(15 * 1_280, blocks).finish(4, 8).unwrap();
        contrast::Contrast::from_phases(phases).unwrap().labels()
    };
    assert_eq!(read([-1, -1, 0]), ["both_floor", "inner_floor"]);
    assert_eq!(read([-1, 0, 0]), ["outer_floor", "under_two"]);
    assert_eq!(read([1, 0, -1]), ["below", "outer_floor"]);
    assert_eq!(read([0, 1, 0]), ["under_two", "under_two"]);
}

#[test]
fn full_scale_reuses_scratch_and_leaves_only_three_exact_sums_until_drop() {
    let mut blocks = [MAX_POWER; 350];
    blocks[336..348].fill(320 * 4_096_u64.pow(2));
    let acc = observed(112_000, blocks);
    let address = acc.powers.as_ref().unwrap().as_ptr();
    let phases = acc.finish(4, 84).unwrap();
    assert!(std::ptr::eq(address, phases.sums.as_ptr()));
    assert_eq!(phases.frames, [Some(3), Some(81), Some(3)]);
    assert_eq!(
        phases.sums[..3],
        [
            12 * MAX_POWER,
            324 * MAX_POWER,
            3 * 1_280 * 4_096_u64.pow(2)
        ]
    );
    assert!(phases.sums[3..].iter().all(|&s| s == 0));
    assert_eq!(
        contrast::Contrast::from_phases(phases).unwrap().labels(),
        ["under_two", "eight_up"]
    );
}
