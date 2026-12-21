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

fn result(level: &Option<Level>) -> Option<(u8, u16)> {
    level.as_ref().map(|l| (l.frames, l.rms_floor))
}

#[test]
fn scratch_has_bounded_storage_drop_glue_and_early_release_on_invalid_input() {
    assert_eq!(size_of::<[u64; CAPACITY]>(), 696);
    assert!(size_of::<Accumulator>() <= 3 * size_of::<usize>());
    assert!(std::mem::needs_drop::<Accumulator>());
    assert!(size_of::<Phases>() <= 18);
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
            let expected = |n| (n >= 3).then_some((n, 0));
            assert_eq!(result(&phases.before), expected(first - 1));
            assert_eq!(result(&phases.during), expected(last - first + 1));
            assert_eq!(result(&phases.after), expected(9 - last));
        }
    }
    let short = observed(1_280, [0; 4]).finish(1, 1).unwrap();
    assert!(short.before.is_none() && short.during.is_none() && short.after.is_none());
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
    for (level, begin, end) in [
        (&phases.before, 0, 3),
        (&phases.during, 3, 10),
        (&phases.after, 10, 14),
    ] {
        let stats = Levels::measure(&encode(&pcm[begin * 1_280..end * 1_280])).unwrap();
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
    assert_eq!(result(&full.during), Some((87, 32_768)));
    let mut ones = [320; 12];
    ones[11] -= 1;
    let below = observed(3 * 1_280, ones).finish(1, 3).unwrap();
    assert_eq!(result(&below.during), Some((3, 0)));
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
        assert_eq!(result(&valid.during), Some((3, 0)));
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
