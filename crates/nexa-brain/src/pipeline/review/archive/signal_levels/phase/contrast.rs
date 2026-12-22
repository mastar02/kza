//! Two coarse RMS ratios over the same complete three-region observation.
//! Keep the two buckets only. Zero-floor categories reveal which regions
//! have RMS below one S16 unit, including sub-unit signals.

use std::num::NonZeroU8;

const LABELS: [&str; 8] = [
    "both_floor",
    "inner_floor",
    "outer_floor",
    "below",
    "under_two",
    "under_four",
    "under_eight",
    "eight_up",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::pipeline::review::archive) struct Contrast(NonZeroU8);

const _: () = {
    assert!(size_of::<Contrast>() == 1);
    assert!(size_of::<Option<Contrast>>() == 1);
};

fn bucket(inside: &super::Level<'_>, outside: &super::Level<'_>) -> u8 {
    match (
        *inside.power < inside.samples(),
        *outside.power < outside.samples(),
    ) {
        (true, true) => return 0,
        (true, false) => return 1,
        (false, true) => return 2,
        (false, false) => {}
    }
    // Compare squared ratios. The common sample count per frame cancels.
    let i = u128::from(*inside.power) * u128::from(outside.frames);
    let o = u128::from(*outside.power) * u128::from(inside.frames);
    if i < o {
        3
    } else if i < 4 * o {
        4
    } else if i < 16 * o {
        5
    } else if i < 64 * o {
        6
    } else {
        7
    }
}

impl Contrast {
    pub(in crate::pipeline::review::archive) fn from_phases(p: super::Phases) -> Option<Self> {
        let [Some(before), Some(during), Some(after)] = p.levels() else {
            return None;
        };
        let levels = [&before, &during, &after];
        let frames: u16 = levels.iter().map(|v| u16::from(v.frames)).sum();
        if usize::from(frames) > super::CAPACITY
            || levels.iter().any(|v| {
                v.frames < super::MIN_REGION
                    || *v.power > v.samples() * u64::from(i16::MIN.unsigned_abs()).pow(2)
            })
        {
            return None;
        }
        // Two three-bit codes, offset by one to keep two zero floors
        // distinct from an unavailable observation.
        let code = (bucket(&during, &before) << 3) | bucket(&during, &after);
        NonZeroU8::new(code + 1).map(Self)
    }

    pub(in crate::pipeline::review::archive) fn labels(self) -> [&'static str; 2] {
        let code = usize::from(self.0.get() - 1);
        [LABELS[code >> 3], LABELS[code & 7]]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Accumulator, CAPACITY, FRAME_SAMPLES, Phases, Zeroizing};
    use super::Contrast;

    fn phases(frames: [u8; 3], rms: [u16; 3]) -> Phases {
        let mut sums = Box::new(Zeroizing::new([0; CAPACITY]));
        for i in 0..3 {
            sums[i] = u64::from(frames[i]) * FRAME_SAMPLES as u64 * u64::from(rms[i]).pow(2);
        }
        Phases {
            frames: frames.map(Some),
            sums,
        }
    }

    fn labels(rms: [u16; 3]) -> Option<[&'static str; 2]> {
        Contrast::from_phases(phases([3; 3], rms)).map(Contrast::labels)
    }

    #[test]
    fn every_reachable_pair_keeps_before_then_after_including_zero_floors() {
        let zero = [(0, "both_floor"), (1, "inner_floor")];
        let positive = [
            (0, "outer_floor"),
            (32_768, "below"),
            (8, "under_two"),
            (4, "under_four"),
            (2, "under_eight"),
            (1, "eight_up"),
        ];
        for (inner, sides) in [(0, zero.as_slice()), (8, positive.as_slice())] {
            for &(before, left) in sides {
                for &(after, right) in sides {
                    assert_eq!(labels([before, inner, after]), Some([left, right]));
                }
            }
        }
    }

    #[test]
    fn ratio_edges_are_exact_through_full_scale() {
        for (ratio, below, at) in [
            (1, "below", "under_two"),
            (2, "under_two", "under_four"),
            (4, "under_four", "under_eight"),
            (8, "under_eight", "eight_up"),
        ] {
            let side = 4_095;
            let boundary = side * ratio;
            assert_eq!(labels([side, boundary - 1, side]), Some([below; 2]));
            assert_eq!(labels([side, boundary, side]), Some([at; 2]));
            assert_eq!(labels([side, boundary + 1, side]), Some([at; 2]));
        }
        assert_eq!(
            labels([32_768, 32_768, 4_096]),
            Some(["under_two", "eight_up"])
        );
        assert_eq!(
            labels([32_768, 32_767, 4_096]),
            Some(["below", "under_eight"])
        );
    }

    #[test]
    fn all_three_regions_are_required_and_bounded_independently() {
        for i in 0..3 {
            let mut p = phases([4; 3], [1; 3]);
            p.frames[i] = None;
            assert_eq!(Contrast::from_phases(p), None);
            for short in 0..3 {
                let mut frames = [5; 3];
                frames[i] = short;
                assert_eq!(Contrast::from_phases(phases(frames, [1; 3])), None);
            }
            let mut rms = [0; 3];
            rms[i] = 32_769;
            assert_eq!(labels(rms), None);
            let mut p = phases([3, 81, 3], [32_768; 3]);
            p.sums[i] += 1;
            assert_eq!(Contrast::from_phases(p), None);
            let mut p = phases([3; 3], [1; 3]);
            p.sums[i] = u64::MAX;
            assert_eq!(Contrast::from_phases(p), None);
        }
        assert!(Contrast::from_phases(phases([3, 81, 3], [0; 3])).is_some());
        for frames in [[3, 82, 3], [255, 7, 3], [255; 3]] {
            assert_eq!(Contrast::from_phases(phases(frames, [0; 3])), None);
        }
    }

    #[test]
    fn real_accumulator_uses_whole_frame_spans_and_ignores_partial_tail() {
        let measured = |first, last| {
            let Some(mut acc) = Accumulator::new(9 * 1_280 + 640) else {
                panic!("nine full frames and a half")
            };
            for rms in [256_u64, 1_024, 512] {
                for _ in 0..12 {
                    acc.observe(320 * rms * rms);
                }
            }
            for _ in 0..2 {
                acc.observe(320 * 32_768_u64.pow(2));
            }
            acc.finish(first, last)
        };
        let Some(phases) = measured(4, 6) else {
            panic!("within nine whole frames")
        };
        // Even one loud tail block would move the second bucket to below.
        let [_, _, Some(after)] = phases.levels() else {
            panic!("three full frames after the anchor")
        };
        assert_eq!(after.frames, 3);
        assert_eq!(*after.power, 3 * 1_280 * 512_u64.pow(2));
        assert_eq!((*after.power / after.samples()).isqrt(), 512);
        assert_eq!(
            Contrast::from_phases(phases).map(Contrast::labels),
            Some(["under_eight", "under_four"])
        );
        for (first, last) in [(3, 6), (4, 5), (4, 7)] {
            let Some(phases) = measured(first, last) else {
                panic!("valid span but one short region")
            };
            assert_eq!(Contrast::from_phases(phases), None);
        }
        assert!(measured(0, 0).is_none());
    }
}
