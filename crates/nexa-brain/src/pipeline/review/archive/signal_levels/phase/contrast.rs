//! Two coarse RMS ratios over the same complete three-region observation.
//! Keep the two buckets only. Zero-floor categories reveal which regions
//! have an integer RMS below one S16 unit, including sub-unit signals.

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

fn bucket(inside: u16, outside: u16) -> u8 {
    match (u32::from(inside), u32::from(outside)) {
        (0, 0) => 0,
        (0, _) => 1,
        (_, 0) => 2,
        (i, o) if i < o => 3,
        (i, o) if i < 2 * o => 4,
        (i, o) if i < 4 * o => 5,
        (i, o) if i < 8 * o => 6,
        _ => 7,
    }
}

impl Contrast {
    pub(in crate::pipeline::review::archive) fn from_phases(p: super::Phases) -> Option<Self> {
        let levels = [p.before?, p.during?, p.after?];
        let frames: u16 = levels.iter().map(|v| u16::from(v.frames)).sum();
        if usize::from(frames) > super::CAPACITY
            || levels
                .iter()
                .any(|v| v.frames < super::MIN_REGION || v.rms_floor > i16::MIN.unsigned_abs())
        {
            return None;
        }
        let [before, during, after] = levels.map(|v| v.rms_floor);
        // Two three-bit codes, offset by one to keep two zero floors
        // distinct from an unavailable observation.
        let code = (bucket(during, before) << 3) | bucket(during, after);
        NonZeroU8::new(code + 1).map(Self)
    }

    pub(in crate::pipeline::review::archive) fn labels(self) -> [&'static str; 2] {
        let code = usize::from(self.0.get() - 1);
        [LABELS[code >> 3], LABELS[code & 7]]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Accumulator, Level, Phases};
    use super::Contrast;

    fn phases(frames: [u8; 3], rms: [u16; 3]) -> Phases {
        let level = |i: usize| {
            Some(Level {
                frames: frames[i],
                rms_floor: rms[i],
            })
        };
        Phases {
            before: level(0),
            during: level(1),
            after: level(2),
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
            *[&mut p.before, &mut p.during, &mut p.after][i] = None;
            assert_eq!(Contrast::from_phases(p), None);
            for short in 0..3 {
                let mut frames = [5; 3];
                frames[i] = short;
                assert_eq!(Contrast::from_phases(phases(frames, [1; 3])), None);
            }
            let mut rms = [0; 3];
            rms[i] = 32_769;
            assert_eq!(labels(rms), None);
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
        assert_eq!(phases.after.as_ref().map(|v| v.rms_floor), Some(512));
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
