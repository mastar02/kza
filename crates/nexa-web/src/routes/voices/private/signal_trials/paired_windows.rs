//! PW1 counts for two neutral replays of the same whole frames. W20
//! describes the aligned phase only. Never combine the two denominators.
use super::{Reading, Windows};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair {
    aligned: Phase,
    shifted: Phase,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Phase {
    blocks: u16,
    both_quiet: u16,
    live_quiet_other_strong: u16,
    other_quiet_live_strong: u16,
    live_gap: u16,
    other_gap: u16,
}

impl Phase {
    fn valid(&self, blocks: u32) -> bool {
        // Widen untrusted u16s before adding. The three quiet combinations
        // are disjoint. Gaps in either direction need two blocks on each side.
        u32::from(self.blocks) == blocks
            && u32::from(self.both_quiet)
                + u32::from(self.live_quiet_other_strong)
                + u32::from(self.other_quiet_live_strong)
                <= blocks
            && self.live_gap <= self.live_quiet_other_strong
            && self.other_gap <= self.other_quiet_live_strong
            && u32::from(self.live_gap) + u32::from(self.other_gap) <= blocks.saturating_sub(4)
    }

    fn agrees(&self, live: &Windows, other: &Windows) -> bool {
        let both = u32::from(self.both_quiet);
        let n = live.blocks;
        let direction = |a: &Windows, b: &Windows, quiet_strong: u16, gap: u16| {
            let cross = u32::from(quiet_strong);
            let gap = u32::from(gap);
            // Lower bounds follow from inclusion-exclusion. Each supported
            // center needs five consecutive strong blocks opposite it, so
            // k distinct centers require at least k + 4 strong blocks.
            both + cross <= a.quiet
                && cross <= b.strong
                && cross + n >= a.quiet + b.strong
                && gap <= a.gap_blocks
                && (gap == 0 || b.strong >= gap + 4)
        };
        both + n >= live.quiet + other.quiet
            && direction(live, other, self.live_quiet_other_strong, self.live_gap)
            && direction(other, live, self.other_quiet_live_strong, self.other_gap)
    }
}

impl Pair {
    // Both readings have already passed replay, sample count, W20 and
    // status validation, including failures with an actual model response.
    pub(super) fn valid(&self, live: &Reading, other: &Reading) -> bool {
        fn windows(reading: &Reading) -> Option<&Windows> {
            reading.levels.as_ref()?.windows.as_ref()
        }
        let (Some(a), Some(b)) = (windows(live), windows(other)) else {
            return false;
        };
        a.blocks == b.blocks
            && self.aligned.valid(a.blocks)
            && self.shifted.valid(a.blocks.saturating_sub(1))
            && self.aligned.agrees(a, b)
    }
}

// Optional AC2 diagnostics for the same PW1 pair. A null contrast is an
// explicit abstention, including when two confident half votes disagree.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Timing {
    strong_at_zero: u8,
    confident_halves: u8,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    contrast: Option<Contrast>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Contrast {
    // Positive when the other channel follows the live one.
    ticks_10ms: i8,
    live_zero: u16,
    live_corrected: u16,
    other_zero: u16,
    other_corrected: u16,
}

impl Timing {
    // Both readings and PW1 have already passed their own validations.
    pub(super) fn valid(&self, live: &Reading, other: &Reading) -> bool {
        let (Some(a), Some(b), Some(pair)) = (&live.levels, &other.levels, &other.paired_windows)
        else {
            return false;
        };
        let frames = a.samples / 1280;
        if frames < 30 || a.near_full > 0 || b.near_full > 0 {
            return self.strong_at_zero == 0
                && self.confident_halves == 0
                && self.contrast.is_none();
        }
        if self.strong_at_zero > 2 || self.confident_halves > 2 {
            return false;
        }
        let Some(c) = &self.contrast else {
            return true;
        };
        if self.confident_halves != 2
            || !(-12..=12).contains(&c.ticks_10ms)
            || (c.ticks_10ms == 0
                && (self.strong_at_zero != 2
                    || c.live_zero != c.live_corrected
                    || c.other_zero != c.other_corrected))
        {
            return false;
        }

        // PW1 has 4f + (4f - 1) windows. Trimming twelve 10 ms ticks
        // per side removes 24 windows across the two disjoint directions.
        let support = 8 * frames - 25;
        let live = u32::from(pair.aligned.live_quiet_other_strong)
            + u32::from(pair.shifted.live_quiet_other_strong);
        let other = u32::from(pair.aligned.other_quiet_live_strong)
            + u32::from(pair.shifted.other_quiet_live_strong);
        let zero = u32::from(c.live_zero) + u32::from(c.other_zero);
        zero <= support
            && u32::from(c.live_corrected) + u32::from(c.other_corrected) <= support
            && u32::from(c.live_zero) <= live
            && u32::from(c.other_zero) <= other
            && live + other <= zero + 24
    }
}
