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
