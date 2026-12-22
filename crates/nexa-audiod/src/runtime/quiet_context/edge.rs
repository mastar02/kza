//! LP199. Look for the onset inside the two frames immediately before
//! the ordinary boundary. A late VAD run must be connected to this rise.
//! Only inspect existing PCM at a primary claim. Never keep a second copy.

use super::*;
use crate::dsp::NOISE_FLOOR_MIN;

const FROM: usize = START - 2;
const WINDOW: usize = FRAME_SAMPLES / 4; // 20 ms
const THROUGH: usize = START + 8; // W−7
const _: () = assert!(WINDOW == 320 && FRAME_SAMPLES == WINDOW * 4 && FROM == 7 && THROUGH == 17);

impl History {
    // A quiet-to-voiced transition can be inside the first VAD vote itself.
    // This is ordinary context only. There is no evidence of speech before
    // START. Never widen past a prior vote or use the longer rise budget.
    pub(super) fn soft_onset(&self, first: usize, frames: &VecDeque<PrerollFrame>) -> bool {
        if !(START..START + 4).contains(&first)
            || !(self.rms[first] > 0.004 && self.rms[first] < 0.006)
            || !self.levels[..first].iter().all(|&v| v == Level::Quiet)
            || self.levels[first + 1..first + 4] != [Level::Strong; 3]
            || !frames.range(first..first + 4).all(|f| f.1)
        {
            return false;
        }
        let floor = self.rms[..first]
            .iter()
            .copied()
            .fold(NOISE_FLOOR_MIN, f32::max);
        let sustained = (3.0 * floor).max(0.006);
        if !self.rms[first + 1..first + 4]
            .iter()
            .all(|&v| v >= sustained)
        {
            return false;
        }
        // A single change in the 80 ms mean can hide a gap or a detached
        // impulse. Require one crossing, followed by contiguous 20 ms windows.
        let threshold = 1.5 * floor;
        let mut crossed = false;
        let mut audible = false;
        let mut dip = false;
        for (i, window) in frames
            .range(first..first + 4)
            .flat_map(|(pcm, _, _)| pcm.as_chunks::<WINDOW>().0)
            .enumerate()
        {
            let level = frame_rms(window);
            if !level.is_finite()
                || level <= 0.0
                // A high ambient floor can put the relative threshold
                // above the absolute ceiling for the preceding quiet run.
                || (i == 0 && (level > 0.004 || level >= threshold))
                || (i == 3 && level < sustained)
                || (crossed && level < threshold)
            {
                return false;
            }
            // A very quiet floor can leave a relative bridge below
            // the absolute quiet ceiling. Once the rise clears that
            // ceiling, allow a single 20 ms dip only in the confirmations.
            if audible && level <= 0.004 {
                if i <= 3 || dip {
                    return false;
                }
                dip = true;
            }
            audible |= level > 0.004;
            crossed |= level >= threshold;
        }
        crossed
    }

    pub(super) fn edge_rise(&self, first: usize, frames: &VecDeque<PrerollFrame>) -> bool {
        if !(FROM..=THROUGH - 2).contains(&first)
            || !self.levels[..FROM]
                .iter()
                .all(|&level| level == Level::Quiet)
        {
            return false;
        }
        let floor = self.rms[..FROM]
            .iter()
            .copied()
            .fold(NOISE_FLOOR_MIN, f32::max);
        self.rms[START..START + 3]
            .iter()
            .all(|&rms| rms >= (3. * floor).max(0.006))
            && self.connected_votes(first, frames, floor)
            && crossing(frames, 1.5 * floor, self.levels[FROM] == Level::Quiet)
    }

    fn connected_votes(&self, first: usize, frames: &VecDeque<PrerollFrame>, floor: f32) -> bool {
        let mut votes = 0;
        for i in START..=THROUGH {
            if !self.rms[i].is_finite() || self.rms[i] < 1.5 * floor {
                return false;
            }
            if frames[i].1 && matches!(self.levels[i], Level::Strong | Level::SoftVote) {
                votes += 1;
                if votes >= 3 && self.levels[i - 2..=i].contains(&Level::Strong) {
                    // Do not look for another run after a failed bridge.
                    return frames.range(first..i - 2).filter(|f| !f.1).count() <= 1
                        && continuous(frames, i - 2, floor);
                }
            } else {
                votes = 0;
            }
        }
        false
    }
}

// A loud neighbour can conceal a long gap in an 80 ms average. Before
// confirmation require every window to clear the bridge. Within the
// three VAD votes allow one 20 ms dip, never below the previous floor.
fn continuous(frames: &VecDeque<PrerollFrame>, triple: usize, floor: f32) -> bool {
    let mut dip = false;
    for (i, (pcm, _, _)) in frames.range(START..triple + 3).enumerate() {
        for part in pcm.as_chunks::<WINDOW>().0 {
            let rms = frame_rms(part);
            if !rms.is_finite() || rms < floor {
                return false;
            }
            if rms < 1.5 * floor {
                if dip || START + i < triple {
                    return false;
                }
                dip = true;
            }
        }
    }
    true
}

fn crossing(frames: &VecDeque<PrerollFrame>, bridge: f32, quiet: bool) -> bool {
    let mut rms = [0.0; 8];
    for (dest, part) in rms.iter_mut().zip(
        frames
            .range(FROM..START)
            .flat_map(|(pcm, _, _)| pcm.as_chunks::<WINDOW>().0),
    ) {
        *dest = frame_rms(part);
    }
    if !rms.iter().all(|v| v.is_finite() && *v > 0.) {
        return false;
    }
    let Some(at) = rms.iter().position(|&v| v >= bridge) else {
        return false;
    };
    // W−16 must rise even if the first crossing occurred in W−17. In
    // that case also require a vote before the ordinary crop boundary.
    let onset = if at < 4 {
        (frames[FROM].1 || frames[FROM + 1].1) && rms[3] >= 1.5 * rms[0]
    } else {
        quiet
    };
    onset
        && rms[at..].iter().all(|&v| v >= bridge)
        && rms[7] >= 1.5 * rms[0]
        && rms[7] >= 1.5 * rms[4]
}
