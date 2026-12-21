//! LP198. Look for the onset inside the two frames immediately before
//! the ordinary boundary. A late VAD run must be connected to this rise.
//! Only inspect existing PCM at a primary claim. Never keep a second copy.

use super::*;
use crate::dsp::NOISE_FLOOR_MIN;

const FROM: usize = START - 2;
const WINDOW: usize = FRAME_SAMPLES / 4; // 20 ms
const THROUGH: usize = START + 8; // W−7
const _: () = assert!(WINDOW == 320 && FROM == 7 && THROUGH == 17);

impl History {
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
        let bridge = 1.5 * floor;
        if !self.rms[START..START + 3]
            .iter()
            .all(|&rms| rms >= (3. * floor).max(0.006))
            || !self.connected_votes(frames, bridge)
            || !crossing(frames, bridge, self.levels[FROM] == Level::Quiet)
        {
            return false;
        }
        // A full silent subframe inside the following energy burst can
        // otherwise be hidden by an arbitrarily loud neighbouring one.
        frames.range(START..START + 3).all(|(pcm, _, _)| {
            pcm.chunks_exact(WINDOW).all(|part| {
                let rms = frame_rms(part);
                rms.is_finite() && rms > 0.
            })
        })
    }

    fn connected_votes(&self, frames: &VecDeque<PrerollFrame>, bridge: f32) -> bool {
        let mut votes = 0;
        for i in START..=THROUGH {
            if self.rms[i] < bridge {
                return false;
            }
            if frames[i].1 && matches!(self.levels[i], Level::Strong | Level::SoftVote) {
                votes += 1;
                if votes >= 3 && self.levels[i - 2..=i].contains(&Level::Strong) {
                    return true;
                }
            } else {
                votes = 0;
            }
        }
        false
    }
}

fn crossing(frames: &VecDeque<PrerollFrame>, bridge: f32, quiet: bool) -> bool {
    let mut rms = [0.0; 8];
    for (dest, part) in rms.iter_mut().zip(
        frames
            .range(FROM..START)
            .flat_map(|(pcm, _, _)| pcm.chunks_exact(WINDOW)),
    ) {
        *dest = frame_rms(part);
    }
    if !rms.iter().all(|v| v.is_finite() && *v > 0.) {
        return false;
    }
    let Some(at) = rms.iter().position(|&v| v >= bridge) else {
        return false;
    };
    // Reject detached pulses and flat frame-boundary steps. A rise that
    // starts in W−16 must not skip a vote or a weak frame at W−17.
    let start = at / 4 * 4;
    (start == 0 || quiet)
        && rms[at..].iter().all(|&v| v >= bridge)
        && rms[7] >= 1.5 * rms[0]
        && rms[start + 3] >= 1.5 * rms[start]
}
