//! Attempt-local power sums for the 80 ms frames covered by silero80-v1.
//! The caller supplies validated neutral bounds for this same capture.
//! An interior span includes any gaps between its first and last detection.

use super::{BLOCK_SAMPLES, MAX_SAMPLES};
use zeroize::Zeroizing;

pub(in crate::pipeline::review::archive) mod contrast;

const BLOCKS_PER_FRAME: usize = 4;
const FRAME_SAMPLES: usize = BLOCKS_PER_FRAME * BLOCK_SAMPLES;
const CAPACITY: usize = MAX_SAMPLES / FRAME_SAMPLES;
const MIN_REGION: u8 = 3;
const MAX_POWER: u64 = BLOCK_SAMPLES as u64 * 32_768 * 32_768;

pub(in crate::pipeline::review::archive) struct Level {
    pub(in crate::pipeline::review::archive) frames: u8,
    pub(in crate::pipeline::review::archive) rms_floor: u16,
}

pub(in crate::pipeline::review::archive) struct Phases {
    pub(in crate::pipeline::review::archive) before: Option<Level>,
    pub(in crate::pipeline::review::archive) during: Option<Level>,
    pub(in crate::pipeline::review::archive) after: Option<Level>,
}

// Keep the series at one address across moves of the worker future. A bad
// block drops the buffer immediately, even if the caller continues feeding it.
pub(in crate::pipeline::review::archive) struct Accumulator {
    powers: Option<Box<Zeroizing<[u64; CAPACITY]>>>,
    expected: usize,
    seen: usize,
}

impl Accumulator {
    pub(in crate::pipeline::review::archive) fn new(samples: u32) -> Option<Self> {
        let samples = samples as usize;
        if !(FRAME_SAMPLES..=MAX_SAMPLES).contains(&samples) {
            return None;
        }
        Some(Self {
            powers: Some(Box::new(Zeroizing::new([0; CAPACITY]))),
            expected: samples / BLOCK_SAMPLES,
            seen: 0,
        })
    }

    /// Feed each complete 20 ms sum of squared S16 samples, in capture order.
    pub(in crate::pipeline::review::archive) fn observe(&mut self, power: u64) {
        if self.seen >= self.expected || power > MAX_POWER {
            self.powers = None;
            return;
        }
        if let Some(powers) = self.powers.as_mut() {
            let frame = self.seen / BLOCKS_PER_FRAME;
            // Even a discarded partial frame must have all its complete blocks.
            if frame < self.expected / BLOCKS_PER_FRAME {
                powers[frame] += power;
            }
            self.seen += 1;
        }
    }

    /// Inclusive one-based bounds. A missing detection has no anchor.
    pub(in crate::pipeline::review::archive) fn finish(
        self,
        first: u8,
        last: u8,
    ) -> Option<Phases> {
        let frames = &self.powers.as_ref()?[..self.expected / BLOCKS_PER_FRAME];
        let (first, last) = (usize::from(first), usize::from(last));
        if self.seen != self.expected || first == 0 || first > last || last > frames.len() {
            return None;
        }
        Some(Phases {
            before: level(&frames[..first - 1]),
            during: level(&frames[first - 1..last]),
            after: level(&frames[last..]),
        })
    }
}

fn level(frames: &[u64]) -> Option<Level> {
    if frames.len() < usize::from(MIN_REGION) {
        return None;
    }
    // At most 87 * 1280 * 32768², with a single division over the entire phase.
    let mean = frames.iter().sum::<u64>() / (frames.len() * FRAME_SAMPLES) as u64;
    Some(Level {
        frames: frames.len() as u8,
        rms_floor: mean.isqrt() as u16,
    })
}

#[cfg(test)]
mod tests;
