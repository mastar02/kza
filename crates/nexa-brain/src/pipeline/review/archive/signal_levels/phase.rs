//! Attempt-local power sums for the 80 ms frames covered by silero80-v1.
//! The caller supplies validated neutral bounds for this same capture.
//! An interior span includes any gaps between its first and last detection.

use super::{BLOCK_SAMPLES, MAX_SAMPLES};
use zeroize::{Zeroize, Zeroizing};

pub(in crate::pipeline::review::archive) mod contrast;

const BLOCKS_PER_FRAME: usize = 4;
const FRAME_SAMPLES: usize = BLOCKS_PER_FRAME * BLOCK_SAMPLES;
const CAPACITY: usize = MAX_SAMPLES / FRAME_SAMPLES;
const MIN_REGION: u8 = 3;
const _: () = assert!(CAPACITY >= 3 * MIN_REGION as usize && CAPACITY <= u8::MAX as usize);
const MAX_POWER: u64 = BLOCK_SAMPLES as u64 * 32_768 * 32_768;

struct Level<'a> {
    frames: u8,
    power: &'a u64,
}

impl Level<'_> {
    fn samples(&self) -> u64 {
        u64::from(self.frames) * FRAME_SAMPLES as u64
    }
}

// Reuse the attempt's only allocation. Just the first three cells hold
// sums, borrowed until reduction to a one-byte contrast or early return.
pub(in crate::pipeline::review::archive) struct Phases {
    frames: [Option<u8>; 3],
    sums: Box<Zeroizing<[u64; CAPACITY]>>,
}

impl Phases {
    fn levels(&self) -> [Option<Level<'_>>; 3] {
        std::array::from_fn(|i| {
            Some(Level {
                frames: self.frames[i]?,
                power: &self.sums[i],
            })
        })
    }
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
        let mut powers = self.powers?;
        let frames = &powers[..self.expected / BLOCKS_PER_FRAME];
        let (first, last) = (usize::from(first), usize::from(last));
        if self.seen != self.expected || first == 0 || first > last || last > frames.len() {
            return None;
        }
        let regions = [
            &frames[..first - 1],
            &frames[first - 1..last],
            &frames[last..],
        ];
        let mut sums = Zeroizing::new([0_u64; 3]);
        let mut lengths = [None; 3];
        for (i, region) in regions.into_iter().enumerate() {
            if region.len() >= usize::from(MIN_REGION) {
                // At most 87 * 1280 * 32768², with no division or rounding.
                sums[i] = region.iter().sum();
                lengths[i] = Some(region.len() as u8);
            }
        }
        powers[..].zeroize();
        powers[..3].copy_from_slice(&*sums);
        Some(Phases {
            frames: lengths,
            sums: powers,
        })
    }
}

#[cfg(test)]
mod tests;
