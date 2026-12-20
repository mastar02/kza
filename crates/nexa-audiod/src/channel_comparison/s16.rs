//! HF12. Independent of the float watchdog, on the very same verified
//! stereo fragments. Only coarse counts for a complete pair cross the ring.

use super::{FRAME_SAMPLES, Floor, Frame, HalfEnergy};
use std::fmt;
use zeroize::Zeroizing;

const BLOCK: usize = 320;
const N: u64 = BLOCK as u64;
const FULL: u64 = N * N * 32_768 * 32_768;
const _: () = {
    assert!(FRAME_SAMPLES == 4 * BLOCK);
    assert!(N * 32_768 <= i32::MAX as u64);
    assert!(FULL <= u64::MAX / (250 * 250));
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum S16Floor {
    #[default]
    Zero, // all samples exactly zero
    Unit, // all magnitudes <= 1, with at least one unit
    Above,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Channel {
    pub(crate) floor: S16Floor,
    // Counts out of four 20 ms blocks, not a time series.
    pub(crate) varying: u8,
    pub(crate) raised: u8,
    pub(crate) strong: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct S16Pair {
    pub(crate) live: Channel,
    pub(crate) peer: Channel,
    pub(crate) mismatch: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Reading([Channel; 2]);

impl fmt::Debug for Reading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Reading")
    }
}

impl Frame {
    /// Use only inside the existing permitted coverage window. The caller
    /// supplies this frame's HF4 classification, not a new level estimate.
    pub(crate) fn s16(self, level: Floor) -> Option<S16Pair> {
        let raw = self.raw?.0;
        let i = usize::from(self.live);
        let live = *raw.get(i)?;
        Some(S16Pair {
            live,
            peer: raw[1 - i],
            mismatch: (live.floor == S16Floor::Above) != (level == Floor::Above),
        })
    }
}

// The running sums are local to the writer. Drop on every interruption,
// including a rejected mono sample, a skipped read or an anchor change.
#[derive(Default)]
pub(super) struct Meter {
    samples: usize,
    sum: Zeroizing<[i32; 2]>,
    previous: [u64; 2],
    half: [u64; 2],
    magnitude: [u16; 2],
    channels: [Channel; 2],
}

impl fmt::Debug for Meter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Meter")
    }
}

impl Meter {
    pub(super) fn remaining(&self) -> usize {
        BLOCK - self.samples % BLOCK
    }

    pub(super) fn sample(&mut self, i: usize, x: i16, magnitude: u16) {
        self.sum[i] += i32::from(x);
        self.magnitude[i] = self.magnitude[i].max(magnitude.min(2));
    }

    pub(super) fn advance(&mut self, count: usize, energy: [u64; 2]) {
        debug_assert!((1..=self.remaining()).contains(&count));
        self.samples += count;
        if !self.samples.is_multiple_of(BLOCK) {
            return;
        }
        // Frame::add always stops at every 320-sample boundary, even
        // when the USB fragment crosses the midpoint. Reuse the raw sums.
        if self.samples == FRAME_SAMPLES / 2 {
            self.half = energy;
        }
        for (i, channel) in self.channels.iter_mut().enumerate() {
            // N² times the variance. Cauchy bounds the subtrahend by
            // the first term, even for constant i16::MIN. No division,
            // floating-point rounding or averaging across block boundaries.
            let sum = u64::from(self.sum[i].unsigned_abs());
            let ac = N * (energy[i] - self.previous[i]) - sum * sum;
            channel.varying += u8::from(ac != 0);
            channel.raised += u8::from(ac * 250 * 250 >= FULL);
            channel.strong += u8::from(ac * 250 * 250 >= 9 * FULL);
        }
        self.sum.fill(0);
        self.previous = energy;
    }

    pub(super) fn finish(mut self) -> Option<(Reading, HalfEnergy)> {
        if self.samples != FRAME_SAMPLES {
            return None;
        }
        for (channel, magnitude) in self.channels.iter_mut().zip(self.magnitude) {
            channel.floor = match magnitude {
                0 => S16Floor::Zero,
                1 => S16Floor::Unit,
                _ => S16Floor::Above,
            };
        }
        Some((Reading(self.channels), HalfEnergy(self.half)))
    }
}

#[cfg(test)]
mod tests;
