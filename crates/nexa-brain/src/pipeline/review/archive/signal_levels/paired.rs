//! Simultaneous neutral-channel counts. The caller authenticates and binds
//! both sources to the same authorized crop. Only aggregates leave the scan.

use super::{BLOCK_SAMPLES, FRAME_BYTES, MAX_SAMPLES, QUIET_POWER, STRONG_POWER};
use serde::Serialize;

const HALF: usize = BLOCK_SAMPLES / 2;
const HALF_STRONG: u64 = STRONG_POWER / 2;
const FIVE_BLOCKS: u8 = 0b1_1111;

#[derive(Clone, Copy, Serialize)]
pub(in crate::pipeline::review::archive) struct PairWindows {
    aligned: Phase,
    shifted: Phase,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Phase {
    blocks: u16,
    both_quiet: u16,
    live_quiet_other_strong: u16,
    other_quiet_live_strong: u16,
    live_gap: u16,
    other_gap: u16,
}

impl PairWindows {
    pub(in crate::pipeline::review::archive) fn measure(
        live_f32le: &[u8],
        other_s16le: &[u8],
    ) -> Option<Self> {
        if live_f32le.is_empty()
            || live_f32le.len() > MAX_SAMPLES * 4
            || !live_f32le.len().is_multiple_of(FRAME_BYTES)
            || other_s16le.len() != live_f32le.len() / 2
        {
            return None;
        }
        // Each 80 ms frame contains eight complete half blocks. Decode once
        // and pair consecutive halves alternately into each 20 ms phase.
        let mut aligned = Scan::default();
        let mut shifted = Scan::default();
        let mut previous = None;
        let live = live_f32le.as_chunks::<{ HALF * 4 }>().0;
        let other = other_s16le.as_chunks::<{ HALF * 2 }>().0;
        for (i, (a, b)) in live.iter().zip(other).enumerate() {
            let half = powers(a, b)?;
            if let Some(left) = previous.replace(half) {
                if i.is_multiple_of(2) {
                    shifted.push(left, half);
                } else {
                    aligned.push(left, half);
                }
            }
        }
        Some(Self {
            aligned: aligned.finish(),
            shifted: shifted.finish(),
        })
    }
}

fn powers(live: &[u8; HALF * 4], other: &[u8; HALF * 2]) -> Option<[u64; 2]> {
    let mut a = 0;
    let mut b = 0;
    for (&raw, &s16) in live.as_chunks::<4>().0.iter().zip(other.as_chunks::<2>().0) {
        let x = (f32::from_le_bytes(raw) * 32_768.0) as i16;
        if (f32::from(x) / 32_768.0).to_le_bytes() != raw {
            return None;
        }
        a += u64::from(x.unsigned_abs()).pow(2);
        b += u64::from(i16::from_le_bytes(s16).unsigned_abs()).pow(2);
    }
    Some([a, b])
}

#[derive(Default)]
struct Scan {
    counts: Phase,
    delay: [[u64; 2]; 2],
    live_strong: u8,
    other_strong: u8,
    live: Run,
    other: Run,
}

impl Scan {
    fn push(&mut self, [a, b]: [u64; 2], [c, d]: [u64; 2]) {
        let live = a + c;
        let other = b + d;
        self.counts.blocks += 1;
        self.counts.both_quiet += u16::from(live <= QUIET_POWER && other <= QUIET_POWER);
        self.counts.live_quiet_other_strong +=
            u16::from(live <= QUIET_POWER && other >= STRONG_POWER);
        self.counts.other_quiet_live_strong +=
            u16::from(other <= QUIET_POWER && live >= STRONG_POWER);
        self.advance(
            [live, other],
            a.min(c) >= HALF_STRONG,
            b.min(d) >= HALF_STRONG,
        );
    }

    fn advance(&mut self, next: [u64; 2], a: bool, b: bool) {
        // One bit per block indicates that both halves were strong. Decide
        // the center two blocks late so the mask spans exactly +/-40 ms.
        self.live_strong = ((self.live_strong << 1) | u8::from(a)) & FIVE_BLOCKS;
        self.other_strong = ((self.other_strong << 1) | u8::from(b)) & FIVE_BLOCKS;
        let [[live, other], recent] = self.delay;
        self.delay = [recent, next];
        // Each power is at most 320 * 32768^2, also safe after scaling.
        let common = live.min(other) >= STRONG_POWER && live.max(other) <= 4 * live.min(other);
        self.counts.live_gap += self
            .live
            .observe(live, common, self.other_strong == FIVE_BLOCKS);
        self.counts.other_gap += self
            .other
            .observe(other, common, self.live_strong == FIVE_BLOCKS);
    }

    fn finish(mut self) -> Phase {
        // The two pending blocks may close a run. Missing context on
        // either edge never creates support or changes the denominators.
        self.advance([0; 2], false, false);
        self.advance([0; 2], false, false);
        self.counts
    }
}

#[derive(Default)]
struct Run {
    // A strong left border, its comparability and the number of supported
    // quiet blocks since then. A new strong border can also close the run.
    pending: Option<(bool, u16)>,
}

impl Run {
    fn observe(&mut self, power: u64, common: bool, supported: bool) -> u16 {
        if power >= STRONG_POWER {
            if let Some((left, blocks)) = self.pending.replace((common, 0))
                && (left || common)
            {
                return blocks;
            }
        } else if power > QUIET_POWER {
            self.pending = None;
        } else if supported && let Some((_, count)) = &mut self.pending {
            *count += 1;
        }
        0
    }
}

mod channel_envelope;
pub(in crate::pipeline::review::archive) use channel_envelope::PairMeasurement;
#[cfg(test)]
mod tests;
