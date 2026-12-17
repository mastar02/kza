//! HF20. Reassemble only from the mono frames paired at stereo ingress.
//! Neither aggregate energy nor clipping proves sample order or polarity.
//! The caller must preserve each frame's origin and check the live lease.
use super::{FRAME_SAMPLES, Frame, Totals};

impl Frame {
    /// The caller owns and wipes the destination, including on partial writes.
    pub(crate) fn copy_active(self, samples: &[f32; FRAME_SAMPLES], out: &mut [u8]) -> Option<()> {
        self.other?;
        if self.live > 1 || self.generation == 0 || out.len() != FRAME_SAMPLES * 2 {
            return None;
        }
        let live = usize::from(self.live);
        let mut energy = 0u64;
        let mut clipped = 0u16;
        for (&sample, dst) in samples.iter().zip(out.as_chunks_mut::<2>().0) {
            // Saturating casts alone would turn invalid inputs into valid
            // samples. Match Frame::add bit for bit, including positive zero.
            let raw = (sample * 32768.) as i16;
            if (f32::from(raw) / 32768.).to_bits() != sample.to_bits() {
                return None;
            }
            let magnitude = u64::from(raw.unsigned_abs());
            energy += magnitude * magnitude;
            clipped += u16::from(magnitude >= 32_441);
            *dst = raw.to_le_bytes();
        }
        (energy == self.energy[live] && clipped == self.clipped[live]).then_some(())
    }
}

impl Totals {
    /// append preserves a span only for a contiguous sequence. Matching its
    /// end and incarnation at a fixed length also fixes the first sample.
    /// The meter precedes classification, so voice/background sums may differ.
    pub(crate) fn same_reset_span(self, expected: Self) -> bool {
        self.frames == 25
            && expected.frames == 25
            && self.other.is_some()
            && self.other == expected.other
            && self.generation != 0
            && self.generation == expected.generation
            && self.live <= 1
            && self.live == expected.live
            && self.energy == expected.energy
            && self.zero_frames == expected.zero_frames
            && self.clipped_samples == expected.clipped_samples
    }
}

#[cfg(test)]
mod tests;
