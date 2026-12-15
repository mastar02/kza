//! Statistics for exactly the samples admitted to the private archive. This
//! module cannot access audio devices or select the live input channel.
use nexa_proto::v1::{AudioUtterance, ChannelTotals, CommandReviewStatus};

const FRAME: u32 = 1280;
const MAX_FRAME_ENERGY: u64 = FRAME as u64 * (1 << 30);
const CLIP_SQUARED: u64 = 32_441 * 32_441;

// A segment is at most 150 frames. Even 8192 simultaneous rows of full-scale
// samples fit both the sample counts and the unsigned sums of squares.
const _: () = {
    let samples = super::MAX_ROWS * super::MAX_PCM_BYTES / 4;
    assert!(samples <= u32::MAX as usize);
    assert!(samples as u64 <= u64::MAX >> 30);
};

pub(super) struct Paired {
    frames: u32,
    voice: u32,
    background: u32,
    speech_energy: [u64; 2],
    floor_energy: [u64; 2],
    clipped: [u32; 2],
    zero: [u32; 2],
}

impl Paired {
    /// Invalid or partial diagnostics must never discard a valid utterance.
    pub(super) fn validated(u: &AudioUtterance) -> Option<Self> {
        let m = u.channels.as_ref()?;
        let bytes = u.pcm_f32le.len();
        if !matches!(m.live_channel, Some(0 | 1))
            || bytes == 0
            || bytes > super::MAX_PCM_BYTES
            || !bytes.is_multiple_of(FRAME as usize * 4)
            || u.sample_rate != 16_000
        {
            return None;
        }
        let frames = (bytes / (FRAME as usize * 4)) as u32;
        let voice = m.voice_frames;
        let background = m.background_frames;
        let other = frames.checked_sub(voice)?.checked_sub(background)?;
        let report = Self {
            frames,
            voice,
            background,
            speech_energy: m.voice_energy.as_slice().try_into().ok()?,
            floor_energy: m.background_energy.as_slice().try_into().ok()?,
            clipped: m.clipped_samples.as_slice().try_into().ok()?,
            zero: m.zero_frames.as_slice().try_into().ok()?,
        };
        let total: &[u64; 2] = m.energy.as_slice().try_into().ok()?;
        for (i, &energy) in total.iter().enumerate() {
            let nonzero = frames.checked_sub(report.zero[i])?;
            let remainder = energy
                .checked_sub(report.speech_energy[i])?
                .checked_sub(report.floor_energy[i])?;
            if report.speech_energy[i] > u64::from(voice) * MAX_FRAME_ENERGY
                || report.floor_energy[i] > u64::from(background) * MAX_FRAME_ENERGY
                || remainder > u64::from(other) * MAX_FRAME_ENERGY
                || energy < u64::from(nonzero)
                || energy > u64::from(nonzero) * MAX_FRAME_ENERGY
                || report.clipped[i] > nonzero * FRAME
                || energy < u64::from(report.clipped[i]) * CLIP_SQUARED
            {
                return None;
            }
        }
        Some(report)
    }

    /// Totals have the same lifetime as their sealed rows. No standalone
    /// history, room, timestamp, voice label or cross-room identity.
    pub(super) fn add(&self, status: &mut CommandReviewStatus) {
        let totals = status.channel_totals.get_or_insert_with(|| ChannelTotals {
            voice_energy: vec![0; 2],
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
            ..Default::default()
        });
        totals.segments += 1;
        totals.frames += self.frames;
        totals.voice_frames += self.voice;
        totals.background_frames += self.background;
        for i in 0..2 {
            totals.voice_energy[i] += self.speech_energy[i];
            totals.background_energy[i] += self.floor_energy[i];
            totals.clipped_samples[i] += self.clipped[i];
            totals.zero_frames[i] += self.zero[i];
        }
    }
}
