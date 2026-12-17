//! Statistics for exactly the samples admitted to the private archive. This
//! module cannot access audio devices or select the live input channel.
// mic_masks also includes this file by path from the audiod test crate.
#[path = "channels/rounding.rs"]
mod rounding;

use nexa_proto::v1::{AudioUtterance, ChannelTotals, CommandReviewStatus};

const FRAME: u32 = 1280;
const FULL_SCALE: u64 = 1 << 30;
const MAX_FRAME_ENERGY: u64 = FRAME as u64 * FULL_SCALE;
const CLIP_SQUARED: u64 = 32_441 * 32_441;
const UNCLIPPED_SQUARED: u64 = 32_440 * 32_440;

// A segment is at most 150 frames. Even 8192 simultaneous rows of full-scale
// samples fit both the sample counts and the unsigned sums of squares.
const _: () = {
    let samples = super::MAX_ROWS * super::MAX_PCM_BYTES / 4;
    assert!(samples <= u32::MAX as usize);
    assert!(samples as u64 <= u64::MAX >> 30);
};

#[derive(PartialEq, Eq)]
pub(super) struct Paired {
    live: u32,
    frames: u32,
    energy: [u64; 2],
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
        let live = m.live_channel.filter(|&n| n < 2)?;
        if bytes == 0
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
            live,
            frames,
            energy: m.energy.as_slice().try_into().ok()?,
            voice,
            background,
            speech_energy: m.voice_energy.as_slice().try_into().ok()?,
            floor_energy: m.background_energy.as_slice().try_into().ok()?,
            clipped: m.clipped_samples.as_slice().try_into().ok()?,
            zero: m.zero_frames.as_slice().try_into().ok()?,
        };
        for (i, &energy) in report.energy.iter().enumerate() {
            let nonzero = frames.checked_sub(report.zero[i])?;
            let remainder = energy
                .checked_sub(report.speech_energy[i])?
                .checked_sub(report.floor_energy[i])?;
            // Each nonempty class needs enough nonzero frames for its energy.
            // A class with no energy consumes its entire count in zero frames.
            let groups = [
                (voice, report.speech_energy[i]),
                (background, report.floor_energy[i]),
                (other, remainder),
            ];
            let mut least = 0;
            let mut most = 0;
            let mut min_clips = 0;
            let mut max_clips = 0;
            for (count, sum) in groups {
                if sum > u64::from(count) * MAX_FRAME_ENERGY {
                    return None;
                }
                least += sum.div_ceil(MAX_FRAME_ENERGY);
                most += sum.min(u64::from(count));
                let samples = u64::from(count * FRAME);
                min_clips += sum
                    .saturating_sub(samples * UNCLIPPED_SQUARED)
                    .div_ceil(FULL_SCALE - UNCLIPPED_SQUARED);
                max_clips += samples.min(sum / CLIP_SQUARED);
            }
            let clipped = u64::from(report.clipped[i]);
            let rest = u64::from(nonzero * FRAME).checked_sub(clipped)?;
            if !(least..=most).contains(&u64::from(nonzero))
                || !(min_clips..=max_clips).contains(&clipped)
                || energy > clipped * FULL_SCALE + rest * UNCLIPPED_SQUARED
            {
                return None;
            }
        }
        Some(report)
    }

    pub(super) fn live(&self) -> u32 {
        self.live
    }

    pub(super) fn samples(&self) -> u32 {
        self.frames * FRAME
    }

    // These are independent totals over the SAME complete crop. Per-class
    // energies cannot be reconstructed without the live VAD frame labels.
    pub(super) fn matches_other(&self, pcm: &[u8]) -> bool {
        if pcm.len() != self.samples() as usize * 2 {
            return false;
        }
        let (mut energy, mut near, mut zero) = (0_u64, 0_u32, 0_u32);
        for frame in pcm.as_chunks::<{ FRAME as usize * 2 }>().0 {
            let before = energy;
            for &bytes in frame.as_chunks::<2>().0 {
                let magnitude = u64::from(i16::from_le_bytes(bytes).unsigned_abs());
                energy += magnitude * magnitude;
                near += u32::from(magnitude >= 32_441);
            }
            zero += u32::from(before == energy);
        }
        let other = 1 - self.live as usize;
        (energy, near, zero) == (self.energy[other], self.clipped[other], self.zero[other])
    }

    /// Contrast a single crop, before display rounding. The frame counts for
    /// each class are shared by the two channels and cancel in the products.
    pub(super) fn contrast(&self) -> &'static str {
        if self.voice == 0 || self.background == 0 {
            return "unclassified";
        }
        if self.speech_energy.contains(&0) || self.floor_energy.contains(&0) {
            return "zero";
        }
        let cross =
            |i: usize| u128::from(self.speech_energy[i]) * u128::from(self.floor_energy[1 - i]);
        let live = self.live as usize;
        match cross(live).cmp(&cross(1 - live)) {
            std::cmp::Ordering::Greater => "live",
            std::cmp::Ordering::Less => "other",
            std::cmp::Ordering::Equal => "equal",
        }
    }

    /// Is the observed sign stable under ideal S16 rounding? The near-limit
    /// count covers the whole crop, without attribution to either VAD class.
    pub(super) fn rounding_contrast(&self) -> &'static str {
        let live = self.live as usize;
        match self.contrast() {
            cause @ ("unclassified" | "zero") => cause,
            _ if self.clipped != [0, 0] => "clipped",
            "live" if rounding::survives(self, live) => "live",
            "other" if rounding::survives(self, 1 - live) => "other",
            _ => "indeterminate",
        }
    }

    /// Project only rounded mean powers and their ratio, never energy sums.
    /// Both classes come from the live VAD, even for the other channel.
    pub(super) fn card(&self) -> serde_json::Value {
        let db_rounded = |power: f64| {
            let tenths = (100.0 * power.log10()).round() as i16;
            f64::from(tenths) / 10.0
        };
        let levels = |energy: [u64; 2], frames: u32| {
            // dBFS of the RMS over every sample in this class, including
            // any zero frames. Digital silence has no finite dB value.
            let full = f64::from(frames) * MAX_FRAME_ENERGY as f64;
            energy.map(|sum| (sum > 0 && frames > 0).then(|| db_rounded(sum as f64 / full)))
        };
        let db = |i: usize| {
            let (voice, floor) = (self.speech_energy[i], self.floor_energy[i]);
            if voice == 0 || floor == 0 || self.voice == 0 || self.background == 0 {
                return None;
            }
            let ratio = (voice as f64 / f64::from(self.voice))
                / (floor as f64 / f64::from(self.background));
            // One rounding, independent of the two display levels.
            Some(db_rounded(ratio))
        };
        serde_json::json!({
            "live_channel": self.live, "frames": self.frames, "voice_frames": self.voice,
            "background_frames": self.background, "power_ratio_db": [db(0), db(1)],
            "levels_dbfs": {
                "voice": levels(self.speech_energy, self.voice),
                "background": levels(self.floor_energy, self.background),
            },
            "clipped_samples": self.clipped, "zero_frames": self.zero,
        })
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
