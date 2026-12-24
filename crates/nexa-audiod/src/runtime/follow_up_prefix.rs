//! Keep the start of a follow-up when the previous endpoint calls it quiet.
//! No new wake, time extension, VAD vote or access to ambient history.

use super::{FOLLOW_UP_PREROLL_FRAMES as LIMIT, FRAME_SAMPLES, FrameOrigin, Recording};
use zeroize::Zeroizing;

// While the command owns the PCM, remember only the origins of a soft
// run after a pause. Do not mistake continuous VAD hangover for a new onset.
#[derive(Default)]
pub(super) struct Tail {
    quiet: u8,
    count: usize,
    stamps: [Option<FrameOrigin>; LIMIT],
}

impl Tail {
    // A subscription cannot change the live mono crop or authorize copies
    // of earlier frames in a new private review window.
    pub(super) fn invalidate_review(&mut self) {
        self.stamps.fill(None);
    }

    pub(super) fn observe(
        &mut self,
        rms: f32,
        vad: f32,
        floor: f32,
        release: f32,
        origin: Option<FrameOrigin>,
    ) {
        let threshold = floor * 1.8;
        if (0.0..0.2).contains(&vad) && rms > 0.0 && rms < threshold {
            if self.count != 0 {
                *self = Self::default();
            }
            self.quiet = self.quiet.saturating_add(1);
        } else if self.quiet >= 2
            && (0.5..=1.0).contains(&vad)
            && rms >= threshold.max(0.002)
            && rms < release
        {
            if let Some(slot) = self.stamps.get_mut(self.count) {
                *slot = origin;
            }
            self.count += 1;
        } else {
            *self = Self::default();
        }
    }

    // Only the actual winner can lend audio, for one immediately adjacent
    // frame. Never forward a truncated suffix as a complete first word.
    pub(super) fn finish(self, recording: &Recording) -> Option<Prefix> {
        if self.count == 0 {
            return None;
        }
        let start = (self.count <= LIMIT)
            .then(|| {
                recording
                    .samples
                    .len()
                    .checked_sub(self.count * FRAME_SAMPLES)
            })
            .flatten();
        Some(Prefix {
            parent: recording.id,
            stamps: self.stamps,
            pcm: start.map(|i| Zeroizing::new(recording.samples[i..].to_vec())),
        })
    }
}

pub(super) struct Prefix {
    parent: uuid::Uuid,
    stamps: [Option<FrameOrigin>; LIMIT],
    pcm: Option<Zeroizing<Vec<f32>>>,
}

impl Prefix {
    pub(super) fn invalidate_review(&mut self) {
        self.stamps.fill(None);
    }

    pub(super) fn apply(self, recording: &mut Recording, parent: uuid::Uuid) {
        if self.parent != parent
            || recording.kind != super::UtteranceKind::FollowUp
            || !recording.samples.is_empty()
        {
            return;
        }
        let Some(pcm) = self.pcm else {
            recording.leading_speech_cut = true;
            return;
        };
        for (frame, stamp) in pcm.as_chunks::<FRAME_SAMPLES>().0.iter().zip(self.stamps) {
            recording.append_stamped(frame, stamp);
        }
        // Keep the original level and segment clock for the decision.
        recording.onset_samples = pcm.len();
    }
}
