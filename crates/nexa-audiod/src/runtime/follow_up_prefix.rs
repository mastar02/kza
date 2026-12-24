//! Preserve a soft onset split by the endpoint. Never lend PCM across
//! another frame or count it as a fresh vote. An uncertain split can
//! only veto the next follow-up, for at most the normal pre-roll.

use super::{
    FOLLOW_UP_PREROLL_FRAMES as LIMIT, FRAME_SAMPLES, FrameOrigin, Recording, UtteranceKind,
};
use zeroize::Zeroizing;

const PAUSE: u8 = 2;

// Only the command owns the samples during capture. Keep the stamps of
// the contiguous soft run, or just the lifetime of a suspected cutoff.
#[derive(Default)]
pub(super) struct Tail {
    quiet: u8,
    clean: u8,
    remaining: usize,
    kept: usize,
    stamps: [Option<FrameOrigin>; LIMIT],
}

impl Tail {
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
        let after_pause = self.quiet >= PAUSE || self.remaining != 0;
        // The ordinary follow-up would accept this level, but the
        // endpoint's peak-adjusted release still treats it as quiet.
        let soft = after_pause && rms >= threshold && rms < release;
        if soft && (0.5..=1.0).contains(&vad) {
            // A digital blank, raised background or earlier lost onset
            // cannot justify a splice. Keep the 0.002 command-tail floor
            // even when the local room threshold is lower.
            let intact = self.kept > 0 || (self.clean >= PAUSE && self.remaining == 0);
            if intact && rms >= 0.002 && self.kept < LIMIT {
                self.stamps[self.kept] = origin;
                self.kept += 1;
            } else {
                self.kept = 0;
                self.invalidate_review();
            }
            self.remaining = LIMIT + 1;
        } else {
            // After a pause each borderline frame renews the uncertainty
            // for one frame. It cannot supply PCM or a vote on its own.
            let ramp = soft && (0.35..0.5).contains(&vad);
            self.remaining = self.remaining.saturating_sub(1).max(usize::from(ramp));
            if self.kept != 0 {
                self.kept = 0;
                self.invalidate_review();
            }
        }
        let quiet = (0.0..0.2).contains(&vad) && (0.0..release).contains(&rms);
        self.quiet = if quiet {
            self.quiet.saturating_add(1)
        } else {
            0
        };
        self.clean = if quiet && rms > 0.0 && rms < threshold {
            self.clean.saturating_add(1)
        } else {
            0
        };
    }

    pub(super) fn finish(self, recording: &Recording) -> Option<Prefix> {
        if self.remaining == 0 {
            return None;
        }
        let pcm = if recording.uncontested_wake && self.kept > 0 {
            recording
                .samples
                .len()
                .checked_sub(self.kept * FRAME_SAMPLES)
                .map(|start| Zeroizing::new(recording.samples[start..].to_vec()))
        } else {
            None
        };
        Some(Prefix {
            parent: recording.id,
            remaining: self.remaining,
            stamps: if pcm.is_some() {
                self.stamps
            } else {
                [None; LIMIT]
            },
            pcm,
        })
    }
}

pub(super) struct Prefix {
    parent: uuid::Uuid,
    remaining: usize,
    stamps: [Option<FrameOrigin>; LIMIT],
    pcm: Option<Zeroizing<Vec<f32>>>,
}

impl Prefix {
    // A change of listener cannot supply earlier material to private review.
    pub(super) fn invalidate_review(&mut self) {
        self.stamps.fill(None);
    }

    pub(super) fn after_pause(mut self) -> Option<Self> {
        self.pcm = None;
        self.invalidate_review();
        self.remaining = self.remaining.saturating_sub(1);
        (self.remaining > 0).then_some(self)
    }

    pub(super) fn apply(self, recording: &mut Recording, parent: uuid::Uuid) {
        if self.parent != parent || recording.kind != UtteranceKind::FollowUp {
            return;
        }
        let Some(pcm) = self.pcm.filter(|_| recording.samples.is_empty()) else {
            recording.leading_speech_cut = true;
            return;
        };
        for (frame, stamp) in pcm.as_chunks::<FRAME_SAMPLES>().0.iter().zip(self.stamps) {
            recording.append_stamped(frame, stamp);
        }
        // The original decision level and the segment cap exclude this context.
        recording.onset_samples = pcm.len();
    }
}
