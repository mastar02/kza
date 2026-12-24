//! Preserve a soft onset split by the endpoint. Never lend PCM across
//! another frame or count it as a fresh vote. An uncertain split can
//! only veto a follow-up across a bounded acoustic gap.

use super::{
    FOLLOW_UP_PREROLL_FRAMES as LIMIT, FRAME_SAMPLES, FrameOrigin, InterruptedSpeech,
    NON_WAKE_END_SILENCE_FRAMES, Recording, UtteranceKind, frame_duration,
};
use zeroize::Zeroizing;

const PAUSE: u8 = 2;

// Only the command owns the samples during capture. Keep the stamps of
// the contiguous soft run, or just the lifetime of a suspected cutoff.
#[derive(Default)]
pub(super) struct Tail {
    paused: bool,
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

    // A partial frame cannot support an exact splice. Neither can
    // playback or a frozen input. Keep only the acoustic veto.
    pub(super) fn break_run(&mut self) {
        *self = Self {
            remaining: self.remaining,
            ..Self::default()
        };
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
        // Retain evidence of a pause through a weak rise. Clean PCM
        // still requires two quiet frames immediately before the onset.
        let voiced = (0.5..=1.0).contains(&vad);
        let audible = self.paused && rms >= threshold;
        // The ordinary follow-up would accept this level, but the
        // endpoint's peak-adjusted release still treats it as quiet.
        if audible && voiced && rms < release {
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
            self.remaining = NON_WAKE_END_SILENCE_FRAMES;
        } else {
            // After a pause each borderline frame renews the uncertainty
            // for one frame. It cannot supply PCM or a vote on its own.
            // AGC quiet may close a command above level release.
            let ramp = audible && (0.35..0.5).contains(&vad);
            self.remaining = self.remaining.saturating_sub(1).max(usize::from(ramp));
            if self.kept != 0 {
                self.kept = 0;
                self.invalidate_review();
            }
        }
        // An uncertain low-level pause can precede a lost word too.
        // Only unambiguous quiet may authorize a sample overlap.
        let quiet = (0.0..0.2).contains(&vad) && rms.is_finite() && rms >= 0.0;
        let uncertain = (0.2..0.5).contains(&vad) && rms >= 0.0 && rms < release;
        self.quiet = if quiet || uncertain {
            self.quiet.saturating_add(1)
        } else {
            0
        };
        if voiced && rms >= release {
            self.paused = false;
        } else if self.quiet >= PAUSE {
            self.paused = true;
        }
        self.clean = if quiet && rms > 0.0 && rms < threshold && rms < release {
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

    fn veto(parent: uuid::Uuid, remaining: usize) -> Self {
        Self {
            parent,
            remaining,
            stamps: [None; LIMIT],
            pcm: None,
        }
    }

    // Advance once per complete input frame, even if a playback, a guard
    // or a pending wake prevents opening a follow-up. Only this return value
    // can lend samples. The next frame may inherit a veto, nothing else.
    pub(super) fn advance(slot: &mut Option<Self>) -> Option<Self> {
        let now = slot.take()?;
        if now.remaining > 1 {
            *slot = Some(Self::veto(now.parent, now.remaining - 1));
        }
        Some(now)
    }

    // A player draining or being replaced cannot prove the previous
    // speech was complete. Track the acoustic gap independently of the
    // (shorter under load) wall-clock lifetime of reusable wake samples.
    pub(super) fn masked(slot: &mut Option<Self>, parent: uuid::Uuid, stopped: bool) {
        let frames = if stopped {
            let frame = frame_duration(FRAME_SAMPLES);
            InterruptedSpeech::LIFETIME
                .as_nanos()
                .div_ceil(frame.as_nanos()) as usize
                - 1
        } else {
            NON_WAKE_END_SILENCE_FRAMES
        };
        Self::extend_veto(slot, parent, frames);
    }

    // A missing segment can contain a negation. Its last voiced frame
    // anchors the same silence boundary as a normally closed follow-up.
    pub(super) fn discarded(slot: &mut Option<Self>, parent: uuid::Uuid, quiet: usize) {
        if quiet < NON_WAKE_END_SILENCE_FRAMES {
            Self::extend_veto(slot, parent, NON_WAKE_END_SILENCE_FRAMES - quiet);
        }
    }

    fn extend_veto(slot: &mut Option<Self>, parent: uuid::Uuid, frames: usize) {
        if slot
            .as_ref()
            .is_none_or(|v| v.parent != parent || v.remaining < frames)
        {
            *slot = Some(Self::veto(parent, frames));
        }
    }

    pub(super) fn apply(self, recording: &mut Recording, parent: uuid::Uuid, corroborated: bool) {
        if self.parent != parent || recording.kind != UtteranceKind::FollowUp {
            return;
        }
        // The first fresh frame must also corroborate the parent tail.
        // A lower idle onset threshold alone cannot justify an overlap.
        let Some(pcm) = self
            .pcm
            .filter(|_| corroborated && recording.samples.is_empty())
        else {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn only_the_veto_outlives_a_delayed_frame_and_a_replacement_player() {
        let parent = uuid::Uuid::new_v4();
        let mut speech = InterruptedSpeech::default();
        let stream = std::sync::Arc::new(());
        let start = Instant::now();
        let mut pending = None;
        speech.track(Some(&stream), true, start);
        speech.push(&[0.02; FRAME_SAMPLES], None);
        Prefix::masked(&mut pending, parent, true);
        speech.track(None, false, start + InterruptedSpeech::LIFETIME);
        assert!(speech.frames.is_empty() && !speech.recent_stop());
        for n in 1..=11 {
            let now = Prefix::advance(&mut pending).unwrap();
            assert_eq!(now.parent, parent);
            assert!(now.pcm.is_none() && now.stamps.iter().all(Option::is_none));
            if n == 1 {
                // A less severe event must not shorten the previous veto.
                Prefix::masked(&mut pending, parent, false);
            }
        }
        assert!(Prefix::advance(&mut pending).is_none());
    }
}
