//! Preserve a soft onset split by the endpoint. Never lend PCM across
//! another frame or count it as a fresh vote. An uncertain split can
//! only veto a follow-up across a bounded acoustic gap.

use super::{
    FOLLOW_UP_PREROLL_FRAMES as LIMIT, FRAME_SAMPLES, FrameOrigin, InterruptedSpeech,
    NON_WAKE_END_SILENCE_FRAMES, Recording, UtteranceKind, frame_duration,
};
use zeroize::Zeroizing;

const PAUSE: u8 = 2;

// Count backwards from the frame just before playback or a new
// segment. Speech already present in the retained pre-roll is safe.
// Older speech is relevant only until a full phrase boundary.
pub(super) fn dropped_onset<'a>(
    recent: impl Iterator<Item = &'a super::PrerollFrame>,
    retained: usize,
    floor: f32,
) -> Option<usize> {
    // Walk back from the first retained syllable, even if it did not
    // reach the opening threshold. At most LIMIT + one pause of history.
    let mut newer = 0;
    for (gap, (frame, voice, _)) in recent.enumerate() {
        if gap - newer >= NON_WAKE_END_SILENCE_FRAMES {
            break;
        }
        if *voice && super::frame_rms(frame) >= floor * 1.8 {
            if gap >= retained {
                return Some(gap);
            }
            newer = gap + 1;
        }
    }
    None
}

// Only the command owns the samples during capture. Keep the stamps of
// the contiguous soft run, or just the lifetime of a suspected cutoff.
#[derive(Default)]
pub(super) struct Tail {
    clean: u8,
    // A borderline frame at closure seeds a one-frame veto. Another
    // audible frame just after closure can extend it through a full pause.
    ramp: bool,
    remaining: usize,
    kept: usize,
    stamps: [Option<FrameOrigin>; LIMIT],
}

impl Tail {
    pub(super) fn invalidate_review(&mut self) {
        self.stamps.fill(None);
    }

    // A partial or masked frame cannot support an exact splice.
    pub(super) fn break_run(&mut self) {
        *self = Self {
            remaining: self.remaining,
            ramp: self.ramp,
            ..Self::default()
        };
    }

    // Advance the same pause clock on either side of the endpoint.
    // Echo can hide an onset. It neither proves voice nor clears a veto.
    pub(super) fn masked(&mut self, heard: bool, stopped: bool, obscured: bool) {
        self.break_run();
        self.ramp &= obscured;
        self.remaining = if stopped || heard {
            self.remaining.max(mask_span(stopped))
        } else {
            age(self.remaining, obscured, false)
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
        // A level-based endpoint can split continuous VAD-positive
        // speech. Only a clean pause permits lending its final samples.
        let voiced = (0.5..=1.0).contains(&vad);
        let audible = rms >= threshold;
        self.ramp = audible && (super::PREROLL_VAD_THRESHOLD..0.5).contains(&vad);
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
            // Borderline evidence alone lasts one frame. It cannot
            // supply PCM or a vote on its own.
            // AGC quiet may close a command above level release.
            self.remaining = age(self.remaining, false, self.ramp);
            if self.kept != 0 {
                self.kept = 0;
                self.invalidate_review();
            }
        }
        let quiet = (0.0..0.2).contains(&vad) && rms.is_finite() && rms >= 0.0;
        self.clean = if quiet && rms > 0.0 && rms < threshold && rms < release {
            self.clean.saturating_add(1)
        } else {
            0
        };
    }

    pub(super) fn finish(self, recording: &Recording) -> Option<Prefix> {
        let remaining = self.remaining.max(usize::from(self.ramp));
        if remaining == 0 {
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
            remaining,
            stamps: if pcm.is_some() {
                self.stamps
            } else {
                [None; LIMIT]
            },
            pcm,
        })
    }
}

fn mask_span(stopped: bool) -> usize {
    if stopped {
        let frame = frame_duration(FRAME_SAMPLES);
        InterruptedSpeech::LIFETIME
            .as_nanos()
            .div_ceil(frame.as_nanos()) as usize
            - 1
    } else {
        NON_WAKE_END_SILENCE_FRAMES
    }
}

fn age(remaining: usize, obscured: bool, audible: bool) -> usize {
    if obscured {
        remaining
    } else if audible && remaining > 0 {
        remaining.max(NON_WAKE_END_SILENCE_FRAMES)
    } else {
        remaining.saturating_sub(1)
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

    // Only this frame may borrow samples on a confirmed opening.
    // If it fails to open, the next frame inherits at most a veto.
    pub(super) fn advance(
        slot: &mut Option<Self>,
        obscured: bool,
        incoming_vad: Option<f32>,
    ) -> Option<Self> {
        let now = slot.take()?;
        let remaining = age(now.remaining, obscured, incoming_vad.is_some());
        if remaining > 0 {
            *slot = Some(Self::veto(now.parent, remaining));
        }
        if obscured || incoming_vad.is_some_and(|vad| vad < 0.5) {
            Some(Self::veto(now.parent, now.remaining))
        } else {
            Some(now)
        }
    }

    // A player draining or being replaced cannot prove the previous
    // speech was complete. Track the acoustic gap independently of the
    // (shorter under load) wall-clock lifetime of reusable wake samples.
    pub(super) fn masked(slot: &mut Option<Self>, parent: uuid::Uuid, stopped: bool) {
        Self::extend_veto(slot, parent, mask_span(stopped));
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
            let now = Prefix::advance(&mut pending, false, None).unwrap();
            assert_eq!(now.parent, parent);
            assert!(now.pcm.is_none() && now.stamps.iter().all(Option::is_none));
            if n == 1 {
                // A less severe event must not shorten the previous veto.
                Prefix::masked(&mut pending, parent, false);
            }
        }
        assert!(Prefix::advance(&mut pending, false, None).is_none());
    }

    #[test]
    fn playback_is_quiet_only_when_unobscured() {
        // Start a borrowable run. Losing it during playback
        // immediately invalidates the samples and their stamps.
        let mut tail = Tail::default();
        let frame = |tail: &mut Tail, vad, level| tail.observe(level, vad, 0.001, 0.006, None);
        frame(&mut tail, 0., 0.001);
        frame(&mut tail, 0., 0.001);
        frame(&mut tail, 0.9, 0.003);
        assert_eq!((tail.kept, tail.remaining), (1, 8));
        for _ in 0..11 {
            tail.masked(false, false, true);
            assert_eq!((tail.kept, tail.remaining), (0, 8));
            assert!(tail.stamps.iter().all(Option::is_none));
        }
        for remaining in (0..8).rev() {
            tail.masked(false, false, false);
            assert_eq!(tail.remaining, remaining);
        }
        tail.masked(true, false, false);
        assert_eq!(tail.remaining, 8);
        tail.masked(false, true, false);
        assert_eq!(tail.remaining, 11);
        tail.masked(true, false, false);
        assert_eq!(tail.remaining, 11);
    }

    #[test]
    fn a_blocked_syllable_renews_only_an_existing_veto() {
        let parent = uuid::Uuid::new_v4();
        for vad in [super::super::PREROLL_VAD_THRESHOLD, 0.499, 0.5, 1.] {
            let mut pending = None;
            assert!(Prefix::advance(&mut pending, false, Some(vad)).is_none());
            assert!(pending.is_none());
            pending = Some(Prefix {
                parent,
                remaining: 1,
                stamps: [None; LIMIT],
                pcm: Some(Zeroizing::new(vec![0.003; FRAME_SAMPLES])),
            });
            let first = Prefix::advance(&mut pending, false, Some(vad)).unwrap();
            assert_eq!(first.pcm.is_some(), vad >= 0.5);
            for remaining in (1..=NON_WAKE_END_SILENCE_FRAMES).rev() {
                let now = Prefix::advance(&mut pending, false, None).unwrap();
                assert_eq!((now.parent, now.remaining), (parent, remaining));
                assert!(now.pcm.is_none() && now.stamps.iter().all(Option::is_none));
            }
            assert!(pending.is_none());
        }
    }

    #[test]
    fn masked_advance_drops_loan_and_preserves_only_the_remaining_veto() {
        let parent = uuid::Uuid::new_v4();
        let mut pending = Some(Prefix {
            parent,
            remaining: 3,
            stamps: [None; LIMIT],
            pcm: Some(Zeroizing::new(vec![0.003; FRAME_SAMPLES])),
        });
        for _ in 0..12 {
            let now = Prefix::advance(&mut pending, true, None).unwrap();
            assert_eq!((now.parent, now.remaining), (parent, 3));
            assert!(now.pcm.is_none() && now.stamps.iter().all(Option::is_none));
        }
        for n in (1..=3).rev() {
            let now = Prefix::advance(&mut pending, false, None).unwrap();
            assert_eq!((now.parent, now.remaining), (parent, n));
            assert!(now.pcm.is_none());
        }
        assert!(pending.is_none());
    }

    #[test]
    fn a_full_pause_separates_all_retained_and_missing_onset_patterns() {
        const WINDOW: usize = LIMIT + NON_WAKE_END_SILENCE_FRAMES;
        let voiced = ([0.003; FRAME_SAMPLES], true, None);
        let quiet = ([0.001; FRAME_SAMPLES], false, None);
        // Exhaustive comparison against a forward scan. In this window
        // a bit represents voice in the corresponding pre-roll frame.
        for bits in 0..(1_usize << WINDOW) {
            let history = (0..WINDOW).map(|i| {
                if bits & (1 << i) == 0 {
                    &quiet
                } else {
                    &voiced
                }
            });
            let mut missing = false;
            let mut silence = 0;
            for (i, (_, speech, _)) in history.clone().enumerate() {
                if *speech {
                    missing |= i < WINDOW - LIMIT;
                    silence = 0;
                } else {
                    silence += 1;
                    if silence >= NON_WAKE_END_SILENCE_FRAMES {
                        missing = false;
                    }
                }
            }
            assert_eq!(
                dropped_onset(history.rev(), LIMIT, 0.001).is_some(),
                missing,
                "{bits:012b}"
            );
        }
    }
}
