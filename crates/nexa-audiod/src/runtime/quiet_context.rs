//! LP131, opt-in. A delayed wake score can leave the initial consonant
//! outside the canonical 1.2 s. Hold three extra frames provisionally.
//! Changes to a review subscription can only invalidate private metadata.
//! They cannot supply physical samples or change the mono crop.

use super::*;
use zeroize::Zeroizing;

#[cfg(test)]
mod tests;

const EXTRA: usize = 3;
const WIDE: usize = WAKE_PREROLL_FRAMES + EXTRA;
const START: usize = WAKE_LOOKBACK_FRAMES - WAKE_PREROLL_FRAMES;
const BEGIN: usize = WAKE_LOOKBACK_FRAMES - WIDE;
// SpanishPairRecipe v1. Never turn a readable command into an oversized one.
const MAX_SAMPLES: usize = 4 * SAMPLE_RATE as usize;
const _: () = {
    assert!(WIDE == 18 && BEGIN == 6);
    assert!(FRAME_SAMPLES == 1280 && MAX_SAMPLES == 64_000);
};

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum Level {
    #[default]
    Unknown,
    Quiet,
    Weak,
    Strong,
    Other,
}

#[derive(Default)]
pub(super) struct History {
    // Before the primary claim this includes W0. Retain no PCM here.
    levels: [Level; WAKE_LOOKBACK_FRAMES + 1],
    last: Option<(u64, Instant)>,
}

impl History {
    pub(super) fn observe(
        &mut self,
        index: u64,
        arrived: Option<Instant>,
        speech: f32,
        rms: f32,
    ) -> bool {
        let previous = self.last.take();
        let Some(at) = arrived.filter(|t| {
            (0.0..=1.).contains(&speech)
                && (0.0..=1.).contains(&rms)
                && previous
                    .is_none_or(|(i, before)| i.checked_add(1) == Some(index) && *t >= before)
        }) else {
            self.levels.fill(Level::Unknown);
            return false;
        };
        self.last = Some((index, at));
        self.levels.rotate_left(1);
        self.levels[WAKE_LOOKBACK_FRAMES] = if speech < 0.20 && rms > 0.0 && rms <= 0.004 {
            Level::Quiet
        } else if speech < 0.20 && rms > 0.004 && rms < 0.006 {
            Level::Weak
        } else if speech >= 0.50 && rms >= 0.006 {
            Level::Strong
        } else {
            Level::Other
        };
        true
    }

    pub(super) fn prepare(
        &self,
        frames: &VecDeque<PrerollFrame>,
        clock: &AmbientClock,
        trigger: Option<FrameOrigin>,
        guard: PrefixGuard,
        disputed: PrefixGuard,
        paired: bool,
    ) -> Option<Box<Lead>> {
        if frames.len() != WAKE_LOOKBACK_FRAMES
            || self.last?.0 != clock.frame
            || self.levels.contains(&Level::Unknown)
            || guard.clipped_speech(WIDE)
            || disputed.clipped_tail(WIDE)
            || !clock
                .primary
                .through_trigger(frames, 0, clock.frame, trigger)
        {
            return None;
        }
        // Require the original quiet-lead geometry. A weak frame may
        // touch the run. Even a single detached weak sound disqualifies it.
        let first = frames.iter().position(|(_, v, _)| *v)?;
        if !(START..START + 4).contains(&first)
            || self.levels[first..first + 3] != [Level::Strong; 3]
            || !self.levels[..first - 1].iter().all(|&s| s == Level::Quiet)
            || !matches!(self.levels[first - 1], Level::Quiet | Level::Weak)
        {
            return None;
        }
        let mut lead = Box::new(Lead {
            pcm: Zeroizing::new(Vec::with_capacity(EXTRA * FRAME_SAMPLES)),
            first: frames[BEGIN].2.map(|f| f.bound),
            channels: Some(channel_comparison::Totals::default()),
            demand: clock.demand.clone(),
            paired,
        });
        for (samples, _, origin) in frames.range(BEGIN..START) {
            lead.account(*origin, samples.len());
            lead.pcm.extend_from_slice(samples);
        }
        Some(lead)
    }
}

pub(super) struct Lead {
    pcm: Zeroizing<Vec<f32>>,
    first: Option<AmbientStamp>,
    channels: Option<channel_comparison::Totals>,
    demand: watch::Receiver<AmbientDemand>,
    paired: bool,
}

impl std::fmt::Debug for Lead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Lead")
    }
}

impl Lead {
    pub(super) fn invalidate_review(&mut self) {
        self.first = None;
        self.channels = None;
    }

    // through_trigger proved live adjacency up to W0. The ordinary
    // sample_span covers W0 through the endpoint. Neither can grant
    // review access to a frame that lacks its own original stamp.
    pub(super) fn account(&mut self, origin: Option<FrameOrigin>, len: usize) {
        let Some((first, frame)) = self.first.as_mut().zip(origin).filter(|(first, f)| {
            len == FRAME_SAMPLES
                && f.bound.same_clock(**first)
                && (1..=f.bound.unix_ms).contains(&f.bound.source_bound_ms)
        }) else {
            self.invalidate_review();
            return;
        };
        first.source_bound_ms = first.source_bound_ms.min(frame.bound.source_bound_ms);
        self.channels = self.channels.and_then(|t| t.append(frame.channels?, len));
    }

    pub(super) fn commit(mut self, rec: &mut Recording) {
        if rec.kind != UtteranceKind::Command
            || rec.follow_up_of.is_some()
            || rec.clipped_prefix()
            || rec.cut_owned_by.is_some()
            || rec.ambiguous_source
            || !rec.uncontested_wake
            || rec.onset_samples != 0
            || rec.samples.len() > MAX_SAMPLES - EXTRA * FRAME_SAMPLES
            || !rec.samples.len().is_multiple_of(FRAME_SAMPLES)
        {
            return;
        }
        if !matches!(self.demand.has_changed(), Ok(false)) {
            self.invalidate_review();
        }
        rec.onset_samples = self.pcm.len();
        rec.samples.extend_from_slice(&self.pcm);
        rec.samples.rotate_right(rec.onset_samples);
        rec.sample_span = rec
            .sample_span
            .zip(self.first)
            .map(|((_, last), first)| (first, last));
        rec.channels = rec
            .channels
            .zip(self.channels)
            .and_then(|(original, wide)| {
                (rec.sample_span.is_some()
                    && original.generation == wide.generation
                    && (!self.paired || wide.ring_mark().is_some())
                    && wide.report(rec.samples.len()).is_some())
                .then_some(wide)
            });
    }
}
