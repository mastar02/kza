//! LP131, LP138 and LP166, opt-in. A delayed wake score can leave the
//! onset outside the crop. Hold up to three extra frames provisionally.
//! Changes to a review subscription can only invalidate private metadata.
//! They cannot supply physical samples or change the mono crop.

use super::*;
use zeroize::Zeroizing;

mod edge;
#[cfg(test)]
mod tests;

const EXTRA: usize = 3;
const WIDE: usize = WAKE_PREROLL_FRAMES + EXTRA;
const START: usize = WAKE_LOOKBACK_FRAMES - WAKE_PREROLL_FRAMES;
const BEGIN: usize = WAKE_LOOKBACK_FRAMES - WIDE;
const FALLBACK: usize = WAKE_LOOKBACK_FRAMES - WAKE_HISTORY_FRAMES;
// SpanishPairRecipe v1. Never turn a readable command into an oversized one.
const MAX_SAMPLES: usize = 4 * SAMPLE_RATE as usize;
const REVIEW_LIMIT: usize = 7 * SAMPLE_RATE as usize;
const _: () = {
    assert!(WIDE == 18 && BEGIN == 6);
    assert!(FALLBACK == 4 && START == 9 && MAX_QUIET_PREFIX == 4);
    assert!(ONSET_GAP == 2 && WAKE_ONSET_FRAMES == 5);
    assert!(FRAME_SAMPLES == 1280 && MAX_SAMPLES == 64_000);
};

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum Level {
    #[default]
    Unknown,
    Quiet,
    Weak,
    Rising,
    SoftVote,
    Strong,
    Other,
}

#[derive(Default)]
pub(super) struct History {
    // Before the primary claim this includes W0. Retain no PCM here.
    levels: [Level; WAKE_LOOKBACK_FRAMES + 1],
    rms: [f32; WAKE_LOOKBACK_FRAMES + 1],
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
            self.rms.fill(0.0);
            return false;
        };
        self.last = Some((index, at));
        self.rms.rotate_left(1);
        self.rms[WAKE_LOOKBACK_FRAMES] = rms;
        self.levels.rotate_left(1);
        self.levels[WAKE_LOOKBACK_FRAMES] = if speech < 0.20 && rms > 0.0 && rms <= 0.004 {
            Level::Quiet
        } else if speech < 0.20 && rms > 0.004 && rms < 0.006 {
            Level::Weak
        } else if speech >= 0.50 && rms >= 0.006 {
            Level::Strong
        } else if speech >= 0.50 {
            Level::SoftVote
        } else if speech >= 0.20 && rms >= 0.006 {
            Level::Rising
        } else {
            Level::Other
        };
        true
    }

    // W−16 can carry the start of a word before VAD responds. Require a
    // quiet lead through W−18, at most one weak frame, then three adjacent
    // high-energy frames bridging the actual boundary. The last of these
    // and its successor must already have a strong voice score.
    fn joined_rise(&self) -> bool {
        matches!(self.levels[START - 2], Level::Quiet | Level::Weak)
            && self.sustained_rise(START - 1)
    }

    // The ordinary primary already covers a sustained voiced run through
    // W−15. Bridge only a single VAD dip there, with strong voice on both
    // sides and no break in the energy rise, including W−17 itself.
    fn notched_rise(&self, frames: &VecDeque<PrerollFrame>) -> bool {
        self.levels[START - 2..START] == [Level::Strong; 2]
            && frames[START - 1].1
            && self.levels[START] == Level::Rising
            && !frames[START].1
            && self.sustained_rise(START - 2)
    }

    fn sustained_rise(&self, from: usize) -> bool {
        let quiet = START - 2;
        let floor = self.rms[..quiet].iter().copied().fold(0.0_f32, f32::max);
        self.levels[..quiet].iter().all(|&v| v == Level::Quiet)
            && self.rms[from..=START + 1]
                .iter()
                .all(|&level| level >= (3.0 * floor).max(0.006))
            && matches!(self.levels[START], Level::Rising | Level::Strong)
            && self.levels[START + 1..START + 3] == [Level::Strong; 2]
    }

    fn first_vote(
        &self,
        frames: &VecDeque<PrerollFrame>,
        clock: &AmbientClock,
        trigger: Option<FrameOrigin>,
    ) -> Option<usize> {
        if frames.len() != WAKE_LOOKBACK_FRAMES
            || self.last?.0 != clock.frame
            || self.levels.contains(&Level::Unknown)
            || !clock
                .primary
                .through_trigger(frames, 0, clock.frame, trigger)
        {
            return None;
        }
        frames.iter().position(|(_, v, _)| *v)
    }

    pub(super) fn prepare_for(
        &self,
        kept: usize,
        frames: &VecDeque<PrerollFrame>,
        clock: &AmbientClock,
        trigger: Option<FrameOrigin>,
        (guard, disputed): (PrefixGuard, PrefixGuard),
        paired: bool,
    ) -> Option<Box<Lead>> {
        if kept == WAKE_PREROLL_FRAMES {
            return self.prepare(frames, clock, trigger, guard, disputed, paired);
        }
        // LP166. The fallback already contains the voiced onset. Only
        // complete its quiet lead, never slide past an earlier vote or
        // bridge a dip. Require agreement through W−14 on both signals.
        let first = self.first_vote(frames, clock, trigger)?;
        if kept != WAKE_HISTORY_FRAMES
            || !(FALLBACK + 1..=START - ONSET_GAP).contains(&first)
            || !self.levels[..first].iter().all(|&v| v == Level::Quiet)
            || !self.levels[first..=START + 1]
                .iter()
                .all(|&v| v == Level::Strong)
            || !frames.range(first..=START + 1).all(|f| f.1)
        {
            return None;
        }
        let begin = first - MAX_QUIET_PREFIX;
        for width in [kept, WAKE_LOOKBACK_FRAMES - begin] {
            if guard.clipped_speech(width) || disputed.clipped_tail(width) {
                return None;
            }
        }
        Some(Lead::collect(
            frames,
            clock,
            paired,
            LeadKind::Late,
            begin..FALLBACK,
        ))
    }

    fn prepare(
        &self,
        frames: &VecDeque<PrerollFrame>,
        clock: &AmbientClock,
        trigger: Option<FrameOrigin>,
        guard: PrefixGuard,
        disputed: PrefixGuard,
        paired: bool,
    ) -> Option<Box<Lead>> {
        if guard.clipped_speech(WIDE) || disputed.clipped_tail(WIDE) {
            return None;
        }
        // Require the original quiet-lead geometry. A weak frame may
        // touch the run. Even a single detached weak sound disqualifies it.
        let first = self.first_vote(frames, clock, trigger)?;
        let ordinary = (START..START + 4).contains(&first)
            && self.levels[first..first + 3] == [Level::Strong; 3]
            && self.levels[..first - 1].iter().all(|&s| s == Level::Quiet)
            && matches!(self.levels[first - 1], Level::Quiet | Level::Weak);
        let kind = if ((START - 1..=START + 1).contains(&first) && self.joined_rise())
            || (first == START - 2 && self.notched_rise(frames))
            || self.edge_rise(first, frames)
        {
            LeadKind::Rise {
                voiced: first < START,
            }
        } else if ordinary || self.soft_onset(first, frames) {
            LeadKind::Ordinary
        } else {
            return None;
        };
        Some(Lead::collect(frames, clock, paired, kind, BEGIN..START))
    }
}

enum LeadKind {
    Ordinary,
    Rise { voiced: bool },
    Late,
}

pub(super) struct Lead {
    pcm: Zeroizing<Vec<f32>>,
    first: Option<AmbientStamp>,
    channels: Option<channel_comparison::Totals>,
    demand: watch::Receiver<AmbientDemand>,
    paired: bool,
    kind: LeadKind,
}

impl std::fmt::Debug for Lead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Lead")
    }
}

impl Lead {
    fn collect(
        frames: &VecDeque<PrerollFrame>,
        clock: &AmbientClock,
        paired: bool,
        kind: LeadKind,
        range: std::ops::Range<usize>,
    ) -> Box<Self> {
        let mut lead = Box::new(Lead {
            pcm: Zeroizing::new(Vec::with_capacity(range.len() * FRAME_SAMPLES)),
            first: frames[range.start].2.map(|f| f.bound),
            channels: Some(channel_comparison::Totals::default()),
            demand: clock.demand.clone(),
            paired,
            kind,
        });
        for (samples, _, origin) in frames.range(range) {
            lead.account(*origin, samples.len());
            lead.pcm.extend_from_slice(samples);
        }
        lead
    }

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
        // A longer command is already outside the optional Spanish pair.
        // Keep it within the overall limit for both streams. Never remove a
        // tail to make room for this prefix or change a review entitlement.
        let late = matches!(self.kind, LeadKind::Late);
        let original_offset = if late {
            WAKE_ONSET_FRAMES * FRAME_SAMPLES
        } else {
            0
        };
        let limit = if matches!(self.kind, LeadKind::Rise { .. } | LeadKind::Late)
            && rec.samples.len() > MAX_SAMPLES
        {
            REVIEW_LIMIT
        } else {
            MAX_SAMPLES
        };
        if rec.kind != UtteranceKind::Command
            || rec.follow_up_of.is_some()
            || rec.clipped_prefix()
            || rec.cut_owned_by.is_some()
            || rec.ambiguous_source
            || !rec.uncontested_wake
            || rec.onset_samples != original_offset
            || (late && rec.samples.len() < (WAKE_HISTORY_FRAMES + 1) * FRAME_SAMPLES)
            || !rec.samples.len().is_multiple_of(FRAME_SAMPLES)
        {
            return;
        }
        let added = self.pcm.len();
        if rec.samples.len() > limit - added {
            // No partial prefix, no shorter tail. Only mark voice that was
            // actually outside the crop on this otherwise eligible rise.
            if matches!(self.kind, LeadKind::Rise { voiced: true }) {
                rec.leading_speech_cut = true;
            }
            return;
        }
        if !matches!(self.demand.has_changed(), Ok(false)) {
            self.invalidate_review();
        }
        // The fallback already excluded five frames from decision RMS.
        // Shift that boundary, but prepend only the newly retained samples.
        rec.onset_samples += added;
        rec.samples.extend_from_slice(&self.pcm);
        rec.samples.rotate_right(added);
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
