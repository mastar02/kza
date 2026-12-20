//! LP5 and FT56-W, opt-in for synthetic, guest-free streams only. The original recording
//! remains the sole input to arbitration, the endpoint, LP3 and the shadow.
use super::*;
use zeroize::Zeroizing;

const EXTRA: usize = 4;
const _: () = assert!(WAKE_HISTORY_FRAMES + EXTRA == WAKE_LOOKBACK_FRAMES);

#[derive(Clone, Copy, Default, PartialEq, Eq)]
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
    // One class for each of the 24 preceding frames plus W0.
    levels: [Level; WAKE_LOOKBACK_FRAMES + 1],
    last: Option<(u64, u64, Instant)>,
    // FT56-W only. A prior voiced frame can be older than the PCM ring.
    first_voice: Option<u64>,
}

impl History {
    /// Observe every frame, including the body. An invalid frame cancels
    /// any live option and cannot count towards a later complete history.
    pub(super) fn observe(
        &mut self,
        span: u64,
        arrived: Option<Instant>,
        origin: Option<FrameOrigin>,
        speech: f32,
        rms: f32,
    ) -> bool {
        let previous = self.last.take();
        let valid = arrived.zip(origin).filter(|(at, frame)| {
            let bound = frame.bound;
            (1..=bound.unix_ms).contains(&bound.source_bound_ms)
                && (0.0..=1.).contains(&speech)
                && (0.0..=1.).contains(&rms)
                && previous.is_none_or(|(old_span, index, arrival)| {
                    span == old_span && index.checked_add(1) == Some(frame.index) && *at >= arrival
                })
        });
        let Some((at, frame)) = valid else {
            self.levels.fill(Level::Unknown);
            return false;
        };
        self.last = Some((span, frame.index, at));
        if speech >= PREROLL_VAD_THRESHOLD {
            self.first_voice.get_or_insert(frame.index);
        }
        self.levels.rotate_left(1);
        self.levels[WAKE_LOOKBACK_FRAMES] = if speech < 0.20 && rms > 0. && rms <= 0.004 {
            Level::Quiet
        } else if speech < 0.20 && rms > 0.004 && rms < 0.006 {
            Level::Weak
        } else if speech >= 0.5 && rms >= 0.006 {
            Level::Strong
        } else {
            Level::Other
        };
        true
    }

    pub(super) fn prepare(
        &self,
        frames: &VecDeque<PrerollFrame>,
        start: usize,
        guard: PrefixGuard,
        disputed: PrefixGuard,
        demand: &watch::Receiver<AmbientDemand>,
        voiced_floor: Option<f32>,
    ) -> Option<Box<Margin>> {
        let kept = frames.len().checked_sub(start)?;
        let extra = if voiced_floor.is_some() { 1 } else { EXTRA };
        if frames.len() != WAKE_LOOKBACK_FRAMES
            || !matches!(kept, WAKE_PREROLL_FRAMES | WAKE_HISTORY_FRAMES)
            || self.levels.contains(&Level::Unknown)
            || !continuous_prefix(frames, 0)
            || self.last?.1 != frames.back()?.2?.index.checked_add(1)?
            || guard.clipped_speech(kept + extra)
            || disputed.clipped_tail(kept + extra)
        {
            return None;
        }
        let begin = start.checked_sub(extra)?;
        let first = frames.iter().position(|(_, voice, _)| *voice)?;
        if let Some(floor) = voiced_floor {
            // W-16 must be the sole lost voiced frame of a clean attack.
            // Keep the original guard AND require the shifted one above.
            // Never feed this candidate back into primary_preroll_start.
            if kept != WAKE_PREROLL_FRAMES
                || first != begin
                || self.first_voice != Some(frames[begin].2?.index)
                || !self.levels[..begin].iter().all(|s| *s == Level::Quiet)
                || self.levels[begin..start + BRIDGE_SPEECH_FRAMES]
                    != [Level::Strong; 1 + BRIDGE_SPEECH_FRAMES]
                || !(0.0..=1.0).contains(&floor)
                || frame_rms(&frames[begin].0) < (floor * 3.).max(0.006)
            {
                return None;
            }
        } else {
            // LP5. Quiet leading frames already in the base crop count here too.
            if !(start..start + EXTRA).contains(&first)
                || self.levels[first..first + 3] != [Level::Strong; 3]
                || !self.levels[..first - 1].iter().all(|s| *s == Level::Quiet)
                || !matches!(self.levels[first - 1], Level::Quiet | Level::Weak)
            {
                return None;
            }
        }
        let mut margin = Box::new(Margin {
            pcm: Zeroizing::new(Vec::with_capacity(extra * FRAME_SAMPLES)),
            start: frames[begin].2?.bound,
            channels: Some(channel_comparison::Totals::default()),
            demand: demand.clone(),
        });
        for (pcm, _, stamp) in frames.range(begin..start) {
            margin.extend((*stamp)?, FRAME_SAMPLES)?;
            margin.pcm.extend_from_slice(pcm);
        }
        Some(margin)
    }
}

pub(super) struct Margin {
    pcm: Zeroizing<Vec<f32>>,
    start: AmbientStamp,
    channels: Option<channel_comparison::Totals>,
    demand: watch::Receiver<AmbientDemand>,
}

impl std::fmt::Debug for Margin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Margin")
    }
}

impl Margin {
    // Mirror only the time bound and private totals. The base recording
    // verifies adjacency from its own start, including W0 and the final tail.
    pub(super) fn extend(&mut self, frame: FrameOrigin, samples: usize) -> Option<()> {
        if !frame.bound.same_clock(self.start) || frame.bound.source_bound_ms == 0 {
            return None;
        }
        self.start.source_bound_ms = self.start.source_bound_ms.min(frame.bound.source_bound_ms);
        self.channels = self
            .channels
            .and_then(|t| t.append(frame.channels?, samples));
        Some(())
    }

    pub(super) fn apply(self, rec: &mut Recording, now: AmbientStamp) {
        let Some((_, last)) = rec.sample_span else {
            return;
        };
        if rec.kind != UtteranceKind::Command
            || rec.follow_up_of.is_some()
            || rec.clipped_prefix()
            || rec.cut_owned_by.is_some()
            || rec.ambiguous_source
            || !rec.uncontested_wake
            || rec.audio_start_bound(now) == 0
            || !now.same_clock(self.start)
            || !matches!(self.demand.has_changed(), Ok(false))
            || self.channels.is_some() != rec.channels.is_some()
        {
            return;
        }
        rec.onset_samples += self.pcm.len();
        rec.samples.extend_from_slice(&self.pcm);
        rec.samples.rotate_right(self.pcm.len());
        rec.sample_span = Some((self.start, last));
        rec.channels = self.channels;
    }
}

#[cfg(test)]
mod tests;
