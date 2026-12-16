//! Preserve only a contiguous onset from a silent primary's deadline.
//! Neither the old claim nor these samples ever enter the new election.

use super::{
    AmbientStamp, EndpointDecision, FRAME_SAMPLES, FrameOrigin, Recording, UtteranceKind,
    WakeClaim, channel_comparison,
};
use crate::arbiter::Adjacent;
use zeroize::Zeroizing;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
pub(super) struct Observation {
    pub(super) origin: FrameOrigin,
    pub(super) speech: f32,
    pub(super) rms: f32,
    pub(super) level: f32,
}

impl Observation {
    fn quiet(self) -> bool {
        (0.0..0.20).contains(&self.speech) && self.rms > 0.0 && self.rms < self.level.min(0.006)
    }

    fn strong(self) -> bool {
        (0.5..=1.0).contains(&self.speech)
            && self.rms.is_finite()
            && self.rms >= self.level.max(0.006)
    }
}

#[derive(Default)]
pub(super) struct Boundary(Option<State>);

enum State {
    // No extra samples while the endpoint can still dispatch.
    Listening {
        deadline: u64,
        tail: Vec<FrameOrigin>,
    },
    Waiting(Box<Prefix>),
    Joined(Box<Prefix>),
}

struct Prefix {
    adjacent: Adjacent,
    first: AmbientStamp,
    first_index: u64,
    last: FrameOrigin,
    pcm: Zeroizing<Vec<f32>>,
    totals: Option<channel_comparison::Totals>,
}

impl Prefix {
    fn extend(&mut self, mut stamp: FrameOrigin) -> bool {
        if self.last.index.checked_add(1) != Some(stamp.index)
            || !stamp.bound.accepts(self.last.bound)
            || !stamp.bound.same_clock(self.first)
        {
            return false;
        }
        let channels = stamp.channels.take();
        self.totals = self.totals.and_then(|t| t.append(channels?, FRAME_SAMPLES));
        self.first.source_bound_ms = self.first.source_bound_ms.min(stamp.bound.source_bound_ms);
        self.last = stamp;
        true
    }

    fn history(&self, next: FrameOrigin) -> Option<usize> {
        let frames = next.index.checked_sub(self.first_index)?;
        (frames <= 2).then_some(frames as usize)
    }
}

impl Boundary {
    pub(super) fn clear(&mut self) {
        self.0 = None;
    }

    // Only non-trigger frames. A missing stamp, veto or interrupted onset
    // spends the opportunity. Do not re-arm within an existing claim.
    pub(super) fn step(&mut self, frame: Option<Observation>, below: bool) {
        let Some(o) = frame else { return self.clear() };
        let keep = match &mut self.0 {
            None => return,
            Some(State::Listening { deadline, tail }) => {
                if !below {
                    false
                } else if o.quiet() && tail.is_empty() {
                    true
                } else if o.origin.index >= deadline.saturating_sub(1)
                    && o.origin.index <= *deadline
                    && o.strong()
                    && tail.len() < 2
                {
                    tail.push(o.origin);
                    true
                } else {
                    false
                }
            }
            Some(State::Waiting(p)) => {
                below && o.strong() && p.history(o.origin) == Some(1) && p.extend(o.origin)
            }
            Some(State::Joined(p)) => p.extend(o.origin),
        };
        if !keep {
            self.clear();
        }
    }

    pub(super) fn begin(
        &mut self,
        frame: Option<Observation>,
        claim: &WakeClaim,
        clip: &Recording,
        history: usize,
        quiet_history: bool,
    ) {
        let prior = self.0.take();
        let Some(o) = frame else { return };
        if !eligible(clip) {
            return;
        }
        if let Some(State::Waiting(mut p)) = prior
            && o.strong()
            && p.adjacent.permits(claim)
            && p.history(o.origin) == Some(history + p.pcm.len() / FRAME_SAMPLES)
            && p.extend(o.origin)
        {
            self.0 = Some(State::Joined(p));
        } else if quiet_history
            && o.quiet()
            && let Some(deadline) = o.origin.index.checked_add(32)
        {
            self.0 = Some(State::Listening {
                deadline,
                tail: Vec::new(),
            });
        }
    }

    pub(super) fn rejected(
        &mut self,
        decision: EndpointDecision,
        claim: &WakeClaim,
        clip: &Recording,
    ) {
        let Some(State::Listening { deadline, tail }) = self.0.take() else {
            return;
        };
        if decision != EndpointDecision::NoSpeech || !eligible(clip) {
            return;
        }
        let Some((_, last)) = clip.sample_span else {
            return;
        };
        let Some(mut first) = tail.first().copied() else {
            return;
        };
        let n = tail.len() * FRAME_SAMPLES;
        if last.index != deadline
            || tail.last().map(|x| x.index) != Some(last.index)
            || !clip.samples.len().is_multiple_of(FRAME_SAMPLES)
            || clip.samples.len() < n
        {
            return;
        }
        let Some(adjacent) = claim.isolated_successor() else {
            return;
        };
        let totals = first
            .channels
            .take()
            .and_then(|s| channel_comparison::Totals::default().append(s, FRAME_SAMPLES));
        let mut p = Box::new(Prefix {
            adjacent,
            first: first.bound,
            first_index: first.index,
            last: first,
            totals,
            pcm: Zeroizing::new(clip.samples[clip.samples.len() - n..].to_vec()),
        });
        if tail.into_iter().skip(1).all(|stamp| p.extend(stamp)) {
            self.0 = Some(State::Waiting(p));
        }
    }

    // After selection only. Keep the acoustic evidence and endpoint equal
    // even if a peer appears while the second command is in flight.
    pub(super) fn selected(&mut self, clip: &mut Recording) {
        let Some(State::Joined(p)) = self.0.take() else {
            return;
        };
        let Some((_, last)) = clip.sample_span else {
            return;
        };
        let frames = (clip.samples.len() + p.pcm.len()) / FRAME_SAMPLES;
        if !eligible(clip)
            || !clip.uncontested_wake
            || clip.ambiguous_source
            || !clip.samples.len().is_multiple_of(FRAME_SAMPLES)
            || last.index != p.last.index
            || p.first_index.checked_add(frames as u64 - 1) != Some(last.index)
            || !last.bound.same_clock(p.first)
        {
            return;
        }
        clip.samples.reserve(p.pcm.len());
        clip.samples.splice(..0, p.pcm.iter().copied());
        clip.onset_samples = p.pcm.len();
        clip.sample_span = Some((p.first, last));
        clip.channels = clip.channels.and(p.totals);
    }
}

fn eligible(clip: &Recording) -> bool {
    clip.kind == UtteranceKind::Command
        && !clip.leading_speech_cut
        && clip.follow_up_of.is_none()
        && clip.onset_samples == 0
        && clip.sample_span.is_some()
}
