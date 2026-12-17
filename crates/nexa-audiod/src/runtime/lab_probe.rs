//! One opportunity by default. Run alongside the ordinary capture
//! without taking a claim, changing its history or feeding it probe scores.
//! Only the RA1 synthetic replay can request a second, independent attempt.
use super::*;
use crate::command_tail::{FRAMES, Monitor};

mod rearm;
pub use rearm::LabProbeRearm;

const PROBE_MIN: f32 = 0.90;

pub(super) struct Frame<'a> {
    pub available: bool,
    pub primary: f32,
    pub bank_pending: bool,
    pub bank: Option<f32>,
    pub score: Option<f32>,
    pub samples: &'a [f32; FRAME_SAMPLES],
    pub speech: f32,
    pub rms: f32,
    pub floor: f32,
    pub history: &'a VecDeque<PrerollFrame>,
    pub prefix: PrefixGuard,
    pub origin: Option<FrameOrigin>,
    pub observed: AmbientStamp,
    pub time: FrameTime,
    pub arbiter: &'a WakeArbiter,
    pub guard: &'a AmbientGuard,
    pub tails: &'a Monitor<'a>,
}

enum Stage {
    Looking(SecondaryWake),
    Listening(Box<(PostWakeEndpoint, Recording)>),
    Closing(u8, AmbientStamp, Box<Recording>),
    // The only strong reference. A later ordinary crossing, discontinuity
    // or end of capture cancels an outstanding verification.
    Submitted(Arc<()>),
    Stopped,
}

pub(super) struct Probe(Stage, Option<rearm::Wait>);

impl Default for Probe {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Probe {
    pub(super) fn new(report: Option<Arc<LabProbeRearm>>) -> Self {
        Self(
            Stage::Looking(SecondaryWake::default()),
            report.map(rearm::Wait::new),
        )
    }

    pub(super) fn track(&self, rec: &mut Recording) {
        if let Some(wait) = &self.1 {
            wait.track(rec);
        }
    }

    pub(super) fn enqueued(&self, frame: u64) {
        if let Some(wait) = &self.1 {
            wait.enqueued(frame);
        }
    }

    /// Transport loss, frozen input and demand changes end the experiment.
    pub(super) fn veto(&mut self) {
        self.0 = Stage::Stopped;
        self.1 = None;
    }

    /// Call after the shared tail observer and before primary/secondary routing.
    /// A missing or simultaneous frame takes precedence even at the last tick.
    pub(super) fn step(&mut self, f: Frame<'_>) -> Option<Recording> {
        if let Some(wait) = &mut self.1 {
            match wait.observe(&self.0, &f) {
                rearm::Next::Abort => self.veto(),
                rearm::Next::Stop => self.0 = Stage::Stopped,
                rearm::Next::Keep => (),
                rearm::Next::Arm => self.0 = Stage::Looking(SecondaryWake::default()),
            }
        }
        if matches!(self.0, Stage::Stopped) {
            return None;
        }
        let stage = std::mem::replace(&mut self.0, Stage::Stopped);
        let origin = f.origin?;
        let score = f.score?;
        if !f.available
            || !(0.0..0.55).contains(&f.bank?)
            || !(0.0..=1.0).contains(&score)
            || !(0.0..=1.0).contains(&f.speech)
            || !f.rms.is_finite()
            || f.rms < 0.
        {
            return None;
        }
        self.0 = match stage {
            Stage::Looking(mut timer) => {
                if timer.pending.is_none() && score < PROBE_MIN {
                    Stage::Looking(timer)
                } else if let Some(best) = timer.update(true, Some(score), PROBE_MIN, f.history) {
                    // First clock index is 1. Require actual margin on the left.
                    if origin.index <= WAKE_LOOKBACK_FRAMES as u64 + 1
                        || timer.fresh_prefix_start(f.history, f.floor) != Some(0)
                        || !f.guard.permits_secondary(f.observed.at, best)
                    {
                        return None;
                    }
                    Stage::Listening(Box::new(f.start(best, origin)?))
                } else if timer.pending.is_some() {
                    Stage::Looking(timer)
                } else {
                    // Even a crossing too early for VAD spends the opportunity.
                    return None;
                }
            }
            Stage::Listening(mut clip) => {
                let (endpoint, rec) = clip.as_mut();
                let duration = frame_duration(FRAME_SAMPLES);
                if !current(rec) || endpoint.remaining() < duration {
                    return None;
                }
                rec.append_stamped(f.samples, Some(origin));
                rec.sample_span?;
                rec.quiet_proof.as_mut()?.extend_capture(f.time);
                let d = endpoint.observe(f.rms, Some(f.speech), duration);
                if d == EndpointDecision::Listening {
                    Stage::Listening(clip)
                } else if d.dispatches() {
                    rec.endpoint = Some(endpoint.telemetry());
                    f.tails.begin(rec.id);
                    Stage::Closing(FRAMES, origin.bound, Box::new(clip.1))
                } else {
                    return None;
                }
            }
            Stage::Closing(left, previous, mut rec) => {
                let (_, last) = rec.sample_span?;
                let elapsed = u64::from(FRAMES - left + 1);
                if !current(&rec)
                    || last.index.checked_add(elapsed) != Some(origin.index)
                    || !origin.bound.accepts(previous)
                    || !origin.bound.same_clock(last.bound)
                {
                    return None;
                }
                if left == 1 {
                    if !f.tails.lab_quiet(rec.id) {
                        return None;
                    }
                    let permit = Arc::new(());
                    rec.lab_permit = Some(Arc::downgrade(&permit));
                    self.track(&mut rec);
                    self.0 = Stage::Submitted(permit);
                    return Some(*rec);
                }
                Stage::Closing(left - 1, origin.bound, rec)
            }
            Stage::Submitted(permit) => Stage::Submitted(permit),
            Stage::Stopped => unreachable!(),
        };
        None
    }
}

fn current(rec: &Recording) -> bool {
    rec.quiet_proof
        .as_ref()
        .is_some_and(crate::arbiter::QuietProof::current)
}

impl Frame<'_> {
    fn start(&self, score: f32, origin: FrameOrigin) -> Option<(PostWakeEndpoint, Recording)> {
        let kept = self.history.len();
        let nominal = frame_duration((kept + 1) * FRAME_SAMPLES);
        let first = self
            .history
            .iter()
            .filter_map(|(_, _, s)| s.map(|v| v.bound.source_bound_ms))
            .min()?;
        let buffered = Duration::from_millis(self.observed.unix_ms.checked_sub(first)?);
        let proof = self
            .arbiter
            .quiet_proof(self.observed.at, nominal.max(buffered))?;
        let mut rec = Recording::new(UtteranceKind::MultiRateWake, score);
        rec.secondary_prefix(self.prefix, kept, origin.index, None);
        if rec.leading_speech_cut {
            return None;
        }
        rec.quiet_proof = Some(proof.with_capture(self.time));
        rec.onset_samples = kept.saturating_sub(WAKE_PREROLL_FRAMES) * FRAME_SAMPLES;
        for (prior, _, stamp) in self.history {
            rec.append_stamped(prior, *stamp);
        }
        rec.append_stamped(self.samples, Some(origin));
        rec.sample_span?;
        let voiced = self
            .history
            .iter()
            .rev()
            .take(WAKE_PREROLL_FRAMES)
            .filter(|(_, v, _)| *v)
            .count();
        let endpoint =
            PostWakeEndpoint::with_preroll_speech(self.floor, voiced >= PREROLL_MIN_VOICED_FRAMES);
        Some((endpoint, rec))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod rearm_tests;
