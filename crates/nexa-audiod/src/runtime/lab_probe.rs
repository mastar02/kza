//! One opportunity by default. Run alongside the ordinary capture
//! without taking a claim, changing its history or feeding it probe scores.
//! Only the RA1 synthetic replay can request a second, independent attempt.
use super::*;
use crate::command_tail::{FRAMES, Monitor};

mod rearm;
mod stages;
pub use rearm::LabProbeRearm;
use stages::Failure;
pub use stages::LabPulseStages;

const PROBE_MIN: f32 = 0.90;

pub(super) struct Frame<'a> {
    pub available: bool,
    pub room_id: &'a str,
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

pub(super) struct Probe(Stage, Option<rearm::Wait>, Option<Arc<LabPulseStages>>);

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
            None,
        )
    }

    /// Attach at construction for a single opportunity, never for RA1.
    pub(super) fn observe_stages(&mut self, stages: Arc<LabPulseStages>) {
        if self.1.is_none() {
            self.2 = Some(stages);
        }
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
        if let Some(stages) = &self.2 {
            stages.enqueue(frame);
        }
    }

    /// Transport loss, frozen input and demand changes end the experiment.
    pub(super) fn veto(&mut self) {
        if !matches!(self.0, Stage::Stopped)
            && let Some(stages) = &self.2
        {
            stages.stop(None, Failure::ExternalVeto);
        }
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
        let report = self.2.as_deref();
        if let Some(stages) = report {
            stages.input(&f);
        }
        if matches!(self.0, Stage::Stopped) {
            return None;
        }
        let stage = std::mem::replace(&mut self.0, Stage::Stopped);
        let reject = |reason| {
            if let Some(stages) = report {
                stages.stop(f.origin.map(|o| o.index), reason);
            }
            None
        };
        let Some(origin) = f.origin else {
            return reject(Failure::MissingOrigin);
        };
        let Some(score) = f.score else {
            return reject(Failure::MissingScore);
        };
        if !f.available {
            // Availability folds several upstream vetoes. A simultaneous
            // primary crossing does not identify which veto won.
            return reject(if (0.40..=1.0).contains(&f.primary) {
                Failure::UnavailablePrimary
            } else {
                Failure::Unavailable
            });
        }
        let Some(bank) = f.bank else {
            return reject(Failure::MissingBank);
        };
        if !(0.0..0.55).contains(&bank) {
            return reject(if (0.55..=1.0).contains(&bank) {
                Failure::Bank
            } else {
                Failure::InvalidBank
            });
        }
        if !(0.0..=1.0).contains(&score) {
            return reject(Failure::InvalidScore);
        }
        if !(0.0..=1.0).contains(&f.speech) || !f.rms.is_finite() || f.rms < 0. {
            return reject(Failure::InvalidSignal);
        }
        self.0 = match stage {
            Stage::Looking(mut timer) => {
                let fresh = timer.pending.is_none();
                if fresh && score < PROBE_MIN {
                    Stage::Looking(timer)
                } else if let Some(best) = timer.update(true, Some(score), PROBE_MIN, f.history) {
                    if let Some(stages) = report {
                        stages.expire(origin.index);
                    }
                    // First clock index is 1. Require actual margin on the left.
                    if origin.index <= WAKE_LOOKBACK_FRAMES as u64 + 1 {
                        return reject(Failure::LeftMargin);
                    }
                    let onset = timer.fresh_prefix_start(f.history, f.floor) == Some(0);
                    if let Some(stages) = report {
                        stages.onset(onset);
                    }
                    if !onset {
                        return reject(Failure::OnsetRejected);
                    }
                    if !f.guard.permits_secondary(f.observed.at, best) {
                        return reject(Failure::Pressure);
                    }
                    match f.start(best, origin, report) {
                        Ok(clip) => Stage::Listening(Box::new(clip)),
                        Err(reason) => return reject(reason),
                    }
                } else if let Some((delay, _)) = timer.pending {
                    if fresh && let Some(stages) = report {
                        stages.arm(origin.index, delay, f.history);
                    }
                    Stage::Looking(timer)
                } else {
                    // Even a crossing too early for VAD spends the opportunity.
                    return reject(Failure::NoPriorVote);
                }
            }
            Stage::Listening(mut clip) => {
                let (endpoint, rec) = clip.as_mut();
                let duration = frame_duration(FRAME_SAMPLES);
                if !current(rec) {
                    return reject(Failure::StaleProof);
                }
                if endpoint.remaining() < duration {
                    return reject(Failure::Budget);
                }
                rec.append_stamped(f.samples, Some(origin));
                if rec.sample_span.is_none() {
                    return reject(Failure::InvalidSpan);
                }
                let Some(proof) = rec.quiet_proof.as_mut() else {
                    return reject(Failure::StaleProof);
                };
                proof.extend_capture(f.time);
                let d = endpoint.observe(f.rms, Some(f.speech), duration);
                if d != EndpointDecision::Listening
                    && let Some(stages) = report
                {
                    stages.decide(origin.index, d, endpoint.telemetry().voice_ms);
                }
                if d == EndpointDecision::Listening {
                    Stage::Listening(clip)
                } else if d.dispatches() {
                    rec.endpoint = Some(endpoint.telemetry());
                    f.tails.begin(rec.id);
                    Stage::Closing(FRAMES, origin.bound, Box::new(clip.1))
                } else {
                    return reject(match d {
                        EndpointDecision::NoSpeech => Failure::NoSpeech,
                        EndpointDecision::IncompleteAtMax => Failure::IncompleteAtMax,
                        _ => Failure::Unknown,
                    });
                }
            }
            Stage::Closing(left, previous, mut rec) => {
                let Some((_, last)) = rec.sample_span else {
                    return reject(Failure::InvalidSpan);
                };
                let elapsed = u64::from(FRAMES - left + 1);
                if !current(&rec) {
                    return reject(Failure::StaleProof);
                }
                if last.index.checked_add(elapsed) != Some(origin.index)
                    || !origin.bound.accepts(previous)
                    || !origin.bound.same_clock(last.bound)
                {
                    return reject(Failure::TailClock);
                }
                if left == 1 {
                    let quiet = f.tails.lab_quiet(rec.id);
                    if let Some(stages) = report {
                        stages.tail(quiet);
                    }
                    if !quiet {
                        return reject(Failure::TailUnproven);
                    }
                    let permit = Arc::new(());
                    rec.lab_permit = Some(Arc::downgrade(&permit));
                    self.track(&mut rec);
                    self.0 = Stage::Submitted(permit);
                    if let Some(stages) = report {
                        stages.submit(origin.index);
                    }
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
    fn start(
        &self,
        score: f32,
        origin: FrameOrigin,
        report: Option<&LabPulseStages>,
    ) -> Result<(PostWakeEndpoint, Recording), Failure> {
        let kept = self.history.len();
        let nominal = frame_duration((kept + 1) * FRAME_SAMPLES);
        let first = self
            .history
            .iter()
            .filter_map(|(_, _, s)| s.map(|v| v.bound.source_bound_ms))
            .min()
            .ok_or(Failure::HistoryClock)?;
        let buffered = Duration::from_millis(
            self.observed
                .unix_ms
                .checked_sub(first)
                .ok_or(Failure::HistoryClock)?,
        );
        let proof = self
            .arbiter
            .quiet_proof_for(Some(self.room_id), self.observed.at, nominal.max(buffered))
            .ok_or(Failure::NoQuietProof)?;
        let mut rec = Recording::new(UtteranceKind::MultiRateWake, score);
        rec.secondary_prefix(self.prefix, kept, origin.index, None);
        if rec.leading_speech_cut {
            return Err(Failure::LeadingCut);
        }
        rec.quiet_proof = Some(proof.with_capture(self.time));
        rec.onset_samples = kept.saturating_sub(WAKE_PREROLL_FRAMES) * FRAME_SAMPLES;
        for (prior, _, stamp) in self.history {
            rec.append_stamped(prior, *stamp);
        }
        rec.append_stamped(self.samples, Some(origin));
        rec.sample_span.ok_or(Failure::InvalidSpan)?;
        let voiced = self
            .history
            .iter()
            .rev()
            .take(WAKE_PREROLL_FRAMES)
            .filter(|(_, v, _)| *v)
            .count();
        let endpoint =
            PostWakeEndpoint::with_preroll_speech(self.floor, voiced >= PREROLL_MIN_VOICED_FRAMES);
        if let Some(stages) = report {
            stages.open(origin.index, voiced);
        }
        Ok((endpoint, rec))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod rearm_tests;
