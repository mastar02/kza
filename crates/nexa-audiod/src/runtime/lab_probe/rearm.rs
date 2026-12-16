//! RA1. Observe the live prefix in place. Never take a claim, advance the
//! ordinary guard, forget a veto or save a score for a later crossing.
use super::*;
use crate::ambient_guard::GuardState;

const QUIET: usize = 24;
const _: () = assert!(QUIET == WAKE_LOOKBACK_FRAMES);

/// One synthetic wave. A queue admission is not a publication.
#[derive(Debug, Default)]
pub struct LabProbeRearm {
    armed: AtomicU64,
    enqueued: AtomicU64,
}

impl LabProbeRearm {
    /// One-based frame indices. Read once after joining the synthetic worker.
    #[must_use]
    pub fn frames(&self) -> [Option<u64>; 2] {
        [&self.armed, &self.enqueued].map(|n| {
            let index = n.load(Ordering::Relaxed);
            (index != 0).then_some(index)
        })
    }
}

pub(super) enum Next {
    Abort,
    Stop,
    Keep,
    Arm,
}

pub(super) struct Wait {
    report: Arc<LabProbeRearm>,
    // Independent of the revocable permit. Revoking an earlier verification
    // does not release the recording that can still be in a blocking worker.
    outstanding: Arc<()>,
    last: Option<(u64, AmbientStamp)>,
    previous_voice: bool,
    heard: bool,
    quiet: usize,
    used: bool,
}

impl Wait {
    pub(super) fn new(report: Arc<LabProbeRearm>) -> Self {
        Self {
            report,
            outstanding: Arc::new(()),
            last: None,
            previous_voice: false,
            heard: false,
            quiet: 0,
            used: false,
        }
    }

    pub(super) fn track(&self, rec: &mut Recording) {
        rec.lab_outstanding = Some(Arc::clone(&self.outstanding));
    }

    pub(super) fn enqueued(&self, frame: u64) {
        if self.used {
            self.report.enqueued.store(frame, Ordering::Relaxed);
        }
    }

    pub(super) fn observe(&mut self, stage: &Stage, f: &Frame<'_>) -> Next {
        let (Some(origin), Some(bank), Some(score)) = (f.origin, f.bank, f.score) else {
            return Next::Abort;
        };
        let continuous = match self.last {
            None => origin.index == 1,
            Some((index, stamp)) => {
                index.checked_add(1) == Some(origin.index) && origin.bound.accepts(stamp)
            }
        };
        if !continuous
            || !f.observed.accepts(origin.bound)
            || ![f.primary, bank, score, f.speech]
                .into_iter()
                .all(|v| (0.0..=1.).contains(&v))
            || !f.rms.is_finite()
            || f.rms < 0.
            || !f.floor.is_finite()
            || f.floor < 0.
        {
            return Next::Abort;
        }
        self.last = Some((origin.index, origin.bound));
        let voice = f.speech >= PREROLL_VAD_THRESHOLD && f.rms >= 0.002;
        self.heard |= voice && self.previous_voice;
        self.previous_voice = voice;

        if !f.available
            || f.primary >= 0.40
            || bank >= 0.55
            || f.bank_pending
            || (self.used && f.rms == 0.)
        {
            self.quiet = 0;
            return Next::Stop;
        }
        if self.used || !matches!(stage, Stage::Stopped | Stage::Submitted(_)) {
            return Next::Keep;
        }
        if !self.heard
            || Arc::strong_count(&self.outstanding) != 1
            || matches!(stage, Stage::Submitted(p) if Arc::weak_count(p) != 0)
            || f.guard.observed_state(f.observed.at) != GuardState::Normal
        {
            self.quiet = 0;
            return Next::Keep;
        }
        // The history excludes the frame under inference. A just-completed
        // run of 24 quiet frames cannot donate a score to the new timer.
        if self.quiet == QUIET
            && f.rms > 0.
            && quiet_prefix(f.history, origin)
            && f.arbiter
                .quiet_proof(f.observed.at, frame_duration(QUIET * FRAME_SAMPLES))
                .is_some()
        {
            self.used = true;
            self.report.armed.store(origin.index, Ordering::Relaxed);
            return Next::Arm;
        }
        self.quiet = if score < 0.55 && f.speech < 0.20 && quiet_level(f.rms) {
            (self.quiet + 1).min(QUIET)
        } else {
            0
        };
        Next::Keep
    }
}

fn quiet_level(rms: f32) -> bool {
    rms > 0. && rms < 0.002
}

fn quiet_prefix(history: &VecDeque<PrerollFrame>, origin: FrameOrigin) -> bool {
    history.len() == QUIET
        && continuous_prefix(history, 0)
        && history
            .front()
            .and_then(|(_, _, s)| *s)
            .is_some_and(|first| {
                first.index.checked_add(QUIET as u64) == Some(origin.index)
                    && origin.bound.same_clock(first.bound)
            })
        && history
            .iter()
            .all(|(pcm, voiced, _)| !voiced && quiet_level(frame_rms(pcm)))
}
