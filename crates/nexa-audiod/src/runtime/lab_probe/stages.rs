//! HX895. One writer, one synthetic opportunity, read only after capture joins.
//! No frame buffers, clocks, utterance identifiers or references to permits.
use super::{EndpointDecision, Frame, PROBE_MIN, PrerollFrame};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

// The enum and its closed wire vocabulary have the same order. Zero in
// the atomic means that no rejection was observed.
macro_rules! failures {
    ($($name:ident => $label:literal),+ $(,)?) => {
        #[repr(u8)]
        pub(super) enum Failure { $($name),+ }
        const LABELS: &[&str] = &[$($label),+];
    }
}

failures! {
    Unknown => "unknown",
    ExternalVeto => "external_veto",
    MissingOrigin => "missing_origin",
    MissingScore => "missing_score",
    UnavailablePrimary => "unavailable_primary",
    Unavailable => "unavailable",
    MissingBank => "missing_bank",
    InvalidBank => "invalid_bank",
    Bank => "bank",
    InvalidScore => "invalid_score",
    InvalidSignal => "invalid_signal",
    NoPriorVote => "no_prior_vote",
    LeftMargin => "left_margin",
    OnsetRejected => "onset_rejected",
    Pressure => "pressure",
    HistoryClock => "history_clock",
    NoQuietProof => "no_quiet_proof",
    LeadingCut => "leading_cut",
    InvalidSpan => "invalid_span",
    StaleProof => "stale_proof",
    Budget => "budget",
    NoSpeech => "no_speech",
    IncompleteAtMax => "incomplete_at_max",
    TailClock => "tail_clock",
    TailUnproven => "tail_unproven",
}

/// Capture side only. Each stamped position is a one-based count of frames
/// consumed, including that frame. Missing stamps are never interpolated.
#[derive(Default, Debug)]
pub struct LabPulseStages {
    pulse: AtomicU64,
    prior: AtomicU64,
    armed: AtomicU64,
    due: AtomicU64,
    expired: AtomicU64,
    onset: AtomicU8,
    opened: AtomicU64,
    preroll_votes: AtomicU64,
    decision_at: AtomicU64,
    endpoint: AtomicU8,
    tail: AtomicU8,
    voice_ms: AtomicU64,
    submitted: AtomicU64,
    enqueued: AtomicU64,
    failure: AtomicU8,
    failed_at: AtomicU64,
}

fn tick(index: &AtomicU64) -> Option<u64> {
    let at = index.load(Relaxed);
    (at != 0).then_some(at)
}

impl LabPulseStages {
    /// The input can pulse even after the first opportunity was spent.
    pub(super) fn input(&self, f: &Frame<'_>) {
        if f.score.is_some_and(|s| (PROBE_MIN..=1.).contains(&s))
            && tick(&self.pulse).is_none()
            && let Some(origin) = f.origin
        {
            self.pulse.store(origin.index, Relaxed);
        }
    }

    pub(super) fn arm(&self, at: u64, delay: u8, history: &VecDeque<PrerollFrame>) {
        // Only a fresh, single-opportunity timer is observed. Use the
        // first voted frame's own stamp even if an earlier stamp is absent.
        if let Some((_, _, Some(first))) = history.iter().find(|(_, voted, _)| *voted) {
            self.prior.store(first.index, Relaxed);
        }
        self.armed.store(at, Relaxed);
        if let Some(due) = at.checked_add(u64::from(delay)) {
            self.due.store(due, Relaxed);
        }
    }

    pub(super) fn expire(&self, at: u64) {
        self.expired.store(at, Relaxed);
    }

    pub(super) fn onset(&self, valid: bool) {
        self.onset.store(1 + u8::from(valid), Relaxed);
    }

    pub(super) fn open(&self, at: u64, votes: usize) {
        self.opened.store(at, Relaxed);
        self.preroll_votes.store(votes as u64, Relaxed);
    }

    pub(super) fn decide(&self, at: u64, d: EndpointDecision, voice_ms: u64) {
        self.endpoint.store(
            match d {
                EndpointDecision::Listening => 0,
                EndpointDecision::Complete => 1,
                EndpointDecision::NoSpeech => 2,
                EndpointDecision::IncompleteAtMax => 3,
            },
            Relaxed,
        );
        self.decision_at.store(at, Relaxed);
        self.voice_ms.store(voice_ms, Relaxed);
    }

    pub(super) fn tail(&self, quiet: bool) {
        self.tail.store(1 + u8::from(quiet), Relaxed);
    }

    pub(super) fn submit(&self, at: u64) {
        self.submitted.store(at, Relaxed);
    }

    pub(super) fn enqueue(&self, at: u64) {
        self.enqueued.store(at, Relaxed);
    }

    pub(super) fn stop(&self, at: Option<u64>, reason: Failure) {
        self.failed_at.store(at.unwrap_or(0), Relaxed);
        self.failure.store(reason as u8 + 1, Relaxed);
    }

    /// After join, an unresolved attempt is unknown. Submission proves
    /// quiet, never delivery. Only an explicit stop after submission is a
    /// revocation here. Dropping the probe at shutdown is not one.
    #[must_use]
    pub fn snapshot(&self) -> serde_json::Value {
        let opened = tick(&self.opened);
        let decision_at = tick(&self.decision_at);
        let submitted = tick(&self.submitted);
        let enqueued = tick(&self.enqueued);
        let failed_at = tick(&self.failed_at);
        let reason = self
            .failure
            .load(Relaxed)
            .checked_sub(1)
            .map(|i| LABELS[i as usize]);
        let (terminal, terminal_at) = if enqueued.is_some() {
            ("enqueued", enqueued)
        } else if submitted.is_some() {
            ("submitted", submitted)
        } else {
            (reason.unwrap_or("unknown"), failed_at)
        };
        let endpoint = match self.endpoint.load(Relaxed) {
            1 => Some("complete"),
            2 => Some("no_speech"),
            3 => Some("incomplete_at_max"),
            _ => None,
        };
        let tail = match self.tail.load(Relaxed) {
            1 => Some("unproven"),
            2 => Some("quiet"),
            _ => None,
        };
        serde_json::json!({
            "pulse": tick(&self.pulse),
            "prior": tick(&self.prior),
            "armed": tick(&self.armed),
            "due": tick(&self.due),
            "expired": tick(&self.expired),
            "onset": self.onset.load(Relaxed).checked_sub(1).map(|v| v == 1),
            "opened": opened,
            "preroll_votes": opened.map(|_| self.preroll_votes.load(Relaxed)),
            "decision_at": decision_at,
            "endpoint": endpoint,
            "voice_ms": decision_at.map(|_| self.voice_ms.load(Relaxed)),
            "tail": tail,
            "submitted": submitted,
            "enqueued": enqueued,
            "terminal": terminal,
            "terminal_at": terminal_at,
            "revocation": submitted.and(reason),
            "revoked_at": submitted.and(failed_at),
        })
    }
}
