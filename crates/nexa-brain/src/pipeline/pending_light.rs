//! One synchronous submission boundary per already admitted local switch.
//! A read-only successor may take the speaker while the original turn
//! waits for playback cancellation. It never receives a way to send an action.

use nexa_ha::EffectIntent;
use nexa_llm::CancellationToken;
use nexa_proto::v1::AudioUtterance;
use std::{
    fmt,
    sync::{Arc, Mutex},
};
use tonic::Status;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy)]
pub(super) struct Stamp {
    generation: u64,
    epoch: u64,
    captured_ms: u64,
}

impl Stamp {
    pub(super) fn of(u: &AudioUtterance, generation: u64) -> Self {
        Self {
            generation,
            epoch: u.capture_epoch,
            captured_ms: u.captured_at_unix_ms,
        }
    }

    fn follows(self, old: Self) -> bool {
        self.generation == old.generation
            && self.epoch == old.epoch
            && old.captured_ms != 0
            && self.captured_ms > old.captured_ms
    }

    fn current(self, generation: u64, now: u64) -> bool {
        self.generation == generation
            && self.captured_ms != 0
            && now
                .checked_sub(self.captured_ms)
                .is_some_and(|age| age < super::dispatch::RECOVERY_MAX_AGE_MS)
    }
}

pub(super) enum Arrival {
    Other,
    Read(Stamp),
    Switch(Stamp, EffectIntent),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Open,
    YieldSpeaker,
    Submitted,
    Closed,
}

pub(super) enum Handoff {
    BeforeSubmission,
    AfterSubmission,
}

pub(super) struct PendingLight {
    owner: String,
    stop_owner: CancellationToken,
    action: EffectIntent,
    stamp: Stamp,
    phase: Mutex<Phase>,
    settled: CancellationToken,
    observed: CancellationToken,
}

impl fmt::Debug for PendingLight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingLight").finish_non_exhaustive()
    }
}

impl PendingLight {
    pub(super) fn new(
        id: &str,
        cancel: &CancellationToken,
        stamp: Stamp,
        action: EffectIntent,
    ) -> Arc<Self> {
        Arc::new(Self {
            owner: id.to_owned(),
            stop_owner: cancel.clone(),
            action,
            stamp,
            phase: Mutex::new(Phase::Open),
            settled: CancellationToken::new(),
            observed: CancellationToken::new(),
        })
    }

    pub(super) fn owns(&self, id: &str) -> bool {
        self.owner == id
    }

    /// Keep only a wait handle on the successor. No transfer across a
    /// resubscription, a capture epoch change or an unordered backlog.
    pub(super) fn yield_to(&self, next: Stamp) -> Option<Handoff> {
        let mut phase = self.phase.lock().ok()?;
        if !next.follows(self.stamp) {
            return None;
        }
        if *phase == Phase::Submitted {
            return Some(Handoff::AfterSubmission);
        }
        if *phase == Phase::Closed || self.stop_owner.is_cancelled() {
            return None;
        }
        *phase = Phase::YieldSpeaker;
        Some(Handoff::BeforeSubmission)
    }

    pub(super) async fn wait(&self, needs_state: bool) {
        self.settled.cancelled().await;
        // A clock query can proceed at enqueue time. A query about
        // this lamp must see the same result as the receipt observer.
        if needs_state && self.phase.lock().is_ok_and(|p| *p == Phase::Submitted) {
            self.observed.cancelled().await;
        }
    }

    /// Compare *both* readings literally when present. A no-change notice
    /// alone is not a target. The room slot has already been selected.
    pub(super) fn withdraw(&self, u: &AudioUtterance, generation: u64, text: &str) -> bool {
        Stamp::of(u, generation).follows(self.stamp)
            && super::withdrawal::matches(
                text,
                &u.parakeet_shadow_text,
                &u.room_id,
                &self.action.operation,
            )
            && self.abandon()
    }

    pub(super) fn abandon(&self) -> bool {
        self.close(true)
    }

    /// Resolution or authorization can fail before send(). Never make a
    /// successor wait for the original turn's denial to finish speaking.
    pub(super) fn finish_without_send(&self) {
        self.close(false);
    }

    fn close(&self, force_stop: bool) -> bool {
        let mut phase = self
            .phase
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*phase, Phase::Closed | Phase::Submitted) {
            drop(phase);
            self.settled.cancel();
            return false;
        }
        let quiet = force_stop || *phase == Phase::YieldSpeaker;
        *phase = Phase::Closed;
        drop(phase);
        if quiet {
            self.stop_owner.cancel();
        }
        self.settled.cancel();
        true
    }

    /// The only closure used here checks the normal grants and submits
    /// synchronously. No mutex survives a yield, HTTP or receipt wait.
    pub(super) fn send<T>(
        &self,
        owner: &str,
        action: &EffectIntent,
        generation: u64,
        now: u64,
        submit: impl FnOnce(CancellationToken) -> Result<T, Status>,
    ) -> Result<T, Status> {
        let mut phase = self
            .phase
            .lock()
            .map_err(|_| Status::unavailable("switch state unavailable"))?;
        if !matches!(*phase, Phase::Open | Phase::YieldSpeaker)
            || !self.owns(owner)
            || self.stop_owner.is_cancelled()
        {
            return Err(Status::cancelled("switch no longer pending"));
        }
        let _settled = self.settled.clone().drop_guard();
        let quiet = *phase == Phase::YieldSpeaker;
        *phase = Phase::Closed;
        let result = if quiet && !self.stamp.current(generation, now) {
            Err(Status::failed_precondition("switch capture expired"))
        } else if self.action == *action {
            submit(self.observed.clone())
        } else {
            Err(Status::failed_precondition("switch destination changed"))
        };
        if result.is_ok() {
            *phase = Phase::Submitted;
        }
        drop(phase);
        if quiet {
            self.stop_owner.cancel();
        }
        result
    }
}
