//! One synchronous submission boundary per already admitted local switch.
//! A read-only successor may take the speaker while the original turn
//! waits for playback cancellation. It never receives a way to send an action.

use nexa_ha::EffectIntent;
use nexa_llm::CancellationToken;
use nexa_proto::v1::AudioUtterance;
use std::sync::{Arc, Mutex};
use tonic::Status;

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
    Closed,
}

#[derive(Debug)]
pub(super) struct PendingLight {
    owner: String,
    stop_owner: CancellationToken,
    action: EffectIntent,
    stamp: Stamp,
    phase: Mutex<Phase>,
    settled: CancellationToken,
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
        })
    }

    pub(super) fn owns(&self, id: &str) -> bool {
        self.owner == id
    }

    /// Keep only a wait handle on the successor. No transfer across a
    /// resubscription, a capture epoch change or an unordered backlog.
    pub(super) fn yield_to(&self, next: Stamp) -> bool {
        let Ok(mut phase) = self.phase.lock() else {
            return false;
        };
        if *phase == Phase::Closed || self.stop_owner.is_cancelled() || !next.follows(self.stamp) {
            return false;
        }
        *phase = Phase::YieldSpeaker;
        true
    }

    pub(super) async fn wait(&self) {
        self.settled.cancelled().await;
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
        let mut phase = self
            .phase
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *phase == Phase::Closed {
            return false;
        }
        *phase = Phase::Closed;
        drop(phase);
        self.stop_owner.cancel();
        self.settled.cancel();
        true
    }

    /// The only closure used here checks the normal grants and submits
    /// synchronously. No mutex survives a yield, HTTP or receipt wait.
    pub(super) fn send<T>(
        &self,
        owner: &str,
        action: &EffectIntent,
        submit: impl FnOnce() -> Result<T, Status>,
    ) -> Result<T, Status> {
        let mut phase = self
            .phase
            .lock()
            .map_err(|_| Status::unavailable("switch state unavailable"))?;
        if *phase == Phase::Closed || !self.owns(owner) || self.stop_owner.is_cancelled() {
            return Err(Status::cancelled("switch no longer pending"));
        }
        let quiet = *phase == Phase::YieldSpeaker;
        *phase = Phase::Closed;
        let result = if self.action == *action {
            submit()
        } else {
            Err(Status::failed_precondition("switch destination changed"))
        };
        drop(phase);
        if quiet {
            self.stop_owner.cancel();
        }
        self.settled.cancel();
        result
    }
}
