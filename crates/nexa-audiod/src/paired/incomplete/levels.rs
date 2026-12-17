//! HF25. A trailer has no ticket of its own. Before sealing, missing
//! evidence costs just the levels. After sealing, discard the whole
//! ciphertext on revocation. No retry with the already consumed key.
use super::{
    Arc, Permit, Registration, Rejected, ReviewIncomplete, coverage::Tap, incomplete, watch,
};
use crate::{
    channel_comparison::{Frame, RingMark, Totals},
    grpc::AmbientDemand,
    paired::Witness,
};
use nexa_proto::v1::CaptureControlStatus;

pub(crate) struct Energy {
    values: (u64, u8, [u64; 2]),
    mark: RingMark,
}

impl std::fmt::Debug for Energy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[private review]")
    }
}

#[cfg(test)]
impl Energy {
    pub(crate) fn reading(&self) -> (u64, u8, [u64; 2]) {
        self.values
    }
}

impl Rejected<'_> {
    pub(crate) fn measure(&mut self, prefix: Totals, tail: Frame, previous: usize) {
        self.energy = self.pcm.len().checked_sub(previous).and_then(|length| {
            Some(Energy {
                values: prefix.capped_energy(tail, previous, length)?,
                mark: prefix.ring_mark()?,
            })
        });
    }
}

/// Record the exact versions from the existing endpoint gate. A different
/// room can change the owner count between renewal and this gate. Only
/// subsequent changes censor this observation. No additional watch read
/// on the capture path, and no acknowledgement of future changes.
pub(crate) struct Audience {
    epoch: u64,
    state: watch::Receiver<CaptureControlStatus>,
    generation: u64,
    demand: watch::Receiver<AmbientDemand>,
}

impl Audience {
    pub(crate) fn observe(
        epoch: u64,
        state: &watch::Receiver<CaptureControlStatus>,
        generation: Option<u64>,
        demand: &watch::Receiver<AmbientDemand>,
    ) -> Option<Self> {
        let generation = generation?;
        let mut state = state.clone();
        let mut demand = demand.clone();
        let status = *state.borrow_and_update();
        if status.ingress_sealed
            || crate::capture_seal::running_epoch(&status) != Some(epoch)
            || demand.borrow_and_update().generation() != Some(generation)
        {
            return None;
        }
        Some(Self {
            epoch,
            state,
            generation,
            demand,
        })
    }

    fn current(&self, permit: &Permit) -> bool {
        permit.grant.capture_epoch == Some(self.epoch)
            && permit
                .scope
                .as_ref()
                .is_some_and(|scope| scope.witnesses(&self.state))
            && matches!(self.state.has_changed(), Ok(false))
            && matches!(self.demand.has_changed(), Ok(false))
    }
}

impl Permit {
    pub(super) fn registered(&self, registration: &Registration) -> bool {
        self.source.upgrade().is_some_and(|source| {
            let lease = source.lease;
            Arc::ptr_eq(&source.identity, &registration.identity)
                && self.grant.capture_epoch == Some(lease.epoch)
                && self.grant.session == lease.nonce
                && self.grant.since_unix_ms == lease.since
        }) && registration.peer_live.live()
            && self.valid()
    }

    fn levels_current(&self) -> bool {
        self.grant.cap_levels && self.levels.live() && self.valid()
    }

    fn witnessed(&self, mark: &RingMark, tap: &Tap) -> bool {
        // Legacy sessions must not compete with any other use of the tap.
        if !self.grant.cap_levels || !self.levels.live() {
            return false;
        }
        // A single ordinary renewal can pass the original permit in the
        // queue. It cannot extend that permit or substitute its source.
        let Some(latest) = tap.read().and_then(|p| p.upgrade()) else {
            return false;
        };
        latest.source.ptr_eq(&self.source)
            && latest.levels == self.levels
            && latest.grant.issued_at_unix_ms >= self.grant.issued_at_unix_ms
            && latest.levels_current()
            && self
                .source
                .upgrade()
                .is_some_and(|source| source.ring.matches(mark))
            && self.levels_current()
    }
}

// No reference to a ring, microphone, key, aggregate or retained samples.
pub(super) struct Pending {
    pub(super) sealed: ReviewIncomplete,
    owner: Witness,
    audience: Audience,
    guard: Option<(RingMark, Tap)>,
}

impl Pending {
    pub(super) fn seal(
        registration: &Registration,
        permit: &Permit,
        meta: ReviewIncomplete,
        clip: Rejected<'_>,
    ) -> Option<Self> {
        let audience = clip.audience?;
        let tap = &registration.incomplete.1;
        let energy = clip
            .energy
            .filter(|e| e.values.0 == audience.generation && permit.witnessed(&e.mark, tap));
        if !audience.current(permit) {
            return None;
        }
        let sealed = incomplete::seal_with_levels(
            &permit.grant,
            meta,
            clip.pcm,
            energy.as_ref().map(|e| (e.values.1, e.values.2)),
        )?;
        let pending = Self {
            sealed,
            owner: registration.peer_live.clone(),
            audience,
            guard: energy.map(|e| (e.mark, tap.clone())),
        };
        (permit.registered(registration) && pending.can_emit(permit)).then_some(pending)
    }

    pub(super) fn can_emit(&self, permit: &Permit) -> bool {
        self.guard
            .as_ref()
            .is_none_or(|(mark, tap)| permit.witnessed(mark, tap))
            && self.audience.current(permit)
            && self.owner.live()
            && permit.valid()
    }
}
