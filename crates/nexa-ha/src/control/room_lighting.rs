//! Two phases under the original plan's FIFO reservation and receipt. A
//! successful HA service response never substitutes for an observation.
use tokio::time::{Instant, timeout_at};

use super::{
    Confirmation, Dispatch, EffectIntent, EffectPlan, EffectReceipt, EntityVersion, Health,
    NotSentReason, PreflightFailure, ServiceInner,
};

pub(super) struct Sequence<'a> {
    service: &'a ServiceInner,
    plan: &'a EffectPlan,
    epoch: u64,
    boundary: usize,
    pub(super) deadline: Instant,
}

impl<'a> Sequence<'a> {
    pub(super) fn prepare(
        service: &'a ServiceInner,
        plan: &'a EffectPlan,
        epoch: u64,
    ) -> Result<Option<Self>, NotSentReason> {
        let Some(boundary) = plan.room_boundary else {
            return Ok(None);
        };
        let deadline = service
            .confirmation
            .filter(|timeout| !timeout.is_zero())
            .and_then(|timeout| Instant::now().checked_add(timeout))
            .ok_or(NotSentReason::StateUnverified)?;
        let sequence = Self {
            service,
            plan,
            epoch,
            boundary,
            deadline,
        };
        sequence.check_channel()?;
        Ok(Some(sequence))
    }

    fn check_channel(&self) -> Result<(), NotSentReason> {
        let client = &self.service.client;
        let frame = client.frame();
        if !frame.permits_epoch(self.epoch) {
            return Err(NotSentReason::AccessDenied);
        }
        let now = Instant::now();
        if now >= self.deadline
            || client.inner.sync_slot.available_permits() != 0
            || frame.snapshot_age(now).is_none()
        {
            return Err(NotSentReason::StateUnverified);
        }
        // An update can invalidate the mandatory group while another
        // leaf's preflight is in flight, even before the very first POST.
        for (id, reference) in &self.plan.references {
            let entry = frame
                .entries
                .get(id)
                .ok_or(NotSentReason::StateUnverified)?;
            if entry.state.state() == "unavailable" {
                return Err(NotSentReason::Unavailable);
            }
            reference
                .validate(&entry.state)
                .map_err(NotSentReason::Policy)?;
        }
        Ok(())
    }

    pub(super) fn blocked(&self) -> PreflightFailure {
        let reason = self
            .check_channel()
            .err()
            .unwrap_or(NotSentReason::StateUnverified);
        (reason, Health::Unobserved)
    }

    pub(super) async fn preflight(
        &self,
        intent: &EffectIntent,
        dispatched: &[Dispatch],
        effects: &mut [EffectReceipt],
    ) -> Result<EntityVersion, PreflightFailure> {
        let count = dispatched.len();
        let prefix = (count >= self.boundary).then(|| {
            Confirmation::new(
                &self.service.client,
                self.plan,
                &dispatched[..self.boundary],
                self.epoch,
            )
        });
        if count == self.boundary
            && let Some(first) = &prefix
            && !first.wait_until(effects, self.deadline).await
        {
            return Err(self.blocked());
        }
        // A GET can be cancelled safely. Never cancel or replay a service
        // POST already in flight. Its usual HTTP timeout still applies.
        self.check_channel()
            .map_err(|reason| (reason, Health::Unobserved))?;
        let version = timeout_at(self.deadline, self.service.preflight_leaf(intent, false))
            .await
            .map_err(|_| self.blocked())??;
        self.check_channel()
            .map_err(|reason| (reason, Health::Unobserved))?;
        if let Some(first) = prefix
            && !first.confirmed_now(&mut effects[..self.boundary], self.deadline)
        {
            return Err(self.blocked());
        }
        Ok(version)
    }
}
