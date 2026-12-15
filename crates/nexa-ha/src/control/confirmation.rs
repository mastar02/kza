//! Observe a dispatched plan without issuing another service call. Give
//! stream updates priority, then fill missing observations with one fresh,
//! authorized read per pending leaf. Never renew the entire snapshot.

use chrono::{DateTime, FixedOffset};
use futures_util::{StreamExt, stream};
use tokio::time::{Duration, Instant, sleep_until};

use super::{ActionStatus, EffectPlan, EffectReceipt, HaClient, Operation};
use crate::{
    client::MAX_STATE_BYTES,
    policy::MAX_EFFECTS,
    state::{Observation, StateFrame, is_fresh},
};

const STREAM_GRACE: Duration = Duration::from_millis(150);
const READS_PER_PLAN: usize = 2;
// Bound the new observations for even the largest plan to one snapshot's
// wire budget. Oversized responses leave WS and full refreshes in charge.
const MAX_POINT_BYTES: usize = MAX_STATE_BYTES / MAX_EFFECTS;

pub(super) type EntityVersion = Option<DateTime<FixedOffset>>;

#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub(super) at: Instant,
    pub(super) version: EntityVersion,
}

impl Dispatch {
    // Order observations by the local monotonic clock, and HA versions
    // only against the same entity. The clocks need no shared time base.
    // A post-dispatch read may confirm an unchanged state, but must not
    // go backwards relative to a newer preflight outside the shared frame.
    fn accepts(self, entry: &Observation) -> bool {
        entry.as_of > self.at && entry.state.reported_at() >= self.version
    }
}

pub(super) struct Confirmation<'a> {
    client: &'a HaClient,
    plan: &'a EffectPlan,
    dispatched: &'a [Dispatch],
    epoch: u64,
}

enum Progress {
    Invalid,
    Pending,
    Complete,
}

fn removed(frame: &StateFrame, id: &str, sent: Instant) -> bool {
    frame.deletions.get(id).is_some_and(|at| *at >= sent)
        || (frame.snapshot_at.is_some_and(|at| at > sent) && !frame.entries.contains_key(id))
}

impl<'a> Confirmation<'a> {
    pub(super) fn new(
        client: &'a HaClient,
        plan: &'a EffectPlan,
        dispatched: &'a [Dispatch],
        epoch: u64,
    ) -> Self {
        Self {
            client,
            plan,
            dispatched,
            epoch,
        }
    }

    fn observable(&self, frame: &StateFrame, now: Instant) -> bool {
        let Some(started) = self.dispatched.first().map(|d| d.at) else {
            return false;
        };
        self.client.inner.sync_slot.available_permits() == 0
            && frame.permits_epoch(self.epoch)
            && frame.snapshot_age(now).is_some()
            && self.plan.references.iter().all(|(id, reference)| {
                !removed(frame, id, started)
                    && frame.entries.get(id).is_none_or(|entry| {
                        entry.as_of <= started
                            || (entry.state.state() != "unavailable"
                                && reference.validate(&entry.state).is_ok())
                    })
            })
    }

    // A partial dispatch can use observations already received. Never
    // schedule point reads for an interrupted or rejected plan.
    pub(super) fn refresh_partial(&self, effects: &mut [EffectReceipt]) {
        self.refresh(effects, None);
    }

    // Re-evaluate every leaf against one frame, including at timeout. A
    // match can expire or be revoked while another device is still pending.
    fn refresh(&self, effects: &mut [EffectReceipt], deadline: Option<Instant>) -> Progress {
        let frame = self.client.frame();
        let now = Instant::now();
        let observable = self.observable(&frame, now);
        let expired = deadline.is_some_and(|end| now >= end);
        for ((leaf, dispatch), effect) in self
            .plan
            .leaves
            .iter()
            .zip(self.dispatched)
            .zip(effects.iter_mut())
        {
            if !matches!(
                effect.status,
                ActionStatus::Accepted | ActionStatus::Confirmed
            ) {
                continue;
            }
            let matched = observable
                && (!expired || effect.status == ActionStatus::Confirmed)
                && frame.current(&leaf.entity_id, now).is_ok_and(|entry| {
                    dispatch.accepts(entry) && leaf.operation.observed(&entry.state)
                });
            effect.status = if matched {
                ActionStatus::Confirmed
            } else {
                ActionStatus::Accepted
            };
        }
        if !observable || expired {
            Progress::Invalid
        } else if effects
            .iter()
            .all(|effect| effect.status == ActionStatus::Confirmed)
        {
            Progress::Complete
        } else {
            Progress::Pending
        }
    }

    async fn read_pending(&self, index: usize, deadline: Instant) {
        let leaf = &self.plan.leaves[index];
        let dispatch = self.dispatched[index];
        let sent = dispatch.at;
        let id = &leaf.entity_id;
        let pending = |frame: &StateFrame, now| {
            now < deadline
                && self.observable(frame, now)
                && !removed(frame, id, sent)
                && frame
                    .entries
                    .get(id)
                    .is_some_and(|entry| entry.as_of <= sent)
        };
        if matches!(leaf.operation, Operation::StopCover)
            || !pending(&self.client.frame(), Instant::now())
        {
            return;
        }
        let Ok(_permit) = self.client.inner.confirmation_reads.acquire().await else {
            return;
        };
        if !pending(&self.client.frame(), Instant::now()) {
            return;
        }
        let Ok(point) = self.client.read_entity(id, MAX_POINT_BYTES).await else {
            return;
        };
        // Compare and publish under the same short writer lock as WS. Even
        // a contradictory event arriving during HTTP wins. Keep the panel
        // and the receipt on the same observations, including unavailable.
        self.client.update_frame(|current| {
            let now = Instant::now();
            if !dispatch.accepts(&point)
                || !pending(current, now)
                || !is_fresh(point.as_of, now, current.max_staleness())
                || point.state.reported_at() < current.entries.get(id)?.state.reported_at()
            {
                return None;
            }
            let mut frame = current.clone();
            frame.entries.insert(id.clone(), point);
            Some(frame)
        });
    }

    pub(super) async fn wait(&self, effects: &mut [EffectReceipt], timeout: Duration) -> bool {
        if self.dispatched.is_empty()
            || self.dispatched.len() != self.plan.leaves.len()
            || self
                .plan
                .leaves
                .iter()
                .all(|leaf| matches!(leaf.operation, Operation::StopCover))
        {
            return false;
        }
        let start = Instant::now();
        let Some(deadline) = start.checked_add(timeout) else {
            return false;
        };
        let mut updates = self.client.inner.published.subscribe();
        // Plans already contain at most one leaf per entity. No spawned
        // tasks outlive this deadline or hold the FIFO lanes past it.
        let mut reads = stream::iter(0..self.plan.leaves.len())
            .map(|index| self.read_pending(index, deadline))
            .buffer_unordered(READS_PER_PLAN);
        let mut started_reads = false;
        let mut finished_reads = false;
        loop {
            updates.borrow_and_update();
            match self.refresh(effects, Some(deadline)) {
                Progress::Invalid => return false,
                Progress::Complete if updates.has_changed().unwrap_or(false) => continue,
                Progress::Complete => return Instant::now() < deadline,
                Progress::Pending => {}
            }
            tokio::select! {
                _ = sleep_until(deadline) => {},
                update = updates.changed() => if update.is_err() { return false; },
                _ = sleep_until(start + STREAM_GRACE.min(timeout)), if !started_reads => started_reads = true,
                result = reads.next(), if started_reads && !finished_reads => finished_reads = result.is_none()
            }
        }
    }
}
