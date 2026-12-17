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
        // A RoomLighting plan requires a live group in the very frame used
        // to confirm its leaves. A replacement can share the dispatch tick.
        // Other plans can still rely on their original point preflight.
        let room = self.plan.room_boundary.is_some();
        self.client.inner.sync_slot.available_permits() == 0
            && frame.permits_epoch(self.epoch)
            && frame.snapshot_age(now).is_some()
            && self.plan.references.iter().all(|(id, reference)| {
                !removed(frame, id, started)
                    && match frame.entries.get(id) {
                        None => !room,
                        Some(entry) if !room && entry.as_of <= started => true,
                        Some(entry) => {
                            entry.state.state() != "unavailable"
                                && reference.validate(&entry.state).is_ok()
                        }
                    }
            })
    }

    // A partial dispatch can use observations already received. Never
    // schedule point reads for an interrupted or rejected plan.
    pub(super) fn refresh_partial(&self, effects: &mut [EffectReceipt], deadline: Option<Instant>) {
        self.refresh(effects, deadline);
    }

    /// The dependent leaf may have waited on an HTTP preflight since the
    /// prerequisite was confirmed. Require a single coherent frame again.
    pub(super) fn confirmed_now(&self, effects: &mut [EffectReceipt], deadline: Instant) -> bool {
        matches!(self.refresh(effects, Some(deadline)), Progress::Complete)
            && Instant::now() < deadline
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

    fn unobserved(&self, frame: &StateFrame, index: usize) -> bool {
        let sent = self.dispatched[index].at;
        let id = &self.plan.leaves[index].entity_id;
        !removed(frame, id, sent)
            && frame
                .entries
                .get(id)
                .is_some_and(|entry| entry.as_of <= sent)
    }

    async fn read_pending(&self, index: usize, deadline: Instant) -> Option<(usize, Observation)> {
        let leaf = &self.plan.leaves[index];
        let pending = || {
            let frame = self.client.frame();
            let now = Instant::now();
            now < deadline && self.observable(&frame, now) && self.unobserved(&frame, index)
        };
        if matches!(leaf.operation, Operation::StopCover) || !pending() {
            return None;
        }
        let _permit = self.client.inner.confirmation_reads.acquire().await.ok()?;
        if !pending() {
            return None;
        }
        match self
            .client
            .read_entity(&leaf.entity_id, MAX_POINT_BYTES)
            .await
        {
            Ok(point) if self.dispatched[index].accepts(&point) => Some((index, point)),
            Ok(_) => {
                tracing::debug!(
                    reason = "outdated_observation",
                    "HA confirmation read discarded"
                );
                None
            }
            Err(error) => {
                tracing::debug!(%error, "HA confirmation read failed");
                None
            }
        }
    }

    fn publish_reads(&self, reads: Vec<Option<(usize, Observation)>>, deadline: Instant) {
        if reads.iter().all(Option::is_none) || Instant::now() >= deadline {
            return;
        }
        // Copy a potentially large map outside the WS writer lock. If
        // another publication wins the race, merge only pending leaves
        // into that new frame under the lock. Never replace a newer event.
        let base = self.client.frame();
        let prepared = base.as_ref().clone();
        self.client.update_frame(|current| {
            let now = Instant::now();
            if now >= deadline || !self.observable(current, now) {
                return None;
            }
            let mut fresh = reads
                .into_iter()
                .flatten()
                .filter(|(index, point)| {
                    self.unobserved(current, *index)
                        && is_fresh(point.as_of, now, current.max_staleness())
                        && current
                            .entries
                            .get(point.state.entity_id())
                            .is_some_and(|prior| {
                                point.state.reported_at() >= prior.state.reported_at()
                            })
                })
                .peekable();
            fresh.peek()?;
            let mut frame = if std::ptr::eq(current, base.as_ref()) {
                prepared
            } else {
                current.clone()
            };
            for (_, point) in fresh {
                frame
                    .entries
                    .insert(point.state.entity_id().to_owned(), point);
            }
            Some(frame)
        });
    }

    pub(super) async fn wait_until(
        &self,
        effects: &mut [EffectReceipt],
        deadline: Instant,
    ) -> bool {
        if self.dispatched.is_empty()
            || self.dispatched.len() != effects.len()
            || (self.dispatched.len() != self.plan.leaves.len()
                && self.plan.room_boundary != Some(self.dispatched.len()))
            || self
                .plan
                .leaves
                .iter()
                .all(|leaf| matches!(leaf.operation, Operation::StopCover))
        {
            return false;
        }
        let read_at = deadline.min(Instant::now() + STREAM_GRACE);
        // A final pass still validates every effect against the same frame.
        // Prefix reads already ran and may not be issued a second time.
        let first_pending = if self.dispatched.len() == self.plan.leaves.len() {
            self.plan.room_boundary.unwrap_or(0)
        } else {
            0
        };
        let mut updates = self.client.inner.published.subscribe();
        // Plans already contain at most one leaf per entity. No spawned
        // tasks outlive this deadline or hold the FIFO lanes past it.
        let mut reads = stream::iter(first_pending..self.dispatched.len())
            .map(|index| self.read_pending(index, deadline))
            .buffer_unordered(READS_PER_PLAN)
            // Coalesce only results already available in this poll.
            // Never wait for another HTTP response before publishing.
            .ready_chunks(READS_PER_PLAN);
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
                _ = sleep_until(read_at), if !started_reads => started_reads = true,
                result = reads.next(), if started_reads && !finished_reads => match result {
                    Some(points) => self.publish_reads(points, deadline),
                    None => finished_reads = true,
                }
            }
        }
    }
}
