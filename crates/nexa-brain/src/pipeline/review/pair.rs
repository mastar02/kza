//! A grant can exist only inside the current private window. Winning captures
//! and discarded endpoints have separate keys and disjoint payloads.
//! No access to routing, wake admission, text, playback or household calls.
mod capped;
use super::{
    AudioUtterance, CancellationToken, Instant, Review, SecureRandom, SystemRandom, archive,
};
use nexa_proto::{
    pair::{self, Opener},
    v1::{AmbientControlStatus, ReviewFetch, ReviewGrant, ReviewSealed},
};
use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{Arc, Weak},
    time::Duration,
};
use tokio::sync::Notify;

const MAX_ROOMS: usize = 4;
const MAX_EXCHANGES: usize = MAX_ROOMS * pair::IN_FLIGHT_PER_ROOM;
const ROOMS: [&str; MAX_ROOMS] = ["escritorio", "living", "cocina", "hall"];
pub(super) const TRANSIT: Duration = Duration::from_secs(2);

/// NoSpace consumes a valid one-shot reply without retaining it. It must
/// neither signal new work nor invalidate other tickets on the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub(crate) enum Delivery {
    Attached,
    NoSpace,
    Rejected,
}

// The strong reference moves from the queue to Pending and lives through
// acceptance. An expired ticket cannot release its replacement's permit.
struct Permit {
    room: usize,
    until: Instant,
}

struct Offer {
    permit: Arc<Permit>,
    request: ReviewFetch,
}

struct Inbox {
    offers: VecDeque<Offer>,
    capacity: [[Weak<Permit>; pair::IN_FLIGHT_PER_ROOM]; MAX_ROOMS],
}

pub(super) struct Sink {
    id: [u8; 16],
    since: u64,
    epoch: u64,
    cancelled: CancellationToken,
    // Only accessed under Review's existing state lock. The producer has
    // a shared reference to Sink and never waits for the transport.
    inbox: RefCell<Inbox>,
    ready: Arc<Notify>,
}

impl Drop for Sink {
    fn drop(&mut self) {
        self.cancelled.cancel();
        self.ready.notify_one();
    }
}

impl Sink {
    pub(super) fn offer(
        &self,
        archive: &mut archive::Archive,
        room: usize,
        u: &AudioUtterance,
        now: u64,
    ) {
        if self.cancelled.is_cancelled()
            || self.epoch != u.capture_epoch
            || u.audio_start_bound_unix_ms <= self.since
        {
            return;
        }
        // Never wait on a client or open the original if its queue is full.
        let Some(index) = ROOMS.iter().position(|id| *id == u.room_id) else {
            return;
        };
        let Ok(mut inbox) = self.inbox.try_borrow_mut() else {
            return;
        };
        // Expire queued offers and reclaim this room's seat even if the
        // consumer is between polls. No access to pending transport keys.
        let clock = Instant::now();
        inbox.offers.retain(|o| o.permit.until > clock);
        if inbox.offers.len() >= MAX_EXCHANGES {
            return;
        }
        let Some(seat) = inbox.capacity[index]
            .iter_mut()
            .find(|seat| seat.upgrade().is_none_or(|p| p.until <= clock))
        else {
            return;
        };
        let Some(parent) = archive.other_request(room, u, now) else {
            return;
        };
        let permit = Arc::new(Permit {
            room,
            until: clock + TRANSIT,
        });
        *seat = Arc::downgrade(&permit);
        inbox.offers.push_back(Offer {
            permit,
            request: ReviewFetch {
                session: self.id.to_vec(),
                utterance_id: u.utterance_id.clone(),
                room_id: u.room_id.clone(),
                capture_epoch: Some(self.epoch),
                captured_at_unix_ms: u.captured_at_unix_ms,
                audio_start_bound_unix_ms: u.audio_start_bound_unix_ms,
                live_channel: parent.live,
                samples: parent.samples,
                active_sha256: parent.sha256.to_vec(),
                exchange_key: Vec::new(),
                ticket: parent.index,
            },
        });
        self.ready.notify_one();
    }
}

struct Pending {
    permit: Arc<Permit>,
    ticket: u64,
    key: Opener,
}

pub(crate) struct Session {
    owner: Arc<Review>,
    grant: ReviewGrant,
    control: AmbientControlStatus,
    ready: Arc<Notify>,
    pub(crate) cancelled: CancellationToken,
    pending: Vec<Pending>,
    capped: capped::Renewals,
}

impl Review {
    pub(crate) fn pair_available(&self) -> bool {
        let state = self.lock();
        state.private_ready()
            && state.pair.is_none()
            && state.window.as_ref().is_some_and(|w| w.archive.is_some())
    }

    pub(crate) fn pair_session(
        self: &Arc<Self>,
        epoch: u64,
        now: u64,
        control: AmbientControlStatus,
    ) -> Option<Session> {
        if now == 0
            || control.paused
            || control.updated_at_unix_ms > now
            || (control.updated_at_unix_ms == 0 && control.revision != 0)
        {
            return None;
        }
        let mut id = [0; 16];
        SystemRandom::new().fill(&mut id).ok()?;
        let room_ids: Vec<_> = self
            .scope
            .iter()
            .filter(|r| ROOMS.contains(&r.as_str()))
            .cloned()
            .collect();
        if id == [0; 16] || room_ids.is_empty() || room_ids.len() > MAX_ROOMS {
            return None;
        }
        let ready = Arc::new(Notify::new());
        let mut state = self.lock();
        if !state.private_ready() || state.pair.is_some() {
            return None;
        }
        let window = state.window.as_ref()?;
        window.archive.as_ref()?;
        if now < window.since_ms {
            return None;
        }
        let cancelled = window.closed.child_token();
        if cancelled.is_cancelled() {
            return None;
        }
        state.pair = Some(Sink {
            id,
            since: now,
            epoch,
            cancelled: cancelled.clone(),
            inbox: RefCell::new(Inbox {
                offers: VecDeque::with_capacity(MAX_EXCHANGES),
                capacity: Default::default(),
            }),
            ready: Arc::clone(&ready),
        });
        Some(Session {
            owner: Arc::clone(self),
            control,
            ready,
            cancelled,
            pending: Vec::with_capacity(MAX_EXCHANGES),
            capped: capped::Renewals::default(),
            grant: ReviewGrant {
                session: id.to_vec(),
                capture_epoch: Some(epoch),
                issued_at_unix_ms: now,
                since_unix_ms: now,
                room_ids,
                incomplete_keys: Vec::new(),
                cap_levels: false,
            },
        })
    }
}

impl Session {
    /// Opt in only on the authenticated private stream. An old greeting
    /// leaves the serialized grants and the capped mono payload unchanged.
    pub(crate) fn with_cap_levels(mut self, advertised: bool) -> Self {
        self.grant.cap_levels = advertised;
        self
    }

    fn current(&self, state: &super::State) -> bool {
        !self.cancelled.is_cancelled()
            && state.private_ready()
            && state
                .pair
                .as_ref()
                .is_some_and(|p| p.id.as_slice() == self.grant.session)
            && state.window.as_ref().is_some_and(|w| {
                w.since_ms <= self.grant.since_unix_ms
                    && !w.closed.is_cancelled()
                    && w.archive.is_some()
            })
    }

    pub(crate) fn renew(
        &mut self,
        current: &AmbientControlStatus,
        now: u64,
    ) -> Option<ReviewGrant> {
        if now < self.grant.issued_at_unix_ms
            || current != &self.control
            || !self.current(&self.owner.lock())
        {
            return None;
        }
        self.release_expired();
        self.grant.issued_at_unix_ms = now;
        let mut outbound = self.grant.clone();
        self.capped.issue(&mut outbound);
        Some(outbound)
    }

    fn release_expired(&mut self) {
        let now = Instant::now();
        self.pending.retain(|p| p.permit.until > now);
    }

    async fn next_offer(&mut self) -> Option<Offer> {
        loop {
            self.release_expired();
            {
                let mut state = self.owner.lock();
                if !self.current(&state) {
                    return None;
                }
                let inbox = state.pair.as_mut()?.inbox.get_mut();
                if let Some(offer) = inbox.offers.pop_front() {
                    return Some(offer);
                }
            }
            // One consumer. A notification between the empty check and
            // this wait is retained; the queue owns all actual offers.
            let ready = self.ready.notified();
            if let Some(until) = self.pending.iter().map(|p| p.permit.until).min() {
                let _ = tokio::time::timeout_at(until, ready).await;
            } else {
                ready.await;
            }
        }
    }

    pub(crate) async fn next(&mut self) -> Option<ReviewFetch> {
        while let Some(mut offer) = self.next_offer().await {
            if offer.permit.until <= Instant::now() {
                continue;
            }
            // A prior sealed reply may already be on the wire when the
            // same room wins again. Its one-shot key belongs to the row,
            // not the room. Keep its permit until acceptance or expiry.
            self.release_expired();
            if self.pending.len() >= MAX_EXCHANGES {
                continue;
            }
            let Some(key) = pair::request(&mut offer.request) else {
                continue;
            };
            // Serialize the handoff into Pending with lease revocation.
            let state = self.owner.lock();
            if !self.current(&state) {
                return None;
            }
            if offer.permit.until <= Instant::now() {
                continue;
            }
            self.pending.push(Pending {
                permit: offer.permit,
                ticket: offer.request.ticket,
                key,
            });
            return Some(offer.request);
        }
        None
    }

    pub(crate) fn receive(
        &mut self,
        reply: ReviewSealed,
        control: &AmbientControlStatus,
        now: u64,
    ) -> Delivery {
        if control != &self.control
            || now < self.grant.issued_at_unix_ms
            || !self.current(&self.owner.lock())
        {
            return Delivery::Rejected;
        }
        let Some(i) = self.pending.iter().position(|p| p.ticket == reply.ticket) else {
            return Delivery::Rejected;
        };
        let receipt = self.pending.swap_remove(i);
        if receipt.permit.until <= Instant::now() {
            return Delivery::Rejected;
        }
        // Authenticate outside the window lock. Recheck the *same* lease under
        // that lock before any byte can be added to a still-present row.
        let Some(pcm) = receipt.key.open(reply) else {
            return Delivery::Rejected;
        };
        let mut state = self.owner.lock();
        if receipt.permit.until <= Instant::now() || !self.current(&state) {
            return Delivery::Rejected;
        }
        let Some(archive) = state.window.as_mut().and_then(|w| w.archive.as_mut()) else {
            return Delivery::Rejected;
        };
        let retained = archive.retained_rows();
        let delivery = archive.attach_other_until(
            receipt.permit.room,
            receipt.ticket,
            &pcm,
            now,
            receipt.permit.until,
        );
        match delivery {
            Delivery::Attached => self.owner.change.notify_one(),
            Delivery::NoSpace | Delivery::Rejected => self
                .owner
                .interrupt_expired(archive.retained_rows() < retained),
        }
        delivery
    }

    // Older fixtures ask only whether a view was actually added.
    #[cfg(test)]
    pub(super) fn accept(
        &mut self,
        reply: ReviewSealed,
        control: &AmbientControlStatus,
        now: u64,
    ) -> bool {
        self.receive(reply, control, now) == Delivery::Attached
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let mut state = self.owner.lock();
        if state
            .pair
            .as_ref()
            .is_some_and(|p| p.id.as_slice() == self.grant.session)
        {
            state.pair = None;
        }
    }
}
