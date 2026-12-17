//! A rejected primary never becomes an utterance. This separate, expendable
//! lane can send one encrypted observation per room and grant. Only a live
//! Source owns pending ciphertext. Notifications cannot extend its lifetime.

use super::{MAX_MS, ROOMS, Registration};
use crate::runtime::AmbientStamp;
use nexa_proto::{
    pair::incomplete,
    v1::{ReviewFrame, ReviewGrant, ReviewIncomplete, review_frame::Body as Frame},
};
use std::{
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
    task::Poll,
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, watch};
use tokio_stream::Stream;

mod coverage;
mod levels;
pub(crate) use coverage::Position;
pub use coverage::PrivateProbe;
pub(super) use coverage::{Directory, Scope};
pub(crate) use levels::Audience;
use levels::{Energy, Pending};
#[cfg(test)]
mod tests;

pub(crate) struct Rejected<'a> {
    pub epoch: u64,
    pub id: uuid::Uuid,
    pub first: Instant,
    pub start: u64,
    pub captured: u64,
    pub vad_voice_ms: u32,
    pub pcm: &'a [f32],
    pub audience: Option<Audience>,
    // Capture-time evidence only. Revalidate the grant before any use.
    pub energy: Option<Energy>,
}

pub(super) struct Sink {
    pub(super) scope: Option<Scope>,
    tx: mpsc::Sender<Weak<Permit>>,
    renewed: Option<AmbientStamp>,
    levels: super::Witness,
}

fn fresh(issued: u64, received: AmbientStamp, now: AmbientStamp) -> bool {
    now.same_clock(received)
        && now
            .unix_ms
            .checked_sub(issued)
            .is_some_and(|ms| ms < MAX_MS)
        && received.unix_ms.checked_sub(issued).is_some_and(|age| {
            // Time spent in transit also consumes the monotonic budget.
            age < MAX_MS && now.at.duration_since(received.at) < Duration::from_millis(MAX_MS - age)
        })
}

impl Drop for Sink {
    fn drop(&mut self) {
        self.levels.revoke();
    }
}

impl Sink {
    // A hole closes only this extension, for the rest of this connection.
    pub(super) fn advance(
        &mut self,
        previous: Option<&ReviewGrant>,
        grant: &ReviewGrant,
        at: AmbientStamp,
    ) -> bool {
        let continuous = match (previous, self.renewed) {
            (None, None) => true,
            (Some(old), Some(received)) => {
                fresh(old.issued_at_unix_ms, received, at)
                    && old
                        .incomplete_keys
                        .iter()
                        .all(|key| !grant.incomplete_keys.contains(key))
            }
            _ => false,
        };
        self.renewed = Some(at);
        let valid =
            continuous && incomplete::enabled(grant) && fresh(grant.issued_at_unix_ms, at, at);
        // Hello negotiates this once. A downgrade invalidates sealed
        // trailers immediately. Never upgrade a legacy stream in place.
        if !valid || !grant.cap_levels {
            self.levels.revoke();
        }
        valid
    }
}

pub(super) fn outgoing(
    mut pairs: mpsc::Receiver<ReviewFrame>,
    live: impl Fn() -> bool + Send + Sync + 'static,
) -> (Sink, impl Stream<Item = ReviewFrame> + Send + 'static) {
    let (tx, mut pending) = mpsc::channel::<Weak<Permit>>(2 * ROOMS.len());
    let stream = futures_util::stream::poll_fn(move |cx| {
        loop {
            // Never consume a slot from the paired-channel queue, nor
            // bypass its hello, any waiting reply or end of stream.
            if let Poll::Ready(next) = pairs.poll_recv(cx) {
                return Poll::Ready(next);
            }
            let Poll::Ready(Some(ticket)) = pending.poll_recv(cx) else {
                return Poll::Pending;
            };
            // Only this network task reads the subscription map. Its write
            // lock can never stall the microphone while sealing a rejection.
            if let Some(permit) = ticket.upgrade()
                && let Some(msg) = permit
                    .pending
                    .try_lock()
                    .ok()
                    .and_then(|mut slot| slot.take())
                && live()
                && msg.can_emit(&permit)
            {
                return Poll::Ready(Some(ReviewFrame {
                    body: Some(Frame::Incomplete(msg.sealed)),
                }));
            }
        }
    });
    (
        Sink {
            scope: None,
            tx,
            renewed: None,
            levels: super::Witness(Arc::new(AtomicBool::new(true))),
        },
        stream,
    )
}

struct Permit {
    source: Weak<super::BoundSource>,
    scope: Option<Scope>,
    coverage: Arc<Mutex<coverage::Meter>>,
    grant: Arc<ReviewGrant>,
    opened: AmbientStamp,
    received: AmbientStamp,
    closed: watch::Receiver<bool>,
    active: AtomicBool,
    used: AtomicBool,
    pending: Mutex<Option<Pending>>,
    levels: super::Witness,
    tx: mpsc::Sender<Weak<Permit>>,
}

impl Permit {
    fn valid(&self) -> bool {
        // The room gate starts open. The sole notification closes it,
        // even while the publisher is still draining an unrelated task.
        matches!(self.closed.has_changed(), Ok(false))
            && fresh(
                self.grant.issued_at_unix_ms,
                self.received,
                AmbientStamp::now(),
            )
            && self.active.load(Ordering::Acquire)
    }
}

// The reader and the network task may temporarily upgrade a weak ticket.
// Invalidate those borrowers too when replacing the source or closing review.
struct Owner(Arc<Permit>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.active.store(false, Ordering::Release);
    }
}

#[derive(Clone, Default)]
pub(super) struct Reader(Arc<Mutex<Weak<Permit>>>, coverage::Tap);

pub(super) struct Lane {
    reader: Reader,
    closed: watch::Receiver<bool>,
    current: Option<Owner>,
    previous: Option<Owner>,
}

impl Lane {
    pub(super) fn new(closed: watch::Receiver<bool>) -> Self {
        Self {
            closed,
            reader: Reader::default(),
            current: None,
            previous: None,
        }
    }

    pub(super) fn reader(&self) -> Reader {
        self.reader.clone()
    }

    #[cfg(test)]
    pub(super) fn latest(&self) -> Option<u64> {
        Some(self.current.as_ref()?.0.grant.issued_at_unix_ms)
    }

    pub(super) fn clear(&mut self) {
        self.previous = None;
        self.current = None;
    }

    pub(super) fn renew(
        &mut self,
        grant: &Arc<ReviewGrant>,
        sink: &Sink,
        received: AmbientStamp,
        source: &Arc<super::BoundSource>,
    ) {
        if !matches!(self.closed.has_changed(), Ok(false)) || *self.closed.borrow() {
            self.clear();
            return;
        }
        // The window enforces continuity. The opening for a new
        // physical source starts at its own first valid local renewal.
        let reader = self.reader();
        let Ok(mut link) = reader.0.try_lock() else {
            self.clear();
            return;
        };
        self.previous = self.current.take();
        let opened = self
            .previous
            .as_ref()
            .map_or(received, |bound| bound.0.opened);
        let next = Arc::new(Permit {
            source: Arc::downgrade(source),
            scope: sink.scope.clone(),
            coverage: coverage::new_meter(self.previous.as_ref()),
            grant: Arc::clone(grant),
            opened,
            received,
            closed: self.closed.clone(),
            active: AtomicBool::new(true),
            used: AtomicBool::new(false),
            pending: Mutex::new(None),
            levels: sink.levels.clone(),
            tx: sink.tx.clone(),
        });
        *link = Arc::downgrade(&next);
        drop(link);
        reader.1.refresh(&next);
        self.current = Some(Owner(next));
    }
}

impl Registration {
    /// Synchronous, try-only. No unencrypted data is queued. Failure never
    /// stops the stream, spends a paired-channel reservation or retries.
    pub(crate) fn review_incomplete(&self, clip: Rejected<'_>) -> Option<()> {
        let permit = self.incomplete.0.try_lock().ok()?.upgrade()?;
        if permit.grant.capture_epoch != Some(clip.epoch)
            || clip.first <= permit.opened.at
            || clip.start <= permit.opened.unix_ms.max(permit.grant.since_unix_ms)
            || !permit.registered(self)
            || permit.used.swap(true, Ordering::AcqRel)
        {
            return None;
        }
        let slot = permit.tx.try_reserve().ok()?;
        let meta = ReviewIncomplete {
            room_id: self.room.clone(),
            utterance_id: clip.id.to_string(),
            captured_at_unix_ms: clip.captured,
            audio_start_bound_unix_ms: clip.start,
            vad_voice_ms: clip.vad_voice_ms,
            ..Default::default()
        };
        let msg = Pending::seal(self, &permit, meta, clip)?;
        *permit.pending.try_lock().ok()? = Some(msg);
        slot.send(Arc::downgrade(&permit));
        Some(())
    }
}
