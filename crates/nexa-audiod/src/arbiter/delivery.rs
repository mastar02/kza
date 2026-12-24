//! Cross-room handoff of a verified secondary wake. Verification may take
//! seconds. The only time relevant for a duplicate is the original PCM.
//! No samples, scores or review data are retained here.

use std::time::{Duration, Instant};

use tokio::sync::watch;

use super::{CaptureWindow, FrameTime, QuietProof, RETENTION_WINDOW};

// 15 s of history at more than two verified publications per second.
// Never discard a live witness to make space for an optional detector.
const LIMIT: usize = 32;
const SETTLE: Duration = Duration::from_millis(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Pending,
    Sent,
    Cancelled,
}

#[derive(Debug, Clone)]
struct Delivery {
    room: String,
    epoch: u64,
    at: Instant,
    span: CaptureWindow,
    outcome: watch::Receiver<Outcome>,
}

impl Delivery {
    fn status(&self) -> Outcome {
        *self.outcome.borrow()
    }

    fn relevant(&self, room: &str, epoch: u64) -> bool {
        self.room != room && self.epoch == epoch
    }
}

#[derive(Debug, Default)]
pub(super) struct History(Vec<Delivery>);

impl History {
    fn prune(&mut self, now: Instant) {
        self.0.retain(|d| match d.status() {
            Outcome::Pending => true,
            Outcome::Sent => now.saturating_duration_since(d.at) <= RETENTION_WINDOW,
            Outcome::Cancelled => false,
        });
    }

    // Caller holds the same lock as the generation advance. No older
    // verifier can insert a new witness after this snapshot. Keep existing
    // ones through endpoint completion even if the history ages out.
    pub(super) fn snapshot(
        &mut self,
        room: &str,
        epoch: u64,
        now: Instant,
        start: CaptureWindow,
    ) -> Witnesses {
        self.prune(now);
        Witnesses(
            self.0
                .iter()
                .filter(|d| d.relevant(room, epoch))
                .filter(|d| start.trigger <= d.span.last || d.span.overlaps(start))
                .cloned()
                .collect(),
        )
    }

    fn reserve(
        &mut self,
        room: &str,
        epoch: u64,
        now: Instant,
        span: CaptureWindow,
    ) -> Option<Reservation> {
        self.prune(now);
        if self.0.len() >= LIMIT
            || self
                .0
                .iter()
                .any(|d| d.relevant(room, epoch) && d.span.overlaps(span))
        {
            return None;
        }
        let (tx, outcome) = watch::channel(Outcome::Pending);
        self.0.push(Delivery {
            room: room.to_owned(),
            epoch,
            at: now,
            span,
            outcome,
        });
        Some(Reservation(tx))
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Witnesses(Vec<Delivery>);

impl Witnesses {
    pub(super) fn winner(&self, capture: CaptureWindow) -> Option<&str> {
        self.0
            .iter()
            .find(|d| d.span.overlaps(capture) && d.status() != Outcome::Cancelled)
            .map(|d| d.room.as_str())
    }

    pub(super) fn pending(&self, start: CaptureWindow) -> Option<Box<InFlight>> {
        let pending: Vec<_> = self
            .0
            .iter()
            .filter(|d| d.status() == Outcome::Pending)
            .map(|d| (d.span, d.outcome.clone()))
            .collect();
        (!pending.is_empty()).then(|| Box::new(InFlight { start, pending }))
    }
}

#[derive(Debug)]
pub(super) struct InFlight {
    start: CaptureWindow,
    pending: Vec<(CaptureWindow, watch::Receiver<Outcome>)>,
}

impl InFlight {
    pub(super) async fn settle(mut self, last: Instant) {
        self.start.last = last.max(self.start.trigger);
        // One bound for the entire handoff, only if a synchronous enqueue
        // overlapped begin AND is still unresolved at the final frame.
        // A timeout is uncertain: winner() still vetoes the duplicate.
        let _ = tokio::time::timeout(SETTLE, async {
            for (span, mut outcome) in self.pending {
                if span.overlaps(self.start) && *outcome.borrow() == Outcome::Pending {
                    let _ = outcome.changed().await;
                }
            }
        })
        .await;
    }
}

struct Reservation(watch::Sender<Outcome>);

impl Drop for Reservation {
    fn drop(&mut self) {
        if *self.0.borrow() == Outcome::Pending {
            // An unwind during send does not establish that nothing escaped.
            self.0.send_replace(if std::thread::panicking() {
                Outcome::Sent
            } else {
                Outcome::Cancelled
            });
        }
    }
}

impl QuietProof {
    pub(crate) fn with_capture(mut self, frame: FrameTime) -> Self {
        self.capture = Some((
            frame.epoch,
            CaptureWindow {
                prefix: frame.prefix,
                trigger: frame.arrived,
                last: frame.arrived,
            },
        ));
        self
    }

    pub(crate) fn extend_capture(&mut self, frame: FrameTime) {
        if let Some((_, span)) = &mut self.capture {
            span.last = span.last.max(frame.arrived);
        }
    }

    fn reserve(self, room: &str, epoch: u64, now: Instant) -> Option<Reservation> {
        let (origin, span) = self.capture?;
        if origin != epoch || now < self.through() {
            return None;
        }
        let mut state = self.arbiter.state.lock().ok()?;
        state.prune_guarded(now);
        if state.next_id != self.generation
            || state.competing_guarded_for_proof(Some(room), Some((epoch, span)), self.started)
        {
            return None;
        }
        #[cfg(feature = "voice-lab")]
        if !self.prefix_ready(&state, room, epoch, span.last, now) {
            return None;
        }
        state.deliveries.reserve(room, epoch, now, span)
    }

    // Keep the lock away from broadcast, diagnostics and subscribers.
    // Only a successful broadcast consumes the opportunity permanently.
    pub(crate) fn send_if_current<T, E>(
        self,
        room: &str,
        epoch: u64,
        send: impl FnOnce() -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        // The verifier waits until through() on Tokio's clock. Recheck
        // against that same clock, including when timers are virtual.
        let reservation = self.reserve(room, epoch, tokio::time::Instant::now().into_std())?;
        let sent = send();
        if sent.is_ok() {
            reservation.0.send_replace(Outcome::Sent);
        }
        Some(sent)
    }
}

#[cfg(test)]
mod tests;
