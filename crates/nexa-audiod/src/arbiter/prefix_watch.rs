//! VT4-B. Only a simulated arbiter with an explicit roster observes
//! peer progress. Nothing in this experiment can authorize a primary.

use super::prefix_guard_lab::{Ledger, State as Verdict};
use super::{QuietProof, State, WakeArbiter};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;

const BUDGET: Duration = Duration::from_millis(1280);

#[derive(Debug)]
pub(super) struct Watch {
    pub(super) ledger: Ledger,
    changed: watch::Sender<()>,
    waits: u64,
}

pub(crate) struct Progress {
    shared: Arc<Mutex<State>>,
    ticket: u64,
}

impl Progress {
    fn update(&self, action: impl FnOnce(&mut Ledger, u64)) {
        if let Ok(mut state) = self.shared.lock()
            && let Some(watch) = &mut state.prefix
        {
            action(&mut watch.ledger, self.ticket);
            watch.changed.send_replace(());
        }
    }

    pub(crate) fn invalidate(&self) {
        self.update(Ledger::invalidate);
    }

    pub(crate) fn resolved(&self, arrived: Option<Instant>, voiced: bool) {
        if let Some(at) = arrived {
            self.update(|ledger, t| ledger.advance(t, at, voiced));
        } else {
            self.invalidate();
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        self.update(Ledger::close);
    }
}

impl WakeArbiter {
    #[must_use]
    pub fn synthetic_prefix_guard(rooms: &[&str]) -> Self {
        let state = State {
            prefix: Some(Watch {
                ledger: Ledger::new(rooms),
                changed: watch::Sender::new(()),
                waits: 0,
            }),
            ..Default::default()
        };
        Self {
            state: Arc::new(Mutex::new(state)),
            ..Default::default()
        }
    }

    #[must_use]
    pub fn synthetic_prefix_waits(&self) -> u64 {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.prefix.as_ref().map(|p| p.waits))
            .unwrap_or_default()
    }

    pub(crate) fn prefix_progress(&self, room: &str, epoch: u64) -> Option<Progress> {
        let mut s = self.state.lock().ok()?;
        let watch = s.prefix.as_mut()?;
        let ticket = watch.ledger.open(room, epoch)?;
        watch.changed.send_replace(());
        Some(Progress {
            shared: self.state.clone(),
            ticket,
        })
    }
}

fn verdict(
    watch: &Watch,
    token: u64,
    owner: &str,
    epoch: u64,
    last: Instant,
    now: Instant,
) -> Verdict {
    if now.saturating_duration_since(last) > BUDGET {
        return Verdict::Invalid;
    }
    watch.ledger.check(token, owner, epoch, last)
}

impl QuietProof {
    // Waiting is advisory. Reservation rechecks the ledger atomically with
    // generation, capture and delivery history, even after cancellation.
    pub(super) fn prefix_ready(
        &self,
        state: &State,
        owner: &str,
        epoch: u64,
        last: Instant,
        now: Instant,
    ) -> bool {
        match (&state.prefix, self.prefix_token) {
            (None, None) => true,
            (Some(watch), Some(token)) => {
                verdict(watch, token, owner, epoch, last, now) == Verdict::Clear
            }
            _ => false,
        }
    }

    pub(crate) async fn wait_prefix(&self, owner: &str, epoch: u64) {
        let (Some(token), Some((origin, span))) = (self.prefix_token, self.capture) else {
            return;
        };
        if origin != epoch {
            return;
        }
        let Some(deadline) = span.last.checked_add(BUDGET) else {
            return;
        };
        let mut counted = false;
        loop {
            let mut changes = {
                let Ok(mut state) = self.arbiter.state.lock() else {
                    return;
                };
                if state.next_id != self.generation {
                    return;
                }
                let Some(watch) = &mut state.prefix else {
                    return;
                };
                let now = tokio::time::Instant::now().into_std();
                if verdict(watch, token, owner, epoch, span.last, now) != Verdict::Pending
                    || now >= deadline
                {
                    return;
                }
                if !counted {
                    counted = true;
                    watch.waits = watch.waits.saturating_add(1);
                }
                // Subscribe under the ledger lock. Producers never wait
                // for a consumer or hold this lock over an await.
                watch.changed.subscribe()
            };
            if !matches!(
                tokio::time::timeout_at(deadline.into(), changes.changed()).await,
                Ok(Ok(()))
            ) {
                return;
            }
        }
    }
}
