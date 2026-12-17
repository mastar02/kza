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

#[cfg(test)]
mod tests {
    use std::pin::{Pin, pin};
    use std::sync::Arc;
    use std::task::{Context, Wake, Waker};
    use std::time::{Duration, Instant};

    use futures_util::FutureExt;
    use tokio::{sync::Notify, time};

    use super::{Progress, QuietProof, WakeArbiter};
    use crate::arbiter::{ArbitrationOutcome, FrameTime, WakeClaim};

    const EPOCH: u64 = 7;
    const DESK: &str = "desk";
    const PEER: &str = "living";
    // Frames 24..37. Quiet through 1500 ms from trigger, budget from arrival 37.
    const GAP: Duration = Duration::from_millis(460);
    const LIMIT: Duration = Duration::from_millis(1280);
    const NS: Duration = Duration::from_nanos(1);

    fn now() -> Instant {
        time::Instant::now().into_std()
    }

    fn frame(arrival: Instant) -> FrameTime {
        FrameTime::new(now(), arrival).in_epoch(EPOCH)
    }

    async fn reach(t: Instant) {
        if t > now() {
            time::advance(t - now()).await;
        }
        assert_eq!(now(), t);
    }

    struct Scene {
        arb: WakeArbiter,
        _owner: Progress,
        peer: Progress,
        proof: QuietProof,
        last: Instant,
    }

    async fn scene(contact: bool) -> Scene {
        let arb = WakeArbiter::synthetic_prefix_guard(&[DESK, PEER]);
        let owner = arb.prefix_progress(DESK, EPOCH).unwrap();
        let peer = arb.prefix_progress(PEER, EPOCH).unwrap();
        owner.resolved(Some(now()), false);
        peer.resolved(Some(now()), false);
        let mut proof = arb
            .quiet_proof(now(), Duration::ZERO)
            .unwrap()
            .with_capture(frame(now()));
        for i in 1..=13 {
            time::advance(Duration::from_millis(80)).await;
            peer.resolved(Some(now()), contact && i == 13);
        }
        let last = now();
        // The final frame was queued before it was processed.
        time::advance(Duration::from_millis(20)).await;
        owner.resolved(Some(last), false);
        proof.extend_capture(frame(last));
        assert_eq!(proof.through(), last + GAP);
        Scene {
            arb,
            _owner: owner,
            peer,
            proof,
            last,
        }
    }

    // Re-polling after a ledger change could conceal a lost notification.
    // Observe the registered waker first, including after re-subscription.
    struct Signal(Notify);

    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.0.notify_one();
        }
    }

    impl Signal {
        fn fired(&self) -> bool {
            self.0.notified().now_or_never().is_some()
        }
    }

    fn parked(wait: Pin<&mut impl Future<Output = ()>>) -> Arc<Signal> {
        let signal = Arc::new(Signal(Notify::new()));
        let waker = Waker::from(signal.clone());
        assert!(wait.poll(&mut Context::from_waker(&waker)).is_pending());
        assert!(!signal.fired());
        signal
    }

    fn blocked(proof: QuietProof, epoch: u64) {
        assert!(
            proof
                .send_if_current(DESK, epoch, || -> Result<(), ()> {
                    panic!("unproven secondary reached broadcast")
                })
                .is_none()
        );
    }

    fn delivered(proof: QuietProof) {
        assert_eq!(
            proof.send_if_current(DESK, EPOCH, || Ok::<_, ()>(7)),
            Some(Ok(7))
        );
    }

    fn primary(arb: &WakeArbiter, peer: &Progress) -> WakeClaim {
        let claim = arb.begin_with_lead(PEER, frame(now()), 0.9, 0.1, [0.; 2]);
        // Same ordering as process_frames: first register, then resolve.
        peer.resolved(Some(now()), true);
        claim
    }

    fn won(claim: WakeClaim) {
        let (decision, reserve, evidence) = claim.finish_capture(0.1, frame(now()), true);
        assert_eq!(decision, ArbitrationOutcome::Won);
        assert!(reserve.is_none() && evidence.alone);
    }

    #[tokio::test(start_paused = true)]
    async fn one_contact_mark_releases_only_on_the_fifteenth_new_frame() {
        let s = scene(true).await;
        reach(s.proof.through()).await;
        {
            let mut wait = pin!(s.proof.wait_prefix(DESK, EPOCH));
            for i in 1..=15 {
                let signal = parked(wait.as_mut());
                let at = s.last + Duration::from_millis(i * 80);
                // The first five arrivals can be in the peer's backlog.
                reach(at.max(now())).await;
                assert!(!signal.fired());
                s.peer.resolved(Some(at), i <= 4);
                assert!(signal.fired());
                assert_eq!(s.arb.synthetic_prefix_waits(), 1);
            }
            assert!(wait.now_or_never().is_some());
        }
        assert_eq!(now() - s.last, Duration::from_millis(1200));
        delivered(s.proof);
    }

    #[tokio::test(start_paused = true)]
    async fn missing_arrival_wakes_and_invalidates_even_if_the_peer_already_resumed() {
        let s = scene(false).await;
        reach(s.proof.through()).await;
        {
            // The peer is exactly at the cutoff with no voiced frame.
            let mut wait = pin!(s.proof.wait_prefix(DESK, EPOCH));
            let signal = parked(wait.as_mut());
            s.peer.resolved(None, false);
            assert!(signal.fired());
            assert!(s.arb.quiet_proof(now(), Duration::ZERO).is_none());
            s.peer.resolved(Some(now()), false);
            assert!(wait.now_or_never().is_some());
        }
        assert!(s.proof.current() && s.arb.quiet_proof(now(), Duration::ZERO).is_some());
        blocked(s.proof, EPOCH);
    }

    #[tokio::test(start_paused = true)]
    async fn same_epoch_replacement_after_clear_invalidates_the_reservation() {
        let s = scene(false).await;
        reach(s.proof.through()).await;
        s.peer.resolved(Some(now()), false);
        assert!(s.proof.wait_prefix(DESK, EPOCH).now_or_never().is_some());
        assert_eq!(s.arb.synthetic_prefix_waits(), 0);
        let next = s.arb.prefix_progress(PEER, EPOCH).unwrap();
        next.resolved(Some(now()), false);
        drop(s.peer);
        assert!(s.proof.current() && s.arb.quiet_proof(now(), Duration::ZERO).is_some());
        blocked(s.proof, EPOCH);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_peer_cannot_restart_the_deadline_with_a_notification() {
        let s = scene(true).await;
        reach(s.proof.through()).await;
        {
            let mut wait = pin!(s.proof.wait_prefix(DESK, EPOCH));
            let first = parked(wait.as_mut());
            reach(s.last + Duration::from_millis(720)).await;
            s.peer.resolved(Some(now()), false);
            assert!(first.fired());
            let timer = parked(wait.as_mut());
            reach(s.last + LIMIT - Duration::from_millis(1)).await;
            assert!(!timer.fired());
            // Leave the actual wait parked. Only its Tokio timer can wake it.
            time::timeout(Duration::from_millis(5), timer.0.notified())
                .await
                .unwrap();
            assert!((LIMIT..=LIMIT + Duration::from_millis(1)).contains(&(now() - s.last)));
            assert!(wait.now_or_never().is_some());
        }
        assert_eq!(s.arb.synthetic_prefix_waits(), 1);
        blocked(s.proof, EPOCH);
    }

    #[tokio::test(start_paused = true)]
    async fn clear_prefix_cannot_bypass_quiet_time_capture_epoch_or_handoff_budget() {
        for (elapsed, epoch, permitted) in [
            (GAP - NS, EPOCH, false),
            (GAP, EPOCH, true),
            (GAP, EPOCH + 1, false),
            (LIMIT, EPOCH, true),
            (LIMIT + NS, EPOCH, false),
        ] {
            let s = scene(false).await;
            reach(s.last + elapsed.min(GAP)).await;
            s.peer.resolved(Some(now()), false);
            assert!(s.proof.wait_prefix(DESK, EPOCH).now_or_never().is_some());
            assert_eq!(s.arb.synthetic_prefix_waits(), 0);
            reach(s.last + elapsed).await;
            if permitted {
                delivered(s.proof);
            } else {
                blocked(s.proof, epoch);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_primary_invalidates_both_a_parked_and_an_already_ready_secondary() {
        for pending in [true, false] {
            let s = scene(pending).await;
            reach(s.proof.through()).await;
            if pending {
                let mut wait = pin!(s.proof.wait_prefix(DESK, EPOCH));
                let signal = parked(wait.as_mut());
                time::advance(Duration::from_millis(100)).await;
                let claim = primary(&s.arb, &s.peer);
                assert!(signal.fired());
                // The prefix still contains contact. Only generation changed.
                assert!(wait.now_or_never().is_some());
                won(claim);
            } else {
                s.peer.resolved(Some(now()), false);
                assert!(s.proof.wait_prefix(DESK, EPOCH).now_or_never().is_some());
                time::advance(Duration::from_millis(100)).await;
                drop(primary(&s.arb, &s.peer));
            }
            assert_eq!(s.arb.synthetic_prefix_waits(), u64::from(pending));
            assert!(!s.proof.current());
            blocked(s.proof, EPOCH);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_a_parked_wait_neither_reserves_nor_delays_a_primary() {
        let s = scene(true).await;
        reach(s.proof.through()).await;
        let receivers = || {
            let state = s.arb.state.lock().unwrap();
            state.prefix.as_ref().unwrap().changed.receiver_count()
        };
        {
            let mut wait = pin!(s.proof.wait_prefix(DESK, EPOCH));
            parked(wait.as_mut());
            assert_eq!(receivers(), 1);
        }
        assert_eq!(receivers(), 0);
        blocked(s.proof, EPOCH);
        let claim = primary(&s.arb, &s.peer);
        assert!(claim.in_flight.is_none());
        won(claim);
        assert_eq!(now(), s.last + GAP);
    }

    #[tokio::test(start_paused = true)]
    async fn a_primary_during_broadcast_observes_only_a_successful_reservation() {
        for sent in [false, true] {
            let s = scene(false).await;
            reach(s.proof.through()).await;
            s.peer
                .resolved(Some(now() - Duration::from_millis(80)), false);
            assert!(s.proof.wait_prefix(DESK, EPOCH).now_or_never().is_some());
            let mut pending = None;
            let outcome = if sent { Ok(7) } else { Err(8) };
            let result = s.proof.send_if_current(DESK, EPOCH, || {
                assert!(s.arb.state.try_lock().is_ok());
                let claim = primary(&s.arb, &s.peer);
                assert!(claim.in_flight.is_some());
                pending = Some(claim);
                outcome
            });
            assert_eq!(result, Some(outcome));
            let mut claim = pending.unwrap();
            assert!(claim.settle_delivery(frame(now())).now_or_never().is_some());
            if sent {
                let (decision, reserve, _) = claim.finish_capture(0.1, frame(now()), true);
                assert_eq!(
                    decision,
                    ArbitrationOutcome::Yielded {
                        winner_room: DESK.into()
                    }
                );
                assert!(reserve.is_none());
            } else {
                won(claim);
            }
            assert_eq!(now(), s.last + GAP);
        }
    }
}
