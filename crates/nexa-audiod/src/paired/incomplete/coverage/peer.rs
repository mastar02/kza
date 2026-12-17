//! One expendable HF5/HF6 check per physical source. No queue, new recording,
//! publication, text or control path. Only complete blocks can be queried.
use super::{AmbientStamp, Arc, Duration, PrivateProbe, Registration, Totals, floor::Band};
use crate::channel_comparison::{OtherRing, SealedLive};
use crate::runtime::reset::LiveWindow;
use std::sync::OnceLock;

// At 16 kHz a new opportunity is two seconds away. Late work must not
// borrow the age budget of a later observation, even during grant renewal.
const DEADLINE: Duration = Duration::from_millis(500);

/// A worker never competes for a second turn on the capture meter.
/// A single assignment is bound to the exact HF18 assessment via its
/// own ticket. It holds no samples, source, permit or reference to a meter.
#[derive(Clone, Copy)]
pub(super) struct CompletedReset {
    band: Band,
    activity: super::floor::Activity,
    speech: bool,
    active: bool,
}

impl super::Meter {
    pub(super) fn collect_reset(&mut self) {
        if let Some(&vote) = self.reset.as_ref().and_then(|slot| slot.get()) {
            vote.activity
                .update_reset(&mut self.floor.totals, vote.band, vote.speech, vote.active);
            self.reset = None;
        }
    }
}

impl PrivateProbe {
    fn current_pair(&self, owner: &super::Witness, ring: &OtherRing, totals: &Totals) -> bool {
        // A control writer can hold a watch borrow while validity is
        // checked. Re-read source identity and charge the time spent
        // checking consent before accepting a vote or another operation.
        self.active()
            && owner.live()
            && ring.still_current(totals)
            && self.position.bound.at.elapsed() < DEADLINE
    }

    /// This is the only copy of the active interval. Seal before scheduling,
    /// while the pre-roll and the grant are both still in the caller's scope.
    fn seal_window(
        &self,
        window: LiveWindow<'_>,
        ring: &OtherRing,
        totals: Totals,
        lease: u64,
        valid: &dyn Fn() -> bool,
    ) -> Option<SealedLive> {
        let grant = self.permit()?;
        if !valid() {
            return None;
        }
        let pcm = window.encode(
            totals,
            self.position,
            grant.opened,
            grant.grant.since_unix_ms,
        )?;
        if !valid() {
            return None;
        }
        let sealed = ring.seal_live(totals, lease, pcm)?;
        valid().then_some(sealed)
    }

    // Keep each observation independently revocable. Inference must never
    // hold a meter lock or mutate a snapshot already closed for publication.
    fn with_floor(
        &self,
        valid: &dyn Fn() -> bool,
        commit: impl FnOnce(&mut super::Meter) -> Option<()>,
    ) -> Option<()> {
        let grant = self.permit()?;
        let mut meter = grant.coverage.try_lock().ok()?;
        if !meter.current(self.generation, AmbientStamp::now())
            || !meter
                .start
                .is_some_and(|(_, b)| b.at <= self.position.bound.at)
            || !valid()
        {
            return None;
        }
        commit(&mut meter)
    }
}

impl Registration {
    fn peer_source(&self, probe: &PrivateProbe) -> Option<(OtherRing, u64)> {
        let grant = probe.permit()?;
        let source = grant.source.upgrade()?;
        let lease = source.lease;
        (Arc::ptr_eq(&self.identity, &source.identity)
            && grant.grant.capture_epoch == Some(lease.epoch)
            && lease.nonce == grant.grant.session.as_slice()
            && lease.since == grant.grant.since_unix_ms)
            .then(|| (source.ring.clone(), lease.number))
    }

    pub(super) fn try_peer(
        &self,
        probe: PrivateProbe,
        band: Band,
        totals: Totals,
        live: Option<super::floor::Activity>,
        window: Option<LiveWindow<'_>>,
    ) {
        let Some(check) = self.hub.peer.clone() else {
            return;
        };
        let Ok(mut slot) = self.peer_job.try_lock() else {
            return;
        };
        if slot.as_ref().is_some_and(|job| !job.is_finished()) {
            return;
        }
        let Some((ring, lease)) = self.peer_source(&probe) else {
            return;
        };
        let owner = self.peer_live.clone();
        // The mixed interval ends before its transition witness. The first
        // of those 25 frames is no longer in the ordinary 24-frame history.
        let snapshot = if band != Band::Mixed && live.is_some() {
            window.and_then(|w| {
                probe.seal_window(w, &ring, totals, lease, &|| {
                    probe.current_pair(&owner, &ring, &totals)
                })
            })
        } else {
            None
        };
        *slot = Some(tokio::task::spawn_blocking(move || {
            let valid = || probe.current_pair(&owner, &ring, &totals);
            if !valid() {
                return;
            }
            // OtherRing authenticates each block, incarnation and generation
            // under the existing lease. Wipe its copy before publishing a bit.
            let result = {
                let Some(pcm) = ring.read_while(totals, lease, &valid) else {
                    return;
                };
                if !valid() {
                    return;
                }
                check(&pcm, &valid)
            };
            let Some(speech) = result else { return };
            let ticket = snapshot.as_ref().map(|_| Arc::new(OnceLock::new()));
            let Some(()) = probe.with_floor(&valid, |meter| {
                // The previous job can complete between measure() and
                // accepting the next job. There is only one job per source.
                meter.collect_reset();
                let floor = &mut meter.floor.totals;
                let counts = band.counter(floor).as_mut()?;
                if counts.assessed >= counts.opportunities {
                    return None;
                }
                counts.assessed += 1;
                counts.speech_like += u64::from(speech);
                if let Some(activity) = live {
                    activity.update(floor, band, speech);
                }
                meter.reset = ticket.clone();
                Some(())
            }) else {
                return;
            };
            // HF18 always has first claim on the deadline. A slow or
            // revoked second read can only remove the extra comparison.
            let (Some(activity), Some(sealed), Some(ticket)) = (live, snapshot, ticket) else {
                return;
            };
            if !valid() {
                return;
            }
            let reset = {
                let Some(pcm) = ring.open_live(totals, lease, sealed) else {
                    return;
                };
                if !valid() {
                    return;
                }
                check(&pcm, &valid)
            };
            if let Some(active) = reset
                && valid()
            {
                // Complete the observation before its deadline. A block
                // already closed cannot be changed even by a valid vote.
                let _ = ticket.set(CompletedReset {
                    band,
                    activity,
                    speech,
                    active,
                });
            }
        }));
    }

    /// The room has already signalled closure. Retire any model work before
    /// acknowledging a seal or handing ownership to the next capture.
    pub(crate) async fn drain_peer(&self) {
        self.peer_live.revoke();
        let pending = self
            .peer_job
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(task) = pending {
            let _ = task.await;
        }
    }
}

#[cfg(all(test, target_os = "linux", feature = "hardware", feature = "voice-lab"))]
mod native;
