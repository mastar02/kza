//! One expendable HF5/HF6 check per physical source. No queue, new recording,
//! publication, text or control path. Only complete blocks can be queried.
use super::{AmbientStamp, Arc, Duration, PrivateProbe, Registration, Totals, floor::Band};
use crate::channel_comparison::OtherRing;

// At 16 kHz a new opportunity is two seconds away. Late work must not
// borrow the age budget of a later observation, even during grant renewal.
const DEADLINE: Duration = Duration::from_millis(500);

impl Registration {
    fn peer_source(&self, probe: &PrivateProbe) -> Option<(OtherRing, u64)> {
        let grant = probe.permit()?;
        let rooms = self.hub.sources.try_lock().ok()?;
        let source = rooms.get(&self.room)?;
        let lease = source.lease?;
        (Arc::ptr_eq(&self.identity, &source.identity)
            && grant.grant.capture_epoch == Some(source.epoch)
            && lease.epoch == source.epoch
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
        *slot = Some(tokio::task::spawn_blocking(move || {
            let valid = || {
                owner.live()
                    && probe.position.bound.at.elapsed() < DEADLINE
                    && probe.active()
                    && ring.still_current(&totals)
            };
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
            let Some(grant) = probe.permit() else { return };
            let Ok(mut meter) = grant.coverage.try_lock() else {
                return;
            };
            let now = AmbientStamp::now();
            if !meter.current(probe.generation, now)
                || !meter
                    .start
                    .is_some_and(|(_, b)| b.at <= probe.position.bound.at)
                || !valid()
            {
                return;
            }
            if let Some(counts) = band.counter(&mut meter.floor.totals)
                && counts.assessed < counts.opportunities
            {
                counts.assessed += 1;
                counts.speech_like += u64::from(speech);
                if let Some(activity) = live {
                    activity.update(&mut meter.floor.totals, band, speech);
                }
            }
            // Never mutate a closed snapshot. If this window ended the
            // block, its result can first appear in the next full block.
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
