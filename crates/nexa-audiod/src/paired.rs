//! Optional comparison for a winning turn, plus independent encrypted
//! diagnostics for incomplete primary endpoints. Neither diagnostic is
//! available to subscribers over the public AudioService.
mod incomplete;
#[cfg(test)]
mod tests;
mod transport;

pub use incomplete::PrivateProbe;
pub(crate) use incomplete::{Audience, Position, Rejected};

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nexa_proto::{
    pair,
    v1::{AudioUtterance, ReviewFetch, ReviewGrant, ReviewSealed, UtteranceKind},
};
use ring::digest::{SHA256, digest};
use tokio::sync::watch;
use tonic::{Request, transport::server::UdsConnectInfo};

use crate::{
    channel_comparison::{OtherRing, Totals},
    dsp::FRAME_SAMPLES,
    ring::CaptureProducer,
};

const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];
const MAX_MS: u64 = 2_000;

type PeerMeter = dyn Fn(&[u8], &dyn Fn() -> bool) -> Option<bool> + Send + Sync;

#[derive(Default, Clone)]
pub(crate) struct Hub {
    // Only a current ambient subscription from the same process which owns
    // brain.sock can witness a session. Ordinary subscribers prove nothing.
    listeners: Arc<watch::Sender<BTreeMap<i32, Witness>>>,
    sources: Arc<Mutex<BTreeMap<String, Source>>>,
    diagnostics: Arc<incomplete::Directory>,
    peer: Option<Arc<PeerMeter>>,
}

/// Same PID may subscribe again before the old task exits. Use pointer
/// identity to reject its predecessor even between grant renewals. The
/// inference worker only reads the flag, never the subscriber map.
#[derive(Clone, Debug)]
struct Witness(Arc<AtomicBool>);

impl PartialEq for Witness {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Witness {
    fn revoke(&self) {
        self.0.store(false, Ordering::Release);
    }

    fn live(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

pub(crate) struct Subscription {
    hub: Hub,
    pid: i32,
    instance: Witness,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        self.instance.revoke();
        self.hub.listeners.send_if_modified(|map| {
            if map.get(&self.pid) == Some(&self.instance) {
                map.remove(&self.pid);
                true
            } else {
                false
            }
        });
    }
}

impl Hub {
    #[cfg(all(target_os = "linux", feature = "hardware"))]
    pub(crate) fn with_peer_meter(&mut self, model: std::path::PathBuf) {
        match crate::hw::onnx::peer::Model::load(&model) {
            Some(snapshot) => {
                self.peer = Some(Arc::new(move |pcm, valid| snapshot.assess(pcm, valid)))
            }
            None => tracing::warn!("optional private peer meter unavailable"),
        }
    }

    pub(crate) fn subscriber<T>(&self, request: &Request<T>) -> Option<Subscription> {
        let cred = request
            .extensions()
            .get::<UdsConnectInfo>()?
            .peer_cred
            .as_ref()?;
        if cred.uid() != rustix::process::geteuid().as_raw() {
            return None;
        }
        self.add(cred.pid().filter(|pid| *pid > 0)?)
    }

    fn add(&self, pid: i32) -> Option<Subscription> {
        let instance = Witness(Arc::new(AtomicBool::new(true)));
        let added = self.listeners.send_if_modified(|map| {
            if map.len() >= 8 && !map.contains_key(&pid) {
                return false;
            }
            if let Some(old) = map.insert(pid, instance.clone()) {
                old.revoke();
            }
            true
        });
        added.then(|| Subscription {
            hub: self.clone(),
            pid,
            instance,
        })
    }
}

struct Source {
    epoch: u64,
    identity: Arc<()>,
    ring: OtherRing,
    incomplete: incomplete::Lane,
    lease: Option<Arc<BoundSource>>,
    slots: [Option<Slot>; pair::IN_FLIGHT_PER_ROOM],
}

// The directory owns the one long-lived reference. The private probe has
// a weak route to its source alone. No lookup in another room's critical
// section, and no permission or PCM in the job after the route is revoked.
struct BoundSource {
    identity: Arc<()>,
    ring: OtherRing,
    lease: Lease,
}

impl Source {
    fn current_lease(&self) -> Option<Lease> {
        Some(self.lease.as_ref()?.lease)
    }

    fn unbind(&mut self) {
        self.lease = None;
        self.incomplete.clear();
        self.ring.clear();
        self.slots.fill_with(|| None);
    }

    fn bind(&mut self, lease: Lease) -> Option<()> {
        if self.epoch != lease.epoch {
            return None;
        }
        if self
            .current_lease()
            .is_some_and(|previous| previous != lease)
        {
            // Renew only the complete session, epoch and lower bound.
            // Equal low 64 bits are not enough to reuse the ring key.
            self.unbind();
        }
        self.ring.grant(lease.number).then_some(())?;
        self.lease.get_or_insert_with(|| {
            Arc::new(BoundSource {
                identity: self.identity.clone(),
                ring: self.ring.clone(),
                lease,
            })
        });
        Some(())
    }

    fn discard_expired(&mut self, now: Instant) {
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|s| s.expires <= now) {
                *slot = None;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Lease {
    nonce: [u8; 16],
    epoch: u64,
    since: u64,
    number: u64,
}

struct Slot {
    expires: Instant,
    utterance: String,
    captured: u64,
    start: u64,
    totals: Totals,
    samples: u32,
    live: u32,
    hash: [u8; 32],
}

pub(crate) struct Registration {
    hub: Hub,
    room: String,
    incomplete: incomplete::Reader,
    identity: Arc<()>,
    peer_job: Mutex<Option<tokio::task::JoinHandle<()>>>,
    peer_live: Witness,
}

impl Drop for Registration {
    fn drop(&mut self) {
        // Also covers cancellation of the outer future. Do not wait for
        // the directory lock to invalidate an in-flight local probe.
        self.peer_live.revoke();
        if let Some(job) = self
            .peer_job
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            job.abort();
        }
        if let Ok(mut rooms) = self.hub.sources.lock()
            && rooms
                .get(&self.room)
                .is_some_and(|s| Arc::ptr_eq(&s.identity, &self.identity))
            && let Some(old) = rooms.remove(&self.room)
        {
            old.ring.clear();
        }
    }
}

impl Hub {
    pub(crate) fn register(
        &self,
        producer: &mut CaptureProducer,
        room: &str,
        epoch: u64,
        closed: watch::Receiver<bool>,
    ) -> Option<Registration> {
        if !ROOMS.contains(&room) {
            return None;
        }
        let ring = OtherRing::default();
        let identity = Arc::new(());
        let incomplete = incomplete::Lane::new(closed);
        let reader = incomplete.reader();
        let mut rooms = self.sources.lock().ok()?;
        if let Some(old) = rooms.insert(
            room.to_owned(),
            Source {
                epoch,
                identity: identity.clone(),
                ring: ring.clone(),
                incomplete,
                lease: None,
                slots: std::array::from_fn(|_| None),
            },
        ) {
            old.ring.clear();
        }
        self.diagnostics.replace(room, &reader);
        producer.set_other(ring);
        Some(Registration {
            hub: self.clone(),
            room: room.to_owned(),
            incomplete: reader,
            identity,
            peer_job: Mutex::default(),
            peer_live: Witness(Arc::new(AtomicBool::new(true))),
        })
    }

    /// Called just before broadcast. Never contend with comparison work.
    pub(crate) fn note(&self, u: &AudioUtterance, totals: Totals) {
        // A room tie does not change which physical device produced these
        // samples. The winner alone publishes a Command. Never combine rooms.
        if u.kind() != UtteranceKind::Command
            || u.leading_speech_cut
            || u.continues_segment
            || !u.follow_up_of.is_empty()
            || u.sample_rate != 16000
            || u.pcm_f32le.is_empty()
            || !u.pcm_f32le.len().is_multiple_of(FRAME_SAMPLES * 4)
            || u.pcm_f32le.len() > 87 * FRAME_SAMPLES * 4
            || u.utterance_id.len() != 36
        {
            return;
        }
        let Some(live) = u.channels.as_ref().and_then(|r| r.live_channel) else {
            return;
        };
        let Ok(mut rooms) = self.sources.try_lock() else {
            return;
        };
        let Some(source) = rooms.get_mut(&u.room_id) else {
            return;
        };
        let Some(lease) = source.current_lease() else {
            return;
        };
        let samples = u.pcm_f32le.len() / 4;
        if u.capture_epoch != lease.epoch
            || source.epoch != lease.epoch
            || u.audio_start_bound_unix_ms <= lease.since
            || u.audio_start_bound_unix_ms > u.captured_at_unix_ms
            || totals.report(samples).as_ref() != u.channels.as_ref()
        {
            return;
        }
        let now = Instant::now();
        source.discard_expired(now);
        if source
            .slots
            .iter()
            .flatten()
            .any(|s| s.utterance == u.utterance_id)
        {
            return;
        }
        let Some(slot) = source.slots.iter_mut().find(|s| s.is_none()) else {
            return;
        };
        let mut hash = [0; 32];
        hash.copy_from_slice(digest(&SHA256, &u.pcm_f32le).as_ref());
        *slot = Some(Slot {
            expires: now + Duration::from_millis(MAX_MS),
            utterance: u.utterance_id.clone(),
            captured: u.captured_at_unix_ms,
            start: u.audio_start_bound_unix_ms,
            totals,
            samples: samples as u32,
            live,
            hash,
        });
    }
}

struct Window {
    hub: Hub,
    epoch: u64,
    grant: Option<Arc<ReviewGrant>>,
    incomplete: Option<incomplete::Sink>,
    lease: Option<Lease>,
    renewed: Instant,
    bound: usize,
}

impl Window {
    fn new(hub: Hub, epoch: u64) -> Self {
        Self {
            hub,
            epoch,
            grant: None,
            incomplete: None,
            lease: None,
            renewed: Instant::now(),
            bound: 0,
        }
    }

    fn refresh(&mut self, grant: ReviewGrant, now: u64) -> Option<()> {
        self.refresh_at(grant, now, crate::runtime::AmbientStamp::now())
    }

    fn refresh_at(
        &mut self,
        grant: ReviewGrant,
        now: u64,
        received: crate::runtime::AmbientStamp,
    ) -> Option<()> {
        if grant.capture_epoch != Some(self.epoch)
            || grant.since_unix_ms == 0
            || grant.since_unix_ms > grant.issued_at_unix_ms
            || now.checked_sub(grant.issued_at_unix_ms)? >= MAX_MS
            || grant.room_ids.is_empty()
            || grant.room_ids.len() > ROOMS.len()
            || grant
                .room_ids
                .iter()
                .enumerate()
                .any(|(i, r)| !ROOMS.contains(&r.as_str()) || grant.room_ids[..i].contains(r))
        {
            return None;
        }
        let nonce: [u8; 16] = grant.session.as_slice().try_into().ok()?;
        let lease = Lease {
            nonce,
            epoch: self.epoch,
            since: grant.since_unix_ms,
            number: u64::from_le_bytes(nonce[..8].try_into().ok()?),
        };
        if lease.number == 0
            || self.lease.is_some_and(|x| x != lease)
            || self.grant.as_ref().is_some_and(|g| {
                grant.room_ids != g.room_ids || grant.issued_at_unix_ms <= g.issued_at_unix_ms
            })
        {
            return None;
        }
        self.lease = Some(lease);
        let grant = Arc::new(grant);
        if let Some(sink) = &mut self.incomplete
            && !sink.advance(self.grant.as_deref(), &grant, received)
        {
            self.incomplete = None;
        }
        let mut rooms = self.hub.sources.lock().ok()?;
        let mut bound = 0;
        for (id, source) in rooms.iter_mut() {
            if source.epoch == self.epoch && grant.room_ids.contains(id) {
                source.bind(lease)?;
                if let Some(sink) = &self.incomplete {
                    source
                        .incomplete
                        .renew(&grant, sink, received, source.lease.as_ref()?);
                } else {
                    source.incomplete.clear();
                }
                bound += 1;
                source.discard_expired(Instant::now());
            }
        }
        drop(rooms);
        if self.bound != bound {
            self.bound = bound;
            tracing::info!(bound, "private paired capture sources changed");
        }
        self.grant = Some(grant);
        self.renewed = Instant::now();
        Some(())
    }

    fn reply(&self, request: &ReviewFetch, now: u64) -> Option<ReviewSealed> {
        let lease = self.lease?;
        let grant = self.grant.as_ref()?;
        if self.renewed.elapsed() >= Duration::from_millis(MAX_MS)
            || request.capture_epoch != Some(self.epoch)
            || request.session != grant.session
            || !grant.room_ids.contains(&request.room_id)
            || now.checked_sub(grant.issued_at_unix_ms)? >= MAX_MS
            || request.audio_start_bound_unix_ms <= lease.since
            || now.checked_sub(request.captured_at_unix_ms)? >= 10_000
            || now.checked_sub(request.audio_start_bound_unix_ms)? >= 20_000
        {
            return None;
        }
        let (ring, slot) = {
            let mut sources = self.hub.sources.lock().ok()?;
            let source = sources.get_mut(&request.room_id)?;
            if source.current_lease() != Some(lease) || source.epoch != self.epoch {
                return None;
            }
            let slot = source.slots.iter_mut().find(|s| {
                s.as_ref()
                    .is_some_and(|s| s.utterance == request.utterance_id)
            })?;
            (source.ring.clone(), slot.take()?)
        };
        if slot.expires <= Instant::now()
            || request.captured_at_unix_ms != slot.captured
            || request.audio_start_bound_unix_ms != slot.start
            || request.live_channel != slot.live
            || request.samples != slot.samples
            || request.active_sha256 != slot.hash
        {
            return None;
        }
        let pcm = ring.read(slot.totals, lease.number)?;
        let sealed = pair::seal(request, pcm)?;
        (slot.expires > Instant::now()).then_some(sealed)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        if let Some(lease) = self.lease
            && let Ok(mut rooms) = self.hub.sources.lock()
        {
            for source in rooms
                .values_mut()
                .filter(|s| s.current_lease() == Some(lease))
            {
                source.unbind();
            }
        }
        if self.bound > 0 {
            tracing::info!("private paired capture closed");
        }
    }
}
