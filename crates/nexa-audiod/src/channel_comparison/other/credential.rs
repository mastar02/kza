//! One secret per lease. The optional reset reader has no handle to the
//! slot storage. Control publishes only a weak link, never a second key.
//! The capture producer never takes the reader's lock.
use super::*;
use std::sync::Weak;

pub(super) struct Credential {
    material: Zeroizing<[u8; 32]>,
    retired: AtomicBool,
    active_counter: AtomicU64,
}

impl Credential {
    pub(super) fn fresh() -> Option<Arc<Self>> {
        // Fill the final allocation directly. No stack copy of the secret.
        let mut key = Arc::new(Self {
            material: Zeroizing::new([0; 32]),
            retired: AtomicBool::new(false),
            active_counter: AtomicU64::new(0),
        });
        SystemRandom::new()
            .fill(&mut *Arc::get_mut(&mut key)?.material)
            .ok()?;
        Some(key)
    }

    pub(super) fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }

    fn available(&self) -> bool {
        !self.retired.load(Ordering::Acquire)
    }

    pub(super) fn cipher(&self) -> Option<LessSafeKey> {
        self.available().then_some(())?;
        Some(LessSafeKey::new(
            UnboundKey::new(&CHACHA20_POLY1305, &*self.material).ok()?,
        ))
    }

    // The independent sequence uses a disjoint nonce prefix. Neither an
    // abandoned reset nor its counter exhaustion can consume a peer nonce.
    pub(super) fn reserve(&self) -> Option<u64> {
        self.active_counter
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .ok()?
            .checked_add(1)
    }

    #[cfg(test)]
    pub(super) fn set_counter(&self, n: u64) {
        self.active_counter.store(n, Ordering::Relaxed);
    }
}

pub(super) struct View {
    pub(super) key: Weak<Credential>,
    pub(super) lease: u64,
    pub(super) window: (Instant, ClockSample),
}

impl State {
    pub(super) fn publish(&self, target: &Mutex<Option<View>>) {
        // No control write may wait on behalf of this extra observation.
        // On contention only a *previous* timestamp could still be seen.
        // A discarded key is unusable even through that older weak link.
        if let (Some(key), Some(window), Ok(mut reader)) =
            (self.key.as_ref(), self.window, target.try_lock())
        {
            *reader = Some(View {
                key: Arc::downgrade(key),
                lease: self.lease,
                window,
            });
        }
    }
}

/// Temporary, never sent to the job or held across inference.
pub(super) struct Access {
    pub(super) key: Arc<Credential>,
    pub(super) lease: u64,
    pub(super) opened: Instant,
    refreshed: ClockSample,
}

impl OtherRing {
    pub(super) fn access(&self, lease: u64) -> Option<Access> {
        let guard = self.0.live.try_lock().ok()?;
        let view = guard.as_ref()?;
        if lease == 0 || lease != view.lease {
            return None;
        }
        Some(Access {
            key: view.key.upgrade()?,
            lease,
            opened: view.window.0,
            refreshed: view.window.1,
        })
    }
}

impl Access {
    pub(super) fn current(&self, ring: &OtherRing, totals: &Totals) -> Option<ClockSample> {
        let now = ClockSample::now()?;
        (now.current_since(self.refreshed) && ring.still_current(totals) && self.key.available())
            .then_some(now)
    }
}
