//! PC7. Only CommandTails mutates the ledger, under its existing room lock.
//! The meter retains no utterance IDs, decisions or media. Only test builds.
use super::{CaptureControlStatus, Instant, Monitor, PER_ROOM, running_epoch, watch};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

// Counts accepted starts above the bitset. A slot may be reused, but the
// same word cannot recur across any admission, even after immediate closure.
const STEP: u64 = 1 << PER_ROOM;
const SLOTS: u64 = STEP - 1;
const UNKNOWN: u64 = u64::MAX;

#[derive(Debug)]
struct Ledger {
    opened: Instant,
    word: AtomicU64,
    until: [AtomicU64; PER_ROOM],
}

impl Ledger {
    fn tick(&self, now: Instant) -> Option<u64> {
        now.checked_duration_since(self.opened)?
            .as_nanos()
            .try_into()
            .ok()
    }

    fn insert(&self, deadline: Instant) -> Option<u64> {
        let word = self.word.load(SeqCst);
        let index = (word & SLOTS).trailing_ones() as usize;
        let slot = self.until.get(index)?;
        let next = word.checked_add(STEP)?;
        if next | SLOTS == UNKNOWN {
            return None;
        }
        let bit = 1 << index;
        slot.store(self.tick(deadline)?, SeqCst);
        self.word.store(next | bit, SeqCst);
        Some(bit)
    }

    fn read(&self, now: impl FnOnce() -> Instant) -> Option<u64> {
        let word = self.word.load(SeqCst);
        if word == UNKNOWN {
            return None;
        }
        let t = self.tick(now())?;
        let mut slots = word & SLOTS;
        while slots != 0 {
            let until = self.until[slots.trailing_zeros() as usize].load(SeqCst);
            // A logical expiry precedes the lazy removal by begin/frame/find.
            if t >= until {
                return None;
            }
            slots &= slots - 1;
        }
        (self.word.load(SeqCst) == word).then_some(word)
    }
}

#[derive(Debug)]
pub(super) struct Owner(Arc<Ledger>);

impl Default for Owner {
    fn default() -> Self {
        Self(Arc::new(Ledger {
            opened: Instant::now(),
            word: AtomicU64::default(),
            until: Default::default(),
        }))
    }
}

impl Owner {
    pub(super) fn admit(&self, deadline: Instant) -> Ticket {
        let bit = self.0.insert(deadline).unwrap_or_else(|| {
            self.invalidate();
            0
        });
        Ticket {
            ledger: Arc::clone(&self.0),
            bit,
        }
    }

    pub(super) fn invalidate(&self) {
        self.0.word.store(UNKNOWN, SeqCst);
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.invalidate();
    }
}

#[derive(Debug)]
pub(super) struct Ticket {
    ledger: Arc<Ledger>,
    bit: u64,
}

impl Ticket {
    pub(super) fn finish(&mut self) {
        let word = self.ledger.word.load(SeqCst);
        if word != UNKNOWN {
            self.ledger.word.store(word & !self.bit, SeqCst);
        }
        self.clear_deadline();
    }

    fn clear_deadline(&mut self) {
        if self.bit != 0 {
            self.ledger.until[self.bit.trailing_zeros() as usize].store(0, SeqCst);
            self.bit = 0;
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if self.bit != 0 {
            // Removed without a verdict, including expiry during a lookup.
            self.ledger.word.store(UNKNOWN, SeqCst);
            self.clear_deadline();
        }
    }
}

#[derive(Debug)]
pub(super) struct Meter {
    ledger: Arc<Ledger>,
    capture: watch::Receiver<CaptureControlStatus>,
    closed: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
    previous: Option<(u64, u64)>,
}

impl Meter {
    /// One setup before sampling. Use the actual monitor owner, not an
    /// inferred identity based on room name, epoch or a client's request.
    pub(super) fn attach(
        monitor: &Monitor<'_>,
        capture: watch::Receiver<CaptureControlStatus>,
    ) -> Option<Self> {
        let rooms = monitor.registry.0.try_lock().ok()?;
        let room = rooms.get(&monitor.room)?;
        if !Arc::ptr_eq(&room.owner, &monitor.owner) {
            return None;
        }
        let epoch = room.epoch;
        let mut meter = Self {
            ledger: Arc::clone(&room.activity.0),
            capture,
            closed: room.closed.clone(),
            shutdown: room.shutdown.clone(),
            previous: None,
        };
        drop(rooms);
        if running_epoch(&meter.capture.borrow()) != Some(epoch)
            || *meter.closed.borrow()
            || *meter.shutdown.borrow()
        {
            return None;
        }
        let word = meter.ledger.read(Instant::now)?;
        meter.live()?;
        meter.previous = Some((0, word));
        Some(meter)
    }

    fn live(&self) -> Option<()> {
        (!self.capture.has_changed().ok()?
            && !self.closed.has_changed().ok()?
            && !self.shutdown.has_changed().ok()?)
        .then_some(())
    }

    // Return pending now and occupied anywhere in the interval. No lock,
    // wait, retry or allocation. The supplied clock allows adversarial tests
    // to deterministically interleave a complete write during a read.
    pub(super) fn observe(
        &mut self,
        frame: u64,
        now: impl FnOnce() -> Instant,
    ) -> Option<(u32, bool)> {
        let (last, before) = self.previous.take()?;
        if last.checked_add(1)? != frame {
            return None;
        }
        self.live()?;
        let after = self.ledger.read(now)?;
        self.live()?;
        self.previous = Some((frame, after));
        let pending = (after & SLOTS).count_ones();
        Some((pending, pending != 0 || before != after))
    }
}

#[tokio::test(start_paused = true)]
async fn serial_exhaustion_cannot_mimic_an_empty_interval() {
    let owner = Owner::default();
    owner.0.word.store(!SLOTS - STEP, SeqCst);
    assert!(owner.0.read(Instant::now).is_some());
    let mut ticket = owner.admit(Instant::now() + super::PENDING);
    assert_eq!(owner.0.read(Instant::now), None);
    ticket.finish();
    assert_eq!(owner.0.read(Instant::now), None);
}
