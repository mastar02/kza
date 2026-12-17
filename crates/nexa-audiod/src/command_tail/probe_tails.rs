//! PC7. Only CommandTails mutates the ledger, under its existing room lock.
//! The meter retains no utterance IDs, decisions or media. Only test builds.
use super::{CaptureControlStatus, CommandTails, Instant, Monitor, PER_ROOM, running_epoch, watch};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

// Counts accepted starts above the bitset. A slot may be reused, but the
// same word cannot recur across any admission, even after immediate closure.
// Keep at least 32 serial bits. A larger registry needs a new packing.
const _: () = assert!(PER_ROOM > 0 && PER_ROOM <= 32);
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
pub(super) struct Owner {
    ledger: Arc<Ledger>,
    source: Option<watch::Receiver<CaptureControlStatus>>,
}

impl Default for Owner {
    fn default() -> Self {
        Self {
            ledger: Arc::new(Ledger {
                opened: Instant::now(),
                word: AtomicU64::default(),
                until: Default::default(),
            }),
            source: None,
        }
    }
}

impl Owner {
    fn bound_to(mut self, source: watch::Receiver<CaptureControlStatus>) -> Self {
        self.source = Some(source);
        self
    }

    pub(super) fn admit(&self, deadline: Instant) -> Ticket {
        let bit = self.ledger.insert(deadline).unwrap_or_else(|| {
            self.invalidate();
            0
        });
        Ticket {
            ledger: Arc::clone(&self.ledger),
            bit,
        }
    }

    pub(super) fn invalidate(&self) {
        self.ledger.word.store(UNKNOWN, SeqCst);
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
pub(crate) struct Meter {
    ledger: Arc<Ledger>,
    capture: watch::Receiver<CaptureControlStatus>,
    closed: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
    previous: Option<(u64, u64)>,
}

impl CommandTails {
    // The ordinary open() has no capture source. Only this test setup can
    // establish it, before the monitor is handed to any writer or observer.
    pub(crate) fn open_metered(
        &self,
        name: &str,
        epoch: u64,
        capture: &watch::Sender<CaptureControlStatus>,
        closed: watch::Receiver<bool>,
        shutdown: watch::Receiver<bool>,
    ) -> Option<Monitor<'_>> {
        // Observe this subscription's original version. Reject a cancelled
        // registration before it can replace a working monitor.
        if *closed.borrow() || *shutdown.borrow() {
            return None;
        }
        let source = capture.subscribe();
        let running = source.borrow();
        if running_epoch(&running) != Some(epoch) {
            return None;
        }
        // No waiting for the registry with a watch read held. The capture
        // epoch cannot change while publishing the bound owner. A late
        // cancellation is also observed at attachment and every read.
        let mut rooms = self.0.try_lock().ok()?;
        if source.has_changed().ok()?
            || closed.has_changed().ok()?
            || shutdown.has_changed().ok()?
        {
            return None;
        }
        let owner = Arc::new(());
        let prior = rooms.insert(
            name.to_owned(),
            super::Room {
                owner: owner.clone(),
                epoch,
                last_voiced: false,
                closed,
                shutdown,
                entries: Vec::new(),
                activity: Owner::default().bound_to(source.clone()),
            },
        );
        drop(rooms);
        drop(running);
        // Removing an old sender can wake a waiting task.
        drop(prior);
        Some(Monitor {
            registry: self,
            room: name.to_owned(),
            owner,
        })
    }
}

impl Meter {
    /// One setup before sampling. Use the actual monitor owner, not an
    /// inferred identity based on room name, epoch or a client's request.
    pub(crate) fn attach(
        monitor: &Monitor<'_>,
        capture: watch::Receiver<CaptureControlStatus>,
    ) -> Option<Self> {
        let rooms = monitor.registry.0.try_lock().ok()?;
        let room = rooms.get(&monitor.room)?;
        let source = room.activity.source.as_ref()?;
        if !Arc::ptr_eq(&room.owner, &monitor.owner) || !source.same_channel(&capture) {
            return None;
        }
        let epoch = room.epoch;
        let mut meter = Self {
            ledger: Arc::clone(&room.activity.ledger),
            // Start at registration, not the caller's subscription version.
            // A pre-Running clone is fine. A fresh subscription after an ABA
            // transition cannot acknowledge it on the registered receiver.
            capture: source.clone(),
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

    /// Return pending now and occupied anywhere in the interval. A valid
    /// observation calls `now` exactly once, between the two SeqCst word
    /// loads in Ledger::read. A failed observation can reject before `now`
    /// (e.g. discontinuity or invalid ledger) or after it (e.g. expiry,
    /// membership change or cancellation), even with no tickets at either
    /// endpoint. Outside the caller's callback the meter needs no registry
    /// lock, wait, retry or allocation. Injected test actors may use all four.
    pub(crate) fn observe(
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
    owner.ledger.word.store(!SLOTS - STEP, SeqCst);
    assert!(owner.ledger.read(Instant::now).is_some());
    let mut ticket = owner.admit(Instant::now() + super::PENDING);
    assert_eq!(owner.ledger.read(Instant::now), None);
    ticket.finish();
    assert_eq!(owner.ledger.read(Instant::now), None);
}

#[tokio::test(start_paused = true)]
async fn pc7b_slot_overflow_stays_unknown_after_all_releases() {
    // The real registry rejects #33 upstream. Exercise the ledger directly
    // in case its capacity and the admission rule ever become inconsistent.
    let owner = Owner::default();
    let deadline = Instant::now() + super::PENDING;
    let mut tickets: Vec<_> = (0..PER_ROOM).map(|_| owner.admit(deadline)).collect();
    assert_eq!(
        owner.ledger.read(Instant::now).map(|word| word & SLOTS),
        Some(SLOTS)
    );
    let mut excess = owner.admit(deadline);
    assert_eq!(owner.ledger.read(Instant::now), None);
    excess.finish();
    for ticket in &mut tickets {
        ticket.finish();
    }
    assert_eq!(owner.ledger.read(Instant::now), None);
}
