//! The optional peer of an exact sequence of stereo measurements. The
//! capture side only tries the lock. Losing a seal never loses live PCM.
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use ring::{
    aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, Tag, UnboundKey},
    rand::{SecureRandom, SystemRandom},
};
use zeroize::Zeroizing;

use super::{FRAME_SAMPLES, Frame, Totals};

mod credential;
use credential::{Access, Credential, View};
mod live;

const CAPACITY: usize = 150;
const MAX_CLIP: u32 = 87;
const TTL: Duration = Duration::from_secs(3);
const HISTORY: Duration = Duration::from_secs(12);
const BYTES: usize = FRAME_SAMPLES * 2;
const STEP: u64 = FRAME_SAMPLES as u64;

// Opaque, process-local coordinates. Changing source, demand, key or
// continuity creates a different incarnation even at the same sample index.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    incarnation: NonZeroU64,
    end: u64,
}

impl fmt::Debug for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Span")
    }
}

/// An equality witness only. No position, key, PCM or right to read.
pub(crate) struct RingMark(NonZeroU64);

impl Totals {
    pub(crate) fn ring_mark(&self) -> Option<RingMark> {
        Some(RingMark(self.other?.incarnation))
    }
}

impl Span {
    pub(super) fn then(self, next: Self) -> Option<Self> {
        (self.incarnation == next.incarnation && self.end.checked_add(STEP)? == next.end)
            .then_some(next)
    }
}

// Sample coordinates, live side and demand are authenticated, so a copied,
// reordered or truncated ciphertext cannot describe a different measurement.
#[derive(Clone, Copy)]
struct Block {
    span: Span,
    generation: u64,
    live: u8,
}

impl Block {
    fn index(self) -> usize {
        ((self.span.end / STEP) % CAPACITY as u64) as usize
    }

    fn coordinates(self) -> [u8; 25] {
        let mut bytes = [0; 25];
        bytes[..8].copy_from_slice(&self.span.incarnation.get().to_le_bytes());
        bytes[8..16].copy_from_slice(&self.span.end.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.generation.to_le_bytes());
        bytes[24] = self.live;
        bytes
    }

    fn aad(self) -> Aad<[u8; 25]> {
        Aad::from(self.coordinates())
    }
}

fn nonce(count: u64) -> Nonce {
    let mut n = [0; 12];
    n[4..].copy_from_slice(&count.to_le_bytes());
    Nonce::assume_unique_for_key(n)
}

struct Slot {
    sealed: [u8; BYTES],
    tag: Tag,
    counter: u64,
    earliest: Option<Instant>,
}

impl Slot {
    fn empty() -> Self {
        Self {
            sealed: [0; BYTES],
            tag: Tag::from([0; 16]),
            counter: 0,
            earliest: None,
        }
    }

    fn open(
        &self,
        key: &LessSafeKey,
        block: Block,
        now: Instant,
        out: &mut [u8],
    ) -> Option<Instant> {
        let first = self.earliest?;
        if now.checked_duration_since(first)? >= HISTORY {
            return None;
        }
        out.copy_from_slice(self.sealed.get(..out.len())?);
        key.open_in_place_separate_tag(nonce(self.counter), block.aad(), self.tag, out, 0..)
            .ok()?;
        Some(first)
    }
}

#[derive(Clone, Copy)]
struct Clock {
    monotonic: Instant,
    wall: SystemTime,
}

impl Clock {
    fn since(self, earlier: Self) -> Option<Duration> {
        let elapsed = self.monotonic.checked_duration_since(earlier.monotonic)?;
        let wall = self.wall.duration_since(earlier.wall).ok()?;
        (wall.abs_diff(elapsed) <= Duration::from_millis(2)).then_some(elapsed)
    }
}

// A retry may improve the clock pair, never the start of a lease or the
// lower bound of a buffered read. Check expiry at the end of the last call.
#[derive(Clone, Copy)]
struct ClockSample {
    started: Instant,
    before: Instant,
    monotonic: Instant,
    wall: SystemTime,
}

impl ClockSample {
    const LIMIT: Duration = Duration::from_millis(1);

    fn now() -> Option<Self> {
        Self::sample(|| (Instant::now(), SystemTime::now(), Instant::now()))
    }

    fn sample(mut read: impl FnMut() -> (Instant, SystemTime, Instant)) -> Option<Self> {
        let mut started = None;
        let mut previous = None;
        for _ in 0..3 {
            let (before, wall, monotonic) = read();
            let first = *started.get_or_insert(before);
            if previous.is_some_and(|last| before < last)
                || monotonic.checked_duration_since(first)? >= TTL
            {
                return None;
            }
            if monotonic.checked_duration_since(before)? < Self::LIMIT {
                return Some(Self {
                    started: first,
                    before,
                    monotonic,
                    wall,
                });
            }
            previous = Some(monotonic);
        }
        None
    }

    fn clock(self) -> Clock {
        Clock {
            monotonic: self.monotonic,
            wall: self.wall,
        }
    }

    fn lower(self) -> Clock {
        Clock {
            monotonic: self.before,
            wall: self.wall,
        }
    }

    fn current_since(self, refreshed: Self) -> bool {
        // Both extremes of the possible monotonic interval must agree
        // with the wall interval. A short wait must not hide a real jump.
        self.started >= refreshed.monotonic
            && self.lower().since(refreshed.clock()).is_some()
            && self.clock().since(refreshed.lower()).is_some()
            && self
                .wall
                .duration_since(refreshed.wall)
                .is_ok_and(|d| d < TTL)
            && self
                .monotonic
                .checked_duration_since(refreshed.started)
                .is_some_and(|d| d < TTL)
    }

    // HF20 never moves the issuance origin to a retry. Preserve both bounds
    // to reject drift even when the wall read was close to one endpoint.
    fn issuance(self) -> Option<Self> {
        (self.before == self.started
            && self.monotonic.checked_duration_since(self.before)? < Self::LIMIT)
            .then_some(self)
    }

    fn live_for(self, issued: Self) -> bool {
        self.started >= issued.monotonic
            && issued.clock().live_at(self.lower())
            && issued.lower().live_at(self.clock())
    }

    #[cfg(any(test, all(target_os = "linux", feature = "hardware")))]
    fn earliest(self, opened: Instant, margin_ms: u64) -> Option<Instant> {
        let first = self.started.checked_sub(Duration::from_millis(margin_ms))?;
        (first >= opened && self.monotonic.checked_duration_since(first)? < HISTORY)
            .then_some(first)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Ticket {
    incarnation: NonZeroU64,
    earliest: Instant,
}

/// HF20. Only the worker owning this value can attempt to open it once.
/// No key, reader handle, cloning or debug representation travels with it.
pub(crate) struct SealedLive {
    issued: ClockSample,
    counter: u64,
    tag: Tag,
    bytes: Zeroizing<Vec<u8>>,
}

#[derive(Default)]
struct State {
    // A revoked/expired opaque lease remains spent, even on a late refresh.
    lease: u64,
    key: Option<Arc<Credential>>,
    counter: u64,
    window: Option<(Instant, ClockSample)>,
    slots: Vec<Slot>,
}

impl State {
    fn discard(&mut self) {
        self.window = None;
        // Revocation is visible to any operation already in progress.
        // The only long-lived strong handle is here. A synchronous AEAD
        // borrower drops its handle before returning, never in a queue.
        if let Some(key) = self.key.take() {
            key.retire();
        }
        self.slots.clear();
    }

    fn current(&mut self, owner: &OtherRing) -> Option<ClockSample> {
        self.current_with(owner, ClockSample::now)
    }

    fn current_with(
        &mut self,
        owner: &OtherRing,
        sample: impl FnOnce() -> Option<ClockSample>,
    ) -> Option<ClockSample> {
        let (_, refreshed) = self.window?;
        if let Some(now) = sample().filter(|now| now.current_since(refreshed)) {
            Some(now)
        } else {
            // Readers drop the key before inference. Revoke the span too
            // so even a completed decrypt cannot outlive a clock fault.
            owner.invalidate();
            self.discard();
            None
        }
    }

    // One sequence per key for peer fragments (zero nonce prefix).
    // Once claimed, a nonce stays spent even if the operation fails.
    fn next_counter(&mut self) -> Option<u64> {
        self.counter = self.counter.checked_add(1)?;
        Some(self.counter)
    }

    fn cipher(&self) -> Option<LessSafeKey> {
        self.key.as_ref()?.cipher()
    }
}

#[derive(Default)]
struct Inner {
    attached: AtomicBool,
    incarnation: AtomicU64,
    state: Mutex<State>,
    live: Mutex<Option<View>>,
}

#[derive(Clone, Default)]
pub(crate) struct OtherRing(Arc<Inner>);

impl fmt::Debug for OtherRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OtherRing")
    }
}

impl OtherRing {
    pub(crate) fn attach(&self) -> bool {
        !self.0.attached.swap(true, Ordering::AcqRel)
    }

    fn incarnation(&self) -> Option<NonZeroU64> {
        NonZeroU64::new(self.0.incarnation.load(Ordering::Acquire))
    }

    pub(crate) fn still_current(&self, totals: &Totals) -> bool {
        totals.ring_mark().is_some_and(|mark| self.matches(&mark))
    }

    pub(crate) fn matches(&self, mark: &RingMark) -> bool {
        self.incarnation() == Some(mark.0)
    }

    /// A changed frame boundary must be visible even if the lock is busy.
    /// Zero is terminal on exhaustion. Counters used by AEAD never reset here.
    pub(crate) fn invalidate(&self) {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .unwrap_or(0);
        self.0.incarnation.store(id, Ordering::Release);
    }

    /// Control thread only. All entropy and storage are acquired here.
    pub(crate) fn grant(&self, lease: u64) -> bool {
        self.grant_with(lease, ClockSample::now)
    }

    fn grant_with(&self, lease: u64, sample: impl FnOnce() -> Option<ClockSample>) -> bool {
        if lease == 0 {
            self.clear();
            return false;
        }
        let mut state = match self.0.state.lock() {
            Ok(state) => state,
            Err(err) => {
                self.invalidate();
                err.into_inner().discard();
                return false;
            }
        };
        if lease == state.lease {
            let Some(now) = state.current_with(self, sample) else {
                return false;
            };
            if let Some((_, refresh)) = &mut state.window {
                *refresh = now;
            }
            // Even without new frames, old ciphertext under this still
            // active key should not remain after the next control refresh.
            for slot in &mut state.slots {
                if let Some(first) = slot.earliest
                    && !now
                        .monotonic
                        .checked_duration_since(first)
                        .is_some_and(|age| age < HISTORY)
                {
                    *slot = Slot::empty();
                }
            }
            state.publish(&self.0.live);
            return true;
        }
        state.discard();
        self.invalidate();
        state.lease = lease;
        if self.incarnation().is_none() || state.slots.try_reserve_exact(CAPACITY).is_err() {
            state.discard();
            return false;
        }
        let Some(key) = Credential::fresh() else {
            state.discard();
            return false;
        };
        state.key = Some(key);
        state.counter = 0;
        state.slots.resize_with(CAPACITY, Slot::empty);
        let Some(now) = sample() else {
            state.discard();
            return false;
        };
        state.window = Some((now.monotonic, now));
        state.publish(&self.0.live);
        true
    }

    pub(crate) fn clear(&self) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.invalidate();
        state.discard();
        state.slots = Vec::new();
    }

    /// A read may include samples buffered by the driver. Unknown upstream
    /// time, or any part of its bound before this key, disables the attachment.
    #[cfg(any(test, all(target_os = "linux", feature = "hardware")))]
    pub(crate) fn snapshot(&self, margin_ms: u64) -> Option<Ticket> {
        let mut state = self.0.state.try_lock().ok()?;
        let now = state.current(self)?;
        let earliest = now.earliest(state.window?.0, margin_ms)?;
        Some(Ticket {
            incarnation: self.incarnation()?,
            earliest,
        })
    }

    pub(super) fn save(
        &self,
        ticket: Ticket,
        frame: &Frame,
        next: u64,
        offset: usize,
        pairs: &[[i16; 2]],
    ) -> Option<Span> {
        let mut state = self.0.state.try_lock().ok()?;
        let now = state.current(self)?.monotonic;
        if self.incarnation()? != ticket.incarnation
            || now.checked_duration_since(ticket.earliest)? >= HISTORY
        {
            return None;
        }
        let block = Block {
            span: Span {
                incarnation: ticket.incarnation,
                end: next.checked_sub(offset as u64)?.checked_add(STEP)?,
            },
            generation: frame.generation,
            live: frame.live,
        };
        let key = state.cipher()?;
        // One nonce per *fragment*, including a re-sealed partial frame.
        let count = state.next_counter()?;
        let slot = state.slots.get_mut(block.index())?;
        let mut bytes = Zeroizing::new([0; BYTES]);
        let earliest = if offset == 0 {
            ticket.earliest
        } else {
            let previous = frame.other?;
            if previous.incarnation != ticket.incarnation || previous.end != next {
                return None;
            }
            slot.open(&key, block, now, &mut bytes[..offset * 2])?
                .min(ticket.earliest)
        };
        let length = (offset + pairs.len()) * 2;
        let data = bytes.get_mut(..length)?;
        let other = 1 - usize::from(frame.live);
        for (dst, pair) in data[offset * 2..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(pairs)
        {
            *dst = pair[other].to_le_bytes();
        }
        let tag = key
            .seal_in_place_separate_tag(nonce(count), block.aad(), data)
            .ok()?;
        slot.sealed[..length].copy_from_slice(data);
        slot.tag = tag;
        slot.counter = count;
        slot.earliest = Some(earliest);
        Some(Span {
            incarnation: ticket.incarnation,
            end: next + pairs.len() as u64,
        })
    }

    /// Recheck the same key and origin at every block and once on exit.
    /// Never hold the lock across allocation or across the whole clip.
    pub(crate) fn read(&self, totals: Totals, lease: u64) -> Option<Zeroizing<Vec<u8>>> {
        self.read_while(totals, lease, &|| true)
    }

    pub(crate) fn read_while(
        &self,
        totals: Totals,
        lease: u64,
        valid: &dyn Fn() -> bool,
    ) -> Option<Zeroizing<Vec<u8>>> {
        let last = totals.other?;
        if lease == 0
            || !(1..=MAX_CLIP).contains(&totals.frames)
            || self.incarnation()? != last.incarnation
        {
            return None;
        }
        let first = last.end.checked_sub(STEP * u64::from(totals.frames - 1))?;
        let length = totals.frames as usize * BYTES;
        let mut out = Zeroizing::new(Vec::new());
        out.try_reserve_exact(length).ok()?;
        out.resize(length, 0);
        let mut earliest = None;
        for (i, dst) in out.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
            if !valid() {
                return None;
            }
            let mut state = self.0.state.try_lock().ok()?;
            let now = state.current(self)?.monotonic;
            if state.lease != lease || self.incarnation()? != last.incarnation {
                return None;
            }
            let block = Block {
                span: Span {
                    incarnation: last.incarnation,
                    end: first + STEP * i as u64,
                },
                generation: totals.generation,
                live: totals.live,
            };
            let start = state
                .slots
                .get(block.index())?
                .open(&state.cipher()?, block, now, dst)?;
            earliest = Some(start.min(earliest.unwrap_or(start)));
        }
        let mut state = self.0.state.try_lock().ok()?;
        let age = state
            .current(self)?
            .monotonic
            .checked_duration_since(earliest?)?;
        (age < HISTORY && state.lease == lease && self.incarnation()? == last.incarnation)
            .then_some(out)
    }
}

#[cfg(test)]
mod tests;
