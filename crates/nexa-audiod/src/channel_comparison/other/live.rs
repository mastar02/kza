//! HF20. A single in-place operation on caller-verified active S16. Keep
//! the key inside the lease lock, never across scheduling or inference.
//! The caller separately checks consent and age from the actual frame end.
use super::*;

const FRAMES: u32 = 25;
const LENGTH: usize = FRAMES as usize * BYTES;
const LIFETIME: Duration = Duration::from_millis(500);

impl Clock {
    pub(super) fn live_at(self, now: Self) -> bool {
        now.since(self).is_some_and(|age| age < LIFETIME)
            && now
                .wall
                .duration_since(self.wall)
                .is_ok_and(|d| d < LIFETIME)
    }
}

impl State {
    pub(super) fn live_aad(&self, totals: &Totals, issued: Clock) -> Option<Aad<[u8; 77]>> {
        let span = totals.other?;
        if totals.frames != FRAMES || totals.live > 1 || totals.generation == 0 {
            return None;
        }
        // The capture anchor can move after a gap. The authenticated end
        // and frame count define the start without assuming end % STEP == 0.
        span.end.checked_sub(STEP * u64::from(FRAMES))?;
        let block = Block {
            span,
            generation: totals.generation,
            live: totals.live,
        };
        let age = issued.monotonic.checked_duration_since(self.window?.0)?;
        let wall = issued.wall.duration_since(SystemTime::UNIX_EPOCH).ok()?;
        let mut aad = [0; 77];
        aad[..8].copy_from_slice(b"hf20live");
        aad[8..33].copy_from_slice(&block.coordinates());
        aad[33..37].copy_from_slice(&totals.frames.to_le_bytes());
        aad[37..45].copy_from_slice(&self.lease.to_le_bytes());
        aad[45..61].copy_from_slice(&age.as_nanos().to_le_bytes());
        aad[61..].copy_from_slice(&wall.as_nanos().to_le_bytes());
        Some(Aad::from(aad))
    }
}

impl OtherRing {
    fn live_clock(&self, state: &mut State, totals: &Totals, lease: u64) -> Option<Clock> {
        let now = state.current()?;
        (lease != 0 && state.lease == lease && self.still_current(totals)).then_some(now)
    }

    pub(crate) fn seal_live(
        &self,
        totals: Totals,
        lease: u64,
        mut pcm: Zeroizing<Vec<u8>>,
    ) -> Option<SealedLive> {
        if pcm.len() != LENGTH {
            return None;
        }
        let mut state = self.0.state.try_lock().ok()?;
        let issued = self.live_clock(&mut state, &totals, lease)?;
        let aad = state.live_aad(&totals, issued)?;
        let counter = state.next_counter()?;
        let tag = state
            .cipher()?
            .seal_in_place_separate_tag(nonce(counter), aad, pcm.as_mut_slice())
            .ok()?;
        // invalidate() is lock-free, including during either AEAD operation.
        if !issued.live_at(self.live_clock(&mut state, &totals, lease)?) {
            return None;
        }
        Some(SealedLive {
            issued,
            counter,
            tag,
            bytes: pcm,
        })
    }

    pub(crate) fn open_live(
        &self,
        totals: Totals,
        lease: u64,
        mut sealed: SealedLive,
    ) -> Option<Zeroizing<Vec<u8>>> {
        if sealed.bytes.len() != LENGTH {
            return None;
        }
        let mut state = self.0.state.try_lock().ok()?;
        if !sealed
            .issued
            .live_at(self.live_clock(&mut state, &totals, lease)?)
        {
            return None;
        }
        let aad = state.live_aad(&totals, sealed.issued)?;
        state
            .cipher()?
            .open_in_place_separate_tag(
                nonce(sealed.counter),
                aad,
                sealed.tag,
                sealed.bytes.as_mut_slice(),
                0..,
            )
            .ok()?;
        if !sealed
            .issued
            .live_at(self.live_clock(&mut state, &totals, lease)?)
        {
            return None;
        }
        Some(sealed.bytes)
    }
}
