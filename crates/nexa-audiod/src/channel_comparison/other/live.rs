//! HF20. A single in-place operation on caller-verified active S16. Keep
//! each synchronous use of the key local, never across scheduling or inference.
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

// A fixed, nonzero prefix separates this sequence from every peer fragment
// even if both counters are equal. The lease key is unchanged on renewal.
pub(super) fn live_nonce(counter: u64) -> Nonce {
    let mut n = *b"HF20........";
    n[4..].copy_from_slice(&counter.to_le_bytes());
    Nonce::assume_unique_for_key(n)
}

impl Access {
    pub(super) fn live_aad(&self, totals: &Totals, issued: ClockSample) -> Option<Aad<[u8; 93]>> {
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
        let issued = issued.issuance()?;
        let age = issued.before.checked_duration_since(self.opened)?;
        let end = issued.monotonic.checked_duration_since(self.opened)?;
        let wall = issued.wall.duration_since(SystemTime::UNIX_EPOCH).ok()?;
        let mut aad = [0; 93];
        aad[..8].copy_from_slice(b"hf20live");
        aad[8..33].copy_from_slice(&block.coordinates());
        aad[33..37].copy_from_slice(&totals.frames.to_le_bytes());
        aad[37..45].copy_from_slice(&self.lease.to_le_bytes());
        aad[45..61].copy_from_slice(&age.as_nanos().to_le_bytes());
        aad[61..77].copy_from_slice(&wall.as_nanos().to_le_bytes());
        aad[77..].copy_from_slice(&end.as_nanos().to_le_bytes());
        Some(Aad::from(aad))
    }
}

impl OtherRing {
    pub(crate) fn seal_live(
        &self,
        totals: Totals,
        lease: u64,
        mut pcm: Zeroizing<Vec<u8>>,
    ) -> Option<SealedLive> {
        if pcm.len() != LENGTH {
            return None;
        }
        let access = self.access(lease)?;
        let issued = access.current(self, &totals)?.issuance()?;
        let aad = access.live_aad(&totals, issued)?;
        let counter = access.key.reserve()?;
        let tag = access
            .key
            .cipher()?
            .seal_in_place_separate_tag(live_nonce(counter), aad, pcm.as_mut_slice())
            .ok()?;
        // invalidate() is lock-free, including during either AEAD operation.
        if !access.current(self, &totals)?.live_for(issued) {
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
        let access = self.access(lease)?;
        if !access.current(self, &totals)?.live_for(sealed.issued) {
            return None;
        }
        let aad = access.live_aad(&totals, sealed.issued)?;
        access
            .key
            .cipher()?
            .open_in_place_separate_tag(
                live_nonce(sealed.counter),
                aad,
                sealed.tag,
                sealed.bytes.as_mut_slice(),
                0..,
            )
            .ok()?;
        if !access.current(self, &totals)?.live_for(sealed.issued) {
            return None;
        }
        Some(sealed.bytes)
    }
}
