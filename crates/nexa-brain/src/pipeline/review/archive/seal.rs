//! One independent key per consent window, one monotonic nonce space for
//! all audio, transcript versions and short-lived speaker centers.
use ring::{
    aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey},
    rand::{SecureRandom, SystemRandom},
};
use zeroize::{Zeroize, Zeroizing};

#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Part {
    Audio = 1,
    Heard,
    Alternative,
    Centers,
    Comparison,
    SignalNeutral,
    SignalPeak,
    SignalHp100,
    OtherAudio,
    OtherNeutral,
    LiteralProbe,
    CapLevels,
    SpanishPair,
}

pub(super) struct Cipher {
    key: Zeroizing<[u8; 32]>,
    seq: u64,
}

pub(super) struct Sealed {
    seq: u64,
    data: Vec<u8>,
}

impl Sealed {
    /// The full allocation includes the authentication tag.
    pub(super) fn reserved_bytes(&self) -> usize {
        self.data.capacity()
    }
}

// Short-lived attachments can finish while the rest of the window still
// needs its key. Zeroizing<Sealed> erases their ciphertext at that point.
impl Zeroize for Sealed {
    fn zeroize(&mut self) {
        self.data.zeroize();
        self.seq.zeroize();
    }
}

fn nonce(seq: u64) -> Nonce {
    let mut bytes = [0; 12];
    bytes[4..].copy_from_slice(&seq.to_be_bytes());
    Nonce::assume_unique_for_key(bytes)
}

fn context(id: u64, room: usize, part: Part) -> Aad<[u8; 17]> {
    let mut bytes = [0; 17];
    bytes[0] = part as u8;
    bytes[1..9].copy_from_slice(&id.to_be_bytes());
    bytes[9..].copy_from_slice(&(room as u64).to_be_bytes());
    Aad::from(bytes)
}

impl Cipher {
    pub(super) fn new() -> Option<Self> {
        let mut key = Zeroizing::new([0; 32]);
        SystemRandom::new().fill(&mut *key).ok()?;
        Some(Self { key, seq: 0 })
    }
    #[cfg(test)]
    pub(super) fn limit_remaining_seals(&mut self, remaining: u8) {
        self.seq = self.seq.max(u64::MAX - u64::from(remaining));
    }

    fn live(&self) -> Option<LessSafeKey> {
        UnboundKey::new(&CHACHA20_POLY1305, &*self.key)
            .ok()
            .map(LessSafeKey::new)
    }
    pub(super) fn seal(
        &mut self,
        id: u64,
        room: usize,
        part: Part,
        plain: &[u8],
    ) -> Option<Sealed> {
        self.seq = self.seq.checked_add(1)?;
        let mut data = Zeroizing::new(Vec::with_capacity(
            plain.len().checked_add(CHACHA20_POLY1305.tag_len())?,
        ));
        data.extend_from_slice(plain);
        self.live()?
            .seal_in_place_append_tag(nonce(self.seq), context(id, room, part), &mut *data)
            .ok()?;
        Some(Sealed {
            seq: self.seq,
            data: std::mem::take(&mut *data),
        })
    }
    pub(super) fn open(
        &self,
        id: u64,
        room: usize,
        part: Part,
        sealed: &Sealed,
    ) -> Option<Zeroizing<Vec<u8>>> {
        let mut data = Zeroizing::new(sealed.data.clone());
        let len = self
            .live()?
            .open_in_place(nonce(sealed.seq), context(id, room, part), &mut data)
            .ok()?
            .len();
        data.truncate(len);
        Some(data)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn other_channel_can_be_erased_while_its_window_remains_open() {
        let mut key = Cipher::new().unwrap();
        let main = key.seal(9, 2, Part::Audio, b"original").unwrap();
        let mut blob = key.seal(9, 2, Part::OtherAudio, b"synthetic").unwrap();
        blob.zeroize();
        assert!(blob.data.is_empty());
        assert!(key.open(9, 2, Part::OtherAudio, &blob).is_none());
        assert!(key.open(9, 2, Part::Audio, &main).is_some());
    }

    #[test]
    fn signal_trials_cannot_be_substituted_for_each_other_or_the_real_turn() {
        let mut key = Cipher::new().unwrap();
        let parts = [
            Part::SignalNeutral,
            Part::SignalPeak,
            Part::SignalHp100,
            Part::OtherAudio,
            Part::OtherNeutral,
            Part::Audio,
            Part::Heard,
            Part::Comparison,
            Part::Alternative,
            Part::Centers,
            Part::LiteralProbe,
            Part::CapLevels,
            Part::SpanishPair,
        ];
        for (i, part) in parts.iter().copied().enumerate() {
            let mut blob = key.seal(9, 2, part, b"synthetic").unwrap();
            for (j, other) in parts.iter().copied().enumerate() {
                assert_eq!(key.open(9, 2, other, &blob).is_some(), i == j);
            }
            assert!(key.open(10, 2, part, &blob).is_none());
            assert!(key.open(9, 1, part, &blob).is_none());
            blob.data[0] ^= 1;
            assert!(key.open(9, 2, part, &blob).is_none());
        }
    }

    #[test]
    fn a_blob_cannot_be_moved_between_speakers_clips_rooms_or_windows() {
        let mut key = Cipher::new().unwrap();
        let clear = b"private test phrase";
        let mut blob = key.seal(4, 0, Part::Audio, clear).unwrap();
        assert_ne!(blob.data, key.seal(4, 0, Part::Audio, clear).unwrap().data);
        assert!(!blob.data.windows(clear.len()).any(|w| w == clear));
        assert_eq!(
            key.open(4, 0, Part::Audio, &blob).unwrap().as_slice(),
            clear
        );
        assert!(key.open(4, 0, Part::Heard, &blob).is_none());
        assert!(key.open(4, 1, Part::Audio, &blob).is_none());
        assert!(key.open(5, 0, Part::Audio, &blob).is_none());
        assert!(
            Cipher::new()
                .unwrap()
                .open(4, 0, Part::Audio, &blob)
                .is_none()
        );
        blob.data[0] ^= 1;
        assert!(key.open(4, 0, Part::Audio, &blob).is_none());
        key.seq = u64::MAX;
        assert!(key.seal(4, 0, Part::Audio, clear).is_none());
    }
}
