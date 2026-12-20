//! The archive fixes the interpretation of Part::Audio before the first row.
//! No in-band format detection and no retry with another representation.

use super::{Cipher, Part, Sealed};
use zeroize::Zeroizing;

#[derive(Clone, Copy)]
pub(super) enum Format {
    Raw,
    #[cfg(test)]
    Compact,
}

pub(super) enum Input<'a> {
    Raw(&'a [u8]),
    #[cfg(test)]
    Compact(super::pcm_storage::Plan<'a>),
}

impl Format {
    pub(super) fn prepare(self, pcm: &[u8]) -> Option<Input<'_>> {
        match self {
            Self::Raw => Some(Input::Raw(pcm)),
            #[cfg(test)]
            Self::Compact => super::pcm_storage::Plan::new(pcm).map(Input::Compact),
        }
    }

    pub(super) fn open(
        self,
        cipher: &Cipher,
        id: u64,
        room: usize,
        audio: &Sealed,
    ) -> Option<Zeroizing<Vec<u8>>> {
        let clear = cipher.open(id, room, Part::Audio, audio)?;
        match self {
            Self::Raw => Some(clear),
            #[cfg(test)]
            Self::Compact => super::pcm_storage::into_pcm(clear),
        }
    }
}

impl Input<'_> {
    pub(super) fn charge(&self) -> usize {
        match self {
            Self::Raw(bytes) => bytes.len(),
            #[cfg(test)]
            Self::Compact(plan) => plan.charge(),
        }
    }

    pub(super) fn seal(self, cipher: &mut Cipher, id: u64, room: usize) -> Option<Sealed> {
        match self {
            Self::Raw(bytes) => cipher.seal(id, room, Part::Audio, bytes),
            #[cfg(test)]
            Self::Compact(plan) => plan.seal(cipher, id, room),
        }
    }
}
