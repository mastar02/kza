//! Single-response encryption for a private, local paired-channel review.
//!
//! Ephemeral key exchange does not authenticate the peer. Both ends must check
//! their authenticated local connection, consent, capture identity, freshness,
//! and ticket ownership. Nothing here grants permission or authorizes actions.

use crate::v1::{ReviewFetch, ReviewSealed};
use prost::Message;
use ring::{aead, agreement, hkdf, rand::SystemRandom};
use zeroize::Zeroizing;

pub mod incomplete;

const PURPOSE: &[u8] = b"nexa.v1/ReviewIngress/Exchange/paired-s16le/v1";
const FRAME: u32 = 1_280;
const MAX_SAMPLES: u32 = 87 * FRAME;
const PUBLIC_KEY_BYTES: usize = 32;

/// Bound the queued and outstanding exchanges together. A burst from
/// one device cannot consume another room's quota during a round trip.
pub const IN_FLIGHT_PER_ROOM: usize = 2;

fn canonical_uuid(id: &str) -> bool {
    id.len() == 36
        && id != "00000000-0000-0000-0000-000000000000"
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_digit() || matches!(b, b'a'..=b'f'),
        })
}

// Bound all variable-sized fields before serializing, even for rejected calls.
fn pcm_len(fetch: &ReviewFetch) -> Option<usize> {
    (fetch.ticket != 0
        && fetch.capture_epoch.is_some()
        && fetch.session.len() == 16
        && fetch.session.iter().any(|&b| b != 0)
        && fetch.active_sha256.len() == 32
        && canonical_uuid(&fetch.utterance_id)
        && (1..=64).contains(&fetch.room_id.len())
        && fetch
            .room_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        && fetch.audio_start_bound_unix_ms != 0
        && fetch.audio_start_bound_unix_ms <= fetch.captured_at_unix_ms
        && fetch.live_channel <= 1
        && (FRAME..=MAX_SAMPLES).contains(&fetch.samples)
        && fetch.samples.is_multiple_of(FRAME))
    .then(|| fetch.samples as usize * 2)
}

fn fresh_pair() -> Option<(agreement::EphemeralPrivateKey, Vec<u8>)> {
    let private =
        agreement::EphemeralPrivateKey::generate(&agreement::X25519, &SystemRandom::new()).ok()?;
    let public = private.compute_public_key().ok()?.as_ref().to_vec();
    Some((private, public))
}

fn derive(
    purpose: &[u8],
    private: agreement::EphemeralPrivateKey,
    peer: &[u8],
    fetch: &[u8],
    responder: &[u8],
) -> Option<aead::LessSafeKey> {
    let peer = agreement::UnparsedPublicKey::new(&agreement::X25519, peer);
    // Each public encoding is bound verbatim, including bits ignored by X25519.
    // The requester key is already inside the complete protobuf fetch.
    agreement::agree_ephemeral(private, &peer, |shared| {
        let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, purpose).extract(shared);
        let mut key = Zeroizing::new([0u8; 32]);
        prk.expand(&[fetch, responder], &aead::CHACHA20_POLY1305)
            .ok()?
            .fill(&mut key[..])
            .ok()?;
        let key = aead::UnboundKey::new(&aead::CHACHA20_POLY1305, &key[..]).ok()?;
        Some(aead::LessSafeKey::new(key))
    })
    .ok()?
}

// Each seal generates its own fresh responder private key and consumes it
// in derive(). The resulting AEAD key seals exactly one message.
fn single_nonce() -> aead::Nonce {
    aead::Nonce::assume_unique_for_key([0; aead::NONCE_LEN])
}

/// One pending exchange. Drop on cancellation. An opening attempt consumes it.
///
/// ```compile_fail,E0382
/// use nexa_proto::{pair::Opener, v1::ReviewSealed};
/// fn twice(pending: Opener, a: ReviewSealed, b: ReviewSealed) {
///     let _ = pending.open(a);
///     let _ = pending.open(b);
/// }
/// ```
///
/// ```compile_fail,E0277
/// fn cloneable<T: Clone>() {}
/// cloneable::<nexa_proto::pair::Opener>();
/// ```
///
/// ```compile_fail,E0277
/// fn printable<T: std::fmt::Debug>() {}
/// printable::<nexa_proto::pair::Opener>();
/// ```
#[allow(missing_debug_implementations)]
pub struct Opener {
    private: agreement::EphemeralPrivateKey,
    fetch: Zeroizing<Vec<u8>>,
    ticket: u64,
    pcm_len: usize,
}

/// Assign the fresh requester public key to a structurally valid, unkeyed fetch.
pub fn request(fetch: &mut ReviewFetch) -> Option<Opener> {
    if !fetch.exchange_key.is_empty() {
        return None;
    }
    let pcm_len = pcm_len(fetch)?;
    let (private, public) = fresh_pair()?;
    fetch.exchange_key = public;
    Some(Opener {
        private,
        fetch: Zeroizing::new(fetch.encode_to_vec()),
        ticket: fetch.ticket,
        pcm_len,
    })
}

/// Encrypt an exact, independently verified mono S16LE pair in place.
pub fn seal(fetch: &ReviewFetch, pcm: Zeroizing<Vec<u8>>) -> Option<ReviewSealed> {
    if fetch.exchange_key.len() != PUBLIC_KEY_BYTES || pcm_len(fetch)? != pcm.len() {
        return None;
    }
    let (private, public) = fresh_pair()?;
    let context = Zeroizing::new(fetch.encode_to_vec());
    let key = derive(PURPOSE, private, &fetch.exchange_key, &context, &public)?;
    Some(ReviewSealed {
        ticket: fetch.ticket,
        exchange_key: public,
        body: seal_body(key, &context, pcm)?,
    })
}

fn seal_body(
    key: aead::LessSafeKey,
    context: &[u8],
    mut pcm: Zeroizing<Vec<u8>>,
) -> Option<Vec<u8>> {
    let tag = key
        .seal_in_place_separate_tag(single_nonce(), aead::Aad::from(context), &mut pcm[..])
        .ok()?;
    // Only ciphertext enters protobuf. Never grow a buffer containing plaintext.
    let mut body = Vec::with_capacity(pcm.len() + tag.as_ref().len());
    body.extend_from_slice(&pcm);
    body.extend_from_slice(tag.as_ref());
    Some(body)
}

fn open_body(
    key: aead::LessSafeKey,
    context: &[u8],
    body: Vec<u8>,
    size: usize,
) -> Option<Zeroizing<Vec<u8>>> {
    let mut pcm = Zeroizing::new(body);
    let plain = key
        .open_in_place(single_nonce(), aead::Aad::from(context), &mut pcm[..])
        .ok()?;
    if plain.len() != size {
        return None;
    }
    pcm.truncate(size);
    Some(pcm)
}

impl Opener {
    /// Authenticate the pending fetch and return its exact-sized paired PCM.
    pub fn open(self, reply: ReviewSealed) -> Option<Zeroizing<Vec<u8>>> {
        if reply.ticket != self.ticket
            || reply.exchange_key.len() != PUBLIC_KEY_BYTES
            || reply.body.len() != self.pcm_len + aead::CHACHA20_POLY1305.tag_len()
        {
            return None;
        }
        let key = derive(
            PURPOSE,
            self.private,
            &reply.exchange_key,
            &self.fetch,
            &reply.exchange_key,
        )?;
        open_body(key, &self.fetch, reply.body, self.pcm_len)
    }
}

#[cfg(test)]
mod tests;
