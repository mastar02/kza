//! Private review of a rejected primary at its five-second post-wake limit.
//! Scope, both clocks, the UDS peer and revocation must also be checked by
//! each endpoint. This path has no representation on the utterance stream.

use super::{PUBLIC_KEY_BYTES, canonical_uuid, derive, fresh_pair, open_body, seal_body};
use crate::v1::{ReviewGrant, ReviewIncomplete};
use prost::Message;
use ring::{aead, agreement};
use zeroize::Zeroizing;

const PURPOSE: &[u8] = b"nexa.v1/ReviewIngress/Exchange/incomplete-s16le/v1";
const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];

fn scope(grant: &ReviewGrant) -> bool {
    grant.capture_epoch.is_some()
        && grant.session.len() == 16
        && grant.session.iter().any(|&b| b != 0)
        && grant.since_unix_ms > 0
        && grant.since_unix_ms <= grant.issued_at_unix_ms
        && (1..=ROOMS.len()).contains(&grant.room_ids.len())
        && grant.room_ids.iter().enumerate().all(|(i, room)| {
            room.len() <= 10
                && ROOMS.contains(&room.as_str())
                && !grant.room_ids[..i].contains(room)
        })
}

/// A grant without these keys permits no incomplete observations. Its
/// original paired-channel functionality is independent of this extension.
#[must_use]
pub fn enabled(grant: &ReviewGrant) -> bool {
    scope(grant)
        && grant.incomplete_keys.len() == grant.room_ids.len()
        && grant.incomplete_keys.iter().enumerate().all(|(i, key)| {
            key.len() == PUBLIC_KEY_BYTES
                && key.iter().any(|&b| b != 0)
                && !grant.incomplete_keys[..i].contains(key)
        })
}

/// Private material lives only for the lifetime of one renewal on one
/// authenticated stream. Each per-room opener can be consumed once.
#[allow(missing_debug_implementations)]
pub struct Keys {
    grant: ReviewGrant,
    private: Vec<Option<agreement::EphemeralPrivateKey>>,
}

/// Issue to an unkeyed grant. Callers discard old keys on pause, expiry,
/// source loss, clock discontinuity, stream closure or consent change.
pub fn issue(grant: &mut ReviewGrant) -> Option<Keys> {
    if !scope(grant) || !grant.incomplete_keys.is_empty() {
        return None;
    }
    let mut private = Vec::with_capacity(grant.room_ids.len());
    let mut public = Vec::with_capacity(grant.room_ids.len());
    for _ in &grant.room_ids {
        let (key, encoded) = fresh_pair()?;
        private.push(Some(key));
        public.push(encoded);
    }
    grant.incomplete_keys = public;
    if !enabled(grant) {
        grant.incomplete_keys.clear();
        return None;
    }
    Some(Keys {
        grant: grant.clone(),
        private,
    })
}

fn slot(grant: &ReviewGrant, msg: &ReviewIncomplete) -> Option<usize> {
    // The trigger is at least one full 80 ms block. The five seconds
    // after it end halfway into the last block. Preserve those 40 ms.
    if !enabled(grant)
        || !canonical_uuid(&msg.utterance_id)
        || msg.issued_at_unix_ms != grant.issued_at_unix_ms
        || msg.audio_start_bound_unix_ms <= grant.since_unix_ms
        || msg.audio_start_bound_unix_ms > msg.captured_at_unix_ms
        || msg.issued_at_unix_ms.checked_sub(msg.captured_at_unix_ms)? >= 10_000
        || msg
            .issued_at_unix_ms
            .checked_sub(msg.audio_start_bound_unix_ms)?
            >= 20_000
        || !(240..=5_000).contains(&msg.vad_voice_ms)
        || !msg.vad_voice_ms.is_multiple_of(40)
        || !(5_080 * 16..=7_000 * 16).contains(&msg.samples)
        || msg.samples % super::FRAME != super::FRAME / 2
        || msg.exchange_key.len() != PUBLIC_KEY_BYTES
        || !msg.body.is_empty()
    {
        return None;
    }
    grant.room_ids.iter().position(|room| *room == msg.room_id)
}

fn context(grant: &ReviewGrant, msg: &ReviewIncomplete) -> Option<Zeroizing<Vec<u8>>> {
    let mut encoded = Zeroizing::new(Vec::with_capacity(
        grant.encoded_len() + msg.encoded_len() + 10,
    ));
    grant.encode_length_delimited(&mut *encoded).ok()?;
    msg.encode(&mut *encoded).ok()?;
    Some(encoded)
}

/// Encrypt exact hardware S16 samples without resampling, padding or
/// trimming. The caller enforces a single use per renewal and room.
pub fn seal(
    grant: &ReviewGrant,
    mut meta: ReviewIncomplete,
    pcm: &[f32],
) -> Option<ReviewIncomplete> {
    if meta.samples != 0
        || meta.issued_at_unix_ms != 0
        || !meta.exchange_key.is_empty()
        || !meta.body.is_empty()
        || !enabled(grant)
    {
        return None;
    }
    let (private, public) = fresh_pair()?;
    meta.samples = u32::try_from(pcm.len()).ok()?;
    meta.issued_at_unix_ms = grant.issued_at_unix_ms;
    meta.exchange_key = public;
    let i = slot(grant, &meta)?;
    let aad = context(grant, &meta)?;
    let key = derive(
        PURPOSE,
        private,
        &grant.incomplete_keys[i],
        &aad,
        &meta.exchange_key,
    )?;
    let mut bytes = Zeroizing::new(Vec::with_capacity(pcm.len() * 2));
    for &sample in pcm {
        let s16 = (sample * 32768.0) as i16;
        if (f32::from(s16) / 32768.0).to_bits() != sample.to_bits() {
            return None;
        }
        bytes.extend_from_slice(&s16.to_le_bytes());
    }
    meta.body = seal_body(key, &aad, bytes)?;
    Some(meta)
}

impl Keys {
    /// The associated metadata is trusted only after authentication. A
    /// failed decryption consumes the selected private key as well.
    pub fn open(&mut self, msg: &mut ReviewIncomplete) -> Option<Zeroizing<Vec<u8>>> {
        let body = std::mem::take(&mut msg.body);
        let i = slot(&self.grant, msg)?;
        let private = self.private.get_mut(i)?.take()?;
        let len = msg.samples as usize * 2;
        if body.len() != len + aead::CHACHA20_POLY1305.tag_len() {
            return None;
        }
        let aad = context(&self.grant, msg)?;
        let key = derive(PURPOSE, private, &msg.exchange_key, &aad, &msg.exchange_key)?;
        open_body(key, &aad, body, len)
    }
}

#[cfg(test)]
mod tests;
