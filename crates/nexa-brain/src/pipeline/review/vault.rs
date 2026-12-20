//! Volatile authenticated storage for local recognition comparisons.
//! The optional conversation archive has a separate ephemeral key. Both
//! stores and both keys disappear with the window. Neither has a file format.

use std::{collections::VecDeque, time::Duration};

use nexa_nlu::normalize::words;
use nexa_proto::v1::{CommandReviewStatus, TranscribeRequest};
use ring::{
    aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey},
    digest::{SHA256, digest},
    rand::{SecureRandom, SystemRandom},
};
use tokio::time::Instant;
use zeroize::Zeroizing;

use super::Purge;

pub(super) const LIMIT: usize = 64;
pub(super) const MAX_HOURS: u32 = 24;
// Leave a minute for pre-roll, recognition, expiry checks and clock granularity.
const LIFETIME: Duration = Duration::from_secs(MAX_HOURS as u64 * 3600 - 60);
const CONTEXT: &[u8] = b"nexa/local-command-review/v1";
pub(super) const PADDING: [u32; 2] = [160, 320];

struct Clip {
    turn: ring::digest::Digest,
    id: u64,
    expires: Instant,
    expires_unix_ms: u64,
    sealed: Vec<u8>,
    trials: [Option<Result<bool, ()>>; 2],
    retried: [bool; 2],
}

pub(super) struct Vault {
    pub archive: Option<super::archive::Archive>,
    pub closed: nexa_llm::CancellationToken,
    secret: Zeroizing<[u8; 32]>,
    seq: u64,
    pub since_ms: u64,
    pub skipped_unverified: u32,
    pub skipped_boundary: u32,
    padding_streak: usize,
    clips: VecDeque<Clip>,
    erased: VecDeque<(Instant, ring::digest::Digest)>,
}

pub(super) struct Trial {
    pub id: u64,
    pub profile: usize,
    pub input: TranscribeRequest,
    pub expected: [u8; 32],
}

pub(super) fn fingerprint(text: &str) -> [u8; 32] {
    let mut result = [0; 32];
    result.copy_from_slice(digest(&SHA256, words(text).as_bytes()).as_ref());
    result
}

fn nonce(id: u64) -> Nonce {
    // The counter never wraps or resets under a given random key.
    let mut value = [0; 12];
    value[4..].copy_from_slice(&id.to_be_bytes());
    Nonce::assume_unique_for_key(value)
}

impl Drop for Vault {
    fn drop(&mut self) {
        self.closed.cancel();
    }
}

impl Vault {
    pub fn new(since_ms: u64) -> Option<Self> {
        let mut secret = Zeroizing::new([0; 32]);
        SystemRandom::new().fill(&mut *secret).ok()?;
        Some(Self {
            archive: None,
            closed: nexa_llm::CancellationToken::new(),
            secret,
            seq: 0,
            since_ms,
            skipped_unverified: 0,
            skipped_boundary: 0,
            padding_streak: 0,
            clips: VecDeque::new(),
            erased: VecDeque::new(),
        })
    }

    fn key(&self) -> Option<LessSafeKey> {
        UnboundKey::new(&CHACHA20_POLY1305, &*self.secret)
            .ok()
            .map(LessSafeKey::new)
    }

    #[must_use = "interrupt a concurrent read if any audio expired"]
    pub fn purge(&mut self, unix_ms: u64) -> bool {
        self.purge_for(unix_ms, Purge::Strict)
    }

    // Retiring a padding clip always interrupts, including on status reads.
    #[must_use]
    pub(super) fn purge_for(&mut self, unix_ms: u64, scope: Purge) -> bool {
        let interrupt = self
            .archive
            .as_mut()
            .map_or(matches!(scope, Purge::Comparison(_)), |archive| {
                archive.purge_for(unix_ms, scope)
            });
        let before = self.clips.len();
        let now = Instant::now();
        // New admissions already require an age below ten seconds.
        self.erased
            .retain(|(at, _)| now.duration_since(*at) < Duration::from_secs(10));
        self.clips
            .retain(|clip| clip.expires > now && clip.expires_unix_ms > unix_ms);
        interrupt || self.clips.len() != before
    }

    pub fn forget(&mut self, id: &str) {
        if let Some(archive) = &mut self.archive {
            archive.forget(id);
        }
        let turn = digest(&SHA256, id.as_bytes());
        self.clips
            .retain(|clip| clip.turn.as_ref() != turn.as_ref());
        if self.erased.len() == LIMIT {
            self.erased.pop_front();
        }
        self.erased.push_back((Instant::now(), turn));
    }

    pub fn save(&mut self, id: &str, pcm: &[u8], expected: &str, unix_ms: u64) -> Option<()> {
        let turn = digest(&SHA256, id.as_bytes());
        if self.erased.iter().any(|(_, v)| v.as_ref() == turn.as_ref())
            || self
                .clips
                .iter()
                .any(|clip| clip.turn.as_ref() == turn.as_ref())
        {
            return Some(());
        }

        self.seq = self.seq.checked_add(1)?;
        let mut sealed = Zeroizing::new(Vec::with_capacity(
            32 + pcm.len() + CHACHA20_POLY1305.tag_len(),
        ));
        sealed.extend_from_slice(&fingerprint(expected));
        sealed.extend_from_slice(pcm);
        self.key()?
            .seal_in_place_append_tag(nonce(self.seq), Aad::from(CONTEXT), &mut *sealed)
            .ok()?;
        if self.clips.len() == LIMIT {
            self.clips.pop_front();
        }
        self.clips.push_back(Clip {
            id: self.seq,
            turn,
            expires: Instant::now() + LIFETIME,
            expires_unix_ms: unix_ms.saturating_add(LIFETIME.as_millis() as u64),
            sealed: std::mem::take(&mut *sealed),
            trials: [None; 2],
            retried: [false; 2],
        });
        Some(())
    }

    #[cfg(test)]
    pub(super) fn rw9_no_padding(&self) -> bool {
        self.clips.len() < LIMIT
            && self.erased.is_empty()
            && self.clips.iter().all(|c| !c.trials.contains(&None))
    }

    // Audio only. A wall-clock step can move a different clip to the front, even when
    // admission happened in monotonic order. Never start a decode that
    // would delay either kind of expiry in this single-consumer worker.
    #[cfg(test)]
    pub fn next_expiry(&self, now: u64) -> Option<Instant> {
        self.expiry_for(now, Instant::now(), false)
    }

    // Arm the same unfiltered timer when idle and during a CPU comparison.
    // A speaker center can outlive the last audio row after eviction.
    pub(super) fn next_wake(&self, now: u64, clock: Instant) -> (Option<Instant>, Instant) {
        let expiry = self.expiry_for(now, clock, false);
        // Recheck the wall-clock ceiling after suspend.
        let wait = expiry.map_or(Duration::from_secs(86_400), |at| {
            at.saturating_duration_since(clock)
                .min(Duration::from_secs(15))
        });
        let idle = self
            .archive
            .as_ref()
            .map_or(wait, |a| a.idle_wait(now, wait));
        (expiry, clock + idle)
    }

    pub(super) fn expiry_for(&self, now: u64, clock: Instant, comparison: bool) -> Option<Instant> {
        self.clips
            .iter()
            .map(|clip| {
                let left = Duration::from_millis(clip.expires_unix_ms.saturating_sub(now));
                clip.expires.min(clock + left.min(LIFETIME))
            })
            .chain(
                self.archive
                    .as_ref()
                    .and_then(|a| a.deadline_for(now, clock, comparison)),
            )
            .min()
    }

    #[cfg(test)]
    pub fn next_work(&mut self, language: &str, now: u64, expiry: Instant) -> Option<super::Work> {
        self.dispatch(language, now, expiry, expiry)
    }

    /// An eligible private job may run after one pair of padding dispatches.
    /// If either queue has no eligible job, give the other the same slot.
    /// Only the caller can grant idle time or either expiry budget.
    pub(super) fn dispatch(
        &mut self,
        language: &str,
        now: u64,
        expiry: Instant,
        comparison_expiry: Instant,
    ) -> Option<super::Work> {
        // Decide once for both queues, including any fallback between them.
        let short = (expiry > Instant::now() + super::ACTIVE_RPC).then_some(expiry);
        let archive = |v: &mut Self| {
            v.archive
                .as_mut()?
                .dispatch(language, now, short, comparison_expiry)
        };
        let padding = |v: &mut Self| v.next(language).map(super::Work::from);
        // A short RPC cannot cross any audio expiry. Never spend a
        // padding attempt or let a long read overtake one waiting here.
        let job = if short.is_none() {
            if self.clips.iter().any(|clip| clip.trials.contains(&None)) {
                return None;
            }
            archive(self)
        } else if self.padding_streak >= PADDING.len() {
            archive(self).or_else(|| padding(self))
        } else {
            padding(self).or_else(|| archive(self))
        }?;
        self.padding_streak = if matches!(job.purpose, super::Purpose::Padding { .. }) {
            self.padding_streak.saturating_add(1)
        } else {
            0
        };
        Some(job)
    }

    /// Open one authenticated sample at a time. Mark it consumed before the
    /// RPC so a cancelled comparison cannot create an unbounded retry loop.
    pub fn next(&mut self, language: &str) -> Option<Trial> {
        let key = self.key()?;
        let clip = self
            .clips
            .iter_mut()
            .find(|clip| clip.trials.contains(&None))?;
        let profile = clip.trials.iter().position(Option::is_none)?;
        clip.trials[profile] = Some(Err(()));
        let mut body = Zeroizing::new(clip.sealed.clone());
        let opened = key
            .open_in_place(nonce(clip.id), Aad::from(CONTEXT), &mut body)
            .ok()?;
        let expected = opened.get(..32)?.try_into().ok()?;
        let mut bytes = vec![0; PADDING[profile] as usize * 16 * 4];
        bytes.extend_from_slice(&opened[32..]);
        Some(Trial {
            id: clip.id,
            profile,
            expected,
            input: super::request(bytes, language),
        })
    }

    /// A live turn takes priority. Give its interrupted background comparison
    /// one later chance. Invalid data and server errors are never retried.
    pub fn interrupted(&mut self, id: u64, profile: usize) {
        if let Some(clip) = self.clips.iter_mut().find(|clip| clip.id == id)
            && !clip.retried[profile]
            && matches!(clip.trials[profile], Some(Err(())))
        {
            clip.trials[profile] = None;
            clip.retried[profile] = true;
        }
    }

    pub fn score(&mut self, id: u64, profile: usize, matched: bool) {
        if let Some(clip) = self.clips.iter_mut().find(|clip| clip.id == id) {
            clip.trials[profile] = Some(Ok(matched));
        }
    }

    pub fn summarize(&self, status: &mut CommandReviewStatus) {
        if let Some(archive) = &self.archive {
            archive.summarize(status);
        }
        status.retained = self.clips.len() as u32;
        status.skipped_unverified = self.skipped_unverified;
        status.skipped_boundary = self.skipped_boundary;
        for clip in &self.clips {
            status.errors += clip
                .trials
                .iter()
                .filter(|v| matches!(v, Some(Err(()))))
                .count() as u32;
            if let [Some(Ok(first)), Some(Ok(second))] = clip.trials {
                status.compared += 1;
                status.matches_160 += u32::from(first);
                status.matches_320 += u32::from(second);
            }
        }
        // Agreement with the first pass is consistency, not ground truth.
        // This preference never changes the primary model or action routing.
        status.preferred_padding_ms = if status.compared >= 4
            && status.matches_160 > status.matches_320
            && status.matches_160 * 4 >= status.compared * 3
        {
            PADDING[0]
        } else {
            PADDING[1]
        };
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ciphertext_is_randomized_authenticated_bounded_and_never_repairs_corruption() {
        let mut v = Vault::new(0).unwrap();
        let pcm = 0.03_f32.to_le_bytes().repeat(1280);
        for i in 0..LIMIT + 5 {
            v.save(&i.to_string(), &pcm, "Nexa, apagá la luz", 50_000)
                .unwrap();
        }
        assert_eq!(v.clips.len(), LIMIT);
        assert_eq!(v.clips[0].id, 6);
        assert_ne!(v.clips[0].sealed, v.clips[1].sealed);
        assert!(!v.clips[0].sealed.windows(32).any(|a| a == &pcm[..32]));
        v.clips[0].sealed[99] ^= 0x1;
        assert!(v.next("es").is_none());
        assert!(v.next("es").is_none());
        for padding in PADDING {
            let trial = v.next("es").unwrap();
            assert_eq!(trial.id, 7);
            assert_eq!(trial.expected, fingerprint("Nexa, apagá la luz"));
            let offset = padding as usize * 64;
            assert_eq!(trial.input.pcm_f32le.len(), offset + pcm.len());
            assert!(trial.input.pcm_f32le[..offset].iter().all(|x| *x == 0));
            assert_eq!(&trial.input.pcm_f32le[offset..], &pcm);
        }
        v.clips[0].expires = Instant::now();
        assert!(v.purge(50_000));
        assert_eq!(v.clips.len(), LIMIT - 1);
        assert!(!v.purge(50_000));
        assert!(v.purge(50_000 + 24 * 3600 * 1000));
        assert!(v.clips.is_empty());
        assert!(!v.purge(50_000 + 24 * 3600 * 1000));
    }

    #[test]
    fn earliest_expiry_can_move_in_either_direction_without_reordering_clips() {
        let mut v = Vault::new(0).unwrap();
        v.save("a", &[0; 16], "example", 50_000).unwrap();
        v.save("b", &[0; 16], "example", 10_000).unwrap();
        let now = v.clips[1].expires_unix_ms - 1_000;
        assert!(v.next_expiry(now).unwrap() <= Instant::now() + Duration::from_secs(1));
        let deadline = Instant::now() + Duration::from_secs(2);
        v.clips[1].expires = deadline;
        assert_eq!(v.next_expiry(1), Some(deadline));
    }

    #[test]
    fn interruption_only_requeues_one_trial_once() {
        let mut v = Vault::new(0).unwrap();
        v.save("a", &[2; 16], "example", 1000).unwrap();
        for i in [0, 0, 1, 1] {
            let job = v.next("es").unwrap();
            assert_eq!(job.profile, i);
            assert_eq!(job.input.initial_prompt, crate::COMMAND_STT_INITIAL_PROMPT);
            assert_eq!(job.input.hotwords, crate::COMMAND_STT_HOTWORDS);
            v.interrupted(job.id, i);
        }
        assert!(v.next("es").is_none());
    }

    #[test]
    fn forget_is_specific_and_covers_a_late_duplicate() {
        let mut v = Vault::new(0).unwrap();
        for id in ["first", "second", "first"] {
            v.save(id, &[9; 40], "example", 10_000).unwrap();
        }
        assert_eq!(v.clips.len(), 2);
        v.forget("first");
        v.save("first", &[9; 40], "example", 10_000).unwrap();
        assert_eq!(v.clips.len(), 1);
        assert_eq!(v.clips[0].id, 2);
    }

    #[test]
    fn preference_depends_on_paired_window_only_and_forgets_expired_trials() {
        let mut v = Vault::new(0).unwrap();
        for i in 0..4 {
            v.save(&i.to_string(), &[0; 16], "example", 1000 + i)
                .unwrap();
            let a = v.next("es").unwrap();
            let b = v.next("es").unwrap();
            v.score(a.id, a.profile, true);
            v.score(b.id, b.profile, i % 2 == 0);
            let mut status = CommandReviewStatus::default();
            v.summarize(&mut status);
            assert_eq!(status.preferred_padding_ms, if i == 3 { 160 } else { 320 });
        }
        assert!(v.purge(1000 + LIFETIME.as_millis() as u64));
        let mut status = CommandReviewStatus::default();
        v.summarize(&mut status);
        assert_eq!(status.preferred_padding_ms, 320);
        assert_eq!((status.retained, status.compared), (3, 3));
    }
}
