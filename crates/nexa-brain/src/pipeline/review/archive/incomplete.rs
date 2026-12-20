//! Authenticated hard endpoints are diagnostic input only. Keep the
//! ciphertext in the same revocable archive, outside the conversation
//! tracker and the mechanism that matches attempts to possible misses.
use super::{
    Archive, Check, Instant, LIFETIME, MAX_ROWS, MAX_TEXT, Part, Segment, Source, comparison,
    fingerprint, signal_trials,
};
use nexa_proto::v1::ReviewIncomplete;
use serde_json::{Value, json};
use std::time::Duration;
use zeroize::Zeroizing;

impl Segment {
    pub(super) fn incomplete(&self) -> bool {
        matches!(self.kind, Source::Incomplete { .. })
    }

    pub(super) fn request(&self) -> bool {
        self.session.is_none() && !self.incomplete()
    }

    /// No trial, replay, speech assignment or use by the command path.
    /// Keep the zero-energy sentinel distinct from full scale.
    pub(super) fn read_cap_levels(&self, cipher: &super::Cipher) -> Option<Value> {
        let raw = cipher.open(
            self.index,
            self.room,
            Part::CapLevels,
            self.cap_levels.as_ref()?,
        )?;
        let &[live @ 0..=1, a @ 0..=142, b @ 0..=142] = raw.as_slice() else {
            return None;
        };
        let dbfs = |code: u8| (code != 0).then(|| 1 - i32::from(code));
        Some(json!({"live":live,"ch0_dbfs":dbfs(a),"ch1_dbfs":dbfs(b)}))
    }
}

impl Archive {
    #[cfg(test)]
    pub(in crate::pipeline::review) fn insert_incomplete(
        &mut self,
        room: usize,
        since: u64,
        msg: &ReviewIncomplete,
        pcm: &[u8],
        now: u64,
    ) -> bool {
        self.insert_capped(room, since, msg, pcm, None, now)
    }

    pub(in crate::pipeline::review) fn insert_capped(
        &mut self,
        room: usize,
        since: u64,
        msg: &ReviewIncomplete,
        pcm: &[u8],
        levels: Option<&[u8; 3]>,
        now: u64,
    ) -> bool {
        // Session::accept_incomplete compares the counts under this lock
        // including an eviction or a rejected insert, then wakes the worker.
        let _ = self.purge(now);
        #[cfg(test)]
        if self.passive.is_some() {
            return false; // RW29 covers only the two published RW17 fixtures.
        }
        if self
            .try_incomplete(room, since, msg, pcm, levels, now)
            .is_some()
        {
            return true;
        }
        self.skipped = self.skipped.saturating_add(1);
        false
    }

    fn try_incomplete(
        &mut self,
        room: usize,
        since: u64,
        msg: &ReviewIncomplete,
        pcm: &[u8],
        levels: Option<&[u8; 3]>,
        now: u64,
    ) -> Option<()> {
        // The authenticated metadata includes all bounds and the sample
        // count. Check freshness again at the point of retention.
        let start = msg.audio_start_bound_unix_ms;
        let at = msg.captured_at_unix_ms;
        if since == 0
            || start <= since
            || start > at
            || at > msg.issued_at_unix_ms
            || msg.issued_at_unix_ms > now
            || now.checked_sub(at)? >= 10_000
            || now.checked_sub(start)? >= 20_000
            || !msg.body.is_empty()
            || !(5080 * 16..=7000 * 16).contains(&msg.samples)
            || msg.samples % 1280 != 640
            || pcm.len() != msg.samples as usize * 4
            || !(240..=5000).contains(&msg.vad_voice_ms)
            || !msg.vad_voice_ms.is_multiple_of(40)
        {
            return None;
        }
        let turn = fingerprint(&msg.utterance_id);
        if self.erased.iter().any(|(_, key)| *key == turn)
            || self.rows.iter().any(|r| r.turn == turn)
        {
            return None;
        }

        // No eviction on this path. A burst of rejected captures can
        // occupy at most an eighth of the existing private budget.
        let input = self.audio_format.prepare(pcm)?;
        let bytes =
            input.charge() + 3 * MAX_TEXT + super::ROW_OVERHEAD + signal_trials::RESERVATION;
        let (rows, used) = self
            .rows
            .iter()
            .filter(|r| r.incomplete())
            .fold((0, 0), |(n, sum), r| (n + 1, sum + r.bytes));
        if self.rows.len() >= MAX_ROWS
            || rows >= MAX_ROWS / 8
            || bytes > self.max_bytes.saturating_sub(self.used)
            || bytes > (self.max_bytes / 8).saturating_sub(used)
        {
            return None;
        }

        let index = self.count.checked_add(1)?;
        let until = start.checked_add(LIFETIME.as_millis() as u64)?;
        let deadline =
            Instant::now().checked_add(Duration::from_millis(until.checked_sub(now)?))?;
        let audio = input.seal(&mut self.cipher, index, room)?;
        // Seal only after authentication, lease checks and admission.
        // Optional evidence cannot displace a valid mono observation.
        let cap_levels = levels
            .and_then(|raw| self.cipher.seal(index, room, Part::CapLevels, raw))
            .map(Zeroizing::new)
            .filter(|sealed| sealed.reserved_bytes() <= super::CAP_BYTES);
        self.rows.push_back(Segment {
            index,
            resume_after: 0,
            turn,
            room,
            at,
            until,
            deadline,
            kind: Source::Incomplete {
                vad_voice_ms: msg.vad_voice_ms,
            },
            origin: "incomplete",
            duration_ms: msg.samples / 16,
            bytes,
            audio,
            heard: None,
            admitted: Some(false),
            primary_status: None,
            alternative: None,
            check: Check::Ready,
            interruptions: 0,
            changed: false,
            comparison: comparison::Comparison::new(),
            channels: None,
            cap_levels,
            signals: Some(signal_trials::Series::for_incomplete()),
            session: None,
            voice: None,
            continuation: false,
            interrupted: false,
        });
        self.count = index;
        self.used += bytes;
        Some(())
    }
}
