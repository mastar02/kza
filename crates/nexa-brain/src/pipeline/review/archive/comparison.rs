//! One optional, unprompted comparison on the very same PCM. No new audio
//! store. A canceled native decoder can finish but its output loses authority
//! even to update this archive on pause, expiry, erasure or replacement.
#[cfg(test)]
mod rw19;
mod spanish;

use super::{
    Archive, Check, Cipher, LIFETIME, Part, Sealed, Segment, SttMode, TranscribeRequest,
    TranscribeResponse, Value, preview, readable,
};
use crate::pipeline::review::{COMPARISON_RPC, valid_comparison, vault::fingerprint};
use nexa_proto::v1::SpanishPairRecipe;
use tokio::time::Instant;
use zeroize::Zeroizing;

pub(super) const MODEL: &str = "whisper-large-v3-int8-cpu";

/// Private review only. A replay starts from silence, not from the room's
/// live model state. A score cannot create even a possible-miss label.
#[derive(serde::Serialize)]
pub(super) struct Replay {
    primary_peak: f32,
    probe_peak: f32,
    // At most 160 frames, including the tail. Use the saved space
    // for four private activity counters without growing a view.
    primary_ms: u16,
    probe_ms: u16,
}

impl Replay {
    pub(super) fn checked(r: &nexa_proto::v1::WakeReplay, duration_ms: u32) -> Option<Self> {
        let (primary_peak, probe_peak) = (r.primary_peak?, r.probe_peak?);
        let frames = 1..=duration_ms.div_ceil(80) + 10;
        if r.recipe != "oww-p12-v1"
            || !(1..=12_000).contains(&duration_ms)
            || !(0.0..=1.0).contains(&primary_peak)
            || !(0.0..=1.0).contains(&probe_peak)
            || !frames.contains(&r.primary_frame)
            || !frames.contains(&r.probe_frame)
        {
            return None;
        }
        Some(Self {
            primary_peak,
            probe_peak,
            primary_ms: u16::try_from(r.primary_frame * 80).ok()?,
            probe_ms: u16::try_from(r.probe_frame * 80).ok()?,
        })
    }
}

/// Optional clocks of the private CPU pass, with one-based frame indexes
/// in the corresponding view. This never enters the live routing types.
#[derive(serde::Serialize)]
pub(super) struct RateReplay {
    peak_11: f32,
    frame_11: u32,
    peak_12: f32,
    frame_12: u32,
}

impl RateReplay {
    fn checked(r: &nexa_proto::v1::WakeRates, duration_ms: u32) -> Option<Self> {
        let (peak_11, peak_12) = (r.peak_11?, r.peak_12?);
        if r.recipe != "oww-tempo-v1"
            || !(1..=12_000).contains(&duration_ms)
            || !(0.0..=1.0).contains(&peak_11)
            || !(0.0..=1.0).contains(&peak_12)
        {
            return None;
        }
        // Thirty warm-up frames yield exactly 33 and 36 blocks. The tail
        // comprises ten more *source* frames. There is no partial output.
        let count = duration_ms.div_ceil(80) + 10;
        if !(1..=count * 11 / 10).contains(&r.frame_11)
            || !(1..=count * 12 / 10).contains(&r.frame_12)
        {
            return None;
        }
        Some(Self {
            peak_11,
            frame_11: r.frame_11,
            peak_12,
            frame_12: r.frame_12,
        })
    }
}

// Retain only a closed, terminal cause in the existing volatile segment.
// Never keep transport details, a model identifier or the rejected text.
#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::pipeline::review) enum Failure {
    Empty,
    Quality,
    Timeout,
    Interrupted,
    Busy,
    Operation,
    Storage,
    #[serde(rename = "quality")]
    NoSpeech,
    #[serde(rename = "quality")]
    Logprob,
    #[serde(rename = "quality")]
    NoSpeechLogprob,
    #[serde(rename = "quality")]
    Compression,
    #[serde(rename = "quality")]
    NoSpeechCompression,
    #[serde(rename = "quality")]
    LogprobCompression,
    #[serde(rename = "quality")]
    AllFilters,
}

// Unit variants keep the existing one-byte state, including inside every
// signal view. Never retain the rejected scores or text.
const _: () = assert!(size_of::<Failure>() == 1 && size_of::<Check>() == 1);

impl Failure {
    // RC1. One-based codes. Bits 1/2/4 describe the three interval checks.
    // 8 is exclusive: malformed reply, preparation or extra signal checks.
    const QUALITY_CODES: [Self; 8] = [
        Self::NoSpeech,
        Self::Logprob,
        Self::NoSpeechLogprob,
        Self::Compression,
        Self::NoSpeechCompression,
        Self::LogprobCompression,
        Self::AllFilters,
        Self::Quality,
    ];

    fn filters(r: &TranscribeResponse) -> Option<Self> {
        let speech = !(0.0..=0.7).contains(&r.no_speech_prob);
        let logprob = !(-1.1..=0.0).contains(&r.avg_logprob);
        let compression = !(0.1..=2.4).contains(&r.compression_ratio);
        let mask =
            usize::from(speech) | (usize::from(logprob) << 1) | (usize::from(compression) << 2);
        mask.checked_sub(1).map(|i| Self::QUALITY_CODES[i])
    }

    pub(super) fn project(self, item: &mut Value, label: &str, code: &str, requested: bool) {
        item[label] = serde_json::json!(self);
        if requested && let Some(i) = Self::QUALITY_CODES.iter().position(|&cause| cause == self) {
            item[code] = Value::from(i + 1);
        }
    }
}

pub(in crate::pipeline::review) fn classify(
    rpc: &Result<Result<TranscribeResponse, tonic::Status>, tokio::time::error::Elapsed>,
) -> Result<&TranscribeResponse, Failure> {
    use tonic::Code;
    match rpc {
        Err(_) => Err(Failure::Timeout),
        Ok(Err(status)) => Err(match status.code() {
            Code::DeadlineExceeded => Failure::Timeout,
            Code::Cancelled => Failure::Interrupted,
            Code::ResourceExhausted => Failure::Busy,
            _ => Failure::Operation,
        }),
        // Preserve the transport-level filter for padding trials and wake replay.
        Ok(Ok(result)) if valid_comparison(result) => Ok(result),
        Ok(Ok(_)) => Err(Failure::Quality),
    }
}

impl Check {
    pub(super) fn accept<'a>(
        &mut self,
        response: Result<&'a TranscribeResponse, Failure>,
    ) -> Option<&'a TranscribeResponse> {
        let cause = match response {
            Err(cause) => cause,
            Ok(r) if !valid_comparison(r) => Failure::Quality,
            Ok(r) if !readable(&r.text) => Failure::Empty,
            Ok(r) => match Failure::filters(r) {
                Some(cause) => cause,
                None => return Some(r),
            },
        };
        *self = Self::Failed(cause);
        None
    }
}

// Only the running request needs a count. Duration in ms rounds up and
// cannot bind the result to the exact length of the authenticated PCM.
#[derive(Default)]
enum Literal {
    #[default]
    Absent,
    Pending {
        samples: u32,
        spanish: SpanishPairRecipe,
    },
    Measured(Sealed),
}

impl Literal {
    fn request(row: &Segment, pcm: &[u8]) -> Self {
        let (samples, tail) = pcm.as_chunks::<4>();
        if !tail.is_empty() || !(5120..=112_000).contains(&samples.len()) {
            return Self::Absent;
        }
        // Same grid as the signal views, without allocating a second clip.
        for &bytes in samples {
            let unit = (f32::from_le_bytes(bytes) * 32_768.0) as i16;
            if (f32::from(unit) / 32_768.0).to_le_bytes() != bytes {
                return Self::Absent;
            }
        }
        let samples = samples.len() as u32;
        Self::Pending {
            samples,
            spanish: spanish::recipe(row, samples),
        }
    }

    fn seal(
        &self,
        cipher: &mut Cipher,
        id: u64,
        room: usize,
        result: &TranscribeResponse,
    ) -> Option<Sealed> {
        let Self::Pending { samples, .. } = self else {
            return None;
        };
        let probe = result.wake_replay.as_ref()?.literal_probe.as_ref()?;
        let (label, band) = (probe.label?, probe.band?);
        if probe.recipe != "char-es-wn9-v1"
            || probe.samples != Some(*samples)
            || label > 4
            || band > 3
            || (label == 0) != (band == 0)
        {
            return None;
        }
        let pair = Zeroizing::new([label as u8, band as u8]);
        cipher.seal(id, room, Part::LiteralProbe, &pair[..])
    }
}

pub(super) struct Comparison {
    pub(super) result: Option<Sealed>,
    pub(super) replay: Option<Replay>,
    pub(super) rate_replay: Option<RateReplay>,
    literal: Literal,
    spanish: Option<Zeroizing<Sealed>>,
    pub(super) check: Check,
    pub(super) changed: bool,
    pub(super) named: bool,
    matched_attempt: bool,
    interruptions: u8,
    busy: u8,
    #[cfg(test)]
    rv443_after: Option<Instant>,
}

impl Comparison {
    /// A diagnostic ordering hint only. The two extra clocks count their
    /// own 80 ms frames. Peaks in appended silence do not qualify.
    pub(super) fn tempo_disagreement(&self, duration_ms: u32) -> bool {
        let (Some(primary), Some(rates)) = (&self.replay, &self.rate_replay) else {
            return false;
        };
        // RateReplay::checked accepts at most 12 s. Floor the scaled
        // duration so the final block must lie entirely in the crop.
        (1..=12_000).contains(&duration_ms)
            && self.check == Check::Done
            && primary.primary_peak < 0.40
            && rates.peak_11 >= 0.55
            && rates.peak_12 >= 0.55
            && rates.frame_11 <= duration_ms * 11 / 800
            && rates.frame_12 <= duration_ms * 12 / 800
    }

    pub(super) fn new() -> Self {
        Self {
            result: None,
            replay: None,
            rate_replay: None,
            literal: Literal::Absent,
            spanish: None,
            check: Check::Ready,
            changed: false,
            named: false,
            matched_attempt: false,
            interruptions: 0,
            busy: 0,
            #[cfg(test)]
            rv443_after: None,
        }
    }

    pub(super) fn literal(&self, cipher: &Cipher, id: u64, room: usize) -> Option<Value> {
        let Literal::Measured(sealed) = &self.literal else {
            return None;
        };
        let clear = cipher.open(id, room, Part::LiteralProbe, sealed)?;
        let [label, band] = clear.as_slice() else {
            return None;
        };
        Some(serde_json::json!({"label": label, "band": band}))
    }

    // For a separately negotiated private projection. No transcript panel
    // or acoustic summary consumes this measurement.
    pub(super) fn spanish_pair(
        &self,
        cipher: &Cipher,
        id: u64,
        room: usize,
    ) -> Option<Zeroizing<[u8; 8]>> {
        let clear = cipher.open(id, room, Part::SpanishPair, self.spanish.as_ref()?)?;
        let codes = Zeroizing::new(clear.as_slice().try_into().ok()?);
        spanish::valid(&codes).then_some(codes)
    }

    pub(super) fn compare_first(&mut self, cipher: &Cipher, index: u64, room: usize, text: &str) {
        if let Some(sealed) = &self.result
            && let Some(other) = cipher.open(index, room, Part::Comparison, sealed)
            && let Ok(value) = std::str::from_utf8(&other)
        {
            self.changed = fingerprint(text) != fingerprint(value);
        }
    }
}

impl Segment {
    pub(super) fn comparison_fits(&self, finish_by: u64, deadline: Instant) -> bool {
        self.until > finish_by && self.deadline > deadline
    }

    pub(super) fn fresh_comparison(&self) -> bool {
        matches!(self.check, Check::Failed(_) | Check::Done)
            && self.comparison.check == Check::Ready
            && self.comparison.interruptions == 0
    }

    pub(super) fn possible_miss(&self) -> bool {
        self.session.is_some() && self.comparison.named && !self.comparison.matched_attempt
    }

    // Compare intervals rather than arrival order. Use the same conservative
    // pre-roll bound used to compute expiry and allow for delivery skew. This
    // can suppress a nearby separate utterance. These are leads, not labels.
    fn overlaps(&self, other: &Segment) -> bool {
        let span = |r: &Segment| {
            let start = r.until.saturating_sub(LIFETIME.as_millis() as u64);
            let end = start.saturating_add(u64::from(r.duration_ms)).max(r.at);
            (start, end.saturating_add(1_000))
        };
        let (a, b) = span(self);
        let (c, d) = span(other);
        c <= b && a <= d
    }
}

impl Archive {
    pub(super) fn match_attempts(&mut self, row: &mut Segment) {
        // Both orders are possible across rooms. No cross-room voice or
        // transcript matching, retained link, or inferred speaker identity.
        for other in &mut self.rows {
            // A discarded endpoint never explains away an ambient miss.
            if other.incomplete()
                || row.session.is_some() == other.session.is_some()
                || !row.overlaps(other)
            {
                continue;
            }
            if row.session.is_some() {
                row.comparison.matched_attempt = true;
                break;
            }
            other.comparison.matched_attempt = true;
        }
    }

    // A queue replenished one clip at a time may never empty or grow.
    // Count both queued and already dispatched short passes separately.
    // Only a published request can jump a large backlog immediately.
    // After a whole idle interval of actual short jobs, allow a fresh
    // comparison even if another published request is already waiting.
    pub(super) fn prefer_comparison(&self, finish_by: u64, deadline: Instant) -> bool {
        use super::super::{IDLE, MIN_GAP};
        let eligible =
            |row: &Segment| row.fresh_comparison() && row.comparison_fits(finish_by, deadline);
        if MIN_GAP * u32::from(self.order.transcripts_since_comparison) >= IDLE {
            return self.rows.iter().any(eligible);
        }
        let mut ready = false;
        let mut wait = std::time::Duration::ZERO;
        for row in &self.rows {
            if row.check == Check::Ready {
                if row.request() {
                    return false;
                }
                wait += MIN_GAP;
            } else if row.request() && eligible(row) {
                ready = true;
            }
        }
        // A brief idle interval may fit a slow comparison followed by a
        // transcript but not the reverse, because every short dispatch
        // reserves MIN_GAP. Swap only a single waiting background read
        // with the first preemption retry selected by the rotation.
        // A backlog, fresh request or busy retry keeps its normal order.
        if wait == MIN_GAP
            && self.order.transcripts_since_comparison == 0
            && self
                .comparison_candidate(finish_by, deadline)
                .and_then(|i| self.rows.get(i))
                .is_some_and(|r| r.comparison.interruptions == 1 && r.comparison.busy == 0)
        {
            return true;
        }
        // A fresh command may be waiting behind a deferred read or a
        // background rotation. Reserve early dispatch for the actual winner.
        ready
            && wait >= IDLE
            && self
                .comparison_candidate(finish_by, deadline)
                .and_then(|i| self.rows.get(i))
                .is_some_and(|r| r.request() && r.fresh_comparison())
    }

    fn comparison_candidate(&self, finish_by: u64, deadline: Instant) -> Option<usize> {
        // Normally prefer published clips, then diagnostics. After two
        // such comparisons give the oldest non-published clip a turn.
        let rotate = self.order.foreground_comparisons >= 2;
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                #[cfg(test)]
                if r.comparison.rv443_after.is_some() && super::super::tests::rw3::rv443::enabled()
                {
                    return false;
                }
                r.comparison_fits(finish_by, deadline)
                    && r.comparison.check == Check::Ready
                    && matches!(r.check, Check::Failed(_) | Check::Done)
            })
            .min_by_key(|(_, r)| {
                let rank = if rotate {
                    (r.request(), false)
                } else {
                    (!r.request(), r.session.is_some())
                };
                (rank, r.idle_position(r.comparison.interruptions))
            })
            .map(|(i, _)| i)
    }

    pub(in crate::pipeline::review) fn comparison(
        &mut self,
        finish_by: u64,
    ) -> Option<(u64, TranscribeRequest)> {
        let i = self.comparison_candidate(finish_by, Instant::now() + COMPARISON_RPC)?;
        let rotate = self.order.foreground_comparisons >= 2;
        let row = self.rows.get_mut(i)?;
        row.resume_after = 0;
        row.comparison.check = Check::Failed(Failure::Storage);
        let mut pcm = self
            .audio_format
            .open(&self.cipher, row.index, row.room, &row.audio)?;
        row.comparison.check = Check::Running;
        row.comparison.literal = Literal::request(row, &pcm);
        let spanish = match row.comparison.literal {
            Literal::Pending { spanish, .. } => spanish,
            _ => SpanishPairRecipe::Off,
        };
        self.order.transcripts_since_comparison = 0;
        self.order.foreground_comparisons = super::streak(
            self.order.foreground_comparisons,
            row.request() || (!rotate && row.incomplete()),
        );
        Some((
            row.index,
            TranscribeRequest {
                pcm_f32le: std::mem::take(&mut *pcm),
                sample_rate: 16_000,
                language: "es".into(),
                mode: SttMode::Review.into(),
                beam_size: 1,
                include_wake_rates: true,
                include_literal_probe: matches!(row.comparison.literal, Literal::Pending { .. }),
                spanish_pair_recipe: spanish.into(),
                ..Default::default()
            },
        ))
    }

    pub(in crate::pipeline::review) fn defer_comparison(&mut self, id: u64, busy: bool) {
        if let Some(r) = self
            .rows
            .iter_mut()
            .find(|r| r.index == id && r.comparison.check == Check::Running)
        {
            let c = &mut r.comparison;
            c.literal = Literal::Absent;
            c.interruptions = c.interruptions.saturating_add(1);
            if busy {
                c.busy = c.busy.saturating_add(1);
            }
            // Keep a single difficult segment from repeatedly loading the
            // native queue under sustained live activity.
            let charged = c.interruptions;
            #[cfg(test)]
            let charged = super::super::tests::rw3::rv442::debits(id, charged, c.busy);
            c.check = if c.busy > 2 {
                Check::Failed(Failure::Busy)
            } else if charged >= 4 {
                Check::Failed(Failure::Interrupted)
            } else {
                #[cfg(test)]
                if !busy && c.busy > 0 && c.interruptions == 3 {
                    c.rv443_after = super::super::tests::rw3::rv443::release();
                }
                r.resume_after = self.count.saturating_add(1);
                Check::Ready
            };
        }
    }

    // RV443: withhold only the affected candidate before selecting or
    // opening any audio. Both expiry clocks already constrain expiry.
    #[cfg(test)]
    pub(in crate::pipeline::review) fn rv443_wait(
        &mut self,
        ready: Instant,
        expiry: Instant,
        mut idle: std::time::Duration,
    ) -> std::time::Duration {
        let clock = Instant::now();
        for row in &mut self.rows {
            let Some(at) = row.comparison.rv443_after else {
                continue;
            };
            // Neither an early notice nor a later wake may renew the delay.
            let release = at.min(ready + super::super::MIN_GAP);
            if release <= clock || expiry <= release + COMPARISON_RPC {
                row.comparison.rv443_after = None;
            } else {
                row.comparison.rv443_after = Some(release);
                idle = idle.min(release - clock);
            }
        }
        idle
    }

    #[cfg(test)]
    pub(in crate::pipeline::review) fn finish_comparison(
        &mut self,
        id: u64,
        response: Result<&TranscribeResponse, Failure>,
    ) {
        self.finish_review(id, response, true);
    }

    pub(in crate::pipeline::review) fn finish_review(
        &mut self,
        id: u64,
        response: Result<&TranscribeResponse, Failure>,
        allow_literal: bool,
    ) {
        let Some(row) = self
            .rows
            .iter_mut()
            .find(|r| r.index == id && r.comparison.check == Check::Running)
        else {
            return;
        };
        let response = response.and_then(|result| {
            if result.model_id != MODEL {
                return Err(Failure::Operation);
            }
            // A failed transcript quality check does not invalidate acoustic
            // measurements. Conversely, a bad diagnostic cannot hide good text.
            row.comparison.replay = result
                .wake_replay
                .as_ref()
                .and_then(|r| Replay::checked(r, row.duration_ms));
            row.comparison.rate_replay = result
                .wake_replay
                .as_ref()
                .filter(|_| row.comparison.replay.is_some())
                .and_then(|r| r.rates.as_ref())
                .and_then(|r| RateReplay::checked(r, row.duration_ms));
            Ok(result)
        });
        let pending = std::mem::take(&mut row.comparison.literal);
        if let Some(result) = row.comparison.check.accept(response) {
            let Some(third) =
                self.cipher
                    .seal(id, row.room, Part::Comparison, result.text.as_bytes())
            else {
                row.comparison.check = Check::Failed(Failure::Storage);
                return;
            };
            row.comparison.changed = row
                .heard
                .as_ref()
                .and_then(|s| self.cipher.open(id, row.room, Part::Heard, s))
                .as_deref()
                .and_then(|v| std::str::from_utf8(v).ok())
                .is_some_and(|text| fingerprint(text) != fingerprint(&result.text));
            row.comparison.named |= row.session.is_some() && preview::named(&result.text);
            row.comparison.result = Some(third);
            row.comparison.check = Check::Done;
        }
        // Text has first use of the nonce space. An optional measurement
        // can survive rejected speech quality, never an invalid RPC or replay.
        if allow_literal
            && row.deadline > Instant::now()
            && row.comparison.rate_replay.is_some()
            && let Ok(result) = response
            && valid_comparison(result)
        {
            if let Some(sealed) = pending.seal(&mut self.cipher, id, row.room, result) {
                row.comparison.literal = Literal::Measured(sealed);
            }
            // Each optional result stands alone. Give the older probe first
            // use of the remaining nonce space even when both were requested.
            if let Some(codes) = spanish::checked(pending, result)
                && row.deadline > Instant::now()
            {
                row.comparison.spanish = self
                    .cipher
                    .seal(id, row.room, Part::SpanishPair, &codes[..])
                    .map(Zeroizing::new);
            }
        }
    }

    /// Up to seven interpretations per row (three readings, four trials).
    /// Work outside the audio/consent mutex and recheck visibility before return.
    pub(in crate::pipeline::review) fn preview(page: &mut Value, room: &str) -> Option<()> {
        for row in page["rows"].as_array_mut()? {
            let source = match row["evaluation"]["origin"].as_str()? {
                "recovered" | "ambiguous" | "cut" | "incomplete" => "",
                "ambient" | "follow_up" | "secondary" | "direct" => room,
                _ => return None,
            };
            let first = preview::guess(row["text"].as_str(), source);
            let second = preview::guess(row["alternative"].as_str(), source);
            let third = preview::guess(row["evaluation"]["text"].as_str(), source);
            row["evaluation"]["first"] = first;
            row["evaluation"]["second"] = second;
            row["evaluation"]["third"] = third;
            if let Some(views) = row.get_mut("signal_trials") {
                for view in views.as_object_mut()?.values_mut() {
                    view["guess"] = preview::guess(view["text"].as_str(), source);
                }
            }
        }
        Some(())
    }

    pub(in crate::pipeline::review) fn visible(&self, page: &Value) -> bool {
        let Some(rows) = page["rows"].as_array() else {
            return false;
        };
        rows.iter().all(|r| {
            r["index"]
                .as_u64()
                .is_some_and(|id| self.rows.iter().rev().any(|s| s.index == id))
        })
    }
}
