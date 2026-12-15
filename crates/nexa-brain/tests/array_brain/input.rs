//! Synthetic decisions only. Never accept PCM, credentials, a socket or a URL.
use super::*;
use std::collections::HashSet;

pub(super) const MAX_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Tail {
    Quiet,
    Continued,
    Unknown,
}

impl From<Tail> for v1::CommandTailState {
    fn from(value: Tail) -> Self {
        match value {
            Tail::Quiet => Self::Quiet,
            Tail::Continued => Self::Continued,
            Tail::Unknown => Self::Unspecified,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    text: String,
    avg_logprob: f32,
    no_speech_prob: f32,
    compression_ratio: f32,
}

fn initially_on() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Clip {
    schema: String,
    pub(super) id: String,
    room: String,
    kind: i32,
    solo: bool,
    ambiguous: bool,
    score: f32,
    rms: f32,
    pub(super) samples: usize,
    shadow: String,
    leading_speech_cut: bool,
    pub(super) command_tail: Tail,
    #[serde(default = "initially_on")]
    pub(super) initial_on: bool,
    reads: Vec<Reading>,
}

impl Clip {
    fn valid(&self) -> bool {
        self.schema == "nexa-array-brain-v1"
            && self.id.strip_prefix("array-").is_some_and(|id| {
                (1..=90).contains(&id.len())
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            })
            && ROOMS.contains(&self.room.as_str())
            && matches!(self.kind, 1 | 4)
            && !(self.solo && (self.ambiguous || self.kind == 4))
            && (0.0..=1.0).contains(&self.score)
            && (0.0..=1.0).contains(&self.rms)
            && (1..=112_000).contains(&self.samples)
            && self.shadow.len() <= 4096
            && (1..=2).contains(&self.reads.len())
            && self.reads.iter().all(|r| {
                r.text.len() <= 4096
                    && r.avg_logprob.is_finite()
                    && r.no_speech_prob.is_finite()
                    && r.compression_ratio.is_finite()
            })
    }

    pub(super) fn script(&self) -> Vec<v1::TranscribeResponse> {
        self.reads
            .iter()
            .map(|read| v1::TranscribeResponse {
                text: read.text.clone(),
                avg_logprob: read.avg_logprob,
                no_speech_prob: read.no_speech_prob,
                compression_ratio: read.compression_ratio,
                ..Default::default()
            })
            .collect()
    }

    /// Use the same timestamp convention and frozen clock as capture_scripted.
    /// Audio length is the only waveform property supplied to the fake STT.
    pub(super) fn packet(&self, now: u64) -> Result<v1::AudioUtterance> {
        let duration = u64::try_from(self.samples)?.div_ceil(16);
        let start = now.checked_sub(duration).ok_or("invalid synthetic clock")?;
        Ok(v1::AudioUtterance {
            utterance_id: self.id.clone(),
            room_id: self.room.clone(),
            kind: self.kind,
            capture_epoch: 1,
            sample_rate: 16_000,
            pcm_f32le: vec![0; self.samples * 4],
            wake_score: self.score,
            rms: self.rms,
            uncontested_wake: self.solo,
            ambiguous_source: self.ambiguous,
            parakeet_shadow_text: self.shadow.clone(),
            leading_speech_cut: self.leading_speech_cut,
            audio_start_bound_unix_ms: start,
            captured_at_unix_ms: start + duration.min(2_000),
            ..Default::default()
        })
    }
}

pub(super) fn parse(raw: &str) -> Result<Vec<Clip>> {
    if raw.is_empty() || raw.len() as u64 > MAX_BYTES {
        return Err("empty or oversized synthetic array".into());
    }
    let mut ids = HashSet::new();
    let mut clips = vec![];
    for (i, line) in raw.lines().enumerate() {
        // The structural check rejects positional arrays. Deserialize from
        // the original line as well, so duplicate fields cannot be collapsed.
        let row_error = || format!("invalid synthetic array line {}", i + 1);
        let value: Value = serde_json::from_str(line).map_err(|_| row_error())?;
        if i >= 65_536
            || !value["reads"]
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_object))
            || !["score", "rms"]
                .iter()
                .all(|k| value[*k].as_f64().is_some_and(|v| (0.0..=1.0).contains(&v)))
        {
            return Err(row_error().into());
        }
        let clip: Clip = serde_json::from_str(line).map_err(|_| row_error())?;
        if !clip.valid() || !ids.insert(clip.id.clone()) {
            return Err(row_error().into());
        }
        clips.push(clip);
    }
    Ok(clips)
}
