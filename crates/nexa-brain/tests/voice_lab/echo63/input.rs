//! One fixed FJ2 publication per fresh fixture. Never read a WAV or accept PCM.
use super::*;
use std::{fmt::Write, os::unix::fs::MetadataExt, path::Path};

const MAX_CASES: usize = 512;
const MAX_LINE: usize = 128 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    schema: String,
    pub key: String,
    initial: String,
    model: String,
    kind: i32,
    score: f32,
    solo: bool,
    ambiguous: bool,
    leading_speech_cut: bool,
    rms: f32,
    pub samples: usize,
    shadow: String,
    pub command_tail: Tail,
    // A required nullable field. An absent field would silently lose evidence.
    #[serde(deserialize_with = "Deserialize::deserialize")]
    age_ms: Option<u64>,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    bound_age_ms: Option<u64>,
    reads: Vec<Hypothesis>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hypothesis {
    text: String,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

fn stamp(now: u64, age: Option<u64>) -> Result<u64> {
    match age {
        None => Ok(0),
        Some(age) => now
            .checked_sub(age)
            .filter(|&t| t > 0)
            .ok_or_else(|| "invalid FT63 age".into()),
    }
}

impl Case {
    fn valid(&self) -> bool {
        self.schema == "ft63-echo-v1"
            && self.key.len() == 64
            && self
                .key
                .bytes()
                .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
            && transitions::Initial::parse(&self.initial).is_ok()
            && matches!(self.model.as_str(), "silent" | "turn_on" | "turn_off")
            && matches!(self.kind, 1 | 5)
            && (1..=112_000).contains(&self.samples)
            && (0.0..=1.0).contains(&self.score)
            && (0.0..=1.0).contains(&self.rms)
            && self.shadow.len() <= 8192
            && !self.shadow.contains('\0')
            && stamp(DELIVERY_MS, self.age_ms).is_ok()
            && stamp(DELIVERY_MS, self.bound_age_ms).is_ok()
            && self
                .age_ms
                .zip(self.bound_age_ms)
                .is_none_or(|(age, bound)| age <= bound)
            && (1..=2).contains(&self.reads.len())
            && self.reads.iter().all(|r| {
                r.text.len() <= 4096
                    && !r.text.contains('\0')
                    && r.avg_logprob.is_finite()
                    && r.avg_logprob <= 0.0
                    && r.compression_ratio.is_finite()
                    && r.compression_ratio >= 0.0
                    && (0.0..=1.0).contains(&r.no_speech_prob)
            })
    }

    pub fn fixture(&self) -> (Arc<Mutex<House>>, Option<Suggestion>) {
        let suggestion = match self.model.as_str() {
            "turn_on" => Some(Suggestion::On),
            "turn_off" => Some(Suggestion::Off),
            "silent" => None,
            _ => unreachable!("validated model"),
        };
        (
            fixture(
                self.initial.starts_with("on_"),
                self.initial.ends_with("_on"),
            ),
            suggestion,
        )
    }

    pub fn delivery(&self, now: u64) -> Result<v1::AudioUtterance> {
        Ok(v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: ROOM.into(),
            capture_epoch: 1,
            kind: self.kind,
            wake_score: self.score,
            uncontested_wake: self.solo,
            ambiguous_source: self.ambiguous,
            leading_speech_cut: self.leading_speech_cut,
            rms: self.rms,
            parakeet_shadow_text: self.shadow.clone(),
            captured_at_unix_ms: stamp(now, self.age_ms)?,
            audio_start_bound_unix_ms: stamp(now, self.bound_age_ms)?,
            ..Default::default()
        })
    }

    pub fn script(&self) -> Vec<v1::TranscribeResponse> {
        self.reads
            .iter()
            .map(|r| v1::TranscribeResponse {
                text: r.text.clone(),
                avg_logprob: r.avg_logprob,
                compression_ratio: r.compression_ratio,
                no_speech_prob: r.no_speech_prob,
                ..Default::default()
            })
            .collect()
    }
}

pub(super) fn parse(raw: &str) -> Result<Vec<(String, Case)>> {
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for (i, line) in raw.split_terminator('\n').enumerate() {
        let invalid = || format!("invalid or duplicate FT63 case on line {}", i + 1);
        if i >= MAX_CASES || line.len() > MAX_LINE || line.contains('\r') {
            return Err(invalid().into());
        }
        // Struct deserialization detects duplicate keys but also accepts tuples.
        // Check object and enum shape without losing duplicate-field errors.
        let c: Case = serde_json::from_str(line).map_err(|_| invalid())?;
        let form: Value = serde_json::from_str(line).map_err(|_| invalid())?;
        if !c.valid()
            || !form["command_tail"].is_string()
            || !form["reads"]
                .as_array()
                .is_some_and(|r| r.iter().all(Value::is_object))
            || !seen.insert(c.key.clone())
        {
            return Err(invalid().into());
        }
        let mut hash = String::with_capacity(64);
        for b in digest(&SHA256, line.as_bytes()).as_ref() {
            write!(hash, "{b:02x}")?;
        }
        rows.push((hash, c));
    }
    if rows.is_empty() {
        return Err("empty FT63 batch".into());
    }
    Ok(rows)
}

pub(super) async fn load(input: &Path, output: &Path) -> Result<Vec<(String, Case)>> {
    let uid = rustix::process::getuid().as_raw();
    for path in [input, output] {
        let dir = path
            .parent()
            .ok_or("missing FT63 directory")?
            .symlink_metadata()?;
        if !dir.is_dir() || dir.uid() != uid || dir.mode() & 0o7777 != 0o700 {
            return Err("FT63 requires a private directory".into());
        }
    }
    let info = input.symlink_metadata()?;
    if !info.is_file()
        || info.uid() != uid
        || info.mode() & 0o7777 != 0o600
        || info.len() > (MAX_CASES * (MAX_LINE + 1)) as u64
    {
        return Err("invalid private FT63 input".into());
    }
    // TR1 checks canonical parents, repository boundaries, links, file identity
    // during the read and the absence of a pre-existing output.
    let raw = transitions::read(input, output).await?;
    let after = input.symlink_metadata()?;
    if info.dev() != after.dev()
        || info.ino() != after.ino()
        || info.mode() != after.mode()
        || info.len() != after.len()
        || info.uid() != after.uid()
        || info.modified()? != after.modified()?
    {
        return Err("FT63 input changed".into());
    }
    parse(&raw)
}
