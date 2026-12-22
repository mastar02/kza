//! The ignored test selects the BA1 banks, VD54 or IN614.
//! The schedule cannot change the bank, prefix or receipt schema.
//! Only authenticated waves enter capture. Text and intent remain in the scorer.
use super::{
    Result,
    array::{Prefix, Waves},
    sha,
};
use nexa_audiod::dsp::FRAME_SAMPLES;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{File, OpenOptions},
    io::Read,
    os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::Arc,
};

#[path = "input/design.rs"]
mod design;
#[path = "input/switch.rs"]
mod switch;

#[derive(Clone, Copy)]
pub(super) enum Trial {
    Ba1(Prefix),
    VoiceDesign,
    Switch,
}

impl Trial {
    pub(super) fn prefix(self) -> Prefix {
        match self {
            Self::Ba1(prefix) => prefix,
            Self::VoiceDesign | Self::Switch => Prefix::Original,
        }
    }

    pub(super) fn schema(self, rig: &'static str) -> &'static str {
        match self {
            Self::Ba1(_) => rig,
            Self::VoiceDesign => "nexa-synthetic-journey-vd54-r1",
            Self::Switch => "nexa-synthetic-journey-in614-r1",
        }
    }

    fn file(self, path: &Path, pin: &str) -> Result<Vec<u8>> {
        match self {
            Self::Ba1(_) => bytes(path, pin),
            Self::VoiceDesign | Self::Switch => design::bytes(path, pin),
        }
    }
}

type Bank = HashMap<String, (&'static str, Entry)>;

const BANKS: [(&str, &str); 3] = [
    (
        "tune",
        "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
    ),
    (
        "holdout",
        "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
    ),
    (
        "guard",
        "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
    ),
];

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Scene {
    Solo,
    Delayed,
    Tie,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    pub(super) id: String,
    scene: Scene,
    pub(super) initial: String,
    pub(super) model: String,
    pub(super) fault: String,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    samples: usize,
    sha256: String,
}

fn uid() -> u32 {
    rustix::process::getuid().as_raw()
}

fn private(path: &Path, trial: Trial) -> Result {
    let mode = path.symlink_metadata()?;
    if !mode.is_dir()
        || path.canonicalize()? != path
        || mode.uid() != uid()
        || mode.mode() & 0o777 != 0o700
        || (matches!(trial, Trial::VoiceDesign | Trial::Switch) && mode.mode() & 0o7000 != 0)
    {
        return Err("expected a private laboratory directory".into());
    }
    Ok(())
}

pub(super) fn open_file(path: &Path) -> Result<File> {
    // Never wait for a FIFO or follow a link instead of reading a waveform.
    use rustix::fs::OFlags;
    Ok(OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)?)
}

fn bytes(path: &Path, pin: &str) -> Result<Vec<u8>> {
    checked_bytes(open_file(path)?, pin)
}

fn checked_bytes(fd: File, pin: &str) -> Result<Vec<u8>> {
    let meta = fd.metadata()?;
    const MAX: u64 = 2_097_152;
    if !meta.is_file() || meta.uid() != uid() || meta.len() > MAX || meta.nlink() != 1 {
        return Err("invalid synthetic file".into());
    }
    let mut raw = Vec::new();
    fd.take(MAX + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 != meta.len() || sha(&raw) != pin {
        return Err("journey input changed".into());
    }
    Ok(raw)
}

fn waves(bytes: &[u8], samples: usize, scene: Scene) -> Result<Waves> {
    if !(FRAME_SAMPLES..=400_000).contains(&samples)
        || !samples.is_multiple_of(FRAME_SAMPLES)
        || bytes.len() != 44 + samples * 2
        || &bytes[..4] != b"RIFF"
        || &bytes[8..16] != b"WAVEfmt "
        || &bytes[36..40] != b"data"
        || bytes[20..28] != [1, 0, 1, 0, 128, 62, 0, 0]
        || bytes[32..36] != [2, 0, 16, 0]
    {
        return Err("invalid BA1 mono PCM".into());
    }
    let original: Arc<[f32]> = bytes[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect();
    let quiet: Arc<[f32]> = vec![0.0; samples].into();
    let second = match scene {
        Scene::Solo => quiet.clone(),
        Scene::Tie => original.clone(),
        Scene::Delayed => {
            let mut x = vec![0.0; samples];
            for (out, input) in x[FRAME_SAMPLES..].iter_mut().zip(original.iter()) {
                *out = input * 0.5;
            }
            x.into()
        }
    };
    Ok([original, second, quiet.clone(), quiet])
}

pub(super) struct Source {
    root: PathBuf,
    runtime: PathBuf,
    bank: Bank,
    pub(super) trial: Trial,
    pub(super) rows: Vec<Case>,
}

fn schedule(raw: &[u8]) -> Result<Vec<Case>> {
    let rows: Vec<Case> = serde_json::from_slice(raw)?;
    let mut seen = HashSet::new();
    if !(1..=1204).contains(&rows.len())
        || rows.iter().any(|row| {
            !seen.insert(&row.id)
                || !matches!(
                    row.initial.as_str(),
                    "off_off" | "on_off" | "on_on" | "off_on"
                )
                || !matches!(row.model.as_str(), "silent" | "turn_on" | "turn_off")
                || !matches!(row.fault.as_str(), "none" | "reject_first" | "ignore_first")
        })
    {
        return Err("invalid FJ1 test cases".into());
    }
    Ok(rows)
}

fn ba1(root: &Path) -> Result<Bank> {
    let mut bank = HashMap::new();
    for (split, pin) in BANKS {
        let dir = root.join(split);
        if dir.canonicalize()? != dir {
            return Err("linked synthetic bank".into());
        }
        for line in std::str::from_utf8(&bytes(&dir.join("manifest.jsonl"), pin)?)?.lines() {
            let v: Entry = serde_json::from_str(line)?;
            if !v.id.starts_with(split)
                || !v.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                || bank.insert(v.id.clone(), (split, v)).is_some()
            {
                return Err("invalid BA1 bank identity".into());
            }
        }
    }
    if bank.len() != 1204 {
        return Err("schedule outside BA1".into());
    }
    Ok(bank)
}

fn ensure_membership(rows: &[Case], bank: &Bank) -> Result {
    if rows.iter().any(|case| !bank.contains_key(&case.id)) {
        return Err("schedule outside synthetic bank".into());
    }
    Ok(())
}

// The audio-only observer has no socket, assistant or house. Reject even a
// stale fixture or a dangling link before opening the schedule.
fn tails_directory(runtime: &Path) -> Result {
    let mut entries = std::fs::read_dir(runtime)?;
    let input = entries.next().transpose()?.ok_or("missing FT68 schedule")?;
    if input.file_name() != "input.json"
        || !input.file_type()?.is_file()
        || entries.next().transpose()?.is_some()
    {
        return Err("unexpected FT68 runtime contents".into());
    }
    Ok(())
}

fn tails_conditions(rows: &[Case]) -> Result {
    if rows
        .iter()
        .any(|c| !matches!(c.scene, Scene::Solo) || c.model != "silent" || c.fault != "none")
    {
        return Err("invalid FT68 condition".into());
    }
    Ok(())
}

impl Source {
    pub(super) fn directories(trial: Trial) -> Result<(PathBuf, PathBuf)> {
        let root = PathBuf::from(std::env::var("NEXA_FJ_ROOT")?);
        let runtime = PathBuf::from(std::env::var("NEXA_FJ_RUN")?);
        private(&root, trial)?;
        private(&runtime, trial)?;
        if runtime.parent() != Some(Path::new("/tmp"))
            || !runtime
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|s| {
                    s.starts_with("fj1-")
                        && s.len() == 12
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                })
        {
            return Err("expected an isolated FJ1 runtime".into());
        }
        Ok((root, runtime))
    }

    pub(super) fn open(trial: Trial) -> Result<Self> {
        let (root, runtime) = Self::directories(trial)?;
        let socket = runtime.join("asr.sock").symlink_metadata()?;
        if !socket.file_type().is_socket()
            || socket.uid() != uid()
            || socket.mode() & 0o777 != 0o600
        {
            return Err("missing private ASR fixture".into());
        }
        Self::read(trial, root, runtime)
    }

    pub(super) fn open_tails() -> Result<Self> {
        let trial = Trial::Ba1(Prefix::Original);
        let (root, runtime) = Self::directories(trial)?;
        tails_directory(&runtime)?;
        let source = Self::read(trial, root, runtime)?;
        tails_conditions(&source.rows)?;
        Ok(source)
    }

    fn read(trial: Trial, root: PathBuf, runtime: PathBuf) -> Result<Self> {
        let raw = trial.file(&runtime.join("input.json"), &std::env::var("NEXA_FJ_PIN")?)?;
        let (rows, bank) = match trial {
            Trial::Ba1(_) => (schedule(&raw)?, ba1(&root)?),
            Trial::VoiceDesign => (design::schedule(&raw)?, design::bank(&root)?),
            Trial::Switch => (switch::schedule(&raw)?, switch::bank(&root)?),
        };
        ensure_membership(&rows, &bank)?;
        Ok(Self {
            root,
            runtime,
            bank,
            trial,
            rows,
        })
    }

    pub(super) fn output(&self) -> Result<File> {
        Ok(OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(self.runtime.join("receipts.jsonl"))?)
    }

    pub(super) fn socket(&self) -> PathBuf {
        self.runtime.join("asr.sock")
    }

    pub(super) fn models(&self) -> Result<PathBuf> {
        let models = self.root.join("assets/models");
        let ort = self.root.join("assets/lib/libonnxruntime.so");
        if std::env::var_os("ORT_DYLIB_PATH").as_deref() != Some(ort.as_os_str()) {
            return Err("unexpected ORT asset".into());
        }
        Ok(models)
    }

    pub(super) fn input(&self, case: &Case) -> Result<Waves> {
        let (split, v) = self.bank.get(&case.id).ok_or("unknown synthetic case")?;
        let dir = match self.trial {
            Trial::Ba1(_) => self.root.join(split),
            Trial::VoiceDesign => design::directory(&self.root)?,
            Trial::Switch => switch::directory(&self.root)?,
        };
        let raw = self
            .trial
            .file(&dir.join(format!("{}.wav", v.id)), &v.sha256)?;
        waves(&raw, v.samples, case.scene)
    }
}

#[cfg(test)]
#[path = "input/tests.rs"]
mod tests;

#[cfg(test)]
mod tail_input_tests {
    use super::*;

    #[test]
    fn rejects_links_and_any_extra_runtime_entry() -> Result {
        let dir = tempfile::tempdir()?;
        let runtime = dir.path();
        assert!(tails_directory(runtime).is_err());
        let input = runtime.join("input.json");
        std::os::unix::fs::symlink("missing", &input)?;
        assert!(tails_directory(runtime).is_err());
        std::fs::remove_file(&input)?;
        std::fs::write(&input, b"[]")?;
        tails_directory(runtime)?;
        for extra in ["asr.sock", "other.sock", "receipts.jsonl"] {
            let path = runtime.join(extra);
            std::fs::write(&path, b"")?;
            assert!(tails_directory(runtime).is_err());
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    #[test]
    fn observer_only_takes_the_solo_silent_fault_free_schedule() -> Result {
        let base = serde_json::json!({
            "id":"tune-0-000-0", "scene":"solo", "initial":"on_off",
            "model":"silent", "fault":"none",
        });
        tails_conditions(&schedule(&serde_json::to_vec(&[&base])?)?)?;
        for (field, value) in [
            ("scene", "delayed"),
            ("scene", "tie"),
            ("model", "turn_off"),
            ("fault", "ignore_first"),
        ] {
            let mut other = base.clone();
            other["id"] = "tune-0-001-0".into();
            other[field] = value.into();
            let rows = schedule(&serde_json::to_vec(&[&base, &other])?)?;
            assert!(tails_conditions(&rows).is_err());
        }
        Ok(())
    }
}
