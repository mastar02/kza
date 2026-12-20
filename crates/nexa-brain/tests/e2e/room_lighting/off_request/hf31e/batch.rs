//! Private, synthetic files only. Fail before opening the exclusive output
//! on malformed metadata. Never include the offending input in diagnostics.
use super::*;
use rustix::fs::OFlags;
use serde::Deserialize;
use std::{
    collections::HashSet,
    fs::{File, OpenOptions},
    io::{ErrorKind, Read as _},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
};

#[derive(Deserialize)]
pub(super) struct Read {
    pub text: String,
    pub avg_logprob: f32,
    pub no_speech_prob: f32,
    pub compression_ratio: f32,
}

#[derive(Clone, Copy, serde::Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Tail {
    Unknown,
    Quiet,
    Continued,
}

impl From<Tail> for v1::CommandTailState {
    fn from(value: Tail) -> Self {
        match value {
            Tail::Unknown => Self::Unspecified,
            Tail::Quiet => Self::Quiet,
            Tail::Continued => Self::Continued,
        }
    }
}

#[derive(Deserialize)]
pub(super) struct Clip {
    schema: String,
    pub id: String,
    pub clip: usize,
    pub parent: bool,
    pub start: usize,
    pub kind: i32,
    pub score: f32,
    pub solo: bool,
    pub rms: f32,
    pub samples: usize,
    pub shadow: String,
    pub leading_speech_cut: bool,
    pub command_tail: Tail,
    pub reads: Vec<Read>,
}

fn valid_id(id: &str) -> bool {
    let Some((voice, suffix)) = id.strip_prefix("blind-").and_then(|s| s.split_once('-')) else {
        return false;
    };
    matches!(voice, "40" | "41" | "42" | "43")
        && suffix.split_once('-').is_some_and(|(n, p)| {
            n.len() == 3
                && n.bytes().all(|b| b.is_ascii_digit())
                && n < "072"
                && matches!(p, "0" | "1" | "2" | "3")
        })
}

fn external(path: &Path) -> Result {
    let dir = path.parent().ok_or("missing HF31 directory")?;
    let meta = dir.symlink_metadata()?;
    if !path.is_absolute()
        || path.file_name().is_none()
        || !meta.is_dir()
        || dir.canonicalize()? != dir
        || meta.mode() & 0o7777 != 0o700
        || meta.uid() != rustix::process::getuid().as_raw()
    {
        return Err("HF31 requires a private canonical directory (0700)".into());
    }
    for parent in dir.ancestors() {
        match parent.join(".git").symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
            Ok(_) => return Err("HF31 paths must be outside Git".into()),
        }
    }
    Ok(())
}

fn private(file: &File) -> Result {
    let meta = file.metadata()?;
    if !meta.is_file()
        || meta.nlink() != 1
        || meta.mode() & 0o7777 != 0o600
        || meta.uid() != rustix::process::getuid().as_raw()
    {
        return Err("HF31 requires a private regular file (0600)".into());
    }
    Ok(())
}

pub(super) fn open(
    input: &Path,
    output: &Path,
    series: Series,
) -> Result<(String, Vec<Clip>, File)> {
    external(input)?;
    external(output)?;
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(input)?;
    private(&file)?;
    let before = file.metadata()?;
    let mut raw = String::new();
    file.read_to_string(&mut raw)?;
    let after = input.symlink_metadata()?;
    if before.ino() != after.ino()
        || before.dev() != after.dev()
        || before.modified()? != after.modified()?
        || before.len() != after.len()
        || after.len() != raw.len() as u64
    {
        return Err("HF31 input changed while reading".into());
    }
    private(&file)?;
    let clips = decode(&raw, series)?;
    let out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(output)?;
    private(&out)?;
    Ok((raw, clips, out))
}

pub(super) fn decode(raw: &str, series: Series) -> Result<Vec<Clip>> {
    let mut keys = HashSet::new();
    let mut clips = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let c: Clip = serde_json::from_str(line)
            .map_err(|_| format!("invalid HF31 fields on line {}", i + 1))?;
        if c.schema != "nexa-synthetic-v1"
            || !valid_id(&c.id)
            || c.clip == 0
            || !keys.insert((c.id.clone(), c.clip))
            || !matches!(c.kind, 1 | 5)
            || (c.parent && c.kind != Kind::Command as i32)
            || !(1..=1_048_576).contains(&c.samples)
            || c.start.checked_add(c.samples).is_none()
            || !(0.0..=1.0).contains(&c.score)
            || !(0.0..=1.0).contains(&c.rms)
            || !(1..=2).contains(&c.reads.len())
            || c.reads.iter().any(|r| {
                !r.avg_logprob.is_finite()
                    || !r.compression_ratio.is_finite()
                    || !r.no_speech_prob.is_finite()
            })
        {
            return Err(format!("invalid or duplicate HF31 clip on line {}", i + 1).into());
        }
        clips.push(c);
    }
    if series == Series::Later {
        later::validate(raw, &clips)?;
    }
    Ok(clips)
}
