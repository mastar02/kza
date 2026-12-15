//! Persist only room-scoped consent, never any reviewed content.
//! The steady-state disk record for private review is *paused*, even while
//! active. Only a drained, clean service stop can hand consent to the next
//! process, which must consume that handoff before accepting any audio.
use ring::digest::{SHA256, digest};
use std::{io, path::Path};

// The only persistent value is a consent marker scoped to the configured
// rooms. Adding or removing a room requires a new explicit confirmation.
fn consent(scope: &[String]) -> String {
    let mut key = Vec::new();
    for id in scope {
        key.extend_from_slice(&(id.len() as u64).to_be_bytes());
        key.extend_from_slice(id.as_bytes());
    }
    format!("nexa.command-review.v1.{:?}", digest(&SHA256, &key))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Commands,
    Private,
    Guests,
}

fn marker_value(scope: &[String], mode: Mode) -> Option<String> {
    let legacy = consent(scope);
    match mode {
        Mode::Off => None,
        Mode::Commands => Some(legacy),
        Mode::Private => Some(format!("nexa.private-review.v2.{legacy}")),
        Mode::Guests => Some(format!("nexa.guest-pause.v2.{legacy}")),
    }
}

fn persisted(path: &Path, scope: &[String]) -> io::Result<Mode> {
    use std::os::unix::fs::MetadataExt;
    let meta = match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Mode::Off),
        result => result?,
    };
    let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    if !meta.is_file()
        || meta.mode() & 0o077 != 0
        || meta.uid() != std::fs::metadata(parent)?.uid()
        || meta.len() > 256
        || meta.nlink() != 1
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let actual = std::fs::read_to_string(path)?;
    [Mode::Commands, Mode::Private, Mode::Guests]
        .into_iter()
        .find(|&mode| marker_value(scope, mode).as_ref() == Some(&actual))
        .ok_or_else(|| io::ErrorKind::InvalidData.into())
}

fn persist(
    path: &Path,
    content: Option<&str>,
    generation: &str,
    sync: impl FnOnce(&std::fs::File) -> io::Result<()>,
) -> io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let parent = std::fs::File::open(path.parent().ok_or(io::ErrorKind::InvalidInput)?)?;
    if let Some(text) = content {
        if generation.is_empty() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let tmp = path.with_extension(generation);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        if let Err(error) = file
            .write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .and_then(|()| std::fs::rename(&tmp, path))
        {
            let _ = std::fs::remove_file(&tmp);
            return Err(error);
        }
        // Removing the replacement here would silently enable legacy
        // observation on restart. Keep a valid marker even on fsync failure.
        sync(&parent)?;
    } else {
        match std::fs::remove_file(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            result => result?,
        }
        sync(&parent)?;
    }
    Ok(())
}

fn write(path: &Path, scope: &[String], mode: Mode, generation: &str) -> io::Result<()> {
    let content = marker_value(scope, mode);
    persist(
        path,
        content.as_deref(),
        generation,
        std::fs::File::sync_all,
    )
}

pub(super) fn load(path: &Path, scope: &[String], generation: &str) -> io::Result<Mode> {
    let saved = persisted(path, scope)?;
    if saved == Mode::Private {
        // Never start collecting unless a durable pause is already in place.
        write(path, scope, Mode::Guests, generation)?;
    }
    Ok(saved)
}

pub(super) fn save(path: &Path, scope: &[String], mode: Mode, generation: &str) -> io::Result<()> {
    if matches!(mode, Mode::Guests | Mode::Private) {
        // No allocation or rename needed to pause, even on a full disk.
        if matches!(persisted(path, scope), Ok(Mode::Guests)) {
            return std::fs::File::open(path.parent().ok_or(io::ErrorKind::InvalidInput)?)?
                .sync_all();
        }
        return write(path, scope, Mode::Guests, generation);
    }
    write(path, scope, mode, generation)
}

pub(super) fn handoff(path: &Path, scope: &[String], generation: &str) -> io::Result<()> {
    if persisted(path, scope)? != Mode::Guests {
        return Err(io::ErrorKind::InvalidData.into());
    }
    write(path, scope, Mode::Private, generation)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn failed_sync_or_interrupted_handoff_cannot_restart_active_or_as_legacy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("policy");
        let scope = ["room1".to_owned()];
        let paused = marker_value(&scope, Mode::Guests);
        assert!(
            persist(&path, paused.as_deref(), "nonce", |_| Err(
                io::ErrorKind::Other.into()
            ))
            .is_err()
        );
        assert!(load(&path, &scope, "reload").unwrap() == Mode::Guests);
        save(&path, &scope, Mode::Private, "enable").unwrap();
        // An existing temporary file forces create_new to fail. A running
        // session already has a durable guest marker.
        std::fs::write(path.with_extension("full"), "").unwrap();
        save(&path, &scope, Mode::Guests, "full").unwrap();
        assert!(handoff(&path, &scope, "full").is_err());
        assert!(load(&path, &scope, "reload").unwrap() == Mode::Guests);
        handoff(&path, &scope, "stop").unwrap();
        assert!(load(&path, &scope, "full").is_err());
        save(&path, &scope, Mode::Guests, "cancel").unwrap();
        assert!(load(&path, &scope, "reload").unwrap() == Mode::Guests);
    }
}
