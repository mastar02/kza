//! VD54-J. Only the authenticated forward adapter is a source of identities.
//! A batch can revisit this fixed population in another order, never select
//! a different directory, put labels in the schedule or invent missing slots.
use super::*;
use std::fs::Metadata;

const MANIFEST: &str = "e831c0995645c62eae0c33f21e86e3d3061a96c3a97abaeeafd873fa906be5cb";
const OMITTED: [usize; 8] = [90, 91, 144, 145, 330, 331, 384, 385];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    schema: String,
    split: String,
    id: String,
    samples: usize,
    sha256: String,
}

pub(super) fn directory(root: &Path) -> Result<PathBuf> {
    let adapter = root.join("vd54-adapter");
    let forward = adapter.join("forward");
    for dir in [root, &adapter, &forward] {
        private(dir, Trial::VoiceDesign)?;
    }
    Ok(forward)
}

fn regular(m: &Metadata) -> bool {
    m.is_file() && m.uid() == uid() && m.mode() & 0o7777 == 0o600 && m.nlink() == 1
}

// Check permissions on the same descriptor that supplies the pinned bytes.
// Keep FJ1's existing file policy for the historical banks and scheduler.
pub(super) fn bytes(path: &Path, pin: &str) -> Result<Vec<u8>> {
    let fd = open_file(path)?;
    let before = fd.metadata()?;
    if !regular(&before) || path.canonicalize()? != path {
        return Err("invalid private VD54 file".into());
    }
    let raw = checked_bytes(fd, pin)?;
    let after = path.symlink_metadata()?;
    if !regular(&after) || (before.dev(), before.ino()) != (after.dev(), after.ino()) {
        return Err("VD54 file replaced".into());
    }
    Ok(raw)
}

pub(super) fn schedule(raw: &[u8]) -> Result<Vec<Case>> {
    let rows = super::schedule(raw).map_err(|_| "invalid VD54 schedule")?;
    // Serde accepts tuples as structs. Require the named, closed form.
    if rows.len() > 80
        || serde_json::from_slice::<Vec<serde_json::Map<String, serde_json::Value>>>(raw).is_err()
    {
        return Err("expected 1 to 80 VD54 case objects".into());
    }
    Ok(rows)
}

fn parse(raw: &[u8]) -> Result<Bank> {
    let mut bank = Bank::new();
    let mut lines = std::str::from_utf8(raw)?.lines();
    for slot in (0..480).filter(|i| !OMITTED.contains(i)) {
        let line = lines.next().ok_or("missing VD54 row")?;
        let row: Row = serde_json::from_str(line).map_err(|_| "invalid VD54 manifest row")?;
        if !line.starts_with('{')
            || row.schema != "nexa-synthetic-v1"
            || row.split != "blind"
            || row.id != format!("blind-vd54-{slot:03}")
            || !(FRAME_SAMPLES..=400_000).contains(&row.samples)
            || !row.samples.is_multiple_of(FRAME_SAMPLES)
            || row.sha256.len() != 64
            || !row
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        {
            return Err("unexpected VD54 stimulus".into());
        }
        let entry = Entry {
            id: row.id,
            samples: row.samples,
            sha256: row.sha256,
        };
        bank.insert(entry.id.clone(), ("blind", entry));
    }
    if !raw.ends_with(b"\n") || lines.next().is_some() {
        return Err("wrong VD54 manifest size".into());
    }
    Ok(bank)
}

fn inventory(dir: &Path, bank: &Bank) -> Result {
    let paths = dir
        .read_dir()?
        .map(|e| e.map(|f| f.path()))
        .collect::<std::io::Result<HashSet<_>>>()?;
    if paths.len() != bank.len() + 1 || !paths.contains(&dir.join("manifest.jsonl")) {
        return Err("unexpected VD54 inventory".into());
    }
    for (_, entry) in bank.values() {
        let path = dir.join(format!("{}.wav", entry.id));
        let m = path.symlink_metadata()?;
        if !paths.contains(&path) || !regular(&m) || m.len() != (44 + 2 * entry.samples) as u64 {
            return Err("unexpected VD54 WAV".into());
        }
    }
    Ok(())
}

pub(super) fn bank(root: &Path) -> Result<Bank> {
    let dir = directory(root)?;
    let bank = parse(&bytes(&dir.join("manifest.jsonl"), MANIFEST)?)?;
    inventory(&dir, &bank)?;
    Ok(bank)
}

#[cfg(test)]
#[path = "design/tests.rs"]
mod tests;
