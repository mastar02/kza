//! FJ620. Only a permutation or subset of the sealed IN614 waves can run.
//! The schedule fixes the fixture state. The recognizer receives no labels.
use super::*;

const MANIFEST: &str = "ce45ff9773f57c193234758669294678ff516c171ebc23951759b062c20b9d75";
const RECIPE: &str = "3452f8e2d5972e7128e2679eba630a2f7e6858681df79b880d424238fb831d4c";
const PROFILES: [&str; 4] = ["near", "far", "pause", "overlap"];
const COUNT: usize = 4 * 24 * PROFILES.len();

struct Slot {
    id: String,
    split: &'static str,
    voice: usize,
    item: usize,
    profile: &'static str,
}

fn slots() -> impl Iterator<Item = Slot> {
    (0..COUNT).map(|index| {
        let voice = index / (24 * PROFILES.len());
        let split = if voice < 2 { "tune" } else { "holdout" };
        let item = index / PROFILES.len() % 24;
        let p = index % PROFILES.len();
        Slot {
            id: format!("{split}-{}-{item:03}-{p}", 60 + voice),
            split,
            voice,
            item,
            profile: PROFILES[p],
        }
    })
}

pub(super) fn schedule(raw: &[u8]) -> Result<Vec<Case>> {
    let rows = super::schedule(raw).map_err(|_| "invalid IN614 schedule")?;
    // Exclude positional structs. FJ1 already checks unique IDs and closed keys.
    if rows.len() > COUNT
        || serde_json::from_slice::<Vec<serde_json::Map<String, serde_json::Value>>>(raw).is_err()
    {
        return Err("expected 1 to 384 IN614 case objects".into());
    }
    tails_conditions(&rows).map_err(|_| "expected solo, silent, fault-free IN614 cases")?;
    let states: HashMap<_, _> = slots()
        .map(|s| (s.id, if s.item % 4 == 2 { "off_off" } else { "on_off" }))
        .collect();
    if rows
        .iter()
        .any(|c| states.get(&c.id).copied() != Some(c.initial.as_str()))
    {
        return Err("invalid IN614 case or initial state".into());
    }
    Ok(rows)
}

// The manifest hash binds the full producer rows. Decode only geometry,
// identity and provenance, leaving reference text and expected effects out.
#[derive(Deserialize)]
struct Row<'a> {
    schema: &'a str,
    suite: &'a str,
    recipe_sha256: &'a str,
    room: &'a str,
    split: &'a str,
    id: &'a str,
    voice_index: usize,
    item: usize,
    pair: usize,
    profile: &'a str,
    samples: usize,
    sha256: String,
}

fn parse(raw: &[u8]) -> Result<Bank> {
    let mut bank = Bank::new();
    let mut hashes = HashSet::new();
    let mut lines = std::str::from_utf8(raw)?.lines();
    for slot in slots() {
        let line = lines.next().ok_or("missing IN614 row")?;
        let r: Row<'_> = serde_json::from_str(line).map_err(|_| "invalid IN614 row")?;
        if !line.starts_with('{')
            || r.schema != "nexa-synthetic-v1"
            || r.suite != "in614"
            || r.recipe_sha256 != RECIPE
            || r.room != "escritorio"
            || r.split != slot.split
            || r.id != slot.id
            || r.voice_index != slot.voice
            || r.item != slot.item
            || r.pair != slot.item % 4
            || r.profile != slot.profile
            || !(FRAME_SAMPLES..=400_000).contains(&r.samples)
            || !r.samples.is_multiple_of(FRAME_SAMPLES)
            || r.sha256.len() != 64
            || !r
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
            || !hashes.insert(r.sha256.clone())
        {
            return Err("unexpected IN614 stimulus".into());
        }
        let entry = Entry {
            id: slot.id,
            samples: r.samples,
            sha256: r.sha256,
        };
        bank.insert(entry.id.clone(), (slot.split, entry));
    }
    if !raw.ends_with(b"\n") || lines.next().is_some() {
        return Err("wrong IN614 manifest size".into());
    }
    Ok(bank)
}

pub(super) fn directory(root: &Path) -> Result<PathBuf> {
    let dir = root.join("in614-bank-a");
    private(root, Trial::Switch)?;
    private(&dir, Trial::Switch)?;
    Ok(dir)
}

fn inventory(dir: &Path, bank: &Bank) -> Result {
    let paths = dir
        .read_dir()?
        .map(|e| e.map(|f| f.path()))
        .collect::<std::io::Result<HashSet<_>>>()?;
    if bank.len() != COUNT
        || paths.len() != COUNT + 1
        || !paths.contains(&dir.join("manifest.jsonl"))
    {
        return Err("unexpected IN614 inventory".into());
    }
    // Authenticate even unscheduled slots before the first case. Source::input
    // rechecks the exact bytes of each selected WAV just before using it.
    for (_, entry) in bank.values() {
        let path = dir.join(format!("{}.wav", entry.id));
        if !paths.contains(&path)
            || design::bytes(&path, &entry.sha256)?.len() != 44 + 2 * entry.samples
        {
            return Err("unexpected IN614 WAV".into());
        }
    }
    Ok(())
}

pub(super) fn bank(root: &Path) -> Result<Bank> {
    let dir = directory(root)?;
    let bank = parse(&design::bytes(&dir.join("manifest.jsonl"), MANIFEST)?)?;
    inventory(&dir, &bank)?;
    Ok(bank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json, to_vec};
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
    };

    fn case(id: &str, initial: &str) -> Value {
        json!({"id": id, "scene": "solo", "initial": initial, "model": "silent", "fault": "none"})
    }

    #[test]
    fn only_the_registered_states_in_any_order_and_no_schedule_labels() -> Result {
        let mut all = Vec::new();
        for prefix in ["tune-60", "tune-61", "holdout-62", "holdout-63"] {
            for i in 0..24 {
                let state = match i {
                    2 | 6 | 10 | 14 | 18 | 22 => "off_off",
                    _ => "on_off",
                };
                for p in 0..4 {
                    all.push(case(&format!("{prefix}-{i:03}-{p}"), state));
                }
            }
        }
        for _ in 0..2 {
            let rows = schedule(&to_vec(&all)?)?;
            assert_eq!(rows.len(), 384);
            assert_eq!(serde_json::to_value(&rows)?.as_array(), Some(&all));
            all.reverse();
        }
        assert_eq!(schedule(&to_vec(&all[8..9])?)?.len(), 1);
        assert!(schedule(b"[]").is_err());
        assert!(schedule(&to_vec(&[&all[0], &all[0]])?).is_err());
        assert!(schedule(br#"[["tune-60-000-0","solo","on_off","silent","none"]]"#).is_err());
        let mut over = all.clone();
        over.push(case("holdout-63-024-0", "on_off"));
        assert!(schedule(&to_vec(&over)?).is_err());
        for (index, field, value) in [
            (0, "initial", "off_off"),
            (8, "initial", "on_off"),
            (24, "initial", "on_off"),
            (1, "initial", "on_on"),
            (1, "scene", "tie"),
            (1, "scene", "delayed"),
            (1, "model", "turn_off"),
            (1, "fault", "reject_first"),
            (1, "expected", "none"),
            (1, "id", "tune-0-000-0"),
            (1, "id", "holdout-60-000-0"),
            (1, "id", "tune-60-000-4"),
            (1, "id", "../tune-60-000-0"),
        ] {
            let mut bad = all[index].clone();
            bad[field] = json!(value);
            assert!(schedule(&to_vec(&[bad])?).is_err(), "{field}: {value}");
        }
        assert!(Trial::Switch.prefix() == Prefix::Original);
        assert_eq!(
            Trial::Switch.schema("other"),
            "nexa-synthetic-journey-in614-r1"
        );
        Ok(())
    }

    fn wav(i: usize) -> Vec<u8> {
        let mut raw = b"RIFF\x24\x0a\0\0WAVEfmt \x10\0\0\0".to_vec();
        raw.extend_from_slice(b"\x01\0\x01\0\x80\x3e\0\0\x00\x7d\0\0\x02\0\x10\0data\x00\x0a\0\0");
        raw.resize(44 + 2 * FRAME_SAMPLES, 0);
        raw[44..46].copy_from_slice(&i16::MIN.to_le_bytes());
        raw[46..48].copy_from_slice(&(i as i16).to_le_bytes());
        raw[42 + 2 * FRAME_SAMPLES..].copy_from_slice(&i16::MAX.to_le_bytes());
        raw
    }

    fn manifest() -> Vec<String> {
        let mut lines = Vec::new();
        for (v, split) in ["tune", "tune", "holdout", "holdout"]
            .into_iter()
            .enumerate()
        {
            for item in 0..24 {
                for (p, profile) in ["near", "far", "pause", "overlap"].into_iter().enumerate() {
                    let row = json!({
                        "schema":"nexa-synthetic-v1", "suite":"in614", "split":split,
                        "recipe_sha256":RECIPE, "room":"escritorio", "voice_index":v,
                        "item":item, "pair":item % 4, "profile":profile,
                        "id":format!("{split}-{}-{item:03}-{p}",60+v),
                        "sha256":sha(&wav(lines.len())), "samples":1280,
                        "text":"synthetic reference outside the schedule", "expected":"none",
                    });
                    lines.push(format!("{row}\n"));
                }
            }
        }
        lines
    }

    #[test]
    fn manifest_requires_the_full_ordered_population_and_distinct_wave_pins() -> Result {
        let mut lines = manifest();
        let full = lines.concat();
        let bank = parse(full.as_bytes())?;
        assert_eq!(bank.len(), 384);
        assert!(bank.contains_key("tune-60-000-0") && bank.contains_key("holdout-63-023-3"));
        assert!(parse(full.trim_end().as_bytes()).is_err());
        assert!(parse(lines[..383].concat().as_bytes()).is_err());
        assert!(parse(format!("{full}{}", lines[0]).as_bytes()).is_err());
        lines.swap(191, 192);
        assert!(parse(lines.concat().as_bytes()).is_err());
        lines.swap(191, 192);
        let first: Value = serde_json::from_str(&lines[0])?;
        for (key, value) in [
            ("split", json!("holdout")),
            ("suite", json!("ba15")),
            ("recipe_sha256", json!(MANIFEST)),
            ("room", json!("living")),
            ("id", json!("blind-vd54-000")),
            ("voice_index", json!(1)),
            ("item", json!(4)),
            ("pair", json!(1)),
            ("profile", json!("pause")),
            ("samples", json!(true)),
            ("samples", json!(1281)),
            ("samples", json!(400640)),
            ("sha256", json!("A".repeat(64))),
            ("sha256", json!(sha(&wav(1)))),
        ] {
            let mut bad = first.clone();
            bad[key] = value;
            lines[0] = format!("{bad}\n");
            assert!(parse(lines.concat().as_bytes()).is_err(), "{key}");
        }
        Ok(())
    }

    fn put(path: &Path, data: &[u8]) -> Result {
        fs::write(path, data)?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    #[test]
    fn every_slot_is_checked_and_the_selected_solo_wave_is_rechecked_intact() -> Result {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().canonicalize()?;
        let dir = root.join("in614-bank-a");
        fs::create_dir(&dir)?;
        for d in [&root, &dir] {
            fs::set_permissions(d, fs::Permissions::from_mode(0o700))?;
        }
        let raw = manifest().concat();
        put(&dir.join("manifest.jsonl"), raw.as_bytes())?;
        let grid = parse(raw.as_bytes())?;
        for (i, line) in raw.lines().enumerate() {
            let row: Row<'_> = serde_json::from_str(line)?;
            put(&dir.join(format!("{}.wav", row.id)), &wav(i))?;
        }
        inventory(&dir, &grid)?;
        assert!(
            bank(&root).is_err(),
            "invented input cannot replace the pinned bank"
        );
        let source = Source {
            root: root.clone(),
            runtime: root.clone(),
            bank: grid,
            trial: Trial::Switch,
            rows: schedule(&to_vec(&[case("tune-60-002-0", "off_off")])?)?,
        };
        ensure_membership(&source.rows, &source.bank)?;
        let read = || source.input(&source.rows[0]);
        let [desk, living, kitchen, hall] = read()?;
        let pcm: Vec<_> = desk
            .iter()
            .flat_map(|&x| ((x * 32768.) as i16).to_le_bytes())
            .collect();
        assert_eq!(pcm, &wav(8)[44..]);
        for other in [living, kitchen, hall] {
            assert_eq!(other.len(), FRAME_SAMPLES);
            assert!(other.iter().all(|x| *x == 0.));
        }
        let extra = dir.join("other");
        put(&extra, b"unexpected")?;
        assert!(inventory(&dir, &source.bank).is_err());
        fs::remove_file(&extra)?;
        let last = dir.join("holdout-63-023-3.wav");
        put(&last, &wav(382))?;
        assert!(inventory(&dir, &source.bank).is_err(), "unscheduled drift");
        fs::remove_file(&last)?;
        assert!(inventory(&dir, &source.bank).is_err());
        put(&last, &wav(383))?;
        inventory(&dir, &source.bank)?;
        let selected = dir.join("tune-60-002-0.wav");
        put(&selected, &wav(9))?;
        assert!(read().is_err());
        put(&selected, &wav(8))?;
        fs::set_permissions(&selected, fs::Permissions::from_mode(0o644))?;
        assert!(read().is_err());
        put(&selected, &wav(8))?;
        fs::rename(&selected, &extra)?;
        symlink(&extra, &selected)?;
        assert!(read().is_err());
        fs::remove_file(&selected)?;
        fs::rename(&extra, &selected)?;
        assert!(read().is_ok());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o750))?;
        assert!(read().is_err());
        Ok(())
    }
}
