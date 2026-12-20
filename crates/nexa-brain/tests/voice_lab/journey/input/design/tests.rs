use super::*;
use serde_json::{Value, json, to_vec};
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
};

fn manifest(pin: &str) -> Vec<String> {
    (0..480)
        .filter(|i| !matches!(i, 90..=91 | 144..=145 | 330..=331 | 384..=385))
        .map(|slot| {
            let row = json!({
                "schema":"nexa-synthetic-v1","split":"blind",
                "id":format!("blind-vd54-{slot:03}"),"sha256":pin,"samples":1280
            });
            format!("{row}\n")
        })
        .collect()
}

fn case(i: usize) -> Value {
    json!({"id":format!("blind-vd54-{i:03}"),"scene":"solo","initial":"on_off","model":"silent","fault":"none"})
}

#[test]
fn forward_grid_has_exactly_eight_holes_and_no_annotations() -> Result {
    let mut rows = manifest(&"a".repeat(64));
    let full = rows.concat();
    let grid = parse(full.as_bytes())?;
    assert_eq!(grid.len(), 472);
    assert!(grid.contains_key("blind-vd54-479"));
    assert!(parse(full.trim_end().as_bytes()).is_err());
    assert!(parse(rows[1..].concat().as_bytes()).is_err());
    assert!(parse(format!("{full}{}", rows[0]).as_bytes()).is_err());
    rows.swap(90, 91);
    assert!(parse(rows.concat().as_bytes()).is_err());
    rows.swap(90, 91);
    let original: Value = serde_json::from_str(&rows[90])?;
    assert_eq!(original["id"], "blind-vd54-092");
    for (name, value) in [
        ("schema", json!("nexa-synthetic-journey-r1")),
        ("split", json!("tune")),
        ("id", json!("blind-vd54-090")),
        ("id", json!("blind-vd54-089")),
        ("samples", json!(1281)),
        ("samples", json!(true)),
        ("samples", json!(0)),
        ("sha256", json!("A".repeat(64))),
        ("sha256", json!("0".repeat(63))),
        ("expected", json!("on")),
    ] {
        let mut bad = original.clone();
        bad[name] = value;
        rows[90] = format!("{bad}\n");
        assert!(parse(rows.concat().as_bytes()).is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn schedule_can_select_existing_slots_only_and_cannot_change_the_prefix() -> Result {
    let grid = parse(manifest(&"b".repeat(64)).concat().as_bytes())?;
    let list: Vec<_> = (0..81).rev().map(case).collect();
    let rows = schedule(&to_vec(&list[1..])?)?;
    assert_eq!(rows.len(), 80);
    assert_eq!(rows[0].id, "blind-vd54-079");
    ensure_membership(&rows, &grid)?;
    assert!(schedule(&to_vec(&list)?).is_err());
    assert!(schedule(b"[]").is_err());
    assert!(schedule(&to_vec(&[case(1), case(1)])?).is_err());
    assert!(schedule(br#"[["blind-vd54-000","solo","on_off","silent","none"]]"#).is_err());
    let mut annotated = case(1);
    annotated["label"] = json!("reject");
    assert!(schedule(&to_vec(&[annotated])?).is_err());
    for key in [
        "blind-vd54-090",
        "blind-vd54-384",
        "blind-vd54-480",
        "tune-0-000-0",
        "../blind-vd54-001",
    ] {
        let mut missing = case(1);
        missing["id"] = json!(key);
        let schedule = schedule(&to_vec(&[missing])?)?;
        assert!(ensure_membership(&schedule, &grid).is_err());
    }
    let base = "nexa-synthetic-journey-r1";
    assert!(Trial::VoiceDesign.prefix() == Prefix::Original);
    assert_eq!(
        Trial::VoiceDesign.schema(base),
        "nexa-synthetic-journey-vd54-r1"
    );
    assert_eq!(Trial::Ba1(Prefix::Original).schema(base), base);
    #[cfg(feature = "journey-late-prefix")]
    {
        let margin = Trial::Ba1(Prefix::Margin);
        let lp = "nexa-synthetic-journey-lp5-b-r1";
        assert!(margin.prefix() == Prefix::Margin);
        assert_eq!(margin.schema(lp), lp);
    }
    Ok(())
}

fn chmod(path: &Path, mode: u32) -> Result {
    fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    Ok(())
}

#[test]
fn authenticated_schedule_cannot_substitute_a_wave_or_a_bank() -> Result {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().canonicalize()?;
    let adapter = root.join("vd54-adapter");
    let forward = adapter.join("forward");
    fs::create_dir_all(&forward)?;
    for folder in [&root, &adapter, &forward] {
        chmod(folder, 0o700)?;
    }

    // One invented 80 ms frame. No authentic manifest or acquisition needed.
    let mut wav = b"RIFF\x24\x0a\0\0WAVEfmt \x10\0\0\0".to_vec();
    wav.extend_from_slice(b"\x01\0\x01\0\x80\x3e\0\0\x00\x7d\0\0\x02\0\x10\0");
    wav.extend_from_slice(b"data\x00\x0a\0\0");
    wav.resize(44 + 2 * FRAME_SAMPLES, 0);
    wav[44..46].copy_from_slice(&i16::MIN.to_le_bytes());
    let raw = manifest(&sha(&wav)).concat();
    let manifest = forward.join("manifest.jsonl");
    fs::write(&manifest, &raw)?;
    chmod(&manifest, 0o600)?;
    let grid = parse(raw.as_bytes())?;
    for id in grid.keys() {
        let path = forward.join(format!("{id}.wav"));
        fs::write(&path, &wav)?;
        chmod(&path, 0o600)?;
    }
    inventory(&forward, &grid)?;
    assert_eq!(bytes(&manifest, &sha(raw.as_bytes()))?, raw.as_bytes());
    assert!(
        bank(&root).is_err(),
        "valid shape must not replace the pinned manifest"
    );
    let source = Source {
        root: root.clone(),
        runtime: root.clone(),
        trial: Trial::VoiceDesign,
        bank: grid,
        rows: schedule(&to_vec(&[case(0)])?)?,
    };
    let read = || source.input(&source.rows[0]);
    let [desk, living, kitchen, hall] = read()?;
    assert_eq!(desk[0], -1.);
    for other in [living, kitchen, hall] {
        assert_eq!(other.len(), FRAME_SAMPLES);
        assert!(other.iter().all(|x| *x == 0.0));
    }
    let path = forward.join("blind-vd54-000.wav");
    let extra = forward.join("blind-vd54-090.wav");
    fs::rename(&manifest, &extra)?;
    assert!(inventory(&forward, &source.bank).is_err());
    fs::rename(&extra, &manifest)?;
    fs::write(&extra, &wav)?;
    assert!(inventory(&forward, &source.bank).is_err());
    fs::remove_file(&extra)?;
    fs::hard_link(&path, &extra)?;
    assert!(read().is_err());
    fs::remove_file(&extra)?;
    chmod(&path, 0o644)?;
    assert!(read().is_err());
    chmod(&path, 0o600)?;
    chmod(&adapter, 0o755)?;
    assert!(read().is_err());
    chmod(&adapter, 0o700)?;
    assert!(read().is_ok());
    wav[44] ^= 1;
    fs::write(&path, &wav)?;
    assert!(read().is_err(), "same size, different digest");
    fs::remove_file(&path)?;
    symlink(forward.join("blind-vd54-001.wav"), &path)?;
    assert!(read().is_err());
    fs::rename(&forward, adapter.join("reverse"))?;
    symlink("reverse", &forward)?;
    assert!(directory(&root).is_err());
    Ok(())
}
