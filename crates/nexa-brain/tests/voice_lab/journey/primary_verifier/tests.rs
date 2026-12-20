use super::*;
use serde_json::Value;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::sync::Mutex;

fn packet(id: &str, stamp: u16) -> Vec<u8> {
    let mut row = vec![id.len() as u8];
    row.extend(id.as_bytes());
    row.extend((FRAME_SAMPLES as u32).to_le_bytes());
    row.extend((f32::from(stamp) / 32768.).to_le_bytes());
    row.extend([0; (FRAME_SAMPLES - 2) * 4]);
    row.extend((-1f32).to_le_bytes());
    row
}

struct Double<'a> {
    calls: &'a Mutex<Vec<u16>>,
    fail: Option<usize>,
}

impl ShadowStt for Double<'_> {
    fn transcribe(&mut self, pcm: &[f32]) -> std::result::Result<String, AudioError> {
        let mut calls = self.calls.lock().map_err(|_| AudioError::Unavailable)?;
        assert_eq!(pcm.len(), FRAME_SAMPLES + 2 * 5120);
        assert!(pcm[..5120].iter().all(|x| x.to_bits() == 0));
        assert!(pcm[5120 + FRAME_SAMPLES..].iter().all(|x| x.to_bits() == 0));
        assert_eq!(pcm[5120 + FRAME_SAMPLES - 1], -1.);
        let stamp = (pcm[5120] * 32768.) as u16;
        calls.push(stamp);
        if self.fail == Some(calls.len()) {
            return Err(AudioError::Adapter("diagnostic sentinel".into()));
        }
        Ok(if stamp == 1 {
            String::new()
        } else {
            " ¡Sí!\n".into()
        })
    }
}

#[test]
fn two_fresh_passes_warm_up_on_the_same_clip_and_keep_every_read() -> Result {
    let mut raw = Vec::new();
    for i in 0..312 {
        let id = format!("tune-{}-{:03}-{}", i / 104, i / 2 % 52, i % 2);
        raw.extend(packet(&id, i as u16 + 1));
    }
    let rows = clips(&raw, COUNT)?;
    let calls = Mutex::new(Vec::new());
    let bytes = measure(&rows, || {
        calls.lock().map_err(|_| AudioError::Unavailable)?.push(0);
        Ok(Double {
            calls: &calls,
            fail: None,
        })
    })?;
    let mut expected = vec![0u16, 1];
    expected.extend(1..=312);
    expected.extend([0, 1]);
    expected.extend((1..=312).rev());
    assert_eq!(*calls.lock().map_err(|_| INVALID)?, expected);
    assert_eq!(bytes.last(), Some(&b'\n'));
    let output: Vec<Value> = std::str::from_utf8(&bytes)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    assert_eq!(output.len(), 624);
    for (idx, row) in output.iter().enumerate() {
        let reverse = idx >= COUNT;
        let clip = &rows[if reverse { 623 - idx } else { idx }];
        assert_eq!(row.as_object().ok_or(INVALID)?.len(), 9);
        assert_eq!(row["id"], clip.id);
        assert_eq!(row["reverse"], reverse);
        assert_eq!(row["samples"], FRAME_SAMPLES);
        assert_eq!(
            row["text"],
            if idx == 0 || idx == 623 {
                ""
            } else {
                " ¡Sí!\n"
            }
        );
        let padded: Vec<_> = clip.padded.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(
            row["pcm_sha256"],
            sha(&padded[5120 * 4..padded.len() - 5120 * 4])
        );
        assert_eq!(row["padded_sha256"], sha(&padded));
        for field in ["load_ns", "warmup_ns", "elapsed_ns"] {
            assert!(row[field].as_u64().is_some_and(|n| n > 0));
            if field != "elapsed_ns" {
                assert_eq!(row[field], output[if reverse { COUNT } else { 0 }][field]);
            }
        }
    }
    Ok(())
}

#[test]
fn failure_at_any_stage_discards_even_the_completed_forward_run() -> Result {
    let rows = clips(&packet("guard-2-047-3", 7), 1)?;
    assert!(measure::<Double<'_>>(&rows, || Err(AudioError::Unavailable)).is_err());
    for fail in 1..=4 {
        let calls = Mutex::new(Vec::new());
        let err = measure(&rows, || {
            Ok(Double {
                calls: &calls,
                fail: Some(fail),
            })
        })
        .err()
        .ok_or("unexpected successful inference")?;
        assert!(!err.to_string().contains("sentinel"));
        assert_eq!(calls.lock().map_err(|_| INVALID)?.len(), fail);
    }
    Ok(())
}

#[test]
fn parser_checks_ids_uniqueness_dimensions_and_the_exact_native_grid() {
    let row = packet("holdout-1-034-3", 1);
    assert!(clips(&row, 1).is_ok());
    for id in [
        "tune-3-000-0",
        "guard-0-048-1",
        "holdout-1-034-4",
        "blind-0-000-0",
        "tune-0-1-0",
        "tune-0-000-0/",
    ] {
        assert!(clips(&packet(id, 1), 1).is_err());
    }
    for extra in [packet("holdout-1-034-3", 2), packet("guard-0-000-1", 1)] {
        assert!(clips(&[row.clone(), extra].concat(), 2).is_err());
    }
    for len in [0, 1, row.len() - 1] {
        assert!(clips(&row[..len], 1).is_err());
    }
    assert!(clips(&row, COUNT).is_err());
    assert!(clips(&[row.clone(), vec![0]].concat(), 1).is_err());
    let pos = row.len() - FRAME_SAMPLES * 4;
    for n in [0u32, 1279, 112_640, u32::MAX] {
        let mut bad = row.clone();
        bad[pos - 4..pos].copy_from_slice(&n.to_le_bytes());
        assert!(clips(&bad, 1).is_err());
    }
    for v in [-0f32, f32::NAN, f32::INFINITY, 1., 0.001] {
        let mut bad = row.clone();
        bad[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
        assert!(clips(&bad, 1).is_err());
    }
}

#[test]
fn private_single_input_is_pinned_and_the_output_never_replaces_a_file() -> Result {
    let tmp = tempfile::tempdir()?;
    let run = tmp.path();
    let path = run.join("input.bin");
    let extra = run.join("other");
    let raw = packet("tune-2-057-1", 1);
    let len = raw.len() as u64;
    let pin = sha(&raw);
    fs::write(&path, &raw)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644))?;
    assert!(input(run, len, &pin).is_err());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    assert_eq!(input(run, len, &pin)?, raw);
    assert!(input(run, len, PIN).is_err());
    assert!(input(run, len - 1, &pin).is_err());
    fs::write(&path, packet("tune-2-057-1", 2))?;
    assert!(input(run, len, &pin).is_err());
    fs::write(&path, &raw)?;
    fs::write(&extra, [])?;
    assert!(input(run, len, &pin).is_err());
    fs::remove_file(&extra)?;
    let outside = tempfile::tempdir()?;
    let alias = outside.path().join("alias");
    fs::hard_link(&path, &alias)?;
    assert!(input(run, len, &pin).is_err());
    fs::remove_file(&path)?;
    symlink(&alias, &path)?;
    assert!(input(run, len, &pin).is_err());
    fs::remove_file(&path)?;
    fs::rename(alias, path)?;
    publish(run, b"first")?;
    let out = run.join("receipts.jsonl");
    assert_eq!(out.metadata()?.mode() & 0o7777, 0o600);
    assert!(publish(run, b"second").is_err());
    assert_eq!(fs::read(out)?, b"first");
    assert!(input(run, len, &pin).is_err());
    Ok(())
}
