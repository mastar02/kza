//! LP1. Read exactly three pinned synthetic archives in an isolated test.
//! No additional engines, devices, real conversations or action clients.
#![cfg(feature = "voice-lab")]
#![allow(clippy::unwrap_used)]

use nexa_audiod::dsp::FRAME_SAMPLES;
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use std::env;
use std::fmt::Write as _;
use std::fs::{OpenOptions, read};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[path = "late_pressure/inputs.rs"]
mod inputs;
#[path = "late_pressure/replay.rs"]
mod replay;

const PREFIX: usize = 60;
const SCHEMA: &str = "nexa-synthetic-late-pressure-v1";
const REFERENCE: &str = "d9a27d2399ae999f82eb2236aa19d4531610d47f";

fn sha(data: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in digest(&SHA256, data).as_ref() {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn git(args: &[&str]) -> String {
    let r = Command::new("git").args(args).output().unwrap();
    assert!(r.status.success());
    String::from_utf8(r.stdout).unwrap().trim().to_owned()
}

fn header(pin: &str) -> Value {
    assert!(git(&["status", "--porcelain", "--untracked-files=all"]).is_empty());
    let commit = git(&["rev-parse", "HEAD"]);
    assert_eq!(commit, env::var("NEXA_LP_GIT").unwrap());
    let tree = git(&["rev-parse", "HEAD:crates/nexa-audiod/src"]);
    let arm = if tree == REFERENCE { "A" } else { "B" };
    let mut compiled = serde_json::Map::new();
    for (path, bytes) in [
        (
            "tests/late_pressure.rs",
            include_bytes!("late_pressure.rs").as_slice(),
        ),
        (
            "tests/late_pressure/inputs.rs",
            include_bytes!("late_pressure/inputs.rs").as_slice(),
        ),
        (
            "tests/late_pressure/replay.rs",
            include_bytes!("late_pressure/replay.rs").as_slice(),
        ),
        (
            "src/runtime.rs",
            include_bytes!("../src/runtime.rs").as_slice(),
        ),
        (
            "src/endpoint.rs",
            include_bytes!("../src/endpoint.rs").as_slice(),
        ),
    ] {
        let hash = sha(bytes);
        assert_eq!(
            sha(&read(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()),
            hash
        );
        compiled.insert(path.to_owned(), json!(hash));
    }
    json!({"schema":SCHEMA,"plan":pin,"git":commit,"tree":tree,"arm":arm,"compiled":compiled})
}

async fn observe(row: &inputs::Row, wave: &inputs::Wave) -> Value {
    let mut runs = vec![replay::arm(wave, 0, None, &row.natural).await];
    for slot in &row.slots {
        if let Some(pin) = &slot.served {
            runs.push(replay::arm(wave, slot.gap, slot.p, pin).await);
        }
    }
    let repeated = replay::arm(wave, 0, None, &row.natural).await;
    assert_eq!(runs[0], repeated, "control drift on {}", row.id);
    runs.push(repeated);
    json!({"id":row.id,"runs":runs})
}

#[tokio::test]
#[ignore = "requires a registered synthetic LP1 plan, git commit and three pinned caches"]
async fn synthetic_late_pressure() {
    let root = PathBuf::from(env::var_os("NEXA_LP_ROOT").unwrap());
    let plan = PathBuf::from(env::var_os("NEXA_LP_PLAN").unwrap());
    let result = PathBuf::from(env::var_os("NEXA_LP_RESULT").unwrap());
    let pin = env::var("NEXA_LP_SHA256").unwrap();
    inputs::external(&root);
    inputs::external(result.parent().unwrap());
    let source = header(&pin);
    let frozen: inputs::Plan = serde_json::from_slice(&inputs::read(&plan, &pin)).unwrap();
    assert_eq!(frozen.schema, SCHEMA);
    assert_eq!(frozen.rows.len(), 1204);
    let mut rows = frozen.rows.iter();
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(result)
            .unwrap(),
    );
    writeln!(out, "{source}").unwrap();
    for (split, digest, count) in inputs::BANKS {
        for record in inputs::records(&root, split, digest, count) {
            let row = rows.next().unwrap();
            let wave = record.load(&root, split, row);
            let observation = tokio::time::timeout(Duration::from_secs(30), observe(row, &wave))
                .await
                .unwrap();
            writeln!(out, "{observation}").unwrap();
        }
        out.flush().unwrap();
    }
    assert!(rows.next().is_none());
    assert_eq!(header(&pin), source);
    inputs::read(&plan, &pin);
    writeln!(out, "{}", json!({"complete":frozen.rows.len(),"plan":pin})).unwrap();
    out.flush().unwrap();
}

#[tokio::test]
async fn one_quiet_pulse_with_no_trailing_model_frame() {
    let frames = 100;
    let wave = inputs::Wave {
        pcm: vec![0.001; FRAME_SAMPLES * frames].into(),
        scores: vec![inputs::Score::default(); frames].into(),
    };
    let mut pairs = vec![0u8; frames * 8];
    let baseline = sha(&pairs);
    pairs[30 * 8 + 4..31 * 8].copy_from_slice(&0.99_f32.to_le_bytes());
    let pressure = sha(&pairs);
    tokio::time::timeout(Duration::from_secs(8), async {
        let control = replay::arm(&wave, 0, None, &baseline).await;
        assert_eq!(control["timeline"]["detected"], json!([]));
        let pulse = replay::arm(&wave, 31, Some(30), &pressure).await;
        assert_eq!(pulse["timeline"]["detected"], json!([30]));
        assert_eq!(pulse["timeline"]["no_speech"].as_array().unwrap().len(), 1);
        assert_eq!(pulse["timeline"]["states"], "N".repeat(frames));
        assert_eq!(pulse["clips"], json!([]));
        assert_eq!(replay::arm(&wave, 0, None, &baseline).await, control);
    })
    .await
    .unwrap();
}
