//! Same BA15 inventory and CPU pins as WE5. No generic input path.
use super::{Case, Counts, MARKS, MIXES, N, VadEngine, measure};
use ring::digest::{SHA256, digest};
use rustix::{fs::OFlags, process::geteuid};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

const MANIFEST: &str = "44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf";
const SILERO: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";
const ORT: &str = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b";

pub(super) fn hex(data: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in data {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn sha(data: &[u8]) -> String {
    hex(digest(&SHA256, data).as_ref())
}

// Paths in the report are exactly the paths hashed at compile time.
// Include the normal-room fixture as a reference, not as an input wave.
fn sources() -> BTreeMap<&'static str, String> {
    macro_rules! sources {
        ($($path:literal),+ $(,)?) => {
            BTreeMap::from([$(
                ($path, sha(include_bytes!(concat!("../../../../../", $path)))),
            )+])
        };
    }
    sources!(
        "Cargo.toml",
        "Cargo.lock",
        "crates/nexa-audiod/Cargo.toml",
        "crates/nexa-audiod/src/endpoint.rs",
        "crates/nexa-audiod/src/endpoint/soft_onnx.rs",
        "crates/nexa-audiod/src/endpoint/soft_onnx/candidate.rs",
        "crates/nexa-audiod/src/endpoint/soft_onnx/sealed.rs",
        "crates/nexa-audiod/src/endpoint/soft_onnx/tests.rs",
        "crates/nexa-audiod/src/command_tail.rs",
        "crates/nexa-audiod/src/command_tail/probe_tails.rs",
        "crates/nexa-audiod/src/prefix_guard.rs",
        "crates/nexa-audiod/src/dsp.rs",
        "crates/nexa-audiod/src/traits.rs",
        "crates/nexa-audiod/src/hw/onnx/mod.rs",
        "crates/nexa-audiod/src/runtime.rs",
        "crates/nexa-audiod/tests/room_pipeline/primary_peak.rs",
    )
}

fn missing(path: &Path) -> bool {
    path.symlink_metadata()
        .is_err_and(|e| e.kind() == ErrorKind::NotFound)
}

fn private(path: &Path) -> (u64, u64) {
    let stat = path.symlink_metadata().unwrap();
    assert!(stat.is_dir() && stat.uid() == geteuid().as_raw() && stat.mode() & 0o7777 == 0o700);
    assert_eq!(path.canonicalize().unwrap().as_os_str(), path.as_os_str());
    assert!(path.ancestors().all(|dir| missing(&dir.join(".git"))));
    (stat.dev(), stat.ino())
}

fn checked(path: &Path, pin: &str, cap: usize) -> Vec<u8> {
    assert_eq!(path.canonicalize().unwrap().as_os_str(), path.as_os_str());
    let file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .unwrap();
    let stat = file.metadata().unwrap();
    assert!(stat.is_file() && stat.uid() == geteuid().as_raw() && stat.nlink() == 1);
    assert!(stat.len() <= cap as u64 && stat.mode() & 0o022 == 0);
    let mut data = Vec::with_capacity(stat.len() as usize);
    file.take(stat.len() + 1).read_to_end(&mut data).unwrap();
    assert_eq!(data.len() as u64, stat.len());
    assert_eq!(sha(&data), pin, "unverified HF30 input");
    data
}

fn inventory(bank: &Path) -> Vec<Case> {
    let raw = checked(&bank.join("manifest.jsonl"), MANIFEST, 884_963);
    let mut expected = HashSet::from([bank.join("manifest.jsonl")]);
    let cases: Vec<_> = std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let row: Case = serde_json::from_str(line).unwrap();
            assert_eq!(
                row.id,
                format!("blind-{}-{:03}-{}", 40 + i / 288, i / 4 % 72, i % 4)
            );
            assert_eq!(row.samples, (row.end.div_ceil(N) + 66) * N);
            assert!(row.onset >= 30 * N && row.onset < row.end);
            assert!(expected.insert(bank.join(format!("{}.wav", row.id))));
            row
        })
        .collect();
    assert_eq!(cases.len(), 1152);
    assert_eq!(cases.iter().map(|c| c.samples / N).sum::<usize>(), 143_349);
    for item in fs::read_dir(bank).unwrap() {
        assert!(expected.remove(&item.unwrap().path()));
    }
    assert!(expected.is_empty());
    cases
}

fn wave(bank: &Path, case: &Case) -> Vec<u8> {
    let len = 44 + 2 * case.samples;
    let raw = checked(&bank.join(format!("{}.wav", case.id)), &case.sha256, len);
    assert_eq!(raw.len(), len);
    raw
}

fn decode(raw: &[u8]) -> Vec<f32> {
    // BA15 pins the canonical S16 mono WAV with a 44-byte header.
    assert_eq!(&raw[..4], b"RIFF");
    assert_eq!(&raw[8..16], b"WAVEfmt ");
    assert_eq!(&raw[20..24], &[1, 0, 1, 0]);
    assert_eq!(raw[24..28], 16000_u32.to_le_bytes());
    assert_eq!(&raw[32..36], &[2, 0, 16, 0]);
    assert_eq!(&raw[36..40], b"data");
    raw[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| f32::from(i16::from_le_bytes(*x)) / 32768.)
        .collect()
}

pub(super) fn run<V: VadEngine>(
    root: &Path,
    part: &str,
    order: &str,
    open: impl FnOnce(&Path) -> V,
) {
    let n = match part {
        "design" => 54,      // 1 voice x 3 scripts x 6 categories x 3 profiles.
        "validation" => 486, // 3 voices x 9 other scripts x 6 categories x 3 profiles.
        _ => panic!("unknown partition"),
    };
    assert!(matches!(order, "forward" | "reverse"));
    let bank = root.join("ba15-bank-a");
    let dest = root.join(format!("hf30-v2-{part}-{order}.json"));
    let identity = (private(root), private(&bank));
    assert!(missing(&dest));
    let mut cases = inventory(&bank);
    let lib = root.join("assets/lib/libonnxruntime.so");
    let model = root.join("assets/models/vad/silero_vad.onnx");
    let check_assets = || {
        assert_eq!(std::env::var_os("ORT_DYLIB_PATH").unwrap(), lib.as_os_str());
        checked(&lib, ORT, 128 << 20);
        checked(&model, SILERO, 16 << 20);
    };
    check_assets();
    let mut vad = open(&model);
    let mut marks = MARKS;
    let mut modes = MIXES;
    if order == "reverse" {
        cases.reverse();
        marks.reverse();
        modes.reverse();
    }
    let mut rows = Vec::new();
    for case in &cases {
        let raw = wave(&bank, case);
        if case.part() != Some(part) {
            continue;
        }
        let samples = decode(&raw);
        for mark in marks {
            for mode in modes {
                rows.push(measure(case, &samples, mark, mode, &mut vad));
            }
        }
    }
    assert_eq!(rows.len(), n * MARKS.len() * MIXES.len());
    rows.sort_by(|a, b| (&a.id, a.mark_ms, a.mix).cmp(&(&b.id, b.mark_ms, b.mix)));
    let mut stats = BTreeMap::<String, Counts>::new();
    for row in &rows {
        let group = if row.category == "request" {
            "request"
        } else {
            "control"
        };
        stats
            .entry(format!("{}-{:?}-{group}", row.mark_ms, row.mix))
            .or_default()
            .observe(row);
    }
    check_assets();
    for case in inventory(&bank) {
        wave(&bank, &case);
    }
    assert_eq!((private(root), private(&bank)), identity);
    assert!(missing(&dest));
    let mut file = tempfile::NamedTempFile::new_in(root).unwrap();
    assert_eq!(file.as_file().metadata().unwrap().mode() & 0o777, 0o600);
    let report = json!({
        "schema":"hf30-v2", "part":part,
        "ba15_manifest_sha256":MANIFEST,
        "silero_vad_onnx_sha256":SILERO,
        "onnxruntime_so_sha256":ORT,
        "source_sha256":sources(),
        "post_close_frames":crate::command_tail::FRAMES,
        "stats":stats, "rows":rows,
    });
    let bytes = serde_json::to_vec(&report).unwrap();
    file.write_all(&bytes).unwrap();
    file.as_file().sync_all().unwrap();
    file.persist_noclobber(dest).unwrap();
    println!(
        "HF30-V2 {part} report_sha256={} stats={}",
        sha(&bytes),
        report["stats"]
    );
}

#[test]
fn unsealed_or_linked_bytes_cannot_enter_the_benchmark() {
    use std::panic::catch_unwind;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = root.join("manifest.jsonl");
    fs::write(&path, b"foreign").unwrap();
    let pin = sha(b"foreign");
    assert_eq!(checked(&path, &pin, 7), b"foreign");
    assert!(catch_unwind(|| inventory(&root)).is_err());
    assert!(catch_unwind(|| checked(&path, &pin, 6)).is_err());
    let link = root.join("alias");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    assert!(catch_unwind(|| checked(&link, &pin, 7)).is_err());
    fs::hard_link(&path, root.join("duplicate")).unwrap();
    assert!(catch_unwind(|| checked(&path, &pin, 7)).is_err());
}

#[test]
fn the_source_inventory_distinguishes_reference_and_candidate() {
    let seals = sources();
    assert_eq!(seals.len(), 16);
    assert!(seals.values().all(|pin| pin.len() == 64));
    assert_ne!(
        seals["crates/nexa-audiod/src/endpoint.rs"],
        seals["crates/nexa-audiod/src/endpoint/soft_onnx/candidate.rs"]
    );
}
