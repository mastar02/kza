//! Closed inventory and staged output. No arbitrary bank/model selection.
use super::{FRAME_SAMPLES, engines, init_cpu};
use ring::digest::{Context, SHA256, digest};
use rustix::{fs::OFlags, process::geteuid};
use serde::Deserialize;
use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const MANIFEST: &str = "44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf";
const CASES: usize = 1152;
const FRAMES: usize = 143_349;
const ASSETS: [(&str, &str); 5] = [
    (
        "lib/libonnxruntime.so",
        "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b",
    ),
    (
        "models/vad/silero_vad.onnx",
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    ),
    (
        "models/wakeword/melspectrogram.onnx",
        "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    ),
    (
        "models/wakeword/embedding_model.onnx",
        "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    ),
    (
        "models/wakeword/nexa.onnx",
        "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11",
    ),
];

#[derive(Deserialize)]
pub(super) struct Case {
    pub(super) id: String,
    pub(super) sha256: String,
    pub(super) request: bool,
    pub(super) samples: usize,
    pub(super) clipped: usize,
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn missing(path: &Path) -> bool {
    path.symlink_metadata()
        .is_err_and(|e| e.kind() == ErrorKind::NotFound)
}

fn private(path: &Path) -> (u64, u64) {
    let stat = path.symlink_metadata().unwrap();
    assert!(stat.is_dir() && stat.uid() == geteuid().as_raw() && stat.mode() & 0o7777 == 0o700);
    assert!(path.is_absolute() && path.canonicalize().unwrap().as_os_str() == path.as_os_str());
    assert!(path.ancestors().all(|dir| missing(&dir.join(".git"))));
    (stat.dev(), stat.ino())
}

pub(super) fn destination(root: &Path, out: &Path) -> (u64, u64) {
    let identity = private(root);
    let name = out.file_name().unwrap().to_str().unwrap();
    let label = name
        .strip_prefix("we5-")
        .unwrap()
        .strip_suffix(".jsonl")
        .unwrap();
    assert!(
        !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    );
    assert!(out.as_os_str() == root.join(name).as_os_str() && missing(out));
    identity
}

pub(super) fn checked(path: &Path, pin: &str, cap: u64) -> Vec<u8> {
    let before = path.symlink_metadata().unwrap();
    assert!(before.is_file() && path.canonicalize().unwrap().as_os_str() == path.as_os_str());
    let file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .unwrap();
    let stat = file.metadata().unwrap();
    assert!(stat.is_file() && stat.uid() == geteuid().as_raw() && stat.nlink() == 1);
    assert!(stat.len() <= cap && stat.mode() & 0o022 == 0);
    assert_eq!(
        (before.dev(), before.ino(), before.len()),
        (stat.dev(), stat.ino(), stat.len())
    );
    let mut data = Vec::with_capacity(stat.len() as usize);
    file.take(stat.len() + 1).read_to_end(&mut data).unwrap();
    assert_eq!(data.len() as u64, stat.len());
    assert!(
        hex(digest(&SHA256, &data).as_ref()) == pin,
        "WE5 input drift"
    );
    data
}

fn assets(root: &Path) {
    let dir = root.join("assets");
    assert!(env::var_os("ORT_DYLIB_PATH").unwrap() == dir.join(ASSETS[0].0).as_os_str());
    for (name, pin) in ASSETS {
        checked(&dir.join(name), pin, 128 << 20);
    }
}

fn inventory(bank: &Path) -> Vec<Case> {
    let manifest = checked(&bank.join("manifest.jsonl"), MANIFEST, 4 << 20);
    let mut expected = HashSet::from([bank.join("manifest.jsonl")]);
    let rows: Vec<_> = std::str::from_utf8(&manifest)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let case: Case = serde_json::from_str(line).unwrap();
            let id = format!("blind-{}-{:03}-{}", 40 + i / 288, (i / 4) % 72, i % 4);
            assert_eq!(case.id, id);
            assert!(case.samples > 0 && case.samples.is_multiple_of(FRAME_SAMPLES));
            assert_eq!(case.clipped, 0);
            assert!(expected.insert(bank.join(format!("{id}.wav"))));
            case
        })
        .collect();
    assert_eq!(rows.len(), CASES);
    assert_eq!(
        rows.iter()
            .map(|r| r.samples / FRAME_SAMPLES)
            .sum::<usize>(),
        FRAMES
    );
    for path in fs::read_dir(bank).unwrap() {
        assert!(expected.remove(&path.unwrap().path()));
    }
    assert!(expected.is_empty());
    rows
}

fn wave(bank: &Path, case: &Case) -> Vec<u8> {
    let n = 44 + 2 * case.samples;
    let data = checked(
        &bank.join(format!("{}.wav", case.id)),
        &case.sha256,
        n as u64,
    );
    assert_eq!(data.len(), n);
    data
}

pub(super) fn decode(data: &[u8], samples: usize) -> (Vec<f32>, String) {
    let mut wav = hound::WavReader::new(std::io::Cursor::new(data)).unwrap();
    let s = wav.spec();
    assert_eq!(
        (
            s.channels,
            s.sample_rate,
            s.bits_per_sample,
            s.sample_format
        ),
        (1, 16000, 16, hound::SampleFormat::Int)
    );
    let pcm: Vec<_> = wav
        .samples::<i16>()
        .map(|x| f32::from(x.unwrap()) / 32768.)
        .collect();
    assert_eq!(pcm.len(), samples);
    assert!(!pcm.is_empty() && pcm.len().is_multiple_of(FRAME_SAMPLES));
    let mut hash = Context::new(&SHA256);
    let mut bytes = [0_u8; FRAME_SAMPLES * 4];
    for frame in pcm.as_chunks::<FRAME_SAMPLES>().0 {
        for (dst, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(frame) {
            dst.copy_from_slice(&sample.to_le_bytes());
        }
        hash.update(&bytes);
    }
    (pcm, hex(hash.finish().as_ref()))
}

pub(super) fn run() {
    assert!(!env::vars_os().any(|(key, _)| key.as_bytes().starts_with(b"NEXA_LAB_")));
    let root = PathBuf::from(env::var_os("NEXA_WE5_ROOT").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_WE5_OUT").unwrap());
    let identity = destination(&root, &out);
    let bank = root.join("ba15-bank-a");
    let origin = private(&bank);
    let mut rows = inventory(&bank);
    if let Some(flag) = env::var_os("NEXA_WE5_REVERSE") {
        assert!(flag == "1");
        rows.reverse();
    }
    assets(&root);
    init_cpu().unwrap();
    let mut models = engines(&root.join("assets/models"));
    assert_eq!(destination(&root, &out), identity);
    let mut tmp = tempfile::NamedTempFile::new_in(&root).unwrap();
    assert_eq!(tmp.as_file().metadata().unwrap().mode() & 0o7777, 0o600);
    let mut count = (0, 0);
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        for case in &rows {
            let (pcm, pin) = decode(&wave(&bank, case), case.samples);
            let scan = models.scan(pcm.as_chunks::<FRAME_SAMPLES>().0);
            assert_eq!(scan.trace.len(), case.samples / FRAME_SAMPLES);
            count.0 += 1;
            count.1 += scan.trace.len();
            writeln!(writer, "{}", scan.row(case, pin)).unwrap();
        }
        writer.flush().unwrap();
    }
    assert_eq!(count, (CASES, FRAMES));
    tmp.as_file().sync_all().unwrap();
    assets(&root);
    assert_eq!(private(&bank), origin);
    for case in inventory(&bank) {
        wave(&bank, &case);
    }
    assert_eq!(destination(&root, &out), identity);
    tmp.persist_noclobber(out).unwrap();
}
