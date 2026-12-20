//! FT69-O. Offline verifier on the exact first BA1 deliveries, including
//! controls. No capture, routing, tail proof, socket or model selection.
use super::{Result, Source, Trial, array::Prefix, input::open_file, sha};
use nexa_audiod::{
    dsp::FRAME_SAMPLES,
    hw::onnx::{Parakeet, init_cpu},
    traits::{AudioError, ShadowStt},
};
use serde_json::json;
use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
    time::Instant,
};

const PIN: &str = "6b7e33c4c1679bf895cce1661a12df0685a2a9aab936e83abfcaa343c9985b5e";
const SIZE: u64 = 66_289_301;
const COUNT: usize = 312;
const PAD: usize = 4 * FRAME_SAMPLES;
const INVALID: &str = "invalid FT69-O synthetic input";

struct Clip {
    id: String,
    pcm_sha256: String,
    padded_sha256: String,
    padded: Vec<f32>,
}

fn valid_id(id: &str) -> bool {
    let parts: Vec<_> = id.split('-').collect();
    let [split, voice, phrase, profile] = parts.as_slice() else {
        return false;
    };
    let (voices, limit, profiles) = match *split {
        "tune" => ("3", "058", "2"),
        "guard" => ("3", "048", "4"),
        "holdout" => ("2", "035", "4"),
        _ => return false,
    };
    [
        (*voice, 1, voices),
        (*phrase, 3, limit),
        (*profile, 1, profiles),
    ]
    .into_iter()
    .all(|(s, width, bound)| s.len() == width && s.bytes().all(|b| b.is_ascii_digit()) && s < bound)
}

fn take<'a>(raw: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (item, rest) = raw.split_at_checked(n).ok_or(INVALID)?;
    *raw = rest;
    Ok(item)
}

fn clips(mut raw: &[u8], count: usize) -> Result<Vec<Clip>> {
    let mut ids = HashSet::new();
    let mut signals = HashSet::new();
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let len = usize::from(take(&mut raw, 1)?[0]);
        let id = std::str::from_utf8(take(&mut raw, len)?)?;
        let n = u32::from_le_bytes(take(&mut raw, 4)?.try_into()?) as usize;
        if !valid_id(id)
            || !ids.insert(id)
            || n == 0
            || n > 112_000
            || !n.is_multiple_of(FRAME_SAMPLES)
        {
            return Err(INVALID.into());
        }
        let pcm = take(&mut raw, n * 4)?;
        let pcm_sha256 = sha(pcm);
        if !signals.insert(pcm_sha256.clone()) {
            return Err(INVALID.into());
        }

        // Same 320 ms on both sides as SharedShadow::transcribe. Bind
        // the exact little-endian bytes of the model input as well.
        let mut bytes = vec![0; (n + 2 * PAD) * 4];
        bytes[PAD * 4..(PAD + n) * 4].copy_from_slice(pcm);
        let mut padded = Vec::with_capacity(n + 2 * PAD);
        for unit in bytes.chunks_exact(4) {
            let x = f32::from_le_bytes(unit.try_into()?);
            // BA1 native signals round-trip exactly through S16/32768.
            // This rejects non-finite values, negative zero and gain changes off the grid.
            if (f32::from((x * 32768.0) as i16) / 32768.0).to_bits() != x.to_bits() {
                return Err(INVALID.into());
            }
            padded.push(x);
        }
        rows.push(Clip {
            id: id.to_owned(),
            pcm_sha256,
            padded_sha256: sha(&bytes),
            padded,
        });
    }
    if !raw.is_empty() {
        return Err(INVALID.into());
    }
    Ok(rows)
}

fn input(run: &Path, size: u64, pin: &str) -> Result<Vec<u8>> {
    let mut entries = fs::read_dir(run)?;
    let entry = entries.next().transpose()?.ok_or(INVALID)?;
    if entry.file_name() != "input.bin"
        || !entry.file_type()?.is_file()
        || entries.next().transpose()?.is_some()
    {
        return Err(INVALID.into());
    }
    let path = run.join("input.bin");
    let fd = open_file(&path)?;
    let meta = fd.metadata()?;
    if !meta.is_file()
        || meta.len() != size
        || meta.mode() & 0o7777 != 0o600
        || meta.uid() != rustix::process::getuid().as_raw()
        || meta.nlink() != 1
    {
        return Err(INVALID.into());
    }
    let mut raw = Vec::with_capacity(size as usize);
    fd.take(size + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 != size || sha(&raw) != pin {
        return Err(INVALID.into());
    }
    Ok(raw)
}

fn elapsed(start: Instant) -> Result<u64> {
    let ns = u64::try_from(start.elapsed().as_nanos())?;
    if ns == 0 {
        return Err("invalid FT69-O clock".into());
    }
    Ok(ns)
}

fn measure<M: ShadowStt>(
    rows: &[Clip],
    mut open: impl FnMut() -> std::result::Result<M, AudioError>,
) -> Result<Vec<u8>> {
    let first = rows.first().ok_or(INVALID)?;
    let mut output = Vec::new();
    for reverse in [false, true] {
        let start = Instant::now();
        let mut model = open().map_err(|_| "FT69-O model load failed")?;
        let load_ns = elapsed(start)?;
        let start = Instant::now();
        model
            .transcribe(&first.padded)
            .map_err(|_| "FT69-O warmup failed")?;
        let warmup_ns = elapsed(start)?;
        for i in 0..rows.len() {
            let clip = &rows[if reverse { rows.len() - 1 - i } else { i }];
            let start = Instant::now();
            let text = model
                .transcribe(&clip.padded)
                .map_err(|_| "FT69-O inference failed")?;
            let elapsed_ns = elapsed(start)?;
            let row = json!({
                "id":clip.id, "reverse":reverse, "pcm_sha256":clip.pcm_sha256,
                "padded_sha256":clip.padded_sha256, "samples":clip.padded.len()-2*PAD,
                "text":text, "elapsed_ns":elapsed_ns, "load_ns":load_ns, "warmup_ns":warmup_ns,
            });
            serde_json::to_writer(&mut output, &row)?;
            output.push(b'\n');
        }
    }
    Ok(output)
}

fn publish(run: &Path, receipts: &[u8]) -> Result {
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(run.join("receipts.jsonl"))?;
    if out.metadata()?.mode() & 0o7777 != 0o600 {
        return Err("invalid FT69-O receipt mode".into());
    }
    out.write_all(receipts)?;
    out.sync_all()?;
    Ok(())
}

pub(super) fn run() -> Result {
    let trial = Trial::Ba1(Prefix::Original);
    let (root, run) = Source::directories(trial).map_err(|_| INVALID)?;
    let ort = root.join("assets/lib/libonnxruntime.so");
    if std::env::var_os("ORT_DYLIB_PATH").as_deref() != Some(ort.as_os_str())
        || std::env::var_os("NEXA_FJ_PIN").as_deref() != Some(std::ffi::OsStr::new(PIN))
        || run.metadata()?.mode() & 0o7777 != 0o700
    {
        return Err(INVALID.into());
    }
    let rows = clips(&input(&run, SIZE, PIN)?, COUNT)?;
    let model = root.join("assets/models/stt/nemo-parakeet-tdt-0.6b-v3");
    init_cpu().map_err(|_| "FT69-O CPU initialization failed")?;
    let receipts = measure(&rows, || Parakeet::open(&model))?;
    // No output file until both orders and the final input check succeed.
    let (still_root, still_run) = Source::directories(trial).map_err(|_| INVALID)?;
    if root != still_root || run != still_run || run.metadata()?.mode() & 0o7777 != 0o700 {
        return Err(INVALID.into());
    }
    input(&run, SIZE, PIN)?;
    publish(&run, &receipts)
}

#[cfg(test)]
#[path = "primary_verifier/tests.rs"]
mod tests;
