//! WK554, WA575 and WA587. Compare independent OWW views on sealed BA1 only.
//! No continuation at EOF, VAD, recognition, publication or actuation.
//! Assumes a stable private tree. We verify the four named assets before
//! and after inference, not concurrent changes between those observations.
#![cfg(unix)]
#![allow(clippy::unwrap_used)]

use nexa_audiod::{dsp::FRAME_SAMPLES as FRAME, traits::WakeEngine};
use ring::digest::{Context, SHA256, digest};
use rustix::{fs::OFlags, process::geteuid};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

#[path = "wake_half_frame/emphasis.rs"]
mod emphasis;
#[path = "wake_half_frame/expand.rs"]
mod expand;
#[path = "wake_half_frame/tempo.rs"]
mod tempo;

const HALF: usize = 640;
const _: () = assert!(FRAME == HALF * 2);

#[derive(Deserialize)]
struct Case {
    id: String,
    sha256: String,
    samples: usize,
}

// Indices use the zero-based source clock, not a shifted annotation clock.
// A crossing is every qualifying frame, including adjacent hits.
#[derive(Serialize)]
struct Row<'a> {
    id: &'a str,
    sha256: &'a str,
    samples: usize,
    primary40: Vec<usize>,
    shifted40: Vec<usize>,
    shifted60: Vec<usize>,
    trace_sha256: String,
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn measure<'a>(case: &'a Case, pcm: &[f32], models: &mut [impl WakeEngine; 2]) -> Row<'a> {
    let (frames, rest) = pcm.as_chunks::<FRAME>();
    assert!(!frames.is_empty() && rest.is_empty() && pcm.len() == case.samples);
    let [primary, shifted] = models;
    primary.reset();
    shifted.reset();
    let mut delayed = [0.0; FRAME];
    let mut trace = Context::new(&SHA256);
    let mut row = Row {
        id: &case.id,
        sha256: &case.sha256,
        samples: pcm.len(),
        primary40: vec![],
        shifted40: vec![],
        shifted60: vec![],
        trace_sha256: String::new(),
    };
    for (i, frame) in frames.iter().enumerate() {
        delayed[HALF..].copy_from_slice(&frame[..HALF]);
        let p = primary.wake_score(frame).unwrap();
        let s = shifted.wake_score(&delayed).unwrap();
        // Exactly two little-endian f32s per source frame, primary first.
        for score in [p, s] {
            assert!((0.0..=1.0).contains(&score), "invalid probability");
            trace.update(&score.to_le_bytes());
        }
        if p >= 0.40 {
            row.primary40.push(i);
        }
        if s >= 0.40 {
            row.shifted40.push(i);
        }
        if s >= 0.60 {
            row.shifted60.push(i);
        }
        delayed[..HALF].copy_from_slice(&frame[HALF..]);
    }
    row.trace_sha256 = hex(trace.finish().as_ref());
    row
}

// FJ1 manifest order. Only the runtime and three OWW assets from SF-W1.
const BANKS: [(&str, usize, &str); 3] = [
    (
        "tune",
        348,
        "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
    ),
    (
        "holdout",
        280,
        "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
    ),
    (
        "guard",
        576,
        "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
    ),
];
const ASSETS: [(&str, &str); 4] = [
    (
        "lib/libonnxruntime.so",
        "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b",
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

// The ignored entry point always uses BA1. Tests bind their own small
// synthetic manifests and fake assets without replacing any checks.
struct Pins<'a> {
    banks: [(&'a str, usize, &'a str); 3],
    assets: [(&'a str, &'a str); 4],
    total: usize,
}

const BA1: Pins<'static> = Pins {
    banks: BANKS,
    assets: ASSETS,
    total: 1204,
};

fn checked(path: &Path, pin: &str, cap: u64) -> Vec<u8> {
    let stamp = |m: fs::Metadata| {
        assert!(m.is_file() && m.uid() == geteuid().as_raw() && m.nlink() == 1);
        assert!((1..=cap).contains(&m.len()));
        (m.dev(), m.ino(), m.len(), m.ctime(), m.ctime_nsec())
    };
    let before = stamp(path.symlink_metadata().unwrap());
    assert!(
        path.canonicalize().unwrap().as_os_str() == path.as_os_str(),
        "input path"
    );
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .unwrap();
    assert_eq!(stamp(file.metadata().unwrap()), before);
    let mut raw = Vec::with_capacity(before.2 as usize);
    Read::by_ref(&mut file)
        .take(before.2 + 1)
        .read_to_end(&mut raw)
        .unwrap();
    assert_eq!(stamp(file.metadata().unwrap()), before);
    assert_eq!(stamp(path.symlink_metadata().unwrap()), before);
    assert!(
        raw.len() as u64 == before.2 && hex(digest(&SHA256, &raw).as_ref()) == pin,
        "input drift"
    );
    raw
}

fn inventory(root: &Path, ort: &Path, pins: &Pins) -> Vec<(PathBuf, Case)> {
    let mut bank = Vec::with_capacity(pins.total);
    for (split, count, pin) in pins.banks {
        let dir = root.join(split);
        let manifest = dir.join("manifest.jsonl");
        let raw = checked(&manifest, pin, 2 << 20);
        let mut names = HashSet::from([manifest]);
        for line in std::str::from_utf8(&raw).unwrap().lines() {
            let case: Case = serde_json::from_str(line).unwrap();
            let Case { id, samples, .. } = &case;
            assert!(id.starts_with(&format!("{split}-")), "wrong split");
            assert!(
                id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
                "invalid id"
            );
            assert!(
                (FRAME..=400_000).contains(samples) && samples.is_multiple_of(FRAME),
                "invalid samples"
            );
            let path = dir.join(format!("{id}.wav"));
            assert!(names.insert(path.clone()), "duplicate id");
            // Every two-byte pattern is a valid S16. Check the actual bytes
            // left after the header, not just the declared duration. The
            // inference pass independently verifies and decodes the file.
            let wav = checked(&path, &case.sha256, 2 << 20);
            let pcm = ba1_wave(&wav, case.samples).into_inner();
            assert!(pcm.len() == 2 * case.samples, "WAV payload");
            bank.push((path, case));
        }
        assert_eq!(names.len(), count + 1);
        for entry in fs::read_dir(dir).unwrap() {
            assert!(names.remove(&entry.unwrap().path()));
        }
        assert!(names.is_empty());
    }
    assert_eq!(bank.len(), pins.total);
    let assets = root.join("assets");
    assert!(ort.as_os_str() == assets.join(pins.assets[0].0).as_os_str());
    for (name, pin) in pins.assets {
        checked(&assets.join(name), pin, 128 << 20);
    }
    bank
}

const BA1_PCM: hound::WavSpec = hound::WavSpec {
    channels: 1,
    sample_rate: 16_000,
    bits_per_sample: 16,
    sample_format: hound::SampleFormat::Int,
};

fn ba1_wave(raw: &[u8], samples: usize) -> hound::WavReader<&[u8]> {
    assert!(raw.len() == 44 + 2 * samples, "WAV size");
    // Hound checks the RIFF tag but does not enforce its declared size.
    assert!(
        raw[4..8] == ((raw.len() - 8) as u32).to_le_bytes(),
        "RIFF size"
    );
    let wav = hound::WavReader::new(raw).unwrap_or_else(|_| panic!("WAV header"));
    assert!(wav.spec() == BA1_PCM, "WAV format");
    // WavSpec does not include the container width used for the data count.
    assert!(raw[32..34] == 2u16.to_le_bytes(), "WAV alignment");
    assert!(wav.duration() as usize == samples, "WAV duration");
    wav
}

fn decode(raw: &[u8], samples: usize) -> Vec<f32> {
    ba1_wave(raw, samples)
        .into_samples::<i16>()
        .map(|v| f32::from(v.unwrap()) / 32768.)
        .collect()
}

fn destination(root: &Path, out: &Path) -> (u64, u64) {
    let stat = root.symlink_metadata().unwrap();
    assert!(stat.is_dir() && stat.uid() == geteuid().as_raw() && stat.mode() & 0o7777 == 0o700);
    assert!(root.is_absolute() && root.canonicalize().unwrap().as_os_str() == root.as_os_str());
    let missing = |p: &Path| {
        p.symlink_metadata()
            .is_err_and(|e| e.kind() == ErrorKind::NotFound)
    };
    assert!(root.ancestors().all(|dir| missing(&dir.join(".git"))));
    let name = out.file_name().unwrap().to_str().unwrap();
    assert!(name.starts_with("wk554-") && name.ends_with(".jsonl"));
    assert!(
        out.as_os_str() == root.join(name).as_os_str() && missing(out),
        "output path"
    );
    (stat.dev(), stat.ino())
}

fn acquire<W: WakeEngine>(
    root: &Path,
    out: &Path,
    ort: &Path,
    reverse: bool,
    pins: &Pins,
    load: impl FnOnce(&Path) -> [W; 2],
) {
    acquire_rows(
        root,
        out,
        ort,
        reverse,
        pins,
        load,
        |case, pcm, models, writer| {
            let row = measure(case, pcm, models);
            serde_json::to_writer(writer, &row).unwrap();
        },
    );
}

fn acquire_rows<W: WakeEngine>(
    root: &Path,
    out: &Path,
    ort: &Path,
    reverse: bool,
    pins: &Pins,
    load: impl FnOnce(&Path) -> [W; 2],
    write_row: impl Fn(&Case, &[f32], &mut [W; 2], &mut dyn Write),
) {
    let identity = destination(root, out);
    let mut bank = inventory(root, ort, pins);
    if reverse {
        bank.reverse();
    }
    let mut models = load(&root.join("assets").join(pins.assets[3].0));
    assert_eq!(destination(root, out), identity);
    let mut tmp = tempfile::NamedTempFile::new_in(root).unwrap();
    assert_eq!(tmp.as_file().metadata().unwrap().mode() & 0o7777, 0o600);
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        for (path, case) in &bank {
            let bytes = checked(path, &case.sha256, 2 << 20);
            let pcm = decode(&bytes, case.samples);
            write_row(case, &pcm, &mut models, &mut writer);
            writeln!(writer).unwrap();
        }
        writer.flush().unwrap();
    }
    tmp.as_file().sync_all().unwrap();
    // Verify the complete sealed collection again before publishing.
    inventory(root, ort, pins);
    assert_eq!(destination(root, out), identity);
    tmp.persist_noclobber(out).unwrap();
}

#[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#[test]
#[ignore = "WK554 requires sealed BA1 and CPU ONNX assets"]
fn synthetic_wake_half_frame() {
    use nexa_audiod::hw::onnx::{OpenWakeWord, init_cpu};
    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let reverse = std::env::var_os("NEXA_WK554_REVERSE").is_some_and(|v| {
        assert_eq!(v, "1");
        true
    });
    acquire(
        &path("NEXA_WK554_ROOT"),
        &path("NEXA_WK554_OUT"),
        &path("ORT_DYLIB_PATH"),
        reverse,
        &BA1,
        |file| {
            init_cpu().unwrap();
            std::array::from_fn(|_| OpenWakeWord::open(file).unwrap())
        },
    );
}

#[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#[test]
#[ignore = "WA575 requires sealed BA1 and CPU ONNX assets"]
fn synthetic_wake_tempo() {
    use nexa_audiod::hw::onnx::{OpenWakeWord, init_cpu};
    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let reverse = std::env::var_os("NEXA_WA575_REVERSE").is_some_and(|v| {
        assert_eq!(v, "1");
        true
    });
    let out = path("NEXA_WA575_OUT");
    assert!(
        out.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("wk554-wa575-")
    );
    acquire_rows(
        &path("NEXA_WA575_ROOT"),
        &out,
        &path("ORT_DYLIB_PATH"),
        reverse,
        &BA1,
        |file| {
            init_cpu().unwrap();
            std::array::from_fn(|_| OpenWakeWord::open(file).unwrap())
        },
        tempo::write_row,
    );
}

#[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#[test]
#[ignore = "WA587 requires sealed BA1 and CPU ONNX assets"]
fn synthetic_wake_emphasis() {
    use nexa_audiod::hw::onnx::{OpenWakeWord, init_cpu};
    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let reverse = std::env::var_os("NEXA_WA587_REVERSE").is_some_and(|v| {
        assert_eq!(v, "1");
        true
    });
    let out = path("NEXA_WA587_OUT");
    assert!(
        out.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("wk554-wa587-")
    );
    acquire_rows(
        &path("NEXA_WA587_ROOT"),
        &out,
        &path("ORT_DYLIB_PATH"),
        reverse,
        &BA1,
        |file| {
            init_cpu().unwrap();
            std::array::from_fn(|_| OpenWakeWord::open(file).unwrap())
        },
        emphasis::write_row,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_audiod::traits::AudioError;
    use std::os::unix::fs::PermissionsExt;
    use std::panic::{UnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Default)]
    struct Marker {
        change: Option<PathBuf>,
        fail: bool,
        frames: Vec<f32>,
        resets: usize,
        calls: Arc<AtomicUsize>,
    }

    impl WakeEngine for Marker {
        fn reset(&mut self) {
            self.frames.clear();
            self.resets += 1;
        }

        fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
            assert_eq!(frame.len(), FRAME);
            self.calls.fetch_add(1, Ordering::Relaxed);
            if let Some(path) = self.change.take() {
                fs::write(path, b"changed").unwrap();
            }
            if self.fail {
                return Err(AudioError::Unavailable);
            }
            self.frames.extend_from_slice(frame);
            Ok(frame[FRAME - 1])
        }
    }

    fn fixture(samples: usize) -> Case {
        Case {
            id: "synthetic".into(),
            sha256: "test".into(),
            samples,
        }
    }

    #[test]
    fn causal_halves_reset_without_lookahead_or_flush() {
        let mut models = <[Marker; 2]>::default();
        let n = 4 * FRAME;
        let ramp: Vec<_> = (1..=n).map(|i| i as f32 / 32768.).collect();
        let expected = [vec![0.; HALF], ramp[..n - HALF].to_vec()].concat();
        measure(&fixture(n), &ramp, &mut models);
        assert_eq!(models[0].frames, ramp);
        assert_eq!(models[1].frames, expected);
        let row = fixture(FRAME);
        let quiet = measure(&row, &[0.; FRAME], &mut models);
        assert_eq!(models.each_ref().map(|m| m.resets), [2, 2]);
        for m in models {
            assert_eq!(m.frames, vec![0.; FRAME]);
        }
        assert!(
            quiet.primary40.is_empty() && quiet.shifted40.is_empty() && quiet.shifted60.is_empty()
        );
    }

    #[test]
    fn inclusive_thresholds_and_digest_of_all_score_bits() {
        let a = [0.4f32.next_down(), 0.4, 1., 0., -0.];
        let b = [0.4f32, 0.4f32.next_down(), 0.6f32.next_down(), 0.6, 1.];
        let mut pcm = vec![0.; a.len() * FRAME];
        let mut bytes = vec![];
        for (frame, (p, s)) in pcm
            .as_chunks_mut::<FRAME>()
            .0
            .iter_mut()
            .zip(a.into_iter().zip(b))
        {
            frame[FRAME - 1] = p;
            frame[HALF - 1] = s;
            bytes.extend_from_slice(&p.to_le_bytes());
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let case = fixture(pcm.len());
        let row = measure(&case, &pcm, &mut <[Marker; 2]>::default());
        let expected = serde_json::json!({
            "id":case.id, "sha256":case.sha256, "samples":pcm.len(),
            "primary40":[1, 2], "shifted40":[0, 2, 3, 4], "shifted60":[3, 4],
            "trace_sha256":hex(digest(&SHA256, &bytes).as_ref())
        });
        assert_eq!(serde_json::to_value(row).unwrap(), expected);
    }

    #[test]
    fn rejects_partial_frames_and_bad_probabilities_on_either_clock() {
        let reject = |pcm: &[f32]| {
            let case = fixture(pcm.len());
            let run = || measure(&case, pcm, &mut <[Marker; 2]>::default());
            assert!(catch_unwind(run).is_err());
        };
        let wrong = fixture(FRAME * 2);
        assert!(
            catch_unwind(|| measure(&wrong, &[0.; FRAME], &mut <[Marker; 2]>::default())).is_err()
        );
        for n in [0, FRAME - 1, FRAME + 1] {
            reject(&vec![0.; n]);
        }
        for at in [HALF - 1, FRAME - 1] {
            for score in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1f32.next_up(),
                0f32.next_down(),
                -0.01,
            ] {
                let mut pcm = [0.; FRAME];
                pcm[at] = score;
                let case = fixture(FRAME);
                assert_eq!(
                    rejection(|| measure(&case, &pcm, &mut <[Marker; 2]>::default())),
                    "invalid probability"
                );
            }
        }
    }

    fn wave(samples: impl IntoIterator<Item = i16>) -> Vec<u8> {
        let mut raw = std::io::Cursor::new(Vec::new());
        let mut wav = hound::WavWriter::new(&mut raw, BA1_PCM).unwrap();
        for sample in samples {
            wav.write_sample(sample).unwrap();
        }
        wav.finalize().unwrap();
        raw.into_inner()
    }

    #[test]
    fn decodes_ba1_s16_extremes_and_checks_input_identity() {
        let data = wave([i16::MIN, -1, 0, i16::MAX].into_iter().cycle().take(FRAME));
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().canonicalize().unwrap().join("example.wav");
        fs::write(&path, &data).unwrap();
        let expected = pin(&data);
        let wave = || checked(&path, &expected, 2 << 20);
        let pcm = decode(&wave(), FRAME);
        assert_eq!(&pcm[..4], &[-1., -1. / 32768., 0., 32767. / 32768.]);
        assert_eq!(pcm.len(), FRAME);
        let alias = path.with_extension("link");
        std::os::unix::fs::symlink(&path, &alias).unwrap();
        assert!(catch_unwind(|| checked(&alias, &expected, 2 << 20)).is_err());
        fs::remove_file(&alias).unwrap();
        fs::hard_link(&path, &alias).unwrap();
        assert!(catch_unwind(wave).is_err());
        fs::remove_file(&alias).unwrap();
        assert!(catch_unwind(|| checked(&path, &expected, data.len() as u64 - 1)).is_err());
        fs::write(&path, []).unwrap();
        assert!(catch_unwind(|| checked(&path, &pin(&[]), 2 << 20)).is_err());
        fs::write(&path, vec![0; data.len()]).unwrap();
        assert!(catch_unwind(wave).is_err());
    }

    fn rejection<T>(run: impl FnOnce() -> T + UnwindSafe) -> String {
        let Err(cause) = catch_unwind(run) else {
            panic!("invalid input accepted")
        };
        if let Some(s) = cause.downcast_ref::<&str>() {
            s.to_string()
        } else {
            *cause.downcast::<String>().unwrap()
        }
    }

    #[test]
    fn largest_complete_wave_preserves_every_s16_bit_pattern() {
        let n = 400_000 / FRAME * FRAME;
        let raw = wave((i16::MIN..=i16::MAX).cycle().take(n));
        let mut b = Mini::new();
        b.reseal_last(&raw, n);
        let bank = inventory(&b.root, &b.ort(), &b.pins());
        assert_eq!(bank.last().unwrap().1.samples, n);
        let pcm = decode(&raw, n);
        assert_eq!(pcm.len(), n);
        for (value, expected) in pcm.iter().zip((i16::MIN..=i16::MAX).cycle()) {
            assert_eq!(value.to_bits(), (f32::from(expected) / 32768.).to_bits());
        }
    }

    #[test]
    fn refuses_other_wave_formats_without_resampling() {
        for (tag, channels, hz, bits) in [
            (1u16, 2u16, 16_000u32, 16u16),
            (1, 1, 8_000, 16),
            (1, 1, 16_000, 8),
            (3, 1, 16_000, 32),
        ] {
            // Keep the same number of bytes and a coherent format header.
            let mut raw = wave([0; FRAME]);
            let align = channels * (bits / 8);
            raw[20..22].copy_from_slice(&tag.to_le_bytes());
            raw[22..24].copy_from_slice(&channels.to_le_bytes());
            raw[24..28].copy_from_slice(&hz.to_le_bytes());
            raw[28..32].copy_from_slice(&(hz * u32::from(align)).to_le_bytes());
            raw[32..34].copy_from_slice(&align.to_le_bytes());
            raw[34..36].copy_from_slice(&bits.to_le_bytes());
            let wav = hound::WavReader::new(raw.as_slice()).unwrap();
            assert_eq!(wav.duration() as usize * usize::from(align), 2 * FRAME);
            assert_ne!(wav.spec(), BA1_PCM);
            let mut b = Mini::new();
            b.reseal_last(&raw, FRAME);
            assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "WAV format");
            assert_eq!(rejection(|| decode(&raw, FRAME)), "WAV format");
        }
    }

    #[test]
    fn resealed_wrong_file_length_is_rejected_in_both_directions() {
        for n in [FRAME - 1, FRAME + 1] {
            let raw = wave(vec![0; n]);
            assert_eq!(decode(&raw, n).len(), n);
            let mut b = Mini::new();
            b.reseal_last(&raw, FRAME);
            assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "WAV size");
            assert_eq!(rejection(|| decode(&raw, FRAME)), "WAV size");
        }
    }

    #[test]
    fn resealed_riff_size_must_match_the_file() {
        let mut raw = wave([0; FRAME]);
        raw[4] ^= 2; // hound accepts the incorrect outer length.
        assert_eq!(
            hound::WavReader::new(raw.as_slice()).unwrap().duration() as usize,
            FRAME
        );
        let mut b = Mini::new();
        b.reseal_last(&raw, FRAME);
        assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "RIFF size");
        assert_eq!(rejection(|| decode(&raw, FRAME)), "RIFF size");
    }

    #[test]
    fn resealed_data_must_match_the_manifest_before_load() {
        let mut raw = wave([0; FRAME]);
        raw[40] ^= 2;
        let mut b = Mini::new();
        b.reseal_last(&raw, FRAME);
        assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "WAV duration");
    }

    #[test]
    fn resealed_invalid_tag_and_padded_pcm_cannot_pass_as_ba1() {
        let mut b = Mini::new();
        for (at, byte, cause) in [
            (0, b'X', "WAV header"),
            (22, 2, "WAV header"),
            (24, 0, "WAV header"),
            (34, 8, "WAV format"),
        ] {
            let mut raw = wave([0; FRAME]);
            raw[at] = byte;
            b.reseal_last(&raw, FRAME);
            assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), cause);
            assert_eq!(rejection(|| decode(&raw, FRAME)), cause);
        }

        // 16 significant bits stored in a four-byte container. Hound sees
        // the expected spec and duration, but the declared PCM cannot fit.
        let mut raw = wave([0; FRAME]);
        raw[28..32].copy_from_slice(&64_000u32.to_le_bytes());
        raw[32..34].copy_from_slice(&4u16.to_le_bytes());
        raw[40..44].copy_from_slice(&(FRAME as u32 * 4).to_le_bytes());
        let wav = hound::WavReader::new(raw.as_slice()).unwrap();
        assert_eq!(wav.spec(), BA1_PCM);
        assert_eq!(wav.duration() as usize, FRAME);
        b.reseal_last(&raw, FRAME);
        assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "WAV alignment");
    }

    #[test]
    fn resealed_short_payload_despite_valid_spec_and_duration() {
        let mut raw = wave([0; FRAME]);
        // Insert an empty chunk in place of the last four samples.
        raw.copy_within(36..44, 44);
        raw[36..44].copy_from_slice(b"JUNK\0\0\0\0");
        let wav = hound::WavReader::new(raw.as_slice()).unwrap();
        assert_eq!(wav.spec(), BA1_PCM);
        assert_eq!(wav.duration() as usize, FRAME);
        assert!(wav.into_samples::<i16>().any(|sample| sample.is_err()));
        let mut b = Mini::new();
        b.reseal_last(&raw, FRAME);
        assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "WAV payload");
    }

    fn pin(data: &[u8]) -> String {
        hex(digest(&SHA256, data).as_ref())
    }

    struct Mini {
        _temp: tempfile::TempDir,
        root: PathBuf,
        manifests: [String; 3],
        assets: [String; 4],
        rows: Vec<serde_json::Value>,
    }

    impl Mini {
        fn new() -> Self {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path().canonicalize().unwrap();
            fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
            fs::write(root.join("unrelated"), b"keep").unwrap();
            let assets = ASSETS.map(|(name, _)| {
                let path = root.join("assets").join(name);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, name).unwrap();
                pin(name.as_bytes())
            });
            let mut rows = vec![];
            let manifests = BANKS.map(|(split, _, _)| {
                let dir = root.join(split);
                fs::create_dir(&dir).unwrap();
                let mut manifest = vec![];
                for j in 0..2 {
                    let id = format!("{split}-0-000-{j}");
                    let n = rows.len() as i16 + 1;
                    // Independently known score sequences for the last-sample double.
                    let mut pcm = [0i16; FRAME * 2];
                    pcm[FRAME - 1] = 4096 * n;
                    pcm[HALF - 1] = 24576;
                    pcm[FRAME + HALF - 1] = 16384;
                    let wav = wave(pcm);
                    fs::write(dir.join(format!("{id}.wav")), &wav).unwrap();
                    let sha = pin(&wav);
                    let case = serde_json::json!({"id":id, "sha256":sha, "samples":pcm.len()});
                    writeln!(manifest, "{case}").unwrap();
                    let scores = [n as f32 / 8., 0.75, 0., 0.5].map(f32::to_le_bytes);
                    rows.push(serde_json::json!({
                        "id":id, "sha256":sha, "samples":pcm.len(),
                        "primary40": if n>=4 { vec![0] } else { vec![] },
                        "shifted40":[0,1], "shifted60":[0],
                        "trace_sha256":pin(scores.as_flattened())
                    }));
                }
                fs::write(dir.join("manifest.jsonl"), &manifest).unwrap();
                pin(&manifest)
            });
            Self {
                _temp: temp,
                root,
                manifests,
                assets,
                rows,
            }
        }

        fn pins(&self) -> Pins<'_> {
            Pins {
                banks: std::array::from_fn(|i| (BANKS[i].0, 2, self.manifests[i].as_str())),
                assets: std::array::from_fn(|i| (ASSETS[i].0, self.assets[i].as_str())),
                total: 6,
            }
        }

        fn ort(&self) -> PathBuf {
            self.root.join("assets").join(ASSETS[0].0)
        }

        fn reseal_last(&mut self, raw: &[u8], samples: usize) {
            let id = "guard-0-000-1";
            let dir = self.root.join("guard");
            let path = dir.join("manifest.jsonl");
            let manifest = fs::read_to_string(&path).unwrap();
            let first = manifest.lines().next().unwrap();
            fs::write(dir.join(format!("{id}.wav")), raw).unwrap();
            let second = serde_json::json!({"id":id,"samples":samples,"sha256":pin(raw)});
            let edited = format!("{first}\n{second}\n");
            fs::write(path, &edited).unwrap();
            self.manifests[2] = pin(edited.as_bytes());
        }

        fn rejected_before_load(&self, pins: &Pins, ort: &Path) -> String {
            let out = self.root.join("wk554-test.jsonl");
            let opened = AtomicBool::new(false);
            let load = |_: &Path| {
                opened.store(true, Ordering::Relaxed);
                <[Marker; 2]>::default()
            };
            let cause = rejection(|| acquire(&self.root, &out, ort, false, pins, load));
            assert!(!opened.into_inner(), "model loader reached");
            assert!(!out.exists());
            cause
        }
    }

    #[test]
    fn synthetic_tempo_transport_preserves_order_anchors_and_the_sealed_waves() {
        let bank = Mini::new();
        let mut first = String::new();
        for reverse in [false, true] {
            let file = bank.root.join(format!("wk554-wa575-{reverse}.jsonl"));
            acquire_rows(
                &bank.root,
                &file,
                &bank.ort(),
                reverse,
                &bank.pins(),
                |_| <[Marker; 2]>::default(),
                tempo::write_row,
            );
            let raw = fs::read_to_string(&file).unwrap();
            assert!(raw.ends_with('\n'));
            assert_eq!(file.metadata().unwrap().mode() & 0o7777, 0o600);
            if reverse {
                assert!(raw.lines().rev().eq(first.lines()));
            } else {
                first.clone_from(&raw);
            }
        }
        assert_eq!(first.lines().count(), bank.rows.len());
        let mut hashes = HashSet::new();
        for (line, source) in first.lines().zip(&bank.rows) {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            for k in ["id", "sha256", "samples"] {
                assert_eq!(row[k], source[k]);
            }
            assert_eq!(row["outputs"], 2);
            assert_eq!(row["discarded"], 320);
            let pin = row["pcm_sha256"].as_str().unwrap();
            assert!(pin.len() == 64 && hashes.insert(pin.to_owned()));
        }
    }

    // Apply the same affine readout to both lanes. Mini's unscaled last
    // samples give identical crossing sets despite having distinct scores.
    struct ContrastMarker;

    impl WakeEngine for ContrastMarker {
        fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
            assert_eq!(frame.len(), FRAME);
            Ok(0.25 + 0.625 * frame[FRAME - 1])
        }
    }

    // Mini has three isolated impulses. In units of 4096² the raw energies
    // are 36+n² and 16. After 2*x-prev they are 180+4*n² and 80+n²,
    // including the previous frame's last sample in the second frame.
    fn expected_emphasis(source: &serde_json::Value, n: i16) -> serde_json::Value {
        let x = f64::from(n);
        let a = ((36. + x * x) / (180. + 4. * x * x)).sqrt();
        let b = (16. / (80. + x * x)).sqrt();
        let mut blocks = [[0_i16; FRAME]; 4];
        blocks[0][HALF - 1] = 24576;
        blocks[0][FRAME - 1] = 4096 * n;
        blocks[1][HALF - 1] = (49152. * a).round_ties_even() as i16;
        blocks[1][HALF] = (-24576. * a).round_ties_even() as i16;
        blocks[1][FRAME - 1] = (8192. * x * a).round_ties_even() as i16;
        blocks[2][HALF - 1] = 16384;
        blocks[3][0] = (-4096. * x * b).round_ties_even() as i16;
        blocks[3][HALF - 1] = (32768. * b).round_ties_even() as i16;
        blocks[3][HALF] = (-16384. * b).round_ties_even() as i16;
        let pcm: Vec<_> = blocks
            .as_flattened()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let scores = [
            0.25 + 5. * f32::from(n) / 64.,
            0.25 + 5. * f32::from(blocks[1][FRAME - 1]) / 262144.,
            0.25,
            0.25,
        ]
        .map(f32::to_le_bytes);
        // n=2 straddles .40 (0.406 vs 0.391), n=4 straddles .55
        // (0.563 vs 0.539). Only frame zero can cross in any case.
        let from = |first| if n >= first { vec![0] } else { vec![] };
        serde_json::json!({
            "id":source["id"], "sha256":source["sha256"], "samples":source["samples"],
            "silent":[], "bypass":[], "primary40":from(2), "primary55":from(4),
            "emphasized40":from(3), "emphasized55":from(5),
            "pcm_sha256":pin(&pcm), "trace_sha256":pin(scores.as_flattened())
        })
    }

    #[test]
    fn synthetic_emphasis_brackets_both_orders_and_rejects_a_failed_last_wave() {
        let bank = Mini::new();
        let mut forward = String::new();
        for reverse in [false, true] {
            let file = bank.root.join(format!("wk554-wa587-{reverse}.jsonl"));
            acquire_rows(
                &bank.root,
                &file,
                &bank.ort(),
                reverse,
                &bank.pins(),
                |_| [ContrastMarker, ContrastMarker],
                emphasis::write_row,
            );
            let body = fs::read_to_string(&file).unwrap();
            assert!(body.ends_with('\n') && !body.contains('\r'));
            assert_eq!(file.metadata().unwrap().mode() & 0o7777, 0o600);
            if reverse {
                assert!(
                    body.split_inclusive('\n')
                        .rev()
                        .eq(forward.split_inclusive('\n'))
                );
            } else {
                forward = body;
            }
        }
        assert_eq!(forward.lines().count(), bank.rows.len());
        for ((line, source), n) in forward.lines().zip(&bank.rows).zip(1_i16..) {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(row, expected_emphasis(source, n));
        }
        let file = bank.root.join("wk554-wa587-reject.jsonl");
        let calls = AtomicUsize::default();
        let error = rejection(|| {
            acquire_rows(
                &bank.root,
                &file,
                &bank.ort(),
                false,
                &bank.pins(),
                |_| <[Marker; 2]>::default(),
                |case, pcm, models, out| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    models[1].fail = case.id == "guard-0-000-1";
                    emphasis::write_row(case, pcm, models, out);
                },
            )
        });
        assert!(error.contains("Unavailable"));
        assert_eq!(calls.load(Ordering::Relaxed), bank.rows.len());
        assert!(!file.exists());
    }

    #[test]
    fn acquires_every_wave_in_both_orders_and_never_replaces_output() {
        let bank = Mini::new();
        let mut forward = String::new();
        for reverse in [false, true] {
            let out = bank.root.join(format!("wk554-{reverse}.jsonl"));
            let loads = AtomicUsize::new(0);
            let run = || {
                acquire(
                    &bank.root,
                    &out,
                    &bank.ort(),
                    reverse,
                    &bank.pins(),
                    |path| {
                        loads.fetch_add(1, Ordering::Relaxed);
                        assert_eq!(path, bank.root.join("assets/models/wakeword/nexa.onnx"));
                        <[Marker; 2]>::default()
                    },
                )
            };
            run();
            let raw = fs::read_to_string(&out).unwrap();
            assert!(raw.ends_with('\n') && !raw.contains('\r'));
            assert_eq!(out.metadata().unwrap().mode() & 0o7777, 0o600);
            let mut rows: Vec<serde_json::Value> = raw
                .lines()
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            if reverse {
                assert!(raw.lines().rev().eq(forward.lines()));
                rows.reverse();
            } else {
                forward.clone_from(&raw);
            }
            assert_eq!(rows, bank.rows);
            assert_eq!(rejection(|| destination(&bank.root, &out)), "output path");
            assert_eq!(rejection(run), "output path");
            assert_eq!(loads.into_inner(), 1);
            assert_eq!(fs::read_to_string(out).unwrap(), raw);
        }
        assert_eq!(fs::read(bank.root.join("unrelated")).unwrap(), b"keep");
    }

    #[test]
    fn emphasis_rechecks_destination_after_loading_before_either_engine_runs() {
        let bank = Mini::new();
        for reverse in [false, true] {
            let file = bank.root.join(format!("wk554-wa587-{reverse}.jsonl"));
            let models = <[Marker; 2]>::default();
            let calls = models.each_ref().map(|model| model.calls.clone());
            let error = rejection(|| {
                acquire_rows(
                    &bank.root,
                    &file,
                    &bank.ort(),
                    reverse,
                    &bank.pins(),
                    |_| {
                        fs::write(&file, b"claimed").unwrap();
                        models
                    },
                    emphasis::write_row,
                )
            });
            assert_eq!(error, "output path");
            assert_eq!(calls.map(|n| n.load(Ordering::Relaxed)), [0, 0]);
            assert_eq!(fs::read(&file).unwrap(), b"claimed");
        }
    }

    #[test]
    fn output_requires_a_private_external_directory_and_a_fresh_name() {
        let b = Mini::new();
        let out = b.root.join("wk554-new.jsonl");
        destination(&b.root, &out);
        let rejects = |p: &Path| assert!(catch_unwind(|| destination(&b.root, p)).is_err());
        for name in [
            "else.jsonl",
            "wk554-new.txt",
            "tune/wk554-new.jsonl",
            "../wk554-new.jsonl",
        ] {
            rejects(&b.root.join(name));
        }
        for mode in [0o755, 0o750, 0o701, 0o1700, 0o2700] {
            fs::set_permissions(&b.root, fs::Permissions::from_mode(mode)).unwrap();
            rejects(&out);
        }
        fs::set_permissions(&b.root, fs::Permissions::from_mode(0o700)).unwrap();
        std::os::unix::fs::symlink(b.root.join("absent"), &out).unwrap();
        rejects(&out);
        fs::remove_file(&out).unwrap();
        let sub = b.root.join("nested");
        fs::create_dir(&sub).unwrap();
        fs::set_permissions(&sub, fs::Permissions::from_mode(0o700)).unwrap();
        let nested = sub.join("wk554-new.jsonl");
        destination(&sub, &nested);
        fs::write(b.root.join(".git"), "synthetic").unwrap();
        rejects(&out);
        assert!(catch_unwind(|| destination(&sub, &nested)).is_err());
        fs::remove_file(b.root.join(".git")).unwrap();
        fs::create_dir(b.root.join(".git")).unwrap();
        rejects(&out);
        assert!(catch_unwind(|| destination(&sub, &nested)).is_err());
    }

    #[test]
    fn wrong_bank_never_opens_models_or_creates_an_output() {
        let b = Mini::new();
        b.rejected_before_load(&BA1, &b.ort());
        b.rejected_before_load(&b.pins(), &b.root.join("wrong.so"));
        for path in [
            "guard/guard-0-000-1.wav",
            "assets/models/wakeword/nexa.onnx",
        ] {
            let missing = Mini::new();
            fs::remove_file(missing.root.join(path)).unwrap();
            missing.rejected_before_load(&missing.pins(), &missing.ort());
        }
        fs::write(b.root.join("tune/extra"), b"extra").unwrap();
        b.rejected_before_load(&b.pins(), &b.ort());
    }

    #[test]
    fn symlinked_parents_cannot_substitute_a_split_or_assets() {
        for name in ["tune", "assets", "assets/models"] {
            let b = Mini::new();
            let path = b.root.join(name);
            let moved = b.root.join("moved");
            fs::rename(&path, &moved).unwrap();
            std::os::unix::fs::symlink(moved, path).unwrap();
            assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "input path");
        }
    }

    #[test]
    fn resealing_does_not_excuse_invalid_ids_or_lengths() {
        for (id, cause) in [
            ("holdout-0-000-1", "wrong split"),
            ("tune-0-000_1", "invalid id"),
            ("tune-0-000-0", "duplicate id"),
            ("tune-0/../tune-0-000-1", "invalid id"),
        ] {
            let mut b = Mini::new();
            let dir = b.root.join("tune");
            let path = dir.join("manifest.jsonl");
            let raw = fs::read_to_string(&path).unwrap();
            let first = raw.lines().next().unwrap();
            let old = dir.join("tune-0-000-1.wav");
            let edited = if cause == "duplicate id" {
                // The second row repeats the exact digest, too.
                fs::remove_file(old).unwrap();
                format!("{first}\n{first}\n")
            } else {
                if !id.contains('/') {
                    fs::rename(old, dir.join(format!("{id}.wav"))).unwrap();
                }
                raw.replace("tune-0-000-1", id)
            };
            fs::write(path, &edited).unwrap();
            b.manifests[0] = pin(edited.as_bytes());
            assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), cause);
        }
        for n in [0, FRAME + 1, 313 * FRAME] {
            let mut b = Mini::new();
            b.reseal_last(&wave(vec![0; n]), n);
            assert_eq!(
                b.rejected_before_load(&b.pins(), &b.ort()),
                "invalid samples"
            );
        }
    }

    #[test]
    fn damaged_last_wave_is_rejected_before_opening_models() {
        let b = Mini::new();
        let last = b.root.join("guard/guard-0-000-1.wav");
        let mut bytes = fs::read(&last).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(last, bytes).unwrap();
        assert_eq!(b.rejected_before_load(&b.pins(), &b.ort()), "input drift");
    }

    #[test]
    fn drift_or_inference_failure_never_publishes_a_partial_run() {
        let entries = |root: &Path| {
            fs::read_dir(root)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect::<HashSet<_>>()
        };
        for (path, fail, calls) in [
            // Changing the next WAV must abort before its first frame.
            (Some("tune/tune-0-000-1.wav"), None, [2, 2]),
            // Already-read inputs are checked again after all six waves.
            (Some("tune/tune-0-000-0.wav"), None, [12, 12]),
            (
                Some("assets/models/wakeword/embedding_model.onnx"),
                None,
                [12, 12],
            ),
            (Some("tune/manifest.jsonl"), None, [12, 12]),
            (Some("wk554-test.jsonl"), None, [12, 12]),
            (None, Some(0), [1, 0]),
            (None, Some(1), [1, 1]),
        ] {
            let b = Mini::new();
            let out = b.root.join("wk554-test.jsonl");
            let mut expected = entries(&b.root);
            let mut models = <[Marker; 2]>::default();
            models[0].change = path.map(|p| b.root.join(p));
            if let Some(index) = fail {
                models[index].fail = true;
            }
            let seen = models.each_ref().map(|m| m.calls.clone());
            let error =
                rejection(|| acquire(&b.root, &out, &b.ort(), false, &b.pins(), |_| models));
            assert_eq!(seen.map(|v| v.load(Ordering::Relaxed)), calls);
            if let Some(name) = path {
                assert_eq!(fs::read(b.root.join(name)).unwrap(), b"changed");
                if b.root.join(name) == out {
                    assert_eq!(error, "output path");
                    expected.insert(out);
                } else {
                    assert_eq!(error, "input drift");
                }
            } else {
                assert!(error.contains("Unavailable"));
            }
            // A failed acquisition leaves no output or temporary sibling,
            // even when a concurrent creator has claimed the output path.
            assert_eq!(entries(&b.root), expected);
        }
    }
}
