//! RW26 codec and RW27 test-only archive path for one authenticated audio part.
//! The two slices belong in the same seal. Existing unframed audio must never
//! be identified by sniffing the first bytes of a sample.

use super::{Cipher, MAX_PCM_BYTES, PCM_TRAILER as TRAILER, Part, Sealed};
use zeroize::{Zeroize, Zeroizing};

type Clear = Zeroizing<Vec<u8>>;
const TAG: usize = 16;
const F32_V1: u8 = 1;
const S16_V1: u8 = 2;

enum Bytes<'a> {
    Borrowed(&'a [u8]),
    Converted(Clear),
}

impl AsRef<[u8]> for Bytes<'_> {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Converted(bytes) => bytes,
        }
    }
}

struct Record<'a> {
    trailer: Zeroizing<[u8; TRAILER]>,
    body: Bytes<'a>,
}

fn sized(len: usize) -> Option<Clear> {
    let mut bytes = Zeroizing::new(Vec::new());
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    Some(bytes)
}

fn valid(len: usize) -> bool {
    (4..=MAX_PCM_BYTES).contains(&len) && len.is_multiple_of(4)
}

fn code(bytes: [u8; 4]) -> i16 {
    (f32::from_le_bytes(bytes) * 32_768.0) as i16
}

fn expand(code: i16) -> [u8; 4] {
    (f32::from(code) / 32_768.0).to_le_bytes()
}

// Borrow the exact bytes checked at admission. The archive checks the
// body charge against its budget before staging the contiguous record.
pub(super) struct Plan<'a> {
    pcm: &'a [u8],
    trailer: Zeroizing<[u8; TRAILER]>,
}

impl<'a> Plan<'a> {
    pub(super) fn new(pcm: &'a [u8]) -> Option<Self> {
        if !valid(pcm.len()) {
            return None;
        }
        let mut trailer = Zeroizing::new([0; TRAILER]);
        trailer[1..].copy_from_slice(&u32::try_from(pcm.len()).ok()?.to_le_bytes());
        // Keep original bits for saturation, fractions, negative zero and NaNs.
        trailer[0] = if pcm.as_chunks::<4>().0.iter().all(|&b| expand(code(b)) == b) {
            S16_V1
        } else {
            F32_V1
        };
        Some(Self { pcm, trailer })
    }

    pub(super) fn charge(&self) -> usize {
        if self.trailer[0] == S16_V1 {
            self.pcm.len() / 2
        } else {
            self.pcm.len()
        }
    }

    fn write_codes(&self, body: &mut [u8]) {
        for (word, &sample) in body
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(self.pcm.as_chunks::<4>().0)
        {
            *word = code(sample).to_le_bytes();
        }
    }

    pub(super) fn seal(self, cipher: &mut Cipher, id: u64, room: usize) -> Option<Sealed> {
        // Cipher::seal takes one slice. Write codes directly into the only
        // clear staging buffer and wipe it even if sealing fails.
        let len = self.charge();
        let mut wire = sized(len + TRAILER)?;
        let (body, trailer) = wire.split_at_mut(len);
        if self.trailer[0] == S16_V1 {
            self.write_codes(body);
        } else {
            body.copy_from_slice(self.pcm);
        }
        trailer.copy_from_slice(&*self.trailer);
        let sealed = cipher.seal(id, room, Part::Audio, &wire)?;
        (sealed.reserved_bytes() <= wire.len() + TAG).then_some(sealed)
    }
}

// Keep the original RW26 two-slice experiment for comparison.
fn pack(pcm: &[u8]) -> Option<Record<'_>> {
    let plan = Plan::new(pcm)?;
    let body = if plan.trailer[0] == S16_V1 {
        let mut codes = sized(plan.charge())?;
        plan.write_codes(&mut codes);
        Bytes::Converted(codes)
    } else {
        Bytes::Borrowed(pcm)
    };
    Some(Record {
        trailer: plan.trailer,
        body,
    })
}

// Validate the complete authenticated frame before allocating decoded storage.
// F32 stays borrowed from the caller's zeroizing buffer until consumed.
fn unpack(frame: &[u8]) -> Option<Bytes<'_>> {
    let (body, trailer) = frame.split_last_chunk::<TRAILER>()?;
    let len = usize::try_from(u32::from_le_bytes(trailer[1..].try_into().ok()?)).ok()?;
    if !valid(len) {
        return None;
    }
    match trailer[0] {
        F32_V1 if body.len() == len => Some(Bytes::Borrowed(body)),
        S16_V1 if body.len() == len / 2 => {
            let mut out = sized(len)?;
            for (sample, &word) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(body.as_chunks::<2>().0)
            {
                *sample = expand(i16::from_le_bytes(word));
            }
            Some(Bytes::Converted(out))
        }
        _ => None,
    }
}

// A suffix lets callers transfer F32 to an owned request without shifting it.
pub(super) fn into_pcm(mut frame: Clear) -> Option<Clear> {
    match unpack(&frame)? {
        Bytes::Converted(out) => Some(out),
        Bytes::Borrowed(raw) => {
            let len = raw.len();
            frame[len..].zeroize();
            frame.truncate(len);
            Some(frame)
        }
    }
}

#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::{LIMIT_MIB, MAX_ROWS, MAX_TEXT, ROW_OVERHEAD, expand_s16, signal_trials};
    use super::*;
    use serde_json::{Value, json};
    use std::{hint::black_box, time::Instant};

    const SECOND: usize = 16_000;

    fn synthetic(n: usize) -> Clear {
        let mut pcm = sized(n * 4).unwrap();
        for (sample, code) in pcm
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip((i16::MIN..=i16::MAX).cycle())
        {
            *sample = (f32::from(code) / 32768.0).to_le_bytes();
        }
        pcm
    }

    // Test adapter for the current single-slice seal API. A scatter write into
    // the seal's existing allocation could consume both parts directly.
    fn frame(record: &Record<'_>) -> Clear {
        let body = record.body.as_ref();
        let mut wire = sized(body.len() + TRAILER).unwrap();
        wire[..body.len()].copy_from_slice(body);
        wire[body.len()..].copy_from_slice(&*record.trailer);
        wire
    }

    fn check(pcm: &[u8], format: u8) -> Clear {
        let record = pack(pcm).unwrap();
        assert_eq!(record.trailer[0], format);
        assert!(record.trailer[1..] == (pcm.len() as u32).to_le_bytes());
        assert_eq!(matches!(record.body, Bytes::Borrowed(_)), format == F32_V1);
        match &record.body {
            Bytes::Borrowed(raw) => assert!(std::ptr::eq(*raw, pcm)),
            Bytes::Converted(body) => assert_eq!(
                (body.len(), body.capacity()),
                (pcm.len() / 2, pcm.len() / 2)
            ),
        }
        let wire = frame(&record);
        assert_eq!(wire.capacity(), wire.len());
        let decoded = unpack(&wire).unwrap();
        assert!(decoded.as_ref() == pcm);
        assert_eq!(matches!(decoded, Bytes::Borrowed(_)), format == F32_V1);
        match decoded {
            Bytes::Borrowed(raw) => assert!(std::ptr::eq(raw, &wire[..wire.len() - TRAILER])),
            Bytes::Converted(out) => assert_eq!(out.capacity(), pcm.len()),
        }
        wire
    }

    #[test]
    fn every_signed_code_is_little_endian_and_round_trips_bit_for_bit() {
        let wire = check(&synthetic(65_536), S16_V1);
        let words = &wire[..wire.len() - TRAILER];
        assert_eq!(words.len(), 2 * 65_536);
        for (word, code) in words.as_chunks::<2>().0.iter().zip(i16::MIN..=i16::MAX) {
            assert!(*word == code.to_le_bytes());
        }
    }

    #[test]
    fn a_single_exception_keeps_the_whole_original_borrowed() {
        for sample in [
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xff80_0001),
            f32::from_bits(1),
            1.0,
            -1.000_000_1,
            0.5 / 32768.0,
            -0.5 / 32768.0,
            f32::from_bits(0.5_f32.to_bits() + 1),
        ] {
            for i in [0, 8, 16] {
                let mut pcm = synthetic(17);
                pcm[i * 4..][..4].copy_from_slice(&sample.to_le_bytes());
                check(&pcm, F32_V1);
            }
        }
        let mut mixed = synthetic(12 * SECOND);
        mixed[..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
        mixed[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        check(&mixed, F32_V1);
    }

    #[test]
    fn invalid_sizes_and_malformed_frames_fail_closed_before_expansion() {
        for len in [0, 1, 2, 3, 5, 6, 7, MAX_PCM_BYTES + 4] {
            assert!(pack(&sized(len).unwrap()).is_none());
        }
        for format in [F32_V1, S16_V1] {
            // Matching the advertised size alone cannot make an invalid size legal.
            for len in [0, 2, 6, MAX_PCM_BYTES + 4] {
                let stored = if format == F32_V1 { len } else { len / 2 };
                let mut bad = sized(TRAILER + stored).unwrap();
                bad[stored] = format;
                bad[stored + 1..].copy_from_slice(&(len as u32).to_le_bytes());
                assert!(unpack(&bad).is_none());
            }
            let mut pcm = synthetic(19);
            if format == F32_V1 {
                pcm[..4].copy_from_slice(&1.0_f32.to_le_bytes());
            }
            let mut wire = check(&pcm, format);
            for cut in 0..wire.len() {
                assert!(unpack(&wire[..cut]).is_none());
            }
            let mut extra = sized(wire.len() + 1).unwrap();
            extra[..wire.len()].copy_from_slice(&wire);
            assert!(unpack(&extra).is_none());
            extra[1..].copy_from_slice(&wire);
            assert!(unpack(&extra).is_none());
            let end = wire.len() - TRAILER;
            let other = if format == S16_V1 { F32_V1 } else { S16_V1 };
            for kind in [0, 3, u8::MAX, other] {
                wire[end] = kind;
                assert!(unpack(&wire).is_none());
            }
            wire[end] = format;
            for len in [0, 72, 75, 77, 80, u32::MAX] {
                wire[end + 1..].copy_from_slice(&len.to_le_bytes());
                assert!(unpack(&wire).is_none());
            }
        }
    }

    #[test]
    fn archive_bounds_and_existing_seven_second_decoder_remain_distinct() {
        for n in [
            1,
            7 * SECOND - 1,
            7 * SECOND,
            7 * SECOND + 1,
            12 * SECOND - 1,
            12 * SECOND,
        ] {
            let pcm = synthetic(n);
            let wire = check(&pcm, S16_V1);
            assert_eq!(wire.len(), TRAILER + n * 2);
            let channel = expand_s16(&wire[..wire.len() - TRAILER]);
            if n <= 7 * SECOND {
                assert!(channel.unwrap().as_slice() == pcm.as_slice());
            } else {
                assert!(channel.is_none());
            }
        }
        assert!(pack(&synthetic(12 * SECOND + 1)).is_none());
    }

    // Keep all fixed charges, including the tag. Meter the inner trailer with
    // audio. The ceiling assumes equal rows and no other channel attachments.
    fn row_ceiling(audio: usize, signal: usize) -> usize {
        let charge = audio + ROW_OVERHEAD + 3 * MAX_TEXT + signal;
        MAX_ROWS.min(LIMIT_MIB as usize * 1024 * 1024 / charge)
    }

    #[test]
    fn existing_seal_round_trips_both_shapes_and_charges_exact_capacity() {
        let mut cipher = Cipher::new().unwrap();
        for (id, format) in [S16_V1, F32_V1].into_iter().enumerate() {
            let mut pcm = synthetic(7 * SECOND);
            if format == F32_V1 {
                pcm[..4].copy_from_slice(&0.1_f32.to_le_bytes());
            }
            let wire = check(&pcm, format);
            let id = id as u64 + 1;
            let stored = cipher.seal(id, 1, Part::Audio, &wire).unwrap();
            assert_eq!(stored.reserved_bytes(), wire.len() + TAG);
            let opened = cipher.open(id, 1, Part::Audio, &stored).unwrap();
            let address = opened.as_ptr();
            let decoded = into_pcm(opened).unwrap();
            assert!(decoded.as_slice() == pcm.as_slice());
            if format == F32_V1 {
                assert!(decoded.as_ptr() == address);
                assert_eq!(decoded.capacity(), pcm.len() + TRAILER + TAG);
            } else {
                assert_eq!(decoded.capacity(), pcm.len());
            }
            assert!(cipher.open(id, 2, Part::Audio, &stored).is_none());
            for signal in [0, signal_trials::RESERVATION] {
                let before = row_ceiling(pcm.len(), signal);
                let after = row_ceiling(wire.len(), signal);
                if format == S16_V1 {
                    assert!(after > before);
                } else {
                    assert_eq!(wire.len(), pcm.len() + TRAILER);
                    assert!(after <= before);
                }
            }
        }
    }

    const RUNS: usize = 101;

    fn timings<T>(batch: usize, mut operation: impl FnMut() -> T) -> Value {
        let mut run = || {
            for _ in 0..batch {
                drop(black_box(operation()));
            }
        };
        let mut ns = [0_u128; RUNS];
        for _ in 0..5 {
            run();
        }
        for elapsed in &mut ns {
            let start = Instant::now();
            run();
            *elapsed = start.elapsed().as_nanos().div_ceil(batch as u128);
        }
        ns.sort_unstable();
        json!({"batch": batch, "p50": ns[50], "p95": ns[95]})
    }

    fn bank() -> impl Iterator<Item = (usize, Option<usize>, Clear)> {
        [
            (1_280, None),
            (SECOND, None),
            (4 * SECOND, None),
            (7 * SECOND, None),
            (12 * SECOND, None),
            (7 * SECOND, Some(0)),
            (7 * SECOND, Some(7 * SECOND / 2)),
            (7 * SECOND, Some(7 * SECOND - 1)),
        ]
        .into_iter()
        .map(|(n, exception)| {
            let mut source = synthetic(n);
            if let Some(i) = exception {
                source[i * 4..][..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
            }
            (n, exception, source)
        })
    }

    #[test]
    #[ignore = "RW26 synthetic CPU timings, run alone in release mode"]
    fn synthetic_cost() {
        // Each timing includes destruction of temporary buffers. Only the
        // combined write includes staging a contiguous copy in the test adapter.
        let mut cipher = Cipher::new().unwrap();
        eprintln!();
        for (n, exception, source) in bank() {
            let pcm = source.as_slice();
            let wire = check(pcm, if exception.is_some() { F32_V1 } else { S16_V1 });
            let original = cipher.seal(1, 0, Part::Audio, pcm).unwrap();
            let framed = cipher.seal(1, 0, Part::Audio, &wire).unwrap();
            let opened = cipher.open(1, 0, Part::Audio, &framed).unwrap();
            assert!(into_pcm(opened).unwrap().as_slice() == pcm);
            // The immediate fallback can take less than one clock tick. Collect
            // 101 batches in that case and report nanoseconds per operation.
            let pack_batch = if exception == Some(0) { 1024 } else { 1 };
            let result = json!({
                "samples": n, "first_exception": exception, "n": RUNS,
                "sealed_f32_bytes": original.reserved_bytes(),
                "sealed_candidate_bytes": framed.reserved_bytes(),
                "rows_without_signals_f32": row_ceiling(pcm.len(), 0),
                "rows_without_signals_candidate": row_ceiling(wire.len(), 0),
                "pack_ns": timings(pack_batch, || pack(black_box(pcm)).unwrap()),
                "seal_f32_ns": timings(1, || cipher.seal(1, 0, Part::Audio, black_box(pcm)).unwrap()),
                "seal_preframed_ns": timings(1, || cipher.seal(1, 0, Part::Audio, black_box(&wire)).unwrap()),
                "write_with_test_adapter_ns": timings(1, || {
                    let record = pack(black_box(pcm)).unwrap();
                    cipher.seal(1, 0, Part::Audio, &frame(&record)).unwrap()
                }),
                "open_f32_ns": timings(1, || cipher.open(1, 0, Part::Audio, black_box(&original)).unwrap()),
                "open_and_unpack_ns": timings(1, || {
                    let clear = cipher.open(1, 0, Part::Audio, black_box(&framed)).unwrap();
                    into_pcm(clear).unwrap()
                }),
            });
            eprintln!("RW26={result}");
        }
    }

    #[test]
    #[ignore = "RW27-C synthetic archive timings, run alone in release mode"]
    fn synthetic_archive_cost() {
        use super::super::Archive;

        // Time the two storage paths directly. Admission, retention and
        // scheduling are outside this measurement.
        fn write(a: &mut Archive, pcm: &[u8]) -> Sealed {
            let input = a.audio_format.prepare(black_box(pcm)).unwrap();
            black_box(input.charge());
            input.seal(&mut a.cipher, 1, 0).unwrap()
        }
        fn read(a: &Archive, sealed: &Sealed) -> Clear {
            a.audio_format
                .open(&a.cipher, 1, 0, black_box(sealed))
                .unwrap()
        }

        let mut raw = Archive::new().unwrap();
        let mut candidate = Archive::new().unwrap();
        candidate.enable_compact_audio();
        eprintln!();
        for (n, exception, pcm) in bank() {
            let original = write(&mut raw, &pcm);
            let framed = write(&mut candidate, &pcm);
            assert!(read(&raw, &original).as_slice() == pcm.as_slice());
            assert!(read(&candidate, &framed).as_slice() == pcm.as_slice());
            let charge = candidate.audio_format.prepare(&pcm).unwrap().charge();
            assert_eq!(
                charge,
                if exception.is_some() {
                    pcm.len()
                } else {
                    pcm.len() / 2
                }
            );
            assert_eq!(original.reserved_bytes(), pcm.len() + TAG);
            assert_eq!(framed.reserved_bytes(), charge + TRAILER + TAG);
            // RW27 accounts for the trailer in the existing fixed row budget.
            let result = json!({
                "samples": n, "first_exception": exception, "n": RUNS,
                "sealed_f32_bytes": original.reserved_bytes(),
                "sealed_candidate_bytes": framed.reserved_bytes(),
                "rows_without_signals_f32": row_ceiling(pcm.len(), 0),
                "rows_without_signals_candidate": row_ceiling(charge, 0),
                "seal_f32_ns": timings(1, || write(&mut raw, &pcm)),
                "seal_candidate_ns": timings(1, || write(&mut candidate, &pcm)),
                "open_f32_ns": timings(1, || read(&raw, &original)),
                "open_and_unpack_ns": timings(1, || read(&candidate, &framed)),
            });
            eprintln!("RW27C={result}");
        }
    }
}
