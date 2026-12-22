//! AR380. Standalone replay of aligned synthetic measurements. No PCM,
//! delivery metadata or persistent state. Each case starts a fresh meter.

mod objection;

use objection::Meter;
use std::io::{self, Read, Write};
use std::process::ExitCode;

const REQUEST: &[u8; 8] = b"AR380v1\n";
const RESPONSE: &[u8; 8] = b"AR380r1\n";
const MAX_CASES: u32 = 16_384;
const MAX_FRAMES: u32 = 1_024;
const TOTAL_FRAMES: u32 = 1_600_000;

fn take<const N: usize>(input: &mut impl Read) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

fn replay(mut input: impl Read, mut output: impl Write) -> Option<()> {
    if &take(&mut input)? != REQUEST {
        return None;
    }
    let count = u32::from_le_bytes(take(&mut input)?);
    if !(1..=MAX_CASES).contains(&count) {
        return None;
    }

    // Stage only masks and lengths until the entire stream passes validation.
    // Even at both limits the response takes at most 6,465,548 bytes.
    let mut remaining = TOTAL_FRAMES;
    let bound = count + (count * MAX_FRAMES).min(remaining);
    let mut result = Vec::with_capacity(12 + 4 * bound as usize);
    result.extend_from_slice(RESPONSE);
    result.extend_from_slice(&count.to_le_bytes());
    for _ in 0..count {
        let n = u32::from_le_bytes(take(&mut input)?);
        if !(1..=MAX_FRAMES).contains(&n) {
            return None;
        }
        remaining = remaining.checked_sub(n)?;
        result.extend_from_slice(&n.to_le_bytes());
        let mut meter = Meter::default();
        for _ in 0..n {
            let frame = take::<33>(&mut input)?;
            let mask = frame[32];
            if mask & 0xf0 != 0 {
                return None;
            }
            let mut levels = [[0.0; 4]; 2];
            for (level, bytes) in levels
                .iter_mut()
                .flatten()
                .zip(frame[..32].as_chunks::<4>().0)
            {
                *level = f32::from_le_bytes(*bytes);
            }
            let crossed = std::array::from_fn(|i| mask & (1 << i) != 0);
            result.extend_from_slice(&meter.push(levels[0], levels[1], crossed)?);
        }
    }
    if input.read(&mut [0]).ok()? != 0 {
        return None;
    }
    output.write_all(&result).ok()?;
    output.flush().ok()
}

fn main() -> ExitCode {
    if replay(io::stdin().lock(), io::stdout().lock()).is_some() {
        ExitCode::SUCCESS
    } else {
        let _ = io::stderr().lock().write_all(b"AR380 invalid stream\n");
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(count: u32) -> Vec<u8> {
        [REQUEST.as_slice(), &count.to_le_bytes()].concat()
    }

    fn trial(n: u32, crossed: u8) -> Vec<u8> {
        let mut wire = n.to_le_bytes().to_vec();
        for i in 0..n {
            for level in [0.02_f32, 0.04, 0.06, 0.02, 0.5, 0.5, 0.5, 0.5] {
                wire.extend_from_slice(&level.to_le_bytes());
            }
            wire.push(if i == 15 { crossed } else { 0 });
        }
        wire
    }

    fn reject(input: impl Read) {
        let mut out = Vec::new();
        assert_eq!(replay(input, &mut out), None);
        assert!(out.is_empty());
    }

    #[test]
    fn little_endian_frames_roles_and_first_crossing_restart_for_each_case() {
        let mut request = header(4);
        let mut expected = b"AR380r1\n\x04\0\0\0".to_vec();
        for (n, crossed, at_18) in [
            (19, 0b1001, [7, 0, 0, 7]),
            (20, 0b1001, [7, 0, 0, 7]),
            (21, 0b0010, [0, 3, 0, 0]),
            (22, 0b0100, [0, 0, 1, 0]),
        ] {
            request.extend(trial(n, crossed));
            expected.extend(n.to_le_bytes());
            for i in 0..n {
                expected.extend(if i == 18 { at_18 } else { [0; 4] });
            }
        }
        let mut out = Vec::new();
        assert_eq!(replay(&request[..], &mut out), Some(()));
        assert_eq!(out, expected);
    }

    #[test]
    fn no_output_for_any_truncation_extra_byte_or_damaged_header() {
        let mut stream = [header(2), trial(19, 1), trial(1, 0)].concat();
        for len in 0..stream.len() {
            reject(&stream[..len]);
        }
        stream.push(0);
        reject(&stream[..]);
        stream.pop();
        stream[6] = b'2';
        reject(&stream[..]);
    }

    #[test]
    fn high_bits_and_invalid_levels_in_final_frame_cancel_the_whole_stream() {
        let mut stream = [header(2), trial(19, 1), trial(1, 0)].concat();
        for mask in [16, 32, 64, 128, 255] {
            *stream.last_mut().unwrap() = mask;
            reject(&stream[..]);
        }
        *stream.last_mut().unwrap() = 15;
        for channel in 0..8 {
            let offset = stream.len() - 33 + 4 * channel;
            for value in [f32::NAN, f32::INFINITY, -0.1, 1.0_f32.next_up()] {
                let mut invalid = stream.clone();
                invalid[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                reject(&invalid[..]);
            }
        }
    }

    #[test]
    fn individual_length_and_count_limits() {
        reject(&header(0)[..]);
        reject(&[header(1), trial(0, 0)].concat()[..]);
        reject(&[header(1), trial(1025, 0)].concat()[..]);
        let mut out = Vec::new();
        let max = [header(1), trial(1024, 0)].concat();
        assert_eq!(replay(&max[..], &mut out), Some(()));
        assert_eq!(out.len(), 16 + 4 * 1024);
        let mut many = [header(16_384), trial(1, 0).repeat(16_384)].concat();
        out.clear();
        assert_eq!(replay(&many[..], &mut out), Some(()));
        assert_eq!(out.len(), 12 + 8 * 16_384);
        many[8..12].copy_from_slice(&16_385u32.to_le_bytes());
        many.extend(trial(1, 0));
        reject(&many[..]);
    }

    #[test]
    fn aggregate_limit_includes_last_frame_of_last_case() {
        // Supply 1,562 full cases without holding a 53 MB fixture.
        struct Repeat<'a> {
            block: &'a [u8],
            rest: &'a [u8],
        }
        impl Read for Repeat<'_> {
            fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
                if self.rest.is_empty() {
                    self.rest = self.block;
                }
                self.rest.read(dst)
            }
        }
        let start = header(1563);
        let block = trial(1024, 0);
        let prefix = || {
            let cases = Repeat {
                block: &block,
                rest: &[],
            };
            start
                .as_slice()
                .chain(cases.take(1562 * block.len() as u64))
        };
        let exact = trial(512, 0);
        assert_eq!(
            replay(prefix().chain(exact.as_slice()), io::sink()),
            Some(())
        );
        reject(prefix().chain(trial(513, 0).as_slice()));
    }

    #[test]
    fn final_read_error_is_not_eof() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::other("synthetic"))
            }
        }
        let valid = [header(1), trial(19, 1)].concat();
        reject(valid.as_slice().chain(Broken));
    }
}
