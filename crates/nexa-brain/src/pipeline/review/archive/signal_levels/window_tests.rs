//! Fixed synthetic clips only. The parity test never reads or writes a fixture.
#![allow(clippy::unwrap_used)]

use super::super::signal_dsp::{self, Profile};
use super::{BLOCK_SAMPLES, Levels, MAX_SAMPLES, Windows, tests::encode};
use ring::digest::{Context, SHA256};
use std::fmt::Write;

fn counts(windows: Windows) -> [u32; 7] {
    [
        windows.blocks,
        windows.quiet,
        windows.strong,
        windows.near_full,
        windows.gap_runs,
        windows.gap_blocks,
        windows.max_gap,
    ]
    .map(u32::from)
}

fn measure(samples: &[i16]) -> Levels {
    Levels::measure(&encode(samples)).unwrap()
}

fn plateaus(values: &[i16]) -> Vec<i16> {
    values.iter().flat_map(|&x| [x; BLOCK_SAMPLES]).collect()
}

#[test]
fn energy_limits_are_inclusive_and_do_not_round_the_rms() {
    let input = plateaus(&[32, -32, 33, -511, 512, -512]);
    assert_eq!(counts(measure(&input).windows), [6, 2, 2, 0, 0, 0, 0]);
    // Replace four equal samples with a sum of squares exactly one above
    // 4 * 32², then exactly one below 4 * 512².
    let mut over = [32; BLOCK_SAMPLES];
    over[..4].copy_from_slice(&[0, 0, 64, 1]);
    let level = measure(&over);
    assert_eq!(level.rms_floor, 32);
    assert_eq!(counts(level.windows), [1, 0, 0, 0, 0, 0, 0]);
    let mut under = [-512; BLOCK_SAMPLES];
    under[..4].copy_from_slice(&[1023, 43, 14, 1]);
    assert_eq!(counts(measure(&under).windows), [1, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn only_immediately_bounded_quiet_runs_count_and_can_share_an_end() {
    let shared = plateaus(&[0, 512, 0, 0, 512, 0, 512, 512, 0, 0, 0, 512, 0]);
    assert_eq!(counts(measure(&shared).windows), [13, 8, 5, 0, 3, 6, 3]);
    let interrupted = plateaus(&[512, 0, 33, 512, 33, 0, 512, 0, 33, 0, 512]);
    assert_eq!(
        counts(measure(&interrupted).windows),
        [11, 4, 4, 0, 0, 0, 0]
    );
    for fragment in [[512, 0], [0, 512]] {
        assert_eq!(
            counts(measure(&plateaus(&fragment)).windows),
            [2, 1, 1, 0, 0, 0, 0]
        );
    }
}

#[test]
fn partial_tail_never_closes_a_gap_or_counts_a_near_full_block() {
    for n in [1, BLOCK_SAMPLES - 1] {
        let level = measure(&vec![i16::MIN; n]);
        assert_eq!(level.near_full, n as u32);
        assert_eq!(counts(level.windows), [0; 7]);
    }
    let mut samples = plateaus(&[512, 32, 0]);
    samples[2 * BLOCK_SAMPLES] = -32_441;
    samples[2 * BLOCK_SAMPLES + 1] = 32_441;
    samples.pop();
    let level = measure(&samples);
    assert_eq!((level.samples, level.near_full), (959, 2));
    assert_eq!(counts(level.windows), [2, 1, 1, 0, 0, 0, 0]);
    samples.push(0);
    assert_eq!(counts(measure(&samples).windows), [3, 1, 2, 1, 1, 1, 1]);
    samples[2 * BLOCK_SAMPLES + 1] = 0;
    assert_eq!(counts(measure(&samples).windows), [3, 1, 2, 1, 1, 1, 1]);
    samples[2 * BLOCK_SAMPLES] = -32_440;
    assert_eq!(counts(measure(&samples).windows), [3, 1, 2, 0, 1, 1, 1]);

    let mut pcm = encode(&samples);
    pcm.extend_from_slice(&(-0.0_f32).to_le_bytes());
    assert!(Levels::measure(&pcm).is_none());
}

#[test]
fn maximum_length_limits_and_storage_are_bounded() {
    let mut samples = vec![0; MAX_SAMPLES];
    assert_eq!(counts(measure(&samples).windows), [350, 350, 0, 0, 0, 0, 0]);
    samples[0] = i16::MIN;
    samples[MAX_SAMPLES - 1] = i16::MAX;
    assert_eq!(
        counts(measure(&samples).windows),
        [350, 348, 2, 2, 1, 348, 348]
    );
    samples.fill(i16::MIN);
    assert_eq!(
        counts(measure(&samples).windows),
        [350, 0, 350, 350, 0, 0, 0]
    );
    for block in samples.chunks_mut(BLOCK_SAMPLES).skip(1).step_by(2) {
        block.fill(0);
    }
    let stats = measure(&samples);
    assert_eq!(counts(stats.windows), [350, 175, 175, 175, 174, 174, 1]);
    assert_eq!(size_of::<Windows>(), 14);
    assert!(size_of::<Option<Levels>>() <= 64);
    // Even a conservative three decimal digits for every counter costs at
    // most 112 additional JSON bytes including the new member's key.
    let mut fields = serde_json::to_value(stats.windows).unwrap();
    let object = fields.as_object_mut().unwrap();
    assert_eq!(object.len(), 7);
    for value in object.values_mut() {
        *value = 350.into();
    }
    assert_eq!(r#","windows":"#.len() + fields.to_string().len(), 112);
}

#[test]
fn window_counts_match_independent_python_after_each_dsp_view() {
    // Independent Python binary64 filter, round-to-even output and a
    // look-behind/look-ahead count over the resulting block labels.
    let mut samples = plateaus(&[
        160, 0, -160, 8, 9, 0, 300, 0, -300, 1024, 0, -1024, 0, 0, 1024,
    ]);
    samples.extend([0; 319]);
    let pcm = encode(&samples);
    for (profile, expected) in [
        (Profile::Neutral, [15, 8, 3, 0, 2, 3, 2]),
        (Profile::Peak, [15, 7, 7, 0, 4, 5, 2]),
        (Profile::Hp100, [15, 3, 5, 0, 1, 1, 1]),
    ] {
        let rendered = signal_dsp::render(&pcm, profile).unwrap();
        let level = Levels::measure(&rendered).unwrap();
        assert_eq!(level.samples, 5119);
        assert_eq!(counts(level.windows), expected, "{profile:?}");
    }
    assert_eq!(pcm, encode(&samples));
}

#[test]
fn window_parity_256_synthetic_clips_match_python() -> Result<(), std::fmt::Error> {
    // SHA-256 of the seven aggregate counters as consecutive u32 LE words
    // for each clip. No PCM, block positions or per-clip output leaves here.
    let mut digest = Context::new(&SHA256);
    let mut totals = [0_u32; 7];
    let mut samples = 0_u64;
    for k in 0..256_u64 {
        let n = 1 + (k * 7919) % 112_000;
        samples += n;
        let mut pcm = Vec::with_capacity(n as usize * 4);
        for i in 0..n {
            let j = i / 320;
            let magnitude: i32 = match (j * j + 3 * j + 17 * k + 31 * (j / 7)) % 13 {
                0..=3 => 32,
                4..=5 => 33,
                6..=8 => 512,
                9 => 16_384,
                10 if i % 320 == 3 => 32_441,
                10 | 11 => 0,
                12 => 32_768,
                _ => unreachable!(),
            };
            let signed = if (i + k).is_multiple_of(2) && magnitude != 32_768 {
                magnitude
            } else {
                -magnitude
            };
            let value = f32::from(i16::try_from(signed).unwrap()) / 32_768.0;
            pcm.extend_from_slice(&value.to_le_bytes());
        }
        let stats = Levels::measure(&pcm).unwrap();
        for (total, value) in totals.iter_mut().zip(counts(stats.windows)) {
            *total += value;
            digest.update(&value.to_le_bytes());
        }
    }
    assert_eq!(samples, 14_428_416);
    assert_eq!(totals, [44_960, 17_291, 20_742, 6_894, 6_318, 10_297, 929]);
    let mut hash = String::with_capacity(64);
    for byte in digest.finish().as_ref() {
        write!(&mut hash, "{byte:02x}")?;
    }
    assert_eq!(
        hash,
        "3b5d718d7fadc9408a8267a2b03fe8b05ca9f2f41c48b064459776b46939c287"
    );
    Ok(())
}
