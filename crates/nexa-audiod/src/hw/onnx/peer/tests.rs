use super::*;
use std::cell::Cell;

const BYTES: usize = FRAMES * FRAME_BYTES;
const STEPS: usize = FRAMES * FRAME_SAMPLES / SILERO_CHUNK;

fn synthetic() -> Vec<u8> {
    // Deterministic S16LE including both extremes and mixed byte orders.
    (0..FRAMES * FRAME_SAMPLES)
        .flat_map(|i| {
            let sample = match i % 37 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                _ => (i as i16).wrapping_mul(739),
            };
            sample.to_le_bytes()
        })
        .collect()
}

fn run(mut score: impl FnMut(usize) -> Option<f32>) -> Option<bool> {
    let mut calls = 0;
    let result = scan(
        &synthetic(),
        &|| true,
        || Some(()),
        |_, _, _| {
            calls += 1;
            score(calls - 1)
        },
    );
    if result.is_some() {
        assert_eq!(calls, 62);
    }
    result
}

#[test]
fn peaks_need_three_adjacent_frames_including_the_first_and_last_possible_runs() {
    let below = f32::from_bits(0.5_f32.to_bits() - 1);
    // Even three consecutive high *inferences* may fit in one 80 ms frame.
    assert_eq!(
        run(|i| Some(if (2..5).contains(&i) { 1. } else { 0. })),
        Some(false)
    );
    for first in 0..=FRAMES - 3 {
        for middle in [below, 0.5] {
            let result = run(|i| {
                let frame = ((i + 1) * SILERO_CHUNK - 1) / FRAME_SAMPLES;
                let last = (frame + 1) * FRAME_SAMPLES / SILERO_CHUNK - 1;
                Some(if i != last {
                    0.
                } else if frame == first + 1 {
                    middle
                } else if frame == first || frame == first + 2 {
                    0.5
                } else {
                    below
                })
            });
            assert_eq!(result, Some(middle >= 0.5));
        }
    }
    // First inference of each frame also contributes to the peak.
    assert_eq!(
        run(|i| Some(if [0, 2, 5].contains(&i) { 0.5 } else { 0. })),
        Some(true)
    );
}

#[test]
fn cold_context_state_and_cross_frame_pending_match_the_exact_s16le_stream() {
    let pcm = synthetic();
    let mut calls = 0;
    let result = scan(
        &pcm,
        &|| true,
        || Some(()),
        |_, window, state| {
            for (j, actual) in window.iter().enumerate() {
                let offset = (calls * SILERO_CHUNK + j).checked_sub(SILERO_CONTEXT);
                let expected = offset.map_or(0., |n| {
                    f32::from(i16::from_le_bytes([pcm[2 * n], pcm[2 * n + 1]])) / 32_768.
                });
                assert!(actual.to_bits() == expected.to_bits());
            }
            assert!(state.iter().all(|s| *s == calls as f32));
            calls += 1;
            state.fill(calls as f32);
            Some(0.)
        },
    );
    assert_eq!(result, Some(false));
    assert_eq!(calls, 62);
    assert_eq!(pcm.len() / 2 - calls * SILERO_CHUNK, 256);
}

#[test]
fn only_the_final_sixteen_ms_remain_unscored_even_when_loud() {
    let mut pcm = vec![0; BYTES];
    for pair in pcm[STEPS * 2 * SILERO_CHUNK..].as_chunks_mut::<2>().0 {
        *pair = i16::MAX.to_le_bytes();
    }
    let mut calls = 0;
    let result = scan(
        &pcm,
        &|| true,
        || Some(()),
        |_, window, _| {
            calls += 1;
            assert!(window.iter().all(|&s| s == 0.));
            Some(0.)
        },
    );
    assert_eq!(result, Some(false));
    assert_eq!(calls, 62);
}

#[test]
fn reject_wrong_size_before_opening_and_recheck_failed_open() {
    for size in [
        0,
        BYTES - FRAME_BYTES,
        BYTES - 2,
        BYTES - 1,
        BYTES + 1,
        BYTES + 2,
        BYTES + FRAME_BYTES,
    ] {
        assert_eq!(
            scan::<()>(
                &vec![0; size],
                &|| true,
                || panic!("open"),
                |_, _, _| panic!("infer")
            ),
            None
        );
    }
    let checks = Cell::new(0);
    let valid = || {
        checks.set(checks.get() + 1);
        true
    };
    assert_eq!(
        scan::<()>(&synthetic(), &valid, || None, |_, _, _| panic!("infer")),
        None
    );
    assert_eq!(checks.get(), 2);
}

#[test]
fn every_revocation_blocks_the_whole_result_even_after_a_positive_run() {
    let pcm = synthetic();
    let checks = 2 + 2 * STEPS + 1;
    for revoke in 1..=checks {
        let seen = Cell::new(0);
        let valid = || {
            seen.set(seen.get() + 1);
            seen.get() != revoke
        };
        let mut opened = false;
        let mut steps = 0;
        let result = scan(
            &pcm,
            &valid,
            || {
                opened = true;
                Some(())
            },
            |_, _, _| {
                steps += 1;
                Some(1.)
            },
        );
        assert_eq!(result, None);
        assert_eq!(seen.get(), revoke);
        assert_eq!(opened, revoke > 1);
        assert_eq!(steps, revoke.saturating_sub(2) / 2);
    }
}

#[test]
fn malformed_outputs_and_last_step_failure_cannot_leave_a_positive_result() {
    for score in [
        None,
        Some(f32::NAN),
        Some(-0.01),
        Some(1.01),
        Some(f32::INFINITY),
    ] {
        assert_eq!(run(|i| if i + 1 == STEPS { score } else { Some(1.) }), None);
    }
    let mut steps = 0;
    let result = scan(
        &synthetic(),
        &|| true,
        || Some(()),
        |_, _, state| {
            steps += 1;
            if steps == STEPS {
                state[255] = f32::NAN;
            }
            Some(1.)
        },
    );
    assert_eq!(result, None);
    let checked = Cell::new(0);
    let valid = || {
        checked.set(checked.get() + 1);
        true
    };
    assert_eq!(
        scan(&synthetic(), &valid, || Some(()), |_, _, _| None),
        None
    );
    assert_eq!(checked.get(), 4);
}

#[test]
fn exported_tensor_is_cleared_on_both_success_and_wrong_length() {
    for n in [0, 1, 255, 256, 257] {
        let mut data = vec![1.; n];
        let mut dst = [0.; 256];
        assert_eq!(take_tensor(&mut data, &mut dst).is_some(), n == 256);
        assert!(data.iter().all(|v| v.to_bits() == 0));
        assert!(dst.iter().all(|v| *v == if n == 256 { 1. } else { 0. }));
    }
}

#[cfg(feature = "voice-lab")]
mod contrast;

#[test]
fn optional_reader_refuses_changed_or_truncated_exports() -> std::io::Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("wrong.onnx");
    assert!(Model::load(&path).is_none());
    let file = std::fs::File::create(&path)?;
    for n in [0, 2_327_523, 2_327_524, 2_327_525] {
        file.set_len(n)?;
        assert!(Model::load(&path).is_none());
    }
    Ok(())
}

#[cfg(feature = "voice-lab")]
fn local_model() -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    use ring::digest::{SHA256, digest};
    use std::path::PathBuf;

    let path = PathBuf::from(std::env::var_os("NEXA_HF5_SILERO").ok_or("missing model")?);
    assert!(path.is_absolute() && !path.is_symlink() && path.is_file());
    assert!(path.metadata()?.len() <= 16 * 1024 * 1024);
    const HASH: [u8; 32] = [
        0x1a, 0x15, 0x3a, 0x22, 0xf4, 0x50, 0x9e, 0x29, 0x2a, 0x94, 0xe6, 0x7d, 0x6f, 0x9b, 0x85,
        0xe8, 0xde, 0xb2, 0x5b, 0x49, 0x88, 0x68, 0x2b, 0x7e, 0x17, 0x4c, 0x65, 0x27, 0x9d, 0x87,
        0x88, 0xe3,
    ];
    assert!(digest(&SHA256, &std::fs::read(&path)?).as_ref() == HASH);
    super::super::init_cpu()?;
    Ok(path)
}

#[cfg(feature = "voice-lab")]
fn live_peaks(path: &Path, pcm: &[u8]) -> Result<[f32; FRAMES], Box<dyn std::error::Error>> {
    use crate::traits::VadEngine;
    assert_eq!(pcm.len(), BYTES);
    let mut live = Silero::open(path)?;
    let mut frame = Zeroizing::new([0_f32; FRAME_SAMPLES]);
    let mut peaks = [0_f32; FRAMES];
    for (p, raw) in peaks.iter_mut().zip(pcm.as_chunks::<FRAME_BYTES>().0) {
        for (dst, pair) in frame.iter_mut().zip(raw.as_chunks::<2>().0) {
            *dst = f32::from(i16::from_le_bytes(*pair)) / 32_768.;
        }
        *p = live.speech_probability(frame.as_slice())?;
    }
    Ok(peaks)
}

#[cfg(feature = "voice-lab")]
#[test]
#[ignore = "HF5-V: explicit local Silero artifact, synthetic S16LE only"]
fn synthetic_cold_silero_matches_all_live_frame_peaks() -> Result<(), Box<dyn std::error::Error>> {
    let path = local_model()?;
    let witness = Model::load(&path).ok_or("calibration mismatch")?;
    for pcm in [synthetic(), vec![0; BYTES]] {
        let reference = live_peaks(&path, &pcm)?;
        let expected = reference.windows(3).any(|r| r.iter().all(|&p| p >= 0.5));
        let mut actual = [0_f32; FRAMES];
        let mut n = 0;
        let observed = scan(
            &pcm,
            &|| true,
            || witness.open(),
            |vad, a, s| {
                let p = infer(vad, a, s)?;
                n += 1;
                let frame = (n * SILERO_CHUNK - 1) / FRAME_SAMPLES;
                actual[frame] = actual[frame].max(p);
                Some(p)
            },
        );
        assert_eq!(observed, Some(expected));
        assert_eq!(n, STEPS);
        assert!(reference.map(f32::to_bits) == actual.map(f32::to_bits));
        assert_eq!(witness.assess(&pcm, &|| true), Some(expected));
    }
    Ok(())
}
