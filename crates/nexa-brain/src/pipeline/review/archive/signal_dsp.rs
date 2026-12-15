//! Fixed, full-length views for private comparison of a single sealed crop.
//! See tests-v2/voice_lab/SIGNAL_VIEWS.md. No detector or room state is used.

use zeroize::{Zeroize, Zeroizing};

const MAX_SAMPLES: usize = 7 * 16_000;
const TARGET: f64 = 24_576.0;
// Frozen binary64 coefficients from signal_views.py. k = tan(pi * 100 / 16000),
// b = 1/(1+k), a = (1-k)/(1+k). Avoid a platform-dependent libm at runtime.
const B: f64 = f64::from_bits(0x3fef_623a_5fe5_002d);
const A: f64 = f64::from_bits(0x3fee_c474_bfca_005a);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Profile {
    Neutral,
    Peak,
    Hp100,
}

fn encode(sample: i16) -> [u8; 4] {
    (f32::from(sample) / 32_768.0).to_le_bytes()
}

/// Decode authenticated S16 observations into the archive's mono F32 format.
pub(in crate::pipeline::review) fn expand_s16(pcm: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    let (samples, tail) = pcm.as_chunks::<2>();
    if !tail.is_empty() || !(1..=MAX_SAMPLES).contains(&samples.len()) {
        return None;
    }
    let mut output = Zeroizing::new(Vec::new());
    output.try_reserve_exact(samples.len() * 4).ok()?;
    for &bytes in samples {
        output.extend_from_slice(&encode(i16::from_le_bytes(bytes)));
    }
    Some(output)
}

fn filter(x: f64, profile: Profile, history: &mut [f64; 2]) -> f64 {
    if profile != Profile::Hp100 {
        return x;
    }
    let [previous, state] = *history;
    let value = B * (x - previous) + A * state;
    *history = [x, value];
    value
}

/// The caller supplies mono 16 kHz input and owns the returned plaintext.
/// Replay the recurrence from zero for the output pass to avoid retaining a
/// second buffer of floating-point samples or quantizing before gain.
pub(super) fn render(pcm: &[u8], profile: Profile) -> Option<Vec<u8>> {
    let (samples, tail) = pcm.as_chunks::<4>();
    if !tail.is_empty() || !(1..=MAX_SAMPLES).contains(&samples.len()) {
        return None;
    }

    let mut history = Zeroizing::new([0.0; 2]);
    let mut peak = 0.0_f64;
    for &bytes in samples {
        let sample = (f32::from_le_bytes(bytes) * 32_768.0) as i16;
        // Only exact S16/32768 encodings can round-trip bit for bit. Reject
        // saturation, non-finite input, fractional units and negative zero.
        if encode(sample) != bytes {
            return None;
        }
        if profile != Profile::Neutral {
            peak = peak.max(filter(f64::from(sample), profile, &mut history).abs());
        }
    }

    let mut output = Zeroizing::new(Vec::new());
    output.try_reserve_exact(pcm.len()).ok()?;
    if profile == Profile::Neutral {
        output.extend_from_slice(pcm);
    } else {
        let gain = if peak == 0.0 {
            1.0
        } else {
            (TARGET / peak).min(4.0)
        };
        history.zeroize();
        for &bytes in samples {
            let x = f64::from(f32::from_le_bytes(bytes)) * 32_768.0;
            let y = (filter(x, profile, &mut history) * gain).round_ties_even();
            if !(-TARGET..=TARGET).contains(&y) {
                return None;
            }
            output.extend_from_slice(&encode(y as i16));
        }
    }
    Some(std::mem::take(&mut *output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::digest::{SHA256, digest};
    use std::fmt::Write;

    const PROFILES: [Profile; 3] = [Profile::Neutral, Profile::Peak, Profile::Hp100];

    fn pcm(samples: &[i16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|&x| (f32::from(x) / 32_768.0).to_le_bytes())
            .collect()
    }

    #[test]
    fn full_seven_seconds_match_python_f32le_sha256() -> Result<(), std::fmt::Error> {
        // Generated with signal_views.transform and levels on the same LCG
        // sequence, including both rails and replacing the first/last samples.
        let mut seed = 0x243f_6a88_u32;
        let mut values: Vec<i16> = (0..112_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 16) as i32 - 32_768) as i16
            })
            .collect();
        values[0] = i16::MIN;
        values[111_999] = i16::MAX;
        let input = pcm(&values);
        for (profile, expected) in PROFILES.into_iter().zip([
            "a80c36cac4903c09e53723a8fb97600510780bda3deabc471d5028473cd1a42f",
            "c412cf2ee0748687a2d86f092e6ef13690a5c7f058a75af756bb36ccb1a7829a",
            "f892a3a5fcbbc05dac07421e02fb9db517247b2fc2915ed45a60dc25c7ef4c02",
        ]) {
            let Some(result) = render(&input, profile) else {
                panic!("valid synthetic input rejected for {profile:?}");
            };
            assert_eq!(result.len(), input.len());
            let mut hash = String::with_capacity(64);
            for byte in digest(&SHA256, &result).as_ref() {
                write!(&mut hash, "{byte:02x}")?;
            }
            assert_eq!(hash, expected, "{profile:?}");
        }
        Ok(())
    }

    #[test]
    fn rounds_to_even_and_restarts_for_each_crop_and_pass() {
        let ties = pcm(&[16_384, 1, 3, -1, -3, -16_384]);
        let edges = pcm(&[i16::MIN, 0, 0, 0, 0, 0, i16::MAX]);
        for _ in 0..2 {
            assert_eq!(
                render(&ties, Profile::Neutral).as_deref(),
                Some(ties.as_slice())
            );
            assert_eq!(
                render(&ties, Profile::Peak),
                Some(pcm(&[24_576, 2, 4, -2, -4, -24_576]))
            );
            assert_eq!(
                render(&edges, Profile::Hp100),
                Some(pcm(&[-23_823, 918, 882, 848, 816, 784, 24_576]))
            );
            assert_eq!(
                render(&edges, Profile::Peak),
                Some(pcm(&[-24_576, 0, 0, 0, 0, 0, 24_575]))
            );
        }
    }

    #[test]
    fn quiet_input_preserves_silence_and_caps_gain_without_negative_zero() {
        for profile in PROFILES {
            assert_eq!(render(&[0; 4], profile), Some(vec![0; 4]));
            assert_eq!(render(&[0; 5120], profile), Some(vec![0; 5120]));
        }
        for profile in [Profile::Peak, Profile::Hp100] {
            assert_eq!(
                render(&pcm(&[1, -2, 0, 0, 0, -1]), profile),
                Some(pcm(&[4, -8, 0, 0, 0, -4]))
            );
        }
    }

    #[test]
    fn every_s16_value_survives_the_neutral_view_bit_for_bit() {
        let input = pcm(&(i16::MIN..=i16::MAX).collect::<Vec<_>>());
        assert!(render(&input, Profile::Neutral).as_deref() == Some(input.as_slice()));
    }

    #[test]
    fn invalid_length_or_noncanonical_sample_rejects_whole_crop_even_for_neutral() {
        for profile in PROFILES {
            for size in [0, 1, 2, 3, 5, 6, 7, 112_001 * 4] {
                assert!(render(&vec![0; size], profile).is_none());
            }
            for value in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                1.0,
                -1.000_000_1,
                0.5 / 32_768.0,
                f32::from_bits(1),
                f32::from_bits(0.5_f32.to_bits() + 1),
                f32::from_bits(1.0_f32.to_bits() - 1),
            ] {
                let mut bytes = pcm(&[i16::MIN, 1, i16::MAX]);
                bytes.extend_from_slice(&value.to_le_bytes());
                assert!(render(&bytes, profile).is_none());
            }
        }
    }
}
