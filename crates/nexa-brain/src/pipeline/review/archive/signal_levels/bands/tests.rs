//! Generated S16 fixtures only. No audio files, playback, models or archive.
use super::super::{Levels, tests::encode};
use super::*;
use std::hint::black_box;
use std::time::Instant;

fn noise(n: usize) -> Vec<i16> {
    let mut seed = 0x3be5_9f42_u32;
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 16) as i16
        })
        .collect()
}

// A direct, full-spectrum DFT. Enumerate the signed starts and every
// negative-frequency bin independently of the FFT and its one-sided sums.
fn direct(samples: &[i16]) -> [u8; 4] {
    let mut power = [0.0; 4];
    for start in (-256..samples.len() as i32).step_by(256) {
        let mut window = Zeroizing::new([0.0; 512]);
        for (i, x) in window.iter_mut().enumerate() {
            let t = start + i as i32;
            if (0..samples.len() as i32).contains(&t) {
                let phase = (2 * i + 1) as f64 / 1024.0;
                *x = f64::from(samples[t as usize]) * (PI * phase).sin();
            }
        }
        for k in 0_usize..512 {
            let mut re = 0.0;
            let mut im = 0.0;
            for (i, x) in window.iter().enumerate() {
                let angle = -TAU * ((k * i) % 512) as f64 / 512.0;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            let band = match k.min(512 - k) {
                0..=3 => 0,
                4..=31 => 1,
                32..=127 => 2,
                _ => 3,
            };
            power[band] += re * re + im * im;
        }
    }
    let total = power.iter().sum::<f64>();
    let quota = power.map(|e| e / total * 100.0);
    let mut result = quota.map(|x| x as u8);
    let mut indices = [0, 1, 2, 3];
    indices.sort_by(|&i, &j| quota[j].fract().total_cmp(&quota[i].fract()));
    let left = 100 - result.iter().sum::<u8>();
    for i in indices.into_iter().take(usize::from(left)) {
        result[i] += 1;
    }
    result
}

#[test]
fn noncanonical_input_rejected_even_after_complete_windows() {
    assert!(measure(&[]).is_none());
    let mut raw = encode(&noise(1024));
    for bad in [
        -0.0_f32,
        f32::from_bits(1),
        0.5 / 32_768.0,
        1.0,
        -1.0001,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ] {
        let saved = raw.len();
        raw.extend_from_slice(&bad.to_le_bytes());
        assert!(Levels::measure(&raw).is_none());
        assert!(measure(&raw).is_none());
        raw.truncate(saved);
    }
    for _ in 0..3 {
        raw.push(0);
        assert!(measure(&raw).is_none());
    }
    let long = encode(&vec![1; MAX_SAMPLES + 1]);
    assert!(measure(&long).is_none());
    let silent = encode(&vec![0; MAX_SAMPLES]);
    assert!(Levels::measure(&silent).is_some());
    assert!(measure(&silent).is_none());
}

#[test]
fn sine_tapers_keep_energy_through_both_ends() {
    let w = &COEFFICIENTS.window;
    for i in 0..256 {
        assert!((w[i] - w[511 - i]).abs() < 1e-14);
        assert!((w[i] * w[i] + w[i + 256] * w[i + 256] - 1.0).abs() < 1e-14);
    }
    // A single impulse deposits the same energy per DFT bin. Folding
    // gives 7, 56, 192 and 257 bins out of 512, even at one S16 unit.
    for (n, at, level) in [
        (1, 0, 1),
        (2, 1, -1),
        (255, 0, i16::MAX),
        (256, 255, i16::MIN),
        (257, 256, 1),
        (512, 255, -1),
        (513, 512, 1),
        (MAX_SAMPLES, MAX_SAMPLES - 1, 1),
    ] {
        let mut samples = vec![0; n];
        samples[at] = level;
        assert_eq!(
            measure(&encode(&samples)),
            Some([1, 11, 38, 50]),
            "{n} at {at}"
        );
    }
}

#[test]
fn shifted_impulse_preserves_complex_order_and_half_sample_taper() {
    let mut fft = Zeroizing::new([[0.0; 2]; 512]);
    for at in [0, 1, 127, 255, 256, 511] {
        let mut samples = [0; 512];
        samples[at] = 16_384;
        let pcm = encode(&samples);
        transform(pcm.as_chunks::<4>().0, 256, &mut fft, &COEFFICIENTS);
        let magnitude = 0.5 * (PI * (2 * at + 1) as f64 / 1024.0).sin();
        for (bin, &[re, im]) in fft.iter().enumerate() {
            let phase = TAU * ((bin * at) % 512) as f64 / 512.0;
            assert!((re - magnitude * phase.cos()).abs() < 1e-13);
            assert!((im + magnitude * phase.sin()).abs() < 1e-13);
        }
    }
}

#[test]
fn exact_bins_dc_nyquist_and_the_conjugate_weights() {
    let mut fft = Zeroizing::new([[0.0; 2]; 512]);
    for (bin, band, weight) in [
        (0, 0, 1.),
        (1, 0, 2.),
        (3, 0, 2.),
        (4, 1, 2.),
        (31, 1, 2.),
        (32, 2, 2.),
        (127, 2, 2.),
        (128, 3, 2.),
        (255, 3, 2.),
        (256, 3, 1.),
    ] {
        let mut power = [0.0; 4];
        fft[bin] = [3.0, -4.0];
        fft[511] = [1.0, 2.0]; // Do not add the negative half again.
        accumulate(&fft, &mut power);
        let mut expected = [0.0; 4];
        expected[band] = weight * 25.0;
        assert_eq!(power, expected);
        fft[bin] = [0.0; 2];
    }
}

#[test]
fn integer_projection_uses_largest_remainders_and_first_equal_band() {
    assert_eq!(distribute(&[1., 1., 1., 5.], 8.), Some([13, 13, 12, 62]));
    assert_eq!(distribute(&[1., 1., 1., 0.], 3.), Some([34, 33, 33, 0]));
    assert_eq!(distribute(&[0., 0., 0., 4.], 4.), Some([0, 0, 0, 100]));
    for (energy, expected) in [
        ([0.; 4], 0.),
        ([0.; 4], 1.),
        ([1.; 4], 0.),
        ([1.; 4], f64::INFINITY),
        ([1.; 4], f64::NAN),
        ([f64::NAN; 4], 1.),
        ([f64::INFINITY; 4], 1.),
        ([-1., 2., 0., 0.], 1.),
        ([1.; 4], 4.00001),
        ([1e-12; 4], 5e-12),
    ] {
        assert_eq!(distribute(&energy, expected), None);
    }
}

#[test]
fn direct_dft_agrees_for_both_partial_hops_and_nonuniform_power() {
    for n in [2, 119, 255, 256, 257, 511, 512, 513, 1283] {
        let mut samples = noise(n);
        samples[0] = i16::MIN;
        samples[n - 1] = i16::MAX;
        let pcm = encode(&samples);
        let before = pcm.clone();
        assert_eq!(measure(&pcm), Some(direct(&samples)), "length {n}");
        assert_eq!(pcm, before);
    }
    // Only a whole-clip energy sum keeps the much quieter DC half tiny.
    let mut steps = vec![1; 2048];
    steps.extend([2048, -2048].repeat(1024));
    let expected = direct(&steps);
    assert_eq!(expected, [0, 0, 0, 100]);
    assert_eq!(measure(&encode(&steps)), Some(expected));
}

#[test]
fn boundary_tones_peak_in_the_upper_band_and_survive_sign_and_gain() {
    for (bin, band) in [
        (0, 0),
        (3, 0),
        (4, 1),
        (31, 1),
        (32, 2),
        (127, 2),
        (128, 3),
        (256, 3),
    ] {
        let tone: Vec<_> = (0..16_384)
            .map(|i| (8192.0 * (TAU * (bin * i) as f64 / 512.0).cos()).round() as i16)
            .collect();
        let Some(parts) = measure(&encode(&tone)) else {
            panic!("canonical tone rejected");
        };
        assert_eq!(parts.iter().sum::<u8>(), 100);
        assert!(parts[band] >= 78, "bin {bin}: {parts:?}");
        let inverted: Vec<_> = tone.iter().map(|x| -2 * x).collect();
        assert_eq!(measure(&encode(&inverted)), Some(parts));
    }
}

#[test]
fn full_negative_rail_uses_every_sample_without_integer_overflow() {
    let pcm = encode(&vec![i16::MIN; MAX_SAMPLES]);
    let levels = Levels::for_trial(&pcm).expect("negative rail");
    assert_eq!(levels.rails, MAX_SAMPLES as u32);
    assert_eq!(levels.bands, Some([100, 0, 0, 0]));
    let (raw, _) = pcm.as_chunks::<4>();
    assert_eq!(expected_energy(raw), Some(N as f64 * MAX_SAMPLES as f64));
}

#[test]
#[ignore = "SB1 optimized 100 x 7 s synthetic cost, no ML or I/O in the timed region"]
fn sb1_release_cost() {
    let pcm = encode(&noise(MAX_SAMPLES));
    let mut times = [0_u128; 100];
    let mut first = None;
    for ns in &mut times {
        let start = Instant::now();
        let result = black_box(measure(black_box(&pcm)));
        *ns = start.elapsed().as_nanos();
        let Some(parts) = result else {
            panic!("valid synthetic signal rejected");
        };
        assert_eq!(parts.iter().sum::<u8>(), 100);
        assert_eq!(*first.get_or_insert(parts), parts);
    }
    times.sort_unstable();
    // Nearest ranks on all 100 calls, with initialisation included if cold.
    eprintln!(
        "SB1 n=100 samples={MAX_SAMPLES} p50_ns={} p95_ns={} p99_ns={} max_ns={}",
        times[49], times[94], times[98], times[99]
    );
    assert!(times[94] < 15_000_000 && times[98] < 25_000_000);
}
