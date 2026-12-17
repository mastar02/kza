//! SB1. Only the four rounded, clip-wide shares leave the private worker.
//! No persisted transform, window measurements, frequencies or sample data.
use super::MAX_SAMPLES;
use std::f64::consts::{PI, TAU};
use std::sync::LazyLock;
use zeroize::Zeroizing;

const N: usize = 512;
const HALF: usize = N / 2;
const SCALE: f64 = 32_768.0;
type Spectrum = [[f64; 2]; N];

struct Coefficients {
    window: [f64; N],
    roots: [[f64; 2]; HALF],
}

// The only shared state is independent of the signal.
static COEFFICIENTS: LazyLock<Coefficients> = LazyLock::new(|| Coefficients {
    window: std::array::from_fn(|i| (PI * (i as f64 + 0.5) / N as f64).sin()),
    roots: std::array::from_fn(|k| {
        let (sin, cos) = (-TAU * k as f64 / N as f64).sin_cos();
        [cos, sin]
    }),
});

/// Match Levels' exact S16/32768 domain, including rejection of negative
/// zero. The integer sum is at most 112000 * 32768², exact even in f64.
fn expected_energy(samples: &[[u8; 4]]) -> Option<f64> {
    let mut power = 0_u64;
    for &raw in samples {
        let x = (f32::from_le_bytes(raw) * 32_768.0) as i16;
        if (f32::from(x) / 32_768.0).to_le_bytes() != raw {
            return None;
        }
        let magnitude = u64::from(x.unsigned_abs());
        power += magnitude * magnitude;
    }
    // The unscaled DFT contributes a factor N. The two squared sine
    // windows covering each sample sum to one, including at both edges.
    (power > 0).then_some(power as f64 * (N as f64 / (SCALE * SCALE)))
}

/// Fill one complex work array directly in bit-reversed order. The first
/// window starts at -256 and the last one may contain just one real sample.
fn transform(samples: &[[u8; 4]], center: usize, fft: &mut Spectrum, c: &Coefficients) {
    let begin = center.saturating_sub(HALF);
    let end = (center + HALF).min(samples.len());
    let leading = HALF.saturating_sub(center);
    fft.fill([0.0; 2]);
    for (i, &raw) in samples[begin..end].iter().enumerate() {
        let n = leading + i;
        let reversed = n.reverse_bits() >> (usize::BITS - N.ilog2());
        fft[reversed][0] = f64::from(f32::from_le_bytes(raw)) * c.window[n];
    }

    // Radix-2 decimation in time. At each stage the two shorter DFTs
    // occupy adjacent halves of one span. Output bins are in natural order.
    let mut span = 2;
    while span <= N {
        for block in fft.chunks_exact_mut(span) {
            let (left, right) = block.split_at_mut(span / 2);
            for (k, (a, b)) in left.iter_mut().zip(right).enumerate() {
                let [cos, sin] = c.roots[k * (N / span)];
                let [re, im] = *a;
                let u = cos * b[0] - sin * b[1];
                let v = cos * b[1] + sin * b[0];
                *a = [re + u, im + v];
                *b = [re - u, im - v];
            }
        }
        span *= 2;
    }
}

fn accumulate(fft: &Spectrum, totals: &mut [f64; 4]) {
    // 31.25 Hz per bin. Only DC and Nyquist have no conjugate partner.
    for (total, bins) in totals.iter_mut().zip([0..4, 4..32, 32..128, 128..HALF + 1]) {
        let mut power = 0.0;
        for bin in bins {
            let [re, im] = fft[bin];
            let weight = if bin == 0 || bin == HALF { 1.0 } else { 2.0 };
            power += weight * (re * re + im * im);
        }
        *total += power;
    }
}

fn distribute(energy: &[f64; 4], expected: f64) -> Option<[u8; 4]> {
    let total = energy.iter().sum::<f64>();
    // Relative only. A single least-significant bit still has to pass.
    if !expected.is_finite()
        || expected <= 0.0
        || !total.is_finite()
        || total <= 0.0
        || (total - expected).abs() > expected * 1e-10
        || energy.iter().any(|&e| e < 0.0)
    {
        return None;
    }
    let mut points = [0_u8; 4];
    let mut fractions = Zeroizing::new([0.0; 4]);
    let mut left = 100_u8;
    for i in 0..4 {
        let quota = 100.0 * energy[i] / total;
        points[i] = quota.floor() as u8;
        left = left.checked_sub(points[i])?;
        fractions[i] = quota - f64::from(points[i]);
    }
    if left > 4 {
        return None;
    }
    // At most one extra point per band. Strict > keeps the first equal
    // remainder, without a sort, a heap allocation or a tolerance for ties.
    for _ in 0..left {
        let mut best = 0;
        for i in 1..4 {
            if fractions[i] > fractions[best] {
                best = i;
            }
        }
        points[best] += 1;
        fractions[best] = -1.0;
    }
    Some(points)
}

pub(super) fn measure(pcm: &[u8]) -> Option<[u8; 4]> {
    let (samples, tail) = pcm.as_chunks::<4>();
    if !tail.is_empty() || !(1..=MAX_SAMPLES).contains(&samples.len()) {
        return None;
    }
    let expected = expected_energy(samples)?;
    let mut fft = Zeroizing::new([[0.0; 2]; N]);
    let mut energy = Zeroizing::new([0.0; 4]);
    let coefficients = &*COEFFICIENTS;
    for center in (0..samples.len() + HALF).step_by(HALF) {
        transform(samples, center, &mut fft, coefficients);
        accumulate(&fft, &mut energy);
    }
    distribute(&energy, expected)
}

#[cfg(test)]
mod tests;
