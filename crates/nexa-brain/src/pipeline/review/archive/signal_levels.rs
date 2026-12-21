//! Digital levels for the private review worker, off the live path.
//! Only aggregates survive an attempt. The worker can hold a bounded,
//! erasable energy buffer until it learns the original activity span.

mod bands;
#[cfg(test)]
mod oracle;
mod paired;
pub(super) mod phase;

pub(super) use paired::PairMeasurement;
use serde::Serialize;

const FRAME_BYTES: usize = 1_280 * 4;
const MAX_SAMPLES: usize = 7 * 16_000;
const BLOCK_SAMPLES: usize = 320;
const NEAR_FULL: u32 = 32_441;
const QUIET_POWER: u64 = BLOCK_SAMPLES as u64 * 32 * 32;
const STRONG_POWER: u64 = BLOCK_SAMPLES as u64 * 512 * 512;

// Each counter and the unfinished gap are bounded by the 350 complete blocks.
const _: () = assert!(MAX_SAMPLES / BLOCK_SAMPLES <= u16::MAX as usize);

#[derive(Clone, Copy, Default, Serialize)]
struct Windows {
    blocks: u16,
    quiet: u16,
    strong: u16,
    near_full: u16,
    gap_runs: u16,
    gap_blocks: u16,
    max_gap: u16,
}

impl Windows {
    fn observe(&mut self, power: u64, near: bool, pending: &mut Option<u16>) {
        self.blocks += 1;
        self.near_full += u16::from(near);
        // Only quiet blocks immediately following a strong block qualify.
        // The next strong block can close one gap and start another.
        if power <= QUIET_POWER {
            self.quiet += 1;
            if let Some(count) = pending {
                *count += 1;
            }
        } else if power >= STRONG_POWER {
            self.strong += 1;
            if let Some(count) = pending.replace(0)
                && count != 0
            {
                self.gap_runs += 1;
                self.gap_blocks += count;
                self.max_gap = self.max_gap.max(count);
            }
        } else {
            *pending = None;
        }
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub(super) struct Levels {
    pub(super) samples: u32,
    // Both the peak and the absolute mean are bounded by |i16::MIN|.
    peak_abs: u16,
    rms_floor: u32,
    bias_abs: u16,
    zeros: u32,
    zero_run: u32,
    repeat_frames: u32,
    near_full: u32,
    rails: u32,
    x2_limit: u32,
    x4_limit: u32,
    windows: Windows,
    // Never part of a legacy card. Only the private, negotiated projection
    // may copy this aggregate into its JSON response.
    #[serde(skip)]
    pub(super) bands: Option<[u8; 4]>,
}

impl Levels {
    // Limit counters include reaching the magnitude boundary on either sign.
    pub(super) fn trial_margin(&self) -> &'static str {
        if self.rails != 0 {
            "rail"
        } else if self.x2_limit != 0 {
            "below_two"
        } else if self.x4_limit != 0 {
            "below_four"
        } else {
            "four"
        }
    }

    #[cfg(test)]
    pub(super) fn for_trial(pcm: &[u8]) -> Option<Self> {
        Self::measured_trial(pcm).map(|(levels, _)| levels)
    }

    pub(super) fn measured_trial(pcm: &[u8]) -> Option<(Self, Option<phase::Accumulator>)> {
        let mut frames = phase::Accumulator::new((pcm.len() / 4).try_into().ok()?);
        let mut stats = Self::measure_into(pcm, frames.as_mut())?;
        if stats.peak_abs > 0 && stats.zeros < stats.samples {
            stats.bands = bands::measure(pcm);
        }
        Some((stats, frames))
    }

    /// A strong block at RMS >= .006 needs a peak of at least
    /// ceil(.006 * 32768) and a nonzero sample of its own.
    pub(super) fn permits_strong(&self, blocks: u32) -> bool {
        blocks == 0 || (self.peak_abs >= 197 && self.samples.saturating_sub(self.zeros) >= blocks)
    }

    #[cfg(test)]
    pub(super) fn measure(pcm: &[u8]) -> Option<Self> {
        Self::measure_into(pcm, None)
    }

    /// Measure exactly what is submitted to ML. Never retain a partial
    /// result if an input is not canonical little-endian S16/32768.
    fn measure_into(pcm: &[u8], mut frames: Option<&mut phase::Accumulator>) -> Option<Self> {
        let (values, tail) = pcm.as_chunks::<4>();
        if !tail.is_empty() || !(1..=MAX_SAMPLES).contains(&values.len()) {
            return None;
        }
        let mut stats = Self {
            samples: values.len() as u32,
            ..Self::default()
        };
        let mut sum = 0_i64;
        let mut power = 0_u64;
        let mut run = 0;
        let mut pending = None;
        for block in values.chunks(BLOCK_SAMPLES) {
            let before = power;
            let near = stats.near_full;
            for &raw in block {
                let x = (f32::from_le_bytes(raw) * 32_768.0) as i16;
                if (f32::from(x) / 32_768.0).to_le_bytes() != raw {
                    return None;
                }
                let magnitude = u32::from(x.unsigned_abs());
                sum += i64::from(x);
                power += u64::from(magnitude * magnitude);
                stats.peak_abs = stats.peak_abs.max(x.unsigned_abs());
                if x == 0 {
                    stats.zeros += 1;
                    run += 1;
                    stats.zero_run = stats.zero_run.max(run);
                } else {
                    run = 0;
                }
                stats.near_full += u32::from(magnitude >= NEAR_FULL);
                stats.rails += u32::from(matches!(x, i16::MIN | i16::MAX));
                stats.x2_limit += u32::from(magnitude >= 16_384);
                stats.x4_limit += u32::from(magnitude >= 8_192);
            }
            // A partial tail counts only towards the clip-wide statistics.
            if block.len() == BLOCK_SAMPLES {
                if let Some(f) = frames.as_mut() {
                    f.observe(power - before);
                }
                stats
                    .windows
                    .observe(power - before, stats.near_full != near, &mut pending);
            }
        }
        // At most 112000 * 32768^2. Both divisions truncate after
        // accumulating the entire clip, including a final half frame.
        let count = u64::from(stats.samples);
        stats.rms_floor = (power / count).isqrt() as u32;
        stats.bias_abs = u16::try_from(sum.unsigned_abs() / count).ok()?;
        let (frames, _) = pcm.as_chunks::<FRAME_BYTES>();
        stats.repeat_frames = frames
            .windows(2)
            .filter(|pair| pair[0] == pair[1] && pair[0].iter().any(|&b| b != 0))
            .count() as u32;
        Some(stats)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    pub(super) fn encode(samples: &[i16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|&x| (f32::from(x) / 32_768.0).to_le_bytes())
            .collect()
    }

    #[test]
    fn digital_levels_reject_a_partial_or_noncanonical_measurement() {
        assert!(Levels::measure(&[]).is_none());
        assert!(Levels::measure(&[0; 3]).is_none());
        assert!(Levels::measure(&vec![0; (MAX_SAMPLES + 1) * 4]).is_none());
        for invalid in [
            -0.0_f32,
            1.0,
            -1.0001,
            f32::NAN,
            f32::INFINITY,
            0.7 / 32768.0,
        ] {
            let mut input = encode(&[0, 100, -1]);
            input.extend_from_slice(&invalid.to_le_bytes());
            assert!(Levels::measure(&input).is_none());
        }
    }

    #[test]
    fn digital_levels_count_asymmetric_rails_and_absolute_limits() {
        let signal = [
            i16::MIN,
            -32767,
            32767,
            -32441,
            32440,
            -16384,
            16383,
            8192,
            -8191,
            0,
            0,
            1,
            0,
        ];
        let v = Levels::measure(&encode(&signal)).unwrap();
        assert_eq!((v.peak_abs, v.zeros, v.zero_run), (32768, 3, 2));
        assert_eq!((v.rails, v.near_full, v.x2_limit, v.x4_limit), (2, 4, 6, 8));
        // Compare against a floating-point calculation, not the production
        // integer reduction or independent rounding of each sample.
        let n = signal.len() as f64;
        let power: f64 = signal.iter().map(|&x| f64::from(x).powi(2)).sum();
        let sum: f64 = signal.iter().map(|&x| f64::from(x)).sum();
        assert_eq!(v.rms_floor, (power / n).sqrt() as u32);
        assert_eq!(u32::from(v.bias_abs), (sum.abs() / n) as u32);
    }

    #[test]
    fn digital_levels_include_cross_frame_runs_and_ignore_silent_repeats() {
        let mut samples = vec![0_i16; 5 * 1280 + 640];
        samples[10] = -1;
        samples[1290] = -1;
        samples[2570] = -1;
        let v = Levels::measure(&encode(&samples)).unwrap();
        assert_eq!((v.samples, v.zeros, v.zero_run), (7040, 7037, 4469));
        assert_eq!(v.repeat_frames, 2);
        // Matching a preceding partial prefix is not an extra frame.
        let constant = vec![-32768; MAX_SAMPLES];
        let v = Levels::measure(&encode(&constant)).unwrap();
        assert_eq!(
            (v.repeat_frames, v.rails, v.rms_floor, v.bias_abs),
            (86, 112000, 32768, 32768)
        );
        let v = Levels::measure(&vec![0; MAX_SAMPLES * 4]).unwrap();
        assert_eq!(
            (v.zeros, v.zero_run, v.repeat_frames, v.rms_floor),
            (112000, 112000, 0, 0)
        );
    }

    #[test]
    #[ignore = "cost of a full seven-second synthetic clip at the requested optimization level"]
    fn digital_levels_cost() {
        use std::{hint::black_box, time::Instant};

        let mut rng = 987_654_321_u32;
        let noise = (0..MAX_SAMPLES)
            .map(|_| {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (rng >> 16) as i16
            })
            .collect::<Vec<_>>();
        for (name, signal) in [
            ("silence", vec![0; MAX_SAMPLES]),
            ("constant", vec![i16::MIN; MAX_SAMPLES]),
            ("alternating", [0, i16::MAX].repeat(MAX_SAMPLES / 2)),
            ("noise", noise),
            (
                "gaps",
                (0..MAX_SAMPLES)
                    .map(|i| {
                        if (i / BLOCK_SAMPLES).is_multiple_of(2) {
                            512
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
        ] {
            let data = encode(&signal);
            let mut times = [0_u128; 201];
            for _ in 0..10 {
                black_box(Levels::measure(black_box(&data))).unwrap();
            }
            for t in &mut times {
                let start = Instant::now();
                let v = black_box(Levels::measure(black_box(&data))).unwrap();
                *t = start.elapsed().as_nanos();
                assert_eq!(v.samples as usize, MAX_SAMPLES);
            }
            times.sort_unstable();
            eprintln!(
                "{name} samples={MAX_SAMPLES} n=201 p50_ns={} p95_ns={} p99_ns={} bytes_per_trial={}",
                times[100],
                times[190],
                times[198],
                size_of::<Option<Levels>>()
            );
        }
    }
}

#[cfg(test)]
mod window_tests;
