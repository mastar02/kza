//! AC1 compares the timing of RMS envelopes. AC2 retains a compact
//! diagnostic in the existing attachment. Neither identifies speech.

use super::super::NEAR_FULL;
use super::{FRAME_BYTES, HALF, MAX_SAMPLES, PairWindows, powers};
use serde::Serialize;
use zeroize::Zeroizing;

const LIMIT: usize = 12;
const GUARD: usize = LIMIT + 1;
const STRONG: f64 = 0.93;
const MARGIN: f64 = 0.05;
const PERIODIC: f64 = 0.90;

// Separate the two serializable views. The attachment itself cannot be
// serialized, and a missing contrast is distinct from a measured zero lag.
#[derive(Clone, Copy)]
pub(in crate::pipeline::review::archive) struct PairMeasurement {
    windows: PairWindows,
    envelope: Envelope,
}

#[derive(Clone, Copy, Serialize)]
pub(in crate::pipeline::review::archive) struct Envelope {
    strong_at_zero: u8,
    confident_halves: u8,
    contrast: Option<Counts>,
}

#[derive(Clone, Copy, Serialize)]
struct Counts {
    ticks_10ms: i8,
    live_zero: u16,
    live_corrected: u16,
    other_zero: u16,
    other_corrected: u16,
}

const _: () = assert!(size_of::<Envelope>() <= 14);
const _: () = assert!(size_of::<PairMeasurement>() <= 38);
// Two phases of 20 ms blocks. At most one window per 10 ms step.
const _: () = assert!(2 * (MAX_SAMPLES / (2 * HALF)) <= u16::MAX as usize);

impl PairMeasurement {
    pub(in crate::pipeline::review::archive) fn measure(live: &[u8], other: &[u8]) -> Option<Self> {
        let windows = PairWindows::measure(live, other)?;
        let assessment = assess(live, other)?;
        let envelope = Envelope {
            strong_at_zero: assessment.strong_at_zero,
            confident_halves: assessment.confident_halves,
            contrast: assessment.contrast.map(Counts::from),
        };
        Some(Self { windows, envelope })
    }

    pub(in crate::pipeline::review::archive) fn parts(&self) -> (&PairWindows, &Envelope) {
        (&self.windows, &self.envelope)
    }
}

impl From<Contrast> for Counts {
    fn from(c: Contrast) -> Self {
        // Only AC2 sums the two overlapping 20 ms phases on AC1's common
        // support. These are quiet/strong window counts, not independent
        // events, gap counts or elapsed durations. PW1 keeps both phases.
        let totals = |p: PairWindows| {
            (
                p.aligned.live_quiet_other_strong + p.shifted.live_quiet_other_strong,
                p.aligned.other_quiet_live_strong + p.shifted.other_quiet_live_strong,
            )
        };
        let (live_zero, other_zero) = totals(c.zero);
        let (live_corrected, other_corrected) = totals(c.corrected);
        Self {
            ticks_10ms: c.ticks_10ms,
            live_zero,
            live_corrected,
            other_zero,
            other_corrected,
        }
    }
}

#[derive(Default)]
struct Assessment {
    strong_at_zero: u8,
    confident_halves: u8,
    contrast: Option<Contrast>,
}

struct Contrast {
    // Positive when the other channel follows the live channel.
    ticks_10ms: i8,
    zero: PairWindows,
    corrected: PairWindows,
}

/// Invalid input returns None. An abstention has no contrast, even at zero.
fn assess(live: &[u8], other: &[u8]) -> Option<Assessment> {
    if live.is_empty()
        || live.len() > MAX_SAMPLES * 4
        || !live.len().is_multiple_of(FRAME_BYTES)
        || other.len() != live.len() / 2
    {
        return None;
    }
    // Local scratch only. Validate every sample, including the unused margins
    // and short clips, before allowing a well-formed abstention.
    let mut a = Zeroizing::new([0.0; MAX_SAMPLES / HALF]);
    let mut b = Zeroizing::new([0.0; MAX_SAMPLES / HALF]);
    let left = live.as_chunks::<{ HALF * 4 }>().0;
    let right = other.as_chunks::<{ HALF * 2 }>().0;
    for (i, (x, y)) in left.iter().zip(right).enumerate() {
        let [px, py] = powers(x, y)?;
        a[i] = (px as f64 / HALF as f64).sqrt();
        b[i] = (py as f64 / HALF as f64).sqrt();
    }
    if live.len() < 30 * FRAME_BYTES
        || live
            .as_chunks::<4>()
            .0
            .iter()
            .any(|&v| f32::from_le_bytes(v).abs() * 32768.0 >= NEAR_FULL as f32)
        || other
            .as_chunks::<2>()
            .0
            .iter()
            .any(|&v| u32::from(i16::from_le_bytes(v).unsigned_abs()) >= NEAR_FULL)
    {
        return Some(Assessment::default());
    }

    let (a, b) = (&a[..left.len()], &b[..right.len()]);
    let mut result = Assessment::default();
    let middle = a.len() / 2;
    let halves = [(&a[..middle], &b[..middle]), (&a[middle..], &b[middle..])];
    if !halves.iter().all(|&(x, y)| varied(x) && varied(y))
        || !aperiodic(a)
        || !aperiodic(b)
        || !halves.iter().all(|&(x, y)| aperiodic(x) && aperiodic(y))
    {
        return Some(result);
    }
    let mut votes = [None; 2];
    for (vote, (x, y)) in votes.iter_mut().zip(halves) {
        let at_zero = correlation(interior(x), interior(y));
        result.strong_at_zero += u8::from(at_zero.is_some_and(|r| r >= STRONG));
        if let Some(delay) = peak(x, y)
            && peak(y, x) == Some(-delay)
        {
            *vote = Some(delay);
            result.confident_halves += 1;
        }
    }
    if let [Some(delay), Some(second)] = votes
        && delay == second
    {
        // Removing 2*12 half blocks leaves a whole number of 80 ms frames.
        // Neither arm pads edges or sees a different section of the live side.
        let samples = (a.len() - 2 * LIMIT) * HALF;
        let start = LIMIT * HALF;
        let following = LIMIT.checked_add_signed(isize::from(delay))? * HALF;
        let live = &live[start * 4..(start + samples) * 4];
        let measure = |i: usize| PairWindows::measure(live, &other[i * 2..(i + samples) * 2]);
        result.contrast = Some(Contrast {
            ticks_10ms: delay,
            zero: measure(start)?,
            corrected: measure(following)?,
        });
    }
    Some(result)
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn varied(x: &[f64]) -> bool {
    if x.iter().filter(|&&v| v >= 512.0).count() < 20 {
        return false;
    }
    let avg = mean(x);
    let mut previous = None;
    let (mut low, mut high, mut falls, mut rises) = (0, 0, 0, 0);
    for &v in x {
        if v <= 0.5 * avg {
            low += 1;
            falls += i32::from(previous.replace(false) == Some(true));
        } else if v >= 1.25 * avg {
            high += 1;
            rises += i32::from(previous.replace(true) == Some(false));
        }
    }
    low >= 12 && high >= 12 && rises >= 4 && falls >= 4
}

fn correlation(x: &[f64], y: &[f64]) -> Option<f64> {
    debug_assert_eq!(x.len(), y.len());
    let (mx, my) = (mean(x), mean(y));
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    for (&v, &w) in x.iter().zip(y) {
        let (a, b) = (v - mx, w - my);
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    let norm = (xx * yy).sqrt();
    (norm > 0.0).then(|| xy / norm)
}

fn aperiodic(x: &[f64]) -> bool {
    (2..=x.len() / 2).all(|k| correlation(&x[..x.len() - k], &x[k..]).is_some_and(|r| r < PERIODIC))
}

fn interior(x: &[f64]) -> &[f64] {
    &x[GUARD..x.len() - GUARD]
}

fn peak(x: &[f64], y: &[f64]) -> Option<i8> {
    let span = interior(x);
    let (mut best, mut second) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut index = 0;
    for (i, compared) in y.windows(span.len()).enumerate() {
        let r = correlation(span, compared)?;
        if r > best {
            second = best;
            best = r;
            index = i;
        } else {
            second = second.max(r);
        }
    }
    if index == 0 || index == 2 * GUARD || best < STRONG || best - second < MARGIN {
        return None;
    }
    Some(index as i8 - GUARD as i8)
}

#[cfg(test)]
mod tests;
