//! Closed projection for one private row. Aggregate channel totals and the
//! live microphone path never pass through this decoder.
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Card {
    live_channel: u8,
    frames: u32,
    voice_frames: u32,
    background_frames: u32,
    power_ratio_db: [Option<f64>; 2],
    clipped_samples: [u32; 2],
    zero_frames: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    levels_dbfs: Option<Levels>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Levels {
    voice: [Option<f64>; 2],
    background: [Option<f64>; 2],
}

// Only omission is allowed for older or unmeasured clips. A struct decoder
// alone would also accept a positional array.
pub(super) fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Card>, D::Error> {
    let fields = serde_json::Map::deserialize(d)?;
    if fields.get("levels_dbfs").is_some_and(|v| !v.is_object()) {
        return Err(serde::de::Error::custom("invalid private channel levels"));
    }
    Card::deserialize(serde_json::Value::Object(fields))
        .map(Some)
        .map_err(|_| serde::de::Error::custom("invalid private channel comparison"))
}

struct Bounds {
    active: u32,
    min: u64,
    max: u64,
}

// A rounded level defines an interval of possible integer S16 energies.
// For each number of nonzero frames, bound the count of samples with
// |x| >= 32441. The remaining samples can contribute at most 32440² each.
fn bounds(frames: u32, zeros: u32, db: Option<f64>) -> Vec<Bounds> {
    let Some(db) = db else {
        return vec![Bounds {
            active: 0,
            min: 0,
            max: 0,
        }];
    };
    if frames == 0 || !db.is_finite() || db > 0.0 || (db * 10.).fract() != 0.0 {
        return vec![];
    }
    const FULL: u64 = 32_768 * 32_768;
    const NEAR: u64 = 32_441 * 32_441;
    const BELOW: u64 = 32_440 * 32_440;
    let scale = f64::from(frames) * 1280.0 * FULL as f64;
    let low = (scale * 10.0_f64.powf((db - 0.05) / 10.0)).ceil() as u64;
    let high = (scale * 10.0_f64.powf((db + 0.05) / 10.0))
        .min(scale)
        .floor() as u64;
    if low > high {
        return vec![];
    }
    (frames.saturating_sub(zeros).max(1)..=frames)
        .filter_map(|active| {
            let samples = u64::from(active) * 1280;
            let min = low.saturating_sub(samples * BELOW).div_ceil(FULL - BELOW);
            // Each nonzero frame without a near-limit sample still needs
            // at least one unit of energy.
            let max = samples
                .min(high / NEAR)
                .min(high.checked_sub(u64::from(active))? / (NEAR - 1));
            (min <= max).then_some(Bounds { active, min, max })
        })
        .collect()
}

impl Levels {
    fn valid(&self, card: &Card, i: usize) -> bool {
        match (self.voice[i], self.background[i], card.power_ratio_db[i]) {
            (Some(v), Some(b), Some(r)) if (v - b - r).abs() <= 0.100001 => {}
            (None, _, None) | (_, None, None) => {}
            _ => return false,
        }
        let zeros = card.zero_frames[i];
        let active = card.frames - zeros;
        let other = card.frames - card.voice_frames - card.background_frames;
        let near = u64::from(card.clipped_samples[i]);
        let voice = bounds(card.voice_frames, zeros, self.voice[i]);
        let background = bounds(card.background_frames, zeros, self.background[i]);
        // Both classes draw from the same counters. Intermediate frames
        // can absorb leftover samples only if those frames are nonzero.
        voice.iter().any(|v| {
            background.iter().any(|b| {
                let Some(left) = active.checked_sub(v.active + b.active) else {
                    return false;
                };
                left <= other
                    && (v.min + b.min..=v.max + b.max + u64::from(left) * 1280).contains(&near)
            })
        })
    }
}

impl Card {
    pub(super) fn valid(&self, duration_ms: u32) -> bool {
        let (n, v, b) = (self.frames, self.voice_frames, self.background_frames);
        if self.live_channel > 1
            || !(1..=150).contains(&n)
            || n * 80 != duration_ms
            || v > n
            || b > n - v
        {
            return false;
        }
        (0..2).all(|i| {
            let (zeros, clipped) = (self.zero_frames[i], self.clipped_samples[i]);
            if zeros > n
                || clipped > (n - zeros) * 1280
                || self
                    .levels_dbfs
                    .as_ref()
                    .is_some_and(|levels| !levels.valid(self, i))
            {
                return false;
            }
            let Some(db) = self.power_ratio_db[i] else {
                // Unless one class could have been entirely zero, both
                // energies must have been positive.
                return v.min(b) <= zeros;
            };
            // The numerator cannot exceed full-scale S16. Each nonzero
            // denominator frame contributes at least one unit of energy.
            // Account for any clipped samples that cannot fit outside it.
            let bound = |frames: u32| {
                let saturated = clipped.saturating_sub((n - frames) * 1280);
                let least = u64::from(frames.saturating_sub(zeros).max(1))
                    .max(u64::from(saturated) * 32_441 * 32_441);
                10.0 * (1280.0 * 32768.0_f64.powi(2) * f64::from(frames) / least as f64).log10()
                    + 0.05
            };
            v > 0
                && b > 0
                && n - zeros >= 2
                && db.is_finite()
                && (db * 10.).fract() == 0.
                && db >= -bound(v)
                && db <= bound(b)
        })
    }
}
