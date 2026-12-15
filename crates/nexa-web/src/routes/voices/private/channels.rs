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
}

// Only omission is allowed for older or unmeasured clips. A struct decoder
// alone would also accept a positional array.
pub(super) fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Card>, D::Error> {
    let fields = serde_json::Map::deserialize(d)?;
    Card::deserialize(serde_json::Value::Object(fields))
        .map(Some)
        .map_err(|_| serde::de::Error::custom("invalid private channel comparison"))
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
            if zeros > n || clipped > (n - zeros) * 1280 {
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
