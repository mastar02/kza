//! Bounded, optional activity measures for one private signal rendering.
//! No live detector decisions, frame scores or carry-over between crops.
use super::Levels;
use nexa_proto::v1::{TrialVoice, TrialVoiceBounds};
use serde_json::{Value, json};
use std::num::NonZeroU8;

#[derive(serde::Serialize)]
pub(super) struct Activity {
    frames: NonZeroU8,
    voiced: u8,
    strong: u8,
    longest: u8,
    // Only the negotiated private projection may add this extension.
    #[serde(skip)]
    bounds: Option<Bounds>,
}

#[derive(serde::Serialize)]
struct Bounds {
    first: u8,
    last: u8,
    first_strong: u8,
    last_strong: u8,
}

impl Bounds {
    fn width(first: u32, last: u32, count: u32, frames: u32) -> Option<u32> {
        if count == 0 {
            return (first == 0 && last == 0).then_some(0);
        }
        if first == 0 || first > last || last > frames || (first == last) != (count == 1) {
            return None;
        }
        let width = last - first + 1;
        (width >= count).then_some(width)
    }

    // The counters and frame count have already passed the AC4 checks.
    fn checked(
        b: &TrialVoiceBounds,
        frames: u32,
        voiced: u32,
        strong: u32,
        longest: u32,
    ) -> Option<Self> {
        let (first, last) = (b.first?, b.last?);
        let (start, end) = (b.first_strong?, b.last_strong?);
        Self::width(first, last, voiced, frames)?;
        let width = Self::width(start, end, strong, frames)?;
        if strong > 0 {
            // Each outer voice endpoint uses a distinct non-strong positive.
            // Inside the strong span every gap needs at least one frame.
            let outer = u32::from(first < start) + u32::from(last > end);
            if start < first
                || end > last
                || voiced - strong < outer
                || strong > longest * (width - strong + 1)
                || (longest == strong) != (width == strong)
            {
                return None;
            }
        }
        Some(Self {
            first: first.try_into().ok()?,
            last: last.try_into().ok()?,
            first_strong: start.try_into().ok()?,
            last_strong: end.try_into().ok()?,
        })
    }
}

impl Activity {
    // Only a sustained, checked neutral observation can set the common
    // interval. It includes all voiced frames, including weak edges and
    // intervening gaps, not just the longest run.
    pub(super) fn anchor(&self) -> Option<(u8, u8)> {
        let bounds = self.bounds.as_ref()?;
        (self.longest >= 3).then_some((bounds.first, bounds.last))
    }

    pub(super) fn trial_signal(&self) -> &'static str {
        if self.voiced == 0 {
            "quiet"
        } else if self.longest < 3 {
            "brief"
        } else {
            "sustained"
        }
    }

    pub(super) fn card(&self, include_bounds: bool) -> Value {
        let mut card = json!(self);
        if include_bounds && let Some(bounds) = &self.bounds {
            card["bounds"] = json!(bounds);
        }
        card
    }

    pub(super) fn checked(v: &TrialVoice, levels: &Levels) -> Option<Self> {
        let (frames, voiced, strong, longest) = (v.frames?, v.voiced?, v.strong?, v.longest?);
        if v.recipe != "silero80-v1"
            || !(1..=87).contains(&frames)
            || frames != levels.samples / 1280
            || voiced > frames
            || strong > voiced
            || longest > strong
            // Every gap between runs needs at least one non-strong frame.
            || strong > longest * (frames - strong + 1)
            || !levels.permits_strong(strong)
        {
            return None;
        }
        Some(Self {
            frames: NonZeroU8::new(frames.try_into().ok()?)?,
            voiced: voiced.try_into().ok()?,
            strong: strong.try_into().ok()?,
            longest: longest.try_into().ok()?,
            bounds: v
                .bounds
                .as_ref()
                .and_then(|b| Bounds::checked(b, frames, voiced, strong, longest)),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    mod bounds;

    use super::*;

    fn levels(value: i16, n: usize) -> Levels {
        Levels::measure(&(f32::from(value) / 32768.).to_le_bytes().repeat(n)).unwrap()
    }

    fn trial() -> TrialVoice {
        TrialVoice {
            recipe: "silero80-v1".into(),
            frames: Some(6),
            voiced: Some(5),
            strong: Some(4),
            longest: Some(2),
            bounds: None,
        }
    }

    #[test]
    fn trial_voice_requires_all_counters_and_a_feasible_run() {
        let good = levels(197, 6 * 1280 + 1279);
        assert!(Activity::checked(&trial(), &good).is_some());
        for bad in [
            TrialVoice {
                recipe: "silero80-v2".into(),
                ..trial()
            },
            TrialVoice {
                frames: None,
                ..trial()
            },
            TrialVoice {
                voiced: None,
                ..trial()
            },
            TrialVoice {
                strong: None,
                ..trial()
            },
            TrialVoice {
                longest: None,
                ..trial()
            },
            TrialVoice {
                frames: Some(7),
                ..trial()
            },
            TrialVoice {
                voiced: Some(7),
                ..trial()
            },
            TrialVoice {
                strong: Some(6),
                ..trial()
            },
            TrialVoice {
                longest: Some(5),
                ..trial()
            },
            TrialVoice {
                longest: Some(1),
                ..trial()
            },
            TrialVoice {
                longest: Some(0),
                ..trial()
            },
            TrialVoice {
                strong: Some(0),
                ..trial()
            },
            TrialVoice {
                frames: Some(u32::MAX),
                ..trial()
            },
            TrialVoice {
                strong: Some(u32::MAX),
                ..trial()
            },
            TrialVoice {
                longest: Some(u32::MAX),
                ..trial()
            },
        ] {
            assert!(Activity::checked(&bad, &good).is_none());
        }
    }

    #[test]
    fn trial_voice_binds_peak_nonzero_samples_and_full_frames() {
        assert!(Activity::checked(&trial(), &levels(196, 6 * 1280)).is_none());
        assert!(Activity::checked(&trial(), &levels(197, 6 * 1280 - 1)).is_none());
        let mut impulse = vec![0; 6 * 1280 * 4];
        impulse[..4].copy_from_slice(&(-1f32).to_le_bytes());
        assert!(Activity::checked(&trial(), &Levels::measure(&impulse).unwrap()).is_none());
        let quiet = TrialVoice {
            frames: Some(87),
            voiced: Some(0),
            strong: Some(0),
            longest: Some(0),
            ..trial()
        };
        assert!(Activity::checked(&quiet, &levels(0, 112_000)).is_some());
        assert!(
            Activity::checked(
                &TrialVoice {
                    frames: Some(0),
                    ..quiet
                },
                &levels(0, 1279)
            )
            .is_none()
        );
    }
}
