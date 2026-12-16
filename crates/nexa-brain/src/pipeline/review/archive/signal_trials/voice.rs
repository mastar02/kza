//! Bounded, optional activity measures for one private signal rendering.
//! No live detector decisions, frame scores or carry-over between crops.
use super::{Levels, Replay};
use nexa_proto::v1::TrialVoice;
use std::num::NonZeroU8;

#[derive(serde::Serialize)]
pub(super) struct Activity {
    frames: NonZeroU8,
    voiced: u8,
    strong: u8,
    longest: u8,
}

// The old optional replay (two f32, two u32, discriminant) used 20 bytes.
const _: () = assert!(size_of::<Option<Replay>>() + size_of::<Option<Activity>>() <= 20);

impl Activity {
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
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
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
