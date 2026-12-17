//! HF18 and HF20. Coarse, short-lived evidence for the already selected 25 pairs.
//! The live Silero state is continuous. The peer is evaluated from a reset.
//! Never infer that either channel contains a request from the VAD alone.
use super::Band;
use nexa_proto::v1::{
    PrivateChannelFloor, PrivateResetCell, PrivateResetMatch, PrivateResetPairs, PrivateVoiceMatch,
    PrivateVoicePairs,
};

const BITS: u32 = (1 << super::LEN) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::paired::incomplete::coverage) enum Activity {
    Quiet,
    Brief,
    Sustained,
}

#[derive(Default)]
pub(super) struct Recent {
    // Bit zero corresponds to the current observation. Keep one extra
    // bit because a mixed window excludes its transition witness.
    valid: u32,
    peaks: u32,
}

impl Recent {
    pub(super) fn push(&mut self, voiced: Option<bool>) {
        const KEEP: u32 = (BITS << 1) | 1;
        self.valid = ((self.valid << 1) & KEEP) | u32::from(voiced.is_some());
        self.peaks = ((self.peaks << 1) & KEEP) | u32::from(voiced == Some(true));
    }

    pub(super) fn activity(&self, band: Band) -> Option<Activity> {
        let shift = u32::from(band == Band::Mixed);
        if ((self.valid >> shift) & BITS) != BITS {
            return None;
        }
        let active = (self.peaks >> shift) & BITS;
        Some(if active == 0 {
            Activity::Quiet
        } else if active & (active >> 1) & (active >> 2) != 0 {
            Activity::Sustained
        } else {
            Activity::Brief
        })
    }
}

pub(super) fn empty() -> PrivateVoicePairs {
    let zero = Some(PrivateVoiceMatch::default());
    PrivateVoicePairs {
        early: zero,
        sustained: zero,
        soft: zero,
        mixed: zero,
    }
}

pub(super) fn empty_resets() -> PrivateResetPairs {
    let zero = Some(PrivateResetCell::default());
    let rows = Some(PrivateResetMatch {
        quiet: zero,
        brief: zero,
        sustained: zero,
    });
    PrivateResetPairs {
        early: rows,
        sustained: rows,
        soft: rows,
    }
}

impl Activity {
    pub(in crate::paired::incomplete::coverage) fn update(
        self,
        totals: &mut PrivateChannelFloor,
        band: Band,
        peer: bool,
    ) {
        let Some(all) = &mut totals.voice_pairs else {
            return;
        };
        let counts = match band {
            Band::Early => &mut all.early,
            Band::Sustained => &mut all.sustained,
            Band::Soft => &mut all.soft,
            Band::Mixed => &mut all.mixed,
        };
        let Some(counts) = counts else {
            totals.voice_pairs = None;
            totals.reset_pairs = None;
            return;
        };
        // The caller just counted the peer assessment under the same
        // meter lock. Counters can increase at most once per assessment.
        counts.known += 1;
        counts.peer_known += u64::from(peer);
        match self {
            Self::Quiet => {
                counts.quiet += 1;
                counts.peer_quiet += u64::from(peer);
            }
            Self::Sustained => {
                counts.sustained += 1;
                counts.both += u64::from(peer);
            }
            Self::Brief => (),
        }
    }

    // The worker delivers at most one reset for this assessment. A missing
    // or late live read leaves the peer-only HF18 observation unchanged.
    pub(in crate::paired::incomplete::coverage) fn update_reset(
        self,
        totals: &mut PrivateChannelFloor,
        band: Band,
        peer: bool,
        active: bool,
    ) {
        if band != Band::Mixed && self.try_reset(totals, band, peer, active).is_none() {
            // Never resume a partial aggregate after a missing row or overflow.
            totals.reset_pairs = None;
        }
    }

    fn try_reset(
        self,
        totals: &mut PrivateChannelFloor,
        band: Band,
        peer: bool,
        active: bool,
    ) -> Option<()> {
        let live = totals.voice_pairs.as_ref()?;
        let reset = totals.reset_pairs.as_mut()?;
        let (prior, rows) = match band {
            Band::Early => (live.early.as_ref()?, reset.early.as_mut()?),
            Band::Sustained => (live.sustained.as_ref()?, reset.sustained.as_mut()?),
            Band::Soft => (live.soft.as_ref()?, reset.soft.as_mut()?),
            Band::Mixed => return Some(()),
        };
        let (n, positive, count) = match self {
            Self::Quiet => (prior.quiet, prior.peer_quiet, rows.quiet.as_mut()?),
            Self::Sustained => (prior.sustained, prior.both, rows.sustained.as_mut()?),
            Self::Brief => (
                prior
                    .known
                    .checked_sub(prior.quiet)?
                    .checked_sub(prior.sustained)?,
                prior
                    .peer_known
                    .checked_sub(prior.peer_quiet)?
                    .checked_sub(prior.both)?,
                rows.brief.as_mut()?,
            ),
        };
        // A positive cannot consume an unpaired negative, or vice versa.
        let column = |n: u64, p| if peer { Some(p) } else { n.checked_sub(p) };
        if column(count.known, count.peer_known)? >= column(n, positive)? {
            return Some(());
        }
        *count = PrivateResetCell {
            known: count.known.checked_add(1)?,
            peer_known: count.peer_known.checked_add(u64::from(peer))?,
            active: count.active.checked_add(u64::from(active))?,
            both: count.both.checked_add(u64::from(active && peer))?,
        };
        Some(())
    }
}

#[cfg(test)]
mod reset_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(window: &[Option<bool>]) -> Option<Activity> {
        if window.len() != super::super::LEN || window.contains(&None) {
            return None;
        }
        Some(if window.windows(3).any(|run| run == [Some(true); 3]) {
            Activity::Sustained
        } else if window.contains(&Some(true)) {
            Activity::Brief
        } else {
            Activity::Quiet
        })
    }

    #[test]
    fn classify_every_boundary_without_inheriting_the_previous_frame_or_witness() {
        for start in 0..=27 {
            for length in 0..=5 {
                for unknown in 0..=29 {
                    let mut history = Vec::new();
                    let mut recent = Recent::default();
                    for i in 0usize..29 {
                        let observation =
                            (i != unknown).then_some((start..start + length).contains(&i));
                        recent.push(observation);
                        history.push(observation);
                        let width = super::super::LEN;
                        let now = &history[history.len().saturating_sub(width)..];
                        let prior = &history[i.saturating_sub(width)..i];
                        assert_eq!(recent.activity(Band::Soft), reference(now));
                        assert_eq!(recent.activity(Band::Mixed), reference(prior));
                    }
                }
            }
        }
    }

    #[test]
    fn interleaved_peaks_are_not_a_sustained_cue() {
        let mut recent = Recent::default();
        for i in 0..100 {
            recent.push(Some(i % 3 != 0));
            if i >= 25 {
                assert_eq!(recent.activity(Band::Early), Some(Activity::Brief));
                assert_eq!(recent.activity(Band::Mixed), Some(Activity::Brief));
            }
        }
    }

    #[test]
    fn every_cell_is_disjoint_from_other_bands_and_unknown_does_not_mean_quiet() {
        let mut floor = PrivateChannelFloor {
            voice_pairs: Some(empty()),
            ..Default::default()
        };
        for active in [Activity::Quiet, Activity::Brief, Activity::Sustained] {
            for peer in [true, false] {
                active.update(&mut floor, Band::Mixed, peer);
            }
        }
        let mut expected = empty();
        expected.mixed = Some(PrivateVoiceMatch {
            known: 6,
            quiet: 2,
            sustained: 2,
            peer_known: 3,
            peer_quiet: 1,
            both: 1,
        });
        assert_eq!(floor.voice_pairs, Some(expected));
    }
}
