//! AM1, private ambient routing. No samples, inferred words or identifiers.
//! A detector observation precedes routing in the hot loop. Use the decision
//! on the next measured frame, and only across uninterrupted evidence. This
//! keeps grants, block boundaries and the existing non-blocking lock together.
use crate::runtime::AmbientStep;
use nexa_proto::v1::PrivateAmbientCoverage;

// A short segment always ended on its eighth quiet frame: even nine
// votes each followed by seven negatives cannot fill the 150-frame cap.
// Only the next four idle rejections can therefore precede its partner.
struct Short {
    votes: u8,
    extra_quiet: u8,
}

#[derive(Default)]
pub(super) struct Tracker {
    pub(super) totals: PrivateAmbientCoverage,
    contiguous: bool,
    open: bool,
    short: Option<Short>,
}

impl Tracker {
    pub(super) fn gap(&mut self) {
        // Account for a pending opening only at the next measured frame.
        // A revoked grant or new horizon erases the whole tracker first.
        self.contiguous = false;
        self.short = None;
    }

    pub(super) fn observe(&mut self, previous: Option<AmbientStep>) {
        let witnessed = std::mem::replace(&mut self.contiguous, true);
        // Keep a candidate only across the permitted idle gap and one
        // witnessed segment. Missing steps and all other routes break it.
        let short = self.short.take();
        let t = &mut self.totals;
        let count = |counter: &mut u64| *counter = counter.saturating_add(1);
        let Some(step) = previous.filter(|_| witnessed) else {
            count(&mut t.unknown);
            if std::mem::take(&mut self.open) {
                count(&mut t.censored);
            }
            return;
        };
        // The open flag is a witness to an observed start, not a copy of the
        // recorder. A segment already open on entry has no counted terminal.
        match step {
            AmbientStep::Ongoing => {
                if self.open {
                    self.short = short;
                }
                count(&mut t.ongoing);
                return;
            }
            AmbientStep::TooShort { votes } => {
                count(&mut t.ongoing);
                if std::mem::take(&mut self.open) {
                    count(&mut t.too_short);
                    if votes >= 7 {
                        count(&mut t.near_minimum);
                    }
                    if let Ok(votes @ 1..=9) = u8::try_from(votes) {
                        if short.is_some_and(|first| first.votes + votes >= 10) {
                            count(&mut t.bridgeable_pairs);
                        } else {
                            // A missed pair leaves the later short as the
                            // next candidate. A match spends both closures.
                            self.short = Some(Short {
                                votes,
                                extra_quiet: 0,
                            });
                        }
                    }
                }
                return;
            }
            AmbientStep::Published | AmbientStep::Unsent => {
                count(&mut t.ongoing);
                if std::mem::take(&mut self.open) {
                    count(if matches!(step, AmbientStep::Published) {
                        &mut t.published
                    } else {
                        &mut t.unsent
                    });
                }
                return;
            }
            AmbientStep::Excluded => count(&mut t.excluded),
            AmbientStep::Cooldown { voiced } => {
                count(&mut t.cooldown);
                if voiced {
                    count(&mut t.cooldown_voice);
                }
            }
            AmbientStep::VadRejected => count(&mut t.vad_rejected),
            AmbientStep::LevelRejected => count(&mut t.level_rejected),
            AmbientStep::Opened => count(&mut t.opened),
        }
        if self.open {
            count(&mut t.interrupted);
        } else if let Some(mut first) = short {
            match step {
                AmbientStep::Opened => self.short = Some(first),
                AmbientStep::VadRejected | AmbientStep::LevelRejected if first.extra_quiet < 4 => {
                    first.extra_quiet += 1;
                    self.short = Some(first);
                }
                _ => {}
            }
        }
        self.open = matches!(step, AmbientStep::Opened);
    }
}

#[cfg(test)]
mod tests;
