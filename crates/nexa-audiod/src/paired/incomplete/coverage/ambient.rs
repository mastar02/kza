//! AM1, private ambient routing. No samples, inferred words or identifiers.
//! A detector observation precedes routing in the hot loop. Use the decision
//! on the next measured frame, and only across uninterrupted evidence. This
//! keeps grants, block boundaries and the existing non-blocking lock together.
use crate::runtime::AmbientStep;
use nexa_proto::v1::PrivateAmbientCoverage;

#[derive(Default)]
pub(super) struct Tracker {
    pub(super) totals: PrivateAmbientCoverage,
    contiguous: bool,
    open: bool,
}

impl Tracker {
    pub(super) fn gap(&mut self) {
        // Account for a pending opening only at the next measured frame.
        // A revoked grant or new horizon erases the whole tracker first.
        self.contiguous = false;
    }

    pub(super) fn observe(&mut self, previous: Option<AmbientStep>) {
        let witnessed = std::mem::replace(&mut self.contiguous, true);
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
                count(&mut t.ongoing);
                return;
            }
            AmbientStep::TooShort { near } => {
                count(&mut t.ongoing);
                if std::mem::take(&mut self.open) {
                    count(&mut t.too_short);
                    if near {
                        count(&mut t.near_minimum);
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
        }
        self.open = matches!(step, AmbientStep::Opened);
    }
}

#[cfg(test)]
mod tests;
