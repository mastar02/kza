//! Counts of actual primary starts, not raw threshold crossings. No signal,
//! capture identifier or per-request outcome is retained after observation.
use super::PrimaryStep;
use crate::endpoint::EndpointDecision;
use nexa_proto::v1::PrivateWakeStarts;

#[cfg(test)]
mod tests;

const WINDOW: u8 = 15;

#[derive(Default)]
pub(super) struct Meter {
    seen: u8,
    low: u8,
    pending: Option<bool>,
    pub(super) totals: PrivateWakeStarts,
}

impl Meter {
    pub(super) fn interrupt(&mut self) {
        self.seen = 0;
        self.low = 0;
        self.pending = None;
    }

    pub(super) fn observe(&mut self, primary: bool, step: PrimaryStep, low: bool) {
        let in_capture = matches!(step, PrimaryStep::Capture(_));
        self.seen = (self.seen + 1).min(WINDOW);
        self.low = if !in_capture && low {
            (self.low + 1).min(WINDOW)
        } else {
            0
        };
        let counts = &mut self.totals;
        let (all, subset, quiet) = match step {
            PrimaryStep::Idle => {
                self.pending = None;
                return;
            }
            PrimaryStep::Started => {
                let classified = primary && self.seen == WINDOW;
                self.pending = classified.then_some(self.low == WINDOW);
                let Some(quiet) = self.pending else { return };
                (&mut counts.observed, &mut counts.quiet_observed, quiet)
            }
            PrimaryStep::Capture(outcome) => {
                let (all, subset) = match outcome {
                    EndpointDecision::Listening => return,
                    EndpointDecision::Complete => {
                        (&mut counts.completed, &mut counts.quiet_completed)
                    }
                    EndpointDecision::NoSpeech => {
                        (&mut counts.no_speech, &mut counts.quiet_no_speech)
                    }
                    EndpointDecision::IncompleteAtMax => {
                        (&mut counts.incomplete, &mut counts.quiet_incomplete)
                    }
                };
                let Some(quiet) = self.pending.take() else {
                    return;
                };
                (all, subset, quiet)
            }
        };
        *all = all.saturating_add(1);
        if quiet {
            *subset = subset.saturating_add(1);
        }
    }
}
