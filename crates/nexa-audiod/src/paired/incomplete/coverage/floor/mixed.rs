//! HF16. Only metadata from the unspent suffix of the two private bands.
//! No PCM, model, worker or queue. Access to encrypted data still requires
//! the existing registration, lease and deadline checks in coverage::peer.

use super::{FRAME_SAMPLES, Frame, LEN, PrivateChannelFloor, Totals};

#[derive(Default)]
pub(super) struct Edge {
    suffix: [Frame; LEN],
    next: usize,
    held: usize,
}

impl Edge {
    pub(super) fn clear(&mut self) {
        self.suffix[..self.held].fill(Frame::default());
        self.held = 0;
        self.next = 0;
    }

    fn previous(&self, witness: Frame) -> Option<Totals> {
        let (head, tail) = self.suffix.split_at(self.next);
        tail.iter()
            .chain(head)
            .try_fold(Totals::default(), |t, &frame| {
                t.append(frame, FRAME_SAMPLES)
            })?
            .witnessed_by(witness)
    }

    pub(super) fn observe(
        &mut self,
        totals: &mut PrivateChannelFloor,
        frame: Frame,
        first_in_band: bool,
    ) -> Option<Totals> {
        let counts = totals.mixed_voice.as_mut()?;
        // A homogeneous group of LEN would already have consumed its
        // suffix. Since every discontinuity also clears it, a full suffix
        // here necessarily contains *both* bands. Never include the witness.
        let mut closed = None;
        if first_in_band && self.held == LEN {
            closed = self.previous(frame);
            self.clear();
            if closed.is_none() {
                // Inconsistent channel or generation. Never resume a partial
                // series, and leave all unrelated measurements intact.
                totals.mixed_voice = None;
                return None;
            }
            counts.opportunities = counts.opportunities.saturating_add(1);
        }
        self.suffix[self.next] = frame;
        self.next = (self.next + 1) % LEN;
        self.held = (self.held + 1).min(LEN);
        closed
    }
}
