//! A single synchronous measurement on the private worker. Both plaintexts
//! stay here, scoped to the authenticated attempt, and are wiped on all exits.

use super::{Archive, Attachment, OTHER, PairMeasurement, Part, Segment, Series, Ticket, replay};
use crate::pipeline::review::ACTIVE_RPC;
use nexa_proto::v1::{TranscribeResponse, UtteranceKind};
use tokio::time::Instant;
use zeroize::Zeroizing;

pub(super) fn samples(row: &Segment) -> Option<u32> {
    if row.kind != super::super::Source::Published(UtteranceKind::Command)
        || !matches!(row.origin, "direct" | "ambiguous")
        || row.session.is_some()
        || row.continuation
        || row.interrupted
        || !(80..=6960).contains(&row.duration_ms)
        || !row.duration_ms.is_multiple_of(80)
    {
        return None;
    }
    let n = row.channels.as_ref()?.samples();
    (n == row.duration_ms * 16).then_some(n)
}

impl Series {
    fn measured(&self, slot: usize, n: u32) -> bool {
        self.views[slot]
            .as_ref()
            .is_some_and(|v| v.replay.is_some() && v.levels.is_some_and(|stats| stats.samples == n))
    }

    pub(super) fn both_measured(&self, n: u32) -> bool {
        self.measured(0, n) && self.measured(OTHER, n)
    }
}

impl Ticket {
    pub(in crate::pipeline::review) fn pair_candidate(self) -> bool {
        self.slot == OTHER && self.levels.is_some() && self.pair.is_none()
    }
}

pub(in crate::pipeline::review) struct PairScan {
    ticket: Ticket,
    live: Zeroizing<Vec<u8>>,
    other: Zeroizing<Vec<u8>>,
}

impl PairScan {
    pub(in crate::pipeline::review) fn measure(mut self) -> Option<Ticket> {
        self.ticket.pair = Some(PairMeasurement::measure(&self.live, &self.other)?);
        Some(self.ticket)
    }
}

impl Archive {
    // Open only for an already completed replay. Never schedule another
    // signal or fetch, and leave this slot untouched if either source fails.
    pub(in crate::pipeline::review) fn open_signal_pair(
        &self,
        id: u64,
        ticket: Ticket,
        response: &TranscribeResponse,
        now: u64,
    ) -> Option<PairScan> {
        if !ticket.pair_candidate() {
            return None;
        }
        let row = self.rows.iter().find(|r| r.index == id)?;
        let sources = row.signals.as_ref()?;
        let n = samples(row)?;
        if row.until <= now.saturating_add(ACTIVE_RPC.as_millis() as u64)
            || row.deadline <= Instant::now() + ACTIVE_RPC
            || !ticket.current(id, sources.views[OTHER].as_ref()?)
            || !sources.measured(0, n)
            || ticket.levels?.samples != n
        {
            return None;
        }
        replay(response, row.duration_ms)?;
        let Attachment::Sealed { audio, pcm_bytes } = &sources.other else {
            return None;
        };
        if *pcm_bytes != n as usize * 2 {
            return None;
        }
        let live = self
            .audio_format
            .open(&self.cipher, id, row.room, &row.audio)?;
        let other = self.cipher.open(id, row.room, Part::OtherAudio, audio)?;
        if live.len() != n as usize * 4 || other.len() != *pcm_bytes {
            return None;
        }
        Some(PairScan {
            ticket,
            live,
            other,
        })
    }
}
