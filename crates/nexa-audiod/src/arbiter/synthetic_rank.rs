//! In-memory inspection of a synthetic election. No service or tracing sink.

use super::*;
use serde_json::{Value, json};

#[derive(Debug, Default)]
pub(super) struct Audit {
    frame: Option<usize>,
    events: Vec<Value>,
}

impl State {
    pub(super) fn record_rank(&mut self, event: &str, id: u64, closing: Option<f32>) {
        let Some(audit) = &mut self.audit else {
            return;
        };
        // Snapshot before the final RMS participates, or before a claim disappears.
        let active = self
            .claims
            .iter()
            .map(|c| {
                let level = |maxima: &RoomMaxima| {
                    maxima
                        .strongest_except(&c.room_id)
                        .map(|(peak, _)| peak.to_bits())
                };
                json!({
                    "id":c.id, "room":c.room_id, "won":c.won, "peers":c.peers,
                    "wake":c.wake_score.to_bits(), "peak":c.peak_rms.to_bits(),
                    "voice":c.sustained_voice.to_bits(), "veto":level(&c.rejected_peaks),
                    "prior_voice":level(&c.yielded_voices), "voiced_yields":c.voiced_yields,
                    "unvoiced_yields":c.unvoiced_yields, "rejections":c.observed_rejections,
                })
            })
            .collect::<Vec<_>>();
        audit.events.push(json!({
            "frame":audit.frame, "event":event, "id":id, "active":active,
            "closing":closing.map(f32::to_bits), "reserve":self.reserve.is_some(),
        }));
    }
}

impl WakeArbiter {
    /// Opt in for one synthetic replay only. The ordinary constructor has no audit.
    #[must_use]
    pub fn synthetic_rank_witness() -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                audit: Some(Audit::default()),
                ..State::default()
            })),
            simulate_group: false,
        }
    }

    /// The fixture calls this once at the barrier before releasing any room.
    pub fn synthetic_frame(&self, frame: usize) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(audit) = &mut state.audit {
            assert_eq!(audit.frame.map_or(0, |n| n + 1), frame);
            audit.frame = Some(frame);
        }
    }

    /// Drain only the explicitly instrumented synthetic election.
    #[must_use]
    pub fn synthetic_rank_events(&self) -> Vec<Value> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .audit
            .as_mut()
            .map_or_else(Vec::new, |a| std::mem::take(&mut a.events))
    }
}

/// Bounded state for four synthetic channels. Only the fixture owns a common clock.
#[derive(Debug)]
pub(super) struct Trial {
    slots: [String; 4],
    frame: Option<usize>,
    aborted: u8,
    identical: bool,
}

#[derive(Debug, Clone)]
pub(super) struct Entry {
    started: usize,
    slot: usize,
    identical: bool,
    tied: bool,
    loss_seen: Option<Instant>,
    live: Option<RoomMaxima>,
}

impl WakeArbiter {
    /// A fresh synthetic election. Slot order is independent of arrival order.
    #[must_use]
    pub fn synthetic_stable_rank(slots: [&str; 4]) -> Self {
        for (i, name) in slots.iter().enumerate() {
            assert!(!name.is_empty() && !slots[..i].contains(name));
        }
        let trial = Trial {
            slots: slots.map(str::to_owned),
            frame: None,
            aborted: 0,
            identical: true,
        };
        Self {
            state: Arc::new(Mutex::new(State {
                trial: Some(trial),
                ..State::default()
            })),
            simulate_group: false,
        }
    }

    /// Called before releasing the four synthetic reads for the same frame.
    /// No time bucketing or hidden polling. Even an empty frame expires the view.
    pub fn synthetic_rank_frame(&self, frame: usize, identical_pcm: bool) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(trial) = &mut state.trial else {
            return;
        };
        assert_eq!(trial.frame.map_or(0, |n| n + 1), frame);
        trial.frame = Some(frame);
        trial.aborted = 0;
        trial.identical &= identical_pcm;
        for claim in &mut state.claims {
            if let Some(e) = &mut claim.trial {
                e.live = None;
                e.identical &= identical_pcm;
            }
        }
    }
}

impl State {
    // Any change to the electorate restores the complete veto immediately.
    fn expire_peaks(&mut self) {
        for claim in &mut self.claims {
            if let Some(e) = &mut claim.trial {
                e.live = None;
            }
        }
    }

    pub(super) fn new_entry(&mut self, room: &str, now: Instant) -> Option<Box<Entry>> {
        let started = self.trial.as_ref()?.frame?;
        self.expire_peaks();
        let trial = self.trial.as_ref()?;
        let slot = trial
            .slots
            .iter()
            .position(|r| r == room)
            .unwrap_or_else(|| panic!("unexpected synthetic room"));
        // A stronger entrant may arrive a frame later and inherit too few
        // counted peers. Carry only the unresolved loss, not a tie among
        // weaker voices. Never renew a loss through repeated activations.
        let loss_seen = if trial.aborted & !(1 << slot) != 0 {
            Some(now)
        } else {
            self.claims
                .iter()
                .filter(|c| !c.won)
                .filter_map(|c| c.trial.as_ref()?.loss_seen)
                .max()
                .filter(|t| now.saturating_duration_since(*t) <= RETENTION_WINDOW)
        };
        Some(Box::new(Entry {
            started,
            slot,
            identical: trial.identical,
            tied: false,
            loss_seen,
            live: None,
        }))
    }

    pub(super) fn retire_entry(&mut self, lost: &Claim, exit: Exit) {
        if let (Some(trial), Some(entry)) = (&mut self.trial, &lost.trial) {
            if exit == Exit::Aborted && !lost.won {
                trial.aborted |= 1 << entry.slot;
            }
            self.expire_peaks();
        }
    }
}

impl Claim {
    pub(super) fn identical_input(&self) -> bool {
        self.trial.as_ref().is_some_and(|e| e.identical)
    }

    // Remember the potential order even when one last voiced frame is
    // outstanding. It is consulted only for equal, positive final levels.
    pub(super) fn retired_slot_order(&self, other: &Self) -> Option<bool> {
        if self.wake_score.total_cmp(&other.wake_score).is_ne() {
            return None;
        }
        self.slot_order(other).map(std::cmp::Ordering::is_gt)
    }

    fn slot_order(&self, other: &Self) -> Option<std::cmp::Ordering> {
        let a = self.trial.as_ref()?;
        let b = other.trial.as_ref()?;
        (a.identical && b.identical && a.started == b.started && a.slot != b.slot)
            .then(|| b.slot.cmp(&a.slot))
    }

    pub(super) fn same_frame_rank(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self.sustained_voice > 0. && self.sustained_voice == other.sustained_voice {
            self.slot_order(other)
        } else {
            None
        }
    }

    pub(super) fn note_tie(&mut self, other: &Self) {
        if self.wake_score == other.wake_score
            && self.same_frame_rank(other).is_some()
            && let Some(e) = &mut self.trial
        {
            e.tied = true;
        }
    }

    pub(super) fn note_live_peak(&mut self, other: &Self, live_peak: f32) {
        let Some(e) = &mut self.trial else { return };
        // Only an unvoiced yield in a multi-room election enters here.
        // Keep previous vetoes and the actual live peak. A closing RMS can
        // additionally include loud pre-roll inaccessible to this active peer.
        let same_start = other.trial.as_ref().is_some_and(|p| p.started == e.started);
        let level = if same_start && self.sustained_voice > 0. {
            live_peak
        } else {
            other.peak_rms
        };
        if level < other.peak_rms || e.live.is_some() {
            e.live
                .get_or_insert_with(|| self.rejected_peaks.clone())
                .record(&other.room_id, level);
        }
    }

    pub(super) fn frame_vetoes(&self) -> Option<&RoomMaxima> {
        self.trial.as_ref()?.live.as_ref()
    }

    pub(super) fn requires_uncertainty(&self) -> bool {
        self.trial
            .as_ref()
            .is_some_and(|e| e.tied || e.loss_seen.is_some() || e.live.is_some())
    }
}
