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
