//! Bounded runtime events and in-memory history for admitted turns.

use nexa_nlu::grammar::HomeClarification;
use nexa_proto::v1::{LiveEventKind, LiveRuntimeEvent};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};
use tokio::sync::broadcast;

const CAPACITY: usize = 128;
pub(crate) const ACOUSTIC_STATE_QUERY: &str = "acoustic_state_query";
pub(crate) const VERIFIED_MULTI_RATE: &str = "verified_multi_rate_wake";
pub(crate) const MULTI_RATE_QUERY: &str = "verified_multi_rate_query";
pub(crate) const WITHDRAWN_LIGHT_SWITCH: &str = "withdrawn_light_switch";
pub(crate) const REPAIRED_LIGHT_SWITCH: &str = "repaired_light_switch";
pub(crate) const ASK_EXPLICIT_ROOM: &str = "ask_explicit_room";
pub(crate) const WEAK_NAMED_FRAGMENT: &str = HomeClarification::LightVerb.code();
pub(crate) const MISSING_SCENE_NAME: &str = HomeClarification::SceneName.code();
pub(crate) const ASK_ROOM_PROMPT: &str = "Repetí mi nombre y el pedido con la habitación.";
pub(crate) const REPEAT_PROMPT: &str = "No entendí bien. Repetí mi nombre y el pedido.";
pub(crate) const NO_CHANGE_PROMPT: &str = "No hice cambios en la casa.";
pub(crate) const ROOM_VERB_PROMPT: &str =
    "No hice cambios. Repetí mi nombre, decí «encendé» y nombrá la habitación.";
pub(crate) const SCENE_NAME_PROMPT: &str = "¿Qué escena querés activar? Decí mi nombre y después pedime activar la escena con su nombre y la habitación.";

#[derive(Debug, Clone)]
pub struct Events {
    sender: broadcast::Sender<LiveRuntimeEvent>,
    history: Arc<Mutex<History>>,
}

#[derive(Debug, Default)]
struct History {
    recent_turns: VecDeque<LiveRuntimeEvent>,
    erased_turns: VecDeque<String>,
    counts: VoiceCounts,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VoiceCounts {
    pub connected: bool,
    pub stream_losses: u64,
    pub subscribe_failures: u64,
    pub admitted: u64,
    pub rejected: u64,
    pub unverified_wake: u64,
    pub multi_rate_admitted: u64,
    pub multi_rate_rejected: u64,
    pub multi_rate_disagreement: u64,
    pub failed: u64,
    pub queue_full: u64,
    pub expired_followups: u64,
    pub invalid: u64,
    pub duplicate_captures: u64,
    pub stale_captures: u64,
    pub wake_receipt_replied: u64,
    pub wake_receipt_unconfirmed: u64,
    pub wake_receipt_busy: u64,
}

/// Transport outcomes only. None establishes a release or permission to act.
#[derive(Debug, Clone, Copy)]
pub(crate) enum WakeReceipt {
    /// The RPC returned successfully, including a deliberate no-op.
    Replied,
    /// The RPC failed or timed out.
    Unconfirmed,
    /// No local slot was available to send the notice.
    Busy,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum AdmissionSkip {
    Invalid,
    Duplicate,
    Stale,
    ExpiredFollowup,
    QueueFull,
}

impl History {
    /// Never create a row from a late outcome after erasure or eviction.
    /// Return the room only for an action arriving after the turn's final UI event.
    fn patch(&mut self, turn: &str, patch: &Value) -> Option<&str> {
        let fields = patch.as_object()?;
        let record = self
            .recent_turns
            .iter_mut()
            .rev()
            .find(|e| e.conversation_id == turn)?;
        let mut payload = serde_json::from_str::<Value>(&record.payload_json).ok()?;
        let target = payload.as_object_mut()?;
        let late = fields.contains_key("executed_status")
            && (target.contains_key("playback_status")
                || target.get("status").is_some_and(|s| s == "failed"));
        if fields.contains_key("executed_status") {
            // Preserve each part of a compound request, as well as the legacy last action.
            let actions = target.entry("actions").or_insert_with(|| json!([]));
            if let Some(actions) = actions.as_array_mut()
                && actions.len() < 5
            {
                actions.push(json!({
                    "entity_id": fields.get("executed_entity"),
                    "operation": fields.get("executed_operation"),
                    "status": fields.get("executed_status"),
                    "detail": fields.get("executed_detail"),
                }));
            }
        }
        target.extend(fields.clone());
        record.payload_json = payload.to_string();
        late.then_some(&record.room_id)
    }
}

impl Default for Events {
    fn default() -> Self {
        Self {
            sender: broadcast::channel(CAPACITY).0,
            history: Arc::default(),
        }
    }
}

impl Events {
    pub fn publish(&self, kind: LiveEventKind, room: &str, turn: &str, now: u64, payload: Value) {
        let event = LiveRuntimeEvent {
            event_id: crate::id("evt"),
            kind: kind.into(),
            room_id: room.into(),
            conversation_id: turn.into(),
            payload_json: payload.to_string(),
            emitted_at_unix_ms: now,
        };
        // Serialize fences with events so no already-admitted turn update can overtake a fence.
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if kind == LiveEventKind::ErasureFence && !turn.is_empty() {
            history
                .recent_turns
                .retain(|record| record.conversation_id != turn);
            if !history.erased_turns.iter().any(|id| id == turn) {
                if history.erased_turns.len() == CAPACITY {
                    history.erased_turns.pop_front();
                }
                history.erased_turns.push_back(turn.to_owned());
            }
        } else {
            if history.erased_turns.iter().any(|id| id == turn) {
                return;
            }
            if kind == LiveEventKind::Turn
                && payload["kind"] == nexa_proto::v1::UtteranceKind::MultiRateWake.as_str_name()
            {
                let c = &mut history.counts;
                match payload["admitted"].as_bool() {
                    Some(true) => c.multi_rate_admitted = c.multi_rate_admitted.saturating_add(1),
                    Some(false) => {
                        c.multi_rate_rejected = c.multi_rate_rejected.saturating_add(1);
                        if payload["multi_rate_gate"] == "tokens_disagree" {
                            c.multi_rate_disagreement = c.multi_rate_disagreement.saturating_add(1);
                        }
                    }
                    None => (),
                }
            }
            match kind {
                LiveEventKind::Turn if payload["admitted"] == false => {
                    history.counts.rejected = history.counts.rejected.saturating_add(1);
                    if payload["reason"] == "unverified_wake" {
                        history.counts.unverified_wake =
                            history.counts.unverified_wake.saturating_add(1);
                    }
                }
                LiveEventKind::Turn if payload["status"] == "failed" => {
                    history.counts.failed = history.counts.failed.saturating_add(1);
                    history.patch(turn, &payload);
                }
                // A private status check or local notice contributes
                // a count, never a retained turn that could evict an action receipt.
                LiveEventKind::Turn
                    if matches!(
                        payload["reason"].as_str(),
                        Some(
                            ACOUSTIC_STATE_QUERY
                                | WITHDRAWN_LIGHT_SWITCH
                                | REPAIRED_LIGHT_SWITCH
                                | WEAK_NAMED_FRAGMENT
                                | MISSING_SCENE_NAME
                                | ASK_EXPLICIT_ROOM
                                | MULTI_RATE_QUERY
                        )
                    ) =>
                {
                    history.counts.admitted = history.counts.admitted.saturating_add(1);
                }
                LiveEventKind::Turn if !turn.is_empty() => {
                    if history
                        .recent_turns
                        .iter()
                        .any(|e| e.conversation_id == turn)
                    {
                        history.patch(turn, &payload);
                    } else {
                        if history.recent_turns.len() == CAPACITY {
                            history.recent_turns.pop_front();
                        }
                        history.counts.admitted = history.counts.admitted.saturating_add(1);
                        history.recent_turns.push_back(event.clone());
                    }
                }
                LiveEventKind::Tts if !turn.is_empty() => {
                    history.patch(turn, &json!({"playback_status": payload["status"]}));
                }
                _ => {}
            }
        }
        let _ = self.sender.send(event);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<LiveRuntimeEvent> {
        self.sender.subscribe()
    }

    /// Merge outcome fields (executed HA action, spoken reply) into an existing in-memory turn,
    /// respecting any recorded erasure fence for that conversation ID.
    pub fn update_turn(&self, turn: &str, patch: Value) {
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !history.erased_turns.iter().any(|id| id == turn)
            && let Some(room) = history.patch(turn, &patch)
            && let Some(now) = patch["executed_at_unix_ms"].as_u64()
        {
            // Invalidate the view without resending the transcript or admitting a new turn.
            let _ = self.sender.send(LiveRuntimeEvent {
                event_id: crate::id("evt"),
                kind: LiveEventKind::Turn.into(),
                room_id: room.to_owned(),
                conversation_id: turn.into(),
                payload_json: json!({"status":"action_recorded"}).to_string(),
                emitted_at_unix_ms: now,
            });
        }
    }

    pub(crate) fn voice_connection(&self, connected: bool) {
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counts = &mut history.counts;
        if !connected {
            let count = if counts.connected {
                &mut counts.stream_losses
            } else {
                &mut counts.subscribe_failures
            };
            *count = count.saturating_add(1);
        }
        counts.connected = connected;
    }

    pub(crate) fn skipped(&self, reason: AdmissionSkip) {
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = match reason {
            AdmissionSkip::Invalid => &mut history.counts.invalid,
            AdmissionSkip::Duplicate => &mut history.counts.duplicate_captures,
            AdmissionSkip::Stale => &mut history.counts.stale_captures,
            AdmissionSkip::ExpiredFollowup => &mut history.counts.expired_followups,
            AdmissionSkip::QueueFull => &mut history.counts.queue_full,
        };
        *count = count.saturating_add(1);
    }

    pub(crate) fn wake_receipt(&self, status: WakeReceipt) -> u64 {
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = match status {
            WakeReceipt::Replied => &mut history.counts.wake_receipt_replied,
            WakeReceipt::Unconfirmed => &mut history.counts.wake_receipt_unconfirmed,
            WakeReceipt::Busy => &mut history.counts.wake_receipt_busy,
        };
        *count = count.saturating_add(1);
        *count
    }

    pub(crate) fn counts(&self) -> VoiceCounts {
        self.history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .counts
    }

    pub(crate) fn conversations(&self, room: &str, limit: usize) -> Value {
        let history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Value::Array(history.recent_turns.iter().rev()
            .filter(|event| room.is_empty() || event.room_id == room)
            .take(limit)
            .map(|event| json!({
                "conversation_id": event.conversation_id,
                "room_id": event.room_id,
                "observed_at_unix_ms": event.emitted_at_unix_ms,
                "routing": serde_json::from_str::<Value>(&event.payload_json).unwrap_or_default(),
            }))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_receipts_only_increment_their_own_counter_without_publishing() {
        use WakeReceipt::{Busy, Replied, Unconfirmed};

        let events = Events::default();
        events.publish(
            LiveEventKind::Turn,
            "living",
            "fixture",
            10,
            json!({"admitted":false,"reason":"unverified_wake"}),
        );
        let observer = events.clone();
        let mut stream = observer.subscribe();
        for status in [Replied, Unconfirmed, Busy, Busy, Unconfirmed, Busy] {
            events.wake_receipt(status);
        }
        assert_eq!(
            observer.counts(),
            VoiceCounts {
                rejected: 1,
                unverified_wake: 1,
                wake_receipt_replied: 1,
                wake_receipt_unconfirmed: 2,
                wake_receipt_busy: 3,
                ..Default::default()
            }
        );
        assert_eq!(observer.conversations("", CAPACITY), json!([]));
        assert!(matches!(
            stream.try_recv(),
            Err(broadcast::error::TryRecvError::Empty)
        ));
    }

    #[test]
    fn wake_receipts_saturate_even_across_a_counter_snapshot() {
        use WakeReceipt::{Busy, Replied, Unconfirmed};

        let events = Events::default();
        let counts = |value| VoiceCounts {
            wake_receipt_replied: value,
            wake_receipt_unconfirmed: value,
            wake_receipt_busy: value,
            ..Default::default()
        };
        events
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .counts = counts(u64::MAX - 1);
        for _ in 0..2 {
            for status in [Replied, Unconfirmed, Busy] {
                events.wake_receipt(status);
            }
            assert_eq!(events.counts(), counts(u64::MAX));
        }
    }

    #[test]
    fn a_late_receipt_refreshes_only_a_retained_turn_without_republishing_its_text() {
        let events = Events::default();
        let observer = events.clone();
        events.publish(
            LiveEventKind::Turn,
            "living",
            "one",
            1,
            json!({"admitted":true,"transcript":"fixture"}),
        );
        events.publish(
            LiveEventKind::Tts,
            "living",
            "one",
            2,
            json!({"status":"cancelled"}),
        );
        let mut stream = events.subscribe();
        let patch = json!({"executed_status":"accepted", "executed_at_unix_ms":3});
        observer.update_turn("one", patch.clone());
        let event = stream.try_recv().ok();
        assert_eq!(
            event.as_ref().map(|e| e.payload_json.as_str()),
            Some(r#"{"status":"action_recorded"}"#)
        );
        assert_eq!(events.counts().admitted, 1);
        events.publish(LiveEventKind::ErasureFence, "living", "one", 4, json!({}));
        let _ = stream.try_recv();
        observer.update_turn("one", patch);
        assert!(stream.try_recv().is_err());
        assert_eq!(events.conversations("", CAPACITY), json!([]));
    }

    #[test]
    fn private_status_questions_do_not_evict_or_patch_prior_action_receipts() {
        let events = Events::default();
        events.publish(
            LiveEventKind::Turn,
            "living",
            "request",
            10,
            json!({"admitted":true}),
        );
        events.update_turn(
            "request",
            json!({"executed_entity":"light.main","executed_status":"confirmed"}),
        );
        let original = events.conversations("", CAPACITY);
        for i in 0..256 {
            let id = format!("private-{i}");
            let reasons = [
                ACOUSTIC_STATE_QUERY,
                WEAK_NAMED_FRAGMENT,
                MULTI_RATE_QUERY,
                MISSING_SCENE_NAME,
            ];
            let reason = reasons[i % reasons.len()];
            events.publish(
                LiveEventKind::Turn,
                "living",
                &id,
                11,
                json!({"reason":reason,"admitted":true}),
            );
            events.publish(
                LiveEventKind::Tts,
                "living",
                &id,
                12,
                json!({"status":"played"}),
            );
        }
        assert_eq!(events.counts().admitted, 257);
        assert_eq!(original, events.conversations("", CAPACITY));
    }

    #[test]
    fn noise_and_failed_playback_do_not_evict_or_duplicate_an_admitted_action() {
        let events = Events::default();
        events.publish(
            LiveEventKind::Turn,
            "living",
            "request",
            10,
            json!({"admitted":true,"transcript":"fixture"}),
        );
        for (entity, status) in [("light.main", "confirmed"), ("climate.main", "accepted")] {
            events.update_turn(
                "request",
                json!({"executed_entity":entity,"executed_status":status}),
            );
        }
        events.publish(
            LiveEventKind::Tts,
            "living",
            "request",
            11,
            json!({"status":"unconfirmed"}),
        );
        events.publish(
            LiveEventKind::Turn,
            "living",
            "request",
            12,
            json!({"status":"failed","code":"Unavailable"}),
        );
        for i in 0..(CAPACITY * 4) {
            events.publish(
                LiveEventKind::Turn,
                "other",
                &format!("noise-{i}"),
                13,
                json!({"admitted":false,"reason":"unverified_wake"}),
            );
        }
        let list = events.conversations("", CAPACITY);
        assert_eq!(list.as_array().map(Vec::len), Some(1));
        assert_eq!(list[0]["observed_at_unix_ms"], 10);
        let data = &list[0]["routing"];
        assert_eq!(data["transcript"], "fixture");
        assert_eq!(data["actions"][0]["status"], "confirmed");
        assert_eq!(data["actions"][1]["status"], "accepted");
        assert_eq!(data["playback_status"], "unconfirmed");
        assert_eq!(data["status"], "failed");
        assert_eq!(events.counts().admitted, 1);
        assert_eq!(events.counts().unverified_wake, 512);
        assert_eq!(events.counts().failed, 1);
        events.publish(
            LiveEventKind::ErasureFence,
            "living",
            "request",
            14,
            json!({}),
        );
        events.update_turn("request", json!({"reply":"late"}));
        events.publish(
            LiveEventKind::Turn,
            "living",
            "request",
            15,
            json!({"status":"failed"}),
        );
        assert_eq!(events.conversations("", CAPACITY), json!([]));
    }
}
