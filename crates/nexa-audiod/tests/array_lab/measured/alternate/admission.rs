//! AR369-N. Only the original publication can supply admission evidence.
//! No replay of an alternate microphone and no additional capture frames.
use super::{AudioUtterance, Observer, ROOMS, Streams, Value, json};
use crate::{AudioRpc, Empty, Request, Service, UtteranceKind};
use futures_util::future::join_all;
use nexa_proto::v1::{CommandTailState, WaitForCommandTailRequest};
use tokio::time::{Duration, Instant, timeout_at};

pub(crate) struct WithReceipt(pub(crate) Streams);

impl Observer for WithReceipt {
    fn admission(&self) -> bool {
        true
    }

    fn publication(&self, u: &AudioUtterance, event: &mut Value, detected: u64) {
        self.0.publication(u, event, detected);
    }
}

// Keep transport identifiers only for the in-process lookup. Never retain
// the payload, reconstruct decision RMS from a peer, or serialize the request.
pub(crate) struct Pending {
    request: WaitForCommandTailRequest,
    kind: i32,
    score: f32,
    rms: f32,
}

impl Pending {
    pub(crate) fn new(u: &AudioUtterance) -> Self {
        assert!(matches!(
            u.kind(),
            UtteranceKind::Command | UtteranceKind::RecoveredCommand
        ));
        assert!(ROOMS.contains(&u.room_id.as_str()) && !u.utterance_id.is_empty());
        assert!((0.0..=1.0).contains(&u.wake_score) && (0.0..=1.0).contains(&u.rms));
        Self {
            request: WaitForCommandTailRequest {
                room_id: u.room_id.clone(),
                utterance_id: u.utterance_id.clone(),
                capture_epoch: u.capture_epoch,
            },
            kind: u.kind,
            score: u.wake_score,
            rms: u.rms,
        }
    }

    fn fields(&self, state: CommandTailState) -> Value {
        let tail = match state {
            CommandTailState::Quiet => "quiet",
            CommandTailState::Continued => "continued",
            CommandTailState::Unspecified => "unknown",
        };
        json!({"kind": self.kind, "score": self.score, "rms": self.rms, "command_tail": tail})
    }
}

pub(crate) async fn finish(service: &Service, requests: Vec<Pending>, events: &mut [Value]) {
    assert_eq!(requests.len(), events.len());
    // All four input fences and the original publication count precede this
    // read. Share voice_lab's 250 ms tail budget across the whole trial,
    // well before a stalled synthetic source would hit its 2 s frame timeout.
    let deadline = Instant::now() + Duration::from_millis(250);
    join_all(
        requests
            .into_iter()
            .zip(events.iter_mut())
            .map(|(r, event)| async move {
                assert_eq!(event["room"], r.request.room_id);
                assert_eq!(
                    event["recovered"],
                    r.kind == UtteranceKind::RecoveredCommand as i32
                );
                assert!(event.get("receipt").is_none());
                let lookup = service.wait_for_command_tail(Request::new(r.request.clone()));
                let state = match timeout_at(deadline, lookup).await {
                    Ok(Ok(result)) => result.into_inner().state(),
                    _ => CommandTailState::Unspecified,
                };
                event["receipt"] = r.fields(state);
            }),
    )
    .await;
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(snapshot.microphones.len(), ROOMS.len());
    for room in snapshot.microphones {
        let count = events.iter().filter(|e| e["room"] == room.room_id).count();
        assert_eq!(
            room.wake.unwrap().published as usize,
            count,
            "publication count changed"
        );
        assert_eq!(room.recoveries, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utterance(kind: i32) -> AudioUtterance {
        AudioUtterance {
            kind,
            room_id: ROOMS[2].to_owned(),
            utterance_id: "synthetic-only".to_owned(),
            capture_epoch: 7,
            wake_score: 0.400_001,
            rms: 0.015_625,
            ..Default::default()
        }
    }

    #[test]
    fn transport_key_is_private_and_fields_keep_wire_values() {
        for kind in [1, 4] {
            let u = utterance(kind);
            let r = Pending::new(&u);
            assert_eq!(r.request.room_id, u.room_id);
            assert_eq!(r.request.utterance_id, u.utterance_id);
            assert_eq!(r.request.capture_epoch, u.capture_epoch);
            for (state, label) in [
                (CommandTailState::Quiet, "quiet"),
                (CommandTailState::Continued, "continued"),
                (CommandTailState::Unspecified, "unknown"),
            ] {
                assert_eq!(
                    r.fields(state),
                    json!({"kind": kind, "score": u.wake_score, "rms": u.rms, "command_tail": label})
                );
            }
        }
    }

    #[test]
    fn reject_invalid_kinds_and_values_before_encoding() {
        for kind in [-1, 0, 2, 3, 5, 6] {
            assert!(std::panic::catch_unwind(|| Pending::new(&utterance(kind))).is_err());
        }
        for v in [
            -0.1,
            1_f32.next_up(),
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            for u in [
                AudioUtterance {
                    wake_score: v,
                    ..utterance(1)
                },
                AudioUtterance {
                    rms: v,
                    ..utterance(4)
                },
            ] {
                assert!(std::panic::catch_unwind(|| Pending::new(&u)).is_err());
            }
        }
    }
}
