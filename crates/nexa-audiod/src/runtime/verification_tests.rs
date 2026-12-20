//! Simulated queue and worker faults. Record only this task's tracing events.
#![allow(clippy::unwrap_used)]

use super::*;
use crate::capture_seal::{CaptureControl, CaptureState};
use crate::hw::{amp::Ma1260, simulation::Simulation};
use nexa_config::Ma1260Connection;
use nexa_proto::v1::{
    Empty, SubscribeUtterancesRequest, audio_service_server::AudioService as AudioRpc,
};
use serde_json::{Value, json};
use std::io::Write;
use std::sync::mpsc as sync;
use tokio_stream::StreamExt;
use tonic::Request;

const ROOM: &str = "simulated";
const MARKER: &str = "sensitive synthetic payload";
type Service = AudioService<Ma1260, Simulation>;

mod dispatch_pressure;
mod drop_counts;
#[cfg(feature = "voice-lab")]
mod prefix_faults;

#[derive(Default, Clone)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Log {
    fn listen(&self) -> tracing::subscriber::DefaultGuard {
        let log = self.clone();
        tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .json()
                .without_time()
                .with_target(false)
                .with_writer(move || log.clone())
                .finish(),
        )
    }

    fn fields(&self) -> Vec<Value> {
        let bytes = self.0.lock().unwrap();
        assert!(!std::str::from_utf8(&bytes).unwrap().contains(MARKER));
        serde_json::Deserializer::from_slice(&bytes)
            .into_iter::<Value>()
            .map(Result::unwrap)
            .map(|event| event["fields"].clone())
            .collect()
    }

    fn check(&self, expected: Value) {
        // The old diagnostic and the increment must be one event, even
        // when unrelated events (e.g. the next publication) are present.
        let observed = self
            .fields()
            .into_iter()
            .filter(|event| {
                event["message"] == expected["message"] || event.get("wake_dropped").is_some()
            })
            .collect::<Vec<_>>();
        assert_eq!(observed, [expected]);
    }

    fn dropped(&self, stage: &str, mut expected: Value) {
        expected["room_id"] = json!(ROOM);
        expected["wake_dropped"] = json!(true);
        expected["stage"] = json!(stage);
        self.check(expected);
    }

    fn rejected(&self, reason: &str, cause: &str) {
        self.dropped("secondary_verification", json!({"message": "additional wake verification failed", "reason": reason, "cause": cause}));
    }
}

fn setup() -> (Service, CaptureGate, watch::Sender<bool>) {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let service = AudioService::new(
        Arc::new(Mutex::new(capture)),
        Ma1260::new(Ma1260Connection::Simulation),
        Simulation,
        [],
    )
    .unwrap();
    service
        .update_microphone(MicrophoneRoomStatus {
            room_id: ROOM.into(),
            ..Default::default()
        })
        .unwrap();
    let (stop, shutdown) = watch::channel(false);
    let gate = CaptureGate {
        control: service.capture_controller(),
        status: service.capture_status_receiver(),
        room_closed: shutdown.clone(),
        shutdown,
    };
    (service, gate, stop)
}

async fn counts(service: &Service) -> (u64, u64) {
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    snapshot.microphones[0]
        .wake
        .as_ref()
        .map_or((0, 0), |w| (w.dropped, w.published))
}

fn recording() -> Recording {
    let mut rec = Recording::new(UtteranceKind::MultiRateWake, 0.9);
    rec.samples = vec![0.1; FRAME_SAMPLES];
    rec
}

enum Reply {
    Disabled,
    Empty,
    Error,
    Success,
    Block(sync::Sender<()>, sync::Receiver<()>),
}

impl ShadowStt for Reply {
    fn additional_only(&self) -> bool {
        true
    }

    fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        match self {
            Self::Disabled => panic!("disabled model must never run"),
            Self::Empty => Ok(" \t\n".into()),
            Self::Error => Err(AudioError::Adapter(MARKER.into())),
            Self::Success => Ok(MARKER.into()),
            Self::Block(entered, wait) => {
                entered.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(5)).unwrap();
                Ok(MARKER.into())
            }
        }
    }
}

#[tokio::test]
async fn closed_diagnostics_separate_disabled_empty_model_proof_and_worker_errors() {
    for (reply, cause) in [
        (Reply::Disabled, "verifier_disabled"),
        (Reply::Empty, "empty_text"),
        (Reply::Error, "model_error"),
        (Reply::Success, "missing_quiet_proof"),
        (Reply::Success, "permit_closed"),
        (Reply::Success, "quiet_proof_invalid"),
        #[cfg(feature = "voice-lab")]
        (Reply::Success, "lab_permit_expired"),
    ] {
        let log = Log::default();
        let _guard = log.listen();
        let (service, gate, _stop) = setup();
        let epoch = gate.epoch().unwrap();
        let shadow = SharedShadow::new(reply);
        let delivered = SecondaryDelivery::default();
        let (send, pending) = mpsc::channel(1);
        let mut rec = recording();
        if cause == "permit_closed" {
            shadow.permit.close();
        }
        if cause == "quiet_proof_invalid" {
            let arbiter = WakeArbiter::default();
            rec.quiet_proof =
                arbiter.quiet_proof(Instant::now() - Duration::from_secs(2), Duration::ZERO);
            drop(arbiter.begin("other", Instant::now(), 0.9, 0.03));
        }
        #[cfg(feature = "voice-lab")]
        if cause == "lab_permit_expired" {
            rec.quiet_proof = WakeArbiter::default()
                .quiet_proof(Instant::now() - Duration::from_secs(2), Duration::ZERO);
            rec.lab_permit = Some(std::sync::Weak::new());
        }
        send.try_send(rec).unwrap();
        let publish = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
        tokio::select! {
            biased;
            () = publish => panic!("publisher stopped after a failed verifier"),
            () = async {
                while counts(&service).await == (0, 0) {
                    tokio::task::yield_now().await;
                }
            } => (),
            () = tokio::time::sleep(Duration::from_secs(5)) => panic!("verifier did not finish"),
        }
        assert_eq!(counts(&service).await, (1, 0));
        assert_eq!(delivered.0.load(Ordering::Acquire), 0);
        match cause {
            "permit_closed" => log.rejected("unavailable_or_timeout", cause),
            #[cfg(feature = "voice-lab")]
            "lab_permit_expired" => log.dropped(
                "secondary_publication",
                json!({"message":"lab wake expired","cause":cause}),
            ),
            "quiet_proof_invalid" => log.dropped(
                "secondary_publication",
                json!({
                    "message": "verified clip superseded before publication",
                    "cause": cause
                }),
            ),
            _ => log.rejected("no_verified_text", cause),
        }
    }
}

async fn poll_pending(mut task: std::pin::Pin<&mut impl Future<Output = ()>>) {
    std::future::poll_fn(|cx| {
        assert!(task.as_mut().poll(cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await
}

#[tokio::test(start_paused = true)]
async fn verifier_deadline_includes_permit_wait_and_keeps_busy_worker_exclusive() {
    for queued in [true, false] {
        let log = Log::default();
        let _guard = log.listen();
        let (service, gate, _stop) = setup();
        let epoch = gate.epoch().unwrap();
        let (started, ready) = sync::channel();
        let (release, wait) = sync::channel();
        let shadow = SharedShadow::new(Reply::Block(started, wait));
        let permit = queued.then(|| shadow.permit.try_acquire().unwrap());
        let delivered = SecondaryDelivery::default();
        let (send, pending) = mpsc::channel(1);
        send.try_send(recording()).unwrap();
        let publish = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
        tokio::pin!(publish);
        poll_pending(publish.as_mut()).await;
        if !queued {
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        tokio::time::advance(Duration::from_millis(1799)).await;
        poll_pending(publish.as_mut()).await;
        assert_eq!(counts(&service).await, (0, 0));
        tokio::time::advance(Duration::from_millis(2)).await;
        poll_pending(publish.as_mut()).await;
        assert_eq!(counts(&service).await, (1, 0));
        assert_eq!(shadow.permit.available_permits(), 0);
        log.rejected(
            "unavailable_or_timeout",
            if queued {
                "permit_timeout"
            } else {
                "worker_timeout"
            },
        );
        drop(permit);
        if !queued {
            release.send(()).unwrap();
        }
        drop(shadow.permit.acquire().await.unwrap());
        assert!(ready.try_recv().is_err());
        assert_eq!(counts(&service).await, (1, 0));
    }
}

#[tokio::test]
async fn replacement_publishes_only_the_primary_and_never_relabels_capture_closure() {
    for close in [true, false] {
        let log = Log::default();
        let _guard = log.listen();
        let (service, gate, stop) = setup();
        let epoch = gate.epoch().unwrap();
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let shadow = SharedShadow::new(Reply::Error);
        let _held = shadow.permit.try_acquire().unwrap();
        let delivered = SecondaryDelivery::default();
        let (send, pending) = mpsc::channel(1);
        send.try_send(recording()).unwrap();
        let publish = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
        tokio::pin!(publish);
        poll_pending(publish.as_mut()).await;
        let mut primary = recording();
        primary.kind = UtteranceKind::Command;
        send.try_send(primary).unwrap();
        if close {
            stop.send_replace(true);
            publish.await;
            assert_eq!(counts(&service).await, (0, 0));
        } else {
            poll_pending(publish.as_mut()).await;
            assert_eq!(counts(&service).await, (1, 1));
            let item = stream.next().await.unwrap().unwrap();
            assert_eq!(item.kind(), UtteranceKind::Command);
            assert!(item.parakeet_shadow_text.is_empty());
        }
        assert_eq!(delivered.0.load(Ordering::Acquire), 0);
        let cause = if close { "capture_closed" } else { "next_turn" };
        let event = json!({
            "message": "additional wake verification cancelled",
            "room_id": ROOM, "cause": cause
        });
        if close {
            log.check(event);
        } else {
            log.dropped("secondary_verification", event);
        }
    }
}

#[tokio::test]
async fn queue_closure_during_verification_counts_once_without_a_replacement() {
    let log = Log::default();
    let _guard = log.listen();
    let (service, gate, _stop) = setup();
    let epoch = gate.epoch().unwrap();
    let shadow = SharedShadow::new(Reply::Error);
    let _held = shadow.permit.try_acquire().unwrap();
    let delivered = SecondaryDelivery::default();
    let (send, pending) = mpsc::channel(1);
    send.try_send(recording()).unwrap();
    let publish = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
    tokio::pin!(publish);
    poll_pending(publish.as_mut()).await;
    drop(send);
    publish.await;
    assert_eq!(counts(&service).await, (1, 0));
    log.dropped(
        "secondary_verification",
        json!({
            "message":"additional wake verification cancelled","cause":"queue_closed"
        }),
    );
}

#[tokio::test]
async fn publication_drop_markers_only_count_command_kinds_in_the_registered_room() {
    use UtteranceKind::{Ambient, Command, FollowUp, MultiRateWake, RecoveredCommand};
    for kind in [Command, RecoveredCommand, MultiRateWake, Ambient, FollowUp] {
        for closed in [true, false] {
            let log = Log::default();
            let _guard = log.listen();
            let (service, gate, _stop) = setup();
            let command = !matches!(kind, Ambient | FollowUp);
            let item = AudioUtterance {
                room_id: ROOM.into(),
                utterance_id: if command {
                    MARKER.into()
                } else {
                    String::new()
                },
                capture_epoch: gate.epoch().unwrap() + u64::from(closed),
                kind: kind.into(),
                parakeet_shadow_text: MARKER.into(),
                ..Default::default()
            };
            assert!(!service.publish_utterance(item).unwrap());
            assert_eq!(counts(&service).await, (u64::from(command), 0));
            let health = service
                .get_health(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            assert!(health.detail.contains("utterances_dropped=1;"));
            if command {
                let cause = if closed {
                    "capture_epoch_closed"
                } else {
                    "no_subscribers"
                };
                log.dropped(
                    "publication",
                    json!({
                        "message":"utterance publication skipped", "kind":kind.as_str_name(),
                        "reason":cause, "cause":cause
                    }),
                );
            } else {
                assert!(log.fields().iter().all(|e| e.get("wake_dropped").is_none()));
            }
        }
    }
}

#[tokio::test]
async fn secondary_and_recovery_queues_distinguish_full_from_closed_and_keep_the_first_clip() {
    for (kind, stage, message) in [
        (
            UtteranceKind::MultiRateWake,
            "secondary_enqueue",
            "additional wake enqueue failed",
        ),
        (
            UtteranceKind::RecoveredCommand,
            "recovery_enqueue",
            "recovered wake enqueue failed",
        ),
    ] {
        for closed in [false, true] {
            let log = Log::default();
            let _guard = log.listen();
            let (service, _gate, _stop) = setup();
            let (tx, mut rx) = mpsc::channel(1);
            let mut first = recording();
            first.kind = kind;
            let id = first.id;
            assert!(enqueue_optional(&service, &tx, first, ROOM));
            assert_eq!(counts(&service).await, (0, 0));
            if closed {
                rx.close();
            }
            let mut next = recording();
            next.kind = kind;
            assert!(!enqueue_optional(&service, &tx, next, ROOM));
            assert_eq!(counts(&service).await, (1, 0));
            assert_eq!(rx.try_recv().unwrap().id, id);
            assert!(rx.try_recv().is_err());
            let cause = if closed { "queue_closed" } else { "queue_full" };
            log.dropped(stage, json!({"message": message, "cause":cause}));
        }
    }
}
