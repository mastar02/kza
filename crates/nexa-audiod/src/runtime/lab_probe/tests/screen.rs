//! BA14. Use the actual probe permit, verifier queue, election and test subscriber.
#![allow(clippy::unwrap_used)]

use super::{Result as Submission, baseline};
use crate::capture_seal::{CaptureControl, CaptureState};
use crate::hw::{amp::Ma1260, simulation::Simulation};
use crate::runtime::*;
use futures_util::FutureExt;
use nexa_config::Ma1260Connection;
use nexa_proto::v1::{
    Empty, SubscribeUtterancesRequest, audio_service_server::AudioService as AudioRpc,
};
use tokio_stream::StreamExt;
use tonic::Request;

const ROOM: &str = "lab";
const HIT: &str = "  exact synthetic match. ";
const MISS: &str = "  exact synthetic match. More words.";

fn literal(text: &str) -> bool {
    text == HIT
}

fn unexpected(_: &str) -> bool {
    panic!("only a verified probe may reach the screen")
}

struct Reply(&'static str);

impl ShadowStt for Reply {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        Ok(self.0.to_owned())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Probe,
    Revoked,
    Superseded,
    NoSubscriber,
    NoReceipt,
    Contested,
    WrongEpoch,
    Tempo,
    Primary,
}

fn setup() -> (
    AudioService<Ma1260, Simulation>,
    CaptureGate,
    watch::Sender<bool>,
) {
    let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
    control.acknowledge_resumed(0).unwrap();
    let service = AudioService::new(
        Arc::new(Mutex::new(control)),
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

async fn run(case: Case, text: &'static str, screen: Option<Arc<LabProbeScreen>>, sent: bool) {
    let (service, gate, _stop) = setup();
    let epoch = gate.epoch().unwrap();
    let mut stream = if case == Case::NoSubscriber {
        None
    } else {
        Some(
            service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner(),
        )
    };

    let Submission {
        mut rec, mut probe, ..
    } = baseline();
    let end = rec.sample_span.unwrap().1.index;
    rec.lab_screen.clone_from(&screen);
    // The accelerated fixture has future timestamps. Use a mature proof
    // and a real lab election to detect a reservation made before a veto.
    let arbiter = WakeArbiter::synthetic_secondary();
    let at = Instant::now() - Duration::from_secs(2);
    let mut proof = arbiter.quiet_proof(at, Duration::ZERO).unwrap();
    proof.enter_secondary(ROOM, at, 0.01, [0.04; 3].into_iter());
    let capture_epoch = epoch + u64::from(case == Case::WrongEpoch);
    rec.quiet_proof = Some(proof.with_capture(FrameTime::new(at, at).in_epoch(capture_epoch)));
    match case {
        Case::Revoked => probe.veto(),
        Case::Contested => {
            let mut peer = arbiter.quiet_proof(at, Duration::ZERO).unwrap();
            peer.enter_secondary("peer", at, 0.01, [0.04; 3].into_iter());
        }
        Case::Superseded => drop(arbiter.begin("peer", at, 0.8, 0.04)),
        // Intentionally keep the identical score, text, and installed
        // screen to prove that the missing permit means ordinary routing.
        Case::Tempo => rec.lab_permit = None,
        Case::Primary => {
            rec.kind = UtteranceKind::Command;
            rec.lab_permit = None;
            rec.quiet_proof = None;
        }
        _ => (),
    }
    let kind = rec.kind;
    if let Some(log) = screen.as_ref().and_then(|s| s.begin(false))
        && rec.lab_permit.is_some()
    {
        log.identify(rec.id);
    }
    let shadow = SharedShadow::new(Reply(text));
    let delivered = SecondaryDelivery::default();
    let (sender, pending) = mpsc::channel(1);
    sender.try_send(rec).unwrap();
    let publish = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
    tokio::select! {
        biased;
        () = publish => panic!("publisher stopped with an open queue"),
        () = async {
            loop {
                let snapshot = service.get_microphones(Request::new(Empty {})).await.unwrap().into_inner();
                if let Some(w) = &snapshot.microphones[0].wake && w.published + w.dropped > 0 {
                    assert_eq!((w.published, w.dropped), (u64::from(sent), u64::from(!sent)));
                    break;
                }
                tokio::task::yield_now().await;
            }
        } => (),
        () = tokio::time::sleep(Duration::from_secs(5)) => panic!("missing terminal event"),
    }
    assert_eq!(
        delivered.0.load(Ordering::Acquire),
        if sent && case != Case::Primary {
            end
        } else {
            0
        }
    );
    if let Some(receiver) = stream.as_mut() {
        if sent {
            let msg = receiver.next().now_or_never().unwrap().unwrap().unwrap();
            assert_eq!(msg.kind(), kind);
            if let Some(log) = &screen {
                // Even a malformed ordinal for a different ID is unrelated.
                let other = uuid::Uuid::new_v4().to_string();
                log.received(&other, 1);
                log.received(&other, 0);
                if case != Case::NoReceipt {
                    log.received(&msg.utterance_id, 2);
                }
            }
            assert_eq!(msg.parakeet_shadow_text, text);
        }
        assert!(receiver.next().now_or_never().is_none());
    }
    if case == Case::Probe {
        let mut peer = arbiter.quiet_proof(at, Duration::ZERO).unwrap();
        peer.enter_secondary("peer", at, 0.01, [0.1; 3].into_iter());
        let stronger = peer.secondary_publication_for("peer", at + Duration::from_secs(2));
        assert_eq!(stronger, (!sent).then_some(false));
    }
}

#[tokio::test]
async fn enforcement_vetoes_before_reservation_and_observation_keeps_the_full_reading() {
    run(Case::Probe, MISS, None, true).await;
    for enforce in [false, true] {
        for text in [HIT, MISS] {
            let screen = Arc::new(LabProbeScreen::new(literal, enforce));
            assert_eq!(screen.counts(), [0; 4]);
            let matched = text == HIT;
            let sent = !enforce || matched;
            run(Case::Probe, text, Some(screen.clone()), sent).await;
            assert_eq!(
                screen.counts(),
                [
                    1,
                    u64::from(matched),
                    u64::from(sent),
                    u64::from(matched && sent)
                ]
            );
        }
    }
}

#[tokio::test]
async fn expired_or_superseded_probes_and_blank_verification_never_reach_the_predicate() {
    for enforce in [false, true] {
        for (case, text) in [
            (Case::Revoked, HIT),
            (Case::Superseded, HIT),
            (Case::Probe, " \t\n"),
        ] {
            let screen = Arc::new(LabProbeScreen::new(unexpected, enforce));
            run(case, text, Some(screen.clone()), false).await;
            assert_eq!(screen.counts(), [0; 4]);
        }
    }
}

#[tokio::test]
async fn matching_cannot_override_delivery_failure_or_claim_a_publication() {
    for enforce in [false, true] {
        for case in [Case::Contested, Case::NoSubscriber, Case::WrongEpoch] {
            let screen = Arc::new(LabProbeScreen::new(literal, enforce));
            run(case, HIT, Some(screen.clone()), false).await;
            assert_eq!(screen.counts(), [1, 1, 0, 0]);
        }
    }
}

#[tokio::test]
async fn primary_and_ordinary_tempo_keep_the_same_route_without_a_probe_permit() {
    for case in [Case::Tempo, Case::Primary] {
        let screen = Arc::new(LabProbeScreen::new(unexpected, true));
        run(case, MISS, Some(screen.clone()), true).await;
        assert_eq!(screen.counts(), [0; 4]);
    }
}

#[tokio::test]
async fn diagnostics_join_receipts_only_after_this_probes_own_delivery() {
    for (case, text, outcome, counts, sent) in [
        (Case::Probe, HIT, Some("published"), [1, 1, 1, 1], true),
        (Case::NoReceipt, HIT, Some("published"), [1, 1, 1, 1], true),
        (Case::Probe, MISS, Some("published"), [1, 0, 1, 0], true),
        (Case::Probe, " ", Some("empty_text"), [0; 4], false),
        (Case::Revoked, HIT, Some("permit_expired"), [0; 4], false),
        (Case::Superseded, HIT, Some("invalid_proof"), [0; 4], false),
        (
            Case::Contested,
            HIT,
            Some("secondary_yield"),
            [1, 1, 0, 0],
            false,
        ),
        (
            Case::NoSubscriber,
            HIT,
            Some("not_published"),
            [1, 1, 0, 0],
            false,
        ),
        (
            Case::WrongEpoch,
            HIT,
            Some("not_published"),
            [1, 1, 0, 0],
            false,
        ),
        (Case::Tempo, HIT, None, [0; 4], true),
        (Case::Primary, HIT, None, [0; 4], true),
    ] {
        let screen = Arc::new(LabProbeScreen::diagnostic(literal));
        run(case, text, Some(screen.clone()), sent).await;
        let observation = Arc::try_unwrap(screen).unwrap().snapshot().unwrap();
        let ordinal = (case != Case::NoReceipt && outcome == Some("published")).then_some(2);
        assert_eq!(
            observation,
            serde_json::json!({
                "probe": super::LabPulseStages::default().snapshot(),
                "handoff": outcome, "literal": counts, "receipt": ordinal,
            })
        );
        assert!(!observation.to_string().contains("synthetic"));
    }
}

#[test]
fn invalid_receipts_only_discard_diagnostics() {
    for ordinals in [&[0][..], &[1, 1], &[1, 2]] {
        let screen = LabProbeScreen::diagnostic(literal);
        let id = uuid::Uuid::new_v4();
        screen.begin(false).unwrap().identify(id);
        for &ordinal in ordinals {
            screen.received(&id.to_string(), ordinal);
        }
        assert!(screen.snapshot().is_none());
    }
}

#[test]
fn repeated_identity_or_terminal_state_only_discard_diagnostics() {
    for repeated_id in [true, false] {
        let screen = LabProbeScreen::diagnostic(literal);
        let log = screen.begin(false).unwrap();
        log.identify(uuid::Uuid::new_v4());
        if repeated_id {
            log.identify(uuid::Uuid::new_v4());
        } else {
            log.finish("published");
            log.finish("not_published");
        }
        drop(log);
        assert!(screen.snapshot().is_none());
    }
}

// The blocking worker owns its request until released, even after a timeout
// drops the waiting future. Only the publisher may retain the observer.
struct Held {
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

impl ShadowStt for Held {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.entered.send(()).unwrap();
        let _ = self.release.recv_timeout(Duration::from_secs(5));
        Ok(HIT.into())
    }
}

#[tokio::test(start_paused = true)]
async fn worker_timeout_seals_diagnostics_while_native_call_is_still_running() {
    let (service, gate, _stop) = setup();
    let epoch = gate.epoch().unwrap();
    let (enter, entered) = std::sync::mpsc::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let shadow = SharedShadow::new(Held {
        entered: enter,
        release: wait,
    });
    let delivered = SecondaryDelivery::default();
    let screen = Arc::new(LabProbeScreen::diagnostic(unexpected));
    let Submission { mut rec, probe, .. } = baseline();
    screen.begin(false).unwrap().identify(rec.id);
    rec.lab_screen = Some(screen.clone());
    let (send, pending) = mpsc::channel(1);
    send.try_send(rec).unwrap();
    let publish = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
    tokio::pin!(publish);
    assert!(publish.as_mut().now_or_never().is_none());
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    tokio::time::advance(Duration::from_millis(1801)).await;
    assert!(publish.as_mut().now_or_never().is_none());
    drop(send);
    publish.await;
    drop(probe);
    assert_eq!(shadow.permit.available_permits(), 0);
    let observation = Arc::try_unwrap(screen).unwrap().snapshot().unwrap();
    assert_eq!(observation["handoff"], "worker_timeout");
    assert_eq!(observation["literal"], serde_json::json!([0, 0, 0, 0]));
    assert!(observation["receipt"].is_null());
    assert_eq!(delivered.0.load(Ordering::Acquire), 0);
    release.send(()).unwrap();
    drop(shadow.permit.acquire().await.unwrap());
}

#[tokio::test]
async fn incompatible_or_reused_observer_never_blocks_delivery() {
    let screen = Arc::new(LabProbeScreen::diagnostic(literal));
    run(Case::Probe, MISS, Some(screen.clone()), true).await;
    run(Case::Probe, MISS, Some(screen.clone()), true).await;
    assert_eq!(screen.counts(), [2, 0, 2, 0]);
    assert!(Arc::try_unwrap(screen).unwrap().snapshot().is_none());

    // Reuse must also be detected without any verifier or publication.
    let screen = LabProbeScreen::diagnostic(unexpected);
    assert!(screen.begin(false).is_some());
    assert!(screen.begin(false).is_none());
    assert!(screen.snapshot().is_none());

    let screen = Arc::new(LabProbeScreen::diagnostic(literal));
    assert!(screen.begin(true).is_none());
    screen.clone().check(MISS).unwrap().published();
    assert_eq!(screen.counts(), [1, 0, 1, 0]);
    assert!(Arc::try_unwrap(screen).unwrap().snapshot().is_none());
}

#[test]
fn unfinished_capture_cannot_be_mistaken_for_a_joined_screen() {
    let unused = LabProbeScreen::diagnostic(unexpected);
    assert!(unused.snapshot().is_none());
    let screen = LabProbeScreen::diagnostic(unexpected);
    let log = screen.begin(false).unwrap();
    assert!(screen.snapshot().is_none());
    drop(log);
    let screen = LabProbeScreen::diagnostic(unexpected);
    let stages = screen.begin(false).unwrap().stages.clone();
    assert!(screen.snapshot().is_none());
    drop(stages);
}

#[tokio::test]
async fn shutdown_with_enqueued_recording_keeps_both_unknowns() {
    let (service, gate, stop) = setup();
    let epoch = gate.epoch().unwrap();
    let screen = Arc::new(LabProbeScreen::diagnostic(unexpected));
    let log = screen.begin(false).unwrap();
    let mut probe = super::Probe::default();
    probe.observe_stages(log.stages.clone());
    let (probe, out, _) = super::simulate_probe(probe, false, 110, |_, _| {});
    let (at, mut rec) = out.unwrap();
    log.identify(rec.id);
    rec.lab_screen = Some(screen.clone());
    let (send, pending) = mpsc::channel(1);
    assert!(enqueue_optional(&service, &send, rec, ROOM));
    probe.enqueued(at + 1);
    drop(log);
    drop(probe);

    // Closing the gate wins over dequeuing. Neither verification nor an
    // acknowledgement can be inferred from the successful enqueue.
    stop.send_replace(true);
    let shadow = SharedShadow::new(Reply(HIT));
    let delivered = SecondaryDelivery::default();
    publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM).await;
    assert!(send.is_closed());
    let observation = Arc::try_unwrap(screen).unwrap().snapshot().unwrap();
    assert_eq!(observation["probe"]["terminal"], "enqueued");
    assert_eq!(observation["probe"]["enqueued"], at + 1);
    assert_eq!(observation["literal"], serde_json::json!([0, 0, 0, 0]));
    for key in ["handoff", "receipt"] {
        assert_eq!(observation.get(key), Some(&serde_json::Value::Null));
    }
}
