#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper_util::rt::TokioIo;
use nexa_audiod::capture_seal::{CaptureControl, CapturePhase, CaptureState, CaptureTransition};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::ma1260::CommandFrame;
use nexa_audiod::traits::{
    AmpTransport, AudioError, PlaybackOutput, PlaybackSession, PlaybackSpec,
};
use nexa_proto::v1::audio_service_client::AudioServiceClient;
use nexa_proto::v1::audio_service_server::AudioServiceServer;
use nexa_proto::v1::{
    ActorContext, AudioUtterance, CancelPlaybackRequest, Empty, ForgetCarriedOwnersRequest,
    HealthState, MicCaptureState, MicrophoneRoomStatus, Permission, PlayAudioChunk, Role,
    SetCaptureMuteRequest, SetZoneVolumeRequest, SubscribeUtterancesRequest, UtteranceKind,
    ZoneState,
};
use tempfile::TempDir;
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_stream::wrappers::{ReceiverStream, UnixListenerStream};
use tonic::Code;
use tonic::transport::{Channel, Endpoint, Server};
use tower::service_fn;

mod common;

use common::wav;

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Default, Clone)]
struct FakeAmp(Arc<Mutex<Vec<[u8; 5]>>>);

impl AmpTransport for FakeAmp {
    async fn send(&self, frame: CommandFrame) -> Result<(), AudioError> {
        self.0.lock().unwrap().push(frame.encode());
        Ok(())
    }
}

#[derive(Debug, Default)]
struct OutputEvents {
    opens: usize,
    transient_opens: usize,
    usb_faults: usize,
    samples: Vec<f32>,
    finished: usize,
    cancelled: usize,
}

#[derive(Debug, Default, Clone)]
struct FakeOutput {
    events: Arc<Mutex<OutputEvents>>,
    wrote: Arc<Notify>,
    opening: Arc<Notify>,
    fail: Arc<Mutex<Option<Failure>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    Open,
    Write,
    Finish,
}

impl FakeOutput {
    fn fail_at(&self, stage: Failure) -> Result<(), AudioError> {
        let mut failure = self.fail.lock().unwrap();
        if *failure == Some(stage) {
            failure.take();
            return Err(AudioError::Adapter("injected output failure".into()));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct FakeSession {
    output: FakeOutput,
    finished: bool,
}

impl PlaybackOutput for FakeOutput {
    type Session = FakeSession;

    async fn open(&self, spec: &PlaybackSpec) -> Result<Self::Session, AudioError> {
        assert!(matches!(
            spec.zone_id.as_str(),
            "living-speakers" | "zone_living"
        ));
        assert_eq!(spec.sample_rate, 24_000);
        {
            let mut events = self.events.lock().unwrap();
            events.opens += 1;
            self.opening.notify_one();
            if events.usb_faults > 0 {
                events.usb_faults -= 1;
                return Err(AudioError::UsbProtocol("injected EPROTO".into()));
            }
            if events.transient_opens > 0 {
                events.transient_opens -= 1;
                return Err(AudioError::TransientAdapter(
                    "injected protocol failure".into(),
                ));
            }
        }
        self.fail_at(Failure::Open)?;
        Ok(FakeSession {
            output: self.clone(),
            finished: false,
        })
    }
}

impl PlaybackSession for FakeSession {
    async fn write(&mut self, samples: &[f32]) -> Result<(), AudioError> {
        self.output.fail_at(Failure::Write)?;
        self.output.events.lock().unwrap().samples.extend(samples);
        self.output.wrote.notify_one();
        Ok(())
    }

    async fn finish(&mut self) -> Result<(), AudioError> {
        self.output.fail_at(Failure::Finish)?;
        self.finished = true;
        self.output.events.lock().unwrap().finished += 1;
        Ok(())
    }
}

impl Drop for FakeSession {
    fn drop(&mut self) {
        if !self.finished {
            self.output.events.lock().unwrap().cancelled += 1;
        }
    }
}

struct Harness {
    client: AudioServiceClient<Channel>,
    service: Arc<AudioService<FakeAmp, FakeOutput>>,
    control: Arc<Mutex<CaptureControl>>,
    amp: FakeAmp,
    output: FakeOutput,
    server: JoinHandle<Result<(), tonic::transport::Error>>,
    _temp: TempDir,
}

impl Harness {
    async fn start(control: CaptureControl) -> Self {
        Self::with_zone(control, "living-speakers").await
    }

    async fn with_zone(control: CaptureControl, zone: &str) -> Self {
        // Keep the path short on macOS, where sun_path is limited to 104 bytes.
        let temp = tempfile::Builder::new()
            .prefix("nexa-")
            .tempdir_in("/tmp")
            .unwrap();
        let path = temp.path().join("audio.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let control = Arc::new(Mutex::new(control));
        let amp = FakeAmp::default();
        let output = FakeOutput::default();
        let service = Arc::new(
            AudioService::new(
                Arc::clone(&control),
                amp.clone(),
                output.clone(),
                [ZoneState {
                    zone_id: zone.into(),
                    room_id: "living".into(),
                    ma1260_zone: 2,
                    ..ZoneState::default()
                }],
            )
            .unwrap(),
        );
        let rpc = AudioServiceServer::from_arc(Arc::clone(&service));
        let server = tokio::spawn(async move {
            Server::builder()
                .add_service(rpc)
                .serve_with_incoming(UnixListenerStream::new(listener))
                .await
        });
        Self {
            client: connect(path).await,
            service,
            control,
            amp,
            output,
            server,
            _temp: temp,
        }
    }

    async fn shutdown(self) {
        self.server.abort();
        assert!(self.server.await.unwrap_err().is_cancelled());
    }
}

async fn connect(path: std::path::PathBuf) -> AudioServiceClient<Channel> {
    let channel = Endpoint::from_static("http://[::]:50051")
        .connect_timeout(TIMEOUT)
        .timeout(TIMEOUT)
        .connect_with_connector(service_fn(move |_| {
            let path = path.clone();
            async { UnixStream::connect(path).await.map(TokioIo::new) }
        }))
        .await
        .unwrap();
    AudioServiceClient::new(channel)
}

fn running_capture() -> CaptureControl {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    capture
}

fn actor(role: Role, permission: Permission) -> ActorContext {
    ActorContext {
        subject: "test-session".into(),
        role: role as i32,
        permissions: vec![permission as i32],
        ..ActorContext::default()
    }
}

fn admin() -> Option<ActorContext> {
    Some(actor(Role::Operator, Permission::AdminManage))
}

fn mute(expected_revision: u64) -> SetCaptureMuteRequest {
    SetCaptureMuteRequest {
        muted: true,
        expected_revision,
        actor: admin(),
    }
}

fn forget(expected_carried: u32, no_capture_running: bool) -> ForgetCarriedOwnersRequest {
    ForgetCarriedOwnersRequest {
        expected_carried,
        no_capture_running,
        actor: admin(),
    }
}

fn chunk(token: &str, is_final: bool) -> PlayAudioChunk {
    PlayAudioChunk {
        playback_id: "test-playback".into(),
        zone_id: "living-speakers".into(),
        sample_rate: 24_000,
        pcm_f32le: [-0.25f32, 0.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        priority: 1,
        barge_in_token: token.into(),
        is_final,
    }
}

#[tokio::test]
async fn health_microphones_and_concurrent_revision_cas_over_uds() {
    let mut harness = Harness::start(running_capture()).await;
    let client = &mut harness.client;
    let health = client.get_health(Empty {}).await.unwrap().into_inner();
    assert_eq!(health.service, "nexa-audiod");
    assert_eq!(health.state(), HealthState::Ok);
    assert!(
        client
            .get_microphones(Empty {})
            .await
            .unwrap()
            .into_inner()
            .stale
    );
    let wake = nexa_proto::v1::WakeCounters {
        guard_blocked_frames: 17,
        guard_normal_frames: 53,
        guard_strict_frames: 32,
        guard_cooldown_frames: 15,
        guard_strict_blocked_frames: 11,
        guard_cooldown_blocked_frames: 6,
        guard_strict_blocked_voice_frames: 7,
        guard_cooldown_blocked_voice_frames: 2,
        guard_normal_voice_frames: 17,
        guard_strict_voice_frames: 19,
        guard_cooldown_voice_frames: 9,
        ..Default::default()
    };
    harness
        .service
        .update_microphones(vec![MicrophoneRoomStatus {
            room_id: "living".into(),
            state: MicCaptureState::Receiving as i32,
            frames_captured: 100,
            wake: Some(wake),
            wake_peak: Some(nexa_proto::v1::WakePeak {
                score: 0.9,
                threshold: 0.4,
                age_ms: 2,
            }),
            ..MicrophoneRoomStatus::default()
        }])
        .unwrap();

    let before = client.get_microphones(Empty {}).await.unwrap().into_inner();
    assert_eq!(before.microphones[0].wake, Some(wake));
    let mut transitions = harness.control.lock().unwrap().watch_transitions();
    let mut concurrent = client.clone();
    let (first, second) = tokio::join!(
        client.set_capture_mute(mute(0)),
        concurrent.set_capture_mute(mute(0)),
    );
    let (accepted, rejected) = if first.is_ok() {
        (first, second)
    } else {
        (second, first)
    };
    let status = accepted.unwrap().into_inner();
    assert_eq!(status.phase(), CapturePhase::Muting);
    assert_eq!(status.revision, 1);
    assert!(status.ingress_sealed && status.persisted_muted && !status.total_mute_confirmed);
    assert_eq!(rejected.unwrap_err().code(), Code::Aborted);
    assert_eq!(
        client
            .get_health(Empty {})
            .await
            .unwrap()
            .into_inner()
            .state(),
        HealthState::Degraded
    );

    timeout(TIMEOUT, transitions.changed())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        *transitions.borrow_and_update(),
        Some(CaptureTransition::Seal { revision: 1 })
    );

    // Quiet or missing frames are unrelated to explicit stop acknowledgments.
    assert_eq!(
        harness
            .service
            .observe_capture_frame("living", 0, &[0.0; FRAME_SAMPLES])
            .unwrap(),
        0
    );
    assert!(
        !client
            .get_capture_control(Empty {})
            .await
            .unwrap()
            .into_inner()
            .total_mute_confirmed
    );
    harness.control.lock().unwrap().acknowledge_seal(1).unwrap();
    assert!(
        client
            .get_capture_control(Empty {})
            .await
            .unwrap()
            .into_inner()
            .total_mute_confirmed
    );
    let mics = client.get_microphones(Empty {}).await.unwrap().into_inner();
    assert!(!mics.stale);
    assert_eq!(mics.microphones[0].state(), MicCaptureState::Muted);
    assert!(mics.microphones[0].wake_peak.is_none());
    // A sealed frame contributes neither speech activity nor guard exposure.
    assert_eq!(mics.microphones[0].wake, before.microphones[0].wake);
    harness.shutdown().await;
}

#[tokio::test]
async fn forget_requires_authority_affirmation_and_the_exact_current_count_over_uds() {
    let mut original = running_capture();
    original.begin_capture().unwrap();
    original.begin_capture().unwrap();
    original.set_muted(true, 0).unwrap();
    let mut restored = CaptureControl::restore(original.durable_state().clone(), true).unwrap();
    restored.acknowledge_seal(1).unwrap();
    let mut harness = Harness::start(restored).await;
    let client = &mut harness.client;

    let untrusted = SetCaptureMuteRequest {
        actor: None,
        ..mute(1)
    };
    assert_eq!(
        client.set_capture_mute(untrusted).await.unwrap_err().code(),
        Code::Unauthenticated
    );
    let home = ForgetCarriedOwnersRequest {
        actor: Some(actor(Role::Home, Permission::AdminManage)),
        ..forget(2, true)
    };
    assert_eq!(
        client.forget_carried_owners(home).await.unwrap_err().code(),
        Code::PermissionDenied
    );
    assert_eq!(
        client
            .forget_carried_owners(forget(2, false))
            .await
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
    assert_eq!(
        client
            .forget_carried_owners(forget(1, true))
            .await
            .unwrap_err()
            .code(),
        Code::Aborted
    );
    let snapshot = client
        .get_capture_control(Empty {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(snapshot.carried_capture_owners, 2);
    assert!(!snapshot.total_mute_confirmed);

    let changed = client
        .forget_carried_owners(forget(2, true))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(changed.forgotten_capture_owners, 2);
    let status = changed.status.unwrap();
    assert_eq!(status.carried_capture_owners, 0);
    assert!(status.total_mute_confirmed);
    assert_eq!(
        client
            .forget_carried_owners(forget(2, true))
            .await
            .unwrap_err()
            .code(),
        Code::Aborted
    );
    assert_eq!(
        client
            .forget_carried_owners(forget(0, true))
            .await
            .unwrap()
            .into_inner()
            .forgotten_capture_owners,
        0
    );
    harness.shutdown().await;
}

#[tokio::test]
async fn sustained_audio_cancels_only_the_active_matching_playback_over_uds() {
    let mut harness = Harness::start(running_capture()).await;
    let (tx, rx) = mpsc::channel(2);
    let mut streaming = harness.client.clone();
    let call =
        tokio::spawn(async move { streaming.play_audio_stream(ReceiverStream::new(rx)).await });
    tx.send(chunk("current-token", false)).await.unwrap();
    timeout(TIMEOUT, harness.output.wrote.notified())
        .await
        .unwrap();
    assert!(
        harness
            .client
            .get_zones(Empty {})
            .await
            .unwrap()
            .into_inner()
            .zones[0]
            .speaking
    );

    harness
        .client
        .cancel_playback(CancelPlaybackRequest {
            zone_id: "living-speakers".into(),
            barge_in_token: "prior-token".into(),
        })
        .await
        .unwrap();

    let samples = wav("barge_in_burst_1_2s.wav");
    let loud = &samples[4 * FRAME_SAMPLES..5 * FRAME_SAMPLES];
    assert_eq!(
        harness
            .service
            .observe_capture_frame("living", 0, loud)
            .unwrap(),
        0
    );
    for _ in 0..3 {
        assert_eq!(
            harness
                .service
                .observe_capture_frame("hall", 0, loud)
                .unwrap(),
            0
        );
        assert_eq!(
            harness
                .service
                .observe_capture_frame("living", 99, loud)
                .unwrap(),
            0
        );
    }

    harness.client.set_capture_mute(mute(0)).await.unwrap();
    assert_eq!(
        harness
            .service
            .observe_capture_frame("living", 0, loud)
            .unwrap(),
        0
    );
    harness.control.lock().unwrap().acknowledge_seal(1).unwrap();
    harness
        .client
        .set_capture_mute(SetCaptureMuteRequest {
            muted: false,
            ..mute(1)
        })
        .await
        .unwrap();
    harness
        .control
        .lock()
        .unwrap()
        .acknowledge_resumed(2)
        .unwrap();
    let observed: Vec<_> = samples[3 * FRAME_SAMPLES..]
        .chunks(FRAME_SAMPLES)
        .map(|frame| {
            harness
                .service
                .observe_capture_frame("living", 2, frame)
                .unwrap()
        })
        .collect();
    assert_eq!(observed.iter().position(|&count| count != 0), Some(2));
    assert_eq!(observed.iter().sum::<usize>(), 1);
    let receipt = timeout(TIMEOUT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_inner();
    assert_eq!(receipt.playback_id, "test-playback");
    assert!(!receipt.completed);
    assert!(receipt.interrupted_by_barge_in);
    assert!(
        !harness
            .client
            .get_zones(Empty {})
            .await
            .unwrap()
            .into_inner()
            .zones[0]
            .speaking
    );
    {
        let events = harness.output.events.lock().unwrap();
        assert_eq!(events.samples, [-0.25, 0.5]);
        assert_eq!(events.finished, 0);
        assert_eq!(events.cancelled, 1);
    }
    drop(tx);
    harness.shutdown().await;
}

#[tokio::test]
async fn volume_roundtrip_and_final_pcm_reach_injected_outputs_over_uds() {
    let mut harness = Harness::start(running_capture()).await;
    let client = &mut harness.client;
    let zone = client
        .set_zone_volume(SetZoneVolumeRequest {
            zone_id: "living-speakers".into(),
            volume_pct: 75,
            actor: Some(actor(Role::Home, Permission::HomeControl)),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(zone.volume_pct, 76);
    assert_eq!(*harness.amp.0.lock().unwrap(), [[0x02, 2, 0x02, 29, 0x03]]);

    let receipt = client
        .play_audio_stream(tokio_stream::iter([chunk("once", true)]))
        .await
        .unwrap()
        .into_inner();
    assert!(receipt.completed);
    assert!(!receipt.interrupted_by_barge_in);
    assert_eq!(harness.output.events.lock().unwrap().finished, 1);
    harness.shutdown().await;
}

#[tokio::test]
async fn playback_adapter_errors_retire_the_zone_and_increment_health_over_uds() {
    let mut harness = Harness::start(running_capture()).await;
    for (index, stage) in [Failure::Open, Failure::Write, Failure::Finish]
        .into_iter()
        .enumerate()
    {
        *harness.output.fail.lock().unwrap() = Some(stage);
        let error = harness
            .client
            .play_audio_stream(tokio_stream::iter([chunk("test-token", true)]))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::Unavailable);
        assert_eq!(error.message(), "audio adapter unavailable");
        assert!(
            !harness
                .client
                .get_zones(Empty {})
                .await
                .unwrap()
                .into_inner()
                .zones[0]
                .speaking
        );
        let health = harness
            .client
            .get_health(Empty {})
            .await
            .unwrap()
            .into_inner();
        assert!(
            health
                .detail
                .contains(&format!("playbacks_failed={}", index + 1))
        );

        assert_eq!(health.state(), HealthState::Degraded);
        let snapshot = harness
            .client
            .get_microphones(Empty {})
            .await
            .unwrap()
            .into_inner();
        let room = &snapshot.microphones[0];
        assert_eq!(room.playback_failures, index as u64 + 1);
        assert!(room.playback_degraded && room.last_playback_failure_unix_ms > 0);
        assert_eq!(room.playback_open_retries, 0);
        assert_eq!(harness.output.events.lock().unwrap().opens, index * 2 + 1);
        let retry = harness
            .client
            .play_audio_stream(tokio_stream::iter([chunk("retry-token", true)]))
            .await
            .unwrap()
            .into_inner();
        assert!(retry.completed);
        let snapshot = harness
            .client
            .get_microphones(Empty {})
            .await
            .unwrap()
            .into_inner();
        let room = &snapshot.microphones[0];
        assert_eq!(room.playback_failures, index as u64 + 1);
        assert!(!room.playback_degraded && room.last_playback_success_unix_ms > 0);
    }
    {
        let events = harness.output.events.lock().unwrap();
        assert_eq!(events.cancelled, 2);
        assert_eq!(events.finished, 3);
    }
    harness.shutdown().await;
}

#[tokio::test]
async fn a_fresh_uds_subscription_receives_only_new_publications_even_with_an_older_wake() {
    async fn next_id(stream: &mut tonic::Streaming<AudioUtterance>) -> String {
        timeout(TIMEOUT, stream.message())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .utterance_id
    }

    let mut h = Harness::start(running_capture()).await;
    let publish = |id: &str, captured: u64| {
        h.service
            .publish_utterance(AudioUtterance {
                utterance_id: id.into(),
                room_id: "living".into(),
                kind: UtteranceKind::Command.into(),
                captured_at_unix_ms: captured,
                capture_epoch: 0,
                ..Default::default()
            })
            .unwrap()
    };
    let mut old = h
        .client
        .subscribe_utterances(SubscribeUtterancesRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(publish("seen", 10_000));
    assert_eq!(next_id(&mut old).await, "seen");
    assert!(publish("unread", 10_000));

    // Keep the previous subscription alive but unread. A new RPC on a
    // separate UDS connection must start at the tail, even if the old
    // transport has not yet observed its peer disconnecting.
    let path = h._temp.path().join("audio.sock");
    let mut next = connect(path.clone()).await;
    let mut replacement = next
        .subscribe_utterances(SubscribeUtterancesRequest {
            include_ambient: true,
        })
        .await
        .unwrap()
        .into_inner();
    // Detection time precedes publication: a still-recording command or
    // a wall-clock correction can put a new publication before the old wake.
    assert!(publish("in-flight", 8_500));
    assert_eq!(next_id(&mut replacement).await, "in-flight");
    // Broadcast is not a single-consumer queue. An overlapping live
    // subscriber also receives the one publication made during overlap.
    assert_eq!(next_id(&mut old).await, "unread");
    assert_eq!(next_id(&mut old).await, "in-flight");
    drop((old, replacement, next));

    // Synchronize with receiver teardown on the server, not a fixed delay.
    timeout(TIMEOUT, async {
        loop {
            let health = h.client.get_health(Empty {}).await.unwrap().into_inner();
            if health.detail.contains("utterance_subscribers=0;") {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(!publish("no-listener", 11_000));
    let mut cold = connect(path).await;
    let mut restarted = cold
        .subscribe_utterances(SubscribeUtterancesRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(publish("fresh", 11_000));
    assert_eq!(next_id(&mut restarted).await, "fresh");
    let health = cold.get_health(Empty {}).await.unwrap().into_inner();
    assert!(health.detail.contains("utterances_published=4;"));
    assert!(health.detail.contains("utterances_dropped=1;"));
    drop((restarted, cold));
    h.shutdown().await;
}

#[tokio::test]
async fn utterance_subscription_applies_kind_and_capture_epoch_over_uds() {
    let mut harness = Harness::start(running_capture()).await;
    let client = &mut harness.client;
    let mut utterances = client
        .subscribe_utterances(SubscribeUtterancesRequest {
            include_ambient: false,
        })
        .await
        .unwrap()
        .into_inner();
    let event = |capture_epoch, kind| AudioUtterance {
        utterance_id: format!("epoch-{capture_epoch}"),
        capture_epoch,
        kind: kind as i32,
        ..AudioUtterance::default()
    };
    assert!(
        !harness
            .service
            .publish_utterance(event(0, UtteranceKind::Ambient))
            .unwrap()
    );
    let mut ambient = client
        .subscribe_utterances(SubscribeUtterancesRequest {
            include_ambient: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert!(
        harness
            .service
            .publish_utterance(event(0, UtteranceKind::Ambient))
            .unwrap()
    );
    let first_ambient = timeout(TIMEOUT, ambient.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(first_ambient.kind(), UtteranceKind::Ambient);
    assert!(
        harness
            .service
            .publish_utterance(event(0, UtteranceKind::Command))
            .unwrap()
    );
    let first = timeout(TIMEOUT, utterances.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(first.kind(), UtteranceKind::Command);
    client.set_capture_mute(mute(0)).await.unwrap();
    assert!(
        !harness
            .service
            .publish_utterance(event(0, UtteranceKind::Ambient))
            .unwrap()
    );
    assert!(
        !harness
            .service
            .publish_utterance(event(0, UtteranceKind::Command))
            .unwrap()
    );
    harness.control.lock().unwrap().acknowledge_seal(1).unwrap();
    client
        .set_capture_mute(SetCaptureMuteRequest {
            muted: false,
            ..mute(1)
        })
        .await
        .unwrap();
    assert!(
        !harness
            .service
            .publish_utterance(event(2, UtteranceKind::Command))
            .unwrap()
    );
    harness
        .control
        .lock()
        .unwrap()
        .acknowledge_resumed(2)
        .unwrap();
    assert!(
        !harness
            .service
            .publish_utterance(event(0, UtteranceKind::Command))
            .unwrap()
    );
    assert!(
        harness
            .service
            .publish_utterance(event(2, UtteranceKind::Command))
            .unwrap()
    );
    let resumed = timeout(TIMEOUT, utterances.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(resumed.capture_epoch, 2);
    drop(utterances);
    drop(ambient);
    harness.shutdown().await;
}

#[tokio::test]
async fn a_recent_frame_from_another_room_cannot_hide_frozen_or_future_capture() {
    let mut h = Harness::start(running_capture()).await;
    let now = || {
        u64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis(),
        )
        .unwrap()
    };
    let mic = |id: &str, time| MicrophoneRoomStatus {
        room_id: id.into(),
        state: MicCaptureState::Receiving as i32,
        last_frame_unix_ms: time,
        frames_captured: 100,
        last_rms: 0.1,
        wake_peak: Some(nexa_proto::v1::WakePeak {
            score: 0.257,
            threshold: 0.4,
            age_ms: 120,
        }),
        ..Default::default()
    };
    for invalid in [now() - 90_000, now() + 90_000, 0] {
        h.service
            .update_microphones(vec![mic("living", now()), mic("office", invalid)])
            .unwrap();
        let snapshot = h
            .client
            .get_microphones(Empty {})
            .await
            .unwrap()
            .into_inner();
        assert!(snapshot.stale);
        assert_eq!(snapshot.stale_after_ms, 2000);
        assert_eq!(snapshot.microphones[0].state(), MicCaptureState::Receiving);
        assert!(!snapshot.microphones[0].stale);
        let stale = &snapshot.microphones[1];
        let live = &snapshot.microphones[0];
        assert_eq!(
            live.wake_peak.as_ref().unwrap().age_ms,
            live.frame_age_ms.unwrap() + 120
        );
        assert!(stale.wake_peak.is_none());
        assert!(stale.stale);
        assert_eq!(stale.state(), MicCaptureState::Waiting);
        assert_eq!(stale.last_rms, 0.0);
        assert_eq!(stale.frame_age_ms.is_some(), invalid > 0 && invalid < now());
        let health = h.client.get_health(Empty {}).await.unwrap().into_inner();
        assert_eq!(health.state(), HealthState::Degraded);
        assert!(health.detail.contains("stale_rooms=1"));
    }
    let mut old = mic("office", now() - 1_000);
    old.wake_peak.as_mut().unwrap().age_ms = 14_300;
    h.service
        .update_microphones(vec![mic("living", now()), old])
        .unwrap();
    let reading = h
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner();
    assert!(!reading.microphones[1].stale);
    assert!(reading.microphones[1].wake_peak.is_none());
    h.service
        .update_microphones(vec![mic("living", now()), mic("office", now())])
        .unwrap();
    assert!(
        !h.client
            .get_microphones(Empty {})
            .await
            .unwrap()
            .into_inner()
            .stale
    );
    assert_eq!(
        h.client
            .get_health(Empty {})
            .await
            .unwrap()
            .into_inner()
            .state(),
        HealthState::Ok
    );
    h.shutdown().await;
}

#[tokio::test]
async fn transient_open_retries_once_and_never_replays_pcm() {
    let mut h = Harness::start(running_capture()).await;
    for failures in [1, 3] {
        h.output.events.lock().unwrap().transient_opens = failures;
        let receipt = h
            .client
            .play_audio_stream(tokio_stream::iter([chunk("voice", true)]))
            .await;
        let mic = h
            .client
            .get_microphones(Empty {})
            .await
            .unwrap()
            .into_inner()
            .microphones
            .remove(0);
        if failures == 1 {
            assert!(receipt.unwrap().into_inner().completed);
            assert_eq!(mic.playback_open_retries, 1);
            assert_eq!(mic.playback_failures, 0);
            assert!(!mic.playback_degraded);
        } else {
            assert_eq!(receipt.unwrap_err().code(), Code::Unavailable);
            assert_eq!(mic.playback_open_retries, 2);
            assert_eq!(mic.playback_failures, 1);
            assert!(mic.playback_degraded);
        }
        let events = h.output.events.lock().unwrap();
        assert_eq!(events.opens, if failures == 1 { 2 } else { 4 });
        assert_eq!(events.samples, vec![-0.25, 0.5]);
        assert_eq!(events.finished, 1);
    }
    h.shutdown().await;
}

#[tokio::test]
async fn cancellation_during_open_backoff_does_not_reopen_or_degrade_the_device() {
    let mut h = Harness::start(running_capture()).await;
    h.output.events.lock().unwrap().transient_opens = 1;
    let mut player = h.client.clone();
    let task = tokio::spawn(async move {
        player
            .play_audio_stream(tokio_stream::iter([chunk("cancel", true)]))
            .await
    });
    tokio::time::timeout(TIMEOUT, h.output.opening.notified())
        .await
        .unwrap();
    h.client
        .cancel_playback(CancelPlaybackRequest {
            zone_id: "living-speakers".into(),
            barge_in_token: "cancel".into(),
        })
        .await
        .unwrap();
    assert!(!task.await.unwrap().unwrap().into_inner().completed);
    let mic = h
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner()
        .microphones
        .remove(0);
    assert_eq!((mic.playback_failures, mic.playback_open_retries), (0, 0));
    assert!(!mic.playback_degraded);
    assert_eq!(h.output.events.lock().unwrap().opens, 1);
    h.shutdown().await;
}

#[tokio::test]
async fn repeated_protocol_errors_recover_only_after_quiet_and_control_failure_over_uds() {
    use nexa_audiod::dsp::FRAME_SAMPLES;
    use nexa_audiod::hw::simulation::Simulation;
    use nexa_audiod::ring::CaptureProducer;
    use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
    use nexa_audiod::traits::{CaptureCounters, CaptureSource, DspProbe};
    use nexa_config::{RoomDefinition, XvfTuning};

    struct Fault;
    #[tonic::async_trait]
    impl DspProbe for Fault {
        async fn read_azimuth(&self) -> Option<f32> {
            None
        }
        async fn control_stalled(&self) -> bool {
            true
        }
        async fn unmuted_for_recovery(&self) -> bool {
            true
        }
    }

    struct Source(Arc<Mutex<Vec<&'static str>>>);
    impl CaptureSource for Source {
        async fn start(&mut self) -> Result<(), AudioError> {
            self.0.lock().unwrap().push("start");
            Ok(())
        }

        async fn run(
            &mut self,
            mut producer: CaptureProducer,
            _: Arc<CaptureCounters>,
        ) -> Result<(), AudioError> {
            // Model a quiet but live mic while output and control fail.
            // Completely identical input would also trigger capture repair.
            let mut quiet = [0.001; FRAME_SAMPLES];
            quiet[FRAME_SAMPLES - 1] = 1. / 32768.;
            loop {
                tokio::time::sleep(Duration::from_millis(15)).await;
                quiet[FRAME_SAMPLES - 1] *= -1.;
                if producer.push(&quiet).await.is_err() {
                    return Ok(());
                }
            }
        }

        async fn stop(&mut self) -> Result<(), AudioError> {
            self.0.lock().unwrap().push("stop");
            Ok(())
        }

        fn supports_dead_isoch_watchdog(&self) -> bool {
            true
        }
        fn dsp_probe(&self) -> Option<Arc<dyn DspProbe>> {
            Some(Arc::new(Fault))
        }
        async fn reset_stalled_usb(
            &mut self,
            permit: nexa_audiod::traits::RecoveryPermit,
        ) -> Result<bool, AudioError> {
            assert!(permit());
            self.0.lock().unwrap().push("reset");
            Ok(true)
        }
    }

    let mut h = Harness::with_zone(running_capture(), "zone_living").await;
    let mut part = chunk("speaker", true);
    part.zone_id = "zone_living".into();
    h.output.events.lock().unwrap().usb_faults = 2;
    let error = h
        .client
        .play_audio_stream(tokio_stream::iter([part.clone()]))
        .await
        .unwrap_err();
    assert_eq!(error.code(), Code::Unavailable);
    let room = RoomDefinition {
        room_id: "living".into(),
        name: "living".into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 2,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.0,
            pp_attns_mode: 1,
            pp_attns_slope: 1.0,
            pp_min_nn: 0.4,
        },
    };
    let calls = Arc::new(Mutex::new(Vec::new()));
    let (stop, shutdown) = tokio::sync::watch::channel(false);
    let worker = tokio::spawn(
        RoomPipeline::new(&room, Source(calls.clone()), Simulation, Simulation, 0.4).run(
            h.service.clone(),
            Arc::new(SharedShadow::new(Simulation)),
            shutdown,
        ),
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(*calls.lock().unwrap(), ["start"]);
    // Move the test clock in sub-frame-deadline steps with live capture in between.
    for _ in 0..32 {
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::time::resume();
        tokio::time::sleep(Duration::from_millis(45)).await;
    }
    timeout(TIMEOUT, async {
        while calls.lock().unwrap().len() < 4 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(*calls.lock().unwrap(), ["start", "stop", "reset", "start"]);
    assert_eq!(h.output.events.lock().unwrap().opens, 2);
    assert!(h.output.events.lock().unwrap().samples.is_empty());
    let before = h
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner();
    assert!(before.microphones[0].playback_degraded);
    // Only a new TTS request may play samples or clear the alert.
    let receipt = h
        .client
        .play_audio_stream(tokio_stream::iter([part]))
        .await
        .unwrap()
        .into_inner();
    assert!(receipt.completed);
    assert_eq!(h.output.events.lock().unwrap().samples, [-0.25, 0.5]);
    let after = h
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner();
    assert!(!after.microphones[0].playback_degraded);
    stop.send_replace(true);
    timeout(TIMEOUT, worker).await.unwrap().unwrap().unwrap();
    h.shutdown().await;
}
