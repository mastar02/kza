//! The real room task and the real UDS service, with a synthetic source only.
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper_util::rt::TokioIo;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::capture_seal::{CaptureControl, CaptureError, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, DisabledShadow, ShadowStt, VadEngine, WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_client::AudioServiceClient;
use nexa_proto::v1::audio_service_server::AudioServiceServer;
use nexa_proto::v1::{
    AudioUtterance, CommandTailState as State, Empty, PlayAudioChunk, SubscribeUtterancesRequest,
    UtteranceKind, WaitForCommandTailRequest as Query, ZoneState,
};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, watch};
use tokio::time::timeout;
use tokio_stream::wrappers::{ReceiverStream, UnixListenerStream};
use tonic::transport::{Channel, Endpoint, Server};
use tower::service_fn;

#[path = "command_tail/followup_producer.rs"]
mod followup_producer;
#[path = "command_tail/latency.rs"]
mod latency;

#[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#[path = "command_tail/followup_audio.rs"]
mod followup_audio;

enum Input {
    #[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
    Pcm(Box<[f32; FRAME_SAMPLES]>),
    Frame(f32),
    RoomTone(u32),
    Gap,
    Disconnect,
}

struct Source(mpsc::Receiver<Input>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(input) = self.0.recv().await {
            let block = match input {
                #[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
                Input::Pcm(block) => *block,
                Input::Frame(level) => [level; FRAME_SAMPLES],
                // Low, nonzero synthetic PCM16 noise, never a wake or speech.
                Input::RoomTone(mut seed) => std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((seed >> 27) as f32 - 16.0) / 32768.0
                }),
                Input::Gap => {
                    sink.mark_discontinuity();
                    // Use nonzero samples so the digital-blank veto cannot
                    // accidentally cover a missing discontinuity signal.
                    [0.001; FRAME_SAMPLES]
                }
                Input::Disconnect => return Err(AudioError::Unavailable),
            };
            sink.push(&block)
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Detector;

impl VadEngine for Detector {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0.01 { 0.9 } else { 0.0 })
    }
}

impl WakeEngine for Detector {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0.5 { 0.9 } else { 0.0 })
    }
}

fn room(id: &str) -> RoomDefinition {
    RoomDefinition {
        room_id: id.into(),
        name: id.into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 1,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.0,
            pp_attns_mode: 1,
            pp_attns_slope: 1.0,
            pp_min_nn: 0.4,
        },
    }
}

fn query(u: &AudioUtterance) -> Query {
    Query {
        utterance_id: u.utterance_id.clone(),
        room_id: u.room_id.clone(),
        capture_epoch: u.capture_epoch,
    }
}

async fn inspect(mut client: AudioServiceClient<Channel>, key: Query) -> State {
    client
        .wait_for_command_tail(key)
        .await
        .unwrap()
        .into_inner()
        .state()
}

async fn frames(tx: &mpsc::Sender<Input>, count: usize, sample: f32) {
    for _ in 0..count {
        tx.send(Input::Frame(sample)).await.unwrap();
    }
}

async fn room_tone(tx: &mpsc::Sender<Input>, count: usize) {
    for i in 0..count {
        tx.send(Input::RoomTone(i as u32)).await.unwrap();
    }
}

struct Lab {
    service: Arc<AudioService<Ma1260, Simulation>>,
    client: AudioServiceClient<Channel>,
    events: tonic::Streaming<AudioUtterance>,
    server: tokio::task::JoinHandle<Result<(), tonic::transport::Error>>,
    _temp: tempfile::TempDir,
}

impl Lab {
    async fn processed(&self, id: &str, count: u64) {
        let mut client = self.client.clone();
        loop {
            let snapshot = client.get_microphones(Empty {}).await.unwrap().into_inner();
            if let Some(mic) = snapshot.microphones.iter().find(|m| m.room_id == id) {
                assert_eq!(mic.recoveries, 0, "unexpected capture restart in {id}");
                if mic.frames_captured >= count {
                    return;
                }
            }
            tokio::task::yield_now().await;
        }
    }

    async fn stop(self) {
        self.server.abort();
        assert!(self.server.await.unwrap_err().is_cancelled());
    }
}

async fn lab() -> Lab {
    lab_with_zones(true, []).await
}

async fn lab_with_zones(barge_in: bool, zones: impl IntoIterator<Item = ZoneState>) -> Lab {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    lab_with_control(barge_in, zones, capture).await
}

async fn lab_with_control(
    barge_in: bool,
    zones: impl IntoIterator<Item = ZoneState>,
    capture: CaptureControl,
) -> Lab {
    let service = Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            zones,
        )
        .unwrap()
        .with_barge_in(barge_in),
    );
    let temp = tempfile::Builder::new()
        .prefix("nexa-tail-")
        .tempdir_in("/tmp")
        .unwrap();
    let path = temp.path().join("audio.sock");
    let incoming = UnixListenerStream::new(UnixListener::bind(&path).unwrap());
    let rpc = AudioServiceServer::from_arc(service.clone());
    let server = tokio::spawn(async move {
        Server::builder()
            .add_service(rpc)
            .serve_with_incoming(incoming)
            .await
    });
    let channel = Endpoint::from_static("http://localhost")
        .connect_with_connector(service_fn(move |_| {
            let path = path.clone();
            async move { UnixStream::connect(path).await.map(TokioIo::new) }
        }))
        .await
        .unwrap();
    let mut client = AudioServiceClient::new(channel);
    let events = client
        .subscribe_utterances(SubscribeUtterancesRequest::default())
        .await
        .unwrap()
        .into_inner();
    Lab {
        service,
        client,
        events,
        server,
        _temp: temp,
    }
}

struct Turn {
    command: AudioUtterance,
    tx: mpsc::Sender<Input>,
    stop: watch::Sender<bool>,
    worker: tokio::task::JoinHandle<Result<(), CaptureError>>,
}

impl Turn {
    async fn stop(self) {
        self.stop.send_replace(true);
        self.worker.await.unwrap().unwrap();
    }
}

async fn cue(tx: &mpsc::Sender<Input>) {
    frames(tx, 1, 0.8).await;
    frames(tx, 5, 0.04).await;
    frames(tx, 8, 0.0).await;
}

async fn command(lab: &mut Lab) -> Turn {
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let worker = tokio::spawn(
        RoomPipeline::new(&room("living"), Source(rx), Detector, Detector, 0.4).run(
            lab.service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    cue(&tx).await;
    let command = lab.events.message().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    assert_eq!(command.pcm_f32le.len(), 14 * FRAME_SAMPLES * 4);
    Turn {
        command,
        tx,
        stop,
        worker,
    }
}

async fn exercise(quiet: usize, voiced: usize, loss: Option<Input>, expected: State) {
    let mut lab = lab().await;
    let client = lab.client.clone();
    let turn = command(&mut lab).await;
    let tx = &turn.tx;
    let key = query(&turn.command);
    let gap = matches!(loss, Some(Input::Gap));
    let send = async {
        room_tone(tx, quiet).await;
        if gap {
            lab.processed("living", 14 + quiet as u64).await;
        }
        if let Some(fault) = loss {
            tx.send(fault).await.unwrap();
        } else {
            frames(tx, voiced, 0.04).await;
        }
    };
    let (a, b, ()) = tokio::join!(
        inspect(client.clone(), key.clone()),
        inspect(client.clone(), key.clone()),
        send
    );
    assert_eq!(
        (a, b),
        (expected, expected),
        "silence {quiet}, speech {voiced}"
    );
    if gap {
        // Complete 24 clean frames across the loss without a device
        // restart. They must never join into one quiet observation. The
        // 25th is a fence because health updates before model inference.
        room_tone(tx, 25 - quiet).await;
        lab.processed("living", 14 + 25).await;
    }
    assert_eq!(inspect(client.clone(), key).await, expected);
    if voiced >= 3 {
        frames(tx, 8, 0.0).await;
        let follow = lab.events.message().await.unwrap().unwrap();
        assert_eq!(follow.kind(), UtteranceKind::FollowUp);
        assert_eq!(follow.follow_up_of, turn.command.utterance_id);
        room_tone(tx, 24).await;
        assert_eq!(inspect(client, query(&follow)).await, State::Quiet);
    }
    turn.stop().await;
    lab.stop().await;
}

#[tokio::test]
async fn command_tail_uds_silence_and_late_phrases() {
    timeout(Duration::from_secs(10), async {
        exercise(24, 0, None, State::Quiet).await;
        for pause in [3, 11, 19, 22] {
            exercise(pause, 2, None, State::Continued).await;
        }
        exercise(23, 1, None, State::Unspecified).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn command_tail_uds_digital_blanks_cannot_prove_quiet() {
    timeout(Duration::from_secs(8), async {
        for (before, blank) in [(0, 24), (10, 14), (22, 2), (23, 1), (9, 1)] {
            let mut lab = lab().await;
            let turn = command(&mut lab).await;
            room_tone(&turn.tx, before).await;
            frames(&turn.tx, blank, 0.0).await;
            room_tone(&turn.tx, 24 - before - blank).await;
            assert_eq!(
                inspect(lab.client.clone(), query(&turn.command)).await,
                State::Unspecified,
                "digital blank starting at {before} for {blank} frames"
            );
            turn.stop().await;
            lab.stop().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn command_tail_uds_digital_blank_does_not_hide_later_voice() {
    timeout(Duration::from_secs(8), async {
        for pause in [3, 11, 19, 22] {
            let mut lab = lab().await;
            let turn = command(&mut lab).await;
            frames(&turn.tx, pause, 0.0).await;
            frames(&turn.tx, 2, 0.04).await;
            assert_eq!(
                inspect(lab.client.clone(), query(&turn.command)).await,
                State::Continued,
                "speech after {pause} frames"
            );
            turn.stop().await;
            lab.stop().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn command_tail_uds_only_local_playback_can_mask_the_tail_without_matching_echo() {
    timeout(Duration::from_secs(8), async {
        for (room, barge_in, expected) in [
            ("hall", true, State::Quiet),
            ("living", false, State::Unspecified),
            ("living", true, State::Unspecified),
        ] {
            let zones = [("living", 1), ("hall", 2)].map(|(id, n)| ZoneState {
                zone_id: format!("zone_{id}"),
                room_id: id.into(),
                ma1260_zone: n,
                ..Default::default()
            });
            let mut lab = lab_with_zones(barge_in, zones).await;
            let turn = command(&mut lab).await;
            // Keep an output stream open across a few microphone blocks.
            // The speaker's tone is unrelated to the low-level room noise.
            let packet = PlayAudioChunk {
                playback_id: "synthetic-output".into(),
                zone_id: format!("zone_{room}"),
                barge_in_token: "synthetic".into(),
                sample_rate: 24_000,
                pcm_f32le: (0..960)
                    .flat_map(|n| {
                        let tone = if n % 12 < 6 { 0.05_f32 } else { -0.05 };
                        tone.to_le_bytes()
                    })
                    .collect(),
                ..Default::default()
            };
            let (chunks, stream) = mpsc::channel(2);
            chunks.send(packet.clone()).await.unwrap();
            let mut client = lab.client.clone();
            let playback = tokio::spawn(async move {
                client
                    .play_audio_stream(ReceiverStream::new(stream))
                    .await
                    .unwrap()
                    .into_inner()
            });
            loop {
                assert!(!playback.is_finished());
                let zones = lab
                    .client
                    .get_zones(Empty {})
                    .await
                    .unwrap()
                    .into_inner()
                    .zones;
                if zones.iter().any(|z| z.speaking && z.room_id == room) {
                    break;
                }
                tokio::task::yield_now().await;
            }
            room_tone(&turn.tx, 3).await;
            lab.processed("living", 17).await;
            chunks
                .send(PlayAudioChunk {
                    is_final: true,
                    ..packet
                })
                .await
                .unwrap();
            assert!(playback.await.unwrap().completed);
            room_tone(&turn.tx, 21).await;
            lab.processed("living", 38).await;
            assert_eq!(
                inspect(lab.client.clone(), query(&turn.command)).await,
                expected,
                "speaker in {room}, barge-in {barge_in}"
            );
            turn.stop().await;
            lab.stop().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn command_tail_uds_distinct_followup_window() {
    timeout(
        Duration::from_secs(5),
        exercise(3, 4, None, State::Continued),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn command_tail_uds_lost_input_is_never_quiet() {
    timeout(Duration::from_secs(5), async {
        for fault in [Input::Gap, Input::Disconnect] {
            exercise(12, 0, Some(fault), State::Unspecified).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn command_tail_uds_held_rescue_uses_the_original_endpoint() {
    timeout(Duration::from_secs(6), async {
        let mut lab = lab().await;
        let arbiter = WakeArbiter::default();
        let (stop, shutdown) = watch::channel(false);
        let start = |id: &str| {
            let (tx, rx) = mpsc::channel(64);
            let pipe = RoomPipeline::new(&room(id), Source(rx), Detector, Detector, 0.4)
                .with_arbiter(arbiter.clone());
            let worker = tokio::spawn(pipe.run(
                lab.service.clone(),
                Arc::new(SharedShadow::new(DisabledShadow)),
                shutdown.clone(),
            ));
            (tx, worker)
        };
        let (peer, hall) = start("hall");
        let (mine, living) = start("living");
        frames(&peer, 1, 0.95).await;
        frames(&peer, 1, 0.0).await;
        lab.processed("hall", 2).await;
        frames(&mine, 1, 0.8).await;
        frames(&mine, 4, 0.2).await;
        frames(&mine, 18, 0.0).await;
        lab.processed("living", 23).await;
        // Only the reserved room hears these words. The louder room has
        // not yet released its claim, so no UDS reader has the ID yet.
        frames(&mine, 2, 0.04).await;
        frames(&mine, 1, 0.0).await;
        lab.processed("living", 26).await;
        frames(&peer, 36, 0.0).await;
        lab.processed("hall", 38).await;
        frames(&mine, 4, 0.0).await;
        let event = lab.events.message().await.unwrap().unwrap();
        assert_eq!(event.room_id, "living");
        assert_eq!(event.kind(), UtteranceKind::RecoveredCommand);
        assert_eq!(
            inspect(lab.client.clone(), query(&event)).await,
            State::Continued
        );
        stop.send_replace(true);
        hall.await.unwrap().unwrap();
        living.await.unwrap().unwrap();
        lab.stop().await;
    })
    .await
    .unwrap();
}

#[derive(Default)]
struct SecondView(f32);

impl WakeEngine for SecondView {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.0 = if (samples[0] - 0.3).abs() < 1e-4 {
            0.81
        } else {
            0.0
        };
        Detector.wake_score(samples)
    }

    fn additional_score(&self) -> Option<f32> {
        Some(self.0)
    }
}

struct Verifier(Arc<tokio::sync::Notify>, mpsc::Receiver<()>);

impl ShadowStt for Verifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.0.notify_one();
        self.1.blocking_recv().ok_or(AudioError::Unavailable)?;
        Ok("verified".into())
    }
}

#[tokio::test]
async fn command_tail_uds_secondary_observes_speech_during_verification() {
    timeout(Duration::from_secs(6), async {
        let mut lab = lab().await;
        let (stop, shutdown) = watch::channel(false);
        let (tx, rx) = mpsc::channel(64);
        let verifying = Arc::new(tokio::sync::Notify::new());
        let (release, held) = mpsc::channel(1);
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                Source(rx),
                Detector,
                SecondView::default(),
                0.4,
            )
            .run(
                lab.service.clone(),
                Arc::new(SharedShadow::new(Verifier(verifying.clone(), held))),
                shutdown,
            ),
        );
        frames(&tx, 24, 0.001).await;
        frames(&tx, 10, 0.04).await;
        frames(&tx, 1, 0.3).await;
        frames(&tx, 14, 0.04).await;
        frames(&tx, 11, 0.001).await;
        verifying.notified().await;
        frames(&tx, 2, 0.04).await;
        frames(&tx, 1, 0.0).await;
        lab.processed("living", 63).await;
        release.send(()).await.unwrap();
        let event = lab.events.message().await.unwrap().unwrap();
        assert_eq!(event.kind(), UtteranceKind::MultiRateWake);
        assert_eq!(event.parakeet_shadow_text, "verified");
        assert_eq!(
            inspect(lab.client.clone(), query(&event)).await,
            State::Continued
        );
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        lab.stop().await;
    })
    .await
    .unwrap();
}
