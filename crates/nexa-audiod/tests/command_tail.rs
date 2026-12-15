//! The real room task and the real UDS service, with a synthetic source only.
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper_util::rt::TokioIo;
use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, DisabledShadow, VadEngine, WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_client::AudioServiceClient;
use nexa_proto::v1::audio_service_server::AudioServiceServer;
use nexa_proto::v1::{
    AudioUtterance, CommandTailState as State, SubscribeUtterancesRequest, UtteranceKind,
    WaitForCommandTailRequest as Query,
};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, watch};
use tokio::time::timeout;
use tokio_stream::wrappers::UnixListenerStream;
use tonic::transport::{Channel, Endpoint, Server};
use tower::service_fn;

enum Input {
    Frame(f32),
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
            let level = match input {
                Input::Frame(level) => level,
                Input::Gap => {
                    sink.mark_discontinuity();
                    0.0
                }
                Input::Disconnect => return Err(AudioError::Unavailable),
            };
            sink.push(&[level; FRAME_SAMPLES])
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

fn room() -> RoomDefinition {
    RoomDefinition {
        room_id: "living".into(),
        name: "living".into(),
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

async fn exercise(quiet: usize, voiced: usize, loss: Option<Input>, expected: State) {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let service = Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap(),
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
    let mut events = client
        .subscribe_utterances(SubscribeUtterancesRequest::default())
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let worker = tokio::spawn(
        RoomPipeline::new(&room(), Source(rx), Detector, Detector, 0.4).run(
            service,
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    frames(&tx, 1, 0.8).await;
    frames(&tx, 5, 0.04).await;
    frames(&tx, 8, 0.0).await;
    let u = events.message().await.unwrap().unwrap();
    assert_eq!(u.kind(), UtteranceKind::Command);
    assert_eq!(u.pcm_f32le.len(), 14 * FRAME_SAMPLES * 4);
    let key = query(&u);
    let send = async {
        frames(&tx, quiet, 0.0).await;
        if let Some(fault) = loss {
            tx.send(fault).await.unwrap();
        } else {
            frames(&tx, voiced, 0.04).await;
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
    assert_eq!(inspect(client.clone(), key).await, expected);
    if voiced >= 3 {
        frames(&tx, 8, 0.0).await;
        let follow = events.message().await.unwrap().unwrap();
        assert_eq!(follow.kind(), UtteranceKind::FollowUp);
        assert_eq!(follow.follow_up_of, u.utterance_id);
        frames(&tx, 24, 0.0).await;
        assert_eq!(inspect(client, query(&follow)).await, State::Quiet);
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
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
