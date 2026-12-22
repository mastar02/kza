//! FT460. One synthetic audiod and one loopback house outlive two Brain instances.
//! This is a controlled handoff, not process death. An old HTTP worker can still
//! finish. Keep its ledger solely to inspect that late receipt.
use super::*;
use nexa_audiod::{
    capture_seal::{CaptureControl, CaptureState},
    dsp::FRAME_SAMPLES,
    grpc::AudioService,
    hw::{amp::Ma1260, simulation::Simulation},
    ring::CaptureProducer,
    runtime::{RoomPipeline, SharedShadow},
    traits::{AudioError, CaptureCounters, CaptureSource, VadEngine, WakeEngine},
};
use nexa_brain::{
    Brain, Dependencies, HomeDependencies,
    clients::{MlClient, StreamOf, UdsAudio, audio_channel},
    control::Control,
};
use nexa_config::{LoadedBundle, Ma1260Connection};
use nexa_ha::{ActionStatus, ControlService};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering::SeqCst},
};
use tokio::sync::{Notify, mpsc, watch};
use tokio_stream::wrappers::UnixListenerStream;
use tonic::Status;
use v1::{
    audio_service_client::AudioServiceClient,
    audio_service_server::{AudioService as AudioRpc, AudioServiceServer},
    brain_control_service_server::BrainControlService,
};

type Capture<T> = std::result::Result<T, AudioError>;
type Rpc<T> = std::result::Result<T, Status>;
const QUIET: f32 = 0.001;
const WAKE: f32 = 0.09375;

struct Source(mpsc::Receiver<f32>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Capture<()> {
        Ok(())
    }
    async fn stop(&mut self) -> Capture<()> {
        Ok(())
    }
    async fn run(&mut self, mut producer: CaptureProducer, _: Arc<CaptureCounters>) -> Capture<()> {
        loop {
            let level = match tokio::time::timeout(Duration::from_millis(80), self.0.recv()).await {
                Ok(Some(level)) => level,
                Ok(None) => return Ok(()),
                Err(_) => QUIET,
            };
            producer
                .push(&[level; FRAME_SAMPLES])
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
    }
}

#[derive(Debug)]
struct Script;

impl VadEngine for Script {
    fn speech_probability(&mut self, pcm: &[f32]) -> Capture<f32> {
        Ok(if pcm[0] == QUIET { 0.0 } else { 0.9 })
    }
}
impl WakeEngine for Script {
    fn wake_score(&mut self, pcm: &[f32]) -> Capture<f32> {
        Ok(if pcm[0] == WAKE { 0.98 } else { 0.0 })
    }
}

async fn capture(tx: &mpsc::Sender<f32>, body: f32) -> Result {
    // Real endpoint and 24-frame tail. Only the synthetic body peak differs.
    let mut levels = [QUIET; 70];
    levels[26..30].fill(0.0625);
    levels[30] = WAKE;
    levels[31..37].fill(body);
    for level in levels {
        tx.send(level).await?;
    }
    Ok(())
}

#[tonic::async_trait]
impl MlClient for Script {
    async fn transcribe(&self, req: v1::TranscribeRequest) -> Rpc<v1::TranscribeResponse> {
        let (samples, []) = req.pcm_f32le.as_chunks::<4>() else {
            return Err(Status::invalid_argument("partial synthetic sample"));
        };
        let peak = samples
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .fold(0.0, f32::max);
        let text = match peak {
            0.125 => ON,
            0.25 => OFF,
            _ => return Err(Status::invalid_argument("unknown synthetic signal")),
        };
        Ok(v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            model_id: "whisper-v3-turbo".into(),
            ..Default::default()
        })
    }

    async fn synthesize(
        &self,
        req: v1::SynthesizeRequest,
    ) -> Rpc<StreamOf<Rpc<v1::TtsAudioChunk>>> {
        if req.text != ACCEPTED {
            return Err(Status::invalid_argument("unexpected synthetic reply"));
        }
        Ok(Box::pin(futures_util::stream::iter([Ok(
            v1::TtsAudioChunk {
                sequence: 0,
                sample_rate: 24_000,
                pcm_f32le: 0.25_f32.to_le_bytes().to_vec(),
                is_final: true,
            },
        )])))
    }

    async fn embed_speaker(&self, _: v1::EmbedSpeakerRequest) -> Rpc<v1::SpeakerEmbeddingResponse> {
        Err(Status::unimplemented("no speaker profiles"))
    }

    async fn embed_text(&self, _: v1::EmbedTextRequest) -> Rpc<v1::BatchEmbeddingResponse> {
        Err(Status::unimplemented("no embeddings"))
    }
}

async fn open(
    cfg: &LoadedBundle,
) -> Result<(Arc<Brain>, ControlService, tokio::task::JoinHandle<()>)> {
    let home = HomeDependencies::new(cfg, "ha-test-token")?;
    let ledger = home.control.clone();
    let brain = Brain::open(
        cfg.clone(),
        Dependencies {
            audio: Arc::new(UdsAudio(AudioServiceClient::new(audio_channel(
                &cfg.core.paths.runtime_dir.join("audio.sock"),
            )))),
            ml: Arc::new(Script),
            home: Some(home),
            memory: None,
            clock: Arc::new(nexa_household::SystemClock::default()),
        },
    )
    .await?;
    let worker = tokio::spawn(Arc::clone(&brain).run_voice());
    let control = Control(brain.clone());
    loop {
        let detail = control
            .get_health(Request::new(v1::Empty {}))
            .await?
            .into_inner()
            .detail;
        if detail.contains("voice_stream=connected") {
            assert!(detail.split("; ").any(|x| x == "voice_admitted=0"));
            return Ok((brain, ledger, worker));
        }
        tokio::task::yield_now().await;
    }
}

#[derive(Default)]
struct Lamp {
    on: AtomicBool,
    seen_on: AtomicBool,
    reached: Notify,
}

async fn held_house() -> (MockServer, Arc<Lamp>, std::sync::mpsc::Sender<()>) {
    let ha = MockServer::start().await;
    let lamp = Arc::new(Lamp::default());
    let state = lamp.clone();
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .respond_with(move |_: &wiremock::Request| {
            let on = state.on.load(SeqCst);
            state.seen_on.fetch_or(on, SeqCst);
            ResponseTemplate::new(200).set_body_json(json!({
                "entity_id":"light.grupo_living", "state": if on {"on"} else {"off"}, "attributes":{}
            }))
        })
        .mount(&ha).await;
    let (release, gate) = std::sync::mpsc::channel();
    let gate = Arc::new(Mutex::new(gate));
    for (op, on) in [("turn_on", true), ("turn_off", false)] {
        let state = lamp.clone();
        let gate = gate.clone();
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{op}")))
            .and(body_json(json!({"entity_id":"light.grupo_living"})))
            .respond_with(move |_: &wiremock::Request| {
                state.on.store(on, SeqCst);
                if on {
                    // Wiremock's synchronous responder runs off the test runtime.
                    // Only a test deadline or dropping the sender can bypass release.
                    state.reached.notify_one();
                    if !gate
                        .lock()
                        .is_ok_and(|rx| rx.recv_timeout(Duration::from_secs(15)).is_ok())
                    {
                        return ResponseTemplate::new(503);
                    }
                }
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .up_to_n_times(1)
            .expect(1)
            .mount(&ha)
            .await;
    }
    (ha, lamp, release)
}

async fn counts(
    brain: &Arc<Brain>,
    service: &AudioService<Ma1260, Simulation>,
    admitted: u64,
    published: u64,
) -> Result {
    let detail = Control(brain.clone())
        .get_health(Request::new(v1::Empty {}))
        .await?
        .into_inner()
        .detail;
    for field in [
        "stream_losses=0",
        "duplicate_captures=0",
        "voice_rejected=0",
        "stale_captures=0",
        &format!("voice_admitted={admitted}"),
    ] {
        assert!(detail.split("; ").any(|x| x == field), "{field}");
    }
    let wake = service
        .get_microphones(Request::new(v1::Empty {}))
        .await?
        .into_inner()
        .microphones
        .into_iter()
        .find(|mic| mic.room_id == "living")
        .and_then(|mic| mic.wake)
        .ok_or("missing room counters")?;
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (published, published, published, 0)
    );
    Ok(())
}

async fn scenario() -> Result {
    let (ha, lamp, release) = held_house().await;
    let dir = tempfile::tempdir_in("/tmp")?;
    let mut cfg = support::bundle(dir.path())?;
    cfg.core.memory.ambient_enabled = false;
    cfg.core.home_assistant.url = ha.uri();
    // Hold the response past Brain shutdown without racing a transport timeout.
    cfg.core.home_assistant.timeout_ms = 15_000;
    std::fs::create_dir_all(&cfg.core.paths.runtime_dir)?;
    let listener = tokio::net::UnixListener::bind(cfg.core.paths.runtime_dir.join("audio.sock"))?;
    let mut capture_control = CaptureControl::restore(CaptureState::default(), true)?;
    capture_control.acknowledge_resumed(0)?;
    let service = Arc::new(AudioService::new(
        Arc::new(Mutex::new(capture_control)),
        Ma1260::new(Ma1260Connection::Simulation),
        Simulation,
        [v1::ZoneState {
            zone_id: "zone_living".into(),
            room_id: "living".into(),
            ma1260_zone: 1,
            ..Default::default()
        }],
    )?);
    let (stop, mut shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(4);
    let room = cfg
        .rooms
        .rooms
        .iter()
        .find(|room| room.room_id == "living")
        .ok_or("missing room")?;
    let audio = tokio::spawn(
        RoomPipeline::new(room, Source(rx), Script, Script, 0.40)
            .with_quiet_context()
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(Simulation)),
                shutdown.clone(),
            ),
    );
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(AudioServiceServer::from_arc(service.clone()))
            .serve_with_incoming_shutdown(UnixListenerStream::new(listener), async move {
                let _ = shutdown.changed().await;
            }),
    );

    let (first, old, worker) = open(&cfg).await?;
    let mut prior = first.events.subscribe();
    let retired = Arc::downgrade(&first);
    capture(&tx, 0.125).await?;
    lamp.reached.notified().await;
    counts(&first, &service, 1, 1).await?;
    assert!(lamp.on.load(SeqCst));
    assert!(old.recent(1).is_empty());
    first.shutdown();
    worker.await?;
    drop(first);
    assert!(retired.upgrade().is_none());

    let (second, fresh, worker) = open(&cfg).await?;
    let mut events = second.events.subscribe();
    assert!(old.recent(1).is_empty());
    assert!(lamp.on.load(SeqCst));
    counts(&second, &service, 0, 1).await?;
    release.send(())?;
    let first_id = loop {
        let e = prior.recv().await?;
        if e.kind() == Event::Turn
            && serde_json::from_str::<Value>(&e.payload_json)?["status"] == "action_recorded"
        {
            break e.conversation_id;
        }
    };
    let prior_receipts = old.recent(2);
    assert_eq!(prior_receipts.len(), 1);
    let previous = &prior_receipts[0];
    assert_eq!(previous.status, ActionStatus::Accepted);
    assert_eq!(previous.operation, "turn_on");
    assert_eq!(previous.entity_id, "light.grupo_living");
    let missing = Control(second.clone())
        .get_home_action_receipt(Request::new(v1::GetHomeActionReceiptRequest {
            actor: Some(actor(Role::Operator, &[P::HomeRead])),
            request_id: previous.request_id.clone(),
        }))
        .await
        .err()
        .ok_or("previous receipt visible in new ledger")?;
    assert_eq!(missing.code(), Code::NotFound);
    assert!(fresh.recent(1).is_empty());
    assert_eq!(posts(&ha).await?, ["turn_on"]);

    // The new request must see the first POST in the simulated house.
    lamp.seen_on.store(false, SeqCst);
    capture(&tx, 0.25).await?;
    let second_id = loop {
        let e = events.recv().await?;
        if e.kind() == Event::Tts
            && serde_json::from_str::<Value>(&e.payload_json)?["status"] == "completed"
        {
            break e.conversation_id;
        }
    };
    assert!(!first_id.is_empty() && !second_id.is_empty() && first_id != second_id);
    counts(&second, &service, 1, 2).await?;
    assert!(lamp.seen_on.load(SeqCst));
    assert!(!lamp.on.load(SeqCst));
    second.shutdown();
    worker.await?;
    drop(second);
    stop.send_replace(true);
    audio.await??;
    server.await??;
    let receipts = fresh.recent(2);
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].operation, "turn_off");
    assert_eq!(receipts[0].status, ActionStatus::Accepted);
    assert_eq!(receipts[0].entity_id, previous.entity_id);
    assert_eq!(old.recent(2), prior_receipts);
    assert_ne!(receipts[0].request_id, previous.request_id);
    assert!(fresh.lookup(&previous.request_id).is_none());
    assert_eq!(posts(&ha).await?, ["turn_on", "turn_off"]);
    Ok(())
}

#[tokio::test]
async fn late_receipt_stays_with_the_old_brain_across_a_live_audio_handoff() -> Result {
    tokio::time::timeout(Duration::from_secs(12), scenario()).await?
}
