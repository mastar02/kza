//! Only synthetic PCM, scripted live STT and loopback HTTP. No fixtures
//! from review, no memory service, no identity or cloud calls.
use super::*;
use crate::{
    BrainError, Dependencies, HomeDependencies,
    clients::{AudioClient, MlClient, StreamOf},
};
use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
use nexa_household::Clock;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use tokio_stream::wrappers::ReceiverStream;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};

pub(super) type Check<T = ()> = Result<T, BrainError>;
const NOW: i64 = 1_800_000_000_000;

#[derive(Debug)]
struct ManualClock(AtomicI64, AtomicU64);

impl Clock for ManualClock {
    fn now(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
    fn monotonic(&self) -> Duration {
        Duration::from_millis(self.1.load(Ordering::SeqCst))
    }
}

type Reply = oneshot::Sender<Result<TranscribeResponse, Status>>;

#[derive(Debug)]
struct Probe {
    requests: mpsc::UnboundedSender<(TranscribeRequest, Reply)>,
    spoken: mpsc::UnboundedSender<String>,
}

#[tonic::async_trait]
impl MlClient for Probe {
    async fn transcribe(&self, request: TranscribeRequest) -> Result<TranscribeResponse, Status> {
        let (tx, rx) = oneshot::channel();
        self.requests
            .send((request, tx))
            .map_err(|_| Status::cancelled("lab ended"))?;
        rx.await.map_err(|_| Status::cancelled("lab ended"))?
    }

    async fn synthesize(
        &self,
        request: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        self.spoken
            .send(request.text)
            .map_err(|_| Status::cancelled("lab ended"))?;
        Ok(Box::pin(futures_util::stream::iter([Ok(
            v1::TtsAudioChunk {
                sample_rate: 24_000,
                pcm_f32le: 0.2_f32.to_le_bytes().to_vec(),
                is_final: true,
                ..Default::default()
            },
        )])))
    }

    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        panic!("no speaker profiles")
    }

    async fn embed_text(
        &self,
        _: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        panic!("no memory lookup")
    }
}

#[tonic::async_trait]
impl AudioClient for Probe {
    async fn subscribe(&self, _: bool) -> Result<StreamOf<Result<AudioUtterance, Status>>, Status> {
        panic!("only synthetic captures")
    }

    async fn play(
        &self,
        mut chunks: ReceiverStream<v1::PlayAudioChunk>,
    ) -> Result<v1::PlayAudioReceipt, Status> {
        let mut heard = false;
        while let Some(chunk) = chunks.next().await {
            heard |= !chunk.pcm_f32le.is_empty();
            if chunk.is_final && heard {
                return Ok(v1::PlayAudioReceipt {
                    playback_id: chunk.playback_id,
                    completed: true,
                    ..Default::default()
                });
            }
        }
        Err(Status::data_loss("incomplete simulated playback"))
    }

    async fn cancel(&self, _: v1::CancelPlaybackRequest) -> Result<(), Status> {
        panic!("a rescue cannot interrupt")
    }
}

pub(super) enum DuringSecond {
    Normal,
    Revoked,
    Disconnect,
    MoveWall(i64),
    MoveMonotonic(u64),
    Stalled,
    Failed,
}

pub(super) struct Case {
    pub u: AudioUtterance,
    pub lease: Reservation,
    pub first: TranscribeResponse,
    pub second: TranscribeResponse,
    pub during: DuringSecond,
}

impl Case {
    pub fn new(id: &str, question: &str) -> Self {
        let samples = (0..32_000)
            .flat_map(|i| (0.1 * (i as f32 * std::f32::consts::TAU / 80.0).sin()).to_le_bytes())
            .collect();
        let read = |text| TranscribeResponse {
            text,
            compression_ratio: 1.2,
            no_speech_prob: 0.01,
            avg_logprob: -0.15,
            ..Default::default()
        };
        Self {
            u: AudioUtterance {
                kind: UtteranceKind::RecoveredCommand.into(),
                ambiguous_source: true,
                room_id: "hall".into(),
                utterance_id: id.into(),
                captured_at_unix_ms: NOW as u64 - 3_000,
                audio_start_bound_unix_ms: NOW as u64 - 4_000,
                capture_epoch: 7,
                wake_score: 0.82,
                rms: 0.07,
                pcm_f32le: samples,
                sample_rate: 16_000,
                ..Default::default()
            },
            lease: Reservation {
                id: id.into(),
                epoch: 7,
                rooms: vec!["hall".into(), "living".into()],
                isolated_speech: true,
                cancelled: CancellationToken::new(),
            },
            first: read(question.into()),
            second: read(format!("Nexa, {question}")),
            during: DuringSecond::Normal,
        }
    }
}

pub(super) struct Lab {
    pub brain: Arc<Brain>,
    clock: Arc<ManualClock>,
    requests: mpsc::UnboundedReceiver<(TranscribeRequest, Reply)>,
    spoken: mpsc::UnboundedReceiver<String>,
    sync: tokio::task::JoinHandle<()>,
    server: MockServer,
    _dir: tempfile::TempDir,
}

impl Lab {
    pub async fn start() -> Check<Self> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/states"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"entity_id":"light.grupo_living", "state":"on", "attributes":{"brightness":128}},
                {"entity_id":"light.grupo_hall", "state":"off", "attributes":{}},
                {"entity_id":"light.grupo_cocina", "state":"on", "attributes":{}},
                {"entity_id":"light.escritorio", "state":"off", "attributes":{}},
            ])))
            .mount(&server)
            .await;
        let dir = tempfile::tempdir()?;
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/nexa/");
        let mut core =
            NexaConfig::from_toml_str(&std::fs::read_to_string(format!("{root}nexa.toml"))?)?;
        core.paths.data_dir = dir.path().join("data");
        core.paths.runtime_dir = dir.path().join("run");
        core.paths.secrets_dir = dir.path().join("secrets");
        core.home_assistant.url = server.uri();
        core.llm.fast_router_url = server.uri();
        core.llm.cloud_gateway_url = server.uri();
        core.llm.cloud_consent = false;
        core.audio.wake_threshold = 0.40;
        let mut config = LoadedBundle {
            core,
            rooms: RoomsConfig::load_file(format!("{root}rooms.example.toml"))?,
            ha_controls: Default::default(),
        };
        for id in [
            "light.grupo_living",
            "light.grupo_hall",
            "light.grupo_cocina",
            "light.escritorio",
        ] {
            config
                .ha_controls
                .entities
                .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        let home = Some(HomeDependencies::new(&config, "test-only")?);
        let (ask, requests) = mpsc::unbounded_channel();
        let (say, spoken) = mpsc::unbounded_channel();
        let probe = Arc::new(Probe {
            requests: ask,
            spoken: say,
        });
        let clock = Arc::new(ManualClock(AtomicI64::new(NOW), AtomicU64::new(1_000)));
        let brain = Brain::open(
            config,
            Dependencies {
                audio: probe.clone(),
                ml: probe,
                home,
                memory: None,
                clock: clock.clone(),
            },
        )
        .await?;
        let service = brain.clone();
        let sync = tokio::spawn(async move { service.run_home_events().await });
        tokio::time::timeout(Duration::from_secs(4), async {
            while brain.catalog().stale {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        Ok(Self {
            brain,
            clock,
            requests,
            spoken,
            sync,
            server,
            _dir: dir,
        })
    }

    pub async fn run(
        &mut self,
        case: &Case,
        ordinary: bool,
        reads: usize,
        expected: Option<&str>,
    ) -> Check {
        self.clock.0.store(NOW, Ordering::SeqCst);
        self.clock.1.store(1_000, Ordering::SeqCst);
        let brain = &self.brain;
        let u = &case.u;
        let id = &u.utterance_id;
        let attempt = async {
            if ordinary {
                Ok::<_, Status>(
                    brain
                        .prepare_voice(u, brain.active.followups.generation())
                        .await?
                        .is_continue(),
                )
            } else {
                Ok(evaluate(brain, u, &case.lease).await.is_some())
            }
        };
        tokio::pin!(attempt);
        let mut count = 0;
        let mut pending = None;
        let admitted = loop {
            tokio::select! {
                result = &mut attempt => break result?,
                Some((request, tx)) = self.requests.recv() => {
                    count += 1;
                    assert!(count <= 2, "{id}");
                    assert_eq!(request.mode(), SttMode::Command);
                    assert_eq!(request.language, "es");
                    assert_eq!(request.sample_rate, 16_000);
                    assert!(request.initial_prompt.is_empty() && request.hotwords.is_empty());
                    assert!(request.pcm_f32le == u.pcm_f32le, "different PCM in {id}");
                    if count == 1 {
                        assert_eq!(request.beam_size, 5);
                        let _ = tx.send(Ok(case.first.clone()));
                        continue;
                    }
                    assert_eq!(request.beam_size, 1);
                    match case.during {
                        DuringSecond::Normal => (),
                        DuringSecond::Revoked => case.lease.cancelled.cancel(),
                        DuringSecond::Disconnect => brain.active.followups.disconnect(),
                        DuringSecond::MoveWall(delta) => self.clock.0.store(NOW + delta, Ordering::SeqCst),
                        DuringSecond::MoveMonotonic(ms) => self.clock.1.store(ms, Ordering::SeqCst),
                        DuringSecond::Stalled => {
                            pending = Some(tx);
                            continue;
                        }
                        DuringSecond::Failed => {
                            let _ = tx.send(Err(Status::unavailable("test STT")));
                            continue;
                        }
                    }
                    let _ = tx.send(Ok(case.second.clone()));
                }
            }
        };
        assert!(pending.is_none_or(|tx| tx.is_closed()));
        assert_eq!(count, reads, "{id}");
        assert_eq!(admitted, expected.is_some(), "{id}");
        assert_eq!(self.spoken.try_recv().ok().as_deref(), expected, "{id}");
        assert!(self.spoken.try_recv().is_err());
        let next = AudioUtterance {
            kind: UtteranceKind::FollowUp.into(),
            utterance_id: format!("next-{id}"),
            follow_up_of: id.clone(),
            room_id: u.room_id.clone(),
            capture_epoch: u.capture_epoch,
            ..Default::default()
        };
        assert!(
            !brain
                .active
                .followups
                .active(&next, brain.clock.monotonic()),
            "{id}"
        );
        assert_eq!(brain.events.conversations("", 100), json!([]));
        Ok(())
    }

    pub async fn finish(self) -> Check {
        self.brain.shutdown();
        self.sync.await?;
        self.server.verify().await;
        Ok(())
    }
}
