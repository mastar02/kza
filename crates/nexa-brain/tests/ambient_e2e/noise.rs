//! AM325. Drive the real ambient worker without a memory daemon, HA or a socket.
use super::*;
use nexa_brain::control::Control;
use nexa_household::Clock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use v1::brain_control_service_server::BrainControlService;

const CANARY: &str = "am325-canary";

#[derive(Debug, Default)]
struct Probe {
    seconds: AtomicU32,
    paused: AtomicBool,
    unexpected: AtomicU32,
}

impl Clock for Probe {
    fn now(&self) -> i64 {
        1_800_000_000_000 + i64::from(self.seconds.load(Relaxed)) * 1000
    }
    fn monotonic(&self) -> Duration {
        Duration::from_secs(self.seconds.load(Relaxed).into())
    }
}

impl Probe {
    fn unexpected<T>(&self) -> RpcResult<T> {
        self.unexpected.fetch_add(1, Relaxed);
        Err(Status::failed_precondition(
            "unexpected ambient side effect",
        ))
    }
}

#[tonic::async_trait]
impl MemoryClient for Probe {
    async fn ambient_control(&self) -> RpcResult<v1::AmbientControlStatus> {
        Ok(v1::AmbientControlStatus {
            paused: self.paused.load(Relaxed),
            ..Default::default()
        })
    }

    async fn query(&self, _: v1::QueryMemoryRequest) -> RpcResult<v1::QueryMemoryResponse> {
        self.unexpected()
    }

    async fn observe_voice(
        &self,
        _: v1::RecordVoiceObservationRequest,
    ) -> RpcResult<v1::VoiceObservationReceipt> {
        self.unexpected()
    }

    async fn identify_voice(
        &self,
        _: v1::IdentifyVoiceRequest,
    ) -> RpcResult<v1::IdentifyVoiceResponse> {
        self.unexpected()
    }

    async fn store_fact(&self, _: v1::StoreFactRequest) -> RpcResult<v1::MemoryFact> {
        self.unexpected()
    }
}

fn operator() -> v1::ActorContext {
    actor(
        Role::Operator,
        &[
            Permission::AdminManage,
            Permission::VoicesRead,
            Permission::VoicesReview,
            Permission::ConversationsRead,
            Permission::AmbientControl,
        ],
    )
}

async fn status(control: &Control) -> Result<v1::CommandReviewStatus> {
    Ok(control
        .get_command_review(Request::new(v1::ActorRequest {
            actor: Some(operator()),
        }))
        .await?
        .into_inner())
}

fn files(root: &Path) -> io::Result<Vec<PathBuf>> {
    let mut result = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            result.extend(files(&entry.path())?);
        } else {
            result.push(entry.path());
        }
    }
    result.sort();
    Ok(result)
}

struct Fixture {
    reply: Arc<Mutex<v1::TranscribeResponse>>,
    probe: Arc<Probe>,
    tx: mpsc::Sender<RpcResult<v1::AudioUtterance>>,
    logs: mpsc::UnboundedReceiver<String>,
    calls: mpsc::UnboundedReceiver<Call>,
}

impl Fixture {
    async fn check(&mut self, case: &str, status: &str, reason: Option<&str>) -> Result {
        self.probe.seconds.fetch_add(2, Relaxed);
        let at = u64::try_from(self.probe.now())? - 800;
        let id = format!("synthetic-{at}");
        let mut clip = v1::AudioUtterance {
            room_id: "living".into(),
            utterance_id: id.clone(),
            kind: UtteranceKind::Ambient.into(),
            capture_epoch: 1,
            captured_at_unix_ms: at,
            audio_start_bound_unix_ms: at,
            sample_rate: 16_000,
            pcm_f32le: 0.0625_f32.to_le_bytes().repeat(12_800),
            speech_ratio: 0.8,
            rms: 0.0625,
            ..Default::default()
        };
        let mut reply = v1::TranscribeResponse {
            text: format!("Nexa, apagá la luz. {CANARY}"),
            no_speech_prob: 0.05,
            avg_logprob: -0.2,
            compression_ratio: 1.1,
            ..Default::default()
        };
        match case {
            "invalid_capture" => clip.speech_ratio = 1.01,
            "invalid_scores" => reply.avg_logprob = f32::NAN,
            "empty" => reply.text.clear(),
            "no_speech" => reply.no_speech_prob = 0.8,
            "low_logprob" => reply.avg_logprob = -1.2,
            "compression" => reply.compression_ratio = 2.5,
            "unverified" => clip.audio_start_bound_unix_ms = 0,
            "static" => {
                clip.has_doa = true;
                clip.speech_ratio = 0.95;
                clip.doa_stability = 0.99;
            }
            "pause" => self.probe.paused.store(true, Relaxed),
            _ => panic!("unknown synthetic condition"),
        }
        *self.reply.lock().await = reply;
        self.tx.send(Ok(clip)).await?;
        let line = receive(&mut self.logs).await?;
        assert!(!line.contains(CANARY));
        let event: Value = serde_json::from_str(&line)?;
        let fields = event["fields"]
            .as_object()
            .ok_or("missing tracing fields")?;
        assert_eq!(fields["message"], "Ambient observation");
        assert_eq!(fields["room_id"], "living");
        assert_eq!(fields["utterance_id"], id);
        assert_eq!(fields["status"], status, "{case}");
        assert!(fields.contains_key("queue_ms") && fields.contains_key("latency_ms"));
        assert_eq!(
            fields.get("noise_reason"),
            reason.map(Value::from).as_ref(),
            "{case}"
        );
        assert_eq!(fields.len(), 6 + usize::from(reason.is_some()));
        // The worker waits for both calls before logging. Paused and
        // unverifiable captures must be rejected before either one.
        if !matches!(case, "unverified" | "pause") {
            assert!(matches!(
                (self.calls.try_recv()?, self.calls.try_recv()?),
                (Call::Transcribe(t), Call::Embed(_)) | (Call::Embed(_), Call::Transcribe(t))
                    if t.mode() == SttMode::Ambient
            ));
        }
        assert!(matches!(
            self.calls.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        Ok(())
    }
}

async fn exercise(evaluation: bool) -> Result {
    // Thread-local subscriber on a current-thread runtime. The existing
    // memoryd test owns its own global subscriber in this test binary.
    let (writer, logs) = mpsc::unbounded_channel();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .without_time()
        .with_writer(move || LogWriter(writer.clone()))
        .finish();
    let _scope = tracing::subscriber::set_default(subscriber);
    let dir = tempfile::tempdir()?;
    let mut config = bundle(dir.path())?;
    config.core.audio.voice_evaluation_only = evaluation;
    let (tx, frames) = mpsc::channel(1);
    let (sender, calls) = mpsc::unbounded_channel();
    let probe = Arc::new(Probe::default());
    let reply = Arc::new(Mutex::new(v1::TranscribeResponse::default()));
    let brain = Brain::open(
        config,
        Dependencies {
            audio: Arc::new(Audio(Mutex::new(Some(frames)))),
            ml: Arc::new(Ml(sender, Some(reply.clone()))),
            memory: Some(probe.clone()),
            clock: probe.clone(),
            home: None,
        },
    )
    .await?;
    let control = Control(brain.clone());
    let prior = status(&control).await?;
    assert!(!prior.private_mode && !prior.enabled);
    let worker = tokio::spawn(brain.clone().run_voice());
    let mut f = Fixture {
        reply,
        probe,
        tx,
        logs,
        calls,
    };
    if !evaluation {
        f.check("no_speech", "filtered_noise", None).await?;
    }
    let active = control
        .set_command_review(Request::new(v1::SetCommandReviewRequest {
            actor: Some(operator()),
            expected_revision: prior.revision,
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: true,
        }))
        .await?
        .into_inner();
    assert!(active.private_mode && active.enabled && !active.persistence_failed);
    let initial = files(dir.path())?;
    for reason in [
        "invalid_capture",
        "invalid_scores",
        "empty",
        "no_speech",
        "low_logprob",
        "compression",
    ] {
        f.check(reason, "filtered_noise", Some(reason)).await?;
    }
    let rejected = status(&control).await?;
    assert_eq!(rejected.revision, active.revision);
    assert_eq!(
        (
            rejected.saved_segments,
            rejected.saved_requests,
            rejected.retained,
            rejected.archive_skipped
        ),
        (0, 0, 0, 0)
    );
    assert!(files(dir.path())? == initial);
    f.check("unverified", "review_skipped", None).await?;
    // Four stable, high-voice clips cross the media-streak threshold without HA.
    for _ in 0..3 {
        f.check("static", "observed", None).await?;
    }
    f.check("static", "filtered_media_tv", None).await?;
    f.check("pause", "paused", None).await?;
    let saved = status(&control).await?;
    assert_eq!(
        (
            saved.saved_segments,
            saved.saved_requests,
            saved.archive_skipped
        ),
        (3, 0, 1)
    );
    let health = control
        .get_health(Request::new(v1::Empty {}))
        .await?
        .into_inner();
    assert!(
        health
            .detail
            .split("; ")
            .any(|field| field == "voice_admitted=0")
    );
    brain.shutdown();
    tokio::time::timeout(Duration::from_secs(3), worker).await??;
    assert_eq!(f.probe.unexpected.load(Relaxed), 0);
    assert!(f.logs.try_recv().is_err() && f.calls.try_recv().is_err());
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn noise_reasons_are_bound_to_the_private_ambient_event_only() -> Result {
    for evaluation in [false, true] {
        exercise(evaluation).await?;
    }
    Ok(())
}
