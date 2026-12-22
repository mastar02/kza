//! AM325. Drive the real ambient worker without a memory daemon, HA or a socket.
use super::*;
use nexa_brain::control::Control;
use nexa_household::Clock;
use std::collections::BTreeMap;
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
    fn unexpected(&self) -> Status {
        self.unexpected.fetch_add(1, Relaxed);
        Status::failed_precondition("unexpected ambient side effect")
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
        Err(self.unexpected())
    }

    async fn observe_voice(
        &self,
        _: v1::RecordVoiceObservationRequest,
    ) -> RpcResult<v1::VoiceObservationReceipt> {
        Err(self.unexpected())
    }

    async fn identify_voice(
        &self,
        _: v1::IdentifyVoiceRequest,
    ) -> RpcResult<v1::IdentifyVoiceResponse> {
        Err(self.unexpected())
    }

    async fn store_fact(&self, _: v1::StoreFactRequest) -> RpcResult<v1::MemoryFact> {
        Err(self.unexpected())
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

async fn counters(
    control: &Control,
    window: &v1::CommandReviewStatus,
    segments: u32,
    unverified: u32,
) -> Result {
    let current = status(control).await?;
    assert!(current.revision == window.revision);
    assert_eq!(current.enabled, window.enabled);
    assert_eq!(current.private_mode, window.private_mode);
    assert!(!current.persistence_failed);
    // Ambient speech contributes to saved_segments. The separate clip
    // vault (retained) and the command rows must both remain empty.
    assert_eq!(current.saved_segments, segments);
    assert_eq!(current.saved_requests, 0);
    assert_eq!(current.retained, 0);
    assert_eq!(current.archive_skipped, unverified);
    assert_eq!(current.archive_unverified, unverified);
    Ok(())
}

fn files(root: &Path) -> io::Result<BTreeMap<PathBuf, Vec<u8>>> {
    let mut result = BTreeMap::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            result.extend(files(&path)?);
        } else {
            assert!(kind.is_file());
            // Track the SQLite shared-memory index by name only. Its
            // mmap contents can change without a persistent write.
            let bytes = if path.ends_with("data/household/household.db-shm") {
                Vec::new()
            } else {
                std::fs::read(&path)?
            };
            result.insert(path, bytes);
        }
    }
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
            "sealed" => reply.no_speech_prob = 0.8,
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
        if case == "sealed" {
            // Wait for the single-slot input to drain. If a worker is
            // started in error the next receipt, or final drain, catches it.
            drop(tokio::time::timeout(Duration::from_secs(2), self.tx.reserve()).await??);
            assert!(matches!(
                self.calls.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
            assert!(matches!(
                self.logs.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
            return Ok(());
        }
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
        // Duration::as_millis returns u128. The pinned tracing subscriber
        // formats u128 through record_debug, even in JSON.
        for key in ["queue_ms", "latency_ms"] {
            let raw = fields[key].as_str().ok_or("missing millisecond field")?;
            let ms = raw.parse::<u128>()?;
            assert_eq!(ms.to_string(), raw, "{case}: {key}");
            assert!(ms <= Duration::MAX.as_millis(), "{case}: {key}");
        }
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
        assert_eq!(self.probe.unexpected.load(Relaxed), 0);
        Ok(())
    }

    async fn filtered_noise(
        &mut self,
        control: &Control,
        window: &v1::CommandReviewStatus,
        root: &Path,
    ) -> Result {
        let initial = files(root)?;
        for reason in [
            "invalid_capture",
            "invalid_scores",
            "empty",
            "no_speech",
            "low_logprob",
            "compression",
        ] {
            self.check(
                reason,
                "filtered_noise",
                window.private_mode.then_some(reason),
            )
            .await?;
            counters(control, window, 0, 0).await?;
            assert!(files(root)? == initial, "files changed for {reason}");
        }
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
    assert_eq!(prior.voice_evaluation_only, Some(evaluation));
    let worker = tokio::spawn(brain.clone().run_voice());
    let mut f = Fixture {
        reply,
        probe,
        tx,
        logs,
        calls,
    };
    let request = v1::SetCommandReviewRequest {
        actor: Some(operator()),
        expected_revision: prior.revision.clone(),
        enabled: Some(true),
        consent_confirmed: true,
        conversation_consent_confirmed: true,
    };
    for (attempt, code) in [
        (
            v1::SetCommandReviewRequest {
                actor: Some(actor(Role::Operator, &[Permission::AdminManage])),
                ..request.clone()
            },
            tonic::Code::PermissionDenied,
        ),
        (
            v1::SetCommandReviewRequest {
                consent_confirmed: false,
                ..request.clone()
            },
            tonic::Code::FailedPrecondition,
        ),
        (
            v1::SetCommandReviewRequest {
                expected_revision: String::new(),
                ..request.clone()
            },
            tonic::Code::Aborted,
        ),
    ] {
        assert_eq!(
            control
                .set_command_review(Request::new(attempt))
                .await
                .err()
                .ok_or("invalid consent unexpectedly accepted")?
                .code(),
            code
        );
        counters(&control, &prior, 0, 0).await?;
    }
    if evaluation {
        f.check("sealed", "", None).await?;
    } else {
        f.filtered_noise(&control, &prior, dir.path()).await?;
    }
    let active = control
        .set_command_review(Request::new(request))
        .await?
        .into_inner();
    assert!(active.private_mode && active.enabled && !active.persistence_failed);
    f.filtered_noise(&control, &active, dir.path()).await?;
    f.check("unverified", "review_skipped", None).await?;
    counters(&control, &active, 0, 1).await?;
    // Four stable, high-voice clips cross the media-streak threshold without HA.
    for saved in 1..=3 {
        f.check("static", "observed", None).await?;
        counters(&control, &active, saved, 1).await?;
    }
    f.check("static", "filtered_media_tv", None).await?;
    counters(&control, &active, 3, 1).await?;
    f.check("pause", "paused", None).await?;
    counters(&control, &active, 3, 1).await?;
    f.probe.paused.store(false, Relaxed);
    let guests = control
        .set_command_review(Request::new(v1::SetCommandReviewRequest {
            actor: Some(operator()),
            enabled: Some(false),
            ..Default::default()
        }))
        .await?
        .into_inner();
    assert!(guests.private_mode && !guests.enabled);
    f.check("sealed", "", None).await?;
    counters(&control, &guests, 0, 0).await?;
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
