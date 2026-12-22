#[allow(dead_code)]
mod session;

use std::{
    collections::{HashMap, HashSet, VecDeque},
    error::Error,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use nexa_brain::{
    Brain, Dependencies, HomeDependencies,
    clients::{
        AudioClient, MlClient, StreamOf, UdsAudio, UdsMemory, UdsMl, audio_channel, channel,
    },
    control::BoundControl,
};
use nexa_config::{LoadedBundle, NexaConfig};
use nexa_household::Clock;
use nexa_llm::CancellationToken;
use nexa_proto::v1::{
    self as v1,
    audio_service_server::{AudioService, AudioServiceServer},
    brain_control_service_client::BrainControlServiceClient,
    memory_service_server::{MemoryService, MemoryServiceServer},
    ml_service_server::{MlService, MlServiceServer},
    *,
};
use prost::Message;
use tempfile::TempDir;
use tokio::{
    net::UnixListener,
    sync::{Mutex, mpsc},
    task::JoinSet,
};
use tokio_stream::wrappers::UnixListenerStream;
use tonic::{
    Request, Response, Status, Streaming,
    transport::{Channel, Server},
};

pub type Result<T = ()> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Reply<T> = std::result::Result<Response<T>, Status>;
type Stream<T> = StreamOf<std::result::Result<T, Status>>;

#[derive(Debug)]
pub struct TestClock(
    AtomicI64,
    std::sync::OnceLock<std::time::Instant>,
    Option<nexa_household::SystemClock>,
);

impl TestClock {
    pub fn advance(&self, seconds: i64) {
        self.advance_ms(seconds * 1000);
    }

    pub fn advance_ms(&self, milliseconds: i64) {
        assert!(self.2.is_none(), "cannot advance a system clock");
        self.0.fetch_add(milliseconds, Ordering::SeqCst);
    }

    /// Start real elapsed time once, after test consent. The offset maps
    /// both audio timestamps into the same clock without refreshing them.
    #[cfg(all(target_os = "linux", feature = "journey-lab"))]
    #[allow(dead_code)]
    pub fn start_ticking(&self) -> Result<i64> {
        use std::time::{Instant, SystemTime, UNIX_EPOCH};
        if self.2.is_some() {
            return Err("system clock already advancing".into());
        }
        let value = self.now();
        let wall = SystemTime::now().duration_since(UNIX_EPOCH)?;
        self.1
            .set(Instant::now())
            .map_err(|_| "clock already advancing")?;
        Ok(value - i64::try_from(wall.as_millis())?)
    }
}

impl Clock for TestClock {
    fn now(&self) -> i64 {
        if let Some(clock) = &self.2 {
            return clock.now();
        }
        let elapsed = self.1.get().map_or(0, |start| {
            i64::try_from(start.elapsed().as_millis()).unwrap_or(i64::MAX)
        });
        self.0.load(Ordering::SeqCst).saturating_add(elapsed)
    }

    fn monotonic(&self) -> Duration {
        if let Some(clock) = &self.2 {
            return clock.monotonic();
        }
        Duration::from_millis(u64::try_from(self.now() - 1_800_000_000_000).unwrap_or_default())
    }
}

/// A one-shot response to the first nonempty chunk, including while
/// the model is still generating the rest of the reply.
#[derive(Debug)]
pub enum PlaybackStop {
    BargeIn,
    WrongId,
    Contradictory,
    TransportCancelled,
}

type TailAnswer = std::result::Result<CommandTailResult, Status>;
type ReleaseProbe = (
    tokio::sync::oneshot::Sender<std::time::Instant>,
    tokio::sync::oneshot::Receiver<std::result::Result<(), Status>>,
);

/// Normal fixtures simulate a live microphone after a quiet endpoint.
/// A scripted decision may delay or veto a specific utterance instead.
#[derive(Debug, Default, Clone)]
pub struct TailScript {
    pub requests: Arc<Mutex<Vec<WaitForCommandTailRequest>>>,
    pub releases: Arc<Mutex<Vec<ReleaseRejectedWakeRequest>>>,
    pub next_release: Arc<Mutex<Option<ReleaseProbe>>>,
    replies: Arc<Mutex<HashMap<String, tokio::sync::oneshot::Receiver<TailAnswer>>>>,
}

impl TailScript {
    pub async fn hold(&self, id: &str) -> tokio::sync::oneshot::Sender<TailAnswer> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        assert!(
            self.replies
                .lock()
                .await
                .insert(id.to_owned(), rx)
                .is_none()
        );
        tx
    }

    pub async fn answer(&self, id: &str, state: CommandTailState) {
        assert!(
            self.hold(id)
                .await
                .send(Ok(CommandTailResult {
                    state: state.into(),
                }))
                .is_ok()
        );
    }
}

#[derive(Debug)]
pub struct Audio {
    tail: TailScript,
    next_stop: Arc<Mutex<Option<PlaybackStop>>>,
    zones: HashSet<String>,
    capture: Arc<Mutex<mpsc::Receiver<std::result::Result<AudioUtterance, Status>>>>,
    hang_next_subscription: Arc<AtomicBool>,
    played: mpsc::UnboundedSender<PlayAudioChunk>,
    cancelled: mpsc::UnboundedSender<CancelPlaybackRequest>,
}

#[tonic::async_trait]
impl AudioService for Audio {
    type SubscribeUtterancesStream = Stream<AudioUtterance>;

    async fn release_rejected_wake(
        &self,
        request: Request<ReleaseRejectedWakeRequest>,
    ) -> Reply<Empty> {
        let started = std::time::Instant::now();
        self.tail.releases.lock().await.push(request.into_inner());
        let Some((entered, reply)) = self.tail.next_release.lock().await.take() else {
            return Err(Status::unimplemented("old audio service"));
        };
        let _ = entered.send(started);
        reply.await.map_err(|_| Status::cancelled("test ended"))??;
        Ok(Response::new(Empty {}))
    }

    async fn wait_for_command_tail(
        &self,
        request: Request<WaitForCommandTailRequest>,
    ) -> Reply<CommandTailResult> {
        let data = request.into_inner();
        let reply = self.tail.replies.lock().await.remove(&data.utterance_id);
        self.tail.requests.lock().await.push(data);
        let verdict = match reply {
            Some(rx) => rx
                .await
                .map_err(|_| Status::unavailable("missing test verdict"))??,
            None => CommandTailResult {
                state: CommandTailState::Quiet.into(),
            },
        };
        Ok(Response::new(verdict))
    }

    async fn subscribe_utterances(
        &self,
        _: Request<SubscribeUtterancesRequest>,
    ) -> Reply<Self::SubscribeUtterancesStream> {
        if self.hang_next_subscription.swap(false, Ordering::SeqCst) {
            return std::future::pending().await;
        }
        let capture = self
            .capture
            .clone()
            .try_lock_owned()
            .map_err(|_| Status::failed_precondition("already subscribed"))?;
        Ok(Response::new(Box::pin(futures_util::stream::unfold(
            capture,
            |mut capture| async move {
                let value = capture.recv().await?;
                Some((value, capture))
            },
        ))))
    }

    async fn play_audio_stream(
        &self,
        request: Request<Streaming<PlayAudioChunk>>,
    ) -> Reply<PlayAudioReceipt> {
        let mut stream = request.into_inner();
        let mut id = None;
        let mut sent = false;
        while let Some(chunk) = stream.message().await? {
            if !self.zones.contains(&chunk.zone_id)
                || chunk.sample_rate != 24000
                || chunk.barge_in_token != chunk.playback_id
            {
                return Err(Status::invalid_argument("inconsistent playback metadata"));
            }
            if id.get_or_insert_with(|| chunk.playback_id.clone()) != &chunk.playback_id {
                return Err(Status::invalid_argument("playback ID changed"));
            }
            sent |= !chunk.pcm_f32le.is_empty();
            self.played
                .send(chunk.clone())
                .map_err(|_| Status::cancelled("test done"))?;
            if sent && let Some(stop) = self.next_stop.lock().await.take() {
                if matches!(stop, PlaybackStop::TransportCancelled) {
                    return Err(Status::cancelled("playback interrupted by barge-in"));
                }
                return Ok(Response::new(PlayAudioReceipt {
                    playback_id: if matches!(stop, PlaybackStop::WrongId) {
                        "other-playback".into()
                    } else {
                        chunk.playback_id
                    },
                    completed: matches!(stop, PlaybackStop::Contradictory),
                    interrupted_by_barge_in: true,
                    ..PlayAudioReceipt::default()
                }));
            }
            if chunk.is_final && sent {
                return Ok(Response::new(PlayAudioReceipt {
                    playback_id: chunk.playback_id,
                    completed: true,
                    ..PlayAudioReceipt::default()
                }));
            }
        }
        Err(Status::cancelled("playback stream cancelled"))
    }

    async fn cancel_playback(&self, request: Request<CancelPlaybackRequest>) -> Reply<Empty> {
        self.cancelled
            .send(request.into_inner())
            .map_err(|_| Status::cancelled("test done"))?;
        Ok(Response::new(Empty {}))
    }
    async fn get_health(&self, _: Request<Empty>) -> Reply<HealthResponse> {
        Err(Status::unimplemented("get_health"))
    }
    async fn get_microphones(&self, _: Request<Empty>) -> Reply<MicrophonesSnapshot> {
        Err(Status::unimplemented("get_microphones"))
    }
    async fn get_zones(&self, _: Request<Empty>) -> Reply<ZonesSnapshot> {
        Err(Status::unimplemented("get_zones"))
    }
    async fn set_zone_volume(&self, _: Request<SetZoneVolumeRequest>) -> Reply<ZoneState> {
        Err(Status::unimplemented("set_zone_volume"))
    }
    async fn get_capture_control(&self, _: Request<Empty>) -> Reply<CaptureControlStatus> {
        Err(Status::unimplemented("get_capture_control"))
    }
    async fn set_capture_mute(
        &self,
        _: Request<SetCaptureMuteRequest>,
    ) -> Reply<CaptureControlStatus> {
        Err(Status::unimplemented("set_capture_mute"))
    }
    async fn forget_carried_owners(
        &self,
        _: Request<ForgetCarriedOwnersRequest>,
    ) -> Reply<ForgetCarriedOwnersResponse> {
        Err(Status::unimplemented("forget_carried_owners"))
    }
}

type ScriptedReads = Arc<Mutex<Option<VecDeque<TranscribeResponse>>>>;

#[derive(Debug)]
pub struct Ml {
    frames: u32,
    script: ScriptedReads,
    pub synthesis: mpsc::UnboundedSender<String>,
    pub transcription: mpsc::UnboundedSender<SttMode>,
}

#[tonic::async_trait]
impl MlService for Ml {
    type SynthesizeStreamStream = Stream<TtsAudioChunk>;

    async fn transcribe(&self, request: Request<TranscribeRequest>) -> Reply<TranscribeResponse> {
        let request = request.into_inner();
        self.transcription
            .send(request.mode())
            .map_err(|_| Status::cancelled("test done"))?;
        if let Some(reads) = self.script.lock().await.as_mut() {
            // Idle private review must never consume a live reread. An exhausted
            // script fails closed rather than repeating a previous hypothesis.
            if request.mode() != SttMode::Command {
                return Err(Status::unavailable("no synthetic ambient inference"));
            }
            return reads
                .pop_front()
                .map(Response::new)
                .ok_or_else(|| Status::unavailable("no synthetic command inference"));
        }
        // A real S16 waveform, distinct from the text fixtures below.
        // Deliberately emit opposing, actionable transcripts in private mode.
        // Exercise both frame limits and an intermediate 2.64 s crop.
        // Synthetic primaries may also have a padded ambient reread.
        const MID: usize = 33 * 1280;
        const LONG: usize = 87 * 1280;
        // A hard endpoint ends with a half-frame. Check the full 7 s at
        // the ML socket as well as ordinary whole-frame captures.
        const HARD_END: usize = 7 * 16_000;
        let samples = [MID, LONG, HARD_END]
            .into_iter()
            .find(|n| [n * 4, n * 4 + 32_000].contains(&request.pcm_f32le.len()))
            .unwrap_or(1280);
        let mono = 0.125_f32.to_le_bytes().repeat(samples);
        if request.include_wake_rates && request.mode() != SttMode::Review {
            return Err(Status::invalid_argument(
                "tempo views outside private review",
            ));
        }
        if request.include_trial_voice != (request.mode() == SttMode::SignalTrial) {
            return Err(Status::invalid_argument(
                "unexpected trial activity request",
            ));
        }
        if request.mode() == SttMode::SignalTrial {
            if request.pcm_f32le.len() != mono.len()
                || request.language != "es"
                || request.sample_rate != 16_000
                || request.beam_size != 5
                || !request.hotwords.is_empty()
                || !request.initial_prompt.is_empty()
            {
                return Err(Status::invalid_argument("unexpected signal settings"));
            }
            let text = if request.pcm_f32le == mono {
                "Nexa, prendé la luz"
            } else if request.pcm_f32le == 0.5_f32.to_le_bytes().repeat(samples) {
                "Nexa, apagá la luz"
            } else if request.pcm_f32le == {
                // Distinct alternating signed pairs. Exact sample order, sign,
                // length and gain are all observable at the ML socket.
                let first = if matches!(samples, MID | LONG) {
                    -0.375_f32
                } else {
                    -0.25_f32
                };
                [first.to_le_bytes(), 0.0625_f32.to_le_bytes()]
                    .concat()
                    .repeat(samples / 2)
            } {
                "Nexa, apagá el escritorio"
            // HP100 starts at round(4096 * 4 / (1 + tan(pi * 100 / 16000))).
            // Keep the fixture independent from the production DSP.
            } else if request.pcm_f32le.ends_with(&0_f32.to_le_bytes())
                && request
                    .pcm_f32le
                    .starts_with(&(16_068_f32 / 32_768.).to_le_bytes())
            {
                "Nexa, prendé el escritorio"
            } else {
                return Err(Status::invalid_argument("unexpected synthetic signal"));
            };
            return Ok(Response::new(TranscribeResponse {
                text: text.into(),
                avg_logprob: -0.12,
                no_speech_prob: 0.01,
                compression_ratio: 1.1,
                model_id: "whisper-v3-turbo".into(),
                // Keep the shortest fixture on the pre-replay contract.
                wake_replay: (samples > 1280).then_some(nexa_proto::v1::WakeReplay {
                    trial_voice: None,
                    spanish_pair: None,
                    literal_probe: None,
                    rates: None,
                    recipe: "oww-p12-v1".into(),
                    primary_peak: Some(0.5),
                    probe_peak: Some(0.0),
                    primary_frame: 1,
                    probe_frame: 2,
                }),
                ..Default::default()
            }));
        }
        let mut bytes = request.pcm_f32le;
        if bytes == mono
            || (bytes.len() == mono.len() + 32_000
                && bytes.get(16_000..16_000 + mono.len()) == Some(&mono[..]))
        {
            bytes = b"__private__".to_vec();
        }
        let reviewing = request.mode == SttMode::Review as i32;
        if reviewing
            && (request.beam_size != 1
                || request.language != "es"
                || !request.hotwords.is_empty()
                || !request.initial_prompt.is_empty())
        {
            return Err(Status::invalid_argument(
                "unexpected private comparator settings",
            ));
        }
        while bytes.last() == Some(&0) {
            bytes.pop();
        }
        // Synthetic comparisons use the calibration or private review padding.
        let prefix = bytes.iter().take_while(|x| **x == 0).count();
        if [160 * 64, 250 * 64, 320 * 64].contains(&prefix) {
            bytes.drain(..prefix);
        }
        let text = String::from_utf8(bytes)
            .map_err(|_| Status::invalid_argument("fixture text not UTF-8"))?;
        if text == "__stall_transcription__" {
            return std::future::pending().await;
        }
        let (text, avg_logprob) = match text.as_str() {
            "__private__" if reviewing => ("Nexa, apagá la luz".to_owned(), -0.12),
            "__private__" if prefix == 250 * 64 => ("Nexa, poné la luz amarilla".to_owned(), -0.20),
            "__private__" => ("Una frase sin nombre".to_owned(), -0.90),
            "__clipped_room__" => ("Nexa, predeles gritorio.".to_owned(), -0.713),
            "__unclear_light__" => ("Nexa, ponele luz.".to_owned(), -0.84),
            "__unclear_direction__" => ("Nexa, prendele a algo.".to_owned(), -0.94),
            "__unclear_status__" if prefix == 320 * 64 => {
                ("Nexa, ¿cómo está la luz del escritorio?".to_owned(), -0.20)
            }
            "__wrong_room__" if prefix > 0 => {
                ("Nexa, ¿cómo está la luz de la cocina?".to_owned(), -0.15)
            }
            "__another_order__" if prefix > 0 => {
                ("Nexa, encendé la luz del escritorio.".to_owned(), -0.15)
            }
            "__unclear_status__" | "__wrong_room__" | "__another_order__" => {
                ("Nexa, ¿cómo ta la luz del escritorio?".to_owned(), -0.4)
            }
            "__weak_fragment__" => ("Nexa, ejemplo.".to_owned(), -1.12),
            "__split_weak__" => ("Next up, prendé la luz.".to_owned(), -0.61),
            "__split_weak_explicit__" => {
                ("Next up, prendé la luz del escritorio.".to_owned(), -0.61)
            }
            "__weak_exclamation__" => ("¡Nexa! Prendé la luz.".to_owned(), -0.61),
            "__weak_light__" => ("Prendé la luz.".to_owned(), -0.61),
            _ => (text, -0.1),
        };
        Ok(Response::new(TranscribeResponse {
            text,
            avg_logprob,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            // Keep one old-worker fixture. On larger crops only a private
            // review request with an explicit opt-in can return all views.
            wake_replay: (reviewing && request.include_wake_rates && samples > 1280).then_some(
                nexa_proto::v1::WakeReplay {
                    recipe: "oww-p12-v1".into(),
                    primary_peak: Some(0.125),
                    probe_peak: Some(0.25),
                    primary_frame: 2,
                    probe_frame: 3,
                    trial_voice: None,
                    spanish_pair: None,
                    literal_probe: None,
                    rates: Some(nexa_proto::v1::WakeRates {
                        recipe: "oww-tempo-v1".into(),
                        peak_11: Some(0.625),
                        peak_12: Some(0.75),
                        frame_11: 11,
                        frame_12: 12,
                    }),
                },
            ),
            model_id: if reviewing {
                "whisper-large-v3-int8-cpu".into()
            } else {
                String::new()
            },
            ..TranscribeResponse::default()
        }))
    }

    async fn synthesize_stream(
        &self,
        request: Request<SynthesizeRequest>,
    ) -> Reply<Self::SynthesizeStreamStream> {
        self.synthesis
            .send(request.into_inner().text)
            .map_err(|_| Status::cancelled("test done"))?;
        let frames = self.frames;
        let chunks = (0..frames).map(move |sequence| TtsAudioChunk {
            sequence,
            sample_rate: 24000,
            pcm_f32le: 0.25_f32.to_le_bytes().to_vec(),
            is_final: sequence + 1 == frames,
        });
        let stream = futures_util::stream::iter(chunks.map(Ok));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn embed_speaker(
        &self,
        request: Request<EmbedSpeakerRequest>,
    ) -> Reply<SpeakerEmbeddingResponse> {
        if request.get_ref().sample_rate != 16000 {
            return Err(Status::invalid_argument("unexpected sample rate"));
        }
        if request.get_ref().pcm_f32le.starts_with(b"sin etiqueta") {
            return Err(Status::unavailable("fixture encoder unavailable"));
        }
        Ok(Response::new(SpeakerEmbeddingResponse {
            vector: vec![0.01; 192],
            encoder_model_key: "test-encoder".into(),
            latency_ms: 0,
        }))
    }

    async fn embed_text(&self, _: Request<EmbedTextRequest>) -> Reply<BatchEmbeddingResponse> {
        Ok(Response::new(BatchEmbeddingResponse {
            vectors: vec![EmbeddingVector {
                values: vec![0.1; 4],
            }],
            model_id: "test-embedding".into(),
            latency_ms: 0,
        }))
    }

    async fn get_health(&self, _: Request<Empty>) -> Reply<MlHealthResponse> {
        Err(Status::unimplemented("get_health"))
    }

    async fn reload_model(&self, _: Request<ReloadModelRequest>) -> Reply<HealthResponse> {
        Err(Status::unimplemented("reload_model"))
    }
}

#[derive(Debug)]
pub struct Memory {
    ambient_ready: Arc<AtomicBool>,
    identity_queries: Arc<AtomicUsize>,
    queries: mpsc::UnboundedSender<QueryMemoryRequest>,
    observations: mpsc::UnboundedSender<(RecordVoiceObservationRequest, ActorContext)>,
    hits: Vec<MemorySearchHit>,
}

#[tonic::async_trait]
impl MemoryService for Memory {
    async fn query_memory(
        &self,
        request: Request<QueryMemoryRequest>,
    ) -> Reply<QueryMemoryResponse> {
        self.queries
            .send(request.into_inner())
            .map_err(|_| Status::cancelled("test done"))?;
        Ok(Response::new(QueryMemoryResponse {
            hits: self.hits.clone(),
        }))
    }

    async fn record_voice_observation(
        &self,
        request: Request<RecordVoiceObservationRequest>,
    ) -> Reply<VoiceObservationReceipt> {
        let bytes = request
            .metadata()
            .get_bin("actor-context-bin")
            .ok_or_else(|| Status::unauthenticated("actor metadata required"))?
            .to_bytes()
            .map_err(|_| Status::unauthenticated("invalid actor metadata"))?;
        let actor = ActorContext::decode(bytes)
            .map_err(|_| Status::unauthenticated("invalid actor context"))?;
        self.observations
            .send((request.into_inner(), actor))
            .map_err(|_| Status::cancelled("test done"))?;
        Ok(Response::new(VoiceObservationReceipt {
            capture_id: "cap".into(),
            matched_profile_id: "acoustic-profile".into(),
            similarity_score: 0.99,
        }))
    }

    async fn erase_conversation(
        &self,
        request: Request<EraseConversationRequest>,
    ) -> Reply<ErasureReceipt> {
        if request.get_ref().actor.is_none() || request.get_ref().conversation_id.is_empty() {
            return Err(Status::permission_denied("missing erasure scope"));
        }
        Ok(Response::new(ErasureReceipt {
            erasure_id: "erased".into(),
            tombstone_recorded: true,
            ..ErasureReceipt::default()
        }))
    }
    async fn get_health(&self, _: Request<Empty>) -> Reply<HealthResponse> {
        Err(Status::unimplemented("get_health"))
    }
    async fn store_fact(&self, _: Request<StoreFactRequest>) -> Reply<MemoryFact> {
        Err(Status::unimplemented("store_fact"))
    }
    async fn delete_fact(&self, _: Request<DeleteFactRequest>) -> Reply<ErasureReceipt> {
        Err(Status::unimplemented("delete_fact"))
    }
    async fn identify_voice(
        &self,
        _: Request<IdentifyVoiceRequest>,
    ) -> Reply<IdentifyVoiceResponse> {
        self.identity_queries.fetch_add(1, Ordering::SeqCst);
        Err(Status::unimplemented("identify_voice"))
    }
    async fn upsert_voice_personality(
        &self,
        _: Request<UpsertVoicePersonalityRequest>,
    ) -> Reply<VoicePersonality> {
        Err(Status::unimplemented("upsert_voice_personality"))
    }
    async fn get_voice_personality(
        &self,
        _: Request<GetVoicePersonalityRequest>,
    ) -> Reply<VoicePersonality> {
        Err(Status::unimplemented("get_voice_personality"))
    }
    async fn list_voice_profiles(
        &self,
        _: Request<ListVoiceProfilesRequest>,
    ) -> Reply<ListVoiceProfilesResponse> {
        Err(Status::unimplemented("list_voice_profiles"))
    }
    async fn link_voice_profile_to_person(
        &self,
        _: Request<LinkVoiceProfileRequest>,
    ) -> Reply<VoiceProfile> {
        Err(Status::unimplemented("link_voice_profile_to_person"))
    }
    async fn set_voice_consent(
        &self,
        _: Request<SetVoiceConsentRequest>,
    ) -> Reply<VoiceConsentStatus> {
        Err(Status::unimplemented("set_voice_consent"))
    }
    async fn purge_retired_user(
        &self,
        _: Request<PurgeRetiredUserRequest>,
    ) -> Reply<ErasureReceipt> {
        Err(Status::unimplemented("purge_retired_user"))
    }
    async fn get_ambient_control(&self, _: Request<Empty>) -> Reply<AmbientControlStatus> {
        if self.ambient_ready.load(Ordering::SeqCst) {
            Ok(Response::new(AmbientControlStatus::default()))
        } else {
            Err(Status::unimplemented("get_ambient_control"))
        }
    }
    async fn set_ambient_pause(
        &self,
        _: Request<SetAmbientPauseRequest>,
    ) -> Reply<AmbientControlStatus> {
        Err(Status::unimplemented("set_ambient_pause"))
    }
    async fn list_memory_overview(
        &self,
        request: Request<MemoryOverviewRequest>,
    ) -> Reply<MemoryOverviewResponse> {
        let request = request.into_inner();
        Ok(Response::new(MemoryOverviewResponse {
            payload_json: serde_json::json!({"view": request.view, "limit": request.limit})
                .to_string(),
        }))
    }
    async fn mutate_memory_item(
        &self,
        request: Request<MemoryMutationRequest>,
    ) -> Reply<MemoryMutationResponse> {
        let request = request.into_inner();
        Ok(Response::new(MemoryMutationResponse {
            payload_json: serde_json::json!({
                "operation": request.operation,
                "target_id": request.target_id,
                "user_id": request.actor.map(|actor| actor.user_id),
            })
            .to_string(),
        }))
    }
    async fn get_voice_global_switch(
        &self,
        _: Request<ActorRequest>,
    ) -> Reply<VoiceGlobalSwitchStatus> {
        Ok(Response::new(VoiceGlobalSwitchStatus {
            enabled: false,
            revision: 10,
            updated_at_unix_ms: 111,
        }))
    }
    async fn set_voice_global_switch(
        &self,
        request: Request<SetVoiceGlobalSwitchRequest>,
    ) -> Reply<VoiceGlobalSwitchStatus> {
        let request = request.into_inner();
        Ok(Response::new(VoiceGlobalSwitchStatus {
            enabled: request.enabled,
            revision: request.expected_revision + 1,
            updated_at_unix_ms: 222,
        }))
    }
    async fn get_voice_capture_review(
        &self,
        request: Request<VoiceCaptureReviewRequest>,
    ) -> Reply<VoiceCaptureReviewResponse> {
        let request = request.into_inner();
        Ok(Response::new(VoiceCaptureReviewResponse {
            payload_json: serde_json::json!({
                "review": request.fingerprint_id, "include_transcript": request.include_transcript,
            })
            .to_string(),
        }))
    }
    async fn query_voice_captures(
        &self,
        request: Request<VoiceCaptureQueryRequest>,
    ) -> Reply<VoiceCaptureQueryResponse> {
        Ok(Response::new(VoiceCaptureQueryResponse {
            payload_json: request.into_inner().query_json,
        }))
    }
    async fn get_evaluation_sample(
        &self,
        request: Request<EvaluationSampleRequest>,
    ) -> Reply<EvaluationSampleResponse> {
        Ok(Response::new(EvaluationSampleResponse {
            payload_json: serde_json::json!({"sample": request.into_inner().fingerprint_id})
                .to_string(),
        }))
    }
}

pub fn bundle(dir: &Path) -> Result<LoadedBundle> {
    let mut core = NexaConfig::from_toml_str(include_str!("../../../../config/nexa/nexa.toml"))?;
    core.paths.data_dir = dir.join("data");
    core.paths.runtime_dir = dir.join("r");
    core.paths.secrets_dir = dir.join("secrets");
    Ok(LoadedBundle {
        core,
        rooms: nexa_config::RoomsConfig::load_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../config/nexa/rooms.example.toml"
        ))?,
        ha_controls: nexa_config::HaControlPolicyConfig {
            entities: [(
                "light.grupo_living".to_owned(),
                vec!["turn_on".to_owned(), "turn_off".to_owned()],
            )]
            .into(),
            ..nexa_config::HaControlPolicyConfig::default()
        },
    })
}

pub struct Harness {
    pub tail: TailScript,
    pub next_stop: Arc<Mutex<Option<PlaybackStop>>>,
    pub dir: TempDir,
    pub config: LoadedBundle,
    pub brain: Arc<Brain>,
    pub client: BrainControlServiceClient<Channel>,
    pub clock: Arc<TestClock>,
    pub spoken: mpsc::UnboundedReceiver<String>,
    pub played: mpsc::UnboundedReceiver<PlayAudioChunk>,
    pub cancelled: mpsc::UnboundedReceiver<CancelPlaybackRequest>,
    pub modes: mpsc::UnboundedReceiver<SttMode>,
    script: ScriptedReads,
    pub queries: mpsc::UnboundedReceiver<QueryMemoryRequest>,
    acoustic_parents: Mutex<HashMap<String, String>>,
    pub ambient_ready: Arc<AtomicBool>,
    pub identity_queries: Arc<AtomicUsize>,
    pub observations: mpsc::UnboundedReceiver<(RecordVoiceObservationRequest, ActorContext)>,
    pub(super) capture: mpsc::Sender<std::result::Result<AudioUtterance, Status>>,
    hang_next_subscription: Arc<AtomicBool>,
    shutdown: CancellationToken,
    jobs: JoinSet<Result>,
}

impl Harness {
    pub async fn start(configure: impl FnOnce(&mut LoadedBundle), ha: bool) -> Result<Self> {
        Self::start_with_hits(configure, ha, Vec::new()).await
    }

    pub async fn start_with_hits(
        configure: impl FnOnce(&mut LoadedBundle),
        ha: bool,
        hits: Vec<MemorySearchHit>,
    ) -> Result<Self> {
        Self::start_options(configure, ha, hits, false, 1, |audio| Arc::new(audio)).await
    }

    pub async fn start_with_sync(configure: impl FnOnce(&mut LoadedBundle)) -> Result<Self> {
        Self::start_options(configure, true, Vec::new(), true, 1, |audio| {
            Arc::new(audio)
        })
        .await
    }

    pub async fn with_audio_client(
        frames: u32,
        client: impl FnOnce(UdsAudio) -> Arc<dyn AudioClient>,
    ) -> Result<Self> {
        Self::start_options(|_| {}, false, Vec::new(), false, frames, client).await
    }

    pub(super) async fn start_options(
        configure: impl FnOnce(&mut LoadedBundle),
        ha: bool,
        hits: Vec<MemorySearchHit>,
        sync: bool,
        frames: u32,
        client: impl FnOnce(UdsAudio) -> Arc<dyn AudioClient>,
    ) -> Result<Self> {
        Self::start_clients(configure, ha, hits, sync, frames, |audio, ml| {
            (client(audio), Arc::new(ml))
        })
        .await
    }

    pub(super) async fn start_clients(
        configure: impl FnOnce(&mut LoadedBundle),
        ha: bool,
        hits: Vec<MemorySearchHit>,
        sync: bool,
        frames: u32,
        clients: impl FnOnce(UdsAudio, UdsMl) -> (Arc<dyn AudioClient>, Arc<dyn MlClient>),
    ) -> Result<Self> {
        Self::start_timed(configure, ha, hits, sync, frames, clients, None).await
    }

    // Native audiod timestamps require the same wall clock from startup.
    pub(super) async fn start_timed(
        configure: impl FnOnce(&mut LoadedBundle),
        ha: bool,
        hits: Vec<MemorySearchHit>,
        sync: bool,
        frames: u32,
        clients: impl FnOnce(UdsAudio, UdsMl) -> (Arc<dyn AudioClient>, Arc<dyn MlClient>),
        native_clock: Option<nexa_household::SystemClock>,
    ) -> Result<Self> {
        // The short base keeps UDS paths within sun_path on both macOS and Linux.
        let dir = tempfile::tempdir_in("/tmp")?;
        let mut config = bundle(dir.path())?;
        configure(&mut config);
        let runtime = &config.core.paths.runtime_dir;
        let control = BoundControl::bind(&runtime.join("brain.sock")).await?;
        let (capture, from_capture) = mpsc::channel(12);
        let (play, played) = mpsc::unbounded_channel();
        let (cancel, cancelled) = mpsc::unbounded_channel();
        let (synthesis, spoken) = mpsc::unbounded_channel();
        let (transcription, modes) = mpsc::unbounded_channel();
        let (query, queries) = mpsc::unbounded_channel();
        let (observe, observations) = mpsc::unbounded_channel();
        let hang_next_subscription = Arc::new(AtomicBool::new(false));
        let next_stop = Arc::default();
        let tail = TailScript::default();
        let audio = Audio {
            tail: tail.clone(),
            next_stop: Arc::clone(&next_stop),
            zones: config
                .rooms
                .rooms
                .iter()
                .map(|room| format!("zone_{}", room.room_id))
                .collect(),
            capture: Arc::new(Mutex::new(from_capture)),
            hang_next_subscription: hang_next_subscription.clone(),
            played: play,
            cancelled: cancel,
        };
        let script = ScriptedReads::default();
        let ml = Ml {
            frames,
            script: script.clone(),
            synthesis,
            transcription,
        };
        let ambient_ready = Arc::new(AtomicBool::new(false));
        let identity_queries = Arc::new(AtomicUsize::new(0));
        let memory = Memory {
            ambient_ready: ambient_ready.clone(),
            identity_queries: identity_queries.clone(),
            queries: query,
            observations: observe,
            hits,
        };
        let shutdown = CancellationToken::new();
        let mut jobs = JoinSet::new();
        let listener = UnixListener::bind(runtime.join("audio.sock"))?;
        let stop = shutdown.clone();
        jobs.spawn(async move {
            Server::builder()
                .add_service(AudioServiceServer::new(audio))
                .serve_with_incoming_shutdown(
                    UnixListenerStream::new(listener),
                    stop.cancelled_owned(),
                )
                .await?;
            Ok(())
        });
        let listener = UnixListener::bind(runtime.join("ml.sock"))?;
        let stop = shutdown.clone();
        jobs.spawn(async move {
            Server::builder()
                .add_service(MlServiceServer::new(ml))
                .serve_with_incoming_shutdown(
                    UnixListenerStream::new(listener),
                    stop.cancelled_owned(),
                )
                .await?;
            Ok(())
        });
        let listener = UnixListener::bind(runtime.join("memory.sock"))?;
        let stop = shutdown.clone();
        jobs.spawn(async move {
            Server::builder()
                .add_service(MemoryServiceServer::new(memory))
                .serve_with_incoming_shutdown(
                    UnixListenerStream::new(listener),
                    stop.cancelled_owned(),
                )
                .await?;
            Ok(())
        });
        let clock = Arc::new(TestClock(
            AtomicI64::new(1_800_000_000_000),
            Default::default(),
            native_clock,
        ));
        let (audio, ml) = clients(
            UdsAudio(v1::audio_service_client::AudioServiceClient::new(
                audio_channel(&runtime.join("audio.sock")),
            )),
            UdsMl(v1::ml_service_client::MlServiceClient::new(channel(
                &runtime.join("ml.sock"),
            ))),
        );
        let deps = Dependencies {
            audio,
            ml,
            memory: Some(Arc::new(UdsMemory(
                v1::memory_service_client::MemoryServiceClient::new(channel(
                    &runtime.join("memory.sock"),
                )),
            ))),
            home: if ha {
                Some(HomeDependencies::new(&config, "ha-test-token")?)
            } else {
                None
            },
            clock: Arc::clone(&clock) as _,
        };
        if sync && let Some(home) = &deps.home {
            let ha = home.client.clone();
            let stop = shutdown.clone();
            jobs.spawn(async move {
                tokio::select! {
                    _ = stop.cancelled() => {},
                    result = ha.run_state_sync() => result?,
                }
                Ok(())
            });
        }
        let brain = Brain::open(config.clone(), deps).await?;
        let rpc = Arc::clone(&brain);
        jobs.spawn(async move { control.serve(rpc).await });
        let voice = Arc::clone(&brain);
        jobs.spawn(async move {
            voice.run_voice().await;
            Ok(())
        });
        Ok(Self {
            client: BrainControlServiceClient::new(channel(&runtime.join("brain.sock"))),
            brain,
            config,
            dir,
            clock,
            spoken,
            tail,
            next_stop,
            played,
            cancelled,
            modes,
            script,
            queries,
            observations,
            ambient_ready,
            identity_queries,
            acoustic_parents: Mutex::new(HashMap::new()),
            capture,
            hang_next_subscription,
            shutdown,
            jobs,
        })
    }

    pub async fn interrupt_and_stall_audio(&self) -> Result {
        self.hang_next_subscription.store(true, Ordering::SeqCst);
        self.capture
            .send(Err(Status::unavailable("simulated link failure")))
            .await?;
        Ok(())
    }

    pub async fn utterance(&self, id: &str, text: &str, kind: UtteranceKind) -> Result {
        let score = if kind == UtteranceKind::Command {
            0.99
        } else {
            0.0
        };
        self.utterance_with_evidence(id, text, kind, score, text)
            .await
    }

    pub async fn utterance_with_evidence(
        &self,
        id: &str,
        text: &str,
        kind: UtteranceKind,
        wake_score: f32,
        shadow: &str,
    ) -> Result {
        self.capture_from("living", id, text, kind, wake_score, shadow)
            .await
    }

    pub async fn capture_from(
        &self,
        room: &str,
        id: &str,
        text: &str,
        kind: UtteranceKind,
        wake_score: f32,
        shadow: &str,
    ) -> Result {
        self.capture_clip(
            text,
            AudioUtterance {
                utterance_id: id.into(),
                room_id: room.into(),
                kind: kind.into(),
                wake_score,
                parakeet_shadow_text: shadow.into(),
                ..AudioUtterance::default()
            },
        )
        .await
    }

    pub async fn capture_clip(&self, text: &str, mut clip: AudioUtterance) -> Result {
        clip.pcm_f32le = text.as_bytes().to_vec();
        while !clip.pcm_f32le.len().is_multiple_of(4) {
            clip.pcm_f32le.push(0);
        }
        clip.sample_rate = 16000;
        clip.rms = 0.3;
        clip.captured_at_unix_ms = u64::try_from(self.clock.now())?;
        // Simulate the audio service, which does not know the STT verdict.
        if matches!(
            clip.kind(),
            UtteranceKind::Command | UtteranceKind::FollowUp
        ) {
            let mut parents = self.acoustic_parents.lock().await;
            let previous = parents.remove(&clip.room_id);
            if clip.follow_up_of.is_empty() {
                clip.follow_up_of = previous.unwrap_or_default();
            }
            if clip.kind() == UtteranceKind::Command {
                parents.insert(clip.room_id.clone(), clip.utterance_id.clone());
            }
        }
        if self.ambient_ready.load(Ordering::SeqCst) && clip.kind() == UtteranceKind::Ambient {
            clip.pcm_f32le.resize(96_000, 0);
        }
        if clip.kind() == UtteranceKind::Command || self.ambient_ready.load(Ordering::SeqCst) {
            clip.audio_start_bound_unix_ms = clip.captured_at_unix_ms.saturating_sub(2_001);
        }
        self.capture.send(Ok(clip)).await?;
        Ok(())
    }

    /// Inject one synthetic decision per isolated voice lab. Zeroes preserve
    /// the real crop length on the wire. The STT mock uses only scripted reads.
    #[allow(dead_code)] // The other integration binaries use the text fixtures.
    pub async fn capture_scripted(
        &self,
        mut clip: AudioUtterance,
        samples: usize,
        reads: Vec<TranscribeResponse>,
    ) -> Result {
        // captured_at denotes the wake, not the end of the recording. The
        // schema has no offset, so bound pre-roll by 24 frames plus the trigger
        // (25 × 80 ms) and preserve the full crop duration up to delivery.
        let duration_ms = u64::try_from(samples)?.div_ceil(16);
        clip.audio_start_bound_unix_ms =
            u64::try_from(self.clock.now())?.saturating_sub(duration_ms);
        clip.captured_at_unix_ms = clip.audio_start_bound_unix_ms + duration_ms.min(2_000);
        self.capture_scripted_at(clip, samples, reads).await
    }

    /// A native synthetic trace already supplies both capture timestamps.
    /// Preserve them verbatim, including a missing lower bound (zero).
    pub async fn capture_scripted_at(
        &self,
        mut clip: AudioUtterance,
        samples: usize,
        reads: Vec<TranscribeResponse>,
    ) -> Result {
        if !(1..=1_048_576).contains(&samples) {
            return Err("synthetic clip outside the brain PCM limit".into());
        }
        clip.sample_rate = 16_000;
        clip.pcm_f32le = vec![0; samples * 4];
        self.capture_synthetic_wire(clip, reads).await
    }

    /// Script the recognition of one in-memory test capture. Keep the
    /// published PCM and its independent evidence exactly as supplied.
    pub async fn capture_synthetic_wire(
        &self,
        clip: AudioUtterance,
        reads: Vec<TranscribeResponse>,
    ) -> Result {
        if clip.sample_rate != 16_000
            || !(4..=4_194_304).contains(&clip.pcm_f32le.len())
            || !clip.pcm_f32le.len().is_multiple_of(4)
        {
            return Err("invalid synthetic wire capture".into());
        }
        let mut script = self.script.lock().await;
        if script.is_some() {
            return Err("synthetic lab requires a fresh harness per clip".into());
        }
        *script = Some(reads.into());
        drop(script);
        self.capture.send(Ok(clip)).await?;
        Ok(())
    }

    pub async fn playback(&mut self) -> Result<Vec<PlayAudioChunk>> {
        let mut chunks = Vec::new();
        loop {
            let chunk = receive(&mut self.played).await?;
            let final_chunk = chunk.is_final;
            chunks.push(chunk);
            if final_chunk {
                return Ok(chunks);
            }
        }
    }

    pub async fn stop(mut self) -> Result {
        self.brain.shutdown();
        self.shutdown.cancel();
        drop(self.capture);
        tokio::time::timeout(Duration::from_secs(3), async {
            while let Some(job) = self.jobs.join_next().await {
                job??;
            }
            Ok::<_, Box<dyn Error + Send + Sync>>(())
        })
        .await??;
        Ok(())
    }
}

pub async fn receive<T>(rx: &mut mpsc::UnboundedReceiver<T>) -> Result<T> {
    tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await?
        .ok_or_else(|| "test channel closed".into())
}

pub fn actor(role: Role, permissions: &[Permission]) -> ActorContext {
    ActorContext {
        subject: "test-actor".into(),
        role: role.into(),
        permissions: permissions
            .iter()
            .map(|permission| *permission as i32)
            .collect(),
        lease_id: "lease".into(),
        lease_epoch: 1,
        ..ActorContext::default()
    }
}

pub async fn event(
    stream: &mut Streaming<LiveRuntimeEvent>,
    kind: LiveEventKind,
    turn: &str,
) -> Result<LiveRuntimeEvent> {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = stream.message().await?.ok_or("event stream ended")?;
            if event.kind() == kind && event.conversation_id == turn {
                return Ok(event);
            }
        }
    })
    .await?
}
