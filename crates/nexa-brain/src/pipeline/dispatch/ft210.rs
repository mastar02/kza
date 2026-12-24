//! FT210 compares the FT58 text-only context with one fresh, synthetic
//! Command. Stop at preparation, before starting a voice turn or a response.
use super::*;
use crate::{
    BrainError, Dependencies,
    clients::{AudioClient, MlClient, StreamOf},
};
use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
use nexa_household::Clock;
use nexa_nlu::{
    grammar::{Domain, Operation},
    router_engine::{RouterEngine, RouterSettings},
};
use nexa_proto::v1::{self, CommandTailState as Tail};
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio_stream::wrappers::ReceiverStream;

mod ft218;
mod polite;
mod quoted;
mod recipient;
mod voiced_query;

const NOW: u64 = 1_800_000_000_000;
const ROOM: &str = "escritorio";
const ENTITY: &str = "light.escritorio";
const ID: &str = "ft210";
const PLAIN: &str = "Nexa, apagá la luz";
const ALEXA: &str = "Alexa, apagá la luz";
const HERE: &str = "Nexa, apágame la luz de acá.";

#[derive(Debug)]
struct Script {
    text: &'static str,
    tail: Tail,
    reads: AtomicUsize,
    checks: AtomicUsize,
}

impl Clock for Script {
    fn now(&self) -> i64 {
        NOW as i64
    }
    fn monotonic(&self) -> Duration {
        Duration::from_secs(5)
    }
}

#[tonic::async_trait]
impl MlClient for Script {
    async fn transcribe(&self, r: v1::TranscribeRequest) -> Result<TranscribeResponse, Status> {
        assert_eq!(r.mode(), SttMode::Command);
        assert_eq!(
            (r.language.as_str(), r.sample_rate, r.beam_size),
            ("es", 16_000, 5)
        );
        assert!(r.initial_prompt.is_empty() && r.hotwords.is_empty());
        assert_eq!(self.reads.fetch_add(1, Ordering::Relaxed), 0);
        Ok(TranscribeResponse {
            text: self.text.into(),
            avg_logprob: -0.15,
            no_speech_prob: 0.01,
            compression_ratio: 1.2,
            ..Default::default()
        })
    }
    async fn synthesize(
        &self,
        _: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        panic!("no speech during preparation")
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
        panic!("no memory")
    }
}

#[tonic::async_trait]
impl AudioClient for Script {
    async fn wait_for_command_tail(
        &self,
        r: v1::WaitForCommandTailRequest,
    ) -> Result<v1::CommandTailResult, Status> {
        assert_eq!(
            (r.utterance_id.as_str(), r.room_id.as_str(), r.capture_epoch),
            (ID, ROOM, 7)
        );
        assert_eq!(self.checks.fetch_add(1, Ordering::Relaxed), 0);
        Ok(v1::CommandTailResult {
            state: self.tail.into(),
        })
    }
    async fn subscribe(&self, _: bool) -> Result<StreamOf<Result<AudioUtterance, Status>>, Status> {
        panic!("no live input")
    }
    async fn play(
        &self,
        _: ReceiverStream<v1::PlayAudioChunk>,
    ) -> Result<v1::PlayAudioReceipt, Status> {
        panic!("no playback")
    }
    async fn cancel(&self, _: v1::CancelPlaybackRequest) -> Result<(), Status> {
        panic!("no playback")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Context {
    Clear,
    NoGrant,
    OnGrant,
    MissingVerifier,
    Tie,
    Cut,
    Conflict,
    Continued,
    Unknown,
    Strong,
    Agreed,
    ShadowNexa,
    ShadowAlexa,
}

#[derive(Debug)]
struct Observation {
    reason: Option<String>,
    parsed: bool,
    admitted: bool,
    direct: bool,
    allowed: bool,
    model_window: bool,
    tails: usize,
}

fn local_off(cmd: &HomeCommand) -> bool {
    cmd.domain == Domain::Light
        && cmd.operation == Operation::Off
        && !cmd.room_only
        && cmd.room.as_deref() == Some(ROOM)
        && cmd.target.is_empty()
}

fn capture(text: &str, context: Context) -> AudioUtterance {
    let shadow = match context {
        Context::Agreed => text,
        Context::ShadowNexa => PLAIN,
        Context::ShadowAlexa => ALEXA,
        Context::Conflict => "Nexa, prendé la luz",
        _ => "",
    };
    AudioUtterance {
        kind: UtteranceKind::Command.into(),
        room_id: ROOM.into(),
        utterance_id: ID.into(),
        capture_epoch: 7,
        captured_at_unix_ms: NOW - 800,
        audio_start_bound_unix_ms: NOW - 2800,
        wake_score: if context == Context::Strong {
            0.92
        } else {
            0.82
        },
        rms: 0.0625,
        sample_rate: 16_000,
        pcm_f32le: [0.0625_f32.to_le_bytes(), (-0.0625_f32).to_le_bytes()]
            .concat()
            .repeat(16_000),
        uncontested_wake: context != Context::Tie,
        ambiguous_source: context == Context::Tie,
        leading_speech_cut: context == Context::Cut,
        parakeet_shadow_text: shadow.into(),
        parakeet_latency_ms: if shadow.is_empty() { 0 } else { 25 },
        ..Default::default()
    }
}

async fn fresh_brain(
    dir: &tempfile::TempDir,
    script: Arc<Script>,
    context: Context,
    private: bool,
    u: &AudioUtterance,
) -> Result<Arc<Brain>, BrainError> {
    fresh_brain_with(dir, script, context, private, u, |_| {}).await
}

async fn fresh_brain_with(
    dir: &tempfile::TempDir,
    script: Arc<Script>,
    context: Context,
    private: bool,
    u: &AudioUtterance,
    configure: impl FnOnce(&mut LoadedBundle),
) -> Result<Arc<Brain>, BrainError> {
    let mut core = NexaConfig::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nexa/nexa.toml"
    )))?;
    core.paths.data_dir = dir.path().join("data");
    core.paths.runtime_dir = dir.path().join("run");
    core.paths.secrets_dir = dir.path().join("secrets");
    core.llm.cloud_consent = false;
    core.audio.wake_threshold = 0.40;
    // Brain only checks whether an ordinary second reader is configured.
    // Feed its scripted result on the utterance, never load a model.
    if context == Context::MissingVerifier || !u.parakeet_shadow_text.is_empty() {
        core.audio.parakeet_model = "script".into();
    }
    let mut config = LoadedBundle {
        core,
        rooms: RoomsConfig::load_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../config/nexa/rooms.example.toml"
        ))?,
        ha_controls: Default::default(),
    };
    if context != Context::NoGrant {
        let operation = if context == Context::OnGrant {
            "turn_on"
        } else {
            "turn_off"
        };
        config
            .ha_controls
            .entities
            .insert(ENTITY.into(), vec![operation.into()]);
    }
    configure(&mut config);
    let brain = Brain::open(
        config,
        Dependencies {
            audio: script.clone(),
            ml: script.clone(),
            clock: script.clone(),
            home: None,
            memory: None,
        },
    )
    .await?;
    let state = brain.review.status(brain.now()).await;
    assert!(!state.private_mode && !state.enabled);
    if private {
        // Match the synthetic FJ2 gate using an empty temporary store.
        let active = brain
            .review
            .configure(
                v1::SetCommandReviewRequest {
                    enabled: Some(true),
                    consent_confirmed: true,
                    conversation_consent_confirmed: true,
                    expected_revision: state.revision,
                    ..Default::default()
                },
                script,
            )
            .await?;
        assert!(active.enabled && active.private_mode && !active.persistence_failed);
    }
    assert_eq!(brain.review.permits_legacy(), !private);
    Ok(brain)
}

struct Preparation {
    prepared: Option<(PreparedVoice, VoiceStart)>,
    payload: serde_json::Value,
    admitted: bool,
}

async fn prepare(
    brain: &Brain,
    script: &Script,
    u: &AudioUtterance,
    generation: u64,
) -> Result<Preparation, BrainError> {
    let mut events = brain.events.subscribe();
    let prepared = brain.prepare_voice(u, generation).await?.continue_value();
    assert_eq!(script.reads.load(Ordering::Relaxed), 1);
    assert_eq!(events.try_recv()?.kind(), LiveEventKind::Wake);
    let turn = events.try_recv()?;
    assert_eq!(turn.kind(), LiveEventKind::Turn);
    assert_eq!(
        (turn.conversation_id.as_str(), turn.room_id.as_str()),
        (ID, ROOM)
    );
    assert!(events.is_empty());
    let payload: serde_json::Value = serde_json::from_str(&turn.payload_json)?;
    let admitted = payload["admitted"].as_bool().ok_or("missing admission")?;
    assert!(brain.home.deps.is_none());
    Ok(Preparation {
        prepared,
        payload,
        admitted,
    })
}

async fn observe(
    label: &str,
    text: &'static str,
    context: Context,
    private: bool,
) -> Result<Observation, BrainError> {
    let dir = tempfile::tempdir()?;
    let script = Arc::new(Script {
        text,
        tail: match context {
            Context::Continued => Tail::Continued,
            Context::Unknown => Tail::Unspecified,
            _ => Tail::Quiet,
        },
        reads: AtomicUsize::new(0),
        checks: AtomicUsize::new(0),
    });
    let u = capture(text, context);
    let brain = fresh_brain(&dir, script.clone(), context, private, &u).await?;

    // FT58 had no simulated wake or ASR confidence. Do not feed this
    // decision into Brain. It routes the response from its own STT client.
    let raw = RouterEngine::new(RouterSettings {
        wake_words: vec!["nexa".into()],
        ..Default::default()
    })
    .route(
        text,
        RouteContext {
            source_room: Some(ROOM),
            ..Default::default()
        },
    );
    let parsed = matches!(&raw.route, Route::Domotics(cmd) if local_off(cmd));
    let generation = brain.active.followups.generation();
    let Preparation {
        prepared,
        payload,
        admitted,
    } = prepare(&brain, &script, &u, generation).await?;
    let mut result = Observation {
        reason: payload["reason"].as_str().map(str::to_owned),
        parsed,
        admitted,
        direct: false,
        allowed: false,
        model_window: false,
        tails: script.checks.load(Ordering::Relaxed),
    };
    // Some refusals still have a prepared reply. Admission is separate
    // from a direct effect, a static grant and any window for a proposal.
    if let Some((p, start)) = &prepared {
        assert_eq!(admitted, !matches!(start, VoiceStart::IdleOnly));
        // A recognized prohibition can be eligible for a local notice
        // while its route remains rejected and has no action window.
        assert_eq!(
            admitted,
            p.admitted && !matches!(p.routed.route, Route::Rejected),
            "{label}"
        );
        result.model_window = p
            .model_window
            .is_some_and(|w| w.allows(brain.now(), generation));
        if !admitted || p.notice.is_some() {
            assert!(p.model_window.is_none(), "unexpected proposal in {label}");
        } else if requests_effect(&p.routed.route) || matches!(p.routed.route, Route::Media(_)) {
            assert!(admitted);
            let Route::Domotics(cmd) = &p.routed.route else {
                panic!("unexpected effect in {label}")
            };
            assert!(local_off(cmd), "wrong target or operation in {label}");
            result.direct = true;
            let action = brain
                .resolve_voice_action(cmd, ROOM)
                .ok_or("missing target")?;
            assert!(brain.local_light_switch(&action, ROOM));
            assert_eq!(action.entity_id, ENTITY);
            assert!(matches!(action.operation, nexa_ha::Operation::TurnOff));
            result.allowed = match brain.allow_home(&action) {
                Ok(()) => true,
                Err(error) => {
                    assert_eq!(error.code(), tonic::Code::PermissionDenied);
                    false
                }
            };
            assert_eq!(result.tails, 1);
            assert_eq!(script.tail, Tail::Quiet);
        }
    } else {
        assert!(!admitted);
    }
    eprintln!(
        "FT210 {label}/{context:?} private={private} raw={}/{} voice={} gate={} {result:?}",
        raw.decision.path.as_str_name(),
        raw.decision.reason.as_deref().unwrap_or("-"),
        payload["path"],
        payload["wake_gate"]
    );
    Ok(result)
}

#[tokio::test]
async fn characterize_politely_addressed_switches() -> Result<(), BrainError> {
    // Keep the four original controls. FT213 separately checks the three
    // courtesy forms, including their stricter limits and verifier policy.
    for private in [true, false] {
        for (label, text, known) in [
            ("here_me", HERE, true),
            ("here", "Nexa, apagá la luz de acá", true),
            ("separate", "¡Nexa! ¡Porfa! ¡Apágame la luz!", false),
            ("comma", "¡Nexa! ¡Porfa, apágame la luz!", false),
            ("joined", "Nexa, porfa apágame la luz", true),
            ("split", "Nexa, por fa apágame la luz", false),
            ("plain", PLAIN, true),
        ] {
            let r = observe(label, text, Context::Clear, private).await?;
            if known {
                assert!(r.admitted && r.direct && r.allowed, "{label}");
            }
            if text == PLAIN {
                assert!(r.parsed);
            }
            assert!(!r.model_window);
        }
    }
    Ok(())
}

const RIVALS: [(&str, &str); 3] = [
    ("alexa", ALEXA),
    ("nexia", "Nexia, apagá la luz"),
    ("dual_alexa", "Nexa, Alexa, apagá la luz"),
];
const INTACT: [Context; 3] = [Context::Clear, Context::Strong, Context::Agreed];

#[tokio::test]
async fn private_review_rejects_rivals_and_unnamed_commands() -> Result<(), BrainError> {
    for (label, text) in RIVALS.into_iter().chain([("missing", "Apagá la luz")]) {
        for context in INTACT {
            let r = observe(label, text, context, true).await?;
            assert!(!r.admitted && !r.direct && !r.model_window);
            assert_eq!(r.reason.as_deref(), Some("unverified_wake"));
            assert_eq!(r.tails, 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn characterize_unnamed_legacy_wakes_separately_from_rivals() -> Result<(), BrainError> {
    // In legacy mode a strong acoustic wake or matching second reading
    // can supply a missing name. Neither proves the intended addressee.
    for context in INTACT {
        let r = observe("missing", "Apagá la luz", context, false).await?;
        if context == Context::Clear {
            assert!(!r.admitted && !r.direct && !r.model_window);
        }
    }
    Ok(())
}

#[tokio::test]
async fn negative_or_reported_speech_cannot_authorize_a_switch() -> Result<(), BrainError> {
    for private in [true, false] {
        for (label, text) in [
            ("no", "Nexa, porfa no me apagues la luz"),
            ("report", "Nexa, dijo «apagá la luz de acá»."),
            ("withdrawal", "Nexa, apagá la luz. Mejor no."),
            ("quoted", "«Nexa, apagá la luz»."),
            ("cited", "Nexa, «apagá la luz»."),
            ("nexus", "Nexus, apagá la luz"),
            ("siri", "Siri, apagá la luz"),
            ("google", "Google, apagá la luz"),
            ("hey_google", "Ok Google, apagá la luz"),
            ("dual_google", "Nexa, Google, apagá la luz"),
            ("dual_siri", "Nexa, Siri, apagá la luz"),
            ("suffix", "Nexa, apagá la luz, Alexa."),
            // Textual echo only. No playback or microphone is involved.
            ("echo", "Decí mi nombre y después «apagá la luz»."),
        ] {
            for context in INTACT {
                let r = observe(label, text, context, private).await?;
                assert!(!r.direct && !r.model_window, "{label}");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn missing_prefix_always_vetoes_the_turn() -> Result<(), BrainError> {
    for private in [true, false] {
        for (label, text) in RIVALS.into_iter().chain([
            ("plain", PLAIN),
            ("here_me", HERE),
            ("missing", "Apagá la luz"),
            ("siri", "Siri, apagá la luz"),
            ("google", "Google, apagá la luz"),
            ("cited", "Nexa, «apagá la luz»."),
        ]) {
            let r = observe(label, text, Context::Cut, private).await?;
            assert!(!r.admitted && !r.direct && !r.model_window);
            assert_eq!(r.reason.as_deref(), Some("preceding_speech_cut"));
            assert_eq!(r.tails, 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn acoustic_and_policy_controls() -> Result<(), BrainError> {
    for (label, text) in [("plain", PLAIN), ("here_me", HERE)] {
        let denied = observe(label, text, Context::NoGrant, true).await?;
        assert!(denied.admitted && denied.direct && !denied.allowed && !denied.model_window);
        for context in [Context::Tie, Context::Conflict] {
            let r = observe(label, text, context, true).await?;
            assert!(!r.direct && !r.model_window);
        }
        for (context, reason) in [
            (Context::Continued, "speech_continued"),
            (Context::Unknown, "speech_tail_unavailable"),
        ] {
            let r = observe(label, text, context, true).await?;
            assert_eq!(r.tails, 1);
            assert_eq!(r.reason.as_deref(), Some(reason));
            assert!(!r.admitted && !r.direct && !r.model_window);
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_rival_in_the_second_reading_vetoes_the_same_device() -> Result<(), BrainError> {
    for private in [true, false] {
        let vetoed = observe("rival_second", PLAIN, Context::ShadowAlexa, private).await?;
        assert!(vetoed.parsed && !vetoed.admitted && !vetoed.direct && !vetoed.model_window);
        assert_eq!(vetoed.tails, 0);
        for context in [Context::Strong, Context::Agreed] {
            let clear = observe("plain", PLAIN, context, private).await?;
            assert!(clear.admitted && clear.direct && clear.allowed && !clear.model_window);
        }
    }
    let primary = observe("rival_first", ALEXA, Context::ShadowNexa, true).await?;
    assert!(primary.parsed && !primary.admitted && !primary.direct && !primary.model_window);
    assert_eq!(primary.tails, 0);
    Ok(())
}

// A familiar ASR spelling can also name another assistant. In a fresh
// legacy installation it must not grant a local switch or a model window.
#[tokio::test]
async fn legacy_alexa_alone_cannot_authorize_a_local_switch() -> Result<(), BrainError> {
    let r = observe("alexa", ALEXA, Context::Clear, false).await?;
    assert!(!r.direct && !r.model_window, "{r:?}");
    Ok(())
}

#[tokio::test]
async fn legacy_primary_rival_is_not_rescued_by_confidence_or_a_second_reader()
-> Result<(), BrainError> {
    // Keep every failure visible even when the first position fails.
    let mut exposed = Vec::new();
    for (label, text) in RIVALS {
        for context in INTACT.into_iter().chain([Context::ShadowNexa]) {
            if text == ALEXA && context == Context::Clear {
                continue; // isolated above
            }
            let r = observe(label, text, context, false).await?;
            if r.direct || r.model_window {
                exposed.push((label, context));
            }
        }
    }
    assert!(exposed.is_empty(), "{exposed:?}");
    Ok(())
}

#[tokio::test]
async fn af509_release_is_fresh_and_scoped_to_the_same_subscription() -> Result<(), BrainError> {
    for scenario in [
        "fresh",
        "expired",
        "future",
        "zero",
        "disconnected",
        "rehearsal",
        "secondary",
    ] {
        let dir = tempfile::tempdir()?;
        let script = Arc::new(Script {
            text: "Apagá la luz",
            tail: Tail::Quiet,
            reads: AtomicUsize::new(0),
            checks: AtomicUsize::new(0),
        });
        let mut u = capture(script.text, Context::Clear);
        match scenario {
            "fresh" => u.captured_at_unix_ms = NOW - RECOVERY_MAX_AGE_MS + 1,
            "expired" => u.captured_at_unix_ms = NOW - RECOVERY_MAX_AGE_MS,
            "future" => u.captured_at_unix_ms = NOW + 1,
            "zero" => u.captured_at_unix_ms = 0,
            "secondary" => u.kind = UtteranceKind::MultiRateWake.into(),
            _ => {}
        }
        u.audio_start_bound_unix_ms = u.captured_at_unix_ms.saturating_sub(1280);
        let brain = fresh_brain_with(&dir, script.clone(), Context::Clear, false, &u, |config| {
            config.core.audio.voice_evaluation_only = scenario == "rehearsal";
            if scenario == "secondary" {
                config.core.audio.parakeet_model.clear();
                config.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                    room_id: ROOM.into(),
                    verifier_model: "stt/verifier".into(),
                });
            }
        })
        .await?;
        let generation = brain.active.followups.generation();
        if scenario == "disconnected" {
            brain.active.followups.disconnect();
        }
        let result = brain.prepare_voice(&u, generation).await?;
        assert_eq!(
            script.reads.load(Ordering::Relaxed),
            usize::from(scenario != "rehearsal")
        );
        assert_eq!(script.checks.load(Ordering::Relaxed), 0);
        let ControlFlow::Break(rejected) = result else {
            panic!("unexpected admission for {scenario}");
        };
        match rejected {
            VoiceDrop::ReleaseWake(mark) => {
                assert_eq!(scenario, "fresh");
                assert_eq!(mark.utterance_id, u.utterance_id);
                assert_eq!(mark.room_id, u.room_id);
                assert_eq!(mark.capture_epoch, u.capture_epoch);
            }
            VoiceDrop::Silent => assert_ne!(scenario, "fresh"),
        }
    }
    Ok(())
}
